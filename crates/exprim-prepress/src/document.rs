//! Stable, safe Rust boundary for print inspection and preflight.
//!
//! This crate owns argument validation, bounded input handling, document
//! caching and the versioned JSON envelopes that the CLI, the C ABI and the
//! desktop app share. [`PrintDocument`] opens a PDF once and reuses the parsed
//! snapshot for inventory, preflight and bounded plate preparation. It contains
//! no `unsafe` code: raw pointer work belongs to `print-ffi`.

#[cfg(feature = "proof")]
use crate::ProofFormat;
use crate::native_plates::{
    NativePagePlates, NativePlateError, NativePlateOptions, PixelDrawContribution,
};
#[cfg(feature = "separation")]
use crate::plate_proof;
use crate::plates::{PlateError, PlateStrip};
#[cfg(feature = "separation")]
use crate::separation;
use crate::{InspectLimits, PreflightProfile};
use exprim_core::inspect::document::{
    DocumentError, DocumentLimits, DocumentSnapshot, PageIndex, ParseContext,
};
use exprim_core::inspect::source::OwnedBytesSource;
use exprim_core::print_ir::{PrintInspectionError, coverage::CoverageError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Version of the JSON report envelope emitted by this crate.
pub const SCHEMA_VERSION: u32 = 1;

/// Major version of the C ABI exported by `print-ffi`.
pub const ABI_VERSION: u32 = 1;

/// Minor version of the C ABI exported by `print-ffi` (2 = unified handles +
/// `Rgb16`/`RgbF16` proof buffers).
pub const ABI_MINOR_VERSION: u32 = 2;

/// Largest PDF accepted by the v1 entry points.
pub const MAX_PDF_BYTES: usize = 256 * 1024 * 1024;

/// Largest rules document accepted by the v1 preflight entry point.
pub const MAX_RULES_BYTES: usize = crate::MAX_PROFILE_BYTES;

/// Byte budget for one prepared plate strip.
pub const DEFAULT_STRIP_BUDGET: usize = 64 * 1024 * 1024;

/// The operation whose result an envelope describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Inspect,
    Preflight,
    Proof,
}

impl Operation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inspect => "inspect",
            Self::Preflight => "preflight",
            Self::Proof => "proof",
        }
    }
}

/// Typed classification of every way the SDK can fail.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The caller passed arguments that cannot describe a request.
    #[error("invalid argument: {0}")]
    InvalidArgument(ArgumentError),
    /// The document is unreadable or the processing engine failed.
    #[error("document error: {0}")]
    Document(String),
    /// A configured resource limit stopped the work.
    #[error("resource limit: {0}")]
    Limit(String),
    /// The cooperative cancellation token was set.
    #[error("cancelled")]
    Cancelled,
    /// The result could not be encoded.
    #[error("encoding error: {0}")]
    Encoding(String),
    /// The document uses a feature this engine slice does not implement.
    #[error("unsupported feature: {0}")]
    Unsupported(UnsupportedFeature),
}

/// A feature the engine refused rather than mis-rendered.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnsupportedFeature {
    /// Semantic operation index for unsupported draws.
    pub operation: Option<usize>,
    /// Short static description of the refused feature.
    pub reason: String,
}

impl std::fmt::Display for UnsupportedFeature {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.operation {
            Some(operation) => write!(formatter, "operation {operation}: {}", self.reason),
            None => formatter.write_str(&self.reason),
        }
    }
}

impl std::error::Error for UnsupportedFeature {}

/// The individual argument faults behind [`Error::InvalidArgument`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ArgumentError {
    #[error("PDF input is {len} bytes, exceeding the {MAX_PDF_BYTES} byte limit")]
    PdfTooLarge { len: usize },
    #[error("rules input is {len} bytes, exceeding the {MAX_RULES_BYTES} byte limit")]
    RulesTooLarge { len: usize },
    #[error("rules are not valid UTF-8")]
    RulesNotUtf8,
    #[error("rules are not a valid preflight profile: {0}")]
    RulesProfile(&'static str),
    #[error("page {page} is outside the one-based range 1..={pages}")]
    PageOutOfBounds { page: u32, pages: u32 },
    #[error("proof resolution {dpi} dpi exceeds the maximum {max} dpi")]
    DpiOutOfRange { dpi: u32, max: u32 },
    #[error("proof raster exceeds the {max} pixel limit")]
    ProofTooLarge { max: usize },
    #[error("proof requires an ICC output-class press profile and an RGB display profile")]
    ProofProfile,
    #[error("{role} ICC profile is invalid: {reason}")]
    ProofBytes {
        role: &'static str,
        reason: &'static str,
    },
    #[error("ICC profile exceeds the configured size limit")]
    ProofProfileTooLarge,
    #[cfg(feature = "proof")]
    #[error("proof_page requires ProofFormat::Rgb8; use proof_page_buffer for {format:?}")]
    ProofFormatMismatch { format: ProofFormat },
}

/// Borrowed or shared handle to a [`PrintDocument`], allowing child session
/// handles to keep a document alive without lifetime transmutation.
#[derive(Debug)]
pub enum DocumentRef<'a> {
    Borrowed(&'a PrintDocument),
    Shared(Arc<PrintDocument>),
}

impl<'a> DocumentRef<'a> {
    pub fn borrowed(document: &'a PrintDocument) -> Self {
        Self::Borrowed(document)
    }

    pub fn shared(document: Arc<PrintDocument>) -> Self {
        Self::Shared(document)
    }
}

impl std::ops::Deref for DocumentRef<'_> {
    type Target = PrintDocument;

    fn deref(&self) -> &PrintDocument {
        match self {
            Self::Borrowed(document) => document,
            Self::Shared(document) => document,
        }
    }
}

/// Cooperative cancellation handle shared with the parser.
#[derive(Debug, Clone, Default)]
pub struct Cancellation(Option<Arc<AtomicBool>>);

impl Cancellation {
    pub fn new(flag: Arc<AtomicBool>) -> Self {
        Self(Some(flag))
    }

    /// True when the caller has requested cancellation.
    pub fn is_cancelled(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    pub(crate) fn flag(&self) -> Option<Arc<AtomicBool>> {
        self.0.clone()
    }
}

/// Source identity recorded alongside every report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourceIdentity {
    pub media_type: &'static str,
    pub bytes: usize,
    pub sha256: String,
}

impl SourceIdentity {
    fn of_pdf(pdf: &[u8]) -> Self {
        Self {
            media_type: "application/pdf",
            bytes: pdf.len(),
            sha256: hex(&Sha256::digest(pdf)),
        }
    }
}

/// Profile identity recorded alongside every report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProfileIdentity {
    pub name: String,
    pub schema_version: u32,
    pub source: ProfileSource,
    pub sha256: String,
}

/// Where the active preflight profile came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileSource {
    Bundled,
    Caller,
}

/// Rendering engine identity recorded alongside every report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct EngineIdentity {
    pub name: &'static str,
    pub version: &'static str,
}

/// Versioned envelope for a completed preflight.
#[derive(Debug, Clone, Serialize)]
pub struct ReportEnvelope<R> {
    pub schema_version: u32,
    pub operation: Operation,
    pub source: SourceIdentity,
    pub profile: ProfileIdentity,
    pub engine: EngineIdentity,
    pub report: R,
}

/// Versioned envelope for an operation that has no profile of its own.
#[derive(Debug, Clone, Serialize)]
pub struct OperationEnvelope<R> {
    pub schema_version: u32,
    pub operation: Operation,
    pub source: SourceIdentity,
    pub engine: EngineIdentity,
    pub report: R,
}

/// The JSON value returned by a successful [`PrintDocument::inspect`].
pub type InspectionEnvelope = OperationEnvelope<crate::InspectionReport>;

/// The JSON value returned by a successful preflight.
pub type PreflightEnvelope = ReportEnvelope<crate::PreflightReport>;

/// Default rasterization resolution (144 DPI) for composited TAC preflight.
#[cfg(feature = "separation")]
const DEFAULT_TAC_DPI: NonZeroU32 = NonZeroU32::MIN.saturating_add(143);

/// Configuration for opt-in composited plate TAC preflight (`PF-INK-003`).
#[cfg(feature = "separation")]
#[derive(Debug, Clone)]
pub struct CompositedTacOptions {
    /// Rasterization resolution for composited TAC evaluation (default: 144 DPI).
    pub dpi: NonZeroU32,
    /// Native-only, Ghostscript-only, or native-then-Ghostscript policy
    /// (default: [`separation::BackendChoice::NativeOnly`]).
    pub backend: separation::BackendChoice,
    /// Per-page pixel budget (default: [`plate_proof::MAX_PLATE_PROOF_PIXELS`]).
    pub max_pixels: usize,
    /// Optional wall-clock timeout per page for Ghostscript fallback
    /// (default: `Some(DEFAULT_GS_TIMEOUT)`).
    pub timeout: Option<std::time::Duration>,
    /// Cooperative cancellation token.
    pub cancellation: Cancellation,
    /// When `true`, pages that fail separation are skipped rather than failing
    /// the whole call, leaving `PF-INK-003` in `unevaluated_checks` and
    /// recording diagnostics in `PreflightReport::tac_unavailable`.
    /// Defaults to `false` (strict mode: propagate the typed [`Error`]).
    pub partial_ok: bool,
}

#[cfg(feature = "separation")]
impl Default for CompositedTacOptions {
    fn default() -> Self {
        Self {
            dpi: DEFAULT_TAC_DPI,
            backend: separation::BackendChoice::NativeOnly,
            max_pixels: plate_proof::MAX_PLATE_PROOF_PIXELS,
            timeout: Some(separation::DEFAULT_GS_TIMEOUT),
            cancellation: Cancellation::default(),
            partial_ok: false,
        }
    }
}

#[cfg(feature = "separation")]
impl CompositedTacOptions {
    pub fn with_dpi(mut self, dpi: NonZeroU32) -> Self {
        self.dpi = dpi;
        self
    }

    pub fn with_backend(mut self, backend: separation::BackendChoice) -> Self {
        self.backend = backend;
        self
    }

    pub fn with_max_pixels(mut self, max_pixels: usize) -> Self {
        self.max_pixels = max_pixels;
        self
    }

    pub fn with_timeout(mut self, timeout: Option<std::time::Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_cancellation(mut self, cancellation: Cancellation) -> Self {
        self.cancellation = cancellation;
        self
    }

    pub fn with_partial_ok(mut self, partial_ok: bool) -> Self {
        self.partial_ok = partial_ok;
        self
    }
}

/// Lazily materialized immutable temp PDF shared across multi-page Ghostscript
/// fallbacks when `source_path` is absent or changed on disk.
#[cfg(feature = "separation")]
pub(crate) struct TempPdfSnapshot {
    _dir: tempfile::TempDir,
    path: PathBuf,
}

#[cfg(feature = "separation")]
impl TempPdfSnapshot {
    fn create(bytes: &[u8]) -> Result<Self, Error> {
        let dir = tempfile::Builder::new()
            .prefix("print-sdk-doc-")
            .tempdir()
            .map_err(|error| Error::Document(error.to_string()))?;
        let path = dir.path().join("input.pdf");
        std::fs::write(&path, bytes).map_err(|error| Error::Document(error.to_string()))?;
        let canonical = std::fs::canonicalize(&path).unwrap_or(path);
        Ok(Self {
            _dir: dir,
            path: canonical,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

/// An opened PDF that caches its parsed snapshot and source identity.
///
/// Opening parses the document once; every later call reuses that snapshot and
/// starts its own parse context, so cancellation and page work never leak
/// between calls.
pub struct PrintDocument {
    document: DocumentSnapshot,
    pub(crate) source: SourceIdentity,
    limits: InspectLimits,
    pub(crate) bytes: Arc<[u8]>,
    source_path: Option<PathBuf>,
    /// Shared across every page's native plates so `/JBIG2Globals` is decoded
    /// once per document rather than once per page.
    jbig2_codec: exprim_core::image::Jbig2Codec,
    #[cfg(feature = "separation")]
    gs_snapshot: std::sync::OnceLock<Arc<TempPdfSnapshot>>,
}

impl std::fmt::Debug for PrintDocument {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrintDocument")
            .field("source", &self.source)
            .field("source_path", &self.source_path)
            .field("page_count", &self.document.page_count())
            .finish_non_exhaustive()
    }
}

impl PrintDocument {
    /// Open a regular PDF file on disk under `limits`, hashing the source once
    /// and retaining its canonical path for zero-copy external separation reuse.
    ///
    /// Cancellation, regular-file checks, and the [`MAX_PDF_BYTES`] bound are
    /// enforced before parsing. Every subsequent operation refers to the
    /// immutable bytes read here even if the file on disk later changes.
    pub fn open_file(path: impl AsRef<Path>, limits: InspectLimits) -> Result<Self, Error> {
        use std::io::Read;
        check_cancellation(&limits)?;
        let raw_path = path.as_ref();
        let canonical = std::fs::canonicalize(raw_path).map_err(|error| {
            Error::Document(format!("cannot open {}: {error}", raw_path.display()))
        })?;
        let file = std::fs::File::open(&canonical).map_err(|error| {
            Error::Document(format!("cannot open {}: {error}", canonical.display()))
        })?;
        let metadata = file
            .metadata()
            .map_err(|error| Error::Document(error.to_string()))?;
        if !metadata.is_file() {
            return Err(Error::Document(format!(
                "{} is not a regular file",
                canonical.display()
            )));
        }
        match usize::try_from(metadata.len()) {
            Ok(len) => validate_pdf(len)?,
            Err(_) => {
                return Err(Error::Limit(
                    ArgumentError::PdfTooLarge { len: usize::MAX }.to_string(),
                ));
            }
        }
        let mut bytes = Vec::new();
        file.take(MAX_PDF_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| Error::Document(error.to_string()))?;
        validate_pdf(bytes.len())?;
        let mut document = Self::open(bytes.into(), limits)?;
        document.source_path = Some(canonical);
        Ok(document)
    }

    /// Read a bounded snapshot from a host stream. The digest and every
    /// subsequent operation refer to the same immutable bytes.
    pub fn from_reader(reader: impl std::io::Read, limits: InspectLimits) -> Result<Self, Error> {
        use std::io::Read;
        check_cancellation(&limits)?;
        let mut bytes = Vec::new();
        reader
            .take(MAX_PDF_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| Error::Document(error.to_string()))?;
        validate_pdf(bytes.len())?;
        Self::open(bytes.into(), limits)
    }

    /// Open `bytes` under `limits`, hashing the source exactly once.
    ///
    /// The caller keeps ownership of `bytes` through the shared handle, so the
    /// document outlives any borrowed slice it was built from. A set
    /// cancellation token is rejected first, then oversized PDF bytes, both
    /// before any parsing or copying happens.
    pub fn open(bytes: Arc<[u8]>, limits: InspectLimits) -> Result<Self, Error> {
        if limits
            .cancellation
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Err(Error::Cancelled);
        }
        validate_pdf(bytes.len())?;
        let source = SourceIdentity::of_pdf(&bytes);
        let document = DocumentSnapshot::open(
            Arc::new(OwnedBytesSource::new(bytes.clone())),
            DocumentLimits {
                max_pages: limits.max_pages,
                ..DocumentLimits::default()
            },
        )
        .map_err(|error| classify(&crate::InspectError::Document(error)))?;
        Ok(Self {
            document,
            source,
            limits,
            bytes,
            source_path: None,
            jbig2_codec: exprim_core::image::Jbig2Codec::new(),
            #[cfg(feature = "separation")]
            gs_snapshot: std::sync::OnceLock::new(),
        })
    }

    /// Canonical path of the source file when opened via [`Self::open_file`].
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    /// The cached identity of the opened source.
    pub fn source(&self) -> &SourceIdentity {
        &self.source
    }

    /// The limits this document was opened with.
    pub fn limits(&self) -> &InspectLimits {
        &self.limits
    }

    /// Number of pages in the document; pages are addressed from one.
    pub fn page_count(&self) -> u32 {
        self.document.page_count()
    }

    /// Inventory authored colour, output intents and print state.
    ///
    /// Returns a versioned envelope carrying the cached source identity.
    pub fn inspect(&self) -> Result<InspectionEnvelope, Error> {
        self.inspect_with_cancellation(&Cancellation::default())
    }

    /// Inventory authored colour, output intents and print state while also
    /// honouring a per-call [`Cancellation`] token alongside the document's own
    /// token.
    pub fn inspect_with_cancellation(
        &self,
        cancellation: &Cancellation,
    ) -> Result<InspectionEnvelope, Error> {
        self.check_both(cancellation)?;
        let limits = self.effective_limits(cancellation);
        let report =
            crate::inspect_document(&self.document, &limits).map_err(|error| classify(&error))?;
        self.check_both(cancellation)?;
        Ok(OperationEnvelope {
            schema_version: SCHEMA_VERSION,
            operation: Operation::Inspect,
            source: self.source.clone(),
            engine: engine(),
            report,
        })
    }

    /// Preflight the document against UTF-8 TOML `rules`.
    ///
    /// `None` selects the bundled digital profile. Returns a versioned
    /// envelope carrying the cached source identity and the profile identity.
    pub fn preflight(&self, rules: Option<&[u8]>) -> Result<PreflightEnvelope, Error> {
        self.preflight_with_cancellation(rules, &Cancellation::default())
    }

    /// Preflight the document against UTF-8 TOML `rules` while also honouring a
    /// per-call [`Cancellation`] token alongside the document's own token.
    pub fn preflight_with_cancellation(
        &self,
        rules: Option<&[u8]>,
        cancellation: &Cancellation,
    ) -> Result<PreflightEnvelope, Error> {
        self.check_both(cancellation)?;
        let profile = validate_rules(rules)?;
        self.preflight_with_limits(profile, rules, cancellation)
    }

    /// Run static preflight followed by opt-in composited plate TAC evaluation
    /// (`PF-INK-003`) whenever the active profile configures TAC thresholds.
    ///
    /// `FindingCode::TotalAreaCoverage` is removed from `unevaluated_checks`
    /// only when every page in the document completes composited plate
    /// evaluation cleanly. When `tac_options.partial_ok` is `true` and one or
    /// more pages cannot be separated, `PF-INK-003` remains in
    /// `unevaluated_checks` and `PreflightReport::tac_unavailable` records
    /// which pages were skipped.
    #[cfg(feature = "separation")]
    pub fn preflight_with_plates(
        &self,
        rules: Option<&[u8]>,
        tac_options: &CompositedTacOptions,
    ) -> Result<PreflightEnvelope, Error> {
        self.check_both(&tac_options.cancellation)?;
        let (profile, source) = validate_rules(rules)?;
        let ink_rules = profile.ink_and_overprint.clone();
        let mut envelope = self.preflight_with((profile, source), rules)?;

        if !ink_rules.has_tac_limits() {
            return Ok(envelope);
        }

        if tac_options.dpi.get() > separation::MAX_SEPARATION_DPI {
            return Err(Error::InvalidArgument(ArgumentError::DpiOutOfRange {
                dpi: tac_options.dpi.get(),
                max: separation::MAX_SEPARATION_DPI,
            }));
        }
        if tac_options.max_pixels == 0 {
            return Err(Error::Limit(
                ArgumentError::ProofTooLarge { max: 0 }.to_string(),
            ));
        }

        let page_count = self.page_count();
        let mut cached_inventory: Option<crate::InspectionReport> = None;
        let mut skipped_pages: Vec<String> = Vec::new();

        for page_num in 1..=page_count {
            self.check_both(&tac_options.cancellation)?;
            let Some(page) = NonZeroU32::new(page_num) else {
                continue;
            };
            match plate_proof::evaluate_page_tac(
                self,
                page,
                &ink_rules,
                tac_options,
                &mut cached_inventory,
            ) {
                Ok(page_findings) => {
                    if envelope
                        .report
                        .findings
                        .len()
                        .saturating_add(page_findings.len())
                        > self.limits.max_findings
                    {
                        return Err(Error::Limit("findings".into()));
                    }
                    envelope.report.findings.extend(page_findings);
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(other @ Error::InvalidArgument(_)) => return Err(other),
                Err(error) if tac_options.partial_ok => {
                    skipped_pages.push(format!("page {page_num}: {error}"));
                }
                Err(error) => return Err(error),
            }
        }

        if skipped_pages.is_empty() {
            envelope
                .report
                .unevaluated_checks
                .retain(|code| *code != crate::FindingCode::TotalAreaCoverage);
            envelope.report.tac_unavailable = None;
        } else {
            if !envelope
                .report
                .unevaluated_checks
                .contains(&crate::FindingCode::TotalAreaCoverage)
            {
                envelope
                    .report
                    .unevaluated_checks
                    .push(crate::FindingCode::TotalAreaCoverage);
            }
            envelope.report.tac_unavailable = Some(skipped_pages.join("; "));
        }

        Ok(envelope)
    }

    /// Preflight with an already validated profile.
    ///
    /// `rules` is only used for the recorded profile digest; the one-shot
    /// [`preflight`] validates once and then shares this body.
    fn preflight_with(
        &self,
        profile_and_source: (PreflightProfile, ProfileSource),
        rules: Option<&[u8]>,
    ) -> Result<PreflightEnvelope, Error> {
        self.preflight_with_limits(profile_and_source, rules, &Cancellation::default())
    }

    fn preflight_with_limits(
        &self,
        (profile, source): (PreflightProfile, ProfileSource),
        rules: Option<&[u8]>,
        cancellation: &Cancellation,
    ) -> Result<PreflightEnvelope, Error> {
        self.check_both(cancellation)?;
        let profile_identity = ProfileIdentity {
            name: profile.name.clone(),
            schema_version: profile.schema_version,
            source,
            sha256: hex(&Sha256::digest(profile_bytes(rules))),
        };
        let limits = self.effective_limits(cancellation);
        let report = crate::preflight_document(&self.document, &profile, &limits)
            .map_err(|error| classify(&error))?;
        self.check_both(cancellation)?;
        Ok(ReportEnvelope {
            schema_version: SCHEMA_VERSION,
            operation: Operation::Preflight,
            source: self.source.clone(),
            profile: profile_identity,
            engine: engine(),
            report,
        })
    }

    fn effective_limits(&self, cancellation: &Cancellation) -> InspectLimits {
        let mut limits = self.limits.clone();
        if let Some(flag) = cancellation.flag() {
            limits.cancellation = Some(flag);
        }
        limits
    }

    /// Prepare bounded ink plates for one-based `page` at `dpi`.
    ///
    /// No raster is allocated here: the returned [`PreparedPlates`] validates
    /// geometry and paint for the whole page and renders strips on demand.
    /// Page bounds, limits and cancellation are checked before the engine runs.
    pub fn prepare_plates(
        &self,
        page: NonZeroU32,
        dpi: NonZeroU32,
    ) -> Result<PreparedPlates<'_>, Error> {
        let options = NativePlateOptions::default();
        self.prepare_plates_with_options(page, dpi, &options)
    }

    /// Prepare bounded ink plates for one-based `page` at `dpi` with explicit
    /// color-management and coverage options (such as a destination press ICC
    /// profile or shared font cache).
    pub fn prepare_plates_with_options(
        &self,
        page: NonZeroU32,
        dpi: NonZeroU32,
        options: &NativePlateOptions<'_>,
    ) -> Result<PreparedPlates<'_>, Error> {
        let plates = self.prepare_native_plates(page, dpi, options)?;
        Ok(PreparedPlates {
            plates,
            document: DocumentRef::Borrowed(self),
            page,
            dpi,
        })
    }

    /// Prepare bounded ink plates while owning a shared [`Arc<PrintDocument>`]
    /// so the resulting [`PreparedPlates<'static>`] can outlive the caller's
    /// document handle without lifetime transmutation.
    pub fn prepare_plates_shared(
        document: Arc<PrintDocument>,
        page: NonZeroU32,
        dpi: NonZeroU32,
    ) -> Result<PreparedPlates<'static>, Error> {
        let options = NativePlateOptions::default();
        Self::prepare_plates_shared_with_options(document, page, dpi, &options)
    }

    /// Shared-ownership counterpart of [`Self::prepare_plates_with_options`].
    pub fn prepare_plates_shared_with_options(
        document: Arc<PrintDocument>,
        page: NonZeroU32,
        dpi: NonZeroU32,
        options: &NativePlateOptions<'_>,
    ) -> Result<PreparedPlates<'static>, Error> {
        let plates = document.prepare_native_plates(page, dpi, options)?;
        Ok(PreparedPlates {
            plates,
            document: DocumentRef::Shared(document),
            page,
            dpi,
        })
    }

    fn prepare_native_plates(
        &self,
        page: NonZeroU32,
        dpi: NonZeroU32,
        options: &NativePlateOptions<'_>,
    ) -> Result<NativePagePlates, Error> {
        self.check_cancelled()?;
        let index = self.page_index(page)?;
        let mut context = ParseContext::new();
        context.set_cancellation_flag(self.limits.cancellation.clone());
        let mut effective = options.clone();
        if effective.jbig2_codec.is_none() {
            effective.jbig2_codec = Some(&self.jbig2_codec);
        }
        match NativePagePlates::prepare_with_options(
            &self.document,
            PageIndex(index),
            &mut context,
            &self.limits.retention,
            dpi.get(),
            &effective,
        ) {
            Ok(plates) => Ok(plates),
            Err(_) if context.is_cancelled() => Err(Error::Cancelled),
            Err(error) => Err(classify_plates(error)),
        }
    }

    /// Raw immutable PDF bytes owned by this document.
    pub fn pdf_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Return the lazily materialized immutable temp PDF snapshot for this
    /// document, creating it at most once per `PrintDocument`.
    #[cfg(feature = "separation")]
    pub(crate) fn gs_snapshot(&self) -> Result<Arc<TempPdfSnapshot>, Error> {
        if let Some(existing) = self.gs_snapshot.get() {
            return Ok(Arc::clone(existing));
        }
        let created = Arc::new(TempPdfSnapshot::create(self.pdf_bytes())?);
        Ok(Arc::clone(self.gs_snapshot.get_or_init(|| created)))
    }

    /// Physical CropBox in points (normalized `[x0, y0, x1, y1]`), `/UserUnit`,
    /// and normalized `/Rotate` (`0 | 90 | 180 | 270`) for one-based `page`.
    #[cfg(feature = "separation")]
    pub(crate) fn page_geometry_info(
        &self,
        page: NonZeroU32,
    ) -> Result<([f64; 4], f64, u16), Error> {
        self.check_cancelled()?;
        let index = self.page_index(page)?;
        let page_index = PageIndex(index);
        let page_ref = self
            .document
            .page(page_index)
            .map_err(|error| classify(&crate::InspectError::Document(error)))?;
        let mut context = ParseContext::new();
        context.set_cancellation_flag(self.limits.cancellation.clone());
        let metadata = exprim_core::print_ir::inspect_page_print_metadata(
            &self.document,
            page_index,
            &mut context,
        )
        .map_err(|error| {
            if context.is_cancelled() {
                Error::Cancelled
            } else {
                classify(&crate::InspectError::Print(error))
            }
        })?;
        let user_unit = metadata.user_unit;
        if !(user_unit.is_finite() && user_unit > 0.0) {
            return Err(Error::Document(
                "page UserUnit is not a positive finite number".into(),
            ));
        }
        let crop = page_ref.crop_box;
        if crop.iter().any(|value| !value.is_finite()) {
            return Err(Error::Document(
                "page CropBox contains non-finite coordinates".into(),
            ));
        }
        let (x0, x1) = if crop[0] <= crop[2] {
            (crop[0], crop[2])
        } else {
            (crop[2], crop[0])
        };
        let (y0, y1) = if crop[1] <= crop[3] {
            (crop[1], crop[3])
        } else {
            (crop[3], crop[1])
        };
        let crop_box_pt = [
            x0 * user_unit,
            y0 * user_unit,
            x1 * user_unit,
            y1 * user_unit,
        ];
        if crop_box_pt.iter().any(|value| !value.is_finite())
            || crop_box_pt[2] <= crop_box_pt[0]
            || crop_box_pt[3] <= crop_box_pt[1]
        {
            return Err(Error::Document("page CropBox is empty".into()));
        }
        let rotation_deg = match page_ref.rotate % 360 {
            0 => 0,
            90 => 90,
            180 => 180,
            270 => 270,
            other => {
                return Err(Error::Document(format!(
                    "unsupported page rotation {other}"
                )));
            }
        };
        Ok((crop_box_pt, user_unit, rotation_deg))
    }

    /// Indirect page object reference for one-based `page`, falling back to
    /// the document catalog object when the page itself has no indirect id.
    #[cfg(feature = "separation")]
    pub(crate) fn page_fallback_object(&self, page: NonZeroU32) -> Result<crate::ObjectRef, Error> {
        self.check_cancelled()?;
        let index = self.page_index(page)?;
        let page_ref = self
            .document
            .page(PageIndex(index))
            .map_err(|error| classify(&crate::InspectError::Document(error)))?;
        if let Some(object) = page_ref.object {
            return Ok(object.into());
        }
        let mut context = ParseContext::new();
        context.set_cancellation_flag(self.limits.cancellation.clone());
        let metadata = exprim_core::print_ir::inspect_document_print(
            &self.document,
            &mut context,
            &self.limits.retention,
        )
        .map_err(|error| {
            if context.is_cancelled() {
                Error::Cancelled
            } else {
                classify(&crate::InspectError::Print(error))
            }
        })?;
        Ok(metadata.catalog.into())
    }

    /// Translate a one-based page number into a zero-based index.
    pub(crate) fn page_index(&self, page: NonZeroU32) -> Result<u32, Error> {
        let pages = self.document.page_count();
        let index = page.get() - 1;
        if index >= pages {
            return Err(Error::InvalidArgument(ArgumentError::PageOutOfBounds {
                page: page.get(),
                pages,
            }));
        }
        Ok(index)
    }

    pub(crate) fn check_cancelled(&self) -> Result<(), Error> {
        if self
            .limits
            .cancellation
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    /// Fail when either the request or the document token is set.
    pub(crate) fn check_both(&self, request: &Cancellation) -> Result<(), Error> {
        self.check_cancelled()?;
        if request.is_cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(())
    }
}

/// A validated page plan tied to the source and cancellation token that produced it.
pub struct PreparedPlates<'a> {
    plates: NativePagePlates,
    document: DocumentRef<'a>,
    page: NonZeroU32,
    dpi: NonZeroU32,
}

impl std::fmt::Debug for PreparedPlates<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedPlates")
            .field("page", &self.page)
            .field("dpi", &self.dpi)
            .field("dimensions", &self.plates.dimensions())
            .field("plates", &self.plates.plate_names())
            .finish_non_exhaustive()
    }
}

impl PreparedPlates<'_> {
    pub fn source(&self) -> &SourceIdentity {
        self.document.source()
    }
    pub fn page(&self) -> NonZeroU32 {
        self.page
    }
    pub fn dpi(&self) -> NonZeroU32 {
        self.dpi
    }
    pub fn dimensions(&self) -> [u32; 2] {
        self.plates.dimensions()
    }
    pub fn width(&self) -> u32 {
        self.plates.dimensions()[0]
    }
    pub fn height(&self) -> u32 {
        self.plates.dimensions()[1]
    }
    pub fn plate_count(&self) -> usize {
        self.plates.plate_names().len()
    }
    pub fn plate_names(&self) -> &[String] {
        self.plates.plate_names()
    }

    /// Render one plate strip from prepared plates.
    ///
    /// `budget` caps the strip allocation in bytes; `None` uses
    /// [`DEFAULT_STRIP_BUDGET`].
    pub fn render_strip(
        &self,
        start_row: u32,
        rows: u32,
        budget: Option<NonZeroUsize>,
    ) -> Result<PlateStrip, Error> {
        self.document.check_cancelled()?;
        let budget = budget
            .map(NonZeroUsize::get)
            .unwrap_or(DEFAULT_STRIP_BUDGET);
        self.plates
            .render_strip(start_row, rows, budget)
            .map_err(classify_plates)
    }

    /// Trace the ordered draw stack contributing nonzero clipped coverage to
    /// pixel `(x, y)` (capped to the topmost `max_depth` draws).
    pub fn trace_pixel(
        &self,
        x: u32,
        y: u32,
        max_depth: usize,
    ) -> Result<Vec<PixelDrawContribution>, Error> {
        self.document.check_cancelled()?;
        self.plates
            .trace_pixel(x, y, max_depth)
            .map_err(classify_plates)
    }
}

/// Everything one preflight call needs.
///
/// The caller keeps ownership of the input bytes; they only have to outlive
/// the call.
#[derive(Debug, Clone)]
pub struct PreflightRequest<'a> {
    pub pdf: &'a [u8],
    /// UTF-8 TOML. `None` selects the bundled digital profile.
    pub rules: Option<&'a [u8]>,
    pub limits: InspectLimits,
    pub cancellation: Cancellation,
}

impl<'a> PreflightRequest<'a> {
    pub fn new(pdf: &'a [u8]) -> Self {
        Self {
            pdf,
            rules: None,
            limits: InspectLimits::default(),
            cancellation: Cancellation::default(),
        }
    }

    pub fn with_rules(mut self, rules: &'a [u8]) -> Self {
        self.rules = Some(rules);
        self
    }

    pub fn with_limits(mut self, limits: InspectLimits) -> Self {
        self.limits = limits;
        self
    }

    pub fn with_cancellation(mut self, cancellation: Cancellation) -> Self {
        self.cancellation = cancellation;
        self
    }
}

/// Preflight a PDF and return the versioned envelope.
///
/// This is the one-shot form of [`PrintDocument::preflight`]. Validation runs
/// in one fixed order before anything is parsed or copied: cancellation, PDF
/// size, then the rules document. Only after that is the input copied into a
/// shared buffer.
pub fn preflight(request: &PreflightRequest<'_>) -> Result<PreflightEnvelope, Error> {
    // An explicit request-level token overrides the token carried by the
    // limits, but only when the caller actually supplied one.
    let mut limits = request.limits.clone();
    if let Some(flag) = request.cancellation.flag() {
        limits.cancellation = Some(flag);
    }
    check_cancellation(&limits)?;
    validate_pdf(request.pdf.len())?;
    let profile = validate_rules(request.rules)?;
    let document = PrintDocument::open(Arc::from(request.pdf), limits)?;
    document.preflight_with(profile, request.rules)
}

/// Preflight and encode the envelope as UTF-8 JSON.
pub fn preflight_json(request: &PreflightRequest<'_>) -> Result<Vec<u8>, Error> {
    let envelope = preflight(request)?;
    encode(&envelope)
}

/// Inspect a PDF with default limits and encode the envelope as UTF-8 JSON.
///
/// The PDF size is bounded before the bytes are copied into a shared buffer.
pub fn inspect_json(pdf: &[u8]) -> Result<Vec<u8>, Error> {
    validate_pdf(pdf.len())?;
    let document = PrintDocument::open(Arc::from(pdf), InspectLimits::default())?;
    let envelope = document.inspect()?;
    encode(&envelope)
}

/// Reject a PDF larger than [`MAX_PDF_BYTES`] before any copy or parse.
fn validate_pdf(len: usize) -> Result<(), Error> {
    if len > MAX_PDF_BYTES {
        return Err(Error::Limit(ArgumentError::PdfTooLarge { len }.to_string()));
    }
    Ok(())
}

/// Return the cancellation token if the caller has already cancelled.
fn check_cancellation(limits: &InspectLimits) -> Result<(), Error> {
    if limits
        .cancellation
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
    {
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// Bound, decode and parse a rules document, returning its profile.
///
/// This is the single rules validator shared by the one-shot and document
/// entry points; it allocates nothing beyond the parsed profile.
fn validate_rules(rules: Option<&[u8]>) -> Result<(PreflightProfile, ProfileSource), Error> {
    match rules {
        None => bundled_profile().map(|profile| (profile, ProfileSource::Bundled)),
        Some(bytes) => {
            if bytes.len() > MAX_RULES_BYTES {
                return Err(Error::Limit(
                    ArgumentError::RulesTooLarge { len: bytes.len() }.to_string(),
                ));
            }
            let text = std::str::from_utf8(bytes)
                .map_err(|_| Error::InvalidArgument(ArgumentError::RulesNotUtf8))?;
            PreflightProfile::from_toml(text)
                .map(|profile| (profile, ProfileSource::Caller))
                .map_err(|error| {
                    Error::InvalidArgument(ArgumentError::RulesProfile(profile_error_kind(&error)))
                })
        }
    }
}

fn encode(envelope: &impl Serialize) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(envelope).map_err(|error| Error::Encoding(error.to_string()))
}

fn profile_bytes(rules: Option<&[u8]>) -> &[u8] {
    rules.unwrap_or(crate::DIGITAL_RGB_PROFILE.as_bytes())
}

fn bundled_profile() -> Result<PreflightProfile, Error> {
    PreflightProfile::from_toml(crate::DIGITAL_RGB_PROFILE).map_err(|error| {
        Error::InvalidArgument(ArgumentError::RulesProfile(profile_error_kind(&error)))
    })
}

fn profile_error_kind(error: &crate::ProfileError) -> &'static str {
    match error {
        crate::ProfileError::Toml(_) => "toml",
        crate::ProfileError::Schema(_) => "schema",
        crate::ProfileError::Invalid(_) => "field",
        crate::ProfileError::TooLarge => "size",
    }
}

fn classify(error: &crate::InspectError) -> Error {
    match error {
        crate::InspectError::Limit(check) => Error::Limit((*check).to_owned()),
        crate::InspectError::Cancelled => Error::Cancelled,
        crate::InspectError::Profile(_) => {
            Error::InvalidArgument(ArgumentError::RulesProfile("profile"))
        }
        crate::InspectError::Document(DocumentError::LimitExceeded(reason))
        | crate::InspectError::Print(PrintInspectionError::Limit(reason))
        | crate::InspectError::Print(PrintInspectionError::Document(
            DocumentError::LimitExceeded(reason),
        )) => Error::Limit((*reason).to_owned()),
        crate::InspectError::Document(_) | crate::InspectError::Print(_) => {
            Error::Document(error.to_string())
        }
        crate::InspectError::Icc(_) | crate::InspectError::Cmm(_) => {
            Error::Document(error.to_string())
        }
        crate::InspectError::MissingProvenance => Error::Document(error.to_string()),
    }
}

fn classify_plates(error: NativePlateError) -> Error {
    match error {
        NativePlateError::Unsupported { operation, reason } => {
            Error::Unsupported(UnsupportedFeature {
                operation,
                reason: reason.to_owned(),
            })
        }
        NativePlateError::Print(error) => classify(&crate::InspectError::Print(error)),
        NativePlateError::Coverage(error) => match error {
            CoverageError::Cancelled => Error::Cancelled,
            CoverageError::Limit(reason) => Error::Limit(reason.to_owned()),
            other => Error::Document(other.to_string()),
        },
        NativePlateError::Plate(error) => match error {
            other @ (PlateError::BudgetExceeded
            | PlateError::AllocationFailed
            | PlateError::DimensionOverflow) => Error::Limit(other.to_string()),
            other => Error::Document(other.to_string()),
        },
    }
}

fn engine() -> EngineIdentity {
    EngineIdentity {
        name: "print-pdf",
        version: env!("CARGO_PKG_VERSION"),
    }
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}
