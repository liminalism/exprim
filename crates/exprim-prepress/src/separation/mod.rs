//! Reusable plate separation orchestration and typed backend fallback.
//!
//! Callers select a [`BackendChoice`] policy. Only a typed
//! [`SeparationError::Unsupported`] refusal from the native rectangle engine
//! may fall through to Ghostscript; every other failure (argument errors,
//! existing output, limits, cancellation, source mutation, I/O errors) is
//! returned unchanged. Both backends stage all artifacts into a sibling
//! temporary directory and publish atomically, so a failed attempt never leaves
//! partial output behind.

use std::{
    fmt,
    fs::{self, File},
    io::{BufWriter, Read, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Cancellation, UnsupportedFeature};

mod ghostscript;
mod native;
pub(crate) mod tiff_io;

/// Highest accepted separation resolution in dots per inch.
pub const MAX_SEPARATION_DPI: u32 = 2400;

/// Largest separation raster accepted, in pixels.
pub const MAX_SEPARATION_PIXELS: u64 = 64_000_000;

/// Default wall-clock timeout for one Ghostscript page separation invocation.
pub const DEFAULT_GS_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum wall-clock timeout for `gs --version` probe.
pub(crate) const GS_VERSION_TIMEOUT: Duration = Duration::from_secs(10);

pub(crate) const PROCESS_PLATES: [&str; 4] = ["Cyan", "Magenta", "Yellow", "Black"];
pub(crate) const TAC_FILE: &str = "tac16.png";
pub(crate) const REPORT_FILE: &str = "separations.json";
pub(crate) const SEPARATION_SCHEMA_VERSION: u32 = 1;
pub(crate) const SAMPLE_UNITS_PER_PERCENT: u16 = 100;
pub(crate) const MAX_STRIP_BYTES: usize = 16 * 1024 * 1024;

/// Which engine produced a published separation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// The native rectangle plate engine.
    Native,
    /// Ghostscript's `tiffsep` device.
    Ghostscript,
}

impl Backend {
    /// Stable machine-readable label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Ghostscript => "ghostscript",
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The caller's backend policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendChoice {
    /// Native engine only; an unsupported page is an error.
    NativeOnly,
    /// Ghostscript only, with an explicit `tiffsep` executable.
    GhostscriptOnly { executable: PathBuf },
    /// Native first, retried with Ghostscript only on a typed SDK refusal.
    NativeThenGhostscript { executable: PathBuf },
}

/// Why a fallback happened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackReason {
    /// The native engine refused the page as an unsupported feature.
    NativeUnsupported(UnsupportedFeature),
}

impl fmt::Display for FallbackReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NativeUnsupported(feature) => write!(formatter, "native unsupported: {feature}"),
        }
    }
}

/// Whether a published plate is a CMYK process channel or a spot ink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlateKind {
    Process,
    Spot,
}

/// One published plate: its colourant name, role and local leaf file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlateEntry {
    pub name: String,
    pub kind: PlateKind,
    pub file: String,
}

/// Provenance of a composite preview emitted alongside plates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompositeInfo {
    pub file: String,
    pub provenance: String,
    pub note: String,
}

/// Process total area coverage artifact summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TacSummary {
    pub file: String,
    pub sample_units_per_percent: u16,
    pub max_percent: f64,
}

/// Versioned `separations.json` report emitted by either backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeparationReport {
    pub schema_version: u32,
    pub renderer: String,
    pub renderer_version: String,
    pub source_sha256: String,
    pub page: u32,
    pub dpi: u32,
    pub width: u32,
    pub height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composite: Option<CompositeInfo>,
    pub plates: Vec<PlateEntry>,
    pub tac: TacSummary,
    pub warnings: Vec<String>,
}

/// One separation request, independent of command-line syntax.
#[derive(Debug, Clone)]
pub struct SeparationRequest<'a> {
    pub input: &'a Path,
    pub output: &'a Path,
    /// One-based page number.
    pub page: u32,
    /// Resolution in dots per inch.
    pub dpi: u32,
    pub backend: BackendChoice,
    pub cancellation: Cancellation,
    /// Optional wall-clock ceiling for external Ghostscript execution.
    /// Defaults to `Some(DEFAULT_GS_TIMEOUT)`; `None` disables the timeout.
    pub timeout: Option<Duration>,
}

impl<'a> SeparationRequest<'a> {
    pub fn new(
        input: &'a Path,
        output: &'a Path,
        page: u32,
        dpi: u32,
        backend: BackendChoice,
    ) -> Self {
        Self {
            input,
            output,
            page,
            dpi,
            backend,
            cancellation: Cancellation::default(),
            timeout: Some(DEFAULT_GS_TIMEOUT),
        }
    }

    pub fn with_cancellation(mut self, cancellation: Cancellation) -> Self {
        self.cancellation = cancellation;
        self
    }

    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }
}

/// A successful separation.
#[derive(Debug, Clone, PartialEq)]
pub struct SeparationOutcome {
    backend: Backend,
    reason: Option<FallbackReason>,
    report: SeparationReport,
}

impl SeparationOutcome {
    /// The engine that produced the published output.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// The typed reason a fallback happened, if one did.
    pub fn reason(&self) -> Option<&FallbackReason> {
        self.reason.as_ref()
    }

    /// The published `separations.json` report.
    pub fn report(&self) -> &SeparationReport {
        &self.report
    }

    fn new(backend: Backend, reason: Option<FallbackReason>, report: SeparationReport) -> Self {
        Self {
            backend,
            reason,
            report,
        }
    }
}

impl fmt::Display for SeparationOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "separations published by {}", self.backend)?;
        match &self.reason {
            Some(reason) => write!(formatter, " ({reason})"),
            None => Ok(()),
        }
    }
}

/// Typed separation failure.
#[derive(Debug, thiserror::Error)]
pub enum SeparationError {
    /// The native engine refused the page and no fallback was allowed.
    #[error("unsupported feature: {0}")]
    Unsupported(UnsupportedFeature),
    /// The cooperative cancellation token was set.
    #[error("cancelled")]
    Cancelled,
    /// An external renderer invocation exceeded its configured wall-clock timeout.
    #[error("external renderer timed out after {timeout:?}")]
    TimedOut { timeout: Duration },
    /// The caller passed an invalid argument or path.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// The target output path already exists.
    #[error("{} already exists", .0.display())]
    OutputExists(PathBuf),
    /// The input PDF changed between validation and rendering.
    #[error("source changed during separation: expected sha256 {expected}, read {actual}")]
    SourceChanged { expected: String, actual: String },
    /// A configured resource limit stopped the separation.
    #[error("resource limit: {0}")]
    Limit(String),
    /// Any other I/O, encoding, or renderer failure.
    #[error("{0}")]
    Failed(String),
}

impl From<crate::Error> for SeparationError {
    fn from(error: crate::Error) -> Self {
        match error {
            crate::Error::Unsupported(feature) => Self::Unsupported(feature),
            crate::Error::Cancelled => Self::Cancelled,
            crate::Error::InvalidArgument(arg) => Self::InvalidArgument(arg.to_string()),
            crate::Error::Limit(reason) => Self::Limit(reason),
            crate::Error::Document(reason) | crate::Error::Encoding(reason) => Self::Failed(reason),
        }
    }
}

/// Run one separation under the request's backend policy.
///
/// Cancellation, page/DPI bounds, and output path preconditions are checked
/// before any backend runs. The source digest is computed once and every
/// attempted backend must still see those exact bytes.
pub fn separate(request: &SeparationRequest<'_>) -> Result<SeparationOutcome, SeparationError> {
    let (page, dpi, paths) = validate_request(request)?;
    let digest = file_digest(&paths.input)?;

    match &request.backend {
        BackendChoice::GhostscriptOnly { executable } => {
            let report = ghostscript::render(
                &paths,
                executable,
                page,
                dpi,
                ghostscript::SourceDigestCheck::Verify(&digest),
                &request.cancellation,
                request.timeout,
            )?;
            Ok(SeparationOutcome::new(Backend::Ghostscript, None, report))
        }
        BackendChoice::NativeOnly => {
            let report = native::render(&paths, page, dpi, &digest, &request.cancellation)?;
            Ok(SeparationOutcome::new(Backend::Native, None, report))
        }
        BackendChoice::NativeThenGhostscript { executable } => {
            match native::render(&paths, page, dpi, &digest, &request.cancellation) {
                Ok(report) => Ok(SeparationOutcome::new(Backend::Native, None, report)),
                Err(SeparationError::Unsupported(feature)) => {
                    check_cancellation(&request.cancellation)?;
                    // A failed native attempt must not have published anything.
                    if paths.output.symlink_metadata().is_ok() {
                        return Err(failed(
                            "native attempt left output behind; refusing to fall back",
                        ));
                    }
                    let report = ghostscript::render(
                        &paths,
                        executable,
                        page,
                        dpi,
                        ghostscript::SourceDigestCheck::Verify(&digest),
                        &request.cancellation,
                        request.timeout,
                    )?;
                    Ok(SeparationOutcome::new(
                        Backend::Ghostscript,
                        Some(FallbackReason::NativeUnsupported(feature)),
                        report,
                    ))
                }
                Err(other) => Err(other),
            }
        }
    }
}

/// Run Ghostscript separation when the caller has already verified `request.input`
/// matches `expected_source` (or owns an immutable snapshot of those bytes),
/// avoiding a redundant full-file SHA-256 pass.
pub(crate) fn separate_ghostscript_preverified(
    request: &SeparationRequest<'_>,
    executable: &Path,
    expected_source: &str,
) -> Result<SeparationOutcome, SeparationError> {
    let (page, dpi, paths) = validate_request(request)?;
    let report = ghostscript::render(
        &paths,
        executable,
        page,
        dpi,
        ghostscript::SourceDigestCheck::Preverified(expected_source),
        &request.cancellation,
        request.timeout,
    )?;
    Ok(SeparationOutcome::new(Backend::Ghostscript, None, report))
}

fn validate_request(
    request: &SeparationRequest<'_>,
) -> Result<(NonZeroU32, NonZeroU32, ValidatedPaths), SeparationError> {
    check_cancellation(&request.cancellation)?;
    let page = NonZeroU32::new(request.page)
        .ok_or_else(|| SeparationError::InvalidArgument("page numbers start at 1".into()))?;
    if !(1..=MAX_SEPARATION_DPI).contains(&request.dpi) {
        return Err(SeparationError::InvalidArgument(format!(
            "DPI must be between 1 and {MAX_SEPARATION_DPI}"
        )));
    }
    let dpi = NonZeroU32::new(request.dpi).ok_or_else(|| {
        SeparationError::InvalidArgument(format!("DPI must be between 1 and {MAX_SEPARATION_DPI}"))
    })?;
    let paths = validate_paths(request.input, request.output)?;
    Ok((page, dpi, paths))
}

pub(crate) struct ValidatedPaths {
    pub input: PathBuf,
    pub output: PathBuf,
    pub parent: PathBuf,
}

pub(crate) fn check_cancellation(cancellation: &Cancellation) -> Result<(), SeparationError> {
    if cancellation.is_cancelled() {
        return Err(SeparationError::Cancelled);
    }
    Ok(())
}

pub(crate) fn validate_paths(
    input: &Path,
    output: &Path,
) -> Result<ValidatedPaths, SeparationError> {
    let input = fs::canonicalize(input)
        .map_err(|err| failed(format!("cannot open {}: {err}", input.display())))?;
    if !input.is_file() {
        return Err(SeparationError::InvalidArgument(format!(
            "{} is not a file",
            input.display()
        )));
    }
    let output = absolute(output)?;
    if output.symlink_metadata().is_ok() {
        return Err(SeparationError::OutputExists(output));
    }
    let parent = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| SeparationError::InvalidArgument("output directory needs a parent".into()))?
        .to_path_buf();
    if !parent.is_dir() {
        return Err(SeparationError::InvalidArgument(format!(
            "{} is not a directory",
            parent.display()
        )));
    }
    Ok(ValidatedPaths {
        input,
        output,
        parent,
    })
}

fn absolute(path: &Path) -> Result<PathBuf, SeparationError> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir().map_err(failed)?.join(path))
    }
}

/// Digest a file's bytes without loading it whole.
pub(crate) fn file_digest(path: &Path) -> Result<String, SeparationError> {
    let mut file = File::open(path).map_err(failed)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(failed)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(crate::hex(&hasher.finalize()))
}

/// Refuse a source whose digest no longer matches the one already checked.
pub(crate) fn verify_source(expected: &str, actual: &str) -> Result<(), SeparationError> {
    if expected != actual {
        return Err(SeparationError::SourceChanged {
            expected: expected.to_owned(),
            actual: actual.to_owned(),
        });
    }
    Ok(())
}

/// Build the shared TAC summary for a maximum hundredths-of-a-percent sample.
pub(crate) fn tac_summary(max_units: u16) -> TacSummary {
    TacSummary {
        file: TAC_FILE.to_owned(),
        sample_units_per_percent: SAMPLE_UNITS_PER_PERCENT,
        max_percent: f64::from(max_units) / f64::from(SAMPLE_UNITS_PER_PERCENT),
    }
}

/// Write `separations.json` durably inside the staging directory.
pub(crate) fn write_report_json(
    staged: &Path,
    report: &SeparationReport,
) -> Result<(), SeparationError> {
    let report_path = staged.join(REPORT_FILE);
    let file = File::options()
        .write(true)
        .create_new(true)
        .open(&report_path)
        .map_err(failed)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, report).map_err(failed)?;
    writer.write_all(b"\n").map_err(failed)?;
    writer.flush().map_err(failed)?;
    writer.get_ref().sync_all().map_err(failed)?;
    Ok(())
}

/// Atomically publish a completed staging directory to `output`.
pub(crate) fn publish_staged(
    staging: tempfile::TempDir,
    output: &Path,
) -> Result<(), SeparationError> {
    if output.symlink_metadata().is_ok() {
        return Err(SeparationError::OutputExists(output.to_path_buf()));
    }
    fs::rename(staging.path(), output).map_err(failed)?;
    let _ = staging.keep();
    Ok(())
}

pub(crate) fn failed(error: impl fmt::Display) -> SeparationError {
    SeparationError::Failed(error.to_string())
}
