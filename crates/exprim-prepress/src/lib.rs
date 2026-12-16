//! Static PDF colour inventory, print preflight, soft proofing, and bounded
//! native plate separation backed by `exprim-core` and `exprim-color`.

#![forbid(unsafe_code)]

mod document;
#[cfg(feature = "proof")]
pub mod export;
#[cfg(feature = "proof")]
pub mod f16;
mod inventory;
pub mod jp2_color;
pub mod native_plates;
#[cfg(feature = "separation")]
pub mod plate_proof;
pub mod plates;
mod profile;
#[cfg(feature = "proof")]
pub mod proof;
#[cfg(feature = "proof")]
pub mod proof_session;
mod reproduction;
mod rules;
#[cfg(feature = "separation")]
pub mod separation;

#[cfg(feature = "separation")]
pub use document::CompositedTacOptions;
#[cfg(feature = "separation")]
pub(crate) use document::TempPdfSnapshot;
#[allow(unused_imports)]
pub(crate) use document::hex;
pub use document::{
    ABI_MINOR_VERSION, ABI_VERSION, ArgumentError, Cancellation, DEFAULT_STRIP_BUDGET, DocumentRef,
    EngineIdentity, Error, InspectionEnvelope, MAX_PDF_BYTES, MAX_RULES_BYTES, Operation,
    OperationEnvelope, PreflightEnvelope, PreflightRequest, PreparedPlates, PrintDocument,
    ProfileIdentity, ProfileSource, ReportEnvelope, SCHEMA_VERSION, SourceIdentity,
    UnsupportedFeature, inspect_json, preflight, preflight_json,
};
#[cfg(feature = "proof")]
pub use export::{ExportJob, ExportMetrics, ExportOutcome, ExportReport, ExportWorker};
pub use inventory::{
    DrawInventory, IccSummary, InspectionReport, OutputIntentSummary, PageBoxes, PageInventory,
    PaintInventory, SpotColorant,
};
pub use jp2_color::NativeLinearSrgbTransform;
pub use native_plates::{NativePlateOptions, PixelDrawContribution};
pub use plates::{PlateBlendMode, PlateStrip};
pub use profile::{
    ColorRules, DocumentRules, FontRules, GeometryRules, ImageRules, InkRules, MAX_PROFILE_BYTES,
    PreflightProfile, ProfileError,
};
#[cfg(feature = "proof")]
pub use proof::{
    DISPLAY_ICC_ENCODED, MAX_PROOF_DPI, MAX_PROOF_PIXELS, ProofBuffer, ProofFormat, ProofImage,
    ProofIntent, ProofMode, ProofPixels, ProofProvenance, ProofRequest,
};
#[cfg(feature = "proof")]
pub use proof_session::{ProofConfig, ProofSession};
pub use reproduction::{
    ColorShift, RasterShift, ReproductionLocation, ReproductionReport, SimulationTarget,
};
pub use rules::{
    AttributedDraw, Finding, FindingAttribution, FindingCode, ObjectAttribution, PreflightReport,
    Severity, TacScope, preflight_document, preflight_with_simulation,
};

use exprim_core::{document::DocumentSnapshot, print_ir::PrintRetentionLimits};
use serde::Serialize;
use std::sync::{Arc, atomic::AtomicBool};

/// House profile for general digital print exports.
pub const DIGITAL_RGB_PROFILE: &str = include_str!("../profiles/digital-rgb-allowed.toml");

/// Bounded resources for the inspector.
#[derive(Debug, Clone)]
pub struct InspectLimits {
    /// Pages allowed in one report.
    pub max_pages: u32,
    /// Draws allowed across the report, including distinct tiling cells per page.
    pub max_draws: usize,
    /// Maximum number of stored preflight findings.
    pub max_findings: usize,
    /// Maximum number of entries visited when checking document actions.
    pub max_action_nodes: usize,
    /// Maximum number of distinct vector colour evaluations.
    pub max_unique_paints_evaluated: usize,
    /// Maximum number of pixels sampled per image.
    pub max_image_samples_per_xobject: usize,
    /// Total sample budget for all images.
    pub max_image_samples: usize,
    /// Total source pixels decoded by image codecs.
    pub max_codec_pixels: u64,
    /// Maximum number of source ICC profiles held in the transform cache.
    pub max_simulation_profiles: usize,
    /// Optional cooperative cancellation, checked between draws and pages.
    pub cancellation: Option<Arc<AtomicBool>>,
    /// Exprim's independent per-page print retention ceilings.
    pub retention: PrintRetentionLimits,
}

impl Default for InspectLimits {
    fn default() -> Self {
        Self {
            max_pages: 10_000,
            max_draws: 1_000_000,
            max_findings: 50_000,
            max_action_nodes: 500_000,
            max_unique_paints_evaluated: 65_536,
            max_image_samples_per_xobject: 16_384,
            max_image_samples: 262_144,
            max_codec_pixels: 64_000_000,
            max_simulation_profiles: 32,
            cancellation: None,
            retention: PrintRetentionLimits::default(),
        }
    }
}

impl InspectLimits {
    pub(crate) fn context(&self) -> exprim_core::document::ParseContext {
        let mut ctx = exprim_core::document::ParseContext::new();
        ctx.set_cancellation_flag(self.cancellation.clone());
        ctx
    }
}

/// Stable serialization of a PDF indirect object reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct ObjectRef {
    pub number: u32,
    pub generation: u16,
}

impl From<exprim_core::object::ObjectId> for ObjectRef {
    fn from(object: exprim_core::object::ObjectId) -> Self {
        Self {
            number: object.number,
            generation: object.generation,
        }
    }
}

/// Low-level PDF inspection and preflight error returned by the direct
/// [`inspect_document`], [`inspect_with_simulation`], [`preflight_document`],
/// and [`preflight_bytes`] entry points.
#[derive(Debug, thiserror::Error)]
pub enum InspectError {
    #[error(transparent)]
    Document(#[from] exprim_core::document::DocumentError),
    #[error(transparent)]
    Print(#[from] exprim_core::print_ir::PrintInspectionError),
    #[error(transparent)]
    Profile(#[from] ProfileError),
    #[error(transparent)]
    Icc(#[from] exprim_color::icc::Error),
    #[error(transparent)]
    Cmm(#[from] exprim_color::cmm::Error),
    #[error("PDF inspection limit exceeded: {0}")]
    Limit(&'static str),
    #[error("PDF finding has no usable indirect object")]
    MissingProvenance,
    #[error("PDF inspection cancelled")]
    Cancelled,
}

/// Inspect authored colour, output intents, and print graphics state in page
/// order. Geometry in the report is expressed in physical points.
pub fn inspect_document(
    document: &DocumentSnapshot,
    limits: &InspectLimits,
) -> Result<InspectionReport, InspectError> {
    inventory::inspect(document, limits)
}

/// Inspect with caller-selected press profile and CMM settings.
pub fn inspect_with_simulation(
    document: &DocumentSnapshot,
    target: &SimulationTarget<'_>,
    limits: &InspectLimits,
) -> Result<InspectionReport, InspectError> {
    inventory::inspect_with_simulation(document, target, limits)
}

/// Preflight a generated PDF using its byte stream at the integration boundary.
pub fn preflight_bytes(
    bytes: impl Into<Arc<[u8]>>,
    profile: &PreflightProfile,
    limits: &InspectLimits,
) -> Result<PreflightReport, InspectError> {
    let source = Arc::new(exprim_core::source::OwnedBytesSource::new(bytes));
    let document = DocumentSnapshot::open(
        source,
        exprim_core::document::DocumentLimits {
            max_pages: limits.max_pages,
            ..Default::default()
        },
    )?;
    preflight_document(&document, profile, limits)
}
