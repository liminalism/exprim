//! JBIG2 Encoder in Rust
//!
//! This crate provides functionality to encode binary images into the JBIG2 format.
//! It supports both standalone JBIG2 files and PDF-embedded fragments with proper
//! global dictionary handling.
//!
//! The binding-neutral entry points are [`BilevelImage`] (the caller's pixels
//! in any common layout), [`EncodeOptions`] / [`Preset`] and
//! [`DocumentEncoder`]. The C ABI (`jbig2enc-ffi`) and the Python wheel are
//! thin translations of them.

// Re-export commonly used types
pub use ndarray::Array2;

/// The crate version, for bindings that report the codec they link.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The broad class of a [`Jbig2Error`]: stable across releases, so bindings
/// can map it to their own status codes or exception types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg(feature = "encode")]
pub enum ErrorKind {
    /// The image or its buffer was invalid: dimensions, stride, length.
    InvalidInput,
    /// The configuration is not one the encoder accepts.
    InvalidConfig,
    /// The output would exceed a configured `DecoderResourceLimits` budget.
    ResourceLimit,
    /// Encoding itself failed.
    Encode,
}

/// Errors that can occur during JBIG2 encoding
///
/// The variant set is the one 0.6.2 published, so a downstream exhaustive
/// `match` keeps compiling. Invalid input, an invalid configuration and a
/// resource-limit refusal are [`Jbig2Error::EncodingFailed`] with a fixed
/// message prefix; [`Jbig2Error::kind`] classifies them.
#[derive(Debug)]
#[cfg(feature = "encode")]
pub enum Jbig2Error {
    /// Input buffer size mismatch
    BufferSizeMismatch {
        expected: usize,
        actual: usize,
        width: u32,
        height: u32,
        ratio: f64,
    },

    /// Buffer too small for operation
    BufferTooSmall { expected: usize, actual: usize },

    /// Array shape error during conversion
    ArrayShapeError { source: ndarray::ShapeError },

    /// Encoding failed
    EncodingFailed { message: String },

    /// Dictionary creation failed  
    DictionaryFailed { message: String },

    /// Packed binary data detected when unpacked expected
    PackedDataDetected,

    /// Stream count mismatch
    StreamCountMismatch { expected: usize, actual: usize },

    /// Segment writing failed
    SegmentWriteFailed {
        segment_type: String,
        message: String,
    },
}

#[cfg(feature = "encode")]
impl std::fmt::Display for Jbig2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Jbig2Error::BufferSizeMismatch {
                expected,
                actual,
                width,
                height,
                ratio,
            } => {
                write!(
                    f,
                    "Input buffer size mismatch: expected {}, got {} for {}x{} image (ratio: {:.3})",
                    expected, actual, width, height, ratio
                )
            }
            Jbig2Error::BufferTooSmall { expected, actual } => {
                write!(f, "Buffer too small: expected {}, got {}", expected, actual)
            }
            Jbig2Error::ArrayShapeError { source } => {
                write!(f, "Array shape error: {}", source)
            }
            Jbig2Error::EncodingFailed { message } => {
                write!(f, "Encoding failed: {}", message)
            }
            Jbig2Error::DictionaryFailed { message } => {
                write!(f, "Dictionary creation failed: {}", message)
            }
            Jbig2Error::PackedDataDetected => {
                write!(
                    f,
                    "Input appears to be packed binary data (1 bit per pixel), but JBIG2 encoder expects unpacked data (1 byte per pixel)"
                )
            }
            Jbig2Error::StreamCountMismatch { expected, actual } => {
                write!(
                    f,
                    "Expected {} stream(s) for single image encoding, got {}",
                    expected, actual
                )
            }
            Jbig2Error::SegmentWriteFailed {
                segment_type,
                message,
            } => {
                write!(f, "Failed to write {} segment: {}", segment_type, message)
            }
        }
    }
}

#[cfg(feature = "encode")]
impl Jbig2Error {
    /// The broad class of this error.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Jbig2Error::BufferSizeMismatch { .. }
            | Jbig2Error::BufferTooSmall { .. }
            | Jbig2Error::ArrayShapeError { .. }
            | Jbig2Error::PackedDataDetected => ErrorKind::InvalidInput,
            Jbig2Error::EncodingFailed { message } => classify_failure(message),
            Jbig2Error::DictionaryFailed { .. }
            | Jbig2Error::StreamCountMismatch { .. }
            | Jbig2Error::SegmentWriteFailed { .. } => ErrorKind::Encode,
        }
    }

    /// The image or its buffer was invalid (dimensions, stride, length).
    pub(crate) fn invalid_input(message: impl std::fmt::Display) -> Self {
        Jbig2Error::EncodingFailed {
            message: format!("{INVALID_INPUT_PREFIX}{message}"),
        }
    }

    /// The configuration is not one the encoder accepts.
    pub(crate) fn invalid_config(message: impl std::fmt::Display) -> Self {
        Jbig2Error::EncodingFailed {
            message: format!("{INVALID_CONFIG_PREFIX}{message}"),
        }
    }

    /// The output would exceed a configured decoder resource budget.
    pub(crate) fn resource_limit(message: impl std::fmt::Display) -> Self {
        Jbig2Error::EncodingFailed {
            message: format!("{RESOURCE_LIMIT_PREFIX}{message}"),
        }
    }
}

// These classes have no variant of their own: adding one to the exhaustive
// 0.6.2 enum would break downstream matches, so 0.6.x tags the message instead.
// Only the constructors above write these prefixes.
#[cfg(feature = "encode")]
const INVALID_INPUT_PREFIX: &str = "invalid input: ";
#[cfg(feature = "encode")]
const INVALID_CONFIG_PREFIX: &str = "invalid configuration: ";
#[cfg(feature = "encode")]
const RESOURCE_LIMIT_PREFIX: &str = "resource limit exceeded: ";

#[cfg(feature = "encode")]
fn classify_failure(message: &str) -> ErrorKind {
    if message.starts_with(INVALID_INPUT_PREFIX) {
        return ErrorKind::InvalidInput;
    }
    if message.starts_with(INVALID_CONFIG_PREFIX) {
        return ErrorKind::InvalidConfig;
    }
    if message.starts_with(RESOURCE_LIMIT_PREFIX) {
        return ErrorKind::ResourceLimit;
    }
    ErrorKind::Encode
}

#[cfg(feature = "encode")]
impl std::error::Error for Jbig2Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Jbig2Error::ArrayShapeError { source } => Some(source),
            _ => None,
        }
    }
}

#[cfg(feature = "encode")]
impl From<ndarray::ShapeError> for Jbig2Error {
    fn from(source: ndarray::ShapeError) -> Self {
        Jbig2Error::ArrayShapeError { source }
    }
}

// Module declarations: the crate is split into an encoder half, a decoder
// half, and shared protocol definitions (see jbig2dec-gaps-plan.md, Gap A).
// `shared` is unconditional; `encode`/`decode` are feature-gated so the PDF
// renderer can depend on the decoder alone.
#[cfg(feature = "decode")]
pub mod decode;
#[cfg(feature = "encode")]
pub mod encode;
pub mod shared;

// Compatibility re-exports of the historical top-level module paths, so
// existing users (`jbig2enc_rust::jbig2arith::...`) keep compiling after the
// Phase 0 module rename (Gap A). Remove once dependents migrate to the
// `encode::` paths.
#[cfg(feature = "encode")]
// Deprecated since 0.6.3 (its items carry the attribute; one on a `use` is
// inert): a duplicate of the crate-root API. Removed in 0.7.
pub use encode::api as jbig2;
#[cfg(feature = "encode")]
pub use encode::arith as jbig2arith;
#[cfg(feature = "symboldict")]
pub use encode::cc as jbig2cc;
#[cfg(feature = "encode")]
pub use encode::classify as jbig2classify;
#[cfg(feature = "encode")]
pub use encode::comparator as jbig2comparator;
#[cfg(feature = "encode")]
pub use encode::context as jbig2context;
#[cfg(feature = "encode")]
pub use encode::cost as jbig2cost;
#[cfg(feature = "encode")]
pub use encode::document as jbig2enc;
#[cfg(feature = "encode")]
pub use encode::halftone as jbig2halftone;
#[cfg(feature = "encode")]
pub use encode::shared as jbig2shared;
#[cfg(feature = "encode")]
pub(crate) use encode::simd as jbig2simd;
#[cfg(feature = "encode")]
pub use encode::structs as jbig2structs;
#[cfg(feature = "encode")]
pub use encode::sym as jbig2sym;
#[cfg(feature = "encode")]
pub use encode::unify as jbig2unify;

// Re-export the main encode functions and config
#[cfg(feature = "encode")]
pub use crate::jbig2arith::Jbig2ArithCoder;
#[cfg(feature = "encode")]
pub use encode::document::ResourceLimitExceeded;
#[cfg(feature = "encode")]
pub use encode::facade::{
    BilevelImage, DocumentEncoder, EncodeOptions, HalftoneOptions, HalftonePreset, HalftoneScreen,
    PixelLayout, Preset, ToneCurve, encode_halftone_gray8,
};
#[cfg(feature = "symboldict")]
pub use jbig2cc::{BBox, CC, CCImage, Run, analyze_page, extract_symbols_for_jbig2};
#[cfg(feature = "encode")]
pub use jbig2enc::{
    DecoderResourceLimits, DocumentResourceMetrics, EncodedPdfGroup, PageResourceMetrics,
    PdfGroupEncoder, PdfGroupOptions, PdfSplitOutput, encode_document,
};
#[cfg(feature = "encode")]
pub use jbig2structs::{Jbig2Config, PdfDictionaryPolicy};
pub use shared::bitmap::{BufferLayoutError, MonoBitmap, Polarity};

#[cfg(all(test, feature = "encode"))]
use jbig2enc::Jbig2Encoder;
#[cfg(feature = "encode")]
use jbig2sym::binary_pixels_to_bitimage;
use std::env;

/// Result of JBIG2 encoding with separate global and page data for PDF embedding
#[derive(Debug, Clone)]
#[cfg(feature = "encode")]
pub struct Jbig2EncodeResult {
    /// Global dictionary data (if any) - should be stored as separate PDF object
    pub global_data: Option<Vec<u8>>,
    /// Page-specific data - the actual image stream
    pub page_data: Vec<u8>,
}

/// Context for JBIG2 encoding operations
#[derive(Debug, Clone)]
#[cfg(feature = "encode")]
pub struct Jbig2Context {
    /// The underlying configuration
    config: Jbig2Config,
    pdf_mode: bool,
}

#[cfg(feature = "encode")]
impl Default for Jbig2Context {
    fn default() -> Self {
        Self {
            config: Jbig2Config::default(),
            pdf_mode: false,
        }
    }
}

#[cfg(feature = "encode")]
impl Jbig2Context {
    /// Create a new context with default values
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new context with specified PDF mode
    pub fn with_pdf_mode(pdf_mode: bool) -> Self {
        Self {
            config: Jbig2Config::default(),
            pdf_mode,
        }
    }

    /// Create a new context with custom configuration
    pub fn with_config(config: Jbig2Config, pdf_mode: bool) -> Self {
        Self { config, pdf_mode }
    }

    /// Create a new context with lossless configuration (no symbol dictionaries)
    /// This is useful for PDF embedding when symbol dictionaries cause display issues
    pub fn with_lossless_config(pdf_mode: bool) -> Self {
        Self {
            config: Jbig2Config::lossless(),
            pdf_mode,
        }
    }

    /// Get the PDF mode setting
    pub fn get_pdf_mode(&self) -> bool {
        self.pdf_mode
    }

    /// Get the symbol mode setting
    pub fn get_symbol_mode(&self) -> bool {
        self.config.symbol_mode
    }

    /// Get the DPI setting
    pub fn get_dpi(&self) -> u32 {
        if self.config.generic.dpi == 0 {
            300
        } else {
            self.config.generic.dpi
        }
    }
}

/// Main encoding function that handles both standalone and PDF fragment modes
///
/// This function encodes a single binary image into JBIG2 format. When PDF mode is enabled,
/// it returns separate global dictionary and page data that can be properly embedded in PDF.
///
/// # Arguments
/// * `input` - Binary image data (0/1 values)
/// * `width` - Image width in pixels
/// * `height` - Image height in pixels
/// * `pdf_mode` - Whether to create PDF fragments (true) or standalone file (false)
///
/// # Returns
/// A `Jbig2EncodeResult` containing separate global and page data for PDF embedding,
/// or combined data for standalone files.
#[cfg(feature = "encode")]
pub fn encode_single_image(
    input: &[u8],
    width: u32,
    height: u32,
    pdf_mode: bool,
) -> Result<Jbig2EncodeResult, Jbig2Error> {
    let bitimage = validate_and_build_bitimage(input, width, height)?;
    encode_single_bitimage(bitimage, Jbig2Context::with_pdf_mode(pdf_mode))
}

/// Encodes a single binary image into JBIG2 format with custom configuration.
///
/// This function allows specifying custom JBIG2 configurations for symbol encoding.
///
/// # Arguments
/// * `input` - Binary image data (0/1 values)
/// * `width` - Image width in pixels
/// * `height` - Image height in pixels
/// * `context` - JBIG2 encoding context with configuration
///
/// # Returns
/// A `Jbig2EncodeResult` containing separate global and page data for PDF embedding,
/// or combined data for standalone files.
#[cfg(feature = "encode")]
pub fn encode_single_image_with_config(
    input: &[u8],
    width: u32,
    height: u32,
    context: Jbig2Context,
) -> Result<Jbig2EncodeResult, Jbig2Error> {
    let bitimage = validate_and_build_bitimage(input, width, height)?;
    encode_single_bitimage(bitimage, context)
}

/// Encodes a single binary image into JBIG2 format using lossless configuration.
///
/// This function forces symbol_mode = false to create standalone JBIG2 streams
/// without global dictionaries, which can resolve PDF display issues.
///
/// # Arguments
/// * `input` - Binary image data (0/1 values)
/// * `width` - Image width in pixels
/// * `height` - Image height in pixels
/// * `pdf_mode` - Whether to create PDF fragments (true) or standalone file (false)
///
/// # Returns
/// A `Jbig2EncodeResult` containing page data without global dictionary
#[cfg(feature = "encode")]
pub fn encode_single_image_lossless(
    input: &[u8],
    width: u32,
    height: u32,
    pdf_mode: bool,
) -> Result<Jbig2EncodeResult, Jbig2Error> {
    let bitimage = validate_and_build_bitimage(input, width, height)?;
    encode_single_bitimage(bitimage, Jbig2Context::with_lossless_config(pdf_mode))
}

/// Encodes a multi-page document for PDF embedding, sharing one symbol
/// dictionary across every page.
///
/// PDF readers expect multi-page JBIG2 content as a single `JBIG2Globals`
/// object (the shared symbol dictionary) referenced by each page's separate
/// `/JBIG2Decode` stream. Producing that layout requires every page to be
/// planned and serialized by the *same* encoder instance so that the symbol
/// indices referenced by each page's text regions line up with the shared
/// dictionary's symbol table — building the dictionary and the page streams
/// from independent encoders silently desyncs those indices and produces
/// undecodable pages (solid black/white, decoder errors, etc.).
///
/// # Arguments
/// * `images` - the page images, in document order
/// * `config` - encoder configuration; `symbol_mode` controls whether a
///   shared global dictionary is produced at all (when disabled, every page
///   is encoded as an independent generic region and `global_segments` is
///   `None`)
///
/// # Returns
/// A [`PdfSplitOutput`] with the optional global dictionary segment plus one
/// page stream per input image, ready to embed directly.
#[cfg(feature = "encode")]
pub fn encode_document_pdf_split(
    images: &[Array2<u8>],
    config: &Jbig2Config,
) -> Result<PdfSplitOutput, Jbig2Error> {
    let mut encoder = DocumentEncoder::new(legacy_config(config))?;
    for image in images {
        let bitimage = jbig2sym::array_to_bitimage(image).map_err(Jbig2Error::invalid_input)?;
        encoder.add_bit_image(bitimage)?;
    }
    encoder.finish_pdf()
}

/// The pre-0.6.3 entry points silently dropped refinement without symbol
/// coding, where [`DocumentEncoder`] refuses it; keep their behaviour.
#[cfg(feature = "encode")]
fn legacy_config(config: &Jbig2Config) -> Jbig2Config {
    let mut config = config.clone();
    if !config.symbol_mode {
        config.refine = false;
        config.text_refine = false;
    }
    config
}

#[cfg(feature = "encode")]
fn validate_and_build_bitimage(
    input: &[u8],
    width: u32,
    height: u32,
) -> Result<jbig2sym::BitImage, Jbig2Error> {
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| Jbig2Error::EncodingFailed {
            message: "image dimensions overflow the platform address space".to_string(),
        })?;
    if input.len() != expected_len {
        let packed_size = expected_len.div_ceil(8);
        if input.len() == packed_size {
            return Err(Jbig2Error::PackedDataDetected);
        }

        return Err(Jbig2Error::BufferSizeMismatch {
            expected: expected_len,
            actual: input.len(),
            width,
            height,
            ratio: if expected_len == 0 {
                0.0
            } else {
                input.len() as f64 / expected_len as f64
            },
        });
    }

    binary_pixels_to_bitimage(&input[..expected_len], width as usize, height as usize)
        .map_err(|message| Jbig2Error::EncodingFailed { message })
}

#[cfg(feature = "encode")]
fn encode_single_bitimage(
    bitimage: jbig2sym::BitImage,
    ctx: Jbig2Context,
) -> Result<Jbig2EncodeResult, Jbig2Error> {
    let mut encoder = DocumentEncoder::new(legacy_config(&ctx.config))?;
    encoder.add_bit_image(bitimage)?;

    if ctx.get_pdf_mode() {
        // PDF embedding must use the same planning/serialization as tests/pdf_variants:
        // one encoder, flush_pdf_split() → globals stream + page stream with matching
        // segment references. The previous approach (dict_only().flush_dict() on one
        // encoder + flush() on a second) paired unrelated streams and broke decoders
        // (solid black/white pages, etc.).
        let split = encoder.finish_pdf()?;
        let actual = split.page_streams.len();
        let mut streams = split.page_streams.into_iter();
        match (streams.next(), streams.next()) {
            (Some(page_data), None) => Ok(Jbig2EncodeResult {
                global_data: split.global_segments,
                page_data,
            }),
            _ => Err(Jbig2Error::StreamCountMismatch {
                expected: 1,
                actual,
            }),
        }
    } else {
        Ok(Jbig2EncodeResult {
            global_data: None,
            page_data: encoder.finish_file()?,
        })
    }
}

/// Get the version string for the crate
pub fn get_version() -> String {
    let enc_version = option_env!("JBIG2ENC_VERSION").unwrap_or("unknown");
    format!(
        "jbig2-rs {}, jbig2enc {}",
        env!("CARGO_PKG_VERSION"),
        enc_version
    )
}

/// Get the build information string
pub fn get_build_info() -> String {
    let build_ts = option_env!("VERGEN_BUILD_TIMESTAMP").unwrap_or("unknown");
    let build_type = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    format!("{} (built with {})", build_ts, build_type)
}

/// Human-readable diagnostics for the active JBIG2 acceleration paths.
///
/// The portable SIMD comparator is compiled in unconditionally through `wide`.
/// Rayon-backed planner/serializer helpers are controlled by the `parallel`
/// Cargo feature.
pub fn active_backend_info() -> String {
    let parallel = if cfg!(feature = "parallel") {
        "rayon"
    } else {
        "serial"
    };
    format!("portable-simd=wide, parallel={parallel}")
}

#[cfg(all(test, feature = "encode"))]
mod api_validation_tests {
    use super::*;

    #[test]
    fn unpacked_input_length_must_match_exactly() {
        let err = encode_single_image(&[0, 1, 0, 1, 0], 2, 2, false).unwrap_err();
        assert!(matches!(
            err,
            Jbig2Error::BufferSizeMismatch {
                expected: 4,
                actual: 5,
                ..
            }
        ));
    }

    #[test]
    fn zero_sized_images_are_rejected() {
        let err = encode_single_image(&[], 0, 0, false).unwrap_err();
        assert!(matches!(err, Jbig2Error::EncodingFailed { .. }));
    }

    #[test]
    fn invalid_direct_encoder_config_is_fallible_not_panicking() {
        let mut config = Jbig2Config::default();
        config.symbol_mode = false;
        config.refine = true;
        assert!(Jbig2Encoder::try_new(&config).is_err());
        let mut encoder = Jbig2Encoder::new(&config);
        let image = jbig2sym::BitImage::new(1, 1).unwrap();
        assert!(encoder.add_page_bitimage(image).is_err());
    }
}
