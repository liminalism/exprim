//! In-memory approximate soft proof.
//!
//! This mirrors the `print-cli` proof math for the base RGB surface: Exprim
//! renders the page to sRGB RGB8, the source is transformed forward through the
//! press profile to press device values, and those are mapped back to the
//! display appearance with either a paper (absolute) or relative intent. Both
//! transforms are compiled once and run at 16-bit precision; the result is
//! returned as RGB8 with its dimensions and the document, source, press and
//! display identities.
//!
//! The proof is explicitly approximate: spot inks and plate overprint are not
//! simulated, so it is a preview, never a measurement.

use exprim_color::cmm::{ColorManagementModule, Intent, production_backend};
use exprim_core::RenderReport;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;
use std::sync::Arc;

use crate::proof_session::{ProofConfig, ProofSession};
use crate::{ArgumentError, Cancellation, Error, PrintDocument, SourceIdentity};

/// Largest proof raster this surface will allocate, in pixels.
pub const MAX_PROOF_PIXELS: usize = 16_000_000;

/// Highest accepted resolution for a proof.
pub const MAX_PROOF_DPI: u32 = 1200;

/// Transfer encoding identifier recorded in [`ProofProvenance`].
pub const DISPLAY_ICC_ENCODED: &str = "display_icc_encoded";

/// Pixel encoding for soft-proof and plate-proof raster buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProofFormat {
    /// Interleaved 8-bit unsigned RGB (`width * height * 3` bytes).
    #[default]
    Rgb8,
    /// Interleaved 16-bit unsigned RGB (`width * height * 3` `u16` samples),
    /// preserving the full 16-bit output of `color-cmm` without rounding loss.
    Rgb16,
    /// Interleaved IEEE 754-2008 binary16 (`f16`) bit patterns stored in `u16`
    /// (`width * height * 3` `u16` samples, normalized `[0.0, 1.0]` in the
    /// attached display ICC profile's encoding).
    RgbF16,
}

impl ProofFormat {
    /// Bytes per interleaved RGB pixel in host byte order.
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb8 => 3,
            Self::Rgb16 | Self::RgbF16 => 6,
        }
    }

    /// Stable snake_case identifier matching serde output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rgb8 => "rgb8",
            Self::Rgb16 => "rgb16",
            Self::RgbF16 => "rgb_f16",
        }
    }
}

/// Owned interleaved RGB pixel storage in one of the supported proof formats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofPixels {
    Rgb8(Vec<u8>),
    Rgb16(Vec<u16>),
    /// Raw IEEE-754 binary16 bit patterns in host `u16` representation.
    RgbF16(Vec<u16>),
}

impl ProofPixels {
    /// Format of the stored pixel samples.
    pub fn format(&self) -> ProofFormat {
        match self {
            Self::Rgb8(_) => ProofFormat::Rgb8,
            Self::Rgb16(_) => ProofFormat::Rgb16,
            Self::RgbF16(_) => ProofFormat::RgbF16,
        }
    }

    /// Total number of raw bytes in host byte order.
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Rgb8(samples) => samples.len(),
            Self::Rgb16(samples) | Self::RgbF16(samples) => samples.len().saturating_mul(2),
        }
    }

    /// Borrow RGB8 bytes when this buffer uses [`ProofFormat::Rgb8`].
    pub fn as_rgb8(&self) -> Option<&[u8]> {
        match self {
            Self::Rgb8(samples) => Some(samples),
            Self::Rgb16(_) | Self::RgbF16(_) => None,
        }
    }

    /// Borrow RGB16 samples when this buffer uses [`ProofFormat::Rgb16`].
    pub fn as_rgb16(&self) -> Option<&[u16]> {
        match self {
            Self::Rgb16(samples) => Some(samples),
            Self::Rgb8(_) | Self::RgbF16(_) => None,
        }
    }

    /// Borrow IEEE-754 binary16 bit patterns when this buffer uses
    /// [`ProofFormat::RgbF16`].
    pub fn as_rgb_f16(&self) -> Option<&[u16]> {
        match self {
            Self::RgbF16(samples) => Some(samples),
            Self::Rgb8(_) | Self::Rgb16(_) => None,
        }
    }

    /// Copy raw interleaved pixel bytes in host byte order into `out`.
    ///
    /// Returns `Some(written)` on success, or `None` if `out.len() < self.byte_len()`.
    pub fn write_host_bytes(&self, out: &mut [u8]) -> Option<usize> {
        let required = self.byte_len();
        if out.len() < required {
            return None;
        }
        match self {
            Self::Rgb8(samples) => {
                out[..required].copy_from_slice(samples);
            }
            Self::Rgb16(samples) | Self::RgbF16(samples) => {
                for (dst, &sample) in out[..required]
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(samples)
                {
                    *dst = sample.to_ne_bytes();
                }
            }
        }
        Some(required)
    }

    /// Copy big-endian 16-bit RGB samples (for PNG §7.2 16-bit image data) when
    /// this buffer uses [`ProofFormat::Rgb16`].
    pub fn to_rgb16_be_bytes(&self) -> Option<Vec<u8>> {
        let samples = self.as_rgb16()?;
        let mut bytes = Vec::with_capacity(samples.len().saturating_mul(2));
        for &sample in samples {
            bytes.extend_from_slice(&sample.to_be_bytes());
        }
        Some(bytes)
    }
}

/// Serializable provenance attached to [`ProofBuffer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProofProvenance {
    /// Identity of the source PDF the proof was rendered from.
    pub document: SourceIdentity,
    /// One-based page number.
    pub page: u32,
    pub dpi: u32,
    pub mode: ProofMode,
    pub press_intent: ProofIntent,
    pub bpc: bool,
    pub format: ProofFormat,
    /// Encoding semantics of the RGB channels (`"display_icc_encoded"`).
    pub transfer_encoding: &'static str,
    /// Backend that produced the proof transforms.
    pub backend: String,
    /// SHA-256 of the source RGB ICC profile.
    pub source_sha256: String,
    pub press_sha256: String,
    pub display_sha256: String,
    /// Always true: spot inks and overprint are not simulated.
    pub approximate: bool,
}

/// Approximate soft proof of one page in [`ProofFormat::Rgb8`],
/// [`ProofFormat::Rgb16`], or [`ProofFormat::RgbF16`], carrying its attached
/// display ICC bytes and full provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofBuffer {
    pub width: u32,
    pub height: u32,
    pub pixels: ProofPixels,
    /// Exact display ICC profile bytes used to encode `pixels` (caller-supplied
    /// or built-in sRGB).
    pub display_icc: Arc<[u8]>,
    pub provenance: ProofProvenance,
}

impl ProofBuffer {
    pub fn dimensions(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    pub fn format(&self) -> ProofFormat {
        self.pixels.format()
    }

    pub fn row_stride_bytes(&self) -> usize {
        (self.width as usize).saturating_mul(self.format().bytes_per_pixel())
    }

    pub fn byte_len(&self) -> usize {
        self.pixels.byte_len()
    }
}

/// How press values are mapped to the display appearance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProofMode {
    /// Simulate the paper white (absolute colorimetric appearance).
    Paper,
    /// Keep the media-relative appearance.
    Relative,
}

impl ProofMode {
    pub(crate) fn appearance_intent(self) -> Intent {
        match self {
            Self::Paper => Intent::AbsoluteColorimetric,
            Self::Relative => Intent::RelativeColorimetric,
        }
    }
}

/// Caller-selected press intent for the forward transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProofIntent {
    Perceptual,
    Relative,
    Saturation,
    Absolute,
}

impl ProofIntent {
    pub(crate) fn intent(self) -> Intent {
        match self {
            Self::Perceptual => Intent::Perceptual,
            Self::Relative => Intent::RelativeColorimetric,
            Self::Saturation => Intent::Saturation,
            Self::Absolute => Intent::AbsoluteColorimetric,
        }
    }
}

/// Everything one approximate proof needs.
///
/// The caller owns the ICC bytes; they only have to outlive the call. The
/// display profile defaults to sRGB when absent.
#[derive(Debug, Clone)]
pub struct ProofRequest<'a> {
    /// Output-class press ICC profile bytes.
    pub press: &'a [u8],
    /// RGB display ICC profile bytes; `None` selects sRGB.
    pub display: Option<&'a [u8]>,
    /// One-based page number.
    pub page: NonZeroU32,
    pub dpi: NonZeroU32,
    pub mode: ProofMode,
    pub intent: ProofIntent,
    /// Black point compensation for the forward transform.
    pub bpc: bool,
    pub cancellation: Cancellation,
}

impl<'a> ProofRequest<'a> {
    pub fn new(press: &'a [u8], page: NonZeroU32, dpi: NonZeroU32) -> Self {
        Self {
            press,
            display: None,
            page,
            dpi,
            mode: ProofMode::Paper,
            intent: ProofIntent::Relative,
            bpc: false,
            cancellation: Cancellation::default(),
        }
    }

    pub fn with_display(mut self, display: &'a [u8]) -> Self {
        self.display = Some(display);
        self
    }

    pub fn with_mode(mut self, mode: ProofMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_intent(mut self, intent: ProofIntent) -> Self {
        self.intent = intent;
        self
    }

    pub fn with_bpc(mut self, bpc: bool) -> Self {
        self.bpc = bpc;
        self
    }

    pub fn with_cancellation(mut self, cancellation: Cancellation) -> Self {
        self.cancellation = cancellation;
        self
    }
}

/// The approximate proof of one page as an RGB8 surface.
#[derive(Debug, Clone, Serialize)]
pub struct ProofImage {
    pub width: u32,
    pub height: u32,
    /// Row-major RGB8 samples, `width * height * 3` bytes.
    pub rgb8: Vec<u8>,
    /// Identity of the source PDF the proof was rendered from.
    pub document: SourceIdentity,
    /// One-based page number.
    pub page: u32,
    pub dpi: u32,
    pub mode: ProofMode,
    pub press_intent: ProofIntent,
    pub bpc: bool,
    /// Backend that produced the proof transforms.
    pub backend: String,
    /// SHA-256 of the source RGB ICC profile.
    ///
    /// Named `source_sha256` for parity with the CLI's proof report, where the
    /// source is the assumed sRGB profile.
    pub source_sha256: String,
    pub press_sha256: String,
    pub display_sha256: String,
    /// Always true: spot inks and overprint are not simulated.
    pub approximate: bool,
}

impl ProofImage {
    pub fn dimensions(&self) -> [u32; 2] {
        [self.width, self.height]
    }
}

impl PrintDocument {
    /// Render one page and map it to the display appearance in memory.
    ///
    /// The page is addressed from one. Dimensions are bounded by
    /// [`MAX_PROOF_PIXELS`], resolution by [`MAX_PROOF_DPI`], and cancellation
    /// is checked before rendering, after rendering and between chunks against
    /// both the request token and the document's own token.
    pub fn proof(&self, request: &ProofRequest<'_>) -> Result<ProofImage, Error> {
        self.proof_with_report(request).map(|(image, _)| image)
    }

    /// [`Self::proof`], with a [`RenderReport`] of any content dropped while
    /// rendering the page.
    pub fn proof_with_report(
        &self,
        request: &ProofRequest<'_>,
    ) -> Result<(ProofImage, RenderReport), Error> {
        let config = ProofConfig::of(request);
        // The one-shot form compiles everything it needs for a single page.
        let mut session = ProofSession::new(self, config, request.press, request.display)?;
        session.proof_page_with_report(request.page, &request.cancellation)
    }
}

/// Select the production CMM backend for proofing.
///
/// The pure-Rust `Native` backend supports both `ProofMode::Paper`
/// (`AbsoluteColorimetric`) and ISO 18619 black point compensation without
/// requiring the optional `oracle-lcms` feature.
pub(crate) fn engine(
    _mode: ProofMode,
    _bpc: bool,
) -> Result<&'static dyn ColorManagementModule, Error> {
    Ok(production_backend())
}

/// Check the request token before expensive work.
#[cfg(feature = "separation")]
pub(crate) fn check_cancellation(cancellation: &Cancellation) -> Result<(), Error> {
    if cancellation.is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// Bound a raster's pixel count before any allocation.
pub(crate) fn bounded_pixels(width: u32, height: u32) -> Result<usize, Error> {
    (width as usize)
        .checked_mul(height as usize)
        .filter(|&pixels| pixels > 0 && pixels <= MAX_PROOF_PIXELS)
        .ok_or_else(|| {
            Error::Limit(
                ArgumentError::ProofTooLarge {
                    max: MAX_PROOF_PIXELS,
                }
                .to_string(),
            )
        })
}

/// Classify an ICC parse failure by the profile it came from.
pub(crate) fn profile_error(role: &'static str, error: &exprim_color::icc::Error) -> Error {
    match error {
        exprim_color::icc::Error::Limit => {
            Error::Limit(ArgumentError::ProofProfileTooLarge.to_string())
        }
        other => Error::InvalidArgument(ArgumentError::ProofBytes {
            role,
            reason: proof_icc_reason(other),
        }),
    }
}

/// Stable short reason for an ICC parse failure.
fn proof_icc_reason(error: &exprim_color::icc::Error) -> &'static str {
    match error {
        exprim_color::icc::Error::Truncated => "truncated",
        exprim_color::icc::Error::Header => "header",
        exprim_color::icc::Error::Version(_) => "version",
        exprim_color::icc::Error::Limit => "size",
        exprim_color::icc::Error::Directory => "tag directory",
        exprim_color::icc::Error::Duplicate => "duplicate tag",
        exprim_color::icc::Error::Overlap => "overlapping tags",
        exprim_color::icc::Error::Payload(_) => "tag payload",
    }
}

/// Classify a transform compile or apply failure.
pub(crate) fn transform_error(stage: &'static str, error: &exprim_color::cmm::Error) -> Error {
    match error {
        exprim_color::cmm::Error::Unsupported(reason) => {
            Error::Unsupported(crate::UnsupportedFeature {
                operation: None,
                reason: format!("{stage} transform: {reason}"),
            })
        }
        exprim_color::cmm::Error::Backend(reason) => {
            Error::Document(format!("{stage} transform: {reason}"))
        }
        exprim_color::cmm::Error::SampleLength => {
            Error::Document(format!("{stage} transform: sample length"))
        }
    }
}
