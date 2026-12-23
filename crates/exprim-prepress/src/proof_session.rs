//! Reusable typed proof sessions.
//!
//! [`ProofSession`] opens a document and compiles its ICC transforms once, then
//! proves any number of pages while reusing the render session, the compiled
//! forward/appearance transforms and the chunk scratch buffers. The one-shot
//! [`PrintDocument::proof`](crate::PrintDocument::proof) is the same code path
//! with a session that lives for exactly one page.
//!
//! Callers can choose [`ProofFormat::Rgb8`], [`ProofFormat::Rgb16`], or
//! [`ProofFormat::RgbF16`] via [`ProofConfig::with_format`] and retrieve typed
//! pixel buffers plus the exact display ICC profile bytes via
//! [`ProofSession::proof_page_buffer`].

use exprim_color::cmm::{Options, builtin, channels};
use exprim_color::icc::{Limits, Profile};
use exprim_core::{RasterPlane, RasterProduct, RenderReport, RenderSession};
use std::num::NonZeroU32;
use std::sync::Arc;

use crate::f16::build_u16_to_f16_lut;
use crate::proof::{
    DISPLAY_ICC_ENCODED, MAX_PROOF_DPI, ProofBuffer, ProofFormat, ProofImage, ProofIntent,
    ProofMode, ProofPixels, ProofProvenance, ProofRequest, bounded_pixels, engine, profile_error,
    transform_error,
};
use crate::{ArgumentError, Cancellation, DocumentRef, Error, PrintDocument};

/// Pixels converted per cancellation check.
const CHUNK_PIXELS: usize = 8192;

/// The immutable colour policy shared by every page of one proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProofConfig {
    pub mode: ProofMode,
    pub intent: ProofIntent,
    pub bpc: bool,
    /// Output resolution for every page of this session.
    pub dpi: NonZeroU32,
    /// Output pixel encoding (`Rgb8`, `Rgb16`, or `RgbF16`).
    pub format: ProofFormat,
}

impl ProofConfig {
    pub fn new(mode: ProofMode, intent: ProofIntent, bpc: bool, dpi: NonZeroU32) -> Self {
        Self {
            mode,
            intent,
            bpc,
            dpi,
            format: ProofFormat::Rgb8,
        }
    }

    pub fn with_format(mut self, format: ProofFormat) -> Self {
        self.format = format;
        self
    }

    pub(crate) fn of(request: &ProofRequest<'_>) -> Self {
        Self {
            mode: request.mode,
            intent: request.intent,
            bpc: request.bpc,
            dpi: request.dpi,
            format: ProofFormat::Rgb8,
        }
    }
}

/// One compiled ICC stage plus the identity of the profile it came from.
struct Compiled {
    transform: exprim_color::cmm::Transform,
    sha256: String,
}

/// A press-to-display proof pipeline compiled once for many pages.
pub struct ProofSession<'a> {
    document: DocumentRef<'a>,
    config: ProofConfig,
    render: RenderSession,
    forward: Compiled,
    appearance: Compiled,
    display_icc: Arc<[u8]>,
    f16_lut: Option<Box<[u16]>>,
    source_sha256: String,
    /// Output channels of the press space.
    press_channels: usize,
    /// Scratch buffers, sized once and reused for every chunk of every page.
    source_samples: Vec<u16>,
    press_samples: Vec<u16>,
    display_samples: Vec<u16>,
}

impl std::fmt::Debug for ProofSession<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProofSession")
            .field("config", &self.config)
            .field("press_channels", &self.press_channels)
            .field("source_sha256", &self.source_sha256)
            .finish_non_exhaustive()
    }
}

impl<'a> ProofSession<'a> {
    /// Open `document` and compile the transforms for `config`.
    ///
    /// Cancellation carried by the document is checked first; ICC parse and
    /// transform compile failures are classified exactly as the one-shot API
    /// classifies them.
    pub fn new(
        document: &'a PrintDocument,
        config: ProofConfig,
        press: &'a [u8],
        display: Option<&'a [u8]>,
    ) -> Result<Self, Error> {
        Self::open_with(DocumentRef::Borrowed(document), config, press, display)
    }

    /// Open a shared `Arc<PrintDocument>` and compile the transforms for
    /// `config`, producing a `'static` session handle without lifetime
    /// transmutation.
    pub fn from_shared(
        document: Arc<PrintDocument>,
        config: ProofConfig,
        press: &[u8],
        display: Option<&[u8]>,
    ) -> Result<ProofSession<'static>, Error> {
        ProofSession::open_with(DocumentRef::Shared(document), config, press, display)
    }

    fn open_with(
        document: DocumentRef<'a>,
        config: ProofConfig,
        press: &[u8],
        display: Option<&[u8]>,
    ) -> Result<Self, Error> {
        document.check_cancelled()?;
        let limits = Limits::default();
        let srgb_bytes = builtin("srgb").map_err(|error| Error::Document(error.to_string()))?;
        let source = Profile::parse(&srgb_bytes, &limits)
            .map_err(|error| profile_error("source RGB", &error))?;
        let press =
            Profile::parse(press, &limits).map_err(|error| profile_error("press", &error))?;
        let display_bytes = display.unwrap_or(&srgb_bytes);
        let screen = Profile::parse(display_bytes, &limits)
            .map_err(|error| profile_error("display", &error))?;
        if screen.space != *b"RGB " || press.class != *b"prtr" {
            return Err(Error::InvalidArgument(ArgumentError::ProofProfile));
        }
        let display_icc: Arc<[u8]> = Arc::from(display_bytes);

        let cmm = engine(config.mode, config.bpc)?;
        let forward = cmm
            .compile(
                &source,
                &press,
                Options {
                    intent: config.intent.intent(),
                    bpc: config.bpc,
                    ..Options::default()
                },
            )
            .map_err(|error| transform_error("forward", &error))?;
        let appearance = cmm
            .compile(
                &press,
                &screen,
                Options {
                    intent: config.mode.appearance_intent(),
                    ..Options::default()
                },
            )
            .map_err(|error| transform_error("appearance", &error))?;
        let press_channels =
            channels(press.space).map_err(|error| transform_error("press channels", &error))?;
        let render = RenderSession::open(document.bytes.clone(), None)
            .map_err(|error| Error::Document(error.to_string()))?;
        let f16_lut = (config.format == ProofFormat::RgbF16).then(build_u16_to_f16_lut);

        Ok(Self {
            document,
            config,
            render,
            source_sha256: source.hash(),
            press_channels,
            display_icc,
            f16_lut,
            forward: Compiled {
                transform: forward,
                sha256: press.hash(),
            },
            appearance: Compiled {
                transform: appearance,
                sha256: screen.hash(),
            },
            source_samples: vec![0; CHUNK_PIXELS * 3],
            press_samples: vec![0; CHUNK_PIXELS * press_channels],
            display_samples: vec![0; CHUNK_PIXELS * 3],
        })
    }

    /// The colour policy this session was compiled for.
    pub fn config(&self) -> ProofConfig {
        self.config
    }

    /// SHA-256 of the press profile the forward transform was compiled from.
    pub fn press_sha256(&self) -> &str {
        &self.forward.sha256
    }

    /// SHA-256 of the display profile the appearance transform was compiled from.
    pub fn display_sha256(&self) -> &str {
        &self.appearance.sha256
    }

    /// Exact display ICC profile bytes used by this session (caller-supplied or
    /// built-in sRGB).
    pub fn display_icc(&self) -> &[u8] {
        &self.display_icc
    }

    /// Backend that produced the appearance transform.
    pub fn backend(&self) -> &str {
        &self.appearance.transform.provenance.backend
    }

    /// Bytes held by the reusable chunk buffers.
    ///
    /// Sizing is fixed when the session opens, so a batch pays for it once.
    pub fn scratch_bytes(&self) -> usize {
        let samples =
            self.source_samples.len() + self.press_samples.len() + self.display_samples.len();
        samples * size_of::<u16>()
    }

    /// Prove one one-based page into a typed [`ProofBuffer`] matching
    /// [`ProofConfig::format`], carrying the exact display ICC profile bytes
    /// and provenance.
    pub fn proof_page_buffer(
        &mut self,
        page: NonZeroU32,
        cancellation: &Cancellation,
    ) -> Result<ProofBuffer, Error> {
        self.proof_page_buffer_with_report(page, cancellation)
            .map(|(buffer, _)| buffer)
    }

    /// [`Self::proof_page_buffer`], with a [`RenderReport`] of any content
    /// dropped while rendering the page.
    pub fn proof_page_buffer_with_report(
        &mut self,
        page: NonZeroU32,
        cancellation: &Cancellation,
    ) -> Result<(ProofBuffer, RenderReport), Error> {
        self.document.check_both(cancellation)?;
        let index = self.document.page_index(page)?;
        let dpi = self.config.dpi.get();
        if dpi > MAX_PROOF_DPI {
            return Err(Error::InvalidArgument(ArgumentError::DpiOutOfRange {
                dpi,
                max: MAX_PROOF_DPI,
            }));
        }
        let (width, height) = self
            .render
            .page_pixel_size(index, f64::from(dpi))
            .map_err(|error| Error::Document(error.to_string()))?;
        let count = bounded_pixels(width, height)?;
        self.document.check_both(cancellation)?;
        let handle = self
            .render
            .compile(index)
            .map_err(|error| Error::Document(error.to_string()))?;
        let rendered_page = self
            .render
            .render_in_place_with_report(&handle, &RasterProduct::rgb8(width, height), None)
            .map_err(|error| Error::Document(error.to_string()))?;
        let RasterPlane::Rgb8(rendered) = rendered_page.plane else {
            return Err(Error::Document(
                "expected an RGB surface from Exprim".to_owned(),
            ));
        };
        let render_report = rendered_page.report;
        if rendered.as_bytes().len() != count * 3 {
            return Err(Error::Document(
                "Exprim returned an unexpected RGB row layout".to_owned(),
            ));
        }
        self.document.check_both(cancellation)?;

        let pixels = match self.config.format {
            ProofFormat::Rgb8 => {
                let mut rgb8 = Vec::with_capacity(count * 3);
                for block in rendered.as_bytes().chunks(CHUNK_PIXELS * 3) {
                    self.document.check_both(cancellation)?;
                    let display = self.transform_block(block)?;
                    rgb8.extend(display.iter().map(|&n| ((u32::from(n) + 128) / 257) as u8));
                }
                ProofPixels::Rgb8(rgb8)
            }
            ProofFormat::Rgb16 => {
                let mut rgb16 = Vec::with_capacity(count * 3);
                for block in rendered.as_bytes().chunks(CHUNK_PIXELS * 3) {
                    self.document.check_both(cancellation)?;
                    let display = self.transform_block(block)?;
                    rgb16.extend_from_slice(display);
                }
                ProofPixels::Rgb16(rgb16)
            }
            ProofFormat::RgbF16 => {
                let lut = self.f16_lut.get_or_insert_with(build_u16_to_f16_lut);
                // Clone the lightweight lookup reference out of `self` by taking
                // ownership temporarily so `transform_block(&mut self)` does not
                // conflict with borrowing `self.f16_lut`.
                let lut = std::mem::take(lut);
                let result =
                    self.convert_rgb_f16_chunks(rendered.as_bytes(), count, &lut, cancellation);
                self.f16_lut = Some(lut);
                ProofPixels::RgbF16(result?)
            }
        };

        Ok((
            ProofBuffer {
                width,
                height,
                pixels,
                display_icc: Arc::clone(&self.display_icc),
                provenance: ProofProvenance {
                    document: self.document.source.clone(),
                    page: page.get(),
                    dpi,
                    mode: self.config.mode,
                    press_intent: self.config.intent,
                    bpc: self.config.bpc,
                    format: self.config.format,
                    transfer_encoding: DISPLAY_ICC_ENCODED,
                    backend: self.backend().to_owned(),
                    source_sha256: self.source_sha256.clone(),
                    press_sha256: self.forward.sha256.clone(),
                    display_sha256: self.appearance.sha256.clone(),
                    approximate: true,
                },
            },
            render_report,
        ))
    }

    /// Prove one one-based page as RGB8, reusing the compiled pipeline.
    ///
    /// Resolution is bounded by [`MAX_PROOF_DPI`], the raster by the proof
    /// pixel limit, and cancellation is checked against both `cancellation`
    /// and the document's own token before rendering, after rendering and
    /// between chunks.
    ///
    /// Returns [`Error::InvalidArgument`] (`ProofFormatMismatch`) if this
    /// session was configured for a non-`Rgb8` format; use
    /// [`Self::proof_page_buffer`] for `Rgb16` and `RgbF16`.
    pub fn proof_page(
        &mut self,
        page: NonZeroU32,
        cancellation: &Cancellation,
    ) -> Result<ProofImage, Error> {
        self.proof_page_with_report(page, cancellation)
            .map(|(image, _)| image)
    }

    /// [`Self::proof_page`], with a [`RenderReport`] of any content dropped
    /// while rendering the page.
    pub fn proof_page_with_report(
        &mut self,
        page: NonZeroU32,
        cancellation: &Cancellation,
    ) -> Result<(ProofImage, RenderReport), Error> {
        if self.config.format != ProofFormat::Rgb8 {
            return Err(Error::InvalidArgument(ArgumentError::ProofFormatMismatch {
                format: self.config.format,
            }));
        }
        let (buffer, report) = self.proof_page_buffer_with_report(page, cancellation)?;
        let ProofPixels::Rgb8(rgb8) = buffer.pixels else {
            return Err(Error::Document("expected RGB8 proof buffer".to_owned()));
        };
        Ok((
            ProofImage {
                width: buffer.width,
                height: buffer.height,
                rgb8,
                document: buffer.provenance.document,
                page: buffer.provenance.page,
                dpi: buffer.provenance.dpi,
                mode: buffer.provenance.mode,
                press_intent: buffer.provenance.press_intent,
                bpc: buffer.provenance.bpc,
                backend: buffer.provenance.backend,
                source_sha256: buffer.provenance.source_sha256,
                press_sha256: buffer.provenance.press_sha256,
                display_sha256: buffer.provenance.display_sha256,
                approximate: buffer.provenance.approximate,
            },
            report,
        ))
    }

    /// Convert one RGB8 block through the press and appearance transforms,
    /// returning the 16-bit display samples inside `self.display_samples`.
    fn transform_block(&mut self, block: &[u8]) -> Result<&[u16], Error> {
        let samples = block.len();
        let press_len = samples / 3 * self.press_channels;
        let source = &mut self.source_samples[..samples];
        for (sample, &byte) in source.iter_mut().zip(block) {
            *sample = u16::from(byte) * 257;
        }
        let press = &mut self.press_samples[..press_len];
        self.forward
            .transform
            .apply(source, press)
            .map_err(|error| Error::Document(error.to_string()))?;
        let display = &mut self.display_samples[..samples];
        self.appearance
            .transform
            .apply(press, display)
            .map_err(|error| Error::Document(error.to_string()))?;
        Ok(&self.display_samples[..samples])
    }

    fn convert_rgb_f16_chunks(
        &mut self,
        rendered_bytes: &[u8],
        count: usize,
        lut: &[u16],
        cancellation: &Cancellation,
    ) -> Result<Vec<u16>, Error> {
        let mut rgb_f16 = Vec::with_capacity(count * 3);
        for block in rendered_bytes.chunks(CHUNK_PIXELS * 3) {
            self.document.check_both(cancellation)?;
            let display = self.transform_block(block)?;
            for &n in display {
                let bits = lut
                    .get(usize::from(n))
                    .copied()
                    .unwrap_or_else(|| crate::f16::u16_norm_to_f16_bits(n));
                rgb_f16.push(bits);
            }
        }
        Ok(rgb_f16)
    }
}
