//! `/JPXDecode` (JPEG 2000) via the `jp2lam` crate.
//!
//! `jp2lam` is a deliberate external dependency, not a vendored module: other
//! programs call the same decoder, so it is developed as its own project and consumed
//! here through the codec seam like any other.
//!
//! A JPX stream carries its own colour space and bit depth, which take
//! precedence over the image dictionary's (ISO 32000-1 §7.4.9: `/ColorSpace`
//! may be absent, and when present it is only a hint for `/SMaskInData`
//! handling). The decoded format therefore comes from the codestream.
//!
//! Decode uses jp2lam's optimized request API via a thread-local
//! [`jp2lam::Jp2Decoder`] session (retained Tier-1 scratch; all sessions share
//! jp2lam's stable Rayon executor). For 8-bit components the codec writes the packed 8-bit raster
//! directly (`Gray8`/`Rgb8`/`Rgba8`/`Cmyk8`), removing the renderer-side
//! full-image interleave pass and the planar `i32` intermediates. Streams
//! whose components are not 8-bit (1/2/4-bit bitonal and palette scans, 12/16-bit
//! deep scans) fall back to the native planar decode and PDFium's own
//! shift-based widening (`src << (8 - prec)` below 8 bits, `src >> (prec - 8)`
//! above), which is what the legacy adapter did and is bit-exact with it.
//!
//! jp2lam also exposes opaque pad layouts (`Rgbx8`/`Bgra8`) for four-byte
//! destinations without a codestream alpha plane. The CPU paint path still
//! samples tight DeviceRGB; wire those formats when a GPU upload or BGRA
//! surface path is ready (see `codecs/jp2lam/decode-fix-plan/` in the repository).

use std::cell::RefCell;
use std::sync::Arc;

use jp2lam::{
    ChannelRole, ColorSpace, DEFAULT_DECODE_BUFFER_POOL_BYTES, DecodeConcurrency,
    DecodeLimits as Jp2DecodeLimits, DecodeOutputFormat, DecodeRegion, DecodeRequest,
    DecodeResolution, DecodeResult, DecodeTarget, ExtendedColorSpace, Jp2BufferPool, PreparedJp2,
};

use crate::color::{ColorSpaceDesc, ColorSpaceFamily};
use crate::image::codec::{DecodeLimits, DecodedFormat, DecodedImage, ImageCodec};
use crate::image::{DecodeParameters, ImageDescriptor, ImageError, StreamFilter};

/// Container color space reported by a JP2/JPX stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JpxColorSpace {
    Gray,
    Rgb,
    Srgb,
    Cmyk,
    Yuv,
    YCbCr,
    CieLab,
    DeviceN(u16),
}

impl From<ExtendedColorSpace> for JpxColorSpace {
    fn from(cs: ExtendedColorSpace) -> Self {
        match cs {
            ExtendedColorSpace::Gray => Self::Gray,
            ExtendedColorSpace::Rgb => Self::Rgb,
            ExtendedColorSpace::Srgb => Self::Srgb,
            ExtendedColorSpace::Cmyk => Self::Cmyk,
            ExtendedColorSpace::Yuv => Self::Yuv,
            ExtendedColorSpace::YCbCr => Self::YCbCr,
            ExtendedColorSpace::CieLab => Self::CieLab,
            ExtendedColorSpace::DeviceN(n) => Self::DeviceN(n),
            _ => Self::Rgb,
        }
    }
}

/// Channel role reported by a JP2/JPX `cdef` box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JpxChannelRole {
    Color(u16),
    UnassociatedAlpha,
    PremultipliedAlpha,
    UnspecifiedAuxiliary,
}

impl From<ChannelRole> for JpxChannelRole {
    fn from(role: ChannelRole) -> Self {
        match role {
            ChannelRole::Color(c) => Self::Color(c),
            ChannelRole::UnassociatedAlpha => Self::UnassociatedAlpha,
            ChannelRole::PremultipliedAlpha => Self::PremultipliedAlpha,
            ChannelRole::UnspecifiedAuxiliary | _ => Self::UnspecifiedAuxiliary,
        }
    }
}

/// Color-space and embedded ICC metadata retained from a JP2/JPX stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JpxColorMetadata {
    pub width: u32,
    pub height: u32,
    pub component_count: usize,
    pub colorspace: JpxColorSpace,
    pub icc_profile: Option<Vec<u8>>,
    pub channel_roles: Vec<JpxChannelRole>,
    pub has_alpha: bool,
}

/// Shared zero-capacity placeholder attached to idle thread-local decoders so
/// worker threads never hold strong references to a dropped [`JpxCodec`]'s
/// buffer pool.
fn empty_jp2_pool() -> Arc<Jp2BufferPool> {
    use std::sync::OnceLock;
    static EMPTY: OnceLock<Arc<Jp2BufferPool>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::new(Jp2BufferPool::disabled())))
}

thread_local! {
    /// A reusable decoder session per render worker. `jp2lam::Jp2Decoder`
    /// retains small per-block Tier-1 scratch (~16 KiB) while large subband
    /// planes are checked out of [`JpxCodec`]'s shared [`Jp2BufferPool`] for
    /// the duration of each call and detached on return.
    static JPX_DECODER: RefCell<jp2lam::Jp2Decoder> =
        RefCell::new(jp2lam::Jp2Decoder::with_buffer_pool(empty_jp2_pool()));
}

///Temporarily attaches `pool` to `decoder` and detaches it on drop (including
/// unwinding) so no worker thread retains a session's pool after a decode.
struct ScopedDecoderPool<'a> {
    decoder: &'a mut jp2lam::Jp2Decoder,
}

impl<'a> ScopedDecoderPool<'a> {
    fn attach(decoder: &'a mut jp2lam::Jp2Decoder, pool: Arc<Jp2BufferPool>) -> Self {
        decoder.set_buffer_pool(pool);
        Self { decoder }
    }
}

impl Drop for ScopedDecoderPool<'_> {
    fn drop(&mut self) {
        self.decoder.set_buffer_pool(empty_jp2_pool());
    }
}

/// Reduced-resolution quality margin (Phase 2). When the renderer supplies a
/// device-footprint hint, the decoder drops wavelet resolutions but only while
/// the decoded resolution stays at least this multiple of the destination
/// footprint. 1.0 is the principled floor — never decode below one texel per
/// destination pixel — and, because wavelet reduction is discrete (each level
/// halves), it still leaves the decoded image between 1x and 2x the destination
/// in practice (real supersample headroom). On the two profiled hotspot pages
/// this engages one reduction level each with PDFium differential severity of
/// 0.000096 (jpx-scan) and 0.003781 (mrc) — both well under the 0.005 budget,
/// and the mrc figure is below its full-resolution baseline. A larger margin
/// (measured up through 1.35) foregoes the mrc reduction for no severity gain.
/// NOTE: the renderer-side hint (`codec_target_size`) additionally applies a
/// supersampling headroom before this margin — see
/// `exprim::render_cpu/src/prepared.rs` — so the decoded raster the resampler sees
/// stays comfortably above the destination footprint.
/// See corpus/perf/optimization-jpx-integration-20260720.md.
const JPX_QUALITY_MARGIN: f32 = 1.0;

/// The effective quality margin, overridable via `PDF_RENDERER_JPX_MARGIN` for
/// margin sweeps during measurement. Read once.
fn jpx_quality_margin() -> f32 {
    use std::sync::OnceLock;
    static MARGIN: OnceLock<f32> = OnceLock::new();
    *MARGIN.get_or_init(|| {
        std::env::var("PDF_RENDERER_JPX_MARGIN")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|m| m.is_finite() && *m >= 1.0)
            .unwrap_or(JPX_QUALITY_MARGIN)
    })
}

/// A fixed concurrency override from `PDF_RENDERER_JPX_CONCURRENCY` (`serial`,
/// `budgeted:N`, a bare `N`, or `auto`), read once. `None` selects the
/// load-aware policy. Keeps the concurrency sweep and pinning reproducible on
/// the shipping binary.
fn jpx_concurrency_override() -> Option<DecodeConcurrency> {
    use std::sync::OnceLock;
    static C: OnceLock<Option<DecodeConcurrency>> = OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("PDF_RENDERER_JPX_CONCURRENCY")
            .ok()
            .and_then(|v| parse_jpx_concurrency(&v))
    })
}

/// Parses a `PDF_RENDERER_JPX_CONCURRENCY` value. A bare `1` means `serial`
/// and a bare `N > 1` means `budgeted:N`, so the single-thread benchmark
/// protocol's `=1` pins the decode rather than silently selecting the
/// load-aware policy. `auto` and anything unrecognised return `None`.
fn parse_jpx_concurrency(value: &str) -> Option<DecodeConcurrency> {
    let v = value.trim().to_ascii_lowercase();
    if v == "serial" {
        return Some(DecodeConcurrency::Serial);
    }
    let n = v.strip_prefix("budgeted:").unwrap_or(&v);
    match n.parse::<usize>().ok()? {
        0 => None,
        1 if n.len() == v.len() => Some(DecodeConcurrency::Serial),
        n => Some(DecodeConcurrency::Budgeted(n)),
    }
}

/// Optional one-line stderr telemetry per JPX decode when `JP2LAM_DECODE_TRACE`
/// is set (`1`, `true`, `yes`). Off by default.
fn jpx_decode_trace_enabled() -> bool {
    use std::sync::OnceLock;
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| {
        std::env::var("JP2LAM_DECODE_TRACE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    })
}

/// Live count of JPX decodes in flight across all render workers. Used to size
/// each decode's internal Tier-1 thread budget to the *current* machine load.
static JPX_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Increments the in-flight decode count for its lifetime.
struct InFlightGuard;
impl InFlightGuard {
    fn enter() -> Self {
        JPX_IN_FLIGHT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self
    }
    /// In-flight decodes right now, including this one (always ≥ 1).
    fn current(&self) -> usize {
        JPX_IN_FLIGHT
            .load(std::sync::atomic::Ordering::Acquire)
            .max(1)
    }
}
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        JPX_IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Lower and upper bound on the per-decode Tier-1 thread budget.
const JPX_BUDGET_MIN: usize = 1;
const JPX_BUDGET_MAX: usize = 8;

/// Load-aware per-decode concurrency. Render workers already parallelise across
/// draws, so a decode must not grab the whole machine when many are running —
/// but when few are (the single-page / viewer case) it should use more of a big
/// JPX's internal Tier-1 parallelism. Budget = clamp(cores / in_flight, 1, 8):
/// one lone decode on a 20-core host runs at 8; a saturated scheduler settles to
/// serial-equivalent `Budgeted(1)`. Concurrent budgeted requests share jp2lam's
/// fixed global executor cap rather than each owning a private Rayon pool.
fn load_aware_budget(in_flight: usize) -> DecodeConcurrency {
    use std::sync::OnceLock;
    static CORES: OnceLock<usize> = OnceLock::new();
    let cores = *CORES.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(JPX_BUDGET_MIN)
    });
    let budget = (cores / in_flight).clamp(JPX_BUDGET_MIN, JPX_BUDGET_MAX);
    DecodeConcurrency::Budgeted(budget)
}

/// Default byte ceiling for [`JpxCodec`]'s session-scoped coefficient buffer
/// pool (128 MiB across all render workers).
pub const DEFAULT_JPX_BUFFER_POOL_BYTES: usize = DEFAULT_DECODE_BUFFER_POOL_BYTES;

/// The `/JPXDecode` codec for a [`crate::image::CodecRegistry`].
///
/// Owns one byte-capped [`Jp2BufferPool`] shared across every worker thread
/// that decodes through this codec instance, mirroring `SurfacePool`: buffers
/// stay warm between page decodes without multiplying memory per worker, are
/// freed from any thread on [`ImageCodec::release_idle_memory`], and drop with
/// the owning backend/session.
#[derive(Debug)]
pub struct JpxCodec {
    pool: Arc<Jp2BufferPool>,
}

impl Default for JpxCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for JpxCodec {
    fn drop(&mut self) {
        self.pool.clear();
    }
}

impl ImageCodec for JpxCodec {
    fn filter(&self) -> StreamFilter {
        StreamFilter::Jpx
    }

    fn decode(
        &self,
        data: &[u8],
        descriptor: &ImageDescriptor,
        params: &DecodeParameters,
        limits: &DecodeLimits,
    ) -> Result<DecodedImage, ImageError> {
        self.decode_with_optional_region(data, descriptor, params, None, limits)
    }

    fn decode_region(
        &self,
        data: &[u8],
        descriptor: &ImageDescriptor,
        params: &DecodeParameters,
        region: (u32, u32, u32, u32),
        limits: &DecodeLimits,
    ) -> Result<DecodedImage, ImageError> {
        self.decode_with_optional_region(data, descriptor, params, Some(region), limits)
    }

    /// The wavelet levels the decode drops for this draw, read from the main
    /// header (SIZ/COD) through jp2lam's own selection rule without copying ICC
    /// profiles or scanning tile-parts.
    fn reduction_level(
        &self,
        data: &[u8],
        _descriptor: &ImageDescriptor,
        params: &DecodeParameters,
        limits: &DecodeLimits,
    ) -> Option<u8> {
        let resolution = decode_resolution(params);
        if resolution == DecodeResolution::Full {
            return Some(0);
        }
        let codec_limits = decoder_limits(limits);
        jp2lam::inspect_jp2_header_for_reduction(data, resolution, &codec_limits).ok()
    }

    fn release_idle_memory(&self) {
        self.pool.clear();
        JPX_DECODER.with(|decoder| {
            *decoder.borrow_mut() = jp2lam::Jp2Decoder::with_buffer_pool(empty_jp2_pool());
        });
    }
}

/// The jp2lam resolution request for a draw, shared by the decode and its
/// [`ImageCodec::reduction_level`].
///
/// Phase 2: a device-footprint hint lets the decoder drop wavelet resolutions
/// for a minified draw. `AtLeast` is inherently conservative — it never reduces
/// below the destination footprint scaled by the quality margin, so magnified
/// and near-1:1 draws decode at full resolution. Absent a hint (whole-document
/// paths, Phase-1 gate) the resolution is `Full` and output is byte-identical
/// to the legacy path.
fn decode_resolution(params: &DecodeParameters) -> DecodeResolution {
    match params.target_size {
        Some((tw, th)) if tw > 0 && th > 0 => DecodeResolution::AtLeast {
            width: tw,
            height: th,
            quality_margin: jpx_quality_margin(),
        },
        _ => DecodeResolution::Full,
    }
}

impl JpxCodec {
    /// Construct a `/JPXDecode` codec with the default 128 MiB shared
    /// coefficient buffer pool.
    pub fn new() -> Self {
        Self::with_buffer_pool_bytes(DEFAULT_JPX_BUFFER_POOL_BYTES)
    }

    /// Construct a `/JPXDecode` codec whose shared coefficient buffer pool
    /// retains at most `cap_bytes` when idle (`0` disables pooling).
    pub fn with_buffer_pool_bytes(cap_bytes: usize) -> Self {
        Self {
            pool: Arc::new(Jp2BufferPool::new(cap_bytes)),
        }
    }

    /// Bytes of idle coefficient plane capacity currently parked in this
    /// codec's shared pool.
    pub fn idle_buffer_bytes(&self) -> usize {
        self.pool.idle_bytes()
    }

    /// Inspect container color space, channel roles, and embedded ICC profile
    /// bytes (across both JP2 `METH=2` and JPX `METH=3`) without decoding pixels.
    pub fn inspect_color_metadata(
        &self,
        data: &[u8],
        limits: &DecodeLimits,
    ) -> Result<JpxColorMetadata, ImageError> {
        limits.check_input(data.len())?;
        let codec_limits = decoder_limits(limits);
        let prepared = jp2lam::prepare_jp2(data, &codec_limits)
            .map_err(|e| ImageError::Decode(format!("JPX: {e}")))?;
        if limits.is_cancelled() {
            return Err(ImageError::Cancelled);
        }
        Ok(JpxColorMetadata {
            width: prepared.width(),
            height: prepared.height(),
            component_count: prepared.codestream().siz.components.len(),
            colorspace: JpxColorSpace::from(prepared.extended_colorspace()),
            icc_profile: prepared.icc_profile_bytes().map(|bytes| bytes.to_vec()),
            channel_roles: prepared
                .channel_roles()
                .iter()
                .copied()
                .map(JpxChannelRole::from)
                .collect(),
            has_alpha: prepared.in_data_alpha().is_some(),
        })
    }

    fn decode_with_optional_region(
        &self,
        data: &[u8],
        descriptor: &ImageDescriptor,
        params: &DecodeParameters,
        region: Option<(u32, u32, u32, u32)>,
        limits: &DecodeLimits,
    ) -> Result<DecodedImage, ImageError> {
        limits.check_input(data.len())?;
        // Parse the JP2 container and codestream framing once into a borrowed
        // `PreparedJp2` handle: zero ICC copy, zero duplicate header/tile-part
        // parse when `decode_prepared_into_cancellable` runs below.
        let codec_limits = decoder_limits(limits);
        let prepared = jp2lam::prepare_jp2(data, &codec_limits)
            .map_err(|e| ImageError::Decode(format!("JPX: {e}")))?;
        if limits.is_cancelled() {
            return Err(ImageError::Cancelled);
        }

        let (width, height) = (prepared.width(), prepared.height());
        if width == 0 || height == 0 {
            return Err(ImageError::Decode("JPX: zero dimension".into()));
        }
        if region.is_some()
            && descriptor.width > 0
            && descriptor.height > 0
            && (descriptor.width != width || descriptor.height != height)
        {
            return Err(ImageError::Decode(format!(
                "JPX: descriptor {}x{} differs from codestream {width}x{height}",
                descriptor.width, descriptor.height
            )));
        }
        if u64::from(width) * u64::from(height) > limits.max_pixels {
            return Err(ImageError::TooLarge { width, height });
        }

        let all_8bit = prepared
            .codestream()
            .siz
            .components
            .iter()
            .all(|component| component.precision == 8);
        let has_palette = prepared.container_palette_channels().is_some();
        let ignore_container_palette = has_palette
            && descriptor
                .color_space
                .as_ref()
                .is_some_and(|cs| cs.family == ColorSpaceFamily::Indexed);

        let (format, channels) = resolve_jpx_output_format(
            &prepared,
            descriptor,
            params,
            all_8bit,
            has_palette,
            ignore_container_palette,
        )?;

        let resolution = decode_resolution(params);
        let (full_region, region_dims) = match region {
            Some(rect) => {
                let (projected, dims) = project_decoded_region(&prepared, resolution, rect)?;
                (Some(projected), Some(dims))
            }
            None => (None, None),
        };

        let in_flight = InFlightGuard::enter();
        let concurrency =
            jpx_concurrency_override().unwrap_or_else(|| load_aware_budget(in_flight.current()));

        let packed_direct = all_8bit
            && (!has_palette || ignore_container_palette)
            && format_supports_packed_direct(
                format,
                prepared.colorspace(),
                ignore_container_palette,
            );
        let decoded_dims = if packed_direct {
            Some(match region_dims {
                Some(dims) => dims,
                None => prepared
                    .decoded_dimensions(resolution)
                    .map_err(|e| ImageError::Decode(format!("JPX: {e}")))?,
            })
        } else {
            None
        };
        let trace_start = jpx_decode_trace_enabled().then(std::time::Instant::now);
        let result = if let Some((decoded_width, decoded_height)) = decoded_dims {
            self.decode_packed(
                &prepared,
                resolution,
                full_region,
                format,
                channels,
                decoded_width,
                decoded_height,
                limits,
                concurrency,
                ignore_container_palette,
            )
        } else {
            self.decode_native_interleaved(
                &prepared,
                resolution,
                full_region,
                format,
                channels,
                params.ignore_alpha,
                limits,
                concurrency,
                ignore_container_palette,
            )
        };
        let in_flight_now = in_flight.current();
        drop(in_flight);
        if let (Some(started), Ok(image)) = (trace_start, &result) {
            eprintln!(
                "[jpx-trace] src={}x{} out={}x{} fmt={:?} path={} conc={:?} in_flight={} elapsed_ms={:.3}",
                width,
                height,
                image.width,
                image.height,
                image.format,
                if packed_direct { "packed" } else { "planar" },
                concurrency,
                in_flight_now,
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        if limits.is_cancelled() {
            return Err(ImageError::Cancelled);
        }
        result
    }

    /// Decode straight into a packed 8-bit raster (the fast path for 8-bit
    /// components).
    #[allow(clippy::too_many_arguments)]
    fn decode_packed(
        &self,
        prepared: &PreparedJp2<'_>,
        resolution: DecodeResolution,
        region: Option<DecodeRegion>,
        format: DecodedFormat,
        channels: usize,
        width: u32,
        height: u32,
        limits: &DecodeLimits,
        concurrency: DecodeConcurrency,
        ignore_container_palette: bool,
    ) -> Result<DecodedImage, ImageError> {
        let output = match format {
            DecodedFormat::Gray8 => DecodeOutputFormat::Gray8,
            DecodedFormat::GrayA8 | DecodedFormat::Multi2 => DecodeOutputFormat::GrayA8,
            DecodedFormat::Rgb8 => DecodeOutputFormat::Rgb8,
            DecodedFormat::Rgba8 => DecodeOutputFormat::Rgba8,
            DecodedFormat::Cmyk8 => DecodeOutputFormat::Cmyk8,
            other => {
                return Err(ImageError::Decode(format!(
                    "JPX: packed output not applicable to {other:?}"
                )));
            }
        };
        let request = DecodeRequest {
            resolution,
            output,
            region,
            concurrency,
            ignore_container_palette,
            limits: decoder_limits(limits),
        };
        let stride = (width as usize)
            .checked_mul(channels)
            .ok_or_else(|| ImageError::Decode("JPX: stride overflow".into()))?;
        let bytes = stride
            .checked_mul(height as usize)
            .ok_or_else(|| ImageError::Decode("JPX: size overflow".into()))?;
        if bytes as u64 > limits.max_output_bytes {
            return Err(ImageError::TooLarge { width, height });
        }
        let mut output_data = zeroed_arc(bytes);
        let Some(output_slice) = Arc::get_mut(&mut output_data) else {
            return Err(ImageError::Decode(
                "JPX: output allocation unexpectedly became shared".into(),
            ));
        };
        let check_cancel = || limits.is_cancelled();
        let info = JPX_DECODER
            .with(|decoder| {
                let mut decoder = decoder.borrow_mut();
                let guard = ScopedDecoderPool::attach(&mut decoder, Arc::clone(&self.pool));
                guard.decoder.decode_prepared_into_cancellable(
                    prepared,
                    &request,
                    DecodeTarget {
                        data: output_slice,
                        width,
                        height,
                        stride,
                        format: output,
                        premultiplied: false,
                    },
                    &check_cancel,
                )
            })
            .map_err(|e| {
                if e.is_cancelled() {
                    ImageError::Cancelled
                } else {
                    ImageError::Decode(format!("JPX: {e}"))
                }
            })?;
        if limits.is_cancelled() {
            return Err(ImageError::Cancelled);
        }
        Ok(DecodedImage {
            width: info.width,
            height: info.height,
            format,
            stride: info.stride,
            data: output_data,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_native_interleaved(
        &self,
        prepared: &PreparedJp2<'_>,
        resolution: DecodeResolution,
        region: Option<DecodeRegion>,
        format: DecodedFormat,
        channels: usize,
        ignore_alpha: bool,
        limits: &DecodeLimits,
        concurrency: DecodeConcurrency,
        ignore_container_palette: bool,
    ) -> Result<DecodedImage, ImageError> {
        let request = DecodeRequest {
            resolution,
            output: DecodeOutputFormat::NativePlanarI32,
            region,
            concurrency,
            ignore_container_palette,
            limits: decoder_limits(limits),
        };
        let check_cancel = || limits.is_cancelled();
        let result = JPX_DECODER
            .with(|decoder| {
                let mut decoder = decoder.borrow_mut();
                let guard = ScopedDecoderPool::attach(&mut decoder, Arc::clone(&self.pool));
                guard
                    .decoder
                    .decode_prepared_cancellable(prepared, &request, &check_cancel)
            })
            .map_err(|e| {
                if e.is_cancelled() {
                    ImageError::Cancelled
                } else {
                    ImageError::Decode(format!("JPX: {e}"))
                }
            })?;
        if limits.is_cancelled() {
            return Err(ImageError::Cancelled);
        }
        let image = match result {
            DecodeResult::Native(image) => image,
            DecodeResult::Raster(_) => {
                return Err(ImageError::Decode(
                    "JPX: native decode returned a packed raster".into(),
                ));
            }
        };

        // The decoded dimensions win over the container header (a reduced-
        // resolution decode returns a smaller image).
        let width = image.width;
        let height = image.height;
        if width == 0 || height == 0 {
            return Err(ImageError::Decode("JPX: zero dimension".into()));
        }
        let active_indices =
            select_native_components(prepared, &image.components, channels, ignore_alpha, format)?;
        let stride = (width as usize)
            .checked_mul(channels)
            .ok_or_else(|| ImageError::Decode("JPX: stride overflow".into()))?;
        let bytes = stride
            .checked_mul(height as usize)
            .ok_or_else(|| ImageError::Decode("JPX: size overflow".into()))?;
        if bytes as u64 > limits.max_output_bytes {
            return Err(ImageError::TooLarge { width, height });
        }

        // jp2lam yields planar i32 samples at each component's own precision;
        // interleave and scale to 8-bit.
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| ImageError::Decode("JPX: pixel count overflow".into()))?;
        let mut out = zeroed_arc(bytes);
        let Some(out_data) = Arc::get_mut(&mut out) else {
            return Err(ImageError::Decode(
                "JPX: native output allocation unexpectedly became shared".into(),
            ));
        };
        // When the PDF declares `/Indexed`, ignoring a JP2 container palette
        // leaves the codestream's samples as literal PDF palette indices. A
        // 4-bit index 15 must remain byte value 15 in the decoded Gray8
        // carrier; widening it to 240 makes the renderer clamp nearly every
        // sample to `/HiVal` and collapses the image to one palette color
        // (pdf.js issue12213).
        let preserve_palette_indices = ignore_container_palette && channels == 1;
        for (ci, &comp_idx) in active_indices.iter().enumerate() {
            let comp = &image.components[comp_idx];
            if comp.data.len() < pixels {
                return Err(ImageError::Decode("JPX: short component plane".into()));
            }
            let shift = comp.precision.saturating_sub(8);
            // Sub-8-bit components (bitonal scans are 1-bit) widen by a LEFT
            // shift, matching PDFium's `src << (8 - prec)` in
            // `CJpx_Decoder::Decode`. This is deliberately *not* the full-range
            // scaling OpenJPEG's writers use: at 1 bit a set sample becomes 128,
            // not 255, so a bitonal scan renders on a mid-grey field. Widening
            // to full range instead leaves pdfbox/3246 at inkΔ 0.81/0.99 and
            // pdfbox/4326 at 0.98 against PDFium; the shift puts all three at
            // exactly 0.00000. Codec correctness is unaffected either way —
            // jp2lam's samples are bit-exact with OpenJPEG (max abs diff 0) —
            // this is only how the renderer widens them into an 8-bit buffer,
            // and it is the same convention the deeper-than-8-bit branch below
            // already follows. Flip both branches together if PDFium parity is
            // ever traded for spec-literal colour mapping.
            let max_sample = (1u32 << comp.precision.clamp(1, 31)) - 1;
            for y in 0..height as usize {
                if y & 31 == 0 && limits.is_cancelled() {
                    return Err(ImageError::Cancelled);
                }
                let row = y * width as usize;
                for x in 0..width as usize {
                    let i = row + x;
                    out_data[i * channels + ci] = component_sample_to_u8(
                        comp.data[i],
                        comp.precision,
                        max_sample,
                        shift,
                        preserve_palette_indices,
                    );
                }
            }
        }

        Ok(DecodedImage {
            width,
            height,
            format,
            stride,
            data: out,
        })
    }
}

fn select_native_components(
    prepared: &PreparedJp2<'_>,
    components: &[jp2lam::Component],
    channels: usize,
    ignore_alpha: bool,
    format: DecodedFormat,
) -> Result<Vec<usize>, ImageError> {
    let ncomp = components.len();
    if ncomp == channels {
        return Ok((0..channels).collect());
    }
    if ignore_alpha && ncomp == channels + 1 {
        if let Some(alpha) = prepared.in_data_alpha() {
            let alpha_idx = usize::from(alpha.component);
            let selected: Vec<usize> = (0..ncomp).filter(|&i| i != alpha_idx).collect();
            if selected.len() == channels {
                return Ok(selected);
            }
        }
        return Ok((0..channels).collect());
    }
    Err(ImageError::Decode(format!(
        "JPX: {format:?} expects {channels} components, decoded {ncomp}"
    )))
}

fn format_supports_packed_direct(
    format: DecodedFormat,
    colorspace: ColorSpace,
    ignore_container_palette: bool,
) -> bool {
    if ignore_container_palette && format == DecodedFormat::Gray8 {
        return true;
    }
    match format {
        DecodedFormat::Gray8 | DecodedFormat::GrayA8 | DecodedFormat::Multi2 => {
            colorspace == ColorSpace::Gray
        }
        DecodedFormat::Rgb8 | DecodedFormat::Rgba8 => {
            matches!(colorspace, ColorSpace::Srgb | ColorSpace::YCbCr)
        }
        DecodedFormat::Cmyk8 => colorspace == ColorSpace::Cmyk,
        DecodedFormat::Mono1 | DecodedFormat::Gray16 => false,
    }
}

fn resolve_jpx_output_format(
    prepared: &PreparedJp2<'_>,
    descriptor: &ImageDescriptor,
    params: &DecodeParameters,
    all_8bit: bool,
    has_palette: bool,
    ignore_container_palette: bool,
) -> Result<(DecodedFormat, usize), ImageError> {
    if ignore_container_palette {
        return Ok((DecodedFormat::Gray8, 1));
    }
    let ncomp = prepared.codestream().siz.components.len();
    let has_alpha = prepared.in_data_alpha().is_some();
    let want_alpha = has_alpha && (!params.ignore_alpha || !all_8bit || has_palette);
    let ext_cs = prepared.extended_colorspace();
    let legacy_cs = prepared.colorspace();

    match (ext_cs, legacy_cs) {
        (ExtendedColorSpace::Gray, ColorSpace::Gray) if ncomp == 2 => {
            let is_duotone = descriptor
                .color_space
                .as_ref()
                .is_some_and(|cs| cs.components == 2);
            if is_duotone {
                Ok((DecodedFormat::Multi2, 2))
            } else if want_alpha {
                Ok((DecodedFormat::GrayA8, 2))
            } else if has_alpha {
                Ok((DecodedFormat::Gray8, 1))
            } else {
                fallback_from_descriptor_or_container(
                    prepared,
                    descriptor.color_space.as_ref(),
                    params,
                    ncomp,
                    has_alpha,
                    want_alpha,
                )
            }
        }
        (ExtendedColorSpace::Gray, ColorSpace::Gray) if ncomp == 1 => Ok((DecodedFormat::Gray8, 1)),
        (ExtendedColorSpace::Srgb, ColorSpace::Srgb)
            if ncomp == 3 || (ncomp == 4 && has_alpha) =>
        {
            if ncomp == 4 && want_alpha {
                Ok((DecodedFormat::Rgba8, 4))
            } else {
                Ok((DecodedFormat::Rgb8, 3))
            }
        }
        (
            ExtendedColorSpace::YCbCr | ExtendedColorSpace::Yuv,
            ColorSpace::YCbCr | ColorSpace::Yuv,
        ) if ncomp == 3 => Ok((DecodedFormat::Rgb8, 3)),
        (ExtendedColorSpace::Cmyk, ColorSpace::Cmyk)
            if ncomp == 4 || (ncomp == 5 && has_alpha) =>
        {
            if ncomp == 5 && !params.ignore_alpha {
                Err(ImageError::Decode(
                    "JPX: 5-component CMYK+alpha cannot be represented in DecodedFormat".into(),
                ))
            } else {
                Ok((DecodedFormat::Cmyk8, 4))
            }
        }
        _ => fallback_from_descriptor_or_container(
            prepared,
            descriptor.color_space.as_ref(),
            params,
            ncomp,
            has_alpha,
            want_alpha,
        ),
    }
}

fn fallback_from_descriptor_or_container(
    prepared: &PreparedJp2<'_>,
    descriptor_cs: Option<&ColorSpaceDesc>,
    params: &DecodeParameters,
    ncomp: usize,
    has_alpha: bool,
    want_alpha: bool,
) -> Result<(DecodedFormat, usize), ImageError> {
    if let Some(cs) = descriptor_cs {
        return resolve_from_pdf_descriptor(cs, params, ncomp, has_alpha, want_alpha);
    }
    if let Some(icc) = prepared.icc_profile_bytes()
        && let Some(sig) = icc.get(16..20)
        && let Some(resolved) = resolve_from_icc_space(sig, params, ncomp, has_alpha, want_alpha)?
    {
        return Ok(resolved);
    }
    match prepared.extended_colorspace() {
        ExtendedColorSpace::CieLab | ExtendedColorSpace::Rgb if ncomp == 3 => {
            Ok((DecodedFormat::Rgb8, 3))
        }
        ExtendedColorSpace::CieLab | ExtendedColorSpace::Rgb if ncomp == 4 && has_alpha => {
            if want_alpha {
                Ok((DecodedFormat::Rgba8, 4))
            } else {
                Ok((DecodedFormat::Rgb8, 3))
            }
        }
        ExtendedColorSpace::DeviceN(1) if ncomp == 1 => Ok((DecodedFormat::Gray8, 1)),
        ExtendedColorSpace::DeviceN(2) if ncomp == 2 => {
            if has_alpha && !params.ignore_alpha {
                Ok((DecodedFormat::GrayA8, 2))
            } else {
                Ok((DecodedFormat::Multi2, 2))
            }
        }
        ExtendedColorSpace::DeviceN(3) if ncomp == 3 => Ok((DecodedFormat::Rgb8, 3)),
        ExtendedColorSpace::DeviceN(4) if ncomp == 4 => {
            if has_alpha && want_alpha {
                Ok((DecodedFormat::Rgba8, 4))
            } else {
                Ok((DecodedFormat::Cmyk8, 4))
            }
        }
        ExtendedColorSpace::DeviceN(4) if ncomp == 5 && has_alpha => {
            if params.ignore_alpha {
                Ok((DecodedFormat::Cmyk8, 4))
            } else {
                Err(ImageError::Decode(
                    "JPX: 5-component CMYK+alpha cannot be represented in DecodedFormat".into(),
                ))
            }
        }
        other => Err(ImageError::Decode(format!(
            "JPX: unsupported colorspace {other:?} ({ncomp} components)"
        ))),
    }
}

fn resolve_from_pdf_descriptor(
    cs: &ColorSpaceDesc,
    params: &DecodeParameters,
    ncomp: usize,
    has_alpha: bool,
    want_alpha: bool,
) -> Result<(DecodedFormat, usize), ImageError> {
    let expected = match cs.family {
        ColorSpaceFamily::DeviceGray | ColorSpaceFamily::CalGray => 1usize,
        ColorSpaceFamily::DeviceRgb | ColorSpaceFamily::CalRgb | ColorSpaceFamily::Lab => 3usize,
        ColorSpaceFamily::DeviceCmyk => 4usize,
        ColorSpaceFamily::IccBased
        | ColorSpaceFamily::DeviceN
        | ColorSpaceFamily::Separation
        | ColorSpaceFamily::Indexed => usize::from(cs.components),
        ColorSpaceFamily::Pattern => {
            return Err(ImageError::Decode(
                "JPX: Pattern color space is not valid for image samples".into(),
            ));
        }
    };
    let alpha_pair = has_alpha && ncomp == expected + 1;
    if ncomp != expected && !alpha_pair {
        return Err(ImageError::Decode(format!(
            "JPX: component count {ncomp} does not match PDF {:?} ({expected})",
            cs.family
        )));
    }
    match expected {
        1 => {
            if alpha_pair && want_alpha {
                Ok((DecodedFormat::GrayA8, 2))
            } else {
                Ok((DecodedFormat::Gray8, 1))
            }
        }
        2 => {
            if has_alpha && !params.ignore_alpha {
                Ok((DecodedFormat::GrayA8, 2))
            } else {
                Ok((DecodedFormat::Multi2, 2))
            }
        }
        3 => {
            if alpha_pair && want_alpha {
                Ok((DecodedFormat::Rgba8, 4))
            } else {
                Ok((DecodedFormat::Rgb8, 3))
            }
        }
        4 => {
            if alpha_pair {
                if params.ignore_alpha {
                    Ok((DecodedFormat::Cmyk8, 4))
                } else {
                    Err(ImageError::Decode(
                        "JPX: 5-component CMYK+alpha cannot be represented in DecodedFormat".into(),
                    ))
                }
            } else if has_alpha && want_alpha {
                Ok((DecodedFormat::Rgba8, 4))
            } else {
                Ok((DecodedFormat::Cmyk8, 4))
            }
        }
        _ => Err(ImageError::Decode(format!(
            "JPX: unsupported PDF {:?} component count {expected}",
            cs.family
        ))),
    }
}

fn resolve_from_icc_space(
    sig: &[u8],
    params: &DecodeParameters,
    ncomp: usize,
    has_alpha: bool,
    want_alpha: bool,
) -> Result<Option<(DecodedFormat, usize)>, ImageError> {
    match sig {
        b"GRAY" if ncomp == 1 || (ncomp == 2 && has_alpha) => {
            if ncomp == 2 && want_alpha {
                Ok(Some((DecodedFormat::GrayA8, 2)))
            } else {
                Ok(Some((DecodedFormat::Gray8, 1)))
            }
        }
        b"RGB " | b"Lab " if ncomp == 3 || (ncomp == 4 && has_alpha) => {
            if ncomp == 4 && want_alpha {
                Ok(Some((DecodedFormat::Rgba8, 4)))
            } else {
                Ok(Some((DecodedFormat::Rgb8, 3)))
            }
        }
        b"CMYK" if ncomp == 4 || (ncomp == 5 && has_alpha) => {
            if ncomp == 5 && !params.ignore_alpha {
                Err(ImageError::Decode(
                    "JPX: 5-component CMYK+alpha cannot be represented in DecodedFormat".into(),
                ))
            } else {
                Ok(Some((DecodedFormat::Cmyk8, 4)))
            }
        }
        _ => Ok(None),
    }
}

fn project_decoded_region(
    prepared: &PreparedJp2<'_>,
    resolution: DecodeResolution,
    region: (u32, u32, u32, u32),
) -> Result<(DecodeRegion, (u32, u32)), ImageError> {
    let (rx, ry, rw, rh) = region;
    if rw == 0 || rh == 0 {
        return Err(ImageError::Decode("JPX: empty decode region".into()));
    }
    let (dec_w, dec_h) = prepared
        .decoded_dimensions(resolution)
        .map_err(|e| ImageError::Decode(format!("JPX: {e}")))?;
    if rx >= dec_w || ry >= dec_h {
        return Err(ImageError::Decode(
            "JPX: decode region lies outside decoded bounds".into(),
        ));
    }
    let rw = rw.min(dec_w - rx);
    let rh = rh.min(dec_h - ry);
    let reduce_levels = prepared
        .reduce_levels(resolution)
        .map_err(|e| ImageError::Decode(format!("JPX: {e}")))?;
    if reduce_levels == 0 {
        return Ok((
            DecodeRegion {
                x: rx,
                y: ry,
                width: rw,
                height: rh,
            },
            (rw, rh),
        ));
    }
    let siz = &prepared.codestream().siz;
    let (full_x, full_w) = project_axis_to_full(siz.x_origin, siz.width, rx, rw, reduce_levels)?;
    let (full_y, full_h) = project_axis_to_full(siz.y_origin, siz.height, ry, rh, reduce_levels)?;
    Ok((
        DecodeRegion {
            x: full_x,
            y: full_y,
            width: full_w,
            height: full_h,
        },
        (rw, rh),
    ))
}

fn project_axis_to_full(
    origin: u32,
    extent: u32,
    dec_start: u32,
    dec_len: u32,
    reduce_levels: u8,
) -> Result<(u32, u32), ImageError> {
    let shift = u32::from(reduce_levels);
    if shift >= 31 {
        return Ok((0, extent));
    }
    let mut img_rx0 = origin;
    let mut img_rx1 = origin.saturating_add(extent);
    for _ in 0..reduce_levels {
        img_rx0 = img_rx0.div_ceil(2);
        img_rx1 = img_rx1.div_ceil(2);
    }
    let target_ax0 = u64::from(img_rx0) + u64::from(dec_start);
    let target_ax1 = target_ax0 + u64::from(dec_len);
    let abs_x0 = (target_ax0 << shift).max(u64::from(origin));
    let abs_x1 = (target_ax1 << shift).min(u64::from(origin) + u64::from(extent));
    let full_x = u32::try_from(abs_x0 - u64::from(origin))
        .map_err(|_| ImageError::Decode("JPX: region x overflow".into()))?;
    let full_w = u32::try_from(abs_x1.saturating_sub(abs_x0).max(1))
        .map_err(|_| ImageError::Decode("JPX: region width overflow".into()))?
        .min(extent.saturating_sub(full_x));
    Ok((full_x, full_w))
}

/// Allocate the renderer's final shared JPX output directly. The allocation is
/// uniquely owned while jp2lam fills it, then handed to `DecodedImage` unchanged.
#[allow(
    unsafe_code,
    reason = "Arc::new_zeroed_slice hands back MaybeUninit; see SAFETY comment"
)]
fn zeroed_arc(len: usize) -> Arc<[u8]> {
    let data = Arc::<[u8]>::new_zeroed_slice(len);
    // SAFETY: `new_zeroed_slice` initialized every `u8` to a valid zero value.
    unsafe { data.assume_init() }
}

fn decoder_limits(limits: &DecodeLimits) -> Jp2DecodeLimits {
    let defaults = Jp2DecodeLimits::default();
    Jp2DecodeLimits {
        max_input_bytes: defaults
            .max_input_bytes
            .min(usize::try_from(limits.max_input_bytes).unwrap_or(usize::MAX)),
        max_pixels: limits.max_pixels,
        max_working_bytes: defaults
            .max_working_bytes
            .min(usize::try_from(limits.max_working_bytes).unwrap_or(usize::MAX)),
        ..defaults
    }
}

fn component_sample_to_u8(
    value: i32,
    precision: u32,
    max_sample: u32,
    right_shift: u32,
    preserve_palette_index: bool,
) -> u8 {
    if preserve_palette_index {
        return value.clamp(0, max_sample.min(255) as i32) as u8;
    }
    if precision < 8 {
        ((value.clamp(0, max_sample as i32) as u32) << (8 - precision)).min(255) as u8
    } else {
        let value = if right_shift > 0 {
            value >> right_shift
        } else {
            value
        };
        value.clamp(0, 255) as u8
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::{
        JpxCodec, JpxColorSpace, component_sample_to_u8, decoder_limits, load_aware_budget,
        parse_jpx_concurrency,
    };
    use crate::color::{ColorSpaceDesc, ColorSpaceFamily};
    use crate::image::codec::{DecodeLimits, DecodedFormat, ImageCodec};
    use crate::image::{DecodeParameters, ImageDescriptor, ImageError, StreamFilter};
    use jp2lam::DecodeConcurrency;

    #[test]
    fn jpx_concurrency_override_accepts_bare_counts() {
        assert_eq!(
            parse_jpx_concurrency("serial"),
            Some(DecodeConcurrency::Serial)
        );
        assert_eq!(
            parse_jpx_concurrency(" 1 "),
            Some(DecodeConcurrency::Serial)
        );
        assert_eq!(
            parse_jpx_concurrency("4"),
            Some(DecodeConcurrency::Budgeted(4))
        );
        assert_eq!(
            parse_jpx_concurrency("budgeted:1"),
            Some(DecodeConcurrency::Budgeted(1))
        );
        assert_eq!(
            parse_jpx_concurrency("Budgeted:3"),
            Some(DecodeConcurrency::Budgeted(3))
        );
        assert_eq!(parse_jpx_concurrency("0"), None);
        assert_eq!(parse_jpx_concurrency("budgeted:0"), None);
        assert_eq!(parse_jpx_concurrency("auto"), None);
        assert_eq!(parse_jpx_concurrency("fast"), None);
    }

    #[test]
    fn saturated_load_can_fall_back_to_one_decode_worker() {
        assert_eq!(
            load_aware_budget(usize::MAX),
            DecodeConcurrency::Budgeted(1)
        );
    }

    #[test]
    fn sub8_pdf_palette_indices_are_not_color_widened() {
        assert_eq!(component_sample_to_u8(15, 4, 15, 0, true), 15);
        assert_eq!(
            component_sample_to_u8(15, 4, 15, 0, false),
            240,
            "ordinary 4-bit color components retain PDFium's widening"
        );
    }

    #[test]
    fn renderer_limits_are_pushed_into_jp2_decode() {
        let renderer = DecodeLimits {
            max_input_bytes: 2048,
            max_pixels: 1234,
            max_output_bytes: 4096,
            max_working_bytes: 3072,
            ..DecodeLimits::default()
        };
        let mapped = decoder_limits(&renderer);
        assert_eq!(mapped.max_pixels, 1234);
        assert_eq!(mapped.max_input_bytes, 2048);
        assert_eq!(mapped.max_working_bytes, 3072);
    }

    /// A limit the full-size image exceeds still serves a decode at the size
    /// a page draws it, and the refusal says a limit was hit.
    #[test]
    fn working_limit_follows_the_decoded_resolution() {
        let side = 512u32;
        let rgb: Vec<u8> = (0..side * side * 3).map(|i| (i * 31 % 251) as u8).collect();
        let image = jp2lam::Image::from_rgb_bytes(side, side, &rgb).expect("rgb image");
        let encoded = jp2lam::encode(&image, &jp2lam::EncodeOptions::default()).expect("encode");
        let descriptor = base_descriptor(side, side, 8, None);
        let limits = DecodeLimits {
            max_working_bytes: 6 << 20,
            ..DecodeLimits::default()
        };
        let codec = JpxCodec::default();
        let refused = codec
            .decode(&encoded, &descriptor, &DecodeParameters::default(), &limits)
            .expect_err("full size exceeds the limit")
            .to_string();
        assert!(refused.contains("limit exceeded"), "{refused}");

        let drawn = DecodeParameters {
            target_size: Some((side / 4, side / 4)),
            ..DecodeParameters::default()
        };
        let decoded = codec
            .decode(&encoded, &descriptor, &drawn, &limits)
            .expect("the drawn size fits");
        assert!(decoded.width < side, "decoded at {}", decoded.width);
    }

    fn base_descriptor(
        width: u32,
        height: u32,
        bpc: u8,
        cs: Option<ColorSpaceDesc>,
    ) -> ImageDescriptor {
        ImageDescriptor {
            width,
            height,
            bits_per_component: bpc,
            color_space: cs,
            is_mask: false,
            interpolate: false,
            filters: vec![StreamFilter::Jpx],
            object: None,
        }
    }

    #[test]
    fn decode_region_matches_full_decode_crop_at_full_and_reduced_resolutions() {
        let w = 64u32;
        let h = 64u32;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 4) & 0xff) as u8);
                rgb.push(((y * 4) & 0xff) as u8);
                rgb.push((((x + y) * 2) & 0xff) as u8);
            }
        }
        let img = jp2lam::Image::from_rgb_bytes(w, h, &rgb).expect("rgb image");
        let options = jp2lam::EncodeOptions {
            rate_control: Some(jp2lam::RateControl::Lossless),
            ..Default::default()
        };
        let encoded = jp2lam::encode(&img, &options).expect("encode");
        let codec = JpxCodec::default();
        let desc = base_descriptor(w, h, 8, None);
        let limits = DecodeLimits::default();

        // Full resolution region decode
        let full = codec
            .decode(&encoded, &desc, &DecodeParameters::default(), &limits)
            .expect("full decode");
        let region = (12, 16, 20, 24);
        let cropped = codec
            .decode_region(&encoded, &desc, &DecodeParameters::default(), region, &limits)
            .expect("region decode");
        assert_eq!((cropped.width, cropped.height), (20, 24));
        assert_eq!(cropped.format, DecodedFormat::Rgb8);
        for row in 0..24usize {
            let full_off = ((16 + row) * full.width as usize + 12) * 3;
            let crop_off = row * cropped.stride;
            assert_eq!(
                &cropped.data[crop_off..crop_off + 20 * 3],
                &full.data[full_off..full_off + 20 * 3]
            );
        }

        // Reduced resolution region decode (64x64 -> 32x32)
        let red_params = DecodeParameters {
            target_size: Some((24, 24)),
            ..Default::default()
        };
        let full_red = codec
            .decode(&encoded, &desc, &red_params, &limits)
            .expect("reduced full decode");
        assert_eq!((full_red.width, full_red.height), (32, 32));
        let red_region = (4, 6, 12, 10);
        let crop_red = codec
            .decode_region(&encoded, &desc, &red_params, red_region, &limits)
            .expect("reduced region decode");
        assert_eq!((crop_red.width, crop_red.height), (12, 10));
        for row in 0..10usize {
            let full_off = ((6 + row) * full_red.width as usize + 4) * 3;
            let crop_off = row * crop_red.stride;
            assert_eq!(
                &crop_red.data[crop_off..crop_off + 12 * 3],
                &full_red.data[full_off..full_off + 12 * 3]
            );
        }

        // Mismatched descriptor dimensions are rejected on decode_region so callers
        // never project UV coordinates against the wrong SIZ grid.
        let mismatched = base_descriptor(w * 2, h * 2, 8, None);
        let err = codec.decode_region(&encoded, &mismatched, &DecodeParameters::default(), region, &limits);
        assert!(matches!(err, Err(ImageError::Decode(_))));
    }

    #[test]
    fn cielab_devicen_cmyk_alpha_and_icc_retention_work_cleanly() {
        let w = 16u32;
        let h = 16u32;
        let codec = JpxCodec::default();
        let limits = DecodeLimits::default();

        // 1) CIELab with PDF /Lab fallback
        let lab_samples: Vec<u8> = (0..(w * h * 3) as usize).map(|i| (i * 7) as u8).collect();
        let lab_img = jp2lam::Image::from_rgb_bytes(w, h, &lab_samples).expect("lab carrier");
        let lab_req = jp2lam::EncodeRequest::new(jp2lam::EncodeOptions::default())
            .with_color_space(jp2lam::ExtendedColorSpace::CieLab)
            .with_color_encoding(jp2lam::ExtendedColorEncoding::CieLab { default_d50: true });
        let lab_bytes = jp2lam::encode_with_request(&lab_img, &lab_req).expect("encode lab");
        let lab_meta = codec
            .inspect_color_metadata(&lab_bytes, &limits)
            .expect("inspect lab");
        assert_eq!(lab_meta.colorspace, JpxColorSpace::CieLab);
        let lab_desc = base_descriptor(
            w,
            h,
            8,
            Some(ColorSpaceDesc {
                family: ColorSpaceFamily::Lab,
                components: 3,
                object: None,
            }),
        );
        let lab_out = codec
            .decode(&lab_bytes, &lab_desc, &DecodeParameters::default(), &limits)
            .expect("decode lab");
        assert_eq!(lab_out.format, DecodedFormat::Rgb8);

        // 2) DeviceN(2) -> Multi2 fallback
        let comps2 = vec![
            jp2lam::Component {
                data: vec![64; (w * h) as usize],
                width: w,
                height: h,
                precision: 8,
                signed: false,
                dx: 1,
                dy: 1,
            },
            jp2lam::Component {
                data: vec![192; (w * h) as usize],
                width: w,
                height: h,
                precision: 8,
                signed: false,
                dx: 1,
                dy: 1,
            },
        ];
        let img2 = jp2lam::Image {
            width: w,
            height: h,
            colorspace: jp2lam::ColorSpace::Gray,
            components: comps2,
        };
        let req2 = jp2lam::EncodeRequest::new(jp2lam::EncodeOptions::default())
            .with_color_space(jp2lam::ExtendedColorSpace::DeviceN(2))
            .with_color_encoding(jp2lam::ExtendedColorEncoding::DeviceN { channels: 2 });
        let bytes2 = jp2lam::encode_with_request(&img2, &req2).expect("encode devicen 2");
        let desc2 = base_descriptor(
            w,
            h,
            8,
            Some(ColorSpaceDesc {
                family: ColorSpaceFamily::DeviceN,
                components: 2,
                object: None,
            }),
        );
        let out2 = codec
            .decode(&bytes2, &desc2, &DecodeParameters::default(), &limits)
            .expect("decode devicen 2");
        assert_eq!(out2.format, DecodedFormat::Multi2);

        // 3) 5-comp CMYK+Alpha: ignore_alpha=true -> Cmyk8, ignore_alpha=false -> ImageError::Decode
        let cmyka = vec![40u8; (w * h * 5) as usize];
        let view_cmyka =
            jp2lam::ImageView::from_cmyk_alpha8_interleaved(w, h, &cmyka).expect("cmyka view");
        let req_cmyka = jp2lam::EncodeRequest::new(jp2lam::EncodeOptions::default())
            .with_color_space(jp2lam::ExtendedColorSpace::Cmyk)
            .with_color_encoding(jp2lam::ExtendedColorEncoding::Cmyk)
            .with_channel_roles(vec![
                jp2lam::ChannelRole::Color(1),
                jp2lam::ChannelRole::Color(2),
                jp2lam::ChannelRole::Color(3),
                jp2lam::ChannelRole::Color(4),
                jp2lam::ChannelRole::UnassociatedAlpha,
            ]);
        let bytes_cmyka =
            jp2lam::encode_view_with_request(view_cmyka, &req_cmyka).expect("encode cmyka");
        let cmyk_desc = base_descriptor(
            w,
            h,
            8,
            Some(ColorSpaceDesc {
                family: ColorSpaceFamily::DeviceCmyk,
                components: 4,
                object: None,
            }),
        );
        let out_cmyk = codec
            .decode(
                &bytes_cmyka,
                &cmyk_desc,
                &DecodeParameters {
                    ignore_alpha: true,
                    ..Default::default()
                },
                &limits,
            )
            .expect("decode cmyk+a ignoring alpha");
        assert_eq!(out_cmyk.format, DecodedFormat::Cmyk8);
        let err_cmyka = codec.decode(
            &bytes_cmyka,
            &cmyk_desc,
            &DecodeParameters {
                ignore_alpha: false,
                ..Default::default()
            },
            &limits,
        );
        assert!(matches!(err_cmyka, Err(ImageError::Decode(_))));

        // 4) ICC retention (both standard METH=3 and legacy METH=2)
        let fake_icc = {
            let mut icc = vec![0u8; 132];
            icc[0..4].copy_from_slice(&132u32.to_be_bytes());
            icc[12..16].copy_from_slice(b"prtr");
            icc[16..20].copy_from_slice(b"CMYK");
            icc[20..24].copy_from_slice(b"XYZ ");
            icc[36..40].copy_from_slice(b"acsp");
            icc
        };
        let cmyk_img =
            jp2lam::Image::from_cmyk_bytes(w, h, &vec![50u8; (w * h * 4) as usize]).expect("cmyk");
        for enc in [
            jp2lam::ExtendedColorEncoding::any_icc(
                fake_icc.clone(),
                jp2lam::ExtendedIccComponentModel::Cmyk,
            )
            .expect("any_icc"),
            jp2lam::ExtendedColorEncoding::legacy_jp2_icc(
                fake_icc.clone(),
                jp2lam::ExtendedIccComponentModel::Cmyk,
            )
            .expect("legacy_icc"),
        ] {
            let req = jp2lam::EncodeRequest::new(jp2lam::EncodeOptions::default())
                .with_color_space(jp2lam::ExtendedColorSpace::Cmyk)
                .with_color_encoding(enc);
            let encoded = jp2lam::encode_with_request(&cmyk_img, &req).expect("encode icc");
            let meta = codec
                .inspect_color_metadata(&encoded, &limits)
                .expect("inspect icc");
            assert_eq!(meta.colorspace, JpxColorSpace::Cmyk);
            assert_eq!(meta.icc_profile.as_deref(), Some(fake_icc.as_slice()));
        }
    }
}
