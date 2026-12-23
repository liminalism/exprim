//! Narrow JPEG 2000 decoder entry points.
//!
//! This module starts with the Annex I JP2 container and Annex A codestream
//! header slice of the decoder plan. Later Tier-2 and Tier-1 stages should
//! consume these typed headers rather than reparsing marker bytes.

mod codestream;
mod jp2_parse;
mod pool;
pub(crate) mod reconstruct;
mod stats;
pub(crate) mod t1;
#[cfg(test)]
mod t1_reference;
pub(crate) mod t2;
mod working_set;

use crate::error::Result;
use crate::model::{
    ChannelRole, ColorEncoding, ColorSpace, ExtendedColorEncoding, ExtendedColorSpace, Image,
    MAX_CODESTREAM_COMPONENTS,
};
use std::io::{Read, Write};
use std::sync::{Arc, OnceLock};

pub use pool::{DEFAULT_DECODE_BUFFER_POOL_BYTES, Jp2BufferPool};
pub use stats::Jp2DecodeStats;
use stats::StatsSink;

pub use crate::j2k::decode_markers::{
    CodSegment, CodeBlockStyle, CodestreamHeader, ComponentSiz, PrecinctSize, ProgressionOrder,
    QcdSegment, QuantizationStep, QuantizationStyle, SizSegment, WaveletTransform,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeMetadata {
    pub width: u32,
    pub height: u32,
    pub colorspace: ColorSpace,
    pub color_encoding: ColorEncoding,
    pub has_ipr_metadata: bool,
    pub codestream: CodestreamHeader,
    pub tile_part_count: usize,
    pub first_tile_payload_len: usize,
    /// An in-codestream opacity channel declared by a `cdef` box, when present.
    /// The consumer surfaces it as a soft mask (PDF `/SMaskInData`); request
    /// [`DecodeOutputFormat::Rgba8`] to receive the interleaved alpha plane.
    pub in_data_alpha: Option<InDataAlpha>,
    /// Output channel count of the container's `pclr`/`cmap` palette, when the
    /// file has one. The single codestream component is an index; `colorspace`
    /// above already reflects the *expanded* channels. A consumer whose own
    /// format overrides the colour space (PDF `/Indexed` over `/JPXDecode`)
    /// should set [`DecodeRequest::ignore_container_palette`] and read the
    /// index component directly.
    pub container_palette_channels: Option<u8>,
}

impl DecodeMetadata {
    /// Number of highest wavelet resolutions a decode at `resolution` omits:
    /// `0` for [`DecodeResolution::Full`], the requested count for
    /// [`DecodeResolution::ReduceLevels`], and the level
    /// [`DecodeResolution::AtLeast`] settles on for its footprint.
    ///
    /// Every decode path selects its reduction with this same rule, and the
    /// resolution request affects a decode only through it. Two decodes of one
    /// codestream that agree on it, and on every other request field,
    /// therefore produce the same samples, so a cache of reduced decodes can be
    /// keyed by this level rather than by the footprint that was asked for.
    pub fn reduce_levels(&self, resolution: DecodeResolution) -> Result<u8> {
        select_reduce_levels(&self.codestream, resolution)
    }

    /// Dimensions produced by a full-image decode at `resolution`.
    ///
    /// This lets callers allocate a final destination before calling
    /// [`Jp2Decoder::decode_into`], including for reduced-resolution requests.
    pub fn decoded_dimensions(&self, resolution: DecodeResolution) -> Result<(u32, u32)> {
        let reduce_levels = self.reduce_levels(resolution)?;
        let siz = &self.codestream.siz;
        let (x0, x1) = reduced_axis_bounds(
            siz.x_origin,
            siz.x_origin.saturating_add(siz.width),
            reduce_levels,
        );
        let (y0, y1) = reduced_axis_bounds(
            siz.y_origin,
            siz.y_origin.saturating_add(siz.height),
            reduce_levels,
        );
        Ok((x1 - x0, y1 - y0))
    }
}

/// A JPEG 2000 in-codestream opacity channel (from a `cdef` box).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InDataAlpha {
    /// The codestream component carrying opacity.
    pub component: u16,
    /// Whether the colour channels are premultiplied by this opacity.
    pub premultiplied: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecodeResolution {
    /// Reconstruct every wavelet resolution.
    Full,
    /// Omit this many highest wavelet resolutions.
    ReduceLevels(u8),
    /// Select the lowest-cost resolution that remains at least this large
    /// after applying the quality margin.
    AtLeast {
        width: u32,
        height: u32,
        quality_margin: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeOutputFormat {
    /// Preserve the compatibility decoder's planar integer [`Image`] output.
    NativePlanarI32,
    /// Write one packed 8-bit grayscale sample per pixel.
    Gray8,
    /// Write packed 8-bit grayscale and opacity samples (the codestream must
    /// carry a `cdef` opacity channel).
    GrayA8,
    /// Write packed 8-bit red, green, and blue samples.
    Rgb8,
    /// Write packed 8-bit red, green, blue, and a constant opaque X pad byte
    /// (`255`). No codestream alpha is required — intended for renderer
    /// destinations that own a four-byte RGBX/BGRA surface.
    Rgbx8,
    /// Write packed 8-bit red, green, blue, and opacity samples (the codestream
    /// must carry a `cdef` opacity channel).
    Rgba8,
    /// Write packed 8-bit blue, green, red, and opacity (or opaque `255` when
    /// the codestream has no alpha plane). Stays on the direct packed path for
    /// ordinary RGB images that a renderer wants in BGRA order.
    Bgra8,
    /// Write packed 8-bit cyan, magenta, yellow, and black samples.
    Cmyk8,
}

impl DecodeOutputFormat {
    /// Packed samples per pixel for this format (native planar output is not
    /// interleaved and reports one).
    fn component_count(self) -> usize {
        match self {
            DecodeOutputFormat::NativePlanarI32 | DecodeOutputFormat::Gray8 => 1,
            DecodeOutputFormat::GrayA8 => 2,
            DecodeOutputFormat::Rgb8 => 3,
            DecodeOutputFormat::Rgbx8
            | DecodeOutputFormat::Rgba8
            | DecodeOutputFormat::Bgra8
            | DecodeOutputFormat::Cmyk8 => 4,
        }
    }

    /// How many leading components form the colour set that shares the
    /// multiple-component transform. Any further component (a CMYK `K` plane or
    /// an in-data opacity plane) is auxiliary and is reconstructed under its own
    /// transform, so this is *not* `component_count().min(3)` — Gray+alpha has
    /// two output channels but only one colour channel.
    fn colour_component_count(self) -> usize {
        match self {
            DecodeOutputFormat::NativePlanarI32
            | DecodeOutputFormat::Gray8
            | DecodeOutputFormat::GrayA8 => 1,
            DecodeOutputFormat::Rgb8
            | DecodeOutputFormat::Rgbx8
            | DecodeOutputFormat::Rgba8
            | DecodeOutputFormat::Bgra8
            | DecodeOutputFormat::Cmyk8 => 3,
        }
    }

    /// Whether the format needs an in-codestream opacity plane. Opaque pad
    /// formats (`Rgbx8`, `Bgra8`) do not — they synthesize `255` when alpha is
    /// absent and use the real plane when present.
    fn requires_encoded_alpha(self) -> bool {
        matches!(self, DecodeOutputFormat::Rgba8 | DecodeOutputFormat::GrayA8)
    }

    /// Bytes per packed pixel (native planar is not a packed layout).
    pub fn bytes_per_pixel(self) -> usize {
        self.component_count()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeConcurrency {
    /// Decode on the caller's thread.
    Serial,
    /// Contribute at most this many Tier-1 tasks to jp2lam's process-wide
    /// executor. Concurrent budgeted requests share the executor's physical
    /// thread cap; this value never creates or owns a private thread pool.
    Budgeted(usize),
}

/// A rectangular region of interest to decode.
///
/// Coordinates and extent are always expressed in the **full-resolution image
/// grid**, regardless of any [`DecodeResolution`] reduction requested alongside
/// it. When combined with `ReduceLevels`/`AtLeast`, the region is projected to
/// the selected reduced resolution and the returned raster is exactly the
/// crop of the reduced image that the region covers — byte-for-byte identical
/// to cropping a full (region-less) decode at the same resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodeRequest {
    pub resolution: DecodeResolution,
    pub output: DecodeOutputFormat,
    pub region: Option<DecodeRegion>,
    pub concurrency: DecodeConcurrency,
    /// Decode a palettized JP2 to its raw index component instead of expanding
    /// the container's `pclr`/`cmap` palette.
    ///
    /// A JP2 may carry its own palette, but an embedding format can override
    /// the colour space and supply its own. PDF does exactly that: for a
    /// `/JPXDecode` image with an `/Indexed` `/ColorSpace`, ISO 32000-1 §7.4.9
    /// makes the PDF space authoritative, so the codestream's single component
    /// is an index into the *PDF* palette and the container's palette must not
    /// be applied. Applying it yields channels the consumer will misread — a
    /// 3-column `pclr` looks like RGB but may hold DeviceN inks.
    pub ignore_container_palette: bool,
    /// Hard ceilings applied before header-driven allocation and packet work.
    pub limits: DecodeLimits,
}

/// Resource ceilings for decoding untrusted JP2/J2K data.
///
/// The defaults accommodate large document pages while preventing a tiny
/// marker stream from requesting effectively unbounded image, precinct,
/// packet, or code-block state. Callers processing trusted archival imagery
/// may raise individual ceilings explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    /// Maximum encoded JP2/J2K source length.
    pub max_input_bytes: usize,
    /// Maximum full-resolution reference-grid pixels (`width * height`).
    pub max_pixels: u64,
    /// Maximum precincts across all components and resolutions of one tile.
    pub max_precincts: usize,
    /// Maximum packets across all layers of one tile.
    pub max_packets: usize,
    /// Maximum code-block states across all subbands of one tile.
    pub max_code_blocks: usize,
    /// Ceiling on the memory one decode request may hold: its output, the
    /// coefficient planes and transform scratch of the tiles in flight, and
    /// the parsed codestream structure. Only what the request decodes counts,
    /// so a reduced resolution, a region or a tiled stream needs less than
    /// the image's full size suggests. A multi-tile decode lowers its
    /// parallelism to fit before it fails with
    /// [`Jp2LamError::LimitExceeded`](crate::Jp2LamError::LimitExceeded).
    /// Inspecting or preparing a stream checks the structure alone. Code-block
    /// state is bounded separately, by `max_code_blocks`.
    pub max_working_bytes: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: 512 * 1024 * 1024,
            max_pixels: 100_000_000,
            max_precincts: 4_000_000,
            max_packets: 16_000_000,
            max_code_blocks: 8_000_000,
            max_working_bytes: 1024 * 1024 * 1024,
        }
    }
}

impl Default for DecodeRequest {
    fn default() -> Self {
        Self {
            resolution: DecodeResolution::Full,
            output: DecodeOutputFormat::NativePlanarI32,
            region: None,
            concurrency: DecodeConcurrency::Serial,
            ignore_container_palette: false,
            limits: DecodeLimits::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRaster {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub format: DecodeOutputFormat,
    pub data: Vec<u8>,
}

/// Caller-owned destination for [`Jp2Decoder::decode_into`].
///
/// `stride` is the number of bytes between the start of consecutive rows and
/// must be at least `width * format.bytes_per_pixel()`. The buffer must hold
/// at least `stride * height` bytes. Rows are written starting at byte 0 of
/// each row; any padding past the active row width is left untouched.
#[derive(Debug)]
pub struct DecodeTarget<'a> {
    pub data: &'a mut [u8],
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub format: DecodeOutputFormat,
    /// Reserved; must be `false` until premultiplied output is implemented.
    pub premultiplied: bool,
}

/// Metadata returned by [`Jp2Decoder::decode_into`] after a successful write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeIntoInfo {
    pub width: u32,
    pub height: u32,
    pub format: DecodeOutputFormat,
    pub stride: usize,
}

#[derive(Debug, Clone)]
pub enum DecodeResult {
    Native(Image),
    Raster(DecodedRaster),
}

struct DecodeScratch {
    tier1: t1::Tier1Scratch,
    /// Persistent per-worker Tier-1 scratch buffers reused across tiles and
    /// across calls on the same [`Jp2Decoder`].
    tier1_workers: Vec<t1::Tier1Scratch>,
    tier2: t2::Tier2Scratch,
    synth97_workers: Vec<crate::dwt::LevelSynthScratch>,
    synth53_workers: Vec<crate::dwt::LevelSynth53Scratch>,
    pool: Arc<Jp2BufferPool>,
    workers: usize,
}

impl DecodeScratch {
    fn new() -> Self {
        Self::with_pool(Arc::new(Jp2BufferPool::default()))
    }

    fn with_pool(pool: Arc<Jp2BufferPool>) -> Self {
        Self {
            tier1: t1::Tier1Scratch::new(),
            tier1_workers: Vec::new(),
            tier2: t2::Tier2Scratch::new(),
            synth97_workers: Vec::new(),
            synth53_workers: Vec::new(),
            pool,
            workers: 1,
        }
    }

    fn clear_idle(&mut self) {
        self.tier1 = t1::Tier1Scratch::new();
        self.tier1_workers = Vec::new();
        self.tier2.clear();
        self.synth97_workers.clear();
        self.synth97_workers.shrink_to_fit();
        self.synth53_workers.clear();
        self.synth53_workers.shrink_to_fit();
        self.pool.clear();
    }
}

/// Borrowed, pre-parsed JP2/J2K container + codestream view for zero-reparse
/// inspection followed by decode.
///
/// Unlike [`inspect_jp2_with_limits`], preparing this handle never heap-copies
/// embedded ICC profile bytes; the codestream and tile-part slices borrow
/// directly from `bytes`.
#[derive(Debug, Clone)]
pub struct PreparedJp2<'a> {
    core: Arc<ParsedJp2Core<'a>>,
}

impl<'a> PreparedJp2<'a> {
    pub fn width(&self) -> u32 {
        self.core.header.width
    }

    pub fn height(&self) -> u32 {
        self.core.header.height
    }

    pub fn colorspace(&self) -> ColorSpace {
        self.core.header.colorspace
    }

    pub fn extended_colorspace(&self) -> ExtendedColorSpace {
        self.core.header.extended_colorspace
    }

    pub fn icc_profile_bytes(&self) -> Option<&[u8]> {
        self.core.raw_icc
    }

    pub fn channel_roles(&self) -> &[ChannelRole] {
        &self.core.header.channel_roles
    }

    pub fn in_data_alpha(&self) -> Option<InDataAlpha> {
        self.core.header.alpha.map(|alpha| InDataAlpha {
            component: alpha.component as u16,
            premultiplied: alpha.premultiplied,
        })
    }

    pub fn container_palette_channels(&self) -> Option<u8> {
        self.core
            .header
            .palette
            .as_ref()
            .map(|palette| palette.channel_count() as u8)
    }

    pub fn codestream(&self) -> &CodestreamHeader {
        &self.core.codestream
    }

    #[allow(dead_code)]
    pub(crate) fn tlm_entries(&self) -> &[crate::j2k::decode_markers::TlmEntry] {
        &self.core.tlm_entries
    }

    pub fn reduce_levels(&self, resolution: DecodeResolution) -> Result<u8> {
        select_reduce_levels(&self.core.codestream, resolution)
    }

    pub fn decoded_dimensions(&self, resolution: DecodeResolution) -> Result<(u32, u32)> {
        let reduce_levels = self.reduce_levels(resolution)?;
        let siz = &self.core.codestream.siz;
        let (x0, x1) = reduced_axis_bounds(
            siz.x_origin,
            siz.x_origin.saturating_add(siz.width),
            reduce_levels,
        );
        let (y0, y1) = reduced_axis_bounds(
            siz.y_origin,
            siz.y_origin.saturating_add(siz.height),
            reduce_levels,
        );
        Ok((x1 - x0, y1 - y0))
    }
}

/// Parse JP2/J2K framing and main headers once into a borrowed [`PreparedJp2`]
/// handle without copying embedded ICC profiles.
pub fn prepare_jp2<'a>(bytes: &'a [u8], limits: &DecodeLimits) -> Result<PreparedJp2<'a>> {
    validate_input_bytes(bytes.len(), limits)?;
    let mut stats = StatsSink::disabled();
    let core = parse_jp2_core_with_options(bytes, &mut stats, false, false, true, false, limits)?;
    Ok(PreparedJp2 {
        core: Arc::new(core),
    })
}

/// Compute the wavelet reduction level for `resolution` by reading only up to
/// the first `SOT` marker, without copying ICC profiles or scanning tile-parts.
pub fn inspect_jp2_header_for_reduction(
    bytes: &[u8],
    resolution: DecodeResolution,
    limits: &DecodeLimits,
) -> Result<u8> {
    validate_input_bytes(bytes.len(), limits)?;
    if resolution == DecodeResolution::Full {
        return Ok(0);
    }
    let codestream_bytes = if bytes.starts_with(&MARKER_SOC) {
        bytes
    } else {
        jp2_parse::parse_jp2_with_options(
            bytes,
            jp2_parse::ParseOptions {
                materialize_palette: false,
                retain_icc: false,
            },
        )?
        .codestream
    };
    let main_view = codestream::parse_main_header_view(codestream_bytes, limits.max_working_bytes)?;
    let codestream = CodestreamHeader::from_marker_segments(
        main_view.main_header_segments.iter().copied(),
        main_view.first_tile_header,
        1,
    )?;
    let pixels = u64::from(codestream.siz.width)
        .checked_mul(u64::from(codestream.siz.height))
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("image pixel count overflow".into()))?;
    if pixels > limits.max_pixels {
        return Err(crate::Jp2LamError::LimitExceeded(format!(
            "image pixel count {pixels} exceeds decode limit {}",
            limits.max_pixels
        )));
    }
    select_reduce_levels(&codestream, resolution)
}

pub struct Jp2Decoder {
    scratch: DecodeScratch,
}

impl std::fmt::Debug for Jp2Decoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Jp2Decoder").finish_non_exhaustive()
    }
}

impl Default for Jp2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Jp2Decoder {
    /// Construct a decoder session with reusable, lazily grown working memory
    /// and a default byte-capped [`Jp2BufferPool`].
    pub fn new() -> Self {
        Self {
            scratch: DecodeScratch::new(),
        }
    }

    /// Construct a decoder session sharing an external [`Jp2BufferPool`] (for
    /// example one session-scoped pool shared across render workers).
    pub fn with_buffer_pool(pool: Arc<Jp2BufferPool>) -> Self {
        Self {
            scratch: DecodeScratch::with_pool(pool),
        }
    }

    /// Replace the [`Jp2BufferPool`] this session checks planes out of and
    /// parks finished planes into.
    pub fn set_buffer_pool(&mut self, pool: Arc<Jp2BufferPool>) {
        if !Arc::ptr_eq(&self.scratch.pool, &pool) {
            self.scratch.pool = pool;
        }
    }

    /// The [`Jp2BufferPool`] currently attached to this decoder session.
    pub fn buffer_pool(&self) -> &Arc<Jp2BufferPool> {
        &self.scratch.pool
    }

    /// Drop retained Tier-1 code-block scratch and clear the attached
    /// [`Jp2BufferPool`].
    pub fn release_idle_memory(&mut self) {
        self.scratch.clear_idle();
    }

    /// Decode one image while retaining bounded Tier-1 scratch for later calls.
    pub fn decode(&mut self, bytes: &[u8], request: &DecodeRequest) -> Result<DecodeResult> {
        self.decode_with_cancel_opt(bytes, request, None)
    }

    /// Cooperative-cancellation variant of [`Self::decode`].
    pub fn decode_cancellable(
        &mut self,
        bytes: &[u8],
        request: &DecodeRequest,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<DecodeResult> {
        self.decode_with_cancel_opt(bytes, request, Some(is_cancelled))
    }

    /// Decode a pre-parsed [`PreparedJp2`] handle without re-parsing container
    /// or codestream framing.
    pub fn decode_prepared(
        &mut self,
        prepared: &PreparedJp2<'_>,
        request: &DecodeRequest,
    ) -> Result<DecodeResult> {
        self.decode_prepared_with_cancel_opt(prepared, request, None)
    }

    /// Cooperative-cancellation variant of [`Self::decode_prepared`].
    pub fn decode_prepared_cancellable(
        &mut self,
        prepared: &PreparedJp2<'_>,
        request: &DecodeRequest,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<DecodeResult> {
        self.decode_prepared_with_cancel_opt(prepared, request, Some(is_cancelled))
    }

    fn decode_with_cancel_opt(
        &mut self,
        bytes: &[u8],
        request: &DecodeRequest,
        cancel: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<DecodeResult> {
        if cancel.is_some_and(|f| f()) {
            return Err(crate::Jp2LamError::Cancelled);
        }
        validate_decode_request(request)?;
        validate_input_bytes(bytes.len(), &request.limits)?;
        let thread_count = decode_thread_count(request.concurrency)?;
        run_with_decode_workers(thread_count, |worker_count| {
            self.scratch.workers = worker_count;
            let mut stats = StatsSink::disabled();
            decode_jp2_request_with_scratch(bytes, request, &mut self.scratch, cancel, &mut stats)
        })
    }

    fn decode_prepared_with_cancel_opt(
        &mut self,
        prepared: &PreparedJp2<'_>,
        request: &DecodeRequest,
        cancel: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<DecodeResult> {
        if cancel.is_some_and(|f| f()) {
            return Err(crate::Jp2LamError::Cancelled);
        }
        validate_decode_request(request)?;
        validate_prepared_scope(&prepared.core, request.ignore_container_palette)?;
        let thread_count = decode_thread_count(request.concurrency)?;
        run_with_decode_workers(thread_count, |worker_count| {
            self.scratch.workers = worker_count;
            let mut stats = StatsSink::disabled();
            decode_prepared_request_with_scratch(
                &prepared.core,
                request,
                request.ignore_container_palette,
                &mut self.scratch,
                cancel,
                &mut stats,
            )
        })
    }

    /// [`Self::decode`] with decoder-internal stage attribution.
    ///
    /// Stage timers run on the request's own path (packed direct output,
    /// reduced resolution, region), unlike [`decode_jp2_with_stats`], which
    /// profiles the compatibility planar decode. Tier-1 runs serially while
    /// profiling so per-pass timings form one timeline.
    pub fn decode_with_stats(
        &mut self,
        bytes: &[u8],
        request: &DecodeRequest,
    ) -> Result<(DecodeResult, Jp2DecodeStats)> {
        validate_decode_request(request)?;
        validate_input_bytes(bytes.len(), &request.limits)?;
        let mut stats = Jp2DecodeStats::default();
        let total_start = std::time::Instant::now();
        let result = {
            let mut sink = StatsSink::enabled(&mut stats);
            // Tier-1 stays serial under an enabled sink whatever the budget;
            // the budget still decides whether later stages may fan out.
            self.scratch.workers = decode_thread_count(request.concurrency)?;
            decode_jp2_request_with_scratch(bytes, request, &mut self.scratch, None, &mut sink)?
        };
        stats.total_ns = u64::try_from(total_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        Ok((result, stats))
    }

    /// Decode into a caller-owned packed buffer.
    ///
    /// The request's `output` field is ignored; the target's `format` is used.
    /// v1 requires the stream to take the packed 8-bit direct path (no palette
    /// expansion, no sub-8-bit planar fallback). On success the logical
    /// `width × height` rectangle is fully written; row padding past the
    /// active pixels is left unchanged.
    pub fn decode_into(
        &mut self,
        bytes: &[u8],
        request: &DecodeRequest,
        target: DecodeTarget<'_>,
    ) -> Result<DecodeIntoInfo> {
        self.decode_into_with_cancel_opt(bytes, request, target, None)
    }

    /// Cooperative-cancellation variant of [`Self::decode_into`].
    pub fn decode_into_cancellable(
        &mut self,
        bytes: &[u8],
        request: &DecodeRequest,
        target: DecodeTarget<'_>,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<DecodeIntoInfo> {
        self.decode_into_with_cancel_opt(bytes, request, target, Some(is_cancelled))
    }

    /// Decode a pre-parsed [`PreparedJp2`] handle directly into `target`.
    pub fn decode_prepared_into(
        &mut self,
        prepared: &PreparedJp2<'_>,
        request: &DecodeRequest,
        target: DecodeTarget<'_>,
    ) -> Result<DecodeIntoInfo> {
        self.decode_prepared_into_with_cancel_opt(prepared, request, target, None)
    }

    /// Cooperative-cancellation variant of [`Self::decode_prepared_into`].
    pub fn decode_prepared_into_cancellable(
        &mut self,
        prepared: &PreparedJp2<'_>,
        request: &DecodeRequest,
        target: DecodeTarget<'_>,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<DecodeIntoInfo> {
        self.decode_prepared_into_with_cancel_opt(prepared, request, target, Some(is_cancelled))
    }

    fn validate_decode_target(target: &DecodeTarget<'_>) -> Result<()> {
        if target.premultiplied {
            return Err(crate::Jp2LamError::InvalidInput(
                "decode_into premultiplied output is not implemented".into(),
            ));
        }
        if matches!(target.format, DecodeOutputFormat::NativePlanarI32) {
            return Err(crate::Jp2LamError::InvalidInput(
                "decode_into requires a packed output format".into(),
            ));
        }
        let bpp = target.format.bytes_per_pixel();
        let min_stride = (target.width as usize).checked_mul(bpp).ok_or_else(|| {
            crate::Jp2LamError::InvalidInput("decode_into stride overflow".into())
        })?;
        if target.stride < min_stride {
            return Err(crate::Jp2LamError::InvalidInput(format!(
                "decode_into stride {} < minimum {min_stride}",
                target.stride
            )));
        }
        let need = target
            .stride
            .checked_mul(target.height as usize)
            .ok_or_else(|| {
                crate::Jp2LamError::InvalidInput("decode_into buffer size overflow".into())
            })?;
        if target.data.len() < need {
            return Err(crate::Jp2LamError::InvalidInput(format!(
                "decode_into buffer len {} < required {need}",
                target.data.len()
            )));
        }
        Ok(())
    }

    fn decode_into_with_cancel_opt(
        &mut self,
        bytes: &[u8],
        request: &DecodeRequest,
        target: DecodeTarget<'_>,
        cancel: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<DecodeIntoInfo> {
        if cancel.is_some_and(|f| f()) {
            return Err(crate::Jp2LamError::Cancelled);
        }
        Self::validate_decode_target(&target)?;
        let mut into_request = request.clone();
        into_request.output = target.format;
        validate_decode_request(&into_request)?;
        validate_input_bytes(bytes.len(), &into_request.limits)?;

        let thread_count = decode_thread_count(into_request.concurrency)?;
        run_with_decode_workers(thread_count, |worker_count| {
            self.scratch.workers = worker_count;
            decode_jp2_into_with_scratch(bytes, &into_request, target, &mut self.scratch, cancel)
        })
    }

    fn decode_prepared_into_with_cancel_opt(
        &mut self,
        prepared: &PreparedJp2<'_>,
        request: &DecodeRequest,
        target: DecodeTarget<'_>,
        cancel: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<DecodeIntoInfo> {
        if cancel.is_some_and(|f| f()) {
            return Err(crate::Jp2LamError::Cancelled);
        }
        Self::validate_decode_target(&target)?;
        let mut into_request = request.clone();
        into_request.output = target.format;
        validate_decode_request(&into_request)?;
        validate_prepared_scope(&prepared.core, into_request.ignore_container_palette)?;

        let thread_count = decode_thread_count(into_request.concurrency)?;
        run_with_decode_workers(thread_count, |worker_count| {
            self.scratch.workers = worker_count;
            if let Some(info) = decode_packed_direct_core_into(
                &prepared.core,
                &into_request,
                into_request.ignore_container_palette,
                target,
                &mut self.scratch,
                cancel,
            )? {
                return Ok(info);
            }
            Err(crate::Jp2LamError::DecodeFailed(
                "decode_into requires the packed 8-bit direct path; this colorspace/format combination needs planar output".into(),
            ))
        })
    }
}

fn decode_jp2_into_with_scratch(
    bytes: &[u8],
    request: &DecodeRequest,
    target: DecodeTarget<'_>,
    scratch: &mut DecodeScratch,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<DecodeIntoInfo> {
    if let Some(info) = decode_packed_direct_into(bytes, request, target, scratch, cancel)? {
        return Ok(info);
    }
    Err(crate::Jp2LamError::DecodeFailed(
        "decode_into requires the packed 8-bit direct path; palette expansion or this colorspace/format combination needs planar output".into(),
    ))
}

/// Parse the JP2 wrapper and JPEG 2000 Part 1 main header.
///
/// This is the first tactical decoder slice: it validates the container,
/// extracts the first `jp2c` codestream box, and decodes the SIZ/COD/QCD marker
/// segments needed by packet and Tier-1 decoding.
pub fn inspect_jp2(bytes: &[u8]) -> Result<DecodeMetadata> {
    let limits = DecodeLimits::default();
    inspect_jp2_with_limits(bytes, &limits)
}

/// Extended JP2/J2K metadata returned by [`inspect_jp2_extended_with_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExtendedDecodeMetadata {
    pub metadata: DecodeMetadata,
    pub extended_colorspace: ExtendedColorSpace,
    pub extended_color_encoding: ExtendedColorEncoding,
    pub channel_roles: Vec<ChannelRole>,
    pub icc_profile_bytes: Option<Vec<u8>>,
}

/// Inspect JP2/J2K metadata under caller-supplied resource ceilings.
pub fn inspect_jp2_with_limits(bytes: &[u8], limits: &DecodeLimits) -> Result<DecodeMetadata> {
    Ok(inspect_jp2_extended_with_limits(bytes, limits)?.metadata)
}

/// Inspect extended JP2/J2K metadata (including unrestricted ICC bytes,
/// `ChannelRole` definitions, and Part-2 colour spaces) under resource ceilings.
pub fn inspect_jp2_extended_with_limits(
    bytes: &[u8],
    limits: &DecodeLimits,
) -> Result<ExtendedDecodeMetadata> {
    inspect_jp2_extended_impl(bytes, limits, true)
}

fn inspect_jp2_extended_impl(
    bytes: &[u8],
    limits: &DecodeLimits,
    retain_icc: bool,
) -> Result<ExtendedDecodeMetadata> {
    validate_input_bytes(bytes.len(), limits)?;
    let mut stats = StatsSink::disabled();
    // Metadata describes the file as authored, palette and all.
    let core = parse_jp2_core_with_options(bytes, &mut stats, false, false, true, retain_icc, limits)?;
    let first_payload = core.parts.tile_parts[0].payload;
    let metadata = DecodeMetadata {
        width: core.header.width,
        height: core.header.height,
        colorspace: core.header.colorspace,
        color_encoding: core.header.color_encoding,
        has_ipr_metadata: core.header.has_ipr_metadata,
        first_tile_payload_len: first_payload.len(),
        tile_part_count: core.parts.tile_parts.len(),
        in_data_alpha: core.header.alpha.map(|alpha| InDataAlpha {
            component: alpha.component as u16,
            premultiplied: alpha.premultiplied,
        }),
        container_palette_channels: core
            .header
            .palette
            .as_ref()
            .map(|palette| palette.channel_count() as u8),
        codestream: core.codestream,
    };
    Ok(ExtendedDecodeMetadata {
        metadata,
        extended_colorspace: core.header.extended_colorspace,
        extended_color_encoding: core.header.extended_color_encoding,
        channel_roles: core.header.channel_roles,
        icc_profile_bytes: if retain_icc {
            core.raw_icc.map(|bytes| bytes.to_vec())
        } else {
            None
        },
    })
}

/// Decode a Part 1 JP2 image or bare J2K codestream into the crate's native
/// [`Image`] model.
///
/// This currently targets unsigned 8–16-bit grayscale, sRGB, CMYK, and
/// palette-mapped images. All five Part 1 progression orders, explicit
/// precinct partitions, SOP/EPH packet delimiters, and packet-boundary
/// multi-tile-parts are supported. MQ context reset, pass termination,
/// vertical-causal contexts, predictable termination, and segmentation symbols
/// are supported; selective arithmetic bypass remains outside this slice.
pub fn decode_jp2(bytes: &[u8]) -> Result<Image> {
    let limits = DecodeLimits::default();
    validate_input_bytes(bytes.len(), &limits)?;
    let mut stats = StatsSink::disabled();
    let mut scratch = DecodeScratch::new();
    decode_jp2_impl(
        bytes,
        DecodeResolution::Full,
        None,
        &mut stats,
        &mut scratch,
        false,
        &limits,
    )
}

/// Decode a JP2/J2K image and return decoder-internal stage attribution.
///
/// The compatibility [`decode_jp2`] path does not start timers or update
/// counters; callers opt into the small profiling cost through this function.
pub fn decode_jp2_with_stats(bytes: &[u8]) -> Result<(Image, Jp2DecodeStats)> {
    let limits = DecodeLimits::default();
    validate_input_bytes(bytes.len(), &limits)?;
    let mut stats = Jp2DecodeStats::default();
    let mut scratch = DecodeScratch::new();
    let total_start = std::time::Instant::now();
    let image = {
        let mut sink = StatsSink::enabled(&mut stats);
        decode_jp2_impl(
            bytes,
            DecodeResolution::Full,
            None,
            &mut sink,
            &mut scratch,
            false,
            &limits,
        )?
    };
    stats.total_ns = u64::try_from(total_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Ok((image, stats))
}

pub fn decode_jp2_request(bytes: &[u8], request: &DecodeRequest) -> Result<DecodeResult> {
    validate_decode_request(request)?;
    validate_input_bytes(bytes.len(), &request.limits)?;
    let thread_count = decode_thread_count(request.concurrency)?;
    let mut scratch = DecodeScratch::new();
    run_with_decode_workers(thread_count, |worker_count| {
        scratch.workers = worker_count;
        let mut stats = StatsSink::disabled();
        decode_jp2_request_with_scratch(bytes, request, &mut scratch, None, &mut stats)
    })
}

fn validate_decode_request(request: &DecodeRequest) -> Result<()> {
    if let Some(region) = &request.region {
        if region.width == 0 || region.height == 0 {
            return Err(crate::Jp2LamError::InvalidInput(
                "decode region must have non-zero width and height".into(),
            ));
        }
        region
            .x
            .checked_add(region.width)
            .and_then(|_| region.y.checked_add(region.height))
            .ok_or_else(|| {
                crate::Jp2LamError::InvalidInput("decode region extent overflows".into())
            })?;
    }
    decode_thread_count(request.concurrency)?;
    Ok(())
}

fn validate_input_bytes(length: usize, limits: &DecodeLimits) -> Result<()> {
    if length > limits.max_input_bytes {
        return Err(crate::Jp2LamError::LimitExceeded(format!(
            "JP2/J2K input length {length} exceeds decode limit {}",
            limits.max_input_bytes
        )));
    }
    Ok(())
}

/// A region window as an absolute coefficient rectangle in the reduced
/// tile-component reference grid (resolution `L'`, the reconstructed sample
/// grid). Used to restrict Tier-1 to the code blocks whose subband footprints
/// influence the region's output pixels.
#[derive(Debug, Clone, Copy)]
struct RegionSpatial {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

/// Retain a code block iff its packed rectangle intersects the region window
/// computed for its subband. A block with no matching subband window lies
/// wholly outside the region's inverse-DWT support and is dropped.
fn code_block_intersects_region(
    windows: &[t2::RegionBandWindow],
    block: &t2::DecodedCodeBlock,
) -> bool {
    windows.iter().any(|w| {
        w.resolution == block.resolution
            && w.band == block.band
            && block.x0 < w.x1
            && w.x0 < block.x1
            && block.y0 < w.y1
            && w.y0 < block.y1
    })
}

/// Conservative inverse-lifting support margin (in coefficient samples) added
/// per synthesis level when projecting a region window to coarser resolutions.
fn region_margin(transform: WaveletTransform) -> u32 {
    match transform {
        WaveletTransform::Reversible53 => 2,
        WaveletTransform::Irreversible97 => 5,
    }
}

fn decode_thread_count(concurrency: DecodeConcurrency) -> Result<usize> {
    match concurrency {
        DecodeConcurrency::Serial => Ok(1),
        DecodeConcurrency::Budgeted(0) => Err(crate::Jp2LamError::InvalidInput(
            "decode concurrency budget must be at least one".into(),
        )),
        DecodeConcurrency::Budgeted(threads) => Ok(threads),
    }
}

/// Stable process-wide executor for budgeted decode work. Multiple concurrent
/// `Budgeted(N)` requests share this physical thread cap; `N` controls how many
/// long-lived Tier-1 tasks that request contributes, not a private pool size.
fn shared_decode_pool() -> Result<&'static rayon::ThreadPool> {
    static POOL: OnceLock<core::result::Result<rayon::ThreadPool, String>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let thread_count = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1);
        rayon::ThreadPoolBuilder::new()
            .num_threads(thread_count)
            .thread_name(|index| format!("jp2lam-shared-{index}"))
            .build()
            .map_err(|error| {
                format!("could not create {thread_count}-thread shared decode pool: {error}")
            })
    });
    pool.as_ref()
        .map_err(|message| crate::Jp2LamError::DecodeFailed(message.clone()))
}

fn run_with_decode_workers<T: Send>(
    requested_workers: usize,
    decode: impl FnOnce(usize) -> Result<T> + Send,
) -> Result<T> {
    if requested_workers == 1 {
        return decode(1);
    }
    let pool = shared_decode_pool()?;
    let worker_count = requested_workers.min(pool.current_num_threads()).max(1);
    pool.install(|| decode(worker_count))
}

fn decode_jp2_request_with_scratch(
    bytes: &[u8],
    request: &DecodeRequest,
    scratch: &mut DecodeScratch,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<DecodeResult> {
    let core = parse_jp2_core(
        bytes,
        stats,
        request.ignore_container_palette,
        true,
        &request.limits,
    )?;
    decode_prepared_request_with_scratch(
        &core,
        request,
        request.ignore_container_palette,
        scratch,
        cancel,
        stats,
    )
}

fn decode_prepared_request_with_scratch(
    core: &ParsedJp2Core<'_>,
    request: &DecodeRequest,
    ignore_container_palette: bool,
    scratch: &mut DecodeScratch,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<DecodeResult> {
    let region_spatial = match request.region {
        Some(region) => {
            let reduce_levels = select_reduce_levels(&core.codestream, request.resolution)?;
            let (spatial, _) = project_region(&core.codestream.siz, region, reduce_levels)?;
            Some(spatial)
        }
        None => None,
    };
    if request.output != DecodeOutputFormat::NativePlanarI32 {
        if let Some(raster) = decode_packed_direct_core(
            core,
            ignore_container_palette,
            request.resolution,
            request.output,
            region_spatial,
            scratch,
            &request.limits,
            cancel,
            stats,
        )? {
            return Ok(DecodeResult::Raster(raster));
        }
    }
    let image = decode_jp2_core_impl(
        core,
        ignore_container_palette,
        request.resolution,
        region_spatial,
        stats,
        scratch,
        &request.limits,
        cancel,
    )?;
    match request.output {
        DecodeOutputFormat::NativePlanarI32 => Ok(DecodeResult::Native(image)),
        format => {
            let pack_start = stats.start();
            let raster = pack_image_8bit(&image, format)?;
            stats.finish(pack_start, |stats, elapsed| {
                stats.output_pack_ns = stats.output_pack_ns.saturating_add(elapsed);
            });
            Ok(DecodeResult::Raster(raster))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_packed_direct_core(
    core: &ParsedJp2Core<'_>,
    ignore_container_palette: bool,
    resolution: DecodeResolution,
    format: DecodeOutputFormat,
    region: Option<RegionSpatial>,
    scratch: &mut DecodeScratch,
    limits: &DecodeLimits,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<Option<DecodedRaster>> {
    let Some(parameters) =
        packed_direct_parameters(core, ignore_container_palette, resolution, format)?
    else {
        return Ok(None);
    };
    let (canvas_x0, canvas_y0, out_width, out_height) =
        packed_output_geometry(&core.codestream, parameters.reduce_levels, region)?;
    let stride = out_width
        .checked_mul(parameters.channels)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("packed output stride overflow".into()))?;
    let total = stride
        .checked_mul(out_height)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("packed output size overflow".into()))?;
    let active_tiles =
        collect_active_packed_tiles(core, region, parameters.reduce_levels, canvas_x0, canvas_y0)?;
    let tiles_in_flight = working_set::plan_packed_tiles(
        core,
        &active_tiles,
        &parameters,
        region,
        (out_width, out_height),
        scratch.workers,
        limits,
    )?;
    let mut data = vec![0u8; total];
    decode_packed_direct_to_target(
        core,
        ignore_container_palette,
        region,
        scratch,
        limits,
        &parameters,
        &active_tiles,
        tiles_in_flight,
        &mut data,
        stride,
        cancel,
        stats,
    )?;

    Ok(Some(DecodedRaster {
        width: out_width as u32,
        height: out_height as u32,
        stride,
        format,
        data,
    }))
}

fn decode_packed_direct_into(
    bytes: &[u8],
    request: &DecodeRequest,
    target: DecodeTarget<'_>,
    scratch: &mut DecodeScratch,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Option<DecodeIntoInfo>> {
    let mut stats = StatsSink::disabled();
    let core = parse_jp2_core(
        bytes,
        &mut stats,
        request.ignore_container_palette,
        true,
        &request.limits,
    )?;
    decode_packed_direct_core_into(
        &core,
        request,
        request.ignore_container_palette,
        target,
        scratch,
        cancel,
    )
}

fn decode_packed_direct_core_into(
    core: &ParsedJp2Core<'_>,
    request: &DecodeRequest,
    ignore_container_palette: bool,
    target: DecodeTarget<'_>,
    scratch: &mut DecodeScratch,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Option<DecodeIntoInfo>> {
    let mut stats = StatsSink::disabled();
    let Some(parameters) =
        packed_direct_parameters(core, ignore_container_palette, request.resolution, target.format)?
    else {
        return Ok(None);
    };
    let region = request
        .region
        .map(|region| project_region(&core.codestream.siz, region, parameters.reduce_levels))
        .transpose()?
        .map(|(spatial, _)| spatial);
    let (canvas_x0, canvas_y0, out_width, out_height) =
        packed_output_geometry(&core.codestream, parameters.reduce_levels, region)?;
    if target.width as usize != out_width || target.height as usize != out_height {
        return Err(crate::Jp2LamError::InvalidInput(format!(
            "decode_into target {}x{} does not match decoded {}x{}",
            target.width, target.height, out_width, out_height
        )));
    }
    let active_tiles =
        collect_active_packed_tiles(core, region, parameters.reduce_levels, canvas_x0, canvas_y0)?;
    let tiles_in_flight = working_set::plan_packed_tiles(
        core,
        &active_tiles,
        &parameters,
        region,
        (out_width, out_height),
        scratch.workers,
        &request.limits,
    )?;
    decode_packed_direct_to_target(
        core,
        ignore_container_palette,
        region,
        scratch,
        &request.limits,
        &parameters,
        &active_tiles,
        tiles_in_flight,
        target.data,
        target.stride,
        cancel,
        &mut stats,
    )?;
    Ok(Some(DecodeIntoInfo {
        width: target.width,
        height: target.height,
        format: target.format,
        stride: target.stride,
    }))
}

#[derive(Debug, Clone, Copy)]
struct PackedDirectParameters {
    expected_space: ColorSpace,
    reduce_levels: u8,
    channels: usize,
    colour_channels: usize,
    active_components: usize,
    layout: reconstruct::PackedLayout,
    has_palette: bool,
}

fn effective_header_palette<'a>(
    header: &'a jp2_parse::Jp2Header,
    ignore_container_palette: bool,
) -> (Option<&'a jp2_parse::Palette>, ColorSpace) {
    if ignore_container_palette && header.palette.is_some() {
        (None, ColorSpace::Gray)
    } else {
        (header.palette.as_ref(), header.colorspace)
    }
}

fn packed_direct_parameters(
    core: &ParsedJp2Core<'_>,
    ignore_container_palette: bool,
    resolution: DecodeResolution,
    format: DecodeOutputFormat,
) -> Result<Option<PackedDirectParameters>> {
    let expected_spaces: &[ColorSpace] = match format {
        DecodeOutputFormat::Gray8 | DecodeOutputFormat::GrayA8 => &[ColorSpace::Gray],
        // sYCC streams decode to packed sRGB bytes via a specialized kernel.
        DecodeOutputFormat::Rgb8
        | DecodeOutputFormat::Rgbx8
        | DecodeOutputFormat::Rgba8
        | DecodeOutputFormat::Bgra8 => &[ColorSpace::Srgb, ColorSpace::YCbCr],
        DecodeOutputFormat::Cmyk8 => &[ColorSpace::Cmyk],
        DecodeOutputFormat::NativePlanarI32 => return Ok(None),
    };
    let (palette, expected_space) =
        effective_header_palette(&core.header, ignore_container_palette);
    if !expected_spaces.contains(&expected_space) {
        return Ok(None);
    }
    let channels = format.component_count();
    let colour_channels = format.colour_component_count();
    let layout = reconstruct::PackedLayout::from_format(format);
    if let Some(pal) = palette {
        if core.codestream.siz.components.len() != 1 {
            return Ok(None);
        }
        let cols = pal.output_columns.len();
        if format.requires_encoded_alpha() && cols < channels {
            return Ok(None);
        }
        if matches!(format, DecodeOutputFormat::Cmyk8) && cols < 4 {
            return Ok(None);
        }
        if matches!(
            format,
            DecodeOutputFormat::Rgb8 | DecodeOutputFormat::Rgbx8 | DecodeOutputFormat::Bgra8
        ) && cols < 3
        {
            return Ok(None);
        }
        let reduce_levels = select_reduce_levels(&core.codestream, resolution)?;
        return Ok(Some(PackedDirectParameters {
            expected_space,
            reduce_levels,
            channels,
            colour_channels,
            active_components: 1,
            layout,
            has_palette: true,
        }));
    }
    if format.requires_encoded_alpha() {
        if matches!(format, DecodeOutputFormat::Rgba8) && core.header.alpha.is_none() {
            return Ok(None);
        }
        if matches!(format, DecodeOutputFormat::GrayA8) && core.header.component_count != 2 {
            return Ok(None);
        }
    }
    let reduce_levels = select_reduce_levels(&core.codestream, resolution)?;
    let total_components = core.codestream.siz.components.len();
    let active_components = match format {
        DecodeOutputFormat::Gray8 => 1,
        DecodeOutputFormat::Rgbx8 => colour_channels.min(total_components),
        DecodeOutputFormat::Bgra8 => total_components.min(colour_channels + 1),
        _ => channels.min(total_components),
    };
    Ok(Some(PackedDirectParameters {
        expected_space,
        reduce_levels,
        channels,
        colour_channels,
        active_components,
        layout,
        has_palette: false,
    }))
}

fn packed_canvas_geometry(
    header: &CodestreamHeader,
    reduce_levels: u8,
) -> Result<(u32, u32, usize, usize)> {
    let siz = &header.siz;
    let (canvas_x0, canvas_x1) =
        reduced_axis_bounds(siz.x_origin, siz.x_origin + siz.width, reduce_levels);
    let (canvas_y0, canvas_y1) =
        reduced_axis_bounds(siz.y_origin, siz.y_origin + siz.height, reduce_levels);
    let out_width = usize::try_from(canvas_x1 - canvas_x0)
        .map_err(|_| crate::Jp2LamError::DecodeFailed("packed canvas width overflow".into()))?;
    let out_height = usize::try_from(canvas_y1 - canvas_y0)
        .map_err(|_| crate::Jp2LamError::DecodeFailed("packed canvas height overflow".into()))?;
    Ok((canvas_x0, canvas_y0, out_width, out_height))
}

fn packed_output_geometry(
    header: &CodestreamHeader,
    reduce_levels: u8,
    region: Option<RegionSpatial>,
) -> Result<(u32, u32, usize, usize)> {
    let Some(region) = region else {
        return packed_canvas_geometry(header, reduce_levels);
    };
    let width = usize::try_from(region.x1.saturating_sub(region.x0))
        .map_err(|_| crate::Jp2LamError::DecodeFailed("packed ROI width overflow".into()))?;
    let height = usize::try_from(region.y1.saturating_sub(region.y0))
        .map_err(|_| crate::Jp2LamError::DecodeFailed("packed ROI height overflow".into()))?;
    if width == 0 || height == 0 {
        return Err(crate::Jp2LamError::DecodeFailed(
            "packed ROI has zero extent".into(),
        ));
    }
    Ok((region.x0, region.y0, width, height))
}

fn region_margin_for_header(header: &CodestreamHeader) -> u32 {
    let mut margin = region_margin(header.cod.transform);
    for c in 0..header.siz.components.len() {
        margin = margin.max(region_margin(header.transform_for(c)));
    }
    margin
}

fn can_use_windowed_region(
    header: &CodestreamHeader,
    active_components: usize,
    region: Option<RegionSpatial>,
) -> bool {
    if region.is_none() {
        return false;
    }
    let levels = header.cod.decomposition_levels;
    if levels == 0 || !reconstruct::use_common_even_dwt(header) {
        return false;
    }
    if header
        .siz
        .components
        .iter()
        .any(|c| c.dx != 1 || c.dy != 1)
    {
        return false;
    }
    for c in 0..active_components {
        if header.transform_for(c) == WaveletTransform::Reversible53 {
            let prec = u32::from(header.siz.components[c].precision);
            let max_coeff = 1u32.checked_shl(prec.saturating_add(1)).unwrap_or(u32::MAX);
            if !crate::dwt::i32_lifting_is_safe(max_coeff, levels, header.cod.use_mct) {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn decode_range_maybe_windowed(
    header: &CodestreamHeader,
    packets: &t2::DecodedTilePackets<'_>,
    range: std::ops::Range<usize>,
    allow_split: bool,
    window: Option<(usize, usize, &[crate::dwt::WindowedLevelGeom], &[(usize, usize, usize, usize)])>,
    scratch: &mut DecodeScratch,
    stats: &mut StatsSink<'_>,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Vec<t1::DecodedTileCoefficients>> {
    if let Some((rw, rh, levels, band_rects)) = window {
        t1::decode_tile_component_range_windowed_with_scratch(
            header,
            packets,
            range,
            rw,
            rh,
            levels,
            band_rects,
            stats,
            &mut scratch.tier1,
            &mut scratch.tier1_workers,
            scratch.workers,
            &scratch.pool,
            cancel,
        )
    } else {
        t1::decode_tile_component_range_with_scratch(
            header,
            packets,
            range,
            allow_split,
            stats,
            &mut scratch.tier1,
            &mut scratch.tier1_workers,
            scratch.workers,
            &scratch.pool,
            cancel,
        )
    }
}

struct ActivePackedTile<'a> {
    tile_index: u16,
    part_indices: &'a [usize],
    reduced_x0: u32,
    reduced_y0: u32,
    clip_x0: u32,
    clip_y0: u32,
    clip_x1: u32,
    clip_y1: u32,
    origin_x: usize,
    origin_y: usize,
    write_width: usize,
    write_height: usize,
}

#[repr(align(64))]
struct CacheAlignedDecode<T>(T);

fn collect_active_packed_tiles<'a>(
    core: &'a ParsedJp2Core<'_>,
    region: Option<RegionSpatial>,
    reduce_levels: u8,
    canvas_x0: u32,
    canvas_y0: u32,
) -> Result<Vec<ActivePackedTile<'a>>> {
    let mut active = Vec::with_capacity(core.tile_parts_by_tile.len());
    for (tile_index, part_indices) in core.tile_parts_by_tile.iter().enumerate() {
        let tile_index = u16::try_from(tile_index).map_err(|_| {
            crate::Jp2LamError::DecodeFailed("tile index exceeds Isot range".into())
        })?;
        let (x0, y0, width, height) = tile_rect(&core.codestream, tile_index)?;
        let (reduced_x0, reduced_x1) = reduced_axis_bounds(x0, x0 + width, reduce_levels);
        let (reduced_y0, reduced_y1) = reduced_axis_bounds(y0, y0 + height, reduce_levels);
        let outside_region = region.is_some_and(|region| {
            reduced_x0 >= region.x1
                || region.x0 >= reduced_x1
                || reduced_y0 >= region.y1
                || region.y0 >= reduced_y1
        });
        if outside_region {
            continue;
        }
        let clip_x0 = region.map_or(reduced_x0, |region| reduced_x0.max(region.x0));
        let clip_y0 = region.map_or(reduced_y0, |region| reduced_y0.max(region.y0));
        let clip_x1 = region.map_or(reduced_x1, |region| reduced_x1.min(region.x1));
        let clip_y1 = region.map_or(reduced_y1, |region| reduced_y1.min(region.y1));
        let write_width = (clip_x1 - clip_x0) as usize;
        let write_height = (clip_y1 - clip_y0) as usize;
        if write_width == 0 || write_height == 0 {
            continue;
        }
        active.push(ActivePackedTile {
            tile_index,
            part_indices,
            reduced_x0,
            reduced_y0,
            clip_x0,
            clip_y0,
            clip_x1,
            clip_y1,
            origin_x: (clip_x0 - canvas_x0) as usize,
            origin_y: (clip_y0 - canvas_y0) as usize,
            write_width,
            write_height,
        });
    }
    Ok(active)
}

/// Whether a packed tile decode finishes each component before it starts the
/// next, so only one component's planes are held at a time.
fn decodes_components_in_turn(
    header: &CodestreamHeader,
    parameters: &PackedDirectParameters,
) -> bool {
    parameters.active_components >= 2
        && parameters.expected_space != ColorSpace::YCbCr
        && !header.cod.use_mct
        && header
            .siz
            .components
            .iter()
            .take(parameters.active_components)
            .all(|c| (1..=31).contains(&c.precision) && c.dx == 1 && c.dy == 1)
}

#[allow(clippy::too_many_arguments)]
fn decode_single_packed_tile(
    core: &ParsedJp2Core<'_>,
    palette: Option<&jp2_parse::Palette>,
    region: Option<RegionSpatial>,
    tile: &ActivePackedTile<'_>,
    scratch: &mut DecodeScratch,
    limits: &DecodeLimits,
    parameters: &PackedDirectParameters,
    data: &mut [u8],
    stride: usize,
    origin_x: usize,
    origin_y: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    let (header, packets) = decode_tile_packets_filtered(
        core,
        tile.tile_index,
        tile.part_indices,
        parameters.reduce_levels,
        parameters.active_components,
        region,
        &mut scratch.tier2,
        stats,
        limits,
        cancel,
    )?;
    let use_windowed = can_use_windowed_region(&header, parameters.active_components, region);
    let win_data = if use_windowed {
        let margin = region_margin_for_header(&header);
        Some(t2::region_dwt_windows(
            &header,
            tile.clip_x0,
            tile.clip_y0,
            tile.clip_x1,
            tile.clip_y1,
            margin,
        )?)
    } else {
        None
    };
    let window_arg = win_data
        .as_ref()
        .map(|(levels, rects)| (tile.write_width, tile.write_height, levels.as_slice(), rects.as_slice()));
    let (source_x, source_y) = if use_windowed {
        (0usize, 0usize)
    } else {
        (
            (tile.clip_x0 - tile.reduced_x0) as usize,
            (tile.clip_y0 - tile.reduced_y0) as usize,
        )
    };
    let allow_split = region.is_none() && reconstruct::use_common_even_dwt(&header);
    let mut target = reconstruct::PackedWriteTarget {
        data,
        stride,
        channels: parameters.channels,
        origin_x,
        origin_y,
        source_x,
        source_y,
        width: tile.write_width,
        height: tile.write_height,
        layout: parameters.layout,
    };

    if let (true, Some(pal)) = (parameters.has_palette, palette) {
        let tier1_start = stats.start();
        let mut one = decode_range_maybe_windowed(
            &header,
            &packets,
            0..1,
            allow_split,
            window_arg,
            scratch,
            stats,
            cancel,
        )?;
        record_tier1_time(stats, tier1_start);
        let stitch_start = stats.start();
        reconstruct::reconstruct_palette_packed_u8_into(
            &header,
            one.remove(0),
            pal,
            parameters.channels,
            parameters.layout,
            target,
            scratch.workers,
            &scratch.pool,
            cancel,
            reconstruct::SynthScratches {
                s97: &mut scratch.synth97_workers,
                s53: &mut scratch.synth53_workers,
            },
            stats,
        )?;
        stats.finish(stitch_start, |stats, elapsed| {
            stats.tile_stitch_ns = stats.tile_stitch_ns.saturating_add(elapsed);
        });
        return Ok(());
    }

    if decodes_components_in_turn(&header, parameters) {
        for c in 0..parameters.active_components {
            let tier1_start = stats.start();
            let mut one = decode_range_maybe_windowed(
                &header,
                &packets,
                c..c + 1,
                allow_split,
                window_arg,
                scratch,
                stats,
                cancel,
            )?;
            record_tier1_time(stats, tier1_start);
            let tile_coeff = one.remove(0);
            let dst_channel = packed_channel_of_component(parameters.layout, c);
            reconstruct::reconstruct_component_channel_u8_into(
                &header,
                tile_coeff,
                dst_channel,
                &mut target,
                scratch.workers,
                &scratch.pool,
                cancel,
                reconstruct::SynthScratches {
                    s97: &mut scratch.synth97_workers,
                    s53: &mut scratch.synth53_workers,
                },
                stats,
            )?;
        }
        if matches!(parameters.layout, reconstruct::PackedLayout::Rgbx)
            || (matches!(parameters.layout, reconstruct::PackedLayout::Bgra)
                && parameters.active_components == 3)
        {
            fill_opaque_alpha(&mut target);
        }
        stats.update(|s| {
            s.output_pixels = s
                .output_pixels
                .saturating_add((tile.write_width * tile.write_height) as u64);
        });
        return Ok(());
    }

    let alpha_first_mct = parameters.active_components == 4
        && header.cod.use_mct
        && parameters.expected_space != ColorSpace::YCbCr
        && !matches!(parameters.layout, reconstruct::PackedLayout::Rgbx);
    if alpha_first_mct {
        let tier1_start = stats.start();
        let mut alpha_tiles = decode_range_maybe_windowed(
            &header,
            &packets,
            3..4,
            allow_split,
            window_arg,
            scratch,
            stats,
            cancel,
        )?;
        record_tier1_time(stats, tier1_start);
        let aux_u8 = reconstruct::reconstruct_aux_component_u8(
            &header,
            alpha_tiles.remove(0),
            &scratch.pool,
            stats,
        )?;
        let tier1_start2 = stats.start();
        let components = decode_range_maybe_windowed(
            &header,
            &packets,
            0..3,
            allow_split,
            window_arg,
            scratch,
            stats,
            cancel,
        )?;
        record_tier1_time(stats, tier1_start2);
        let stitch_start = stats.start();
        reconstruct::reconstruct_packed_u8_with_scratches_into(
            &header,
            parameters.expected_space,
            parameters.channels,
            parameters.colour_channels,
            parameters.layout,
            components,
            Some(&aux_u8),
            target,
            scratch.workers,
            &scratch.pool,
            cancel,
            reconstruct::SynthScratches {
                s97: &mut scratch.synth97_workers,
                s53: &mut scratch.synth53_workers,
            },
            stats,
        )?;
        stats.finish(stitch_start, |stats, elapsed| {
            stats.tile_stitch_ns = stats.tile_stitch_ns.saturating_add(elapsed);
        });
        return Ok(());
    }

    let tier1_start = stats.start();
    let components = decode_range_maybe_windowed(
        &header,
        &packets,
        0..parameters.active_components,
        allow_split,
        window_arg,
        scratch,
        stats,
        cancel,
    )?;
    record_tier1_time(stats, tier1_start);
    let stitch_start = stats.start();
    reconstruct::reconstruct_packed_u8_with_scratches_into(
        &header,
        parameters.expected_space,
        parameters.channels,
        parameters.colour_channels,
        parameters.layout,
        components,
        None,
        target,
        scratch.workers,
        &scratch.pool,
        cancel,
        reconstruct::SynthScratches {
            s97: &mut scratch.synth97_workers,
            s53: &mut scratch.synth53_workers,
        },
        stats,
    )?;
    stats.finish(stitch_start, |stats, elapsed| {
        stats.tile_stitch_ns = stats.tile_stitch_ns.saturating_add(elapsed);
    });
    Ok(())
}

fn blit_tile_to_target(
    src: &[u8],
    tile: &ActivePackedTile<'_>,
    channels: usize,
    dst: &mut [u8],
    stride: usize,
) {
    let row_bytes = tile.write_width * channels;
    for r in 0..tile.write_height {
        let src_off = r * row_bytes;
        let dst_off = (tile.origin_y + r) * stride + tile.origin_x * channels;
        dst[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_parallel_tile_worker(
    core: &ParsedJp2Core<'_>,
    palette: Option<&jp2_parse::Palette>,
    region: Option<RegionSpatial>,
    active_tiles: &[ActivePackedTile<'_>],
    pool: &Arc<Jp2BufferPool>,
    inner_workers: usize,
    limits: &DecodeLimits,
    parameters: &PackedDirectParameters,
    stride: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    cursor: &CacheAlignedDecode<std::sync::atomic::AtomicUsize>,
    cancelled: &CacheAlignedDecode<std::sync::atomic::AtomicBool>,
    first_err: &std::sync::Mutex<Option<crate::Jp2LamError>>,
    target_lock: &std::sync::Mutex<&mut [u8]>,
) {
    use std::sync::atomic::Ordering;

    let mut local_scratch = DecodeScratch::with_pool(Arc::clone(pool));
    local_scratch.workers = inner_workers;
    let mut tile_buf: Vec<u8> = Vec::new();
    loop {
        if cancelled.0.load(Ordering::Relaxed) {
            return;
        }
        let idx = cursor.0.fetch_add(1, Ordering::Relaxed);
        if idx >= active_tiles.len() {
            return;
        }
        if cancel.is_some_and(|f| f()) {
            cancelled.0.store(true, Ordering::Relaxed);
            return;
        }
        let tile = &active_tiles[idx];
        let tile_stride = tile.write_width * parameters.channels;
        let need = tile_stride * tile.write_height;
        tile_buf.resize(need, 0);
        let mut local_stats = StatsSink::disabled();
        let res = decode_single_packed_tile(
            core,
            palette,
            region,
            tile,
            &mut local_scratch,
            limits,
            parameters,
            &mut tile_buf[..need],
            tile_stride,
            0,
            0,
            cancel,
            &mut local_stats,
        );
        if let Err(err) = res {
            cancelled.0.store(true, Ordering::Relaxed);
            if let Ok(mut guard) = first_err.lock() {
                guard.get_or_insert(err);
            }
            return;
        }
        if let Ok(mut dst) = target_lock.lock() {
            blit_tile_to_target(&tile_buf[..need], tile, parameters.channels, *dst, stride);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_packed_tiles_parallel(
    core: &ParsedJp2Core<'_>,
    palette: Option<&jp2_parse::Palette>,
    region: Option<RegionSpatial>,
    active_tiles: &[ActivePackedTile<'_>],
    tiles_in_flight: usize,
    scratch: &DecodeScratch,
    limits: &DecodeLimits,
    parameters: &PackedDirectParameters,
    data: &mut [u8],
    stride: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    use rayon::prelude::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let task_count = scratch.workers.min(active_tiles.len()).min(tiles_in_flight);
    let inner_workers = (scratch.workers / task_count).max(1);
    let cursor = CacheAlignedDecode(AtomicUsize::new(0));
    let cancelled = CacheAlignedDecode(AtomicBool::new(false));
    let first_err: Mutex<Option<crate::Jp2LamError>> = Mutex::new(None);
    let target_lock: Mutex<&mut [u8]> = Mutex::new(data);

    (0..task_count).into_par_iter().for_each(|_| {
        run_parallel_tile_worker(
            core,
            palette,
            region,
            active_tiles,
            &scratch.pool,
            inner_workers,
            limits,
            parameters,
            stride,
            cancel,
            &cursor,
            &cancelled,
            &first_err,
            &target_lock,
        );
    });

    if let Ok(mut guard) = first_err.lock() {
        if let Some(err) = guard.take() {
            return Err(err);
        }
    }
    if cancelled.0.load(Ordering::Relaxed) {
        return Err(crate::Jp2LamError::Cancelled);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_packed_direct_to_target(
    core: &ParsedJp2Core<'_>,
    ignore_container_palette: bool,
    region: Option<RegionSpatial>,
    scratch: &mut DecodeScratch,
    limits: &DecodeLimits,
    parameters: &PackedDirectParameters,
    active_tiles: &[ActivePackedTile<'_>],
    tiles_in_flight: usize,
    data: &mut [u8],
    stride: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    let (palette, _) = effective_header_palette(&core.header, ignore_container_palette);
    if active_tiles.len() >= 2 && tiles_in_flight > 1 && !stats.is_enabled() {
        return decode_packed_tiles_parallel(
            core,
            palette,
            region,
            active_tiles,
            tiles_in_flight,
            scratch,
            limits,
            parameters,
            data,
            stride,
            cancel,
        );
    }
    for tile in active_tiles {
        if cancel.is_some_and(|f| f()) {
            return Err(crate::Jp2LamError::Cancelled);
        }
        decode_single_packed_tile(
            core,
            palette,
            region,
            tile,
            scratch,
            limits,
            parameters,
            data,
            stride,
            tile.origin_x,
            tile.origin_y,
            cancel,
            stats,
        )?;
    }

    Ok(())
}

/// Adds the Tier-1 time since `start` to the stats.
fn record_tier1_time(stats: &mut StatsSink<'_>, start: Option<std::time::Instant>) {
    stats.finish(start, |stats, elapsed| {
        stats.tier1_total_ns = stats.tier1_total_ns.saturating_add(elapsed);
    });
}

/// Output channel of component `c` in a packed layout: BGRA swaps the first
/// and third components, the other layouts keep component order.
fn packed_channel_of_component(layout: reconstruct::PackedLayout, c: usize) -> usize {
    match layout {
        reconstruct::PackedLayout::Bgra => match c {
            0 => 2,
            1 => 1,
            2 => 0,
            _ => 3,
        },
        reconstruct::PackedLayout::Sequential | reconstruct::PackedLayout::Rgbx => c,
    }
}

/// Sets the alpha byte of every four-byte pixel in the target window to 255.
fn fill_opaque_alpha(target: &mut reconstruct::PackedWriteTarget<'_>) {
    let (stride, origin_x, origin_y) = (target.stride, target.origin_x, target.origin_y);
    for y in 0..target.height {
        let row = &mut target.data[(origin_y + y) * stride + origin_x * 4
            ..(origin_y + y) * stride + (origin_x + target.width) * 4];
        for px in row.chunks_exact_mut(4) {
            px[3] = 255;
        }
    }
}

/// A crop rectangle in reduced-image pixel indices (0-based within the
/// reconstructed reduced image).
#[derive(Debug, Clone, Copy)]
struct CropRect {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

fn ceil_shift(value: u32, shift: u8) -> u32 {
    if shift == 0 {
        return value;
    }
    let add = (1u32 << shift) - 1;
    value.saturating_add(add) >> shift
}

/// Region-of-interest decode. `region` coordinates are in the FULL-resolution
/// image grid; they are projected to the selected reduced resolution, the
/// decoder restricts Tier-1 (single tile) or tile decoding (multi-tile) to the
/// covering coefficients, reconstructs the reduced image, and crops out exactly
/// the region's reduced raster. The result is byte-for-byte identical to the
/// same crop of a full decode.
/// Project a full-resolution-grid region to the reduced tile-component grid,
/// returning both the absolute coefficient window (`RegionSpatial`, used to
/// restrict decoding) and the reduced-pixel crop rectangle (`CropRect`, used to
/// slice the reconstructed image). Both derive from the same floor-start /
/// ceil-end projection so the region decode and a full-decode crop agree.
fn project_region(
    siz: &SizSegment,
    region: DecodeRegion,
    reduce_levels: u8,
) -> Result<(RegionSpatial, CropRect)> {
    let region_x1 = region.x.checked_add(region.width);
    let region_y1 = region.y.checked_add(region.height);
    let (region_x1, region_y1) = match (region_x1, region_y1) {
        (Some(x1), Some(y1)) if x1 <= siz.width && y1 <= siz.height => (x1, y1),
        _ => {
            return Err(crate::Jp2LamError::InvalidInput(format!(
                "decode region {}x{}+{}+{} lies outside the {}x{} image",
                region.width, region.height, region.x, region.y, siz.width, siz.height
            )));
        }
    };

    // Absolute reference-grid coordinates of the region and of the full reduced
    // image, then project the region to reduced pixel indices (floor start,
    // ceil end) so the crop covers every reduced pixel the region touches.
    let abs_x0 = siz.x_origin + region.x;
    let abs_y0 = siz.y_origin + region.y;
    let abs_x1 = siz.x_origin + region_x1;
    let abs_y1 = siz.y_origin + region_y1;
    let (img_rx0, img_rx1) =
        reduced_axis_bounds(siz.x_origin, siz.x_origin + siz.width, reduce_levels);
    let (img_ry0, img_ry1) =
        reduced_axis_bounds(siz.y_origin, siz.y_origin + siz.height, reduce_levels);
    let ax0 = (abs_x0 >> reduce_levels).clamp(img_rx0, img_rx1);
    let ay0 = (abs_y0 >> reduce_levels).clamp(img_ry0, img_ry1);
    let ax1 = ceil_shift(abs_x1, reduce_levels).clamp(ax0.max(img_rx0), img_rx1);
    let ay1 = ceil_shift(abs_y1, reduce_levels).clamp(ay0.max(img_ry0), img_ry1);
    // A non-empty full-resolution region always projects to at least one reduced
    // pixel; guard against a degenerate (fully clamped) window regardless.
    let ax1 = ax1.max(ax0 + 1).min(img_rx1);
    let ay1 = ay1.max(ay0 + 1).min(img_ry1);

    Ok((
        RegionSpatial {
            x0: ax0,
            y0: ay0,
            x1: ax1,
            y1: ay1,
        },
        CropRect {
            x0: ax0 - img_rx0,
            y0: ay0 - img_ry0,
            x1: ax1 - img_rx0,
            y1: ay1 - img_ry0,
        },
    ))
}

/// Crop a reconstructed planar image to a reduced-pixel rectangle.
fn crop_image(image: &Image, crop: CropRect) -> Result<Image> {
    let width = image.width as usize;
    let height = image.height as usize;
    let cx0 = crop.x0 as usize;
    let cy0 = crop.y0 as usize;
    let cx1 = crop.x1 as usize;
    let cy1 = crop.y1 as usize;
    if cx1 > width || cy1 > height || cx0 >= cx1 || cy0 >= cy1 {
        return Err(crate::Jp2LamError::DecodeFailed(
            "region crop rectangle is outside the reconstructed image".into(),
        ));
    }
    let crop_width = cx1 - cx0;
    let crop_height = cy1 - cy0;
    let components = image
        .components
        .iter()
        .map(|component| {
            let mut data = Vec::with_capacity(crop_width * crop_height);
            for row in cy0..cy1 {
                let start = row * width + cx0;
                data.extend_from_slice(&component.data[start..start + crop_width]);
            }
            crate::model::Component {
                data,
                width: crop_width as u32,
                height: crop_height as u32,
                precision: component.precision,
                signed: component.signed,
                dx: component.dx,
                dy: component.dy,
            }
        })
        .collect();
    Ok(Image {
        width: crop_width as u32,
        height: crop_height as u32,
        colorspace: image.colorspace,
        components,
    })
}

/// Crop a packed 8-bit raster to a reduced-pixel rectangle, re-striding it.
///
/// Only exercised by tests: the production packed-decode path produces an
/// ROI-sized raster directly (see `decode_packed_direct`) rather than
/// decoding full-size and cropping afterward, so this exists to give tests a
/// ground truth to compare the direct path against.
#[cfg(test)]
fn crop_raster(raster: &DecodedRaster, crop: CropRect) -> Result<DecodedRaster> {
    let width = raster.width as usize;
    let height = raster.height as usize;
    let channels = raster.format.component_count();
    let cx0 = crop.x0 as usize;
    let cy0 = crop.y0 as usize;
    let cx1 = crop.x1 as usize;
    let cy1 = crop.y1 as usize;
    if cx1 > width || cy1 > height || cx0 >= cx1 || cy0 >= cy1 {
        return Err(crate::Jp2LamError::DecodeFailed(
            "region crop rectangle is outside the reconstructed raster".into(),
        ));
    }
    let crop_width = cx1 - cx0;
    let crop_height = cy1 - cy0;
    let out_stride = crop_width * channels;
    let mut data = Vec::with_capacity(out_stride * crop_height);
    for row in cy0..cy1 {
        let start = row * raster.stride + cx0 * channels;
        data.extend_from_slice(&raster.data[start..start + out_stride]);
    }
    Ok(DecodedRaster {
        width: crop_width as u32,
        height: crop_height as u32,
        stride: out_stride,
        format: raster.format,
        data,
    })
}

fn decode_jp2_impl(
    bytes: &[u8],
    resolution: DecodeResolution,
    region: Option<RegionSpatial>,
    stats: &mut StatsSink<'_>,
    scratch: &mut DecodeScratch,
    ignore_container_palette: bool,
    limits: &DecodeLimits,
) -> Result<Image> {
    let core = parse_jp2_core(bytes, stats, ignore_container_palette, true, limits)?;
    decode_jp2_core_impl(
        &core,
        ignore_container_palette,
        resolution,
        region,
        stats,
        scratch,
        limits,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_jp2_core_impl(
    core: &ParsedJp2Core<'_>,
    ignore_container_palette: bool,
    resolution: DecodeResolution,
    region: Option<RegionSpatial>,
    stats: &mut StatsSink<'_>,
    scratch: &mut DecodeScratch,
    limits: &DecodeLimits,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Image> {
    let reduce_levels = select_reduce_levels(&core.codestream, resolution)?;
    let (effective_palette, effective_colorspace) =
        effective_header_palette(&core.header, ignore_container_palette);
    let reconstruct_space = if effective_palette.is_some() {
        ColorSpace::Gray
    } else {
        effective_colorspace
    };
    working_set::check_native(
        core,
        reduce_levels,
        region,
        effective_palette.map_or(0, |palette| palette.output_columns.len()),
        scratch.workers,
        limits,
    )?;
    let tile_parts = &core.tile_parts_by_tile;

    if tile_parts.len() == 1 {
        let (mut image, already_cropped) = decode_tile(
            core,
            reconstruct_space,
            0,
            &tile_parts[0],
            reduce_levels,
            region,
            stats,
            scratch,
            limits,
            cancel,
        )?;
        if let Some(region) = region {
            if !already_cropped {
                let (x0, y0, width, height) = tile_rect(&core.codestream, 0)?;
                let (reduced_x0, reduced_x1) = reduced_axis_bounds(x0, x0 + width, reduce_levels);
                let (reduced_y0, reduced_y1) = reduced_axis_bounds(y0, y0 + height, reduce_levels);
                image = crop_image(
                    &image,
                    CropRect {
                        x0: region.x0.saturating_sub(reduced_x0),
                        y0: region.y0.saturating_sub(reduced_y0),
                        x1: region.x1.min(reduced_x1).saturating_sub(reduced_x0),
                        y1: region.y1.min(reduced_y1).saturating_sub(reduced_y0),
                    },
                )?;
            }
        }
        if let Some(palette) = effective_palette {
            image = expand_palette(image, palette, effective_colorspace)?;
        }
        return Ok(image);
    }

    let siz = &core.codestream.siz;
    let (full_canvas_x0, _) =
        reduced_axis_bounds(siz.x_origin, siz.x_origin + siz.width, reduce_levels);
    let (full_canvas_y0, _) =
        reduced_axis_bounds(siz.y_origin, siz.y_origin + siz.height, reduce_levels);
    let canvas_x0 = region.map_or(full_canvas_x0, |region| region.x0);
    let canvas_y0 = region.map_or(full_canvas_y0, |region| region.y0);
    let mut image = match region {
        Some(region) => empty_decoded_image_region(&core.codestream, reconstruct_space, region)?,
        None => empty_decoded_image_reduced(&core.codestream, reconstruct_space, reduce_levels)?,
    };
    for (tile_index, part_indices) in tile_parts.iter().enumerate() {
        if cancel.is_some_and(|f| f()) {
            return Err(crate::Jp2LamError::Cancelled);
        }
        let tile_index = u16::try_from(tile_index).map_err(|_| {
            crate::Jp2LamError::DecodeFailed("tile index exceeds Isot range".into())
        })?;
        let (x0, y0, width, height) = tile_rect(&core.codestream, tile_index)?;
        let (reduced_x0, reduced_x1) = reduced_axis_bounds(x0, x0 + width, reduce_levels);
        let (reduced_y0, reduced_y1) = reduced_axis_bounds(y0, y0 + height, reduce_levels);
        if let Some(region) = region {
            if reduced_x0 >= region.x1
                || region.x0 >= reduced_x1
                || reduced_y0 >= region.y1
                || region.y0 >= reduced_y1
            {
                continue;
            }
        }
        let (tile_image, already_cropped) = decode_tile(
            core,
            reconstruct_space,
            tile_index,
            part_indices,
            reduce_levels,
            region,
            stats,
            scratch,
            limits,
            cancel,
        )?;
        let stitch_start = stats.start();
        let clip_x0 = region.map_or(reduced_x0, |region| reduced_x0.max(region.x0));
        let clip_y0 = region.map_or(reduced_y0, |region| reduced_y0.max(region.y0));
        let clip_x1 = region.map_or(reduced_x1, |region| reduced_x1.min(region.x1));
        let clip_y1 = region.map_or(reduced_y1, |region| reduced_y1.min(region.y1));
        let (src_x, src_y) = if already_cropped {
            (0, 0)
        } else {
            (clip_x0 - reduced_x0, clip_y0 - reduced_y0)
        };
        stitch_tile_clipped(
            &mut image,
            &tile_image,
            clip_x0 - canvas_x0,
            clip_y0 - canvas_y0,
            src_x,
            src_y,
            clip_x1 - clip_x0,
            clip_y1 - clip_y0,
        )?;
        stats.finish(stitch_start, |stats, elapsed| {
            stats.tile_stitch_ns = stats.tile_stitch_ns.saturating_add(elapsed);
        });
    }

    if let Some(palette) = effective_palette {
        image = expand_palette(image, palette, effective_colorspace)?;
    }

    Ok(image)
}

#[allow(clippy::too_many_arguments)]
fn decode_tile(
    core: &ParsedJp2Core<'_>,
    colorspace: ColorSpace,
    tile_index: u16,
    part_indices: &[usize],
    reduce_levels: u8,
    region: Option<RegionSpatial>,
    stats: &mut StatsSink<'_>,
    scratch: &mut DecodeScratch,
    limits: &DecodeLimits,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<(Image, bool)> {
    let (reconstruction_header, components, already_cropped) = decode_tile_components(
        core,
        tile_index,
        part_indices,
        reduce_levels,
        region,
        stats,
        scratch,
        limits,
        cancel,
    )?;
    let needs_independent = colorspace == ColorSpace::Rgb
        || (colorspace == ColorSpace::Cmyk && components.len() > 4)
        || components.len() > 4;
    let image = if needs_independent {
        reconstruct_independent_components_with_pool(
            &reconstruction_header,
            colorspace,
            components,
            &scratch.pool,
            stats,
        )?
    } else {
        reconstruct::reconstruct_image_profiled_with_pool(
            &reconstruction_header,
            colorspace,
            components,
            &scratch.pool,
            stats,
        )?
    };
    Ok((image, already_cropped))
}

fn reconstruct_independent_components_with_pool(
    header: &CodestreamHeader,
    colorspace: ColorSpace,
    mut components: Vec<t1::DecodedTileCoefficients>,
    pool: &Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    components.sort_by_key(|tile| tile.component);
    let mut width = header.siz.width;
    let mut height = header.siz.height;
    let mut out_components = Vec::with_capacity(components.len());
    for (idx, mut tile) in components.into_iter().enumerate() {
        let comp_siz = header.siz.components.get(idx).cloned().ok_or_else(|| {
            crate::Jp2LamError::DecodeFailed(format!(
                "missing SIZ entry for decoded component {idx}"
            ))
        })?;
        let mut comp_header = header.clone();
        comp_header.siz.components = vec![comp_siz];
        comp_header.cod.use_mct = false;
        comp_header.cod.transform = header.transform_for(idx);
        comp_header.qcd = header.quant_for(idx).clone();
        comp_header.qcc.clear();
        comp_header.coc.clear();
        tile.component = 0;
        let single = reconstruct::reconstruct_image_profiled_with_pool(
            &comp_header,
            ColorSpace::Gray,
            vec![tile],
            pool,
            stats,
        )?;
        width = single.width;
        height = single.height;
        let plane = single.components.into_iter().next().ok_or_else(|| {
            crate::Jp2LamError::DecodeFailed(format!(
                "single-component reconstruction yielded no plane for component {idx}"
            ))
        })?;
        out_components.push(plane);
    }
    Ok(Image {
        width,
        height,
        colorspace,
        components: out_components,
    })
}

/// A tile's header with its own marker overrides applied, in tile-local
/// coordinates: at full resolution, and as reconstructed after reduction.
fn tile_headers(
    core: &ParsedJp2Core<'_>,
    tile_index: u16,
    part_indices: &[usize],
    reduce_levels: u8,
) -> Result<(CodestreamHeader, CodestreamHeader)> {
    let (x0, y0, width, height) = tile_rect(&core.codestream, tile_index)?;
    let overridden = core.codestream.with_tile_overrides(
        part_indices
            .iter()
            .flat_map(|&i| core.parts.tile_parts[i].header_segments.iter().copied()),
    )?;
    let full = tile_local_header(&overridden, x0, y0, width, height);
    if full.cod.decomposition_levels < reduce_levels {
        return Err(crate::Jp2LamError::InvalidInput(format!(
            "requested {reduce_levels} reduction levels, but COD defines only {}",
            full.cod.decomposition_levels
        )));
    }
    let reduced = reduced_tile_header(&full, reduce_levels);
    Ok((full, reduced))
}

#[allow(clippy::too_many_arguments)]
fn decode_tile_packets_filtered<'a>(
    core: &ParsedJp2Core<'a>,
    tile_index: u16,
    part_indices: &[usize],
    reduce_levels: u8,
    active_components: usize,
    region: Option<RegionSpatial>,
    t2_scratch: &mut t2::Tier2Scratch,
    stats: &mut StatsSink<'_>,
    limits: &DecodeLimits,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<(CodestreamHeader, t2::DecodedTilePackets<'a>)> {
    let (full_tile_header, reconstruction_header) =
        tile_headers(core, tile_index, part_indices, reduce_levels)?;
    let highest_resolution = reconstruction_header.cod.decomposition_levels;
    let roi_windows = if let Some(region) = region {
        if reconstruction_header
            .siz
            .components
            .iter()
            .any(|component| component.dx != 1 || component.dy != 1)
        {
            return Err(crate::Jp2LamError::InvalidInput(
                "region decode of chroma-subsampled components is not supported".into(),
            ));
        }
        Some(t2::region_band_windows(
            &reconstruction_header,
            region.x0,
            region.y0,
            region.x1,
            region.y1,
            region_margin_for_header(&reconstruction_header),
        )?)
    } else {
        None
    };
    let setup_start = stats.start();
    let mut packet_decoder = t2::TilePacketDecoder::new_with_scratch(
        &full_tile_header,
        stats.is_enabled(),
        highest_resolution,
        limits,
        t2_scratch,
    )?;
    packet_decoder.set_active_components(active_components);
    if let Some(windows) = roi_windows.as_deref() {
        packet_decoder.set_roi_windows(windows);
    }
    stats.finish(setup_start, |stats, elapsed| {
        stats.tier2_setup_ns = stats.tier2_setup_ns.saturating_add(elapsed);
    });
    for &part_index in part_indices {
        let part = &core.parts.tile_parts[part_index];
        let packet_start = stats.start();
        let merge_before = packet_decoder.merge_ns();
        packet_decoder
            .push_tile_part_with_plt_cancellable(part.payload, &part.header_segments, cancel)
            .map_err(|err| {
                if err.is_cancelled() {
                    err
                } else {
                    crate::Jp2LamError::DecodeFailed(format!(
                        "tile {tile_index} tile-part {}: {}",
                        part.header.part_index,
                        err.message()
                    ))
                }
            })?;
        let merge_elapsed = packet_decoder.merge_ns().saturating_sub(merge_before);
        stats.finish(packet_start, |stats, elapsed| {
            stats.tier2_packet_headers_ns = stats
                .tier2_packet_headers_ns
                .saturating_add(elapsed.saturating_sub(merge_elapsed));
            stats.tier2_merge_ns = stats.tier2_merge_ns.saturating_add(merge_elapsed);
        });
    }
    let concat_start = stats.start();
    let mut packets = packet_decoder.finish_into(t2_scratch)?;
    stats.finish(concat_start, |stats, elapsed| {
        stats.tier2_concat_ns = stats.tier2_concat_ns.saturating_add(elapsed);
    });
    if let Some(windows) = roi_windows.as_ref() {
        packets
            .codeblocks
            .retain(|block| code_block_intersects_region(windows, block));
    }
    stats.update(|stats| record_packet_stats(stats, &packets));
    Ok((reconstruction_header, packets))
}

/// Adds a tile's packet, codeword and code-block counts to the stats.
fn record_packet_stats(stats: &mut Jp2DecodeStats, packets: &t2::DecodedTilePackets<'_>) {
    stats.packets = stats
        .packets
        .saturating_add(u64::try_from(packets.packet_stats.count).unwrap_or(u64::MAX));
    stats.packet_header_bytes = stats
        .packet_header_bytes
        .saturating_add(u64::try_from(packets.packet_stats.header_bytes).unwrap_or(u64::MAX));
    stats.codeword_bytes = stats
        .codeword_bytes
        .saturating_add(u64::try_from(packets.packet_stats.body_bytes).unwrap_or(u64::MAX));
    stats.codeblocks = stats
        .codeblocks
        .saturating_add(u64::try_from(packets.codeblocks.len()).unwrap_or(u64::MAX));
    for block in &packets.codeblocks {
        count_coding_passes(stats, block.passes);
        let pixels = u64::from(block.x1 - block.x0) * u64::from(block.y1 - block.y0);
        stats.coefficient_pixels = stats.coefficient_pixels.saturating_add(pixels);
        stats.peak_scratch_bytes = stats.peak_scratch_bytes.max(pixels.saturating_mul(6));
    }
}

/// Counts a code-block's coding passes by kind: the first is a cleanup pass,
/// then significance, refinement and cleanup repeat.
fn count_coding_passes(stats: &mut Jp2DecodeStats, passes: u32) {
    for pass in 0..passes {
        match pass {
            0 => stats.cleanup_passes = stats.cleanup_passes.saturating_add(1),
            _ if (pass - 1) % 3 == 0 => {
                stats.significance_passes = stats.significance_passes.saturating_add(1)
            }
            _ if (pass - 1) % 3 == 1 => {
                stats.refinement_passes = stats.refinement_passes.saturating_add(1)
            }
            _ => stats.cleanup_passes = stats.cleanup_passes.saturating_add(1),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_tile_components(
    core: &ParsedJp2Core<'_>,
    tile_index: u16,
    part_indices: &[usize],
    reduce_levels: u8,
    region: Option<RegionSpatial>,
    stats: &mut StatsSink<'_>,
    scratch: &mut DecodeScratch,
    limits: &DecodeLimits,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<(CodestreamHeader, Vec<t1::DecodedTileCoefficients>, bool)> {
    let all_components = core.codestream.siz.components.len();
    let (reconstruction_header, packets) = decode_tile_packets_filtered(
        core,
        tile_index,
        part_indices,
        reduce_levels,
        all_components,
        region,
        &mut scratch.tier2,
        stats,
        limits,
        cancel,
    )?;
    let use_windowed = can_use_windowed_region(&reconstruction_header, all_components, region);
    let allow_split = region.is_none() && reconstruct::use_common_even_dwt(&reconstruction_header);
    let tier1_start = stats.start();
    let components = if let (true, Some(reg)) = (use_windowed, region) {
        let (x0, y0, width, height) = tile_rect(&core.codestream, tile_index)?;
        let (reduced_x0, reduced_x1) = reduced_axis_bounds(x0, x0 + width, reduce_levels);
        let (reduced_y0, reduced_y1) = reduced_axis_bounds(y0, y0 + height, reduce_levels);
        let clip_x0 = reduced_x0.max(reg.x0);
        let clip_y0 = reduced_y0.max(reg.y0);
        let clip_x1 = reduced_x1.min(reg.x1);
        let clip_y1 = reduced_y1.min(reg.y1);
        let rw = (clip_x1 - clip_x0) as usize;
        let rh = (clip_y1 - clip_y0) as usize;
        let margin = region_margin_for_header(&reconstruction_header);
        let (win_levels, band_rects) = t2::region_dwt_windows(
            &reconstruction_header,
            clip_x0,
            clip_y0,
            clip_x1,
            clip_y1,
            margin,
        )?;
        t1::decode_tile_component_range_windowed_with_scratch(
            &reconstruction_header,
            &packets,
            0..all_components,
            rw,
            rh,
            &win_levels,
            &band_rects,
            stats,
            &mut scratch.tier1,
            &mut scratch.tier1_workers,
            scratch.workers,
            &scratch.pool,
            cancel,
        )?
    } else {
        t1::decode_tile_component_range_with_scratch(
            &reconstruction_header,
            &packets,
            0..all_components,
            allow_split,
            stats,
            &mut scratch.tier1,
            &mut scratch.tier1_workers,
            scratch.workers,
            &scratch.pool,
            cancel,
        )?
    };
    stats.finish(tier1_start, |stats, elapsed| {
        stats.tier1_total_ns = stats.tier1_total_ns.saturating_add(elapsed);
    });
    Ok((reconstruction_header, components, use_windowed))
}

#[derive(Debug, Clone)]
struct ParsedJp2Core<'a> {
    header: jp2_parse::Jp2Header,
    codestream: CodestreamHeader,
    parts: codestream::CodestreamView<'a>,
    tile_parts_by_tile: Vec<Vec<usize>>,
    tlm_entries: Vec<crate::j2k::decode_markers::TlmEntry>,
    raw_icc: Option<&'a [u8]>,
}

fn validate_prepared_scope(
    base: &ParsedJp2Core<'_>,
    ignore_container_palette: bool,
) -> Result<()> {
    validate_jp2_decode_scope_effective(&base.header, &base.codestream, ignore_container_palette)
}

/// The SOC (start of codestream) marker. A `/JPXDecode` stream may be a bare
/// J2K codestream with no JP2 container (ISO 32000 permits it); such data
/// begins with SOC directly instead of the JP2 signature box.
const MARKER_SOC: [u8; 2] = [0xFF, 0x4F];

fn parse_jp2_core<'a>(
    bytes: &'a [u8],
    stats: &mut StatsSink<'_>,
    ignore_container_palette: bool,
    validate: bool,
    limits: &DecodeLimits,
) -> Result<ParsedJp2Core<'a>> {
    parse_jp2_core_with_options(
        bytes,
        stats,
        ignore_container_palette,
        validate,
        validate && !ignore_container_palette,
        !validate,
        limits,
    )
}

#[allow(clippy::too_many_arguments)]
fn parse_jp2_core_with_options<'a>(
    bytes: &'a [u8],
    stats: &mut StatsSink<'_>,
    ignore_container_palette: bool,
    validate: bool,
    materialize_palette: bool,
    retain_icc: bool,
    limits: &DecodeLimits,
) -> Result<ParsedJp2Core<'a>> {
    validate_input_bytes(bytes.len(), limits)?;
    let (header, codestream_bytes, raw_icc) = if bytes.starts_with(&MARKER_SOC) {
        (None, bytes, None)
    } else {
        let start = stats.start();
        let parsed = jp2_parse::parse_jp2_with_options(
            bytes,
            jp2_parse::ParseOptions {
                materialize_palette,
                retain_icc,
            },
        )?;
        stats.finish(start, |stats, elapsed| {
            stats.container_parse_ns = stats.container_parse_ns.saturating_add(elapsed);
        });
        (Some(parsed.header), parsed.codestream, parsed.raw_icc)
    };
    // Dropping the palette here rather than at each expansion site keeps the
    // rest of the decoder on one path: a palettized codestream carries exactly
    // one component, so with no palette the image simply *is* that grayscale
    // plane. `parse_jp2_header` aligns `colorspace` to the palette's channel
    // count, so that alignment has to be undone too.
    let header = header.map(|mut header| {
        if ignore_container_palette && header.palette.is_some() {
            header.palette = None;
            header.colorspace = ColorSpace::Gray;
        }
        header
    });

    let codestream_start = stats.start();
    let parts = codestream::parse_codestream_view(codestream_bytes, limits.max_working_bytes)?;
    let first_tile = parts
        .tile_parts
        .first()
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("codestream has no tile-part".into()))?;
    let tile_count = parts.tile_parts.len();
    // The base header carries only main-header defaults; each tile applies its
    // own COD/COC/QCD/QCC overrides during decode (`with_tile_overrides`), so a
    // first tile that legitimately carries overrides no longer fails here.
    let mut codestream = CodestreamHeader::from_marker_segments(
        parts.main_header_segments.iter().copied(),
        first_tile.header,
        tile_count,
    )?;
    // Fold the first tile-part's COM markers back into the count so
    // DecodeMetadata still reports every comment in the codestream.
    codestream.comment_count += first_tile
        .header_segments
        .iter()
        .filter(|seg| {
            seg.get(0..2)
                .is_some_and(|m| u16::from_be_bytes([m[0], m[1]]) == crate::j2k::MARKER_COM)
        })
        .count();

    // For a bare codestream there is no JP2 header to cross-check; synthesize
    // one from SIZ (color space inferred from the component count, as OpenJPEG
    // does for `.j2k` input).
    let header = match header {
        Some(header) => header,
        None => synthesize_header_from_codestream(&codestream)?,
    };
    validate_codestream_resource_limits(
        &codestream,
        parts.structural_bytes,
        parts.tile_parts.len(),
        limits,
    )?;
    // Inspection only describes the file (palette, dimensions, colour space);
    // the decode-scope preconditions — including the palette channel-count
    // check — belong to an actual decode. A container whose `pclr` produces a
    // channel count the JP2 colour space alone cannot interpret (e.g. a
    // 2-channel palette over Gray) must still be inspectable, so an embedding
    // format such as PDF `/Indexed` (ISO 32000-1 §7.4.9) can see the palette
    // exists and request an index-passthrough decode instead.
    if validate {
        validate_jp2_decode_scope(&header, &codestream)?;
    }
    stats.finish(codestream_start, |stats, elapsed| {
        stats.codestream_parse_ns = stats.codestream_parse_ns.saturating_add(elapsed);
    });
    let tile_plan_start = stats.start();
    let tile_parts_by_tile = tile_part_indices_by_tile(&parts, &codestream)?;
    let tlm_entries =
        crate::j2k::decode_markers::parse_tlm_segments(parts.main_header_segments.iter().copied());
    stats.finish(tile_plan_start, |stats, elapsed| {
        stats.tile_plan_ns = stats.tile_plan_ns.saturating_add(elapsed);
    });
    Ok(ParsedJp2Core {
        header,
        codestream,
        parts,
        tile_parts_by_tile,
        tlm_entries,
        raw_icc,
    })
}

/// Check what parsing alone commits to. The planes depend on the request, so
/// [`working_set`] checks those when one is made.
fn validate_codestream_resource_limits(
    codestream: &CodestreamHeader,
    structural_bytes: usize,
    tile_part_count: usize,
    limits: &DecodeLimits,
) -> Result<()> {
    let siz = &codestream.siz;
    let pixels = u64::from(siz.width)
        .checked_mul(u64::from(siz.height))
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("image pixel count overflow".into()))?;
    if pixels > limits.max_pixels {
        return Err(crate::Jp2LamError::LimitExceeded(format!(
            "image pixel count {pixels} exceeds decode limit {}",
            limits.max_pixels
        )));
    }

    siz.x_origin
        .checked_add(siz.width)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("image x extent overflow".into()))?;
    siz.y_origin
        .checked_add(siz.height)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("image y extent overflow".into()))?;
    let tiles_x = siz.width.div_ceil(siz.tile_width);
    let tiles_y = siz.height.div_ceil(siz.tile_height);
    let tile_count = u64::from(tiles_x)
        .checked_mul(u64::from(tiles_y))
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("SIZ tile count overflow".into()))?;
    let retained = retained_structure_bytes(structural_bytes, tile_count, tile_part_count);
    if retained > limits.max_working_bytes as u64 {
        return Err(crate::Jp2LamError::LimitExceeded(format!(
            "decode working set of {retained} bytes for codestream structure alone exceeds limit {}",
            limits.max_working_bytes,
        )));
    }
    Ok(())
}

/// Bytes kept for the parsed codestream view and the per-tile plan, whatever
/// the request decodes.
fn retained_structure_bytes(
    structural_bytes: usize,
    tile_count: u64,
    tile_part_count: usize,
) -> u64 {
    let per_tile = (std::mem::size_of::<Vec<usize>>() + std::mem::size_of::<u16>()) as u64;
    let per_part = std::mem::size_of::<usize>() as u64;
    (structural_bytes as u64)
        .saturating_add(tile_count.saturating_mul(per_tile))
        .saturating_add((tile_part_count as u64).saturating_mul(per_part))
}

/// Build a JP2 container header from a bare codestream's SIZ: dimensions and
/// component count come straight from SIZ, and the color space is inferred by
/// component count (1 → grayscale, 3 → sRGB, 4 → CMYK).
fn synthesize_header_from_codestream(
    codestream: &CodestreamHeader,
) -> Result<jp2_parse::Jp2Header> {
    let siz = &codestream.siz;
    let ncomp = siz.components.len();
    let (colorspace, extended_colorspace, color_encoding, extended_color_encoding) = match ncomp {
        1 => (
            ColorSpace::Gray,
            ExtendedColorSpace::Gray,
            ColorEncoding::Gray,
            ExtendedColorEncoding::Gray,
        ),
        3 => (
            ColorSpace::Srgb,
            ExtendedColorSpace::Srgb,
            ColorEncoding::Srgb,
            ExtendedColorEncoding::Srgb,
        ),
        4 => (
            ColorSpace::Cmyk,
            ExtendedColorSpace::Cmyk,
            ColorEncoding::Cmyk,
            ExtendedColorEncoding::Cmyk,
        ),
        n if (5..=usize::from(MAX_CODESTREAM_COMPONENTS)).contains(&n) => (
            ColorSpace::Rgb,
            ExtendedColorSpace::DeviceN(n as u16),
            ColorEncoding::Srgb,
            ExtendedColorEncoding::DeviceN { channels: n as u16 },
        ),
        n => {
            return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                "raw codestream with {n} components has no default color space"
            )));
        }
    };
    let bits_per_component = siz
        .components
        .first()
        .map(|c| c.precision)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("SIZ has no components".into()))?;
    Ok(jp2_parse::Jp2Header {
        width: siz.width,
        height: siz.height,
        component_count: ncomp as u16,
        bits_per_component,
        component_depths: siz
            .components
            .iter()
            .map(|component| (component.precision, component.signed))
            .collect(),
        colorspace,
        color_encoding,
        extended_colorspace,
        extended_color_encoding,
        channel_roles: Vec::new(),
        has_ipr_metadata: false,
        palette: None,
        alpha: None,
    })
}

/// Validate Annex A.4.2 / Annex B.11 tile-part sequencing and return the
/// codestream-order indices belonging to each raster-order tile.
///
/// `TPsot` must advance from zero independently for every tile. `TNsot` may
/// either declare the exact per-tile part count or be zero (unspecified), and
/// tile-parts from other tiles may appear between two parts of the same tile.
fn tile_part_indices_by_tile(
    parts: &codestream::CodestreamView<'_>,
    header: &CodestreamHeader,
) -> Result<Vec<Vec<usize>>> {
    let tiles_x = header.siz.width.div_ceil(header.siz.tile_width);
    let tiles_y = header.siz.height.div_ceil(header.siz.tile_height);
    let tile_count = u64::from(tiles_x)
        .checked_mul(u64::from(tiles_y))
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("SIZ tile count overflow".into()))?;
    if tile_count > usize::from(u16::MAX) {
        return Err(crate::Jp2LamError::UnsupportedFeature(
            "tile grid exceeds the Part 1 Isot index range".to_string(),
        ));
    }

    let mut tile_parts = Vec::new();
    tile_parts
        .try_reserve_exact(tile_count)
        .map_err(|_| crate::Jp2LamError::DecodeFailed("tile-plan allocation failed".into()))?;
    tile_parts.resize_with(tile_count, Vec::new);
    let mut next_part_index = Vec::new();
    next_part_index
        .try_reserve_exact(tile_count)
        .map_err(|_| crate::Jp2LamError::DecodeFailed("tile-plan allocation failed".into()))?;
    next_part_index.resize(tile_count, 0u16);

    // Count first so each per-tile index list is reserved once rather than
    // repeatedly growing tiny vectors for interleaved tile-parts.
    for tile_part in &parts.tile_parts {
        let tile_index = usize::from(tile_part.header.tile_index);
        let count = next_part_index.get_mut(tile_index).ok_or_else(|| {
            crate::Jp2LamError::DecodeFailed(format!(
                "tile-part refers to tile {tile_index}, but SIZ defines {tile_count} tiles"
            ))
        })?;
        *count = count
            .checked_add(1)
            .ok_or_else(|| crate::Jp2LamError::DecodeFailed("tile-part count overflow".into()))?;
    }
    for (indices, &count) in tile_parts.iter_mut().zip(&next_part_index) {
        indices
            .try_reserve_exact(usize::from(count))
            .map_err(|_| crate::Jp2LamError::DecodeFailed("tile-plan allocation failed".into()))?;
    }
    next_part_index.fill(0);

    for (stream_index, tile_part) in parts.tile_parts.iter().enumerate() {
        let tile_index = usize::from(tile_part.header.tile_index);
        if tile_index >= tile_count {
            return Err(crate::Jp2LamError::DecodeFailed(format!(
                "tile-part {stream_index} refers to tile {tile_index}, but SIZ defines {tile_count} tiles"
            )));
        }
        // TPsot ordering IS load-bearing (parts are concatenated in this order),
        // so a tile's parts must still arrive as 0, 1, 2, …. TNsot, however, is
        // only advisory: real Kakadu-encoded files routinely emit one more
        // tile-part than TNsot declares (e.g. 6 parts with TNsot=5), and both
        // OpenJPEG and PDFium decode them. We therefore accept however many
        // ordered parts arrive and do not treat TNsot as a hard bound.
        if u16::from(tile_part.header.part_index) != next_part_index[tile_index] {
            return Err(crate::Jp2LamError::DecodeFailed(format!(
                "tile {tile_index} tile-part order is invalid: expected TPsot {}, found {}",
                next_part_index[tile_index], tile_part.header.part_index
            )));
        }
        // Quantization/coding overrides (COD/COC/QCD/QCC) are honored per tile
        // during decode by `CodestreamHeader::with_tile_overrides` (the
        // authoritative semantic gate). Permit them here and reject up front
        // only markers that would reshape Tier-2 packet iteration per tile
        // (RGN/POC/PPT/PPM). PLT/COM are inert hints.
        for segment in &tile_part.header_segments {
            let marker = segment
                .get(0..2)
                .map(|m| u16::from_be_bytes([m[0], m[1]]))
                .unwrap_or(0);
            if !matches!(
                marker,
                crate::j2k::MARKER_PLT
                    | crate::j2k::MARKER_COM
                    | crate::j2k::MARKER_COD
                    | crate::j2k::MARKER_COC
                    | crate::j2k::MARKER_QCD
                    | crate::j2k::MARKER_QCC
            ) {
                return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                    "unsupported per-tile marker 0x{marker:04x} in tile-part header"
                )));
            }
        }
        next_part_index[tile_index] += 1;
        tile_parts[tile_index].push(stream_index);
    }

    for (tile_index, parts_for_tile) in tile_parts.iter().enumerate() {
        if parts_for_tile.is_empty() {
            return Err(crate::Jp2LamError::DecodeFailed(format!(
                "SIZ tile {tile_index} has no tile-part"
            )));
        }
    }

    Ok(tile_parts)
}

fn tile_rect(header: &CodestreamHeader, tile_index: u16) -> Result<(u32, u32, u32, u32)> {
    let siz = &header.siz;
    let tiles_x = siz.width.div_ceil(siz.tile_width);
    let index = u32::from(tile_index);
    let tile_x = index % tiles_x;
    let tile_y = index / tiles_x;
    let x0 = tile_x
        .checked_mul(siz.tile_width)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("tile x origin overflow".into()))?;
    let y0 = tile_y
        .checked_mul(siz.tile_height)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("tile y origin overflow".into()))?;
    let x1 = x0.saturating_add(siz.tile_width).min(siz.width);
    let y1 = y0.saturating_add(siz.tile_height).min(siz.height);
    Ok((x0, y0, x1 - x0, y1 - y0))
}

fn tile_local_header(
    header: &CodestreamHeader,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
) -> CodestreamHeader {
    let mut local = header.clone();
    // Preserve the tile-component reference-grid phase for Annex B/F geometry.
    // Width and height remain tile-local while these origin fields carry the
    // interval start consumed by Tier-2 and inverse DWT reconstruction.
    local.siz.x_origin = x0;
    local.siz.y_origin = y0;
    local.siz.width = width;
    local.siz.height = height;
    local.siz.tile_width = width;
    local.siz.tile_height = height;
    local
}

fn select_reduce_levels(header: &CodestreamHeader, resolution: DecodeResolution) -> Result<u8> {
    let levels = header.cod.decomposition_levels;
    match resolution {
        DecodeResolution::Full => Ok(0),
        DecodeResolution::ReduceLevels(reduce) if reduce <= levels => Ok(reduce),
        DecodeResolution::ReduceLevels(reduce) => Err(crate::Jp2LamError::InvalidInput(format!(
            "requested {reduce} reduction levels, but COD defines only {levels}"
        ))),
        DecodeResolution::AtLeast {
            width,
            height,
            quality_margin,
        } => {
            if width == 0 || height == 0 || !quality_margin.is_finite() || quality_margin < 1.0 {
                return Err(crate::Jp2LamError::InvalidInput(
                    "AtLeast resolution needs non-zero dimensions and a finite quality margin >= 1"
                        .into(),
                ));
            }
            let required_width = (width as f64 * f64::from(quality_margin)).ceil() as u64;
            let required_height = (height as f64 * f64::from(quality_margin)).ceil() as u64;
            let full_x0 = header.siz.x_origin;
            let full_y0 = header.siz.y_origin;
            let full_x1 = full_x0.saturating_add(header.siz.width);
            let full_y1 = full_y0.saturating_add(header.siz.height);
            let mut selected = 0;
            for reduce in 1..=levels {
                let (x0, x1) = reduced_axis_bounds(full_x0, full_x1, reduce);
                let (y0, y1) = reduced_axis_bounds(full_y0, full_y1, reduce);
                if u64::from(x1 - x0) >= required_width && u64::from(y1 - y0) >= required_height {
                    selected = reduce;
                } else {
                    break;
                }
            }
            Ok(selected)
        }
    }
}

fn reduced_tile_header(header: &CodestreamHeader, reduce_levels: u8) -> CodestreamHeader {
    if reduce_levels == 0 {
        return header.clone();
    }
    let mut reduced = header.clone();
    let full_x1 = header.siz.x_origin + header.siz.width;
    let full_y1 = header.siz.y_origin + header.siz.height;
    let (x0, x1) = reduced_axis_bounds(header.siz.x_origin, full_x1, reduce_levels);
    let (y0, y1) = reduced_axis_bounds(header.siz.y_origin, full_y1, reduce_levels);
    reduced.siz.x_origin = x0;
    reduced.siz.y_origin = y0;
    reduced.siz.width = x1 - x0;
    reduced.siz.height = y1 - y0;
    reduced.siz.tile_width = reduced.siz.width;
    reduced.siz.tile_height = reduced.siz.height;
    reduced.cod.decomposition_levels -= reduce_levels;
    reduced
}

fn reduced_axis_bounds(mut start: u32, mut end: u32, reduce_levels: u8) -> (u32, u32) {
    for _ in 0..reduce_levels {
        start = start.div_ceil(2);
        end = end.div_ceil(2);
    }
    (start, end)
}

fn pack_image_8bit(image: &Image, format: DecodeOutputFormat) -> Result<DecodedRaster> {
    let out_channels = format.component_count();
    let colour_channels = format.colour_component_count();
    // Source planes required from the planar Image. Opaque pad formats accept
    // 3-component RGB (synthesize X/A = 255) or 4-component RGBA.
    let min_components = match format {
        DecodeOutputFormat::Gray8 => 1,
        DecodeOutputFormat::GrayA8 => 2,
        DecodeOutputFormat::Rgb8 => 3,
        DecodeOutputFormat::Rgbx8 | DecodeOutputFormat::Bgra8 => 3,
        DecodeOutputFormat::Rgba8 | DecodeOutputFormat::Cmyk8 => 4,
        DecodeOutputFormat::NativePlanarI32 => {
            return Err(crate::Jp2LamError::InvalidInput(
                "native planar output is not a packed raster format".into(),
            ));
        }
    };
    if image.components.len() < min_components {
        return Err(crate::Jp2LamError::InvalidInput(format!(
            "{format:?} output requires at least {min_components} components, decoded image has {}",
            image.components.len()
        )));
    }
    let width = image.width as usize;
    let height = image.height as usize;
    let stride = width
        .checked_mul(out_channels)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("packed output stride overflow".into()))?;
    let len = stride
        .checked_mul(height)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("packed output size overflow".into()))?;
    let scale_sample = |component: &crate::model::Component, index: usize| -> u8 {
        let sample = component.data[index].max(0) as u64;
        let max_sample = (1u64 << component.precision.min(31)) - 1;
        let scaled = if max_sample == 255 {
            sample.min(255)
        } else {
            sample.saturating_mul(255).saturating_add(max_sample / 2) / max_sample.max(1)
        };
        scaled.min(255) as u8
    };
    let mut data = Vec::with_capacity(len);
    for index in 0..width * height {
        match format {
            DecodeOutputFormat::Bgra8 => {
                let r = scale_sample(&image.components[0], index);
                let g = scale_sample(&image.components[1], index);
                let b = scale_sample(&image.components[2], index);
                let a = if image.components.len() > colour_channels {
                    scale_sample(&image.components[colour_channels], index)
                } else {
                    255
                };
                data.extend_from_slice(&[b, g, r, a]);
            }
            DecodeOutputFormat::Rgbx8 => {
                let r = scale_sample(&image.components[0], index);
                let g = scale_sample(&image.components[1], index);
                let b = scale_sample(&image.components[2], index);
                data.extend_from_slice(&[r, g, b, 255]);
            }
            _ => {
                for component in image.components.iter().take(out_channels) {
                    data.push(scale_sample(component, index));
                }
            }
        }
    }
    Ok(DecodedRaster {
        width: image.width,
        height: image.height,
        stride,
        format,
        data,
    })
}

/// Allocate the zero-filled destination canvas for a multi-tile decode at the
/// selected reduced resolution. Dimensions come from the phase-aware reduced
/// bounds of the full reference grid so multi-tile stitching lands each tile at
/// the right reduced offset.
fn empty_decoded_image_reduced(
    header: &CodestreamHeader,
    colorspace: ColorSpace,
    reduce_levels: u8,
) -> Result<Image> {
    let siz = &header.siz;
    let (x0, x1) = reduced_axis_bounds(siz.x_origin, siz.x_origin + siz.width, reduce_levels);
    let (y0, y1) = reduced_axis_bounds(siz.y_origin, siz.y_origin + siz.height, reduce_levels);
    let width = x1 - x0;
    let height = y1 - y0;
    let sample_count = usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("decoded image size overflow".into()))?;
    Ok(Image {
        width,
        height,
        colorspace,
        components: header
            .siz
            .components
            .iter()
            .map(|component| crate::model::Component {
                data: vec![0; sample_count],
                width,
                height,
                precision: u32::from(component.precision),
                signed: component.signed,
                dx: u32::from(component.dx),
                dy: u32::from(component.dy),
            })
            .collect(),
    })
}

/// Allocate only the reduced ROI canvas for multi-tile stitching. Whole-tile
/// coefficient planes and IDWT remain unchanged; this removes the avoidable
/// full-image destination planes that previously surrounded them.
fn empty_decoded_image_region(
    header: &CodestreamHeader,
    colorspace: ColorSpace,
    region: RegionSpatial,
) -> Result<Image> {
    let width = region.x1.saturating_sub(region.x0);
    let height = region.y1.saturating_sub(region.y0);
    let sample_count = usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .filter(|count| *count != 0)
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("decoded ROI size overflow".into()))?;
    Ok(Image {
        width,
        height,
        colorspace,
        components: header
            .siz
            .components
            .iter()
            .map(|component| crate::model::Component {
                data: vec![0; sample_count],
                width,
                height,
                precision: u32::from(component.precision),
                signed: component.signed,
                dx: u32::from(component.dx),
                dy: u32::from(component.dy),
            })
            .collect(),
    })
}

/// Expand a decoded single-component index image into the container's output
/// channels via a resolved `pclr`+`cmap` palette (ISO/IEC 15444-1 §I.5.3.4).
fn expand_palette(
    index_image: Image,
    palette: &jp2_parse::Palette,
    colorspace: ColorSpace,
) -> Result<Image> {
    let (width, height) = (index_image.width, index_image.height);
    let mut index =
        index_image.components.into_iter().next().ok_or_else(|| {
            crate::Jp2LamError::DecodeFailed("palette input has no component".into())
        })?;
    let (last, preceding) = palette
        .output_columns
        .split_last()
        .ok_or_else(|| crate::Jp2LamError::DecodeFailed("palette has no output columns".into()))?;
    let mut components = Vec::new();
    components
        .try_reserve_exact(palette.output_columns.len())
        .map_err(|_| crate::Jp2LamError::DecodeFailed("palette output allocation failed".into()))?;
    for column in preceding {
        let mut data = Vec::new();
        data.try_reserve_exact(index.data.len()).map_err(|_| {
            crate::Jp2LamError::DecodeFailed("palette output allocation failed".into())
        })?;
        data.extend(index.data.iter().map(|&sample| {
            let idx = sample.clamp(0, column.values.len().saturating_sub(1) as i32) as usize;
            column.values.get(idx).copied().unwrap_or(0)
        }));
        components.push(crate::model::Component {
            data,
            width,
            height,
            precision: u32::from(column.precision),
            signed: column.signed,
            dx: 1,
            dy: 1,
        });
    }
    // The final lookup can overwrite the no-longer-needed index samples, so
    // the final image owns C planes rather than briefly owning C+1 planes.
    for sample in &mut index.data {
        let idx = (*sample).clamp(0, last.values.len().saturating_sub(1) as i32) as usize;
        *sample = last.values.get(idx).copied().unwrap_or(0);
    }
    index.width = width;
    index.height = height;
    index.precision = u32::from(last.precision);
    index.signed = last.signed;
    index.dx = 1;
    index.dy = 1;
    components.push(index);
    Ok(Image {
        width,
        height,
        colorspace,
        components,
    })
}

#[allow(clippy::too_many_arguments)]
fn stitch_tile_clipped(
    image: &mut Image,
    tile: &Image,
    destination_x: u32,
    destination_y: u32,
    source_x: u32,
    source_y: u32,
    width: u32,
    height: u32,
) -> Result<()> {
    if image.components.len() != tile.components.len() {
        return Err(crate::Jp2LamError::DecodeFailed(
            "decoded tile component count mismatch".into(),
        ));
    }
    let image_width = image.width as usize;
    let tile_width = tile.width as usize;
    let destination_x = destination_x as usize;
    let destination_y = destination_y as usize;
    let source_x = source_x as usize;
    let source_y = source_y as usize;
    let width = width as usize;
    let height = height as usize;
    if width == 0
        || height == 0
        || destination_x
            .checked_add(width)
            .is_none_or(|end| end > image.width as usize)
        || destination_y
            .checked_add(height)
            .is_none_or(|end| end > image.height as usize)
        || source_x
            .checked_add(width)
            .is_none_or(|end| end > tile.width as usize)
        || source_y
            .checked_add(height)
            .is_none_or(|end| end > tile.height as usize)
    {
        return Err(crate::Jp2LamError::DecodeFailed(
            "clipped tile stitch rectangle is out of bounds".into(),
        ));
    }
    for (destination, source) in image.components.iter_mut().zip(&tile.components) {
        for row in 0..height {
            let src_start = (source_y + row) * tile_width + source_x;
            let dst_start = (destination_y + row) * image_width + destination_x;
            destination.data[dst_start..dst_start + width]
                .copy_from_slice(&source.data[src_start..src_start + width]);
        }
    }
    Ok(())
}

fn validate_jp2_decode_scope(
    header: &jp2_parse::Jp2Header,
    codestream: &CodestreamHeader,
) -> Result<()> {
    validate_jp2_decode_scope_effective(header, codestream, false)
}

fn validate_jp2_decode_scope_effective(
    header: &jp2_parse::Jp2Header,
    codestream: &CodestreamHeader,
    ignore_container_palette: bool,
) -> Result<()> {
    if header.width != codestream.siz.width || header.height != codestream.siz.height {
        return Err(crate::Jp2LamError::DecodeFailed(format!(
            "JP2 ihdr dimensions {}x{} do not match SIZ dimensions {}x{}",
            header.width, header.height, codestream.siz.width, codestream.siz.height
        )));
    }
    if !(1..=16).contains(&header.bits_per_component) {
        return Err(crate::Jp2LamError::UnsupportedFeature(format!(
            "unsupported JP2 bit depth: decoder supports 1..=16-bit components, found {} bits",
            header.bits_per_component
        )));
    }
    if header.component_count != codestream.siz.components.len() as u16 {
        return Err(crate::Jp2LamError::DecodeFailed(format!(
            "JP2 ihdr component count {} does not match SIZ component count {}",
            header.component_count,
            codestream.siz.components.len()
        )));
    }
    if codestream.siz.components.len() != header.component_depths.len()
        || codestream
            .siz
            .components
            .iter()
            .zip(&header.component_depths)
            .any(|(component, &(precision, signed))| {
                component.precision != precision || component.signed != signed
            })
    {
        return Err(crate::Jp2LamError::DecodeFailed(
            "JP2 ihdr/bpcc component depths do not match SIZ components".into(),
        ));
    }
    let (effective_palette, effective_colorspace) =
        effective_header_palette(header, ignore_container_palette);
    // A palettized image carries exactly one index component in the codestream;
    // the palette expands it to the container colorspace's channel count. The
    // remaining checks apply to that post-expansion channel count.
    if let Some(palette) = effective_palette {
        if codestream.siz.components.len() != 1 {
            return Err(crate::Jp2LamError::DecodeFailed(format!(
                "palettized JP2 must have one index component, found {}",
                codestream.siz.components.len()
            )));
        }
        let expected = match effective_colorspace {
            ColorSpace::Gray => 1,
            ColorSpace::Srgb => 3,
            ColorSpace::Cmyk => 4,
            other => {
                return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                    "unsupported palettized JP2 colorspace {other:?}"
                )));
            }
        };
        if palette.channel_count() != expected {
            return Err(crate::Jp2LamError::DecodeFailed(format!(
                "palette produces {} channels but {:?} expects {expected}",
                palette.channel_count(),
                effective_colorspace
            )));
        }
        return Ok(());
    }
    if effective_colorspace == ColorSpace::Gray && header.component_count != 1 {
        // Grayscale + one auxiliary plane on component 1 is accepted: with a
        // `cdef` opacity marker it is a Gray+alpha image whose alpha the PDF
        // layer applies as an in-data soft mask (or drops when `/SMaskInData`
        // is 0); without one it is a second colorant that the PDF
        // `/ColorSpace` names (§7.4.9). Either way both planes are decoded and
        // the consumer decides. Any other grayscale + N is still unsupported.
        if header.component_count != 2 {
            return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                "unsupported JP2 component count: decoder currently supports one grayscale component, found {} components",
                header.component_count
            )));
        }
    }
    if effective_colorspace == ColorSpace::Srgb && header.component_count != 3 {
        // sRGB + a single `cdef` opacity channel on component 3 is an RGBA image
        // whose alpha the PDF layer applies as an in-data soft mask; accept it.
        // Any other sRGB + N is still unsupported.
        let is_rgba =
            header.component_count == 4 && header.alpha.is_some_and(|alpha| alpha.component == 3);
        if !is_rgba {
            return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                "unsupported JP2 component count: decoder currently supports three sRGB components, found {} components",
                header.component_count
            )));
        }
    }
    if effective_colorspace == ColorSpace::Cmyk {
        let is_cmyk_alpha =
            header.component_count == 5 && header.alpha.is_some_and(|alpha| alpha.component == 4);
        if header.component_count != 4 && !is_cmyk_alpha {
            return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                "unsupported JP2 component count: CMYK requires four components (or five with trailing alpha), found {} components",
                header.component_count
            )));
        }
        return Ok(());
    }
    if effective_colorspace == ColorSpace::Rgb {
        return validate_extended_rgb_decode_scope(header, codestream);
    }
    if effective_colorspace == ColorSpace::YCbCr {
        // sYCC (EnumCS 18) carries three Y/Cb/Cr planes with no MCT; the decoder
        // applies the inverse sYCC→sRGB matrix. An MCT-decorrelated stream can't
        // simultaneously be sYCC, so a signalled MCT is contradictory.
        if header.component_count != 3 {
            return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                "unsupported JP2 component count: sYCC requires three components, found {} components",
                header.component_count
            )));
        }
        if codestream.cod.use_mct {
            return Err(crate::Jp2LamError::UnsupportedFeature(
                "unsupported JP2 feature: sYCC combined with the multiple-component transform"
                    .into(),
            ));
        }
    }
    if effective_colorspace != ColorSpace::Gray
        && effective_colorspace != ColorSpace::Srgb
        && effective_colorspace != ColorSpace::Cmyk
        && effective_colorspace != ColorSpace::YCbCr
    {
        return Err(crate::Jp2LamError::UnsupportedFeature(format!(
            "unsupported JP2 colorspace: decoder currently supports EnumCS=17 grayscale, EnumCS=16 sRGB, EnumCS=18 sYCC, and EnumCS=12 CMYK, found {:?}",
            effective_colorspace
        )));
    }
    Ok(())
}

fn validate_extended_rgb_decode_scope(
    header: &jp2_parse::Jp2Header,
    codestream: &CodestreamHeader,
) -> Result<()> {
    if codestream.cod.use_mct {
        return Err(crate::Jp2LamError::UnsupportedFeature(
            "unsupported JP2 feature: extended multi-component/Lab space with MCT".into(),
        ));
    }
    match header.extended_colorspace {
        ExtendedColorSpace::CieLab => {
            let is_lab_alpha = header.component_count == 4
                && header.alpha.is_some_and(|alpha| alpha.component == 3);
            if header.component_count != 3 && !is_lab_alpha {
                return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                    "unsupported JP2 component count: CIELab requires three components (or four with trailing alpha), found {} components",
                    header.component_count
                )));
            }
            Ok(())
        }
        ExtendedColorSpace::DeviceN(n) => {
            let valid_count = header.component_count == n
                || (header.component_count == n.saturating_add(1)
                    && header
                        .alpha
                        .is_some_and(|alpha| alpha.component == usize::from(n)));
            if !valid_count || !(1..=MAX_CODESTREAM_COMPONENTS as u16).contains(&header.component_count) {
                return Err(crate::Jp2LamError::UnsupportedFeature(format!(
                    "unsupported JP2 DeviceN component count {}",
                    header.component_count
                )));
            }
            Ok(())
        }
        _ => Err(crate::Jp2LamError::UnsupportedFeature(format!(
            "unsupported JP2 colorspace {:?}",
            header.colorspace
        ))),
    }
}

/// Incrementally spool a JP2/J2K stream to an anonymous file and decode it
/// through a read-only memory mapping.
///
/// Prefer [`decode_jp2`] when the bytes are already available; it borrows the
/// input buffer through JP2 parsing, codestream framing, and Tier-2 packet
/// parsing. This reader path keeps encoded input off the Rust heap and reads it
/// in fixed-size chunks, while still presenting the stable byte ranges required
/// by the zero-copy container and packet parsers.
pub fn decode_from_reader<R: Read>(reader: &mut R) -> Result<Image> {
    let request = DecodeRequest::default();
    match decode_from_reader_request(reader, &request)? {
        DecodeResult::Native(image) => Ok(image),
        DecodeResult::Raster(_) => unreachable!("default reader decode returns a native image"),
    }
}

/// Reader counterpart to [`decode_jp2_request`].
///
/// Input is copied to an anonymous spill file with at most 64 KiB resident in
/// the ingestion buffer. The file remains immutable and open for the lifetime
/// of the mapping and decode.
pub fn decode_from_reader_request<R: Read>(
    reader: &mut R,
    request: &DecodeRequest,
) -> Result<DecodeResult> {
    validate_decode_request(request)?;
    let mut spill = tempfile::tempfile()
        .map_err(|err| crate::Jp2LamError::Io(format!("failed to create JP2 spill file: {err}")))?;
    let mut buffer = [0u8; 64 * 1024];
    let mut length = 0usize;
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(crate::Jp2LamError::Io(format!(
                    "failed to read JP2 input: {error}"
                )));
            }
        };
        if read == 0 {
            break;
        }
        length = length.checked_add(read).ok_or_else(|| {
            crate::Jp2LamError::DecodeFailed("JP2/J2K input length overflow".into())
        })?;
        validate_input_bytes(length, &request.limits)?;
        spill.write_all(&buffer[..read]).map_err(|err| {
            crate::Jp2LamError::Io(format!("failed to write JP2 spill file: {err}"))
        })?;
    }
    spill
        .flush()
        .map_err(|err| crate::Jp2LamError::Io(format!("failed to flush JP2 spill file: {err}")))?;
    if length == 0 {
        return Err(crate::Jp2LamError::DecodeFailed(
            "JP2/J2K input is empty".into(),
        ));
    }
    // SAFETY: `spill` remains open and is never mutated after this point. The
    // mapping is dropped before the file, and no other handle is exposed.
    let mapped = unsafe { memmap2::MmapOptions::new().len(length).map(&spill) }
        .map_err(|err| crate::Jp2LamError::Io(format!("failed to map JP2 spill file: {err}")))?;
    decode_jp2_request(&mapped, request)
}

mod strip {
    use super::*;

    struct StripCtx<'h, 'p> {
        header: &'h CodestreamHeader,
        packets: &'h t2::DecodedTilePackets<'p>,
        pool: &'h Jp2BufferPool,
        t1_scratch: &'h mut t1::Tier1Scratch,
        t1_workers: &'h mut Vec<t1::Tier1Scratch>,
        workers: usize,
    }

    struct RollingSubband<T> {
        packed_x0: usize,
        packed_y0: usize,
        width: usize,
        height: usize,
        blocks: Vec<t2::DecodedCodeBlock>,
        cursor: usize,
        loaded_y0: usize,
        loaded_y1: usize,
        stripe_is_zero: bool,
        buf: Option<Vec<T>>,
    }

    impl<T: Copy + Default + PartialEq> RollingSubband<T> {
        fn new(
            geom: t2::BandGeometry,
            component: usize,
            blocks: &[t2::DecodedCodeBlock],
        ) -> Self {
            let width = (geom.bounds.x1.saturating_sub(geom.bounds.x0)) as usize;
            let height = (geom.bounds.y1.saturating_sub(geom.bounds.y0)) as usize;
            let mut sub_blocks: Vec<t2::DecodedCodeBlock> = blocks
                .iter()
                .copied()
                .filter(|b| {
                    b.component == component
                        && b.resolution == geom.resolution
                        && b.band == geom.band
                        && b.passes > 0
                })
                .collect();
            sub_blocks.sort_unstable_by_key(|b| (b.y0, b.x0));
            Self {
                packed_x0: geom.packed_x0 as usize,
                packed_y0: geom.packed_y0 as usize,
                width,
                height,
                blocks: sub_blocks,
                cursor: 0,
                loaded_y0: 0,
                loaded_y1: 0,
                stripe_is_zero: true,
                buf: None,
            }
        }

        fn advance_cursor_past(&mut self, row_y: usize) {
            while let Some(b) = self.blocks.get(self.cursor) {
                let ly1 = (b.y1 as usize).saturating_sub(self.packed_y0);
                if ly1 <= row_y {
                    self.cursor += 1;
                } else {
                    break;
                }
            }
        }

        fn collect_stripe_group(&self, row_y: usize) -> (usize, usize, bool) {
            let mut end = self.cursor;
            let mut stripe_y1 = row_y;
            let mut uniform_y1 = true;
            while let Some(b) = self.blocks.get(end) {
                let ly0 = (b.y0 as usize).saturating_sub(self.packed_y0);
                if ly0 != row_y {
                    break;
                }
                let ly1 = (b.y1 as usize).saturating_sub(self.packed_y0);
                if end == self.cursor {
                    stripe_y1 = ly1;
                } else if ly1 != stripe_y1 {
                    uniform_y1 = false;
                    stripe_y1 = stripe_y1.max(ly1);
                }
                end += 1;
            }
            (end, stripe_y1, uniform_y1)
        }

        fn build_stripe_tasks(
            &self,
            group_end: usize,
            row_y: usize,
            stripe_h: usize,
            uniform_y1: bool,
        ) -> (Vec<(t2::DecodedCodeBlock, usize, usize)>, Vec<(usize, usize, usize, usize)>) {
            let mut tasks = Vec::with_capacity(group_end - self.cursor);
            let mut zero_rects = Vec::new();
            let mut prev_x = 0usize;
            for b in &self.blocks[self.cursor..group_end] {
                let lx0 = (b.x0 as usize).saturating_sub(self.packed_x0);
                let lx1 = (b.x1 as usize).saturating_sub(self.packed_x0);
                if uniform_y1 && lx0 > prev_x {
                    zero_rects.push((prev_x, 0, lx0, stripe_h));
                }
                prev_x = prev_x.max(lx1);
                let ly0 = (b.y0 as usize).saturating_sub(self.packed_y0);
                tasks.push((*b, lx0, ly0.saturating_sub(row_y)));
            }
            if uniform_y1 && prev_x < self.width {
                zero_rects.push((prev_x, 0, self.width, stripe_h));
            }
            (tasks, zero_rects)
        }
    }

    impl RollingSubband<f32> {
        fn recycle(&mut self, pool: &Jp2BufferPool) {
            if let Some(buf) = self.buf.take() {
                pool.park_f32(buf);
            }
        }

        fn prepare_stripe(&mut self, row_y: usize, ctx: &mut StripCtx<'_, '_>) -> Result<()> {
            self.advance_cursor_past(row_y);
            let Some(next) = self.blocks.get(self.cursor) else {
                self.loaded_y0 = row_y;
                self.loaded_y1 = self.height;
                self.stripe_is_zero = true;
                self.recycle(ctx.pool);
                return Ok(());
            };
            let next_y0 = (next.y0 as usize).saturating_sub(self.packed_y0);
            if next_y0 > row_y {
                self.loaded_y0 = row_y;
                self.loaded_y1 = next_y0.min(self.height);
                self.stripe_is_zero = true;
                return Ok(());
            }
            let (group_end, stripe_y1, uniform_y1) = self.collect_stripe_group(row_y);
            let stripe_h = stripe_y1.saturating_sub(row_y).max(1);
            let need = self.width * stripe_h;
            let mut buf = match self.buf.take() {
                Some(mut b) => {
                    if b.len() >= need {
                        b.truncate(need);
                    } else {
                        b.resize(need, 0.0);
                    }
                    b
                }
                None => ctx.pool.take_unscrubbed_f32(need),
            };
            if !uniform_y1 {
                buf.fill(0.0);
            }
            let (tasks, zero_rects) =
                self.build_stripe_tasks(group_end, row_y, stripe_h, uniform_y1);
            let mut stats = StatsSink::disabled();
            let res = t1::decode_strip_blocks_f32(
                ctx.header,
                ctx.packets,
                &tasks,
                &zero_rects,
                &mut buf,
                self.width,
                ctx.t1_scratch,
                ctx.t1_workers,
                ctx.workers,
                &mut stats,
                None,
            );
            self.buf = Some(buf);
            self.cursor = group_end;
            self.loaded_y0 = row_y;
            self.loaded_y1 = stripe_y1;
            self.stripe_is_zero = false;
            res
        }

        fn fill_row(
            &mut self,
            row_y: usize,
            dst: &mut [f32],
            ctx: &mut StripCtx<'_, '_>,
        ) -> Result<()> {
            if self.width == 0 || row_y >= self.height {
                dst.fill(0.0);
                return Ok(());
            }
            if row_y >= self.loaded_y1 {
                self.prepare_stripe(row_y, ctx)?;
            }
            if self.stripe_is_zero {
                dst.fill(0.0);
            } else if let Some(buf) = &self.buf {
                let off = (row_y - self.loaded_y0) * self.width;
                dst.copy_from_slice(&buf[off..off + self.width]);
            }
            if row_y + 1 >= self.height {
                self.recycle(ctx.pool);
            }
            Ok(())
        }
    }

    impl RollingSubband<i32> {
        fn recycle(&mut self, pool: &Jp2BufferPool) {
            if let Some(buf) = self.buf.take() {
                pool.park_i32(buf);
            }
        }

        fn prepare_stripe(&mut self, row_y: usize, ctx: &mut StripCtx<'_, '_>) -> Result<()> {
            self.advance_cursor_past(row_y);
            let Some(next) = self.blocks.get(self.cursor) else {
                self.loaded_y0 = row_y;
                self.loaded_y1 = self.height;
                self.stripe_is_zero = true;
                self.recycle(ctx.pool);
                return Ok(());
            };
            let next_y0 = (next.y0 as usize).saturating_sub(self.packed_y0);
            if next_y0 > row_y {
                self.loaded_y0 = row_y;
                self.loaded_y1 = next_y0.min(self.height);
                self.stripe_is_zero = true;
                return Ok(());
            }
            let (group_end, stripe_y1, uniform_y1) = self.collect_stripe_group(row_y);
            let stripe_h = stripe_y1.saturating_sub(row_y).max(1);
            let need = self.width * stripe_h;
            let mut buf = match self.buf.take() {
                Some(mut b) => {
                    if b.len() >= need {
                        b.truncate(need);
                    } else {
                        b.resize(need, 0);
                    }
                    b
                }
                None => ctx.pool.take_unscrubbed_i32(need),
            };
            if !uniform_y1 {
                buf.fill(0);
            }
            let (tasks, zero_rects) =
                self.build_stripe_tasks(group_end, row_y, stripe_h, uniform_y1);
            let mut stats = StatsSink::disabled();
            let mut dummy_max = 0u32;
            let res = t1::decode_strip_blocks_i32(
                ctx.header,
                ctx.packets,
                &tasks,
                &zero_rects,
                &mut buf,
                self.width,
                &mut dummy_max,
                ctx.t1_scratch,
                ctx.t1_workers,
                ctx.workers,
                &mut stats,
                None,
            );
            self.buf = Some(buf);
            self.cursor = group_end;
            self.loaded_y0 = row_y;
            self.loaded_y1 = stripe_y1;
            self.stripe_is_zero = false;
            res
        }

        fn fill_row(
            &mut self,
            row_y: usize,
            dst: &mut [i32],
            ctx: &mut StripCtx<'_, '_>,
        ) -> Result<()> {
            if self.width == 0 || row_y >= self.height {
                dst.fill(0);
                return Ok(());
            }
            if row_y >= self.loaded_y1 {
                self.prepare_stripe(row_y, ctx)?;
            }
            if self.stripe_is_zero {
                dst.fill(0);
            } else if let Some(buf) = &self.buf {
                let off = (row_y - self.loaded_y0) * self.width;
                dst.copy_from_slice(&buf[off..off + self.width]);
            }
            if row_y + 1 >= self.height {
                self.recycle(ctx.pool);
            }
            Ok(())
        }
    }

    enum RollingTree97 {
        Band {
            sub: RollingSubband<f32>,
            next_row: usize,
        },
        Synth {
            width: usize,
            height: usize,
            synth: crate::dwt::RollingSynth97,
            ll: Box<RollingTree97>,
            hl: RollingSubband<f32>,
            lh: RollingSubband<f32>,
            hh: RollingSubband<f32>,
            lo_buf: Vec<f32>,
            hi_buf: Vec<f32>,
        },
    }

    impl RollingTree97 {
        fn build(
            header: &CodestreamHeader,
            component: usize,
            blocks: &[t2::DecodedCodeBlock],
            kernel: crate::simd::Kernel,
        ) -> Result<Self> {
            let levels = header.cod.decomposition_levels;
            let geoms = t2::band_geometries(header, component)?;
            let mut node = Self::Band {
                sub: RollingSubband::new(geoms[0], component, blocks),
                next_row: 0,
            };
            for r in 1..=usize::from(levels) {
                let base = 1 + (r - 1) * 3;
                let (ll_w, ll_h) = node.dims();
                let hl = RollingSubband::new(geoms[base], component, blocks);
                let lh = RollingSubband::new(geoms[base + 1], component, blocks);
                let hh = RollingSubband::new(geoms[base + 2], component, blocks);
                let width = ll_w + hl.width;
                let height = ll_h + lh.height;
                let hi_w = hl.width;
                node = Self::Synth {
                    width,
                    height,
                    synth: crate::dwt::RollingSynth97::new(width, height, kernel),
                    ll: Box::new(node),
                    hl,
                    lh,
                    hh,
                    lo_buf: vec![0.0; ll_w],
                    hi_buf: vec![0.0; hi_w],
                };
            }
            Ok(node)
        }

        fn dims(&self) -> (usize, usize) {
            match self {
                Self::Band { sub, .. } => (sub.width, sub.height),
                Self::Synth { width, height, .. } => (*width, *height),
            }
        }

        fn recycle(&mut self, pool: &Jp2BufferPool) {
            match self {
                Self::Band { sub, .. } => sub.recycle(pool),
                Self::Synth { ll, hl, lh, hh, .. } => {
                    ll.recycle(pool);
                    hl.recycle(pool);
                    lh.recycle(pool);
                    hh.recycle(pool);
                }
            }
        }

        fn next_row(&mut self, dst: &mut [f32], ctx: &mut StripCtx<'_, '_>) -> Result<()> {
            match self {
                Self::Band { sub, next_row } => {
                    let y = *next_row;
                    *next_row += 1;
                    sub.fill_row(y, dst, ctx)
                }
                Self::Synth {
                    height,
                    synth,
                    ll,
                    hl,
                    lh,
                    hh,
                    lo_buf,
                    hi_buf,
                    ..
                } => {
                    while let Some(r) = synth.next_needed_input_row() {
                        step_synth_97(
                            synth, *height, r, ll, hl, lh, hh, lo_buf, hi_buf, ctx,
                        )?;
                    }
                    dst.copy_from_slice(synth.take_row());
                    Ok(())
                }
            }
        }
    }

    enum RollingTree53 {
        Band {
            sub: RollingSubband<i32>,
            next_row: usize,
        },
        Synth {
            width: usize,
            height: usize,
            synth: crate::dwt::RollingSynth53,
            ll: Box<RollingTree53>,
            hl: RollingSubband<i32>,
            lh: RollingSubband<i32>,
            hh: RollingSubband<i32>,
            lo_buf: Vec<i32>,
            hi_buf: Vec<i32>,
        },
    }

    impl RollingTree53 {
        fn build(
            header: &CodestreamHeader,
            component: usize,
            blocks: &[t2::DecodedCodeBlock],
            kernel: crate::simd::Kernel,
        ) -> Result<Self> {
            let levels = header.cod.decomposition_levels;
            let geoms = t2::band_geometries(header, component)?;
            let mut node = Self::Band {
                sub: RollingSubband::new(geoms[0], component, blocks),
                next_row: 0,
            };
            for r in 1..=usize::from(levels) {
                let base = 1 + (r - 1) * 3;
                let (ll_w, ll_h) = node.dims();
                let hl = RollingSubband::new(geoms[base], component, blocks);
                let lh = RollingSubband::new(geoms[base + 1], component, blocks);
                let hh = RollingSubband::new(geoms[base + 2], component, blocks);
                let width = ll_w + hl.width;
                let height = ll_h + lh.height;
                let hi_w = hl.width;
                node = Self::Synth {
                    width,
                    height,
                    synth: crate::dwt::RollingSynth53::new(width, height, kernel),
                    ll: Box::new(node),
                    hl,
                    lh,
                    hh,
                    lo_buf: vec![0; ll_w],
                    hi_buf: vec![0; hi_w],
                };
            }
            Ok(node)
        }

        fn dims(&self) -> (usize, usize) {
            match self {
                Self::Band { sub, .. } => (sub.width, sub.height),
                Self::Synth { width, height, .. } => (*width, *height),
            }
        }

        fn recycle(&mut self, pool: &Jp2BufferPool) {
            match self {
                Self::Band { sub, .. } => sub.recycle(pool),
                Self::Synth { ll, hl, lh, hh, .. } => {
                    ll.recycle(pool);
                    hl.recycle(pool);
                    lh.recycle(pool);
                    hh.recycle(pool);
                }
            }
        }

        fn next_row(&mut self, dst: &mut [i32], ctx: &mut StripCtx<'_, '_>) -> Result<()> {
            match self {
                Self::Band { sub, next_row } => {
                    let y = *next_row;
                    *next_row += 1;
                    sub.fill_row(y, dst, ctx)
                }
                Self::Synth {
                    height,
                    synth,
                    ll,
                    hl,
                    lh,
                    hh,
                    lo_buf,
                    hi_buf,
                    ..
                } => {
                    while let Some(r) = synth.next_needed_input_row() {
                        step_synth_53(
                            synth, *height, r, ll, hl, lh, hh, lo_buf, hi_buf, ctx,
                        )?;
                    }
                    dst.copy_from_slice(synth.take_row());
                    Ok(())
                }
            }
        }
    }

    enum CompTree {
        F32 {
            tree: RollingTree97,
            precision: u8,
            row: Vec<f32>,
        },
        I32 {
            tree: RollingTree53,
            precision: u8,
            row: Vec<i32>,
        },
    }

    impl CompTree {
        fn build(
            header: &CodestreamHeader,
            component: usize,
            blocks: &[t2::DecodedCodeBlock],
            kernel: crate::simd::Kernel,
        ) -> Result<Self> {
            let precision = header.siz.components[component].precision;
            match header.transform_for(component) {
                WaveletTransform::Irreversible97 => {
                    let tree = RollingTree97::build(header, component, blocks, kernel)?;
                    let (w, _) = tree.dims();
                    Ok(Self::F32 {
                        tree,
                        precision,
                        row: vec![0.0; w],
                    })
                }
                WaveletTransform::Reversible53 => {
                    let tree = RollingTree53::build(header, component, blocks, kernel)?;
                    let (w, _) = tree.dims();
                    Ok(Self::I32 {
                        tree,
                        precision,
                        row: vec![0; w],
                    })
                }
            }
        }

        fn pull_row(&mut self, ctx: &mut StripCtx<'_, '_>) -> Result<()> {
            match self {
                Self::F32 { tree, row, .. } => tree.next_row(row, ctx),
                Self::I32 { tree, row, .. } => tree.next_row(row, ctx),
            }
        }

        fn recycle(&mut self, pool: &Jp2BufferPool) {
            match self {
                Self::F32 { tree, .. } => tree.recycle(pool),
                Self::I32 { tree, .. } => tree.recycle(pool),
            }
        }

        fn finalized_byte(&self, x: usize) -> u8 {
            match self {
                Self::F32 { row, precision, .. } => {
                    let shift = (1u32 << (*precision - 1)) as f32;
                    let max_sample = (1u32 << *precision) - 1;
                    let v = (row[x] + shift + 0.5).clamp(0.0, max_sample as f32) as u32;
                    reconstruct::scale_unsigned_to_u8(v, max_sample)
                }
                Self::I32 { row, precision, .. } => {
                    let shift = 1i32 << (*precision - 1);
                    let max_sample = (1i32 << *precision) - 1;
                    let v = row[x].saturating_add(shift).clamp(0, max_sample) as u32;
                    reconstruct::scale_unsigned_to_u8(v, max_sample as u32)
                }
            }
        }

        fn copy_finalized_u8(&self, sx: usize, w: usize, dst: &mut [u8]) {
            match self {
                Self::F32 { row, precision, .. } => {
                    let shift = (1u32 << (*precision - 1)) as f32;
                    let max_sample = (1u32 << *precision) - 1;
                    reconstruct::finalize_gray_row_f32(dst, &row[sx..sx + w], shift, max_sample);
                }
                Self::I32 { row, precision, .. } => {
                    let shift = 1i32 << (*precision - 1);
                    let max_sample = ((1i32 << *precision) - 1) as u32;
                    reconstruct::finalize_gray_row_i32(dst, &row[sx..sx + w], shift, max_sample);
                }
            }
        }

        fn copy_finalized_i32(&self, dst: &mut [i32]) {
            match self {
                Self::F32 { row, precision, .. } => {
                    reconstruct::finalize_row_f32_into(row, *precision, dst);
                }
                Self::I32 { row, precision, .. } => {
                    reconstruct::finalize_row_i32_into(row, *precision, dst);
                }
            }
        }
    }

    struct ParsedStripTile<'a> {
        header: CodestreamHeader,
        packets: t2::DecodedTilePackets<'a>,
        origin_x: usize,
        source_x: usize,
        source_y: usize,
        write_width: usize,
        write_height: usize,
    }

    struct StripTileRow<'a> {
        y0: u32,
        y1: u32,
        tiles: Vec<ParsedStripTile<'a>>,
    }

    enum TileDriver<'a> {
        Streaming {
            header: CodestreamHeader,
            packets: t2::DecodedTilePackets<'a>,
            trees: Vec<CompTree>,
            palette_lut: Option<(Vec<u8>, i32)>,
            aux_buf: Vec<u8>,
            y_i32: Vec<i32>,
            cb_i32: Vec<i32>,
            cr_i32: Vec<i32>,
            loaded_cy: Option<usize>,
            local_y: usize,
        },
        Fallback {
            raster: Vec<u8>,
            width: usize,
            channels: usize,
            local_y: usize,
        },
    }

    struct ActiveStripTile<'a> {
        origin_x: usize,
        source_x: usize,
        write_width: usize,
        driver: TileDriver<'a>,
    }

    impl ActiveStripTile<'_> {
        fn recycle(&mut self, pool: &Jp2BufferPool) {
            if let TileDriver::Streaming { trees, .. } = &mut self.driver {
                for t in trees {
                    t.recycle(pool);
                }
            }
        }
    }

    fn can_stream_tile(header: &CodestreamHeader, active_components: usize) -> bool {
        if !reconstruct::use_common_even_dwt(header) {
            return false;
        }
        let levels = header.cod.decomposition_levels;
        for c in 0..active_components {
            if header.transform_for(c) == WaveletTransform::Reversible53 {
                let prec = u32::from(header.siz.components[c].precision);
                let max_coeff = 1u32.checked_shl(prec.saturating_add(1)).unwrap_or(u32::MAX);
                if !crate::dwt::i32_lifting_is_safe(max_coeff, levels, header.cod.use_mct) {
                    return false;
                }
            }
        }
        true
    }

    /// Incremental top-to-bottom strip decoder for [`PreparedJp2`].
    ///
    /// Parses Tier-2 packets once at construction, maintains bounded rolling
    /// code-block stripes and DWT line rings per active tile row, and emits
    /// raster strips bit-identically to [`Jp2Decoder::decode_prepared_into`].
    pub struct Jp2StripDecoder<'a> {
        core: &'a ParsedJp2Core<'a>,
        ignore_container_palette: bool,
        format: DecodeOutputFormat,
        params: PackedDirectParameters,
        out_width: u32,
        out_height: u32,
        rows_emitted: u32,
        workers: usize,
        pool: Arc<Jp2BufferPool>,
        t1_scratch: t1::Tier1Scratch,
        t1_workers: Vec<t1::Tier1Scratch>,
        tile_rows: Vec<StripTileRow<'a>>,
        active_row_idx: Option<usize>,
        active_tiles: Vec<ActiveStripTile<'a>>,
    }

    impl Drop for Jp2StripDecoder<'_> {
        fn drop(&mut self) {
            for tile in &mut self.active_tiles {
                tile.recycle(&self.pool);
            }
        }
    }

    impl<'a> Jp2StripDecoder<'a> {
        /// Create a strip decoder with a fresh buffer pool.
        pub fn new(prepared: &'a PreparedJp2<'a>, request: &DecodeRequest) -> Result<Self> {
            Self::with_buffer_pool(prepared, request, Arc::new(Jp2BufferPool::default()))
        }

        /// Create a strip decoder reusing an existing [`Jp2Decoder`]'s buffer pool.
        pub fn from_decoder(
            prepared: &'a PreparedJp2<'a>,
            request: &DecodeRequest,
            decoder: &Jp2Decoder,
        ) -> Result<Self> {
            Self::with_buffer_pool(prepared, request, Arc::clone(&decoder.scratch.pool))
        }

        /// Create a strip decoder backed by `pool`.
        pub fn with_buffer_pool(
            prepared: &'a PreparedJp2<'a>,
            request: &DecodeRequest,
            pool: Arc<Jp2BufferPool>,
        ) -> Result<Self> {
            validate_decode_request(request)?;
            if matches!(request.output, DecodeOutputFormat::NativePlanarI32) {
                return Err(crate::Jp2LamError::InvalidInput(
                    "Jp2StripDecoder requires a packed output format".into(),
                ));
            }
            validate_prepared_scope(&prepared.core, request.ignore_container_palette)?;
            let Some(params) = packed_direct_parameters(
                &prepared.core,
                request.ignore_container_palette,
                request.resolution,
                request.output,
            )?
            else {
                return Err(crate::Jp2LamError::DecodeFailed(
                    "Jp2StripDecoder does not support this colorspace/format combination".into(),
                ));
            };
            let region = request
                .region
                .map(|r| project_region(&prepared.core.codestream.siz, r, params.reduce_levels))
                .transpose()?
                .map(|(spatial, _)| spatial);
            let (canvas_x0, canvas_y0, out_w, out_h) =
                packed_output_geometry(&prepared.core.codestream, params.reduce_levels, region)?;
            let out_width = u32::try_from(out_w)
                .map_err(|_| crate::Jp2LamError::DecodeFailed("strip width overflow".into()))?;
            let out_height = u32::try_from(out_h)
                .map_err(|_| crate::Jp2LamError::DecodeFailed("strip height overflow".into()))?;
            let workers = decode_thread_count(request.concurrency)?;
            let mut t2_scratch = t2::Tier2Scratch::new();
            let mut stats = StatsSink::disabled();
            let mut tile_rows: Vec<StripTileRow<'a>> = Vec::new();
            for (tile_index, part_indices) in
                prepared.core.tile_parts_by_tile.iter().enumerate()
            {
                let tile_index = u16::try_from(tile_index).map_err(|_| {
                    crate::Jp2LamError::DecodeFailed("tile index exceeds Isot range".into())
                })?;
                let (x0, y0, width, height) = tile_rect(&prepared.core.codestream, tile_index)?;
                let (rx0, rx1) = reduced_axis_bounds(x0, x0 + width, params.reduce_levels);
                let (ry0, ry1) = reduced_axis_bounds(y0, y0 + height, params.reduce_levels);
                let outside = region.is_some_and(|reg| {
                    rx0 >= reg.x1 || reg.x0 >= rx1 || ry0 >= reg.y1 || reg.y0 >= ry1
                });
                if outside {
                    continue;
                }
                let cx0 = region.map_or(rx0, |reg| rx0.max(reg.x0));
                let cy0 = region.map_or(ry0, |reg| ry0.max(reg.y0));
                let cx1 = region.map_or(rx1, |reg| rx1.min(reg.x1));
                let cy1 = region.map_or(ry1, |reg| ry1.min(reg.y1));
                let (header, packets) = decode_tile_packets_filtered(
                    &prepared.core,
                    tile_index,
                    part_indices,
                    params.reduce_levels,
                    params.active_components,
                    region,
                    &mut t2_scratch,
                    &mut stats,
                    &request.limits,
                    None,
                )?;
                let parsed = ParsedStripTile {
                    header,
                    packets,
                    origin_x: (cx0 - canvas_x0) as usize,
                    source_x: (cx0 - rx0) as usize,
                    source_y: (cy0 - ry0) as usize,
                    write_width: (cx1 - cx0) as usize,
                    write_height: (cy1 - cy0) as usize,
                };
                let row_y0 = cy0 - canvas_y0;
                let row_y1 = cy1 - canvas_y0;
                if let Some(last) = tile_rows
                    .iter_mut()
                    .find(|row| row.y0 == row_y0 && row.y1 == row_y1)
                {
                    last.tiles.push(parsed);
                } else {
                    tile_rows.push(StripTileRow {
                        y0: row_y0,
                        y1: row_y1,
                        tiles: vec![parsed],
                    });
                }
            }
            tile_rows.sort_by_key(|row| row.y0);
            let mut widest_row = 0u64;
            let mut packet_bytes = 0u64;
            for row in &tile_rows {
                let mut row_bytes = 0u64;
                for tile in &row.tiles {
                    packet_bytes = packet_bytes.saturating_add(tile.packets.retained_bytes());
                    row_bytes = row_bytes.saturating_add(working_set::strip_tile_bytes(
                        &tile.header,
                        params.active_components,
                        can_stream_tile(&tile.header, params.active_components),
                    )?);
                }
                widest_row = widest_row.max(row_bytes);
            }
            working_set::check_strips(
                &prepared.core,
                widest_row,
                packet_bytes,
                workers,
                &request.limits,
            )?;
            Ok(Self {
                core: &prepared.core,
                ignore_container_palette: request.ignore_container_palette,
                format: request.output,
                params,
                out_width,
                out_height,
                rows_emitted: 0,
                workers,
                pool,
                t1_scratch: t1::Tier1Scratch::new(),
                t1_workers: Vec::new(),
                tile_rows,
                active_row_idx: None,
                active_tiles: Vec::new(),
            })
        }

        /// Full decoded output `(width, height)` in pixels.
        pub fn decoded_dimensions(&self) -> (u32, u32) {
            (self.out_width, self.out_height)
        }

        /// Rows remaining to be emitted by subsequent [`Self::next_strip_into`] calls.
        pub fn remaining_rows(&self) -> u32 {
            self.out_height.saturating_sub(self.rows_emitted)
        }

        /// Decode up to `max_rows` scanlines sequentially into `target`.
        ///
        /// Returns `Ok(None)` when [`Self::remaining_rows`] is zero.
        pub fn next_strip_into(
            &mut self,
            max_rows: u32,
            target: DecodeTarget<'_>,
        ) -> Result<Option<DecodeIntoInfo>> {
            if self.rows_emitted >= self.out_height {
                return Ok(None);
            }
            if max_rows == 0 {
                return Err(crate::Jp2LamError::InvalidInput(
                    "strip max_rows must be at least 1".into(),
                ));
            }
            let strip_rows = max_rows.min(self.remaining_rows());
            self.validate_strip_target(strip_rows, &target)?;
            let threads = self.workers;
            let result = run_with_decode_workers(threads, |worker_count| {
                self.emit_strip_rows(strip_rows, target.data, target.stride, worker_count)
            });
            result?;
            self.rows_emitted += strip_rows;
            Ok(Some(DecodeIntoInfo {
                width: self.out_width,
                height: strip_rows,
                format: self.format,
                stride: target.stride,
            }))
        }

        fn validate_strip_target(&self, strip_rows: u32, target: &DecodeTarget<'_>) -> Result<()> {
            if target.premultiplied {
                return Err(crate::Jp2LamError::InvalidInput(
                    "strip decode premultiplied output is not implemented".into(),
                ));
            }
            if target.format != self.format {
                return Err(crate::Jp2LamError::InvalidInput(format!(
                    "strip target format {:?} does not match decoder format {:?}",
                    target.format, self.format
                )));
            }
            if target.width != self.out_width || target.height < strip_rows {
                return Err(crate::Jp2LamError::InvalidInput(format!(
                    "strip target {}x{} cannot hold {}x{} strip",
                    target.width, target.height, self.out_width, strip_rows
                )));
            }
            let min_stride = (self.out_width as usize)
                .checked_mul(target.format.bytes_per_pixel())
                .ok_or_else(|| crate::Jp2LamError::InvalidInput("strip stride overflow".into()))?;
            if target.stride < min_stride {
                return Err(crate::Jp2LamError::InvalidInput(format!(
                    "strip target stride {} < minimum {min_stride}",
                    target.stride
                )));
            }
            let need = target
                .stride
                .checked_mul(strip_rows as usize)
                .ok_or_else(|| {
                    crate::Jp2LamError::InvalidInput("strip buffer size overflow".into())
                })?;
            if target.data.len() < need {
                return Err(crate::Jp2LamError::InvalidInput(format!(
                    "strip buffer len {} < required {need}",
                    target.data.len()
                )));
            }
            Ok(())
        }

        fn emit_strip_rows(
            &mut self,
            strip_rows: u32,
            data: &mut [u8],
            stride: usize,
            worker_count: usize,
        ) -> Result<()> {
            let channels = self.params.channels;
            let row_bytes = (self.out_width as usize) * channels;
            for local_y in 0..strip_rows as usize {
                let global_y = self.rows_emitted + local_y as u32;
                self.ensure_tile_row(global_y, worker_count)?;
                let out_row = &mut data[local_y * stride..local_y * stride + row_bytes];
                for tile in &mut self.active_tiles {
                    let start = tile.origin_x * channels;
                    let end = start + tile.write_width * channels;
                    emit_tile_row(
                        &mut tile.driver,
                        &self.params,
                        tile.source_x,
                        tile.write_width,
                        &mut out_row[start..end],
                        &self.pool,
                        &mut self.t1_scratch,
                        &mut self.t1_workers,
                        worker_count,
                    )?;
                }
            }
            Ok(())
        }

        fn ensure_tile_row(&mut self, global_y: u32, worker_count: usize) -> Result<()> {
            if let Some(idx) = self.active_row_idx {
                if global_y < self.tile_rows[idx].y1 {
                    return Ok(());
                }
                for tile in &mut self.active_tiles {
                    tile.recycle(&self.pool);
                }
                self.active_tiles.clear();
            }
            let idx = self
                .tile_rows
                .iter()
                .position(|row| global_y >= row.y0 && global_y < row.y1)
                .ok_or_else(|| {
                    crate::Jp2LamError::DecodeFailed(format!(
                        "no strip tile row covers scanline {global_y}"
                    ))
                })?;
            let (palette, _) =
                effective_header_palette(&self.core.header, self.ignore_container_palette);
            let parsed_tiles = std::mem::take(&mut self.tile_rows[idx].tiles);
            for tile in parsed_tiles {
                let active = open_active_tile(
                    tile,
                    &self.params,
                    palette,
                    &self.pool,
                    &mut self.t1_scratch,
                    &mut self.t1_workers,
                    worker_count,
                )?;
                self.active_tiles.push(active);
            }
            self.active_row_idx = Some(idx);
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_synth_97(
        synth: &mut crate::dwt::RollingSynth97,
        height: usize,
        r: usize,
        ll: &mut RollingTree97,
        hl: &mut RollingSubband<f32>,
        lh: &mut RollingSubband<f32>,
        hh: &mut RollingSubband<f32>,
        lo_buf: &mut [f32],
        hi_buf: &mut [f32],
        ctx: &mut StripCtx<'_, '_>,
    ) -> Result<()> {
        if r >= height {
            synth.push_step(None);
            return Ok(());
        }
        let sub_y = r / 2;
        if r.is_multiple_of(2) {
            ll.next_row(lo_buf, ctx)?;
            hl.fill_row(sub_y, hi_buf, ctx)?;
        } else {
            lh.fill_row(sub_y, lo_buf, ctx)?;
            hh.fill_row(sub_y, hi_buf, ctx)?;
        }
        synth.push_step(Some((lo_buf, hi_buf)));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_synth_53(
        synth: &mut crate::dwt::RollingSynth53,
        height: usize,
        r: usize,
        ll: &mut RollingTree53,
        hl: &mut RollingSubband<i32>,
        lh: &mut RollingSubband<i32>,
        hh: &mut RollingSubband<i32>,
        lo_buf: &mut [i32],
        hi_buf: &mut [i32],
        ctx: &mut StripCtx<'_, '_>,
    ) -> Result<()> {
        if r >= height {
            synth.push_step(None);
            return Ok(());
        }
        let sub_y = r / 2;
        if r.is_multiple_of(2) {
            ll.next_row(lo_buf, ctx)?;
            hl.fill_row(sub_y, hi_buf, ctx)?;
        } else {
            lh.fill_row(sub_y, lo_buf, ctx)?;
            hh.fill_row(sub_y, hi_buf, ctx)?;
        }
        synth.push_step(Some((lo_buf, hi_buf)));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_tile_to_source_y(
        header: &CodestreamHeader,
        trees: &mut [CompTree],
        is_sycc: bool,
        source_y: usize,
        cb_i32: &mut [i32],
        cr_i32: &mut [i32],
        ctx: &mut StripCtx<'_, '_>,
    ) -> Result<Option<usize>> {
        if source_y == 0 {
            return Ok(None);
        }
        if !is_sycc || trees.len() != 3 {
            for _ in 0..source_y {
                for tree in trees.iter_mut() {
                    tree.pull_row(ctx)?;
                }
            }
            return Ok(None);
        }
        let dy1 = usize::from(header.siz.components[1].dy.max(1));
        let cbh = header.tile_component_dims(1)?.1;
        let target_cy = (source_y.saturating_sub(1) / dy1).min(cbh.saturating_sub(1));
        let mut loaded_cy = None;
        for y in 0..source_y {
            trees[0].pull_row(ctx)?;
            let cy = (y / dy1).min(cbh.saturating_sub(1));
            if loaded_cy != Some(cy) {
                trees[1].pull_row(ctx)?;
                trees[2].pull_row(ctx)?;
                loaded_cy = Some(cy);
                if cy == target_cy {
                    trees[1].copy_finalized_i32(cb_i32);
                    trees[2].copy_finalized_i32(cr_i32);
                }
            }
        }
        Ok(loaded_cy)
    }

    fn open_active_tile<'a>(
        mut tile: ParsedStripTile<'a>,
        params: &PackedDirectParameters,
        palette: Option<&jp2_parse::Palette>,
        pool: &Jp2BufferPool,
        t1_scratch: &mut t1::Tier1Scratch,
        t1_workers: &mut Vec<t1::Tier1Scratch>,
        worker_count: usize,
    ) -> Result<ActiveStripTile<'a>> {
        if can_stream_tile(&tile.header, params.active_components) {
            let kernel = crate::simd::PRIMITIVES.kernel;
            let mut trees = Vec::with_capacity(params.active_components);
            for c in 0..params.active_components {
                trees.push(CompTree::build(
                    &tile.header,
                    c,
                    &tile.packets.codeblocks,
                    kernel,
                )?);
            }
            let palette_lut = if params.has_palette {
                if let Some(pal) = palette {
                    let (lut, entries) =
                        reconstruct::build_packed_palette_lut(pal, params.channels, params.layout)?;
                    Some((lut, (entries.saturating_sub(1)) as i32))
                } else {
                    None
                }
            } else {
                None
            };
            let is_sycc = params.expected_space == ColorSpace::YCbCr;
            let (y_i32, mut cb_i32, mut cr_i32) = if is_sycc && trees.len() == 3 {
                let yw = tile.header.siz.width as usize;
                let (cw, _) = tile.header.tile_component_dims(1)?;
                (vec![0i32; yw], vec![0i32; cw], vec![0i32; cw])
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            let mut aux_buf = if params.active_components == 4 && tile.header.cod.use_mct {
                vec![0u8; tile.write_width]
            } else {
                Vec::new()
            };
            let packets = std::mem::replace(
                &mut tile.packets,
                t2::DecodedTilePackets {
                    codeblocks: Vec::new(),
                    segments: Vec::new(),
                    absent_blocks: Vec::new(),
                    packet_stats: t2::PacketStats::default(),
                    #[cfg(test)]
                    packets: Vec::new(),
                },
            );
            let mut ctx = StripCtx {
                header: &tile.header,
                packets: &packets,
                pool,
                t1_scratch,
                t1_workers,
                workers: worker_count,
            };
            let loaded_cy = advance_tile_to_source_y(
                &tile.header,
                &mut trees,
                is_sycc,
                tile.source_y,
                &mut cb_i32,
                &mut cr_i32,
                &mut ctx,
            )?;
            let _ = &mut aux_buf;
            return Ok(ActiveStripTile {
                origin_x: tile.origin_x,
                source_x: tile.source_x,
                write_width: tile.write_width,
                driver: TileDriver::Streaming {
                    header: tile.header,
                    packets,
                    trees,
                    palette_lut,
                    aux_buf,
                    y_i32,
                    cb_i32,
                    cr_i32,
                    loaded_cy,
                    local_y: tile.source_y,
                },
            });
        }
        let mut stats = StatsSink::disabled();
        let components = t1::decode_tile_component_range_with_scratch(
            &tile.header,
            &tile.packets,
            0..params.active_components,
            false,
            &mut stats,
            t1_scratch,
            t1_workers,
            worker_count,
            pool,
            None,
        )?;
        let stride = tile.write_width * params.channels;
        let mut raster = vec![0u8; stride * tile.write_height];
        let target = reconstruct::PackedWriteTarget {
            data: &mut raster,
            stride,
            channels: params.channels,
            origin_x: 0,
            origin_y: 0,
            source_x: tile.source_x,
            source_y: tile.source_y,
            width: tile.write_width,
            height: tile.write_height,
            layout: params.layout,
        };
        if let (true, Some(pal)) = (params.has_palette, palette) {
            let mut s97 = Vec::new();
            let mut s53 = Vec::new();
            reconstruct::reconstruct_palette_packed_u8_into(
                &tile.header,
                components.into_iter().next().ok_or_else(|| {
                    crate::Jp2LamError::DecodeFailed("missing palette index component".into())
                })?,
                pal,
                params.channels,
                params.layout,
                target,
                worker_count,
                pool,
                None,
                reconstruct::SynthScratches {
                    s97: &mut s97,
                    s53: &mut s53,
                },
                &mut stats,
            )?;
        } else {
            reconstruct::reconstruct_packed_u8_into(
                &tile.header,
                params.expected_space,
                params.channels,
                params.colour_channels,
                params.layout,
                components,
                target,
                worker_count,
                pool,
                None,
                &mut stats,
            )?;
        }
        Ok(ActiveStripTile {
            origin_x: tile.origin_x,
            source_x: tile.source_x,
            write_width: tile.write_width,
            driver: TileDriver::Fallback {
                raster,
                width: tile.write_width,
                channels: params.channels,
                local_y: 0,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tile_row(
        driver: &mut TileDriver<'_>,
        params: &PackedDirectParameters,
        sx: usize,
        w: usize,
        out_row: &mut [u8],
        pool: &Jp2BufferPool,
        t1_scratch: &mut t1::Tier1Scratch,
        t1_workers: &mut Vec<t1::Tier1Scratch>,
        worker_count: usize,
    ) -> Result<()> {
        match driver {
            TileDriver::Fallback {
                raster,
                width,
                channels,
                local_y,
            } => {
                let row_len = (*width) * (*channels);
                let off = (*local_y) * row_len;
                out_row.copy_from_slice(&raster[off..off + row_len]);
                *local_y += 1;
                Ok(())
            }
            TileDriver::Streaming {
                header,
                packets,
                trees,
                palette_lut,
                aux_buf,
                y_i32,
                cb_i32,
                cr_i32,
                loaded_cy,
                local_y,
            } => {
                let mut ctx = StripCtx {
                    header,
                    packets,
                    pool,
                    t1_scratch,
                    t1_workers,
                    workers: worker_count,
                };
                if let Some((lut, max_idx)) = palette_lut {
                    trees[0].pull_row(&mut ctx)?;
                    match &trees[0] {
                        CompTree::I32 { row, precision, .. } => {
                            let shift = 1i32 << (*precision - 1);
                            let max_sample = (1i32 << *precision) - 1;
                            reconstruct::map_palette_row_i32(
                                out_row,
                                &row[sx..sx + w],
                                shift,
                                max_sample,
                                lut,
                                *max_idx,
                                params.channels,
                            );
                        }
                        CompTree::F32 { row, precision, .. } => {
                            let shift = (1u32 << (*precision - 1)) as f32;
                            let max_sample = ((1u32 << *precision) - 1) as f32;
                            reconstruct::map_palette_row_f32(
                                out_row,
                                &row[sx..sx + w],
                                shift,
                                max_sample,
                                lut,
                                *max_idx,
                                params.channels,
                            );
                        }
                    }
                    *local_y += 1;
                    return Ok(());
                }
                if params.expected_space == ColorSpace::YCbCr {
                    trees[0].pull_row(&mut ctx)?;
                    trees[0].copy_finalized_i32(y_i32);
                    let dy1 = usize::from(header.siz.components[1].dy.max(1));
                    let dx1 = usize::from(header.siz.components[1].dx.max(1));
                    let (cbw, cbh) = header.tile_component_dims(1)?;
                    let cy = (*local_y / dy1).min(cbh.saturating_sub(1));
                    if *loaded_cy != Some(cy) {
                        trees[1].pull_row(&mut ctx)?;
                        trees[2].pull_row(&mut ctx)?;
                        trees[1].copy_finalized_i32(cb_i32);
                        trees[2].copy_finalized_i32(cr_i32);
                        *loaded_cy = Some(cy);
                    }
                    let prec = header.siz.components[0].precision;
                    reconstruct::write_sycc_row(
                        y_i32,
                        cb_i32,
                        cr_i32,
                        sx,
                        dx1,
                        cbw,
                        1i32 << (prec.saturating_sub(1)),
                        (1i32 << prec) - 1,
                        params.channels,
                        params.layout,
                        out_row,
                    );
                    *local_y += 1;
                    return Ok(());
                }
                for tree in trees.iter_mut() {
                    tree.pull_row(&mut ctx)?;
                }
                *local_y += 1;
                if params.channels == 1 {
                    trees[0].copy_finalized_u8(sx, w, out_row);
                    return Ok(());
                }
                if !header.cod.use_mct || trees.len() < 3 {
                    write_non_mct_strip_row(trees, sx, w, params, out_row);
                    return Ok(());
                }
                write_mct_strip_row(header, trees, aux_buf, sx, w, params, out_row);
                Ok(())
            }
        }
    }

    fn write_non_mct_strip_row(
        trees: &[CompTree],
        sx: usize,
        w: usize,
        params: &PackedDirectParameters,
        out_row: &mut [u8],
    ) {
        let ch = params.channels;
        for x in 0..w {
            let dst = &mut out_row[x * ch..(x + 1) * ch];
            if params.layout == reconstruct::PackedLayout::Bgra {
                dst[0] = trees[2].finalized_byte(sx + x);
                dst[1] = trees[1].finalized_byte(sx + x);
                dst[2] = trees[0].finalized_byte(sx + x);
                dst[3] = if trees.len() > 3 {
                    trees[3].finalized_byte(sx + x)
                } else {
                    255
                };
            } else if params.layout == reconstruct::PackedLayout::Rgbx {
                dst[0] = trees[0].finalized_byte(sx + x);
                dst[1] = trees[1].finalized_byte(sx + x);
                dst[2] = trees[2].finalized_byte(sx + x);
                dst[3] = 255;
            } else {
                for c in 0..ch {
                    dst[c] = trees[c].finalized_byte(sx + x);
                }
            }
        }
    }

    fn write_mct_strip_row(
        header: &CodestreamHeader,
        trees: &[CompTree],
        aux_buf: &mut [u8],
        sx: usize,
        w: usize,
        params: &PackedDirectParameters,
        out_row: &mut [u8],
    ) {
        let aux = if trees.len() >= 4 {
            trees[3].copy_finalized_u8(sx, w, aux_buf);
            Some(&aux_buf[..w])
        } else {
            None
        };
        let precisions = [
            header.siz.components[0].precision,
            header.siz.components[1].precision,
            header.siz.components[2].precision,
        ];
        match (&trees[0], &trees[1], &trees[2]) {
            (
                CompTree::F32 { row: r0, .. },
                CompTree::F32 { row: r1, .. },
                CompTree::F32 { row: r2, .. },
            ) => {
                if precisions == [8, 8, 8] {
                    reconstruct::pack_row_f32(
                        &r0[sx..sx + w],
                        &r1[sx..sx + w],
                        &r2[sx..sx + w],
                        aux,
                        reconstruct::PackRowParams {
                            apply_ict: true,
                            layout: params.layout,
                            channels: params.channels,
                            kernel: crate::simd::PRIMITIVES.kernel,
                        },
                        out_row,
                    );
                } else {
                    reconstruct::pack_row_f32_scaled(
                        &r0[sx..sx + w],
                        &r1[sx..sx + w],
                        &r2[sx..sx + w],
                        aux,
                        true,
                        precisions,
                        params.layout,
                        params.channels,
                        out_row,
                    );
                }
            }
            (
                CompTree::I32 { row: r0, .. },
                CompTree::I32 { row: r1, .. },
                CompTree::I32 { row: r2, .. },
            ) => {
                if precisions == [8, 8, 8] {
                    reconstruct::pack_row_i32(
                        &r0[sx..sx + w],
                        &r1[sx..sx + w],
                        &r2[sx..sx + w],
                        aux,
                        reconstruct::PackRowI32Params {
                            apply_rct: true,
                            layout: params.layout,
                            channels: params.channels,
                            kernel: crate::simd::PRIMITIVES.kernel,
                        },
                        out_row,
                    );
                } else {
                    reconstruct::pack_row_i32_scaled(
                        &r0[sx..sx + w],
                        &r1[sx..sx + w],
                        &r2[sx..sx + w],
                        aux,
                        true,
                        precisions,
                        params.layout,
                        params.channels,
                        out_row,
                    );
                }
            }
            _ => write_non_mct_strip_row(trees, sx, w, params, out_row),
        }
    }
}

pub use strip::Jp2StripDecoder;

#[cfg(test)]
mod tests {
    use super::*;
    /// The archive.org gray sample's SIZ: one 8-bit component in one tile.
    fn assert_archive_org_sample_siz(siz: &crate::j2k::decode_markers::SizSegment) {
        assert_eq!(siz.width, 3494);
        assert_eq!(siz.height, 4967);
        assert_eq!(siz.tile_width, 3494);
        assert_eq!(siz.tile_height, 4967);
        assert_eq!(siz.components.len(), 1);
        assert_eq!(siz.components[0].precision, 8);
        assert!(!siz.components[0].signed);
        assert_eq!(siz.components[0].dx, 1);
        assert_eq!(siz.components[0].dy, 1);
    }

    /// The archive.org gray sample's COD: one LRCP layer, five 9/7 levels,
    /// 64x64 code-blocks, no precincts and no SOP/EPH markers.
    fn assert_archive_org_sample_cod(cod: &crate::j2k::decode_markers::CodSegment) {
        assert_eq!(cod.progression_order, ProgressionOrder::Lrcp);
        assert_eq!(cod.layers, 1);
        assert_eq!(cod.decomposition_levels, 5);
        assert_eq!(cod.code_block_width, 64);
        assert_eq!(cod.code_block_height, 64);
        assert_eq!(cod.code_block_style, CodeBlockStyle::default());
        assert_eq!(cod.transform, WaveletTransform::Irreversible97);
        assert!(!cod.uses_precincts);
        assert!(!cod.sop_markers);
        assert!(!cod.eph_markers);
    }

    #[test]
    fn archive_org_sample_header_matches_decoder_scope() {
        let Some(bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let metadata = inspect_jp2(&bytes).expect("inspect sample jp2");

        assert_eq!(metadata.width, 3494);
        assert_eq!(metadata.height, 4967);
        assert_eq!(metadata.colorspace, ColorSpace::Gray);
        assert!(!metadata.has_ipr_metadata);
        assert_eq!(metadata.tile_part_count, 1);
        assert!(metadata.first_tile_payload_len > 1_000_000);

        assert_archive_org_sample_siz(&metadata.codestream.siz);
        assert_archive_org_sample_cod(&metadata.codestream.cod);

        let qcd = &metadata.codestream.qcd;
        assert_eq!(qcd.style, QuantizationStyle::ScalarExpounded);
        assert_eq!(qcd.guard_bits, 1);
        assert_eq!(qcd.steps.len(), 16);
        assert_eq!(metadata.codestream.comment_count, 2);
    }

    #[test]
    fn archive_org_rgb_sample_header_matches_decoder_scope() {
        let Some(bytes) = maybe_read_archive_org_rgb_sample() else {
            return;
        };
        let metadata = inspect_jp2(&bytes).expect("inspect rgb sample jp2");

        assert_eq!(metadata.width, 6000);
        assert_eq!(metadata.height, 4000);
        assert_eq!(metadata.colorspace, ColorSpace::Srgb);
        assert_eq!(metadata.tile_part_count, 1);

        let siz = &metadata.codestream.siz;
        assert_eq!(siz.components.len(), 3);
        for component in &siz.components {
            assert_eq!(component.precision, 8);
            assert!(!component.signed);
            assert_eq!(component.dx, 1);
            assert_eq!(component.dy, 1);
        }

        let cod = &metadata.codestream.cod;
        assert_eq!(cod.progression_order, ProgressionOrder::Lrcp);
        assert_eq!(cod.layers, 1);
        assert!(cod.use_mct);
        assert_eq!(cod.decomposition_levels, 5);
        assert_eq!(cod.code_block_width, 64);
        assert_eq!(cod.code_block_height, 64);
        assert_eq!(cod.code_block_style, CodeBlockStyle::default());
        assert_eq!(cod.transform, WaveletTransform::Irreversible97);
        assert!(!cod.uses_precincts);

        let qcd = &metadata.codestream.qcd;
        assert_eq!(qcd.style, QuantizationStyle::ScalarExpounded);
        assert_eq!(qcd.guard_bits, 1);
        assert_eq!(qcd.steps.len(), 16);
    }

    #[test]
    fn inspect_jp2_rejects_jp2_codestream_component_mismatch() {
        let Some(mut bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let ihdr = find_box_payload(&bytes, b"ihdr").expect("find ihdr");
        bytes[ihdr + 8..ihdr + 10].copy_from_slice(&2u16.to_be_bytes());

        let err = inspect_jp2(&bytes)
            .expect_err("JP2/SIZ component mismatch should fail during inspection")
            .to_string();

        assert!(err.contains("JP2 ihdr component count"), "{err}");
    }

    #[test]
    fn inspect_jp2_rejects_jp2_codestream_dimension_mismatch() {
        let Some(mut bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let ihdr = find_box_payload(&bytes, b"ihdr").expect("find ihdr");
        bytes[ihdr + 4..ihdr + 8].copy_from_slice(&1234u32.to_be_bytes());

        let err = inspect_jp2(&bytes)
            .expect_err("JP2/SIZ dimension mismatch should fail during inspection")
            .to_string();

        assert!(err.contains("JP2 ihdr dimensions"), "{err}");
    }

    #[test]
    fn decode_jp2_rejects_truncated_tile_payload_before_image_output() {
        let Some(bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let truncated = bytes[..bytes.len() - 4096].to_vec();

        let err =
            decode_jp2(&truncated).expect_err("truncated JP2 should fail before reconstruction");

        assert!(
            matches!(err, crate::Jp2LamError::DecodeFailed(_)),
            "{err:?}"
        );
        let err = err.to_string();
        assert!(
            err.contains("packet body extends past tile payload")
                || err.contains("tile payload has")
                || err.contains("tile-part length exceeded codestream size")
                || err.contains("EOC"),
            "{err}"
        );
    }

    #[test]
    fn decode_errors_expose_matchable_unsupported_feature_variant() {
        let Some(mut bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let ihdr = find_box_payload(&bytes, b"ihdr").expect("find ihdr");
        bytes[ihdr + 10] = 15;

        let err = inspect_jp2(&bytes).expect_err("unsupported JP2 bit depth should be matchable");

        assert!(err.is_decode_failure());
        assert!(err.is_unsupported_feature());
        assert!(
            matches!(err, crate::Jp2LamError::UnsupportedFeature(_)),
            "{err:?}"
        );
        assert!(err.message().contains("bit depth"));
    }

    #[test]
    #[ignore = "scans the full provided Archive.org RGB JP2 directory"]
    fn archive_org_rgb_directory_headers_match_decoder_scope() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/moreboysgirlsofh0000rhod_e0h1_orig_jp2"
        );
        let mut count = 0usize;
        for entry in std::fs::read_dir(dir).expect("read rgb jp2 directory") {
            let entry = entry.expect("directory entry");
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("jp2") {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read rgb jp2 page");
            let metadata = inspect_jp2(&bytes)
                .unwrap_or_else(|err| panic!("inspect {}: {err}", path.display()));
            assert_eq!(metadata.colorspace, ColorSpace::Srgb, "{}", path.display());
            assert_eq!(
                metadata.codestream.siz.components.len(),
                3,
                "{}",
                path.display()
            );
            assert_eq!(
                metadata.codestream.cod.progression_order,
                ProgressionOrder::Lrcp,
                "{}",
                path.display()
            );
            assert_eq!(metadata.codestream.cod.layers, 1, "{}", path.display());
            assert!(metadata.codestream.cod.use_mct, "{}", path.display());
            assert_eq!(
                metadata.codestream.cod.transform,
                WaveletTransform::Irreversible97,
                "{}",
                path.display()
            );
            assert_eq!(
                metadata.codestream.qcd.style,
                QuantizationStyle::ScalarExpounded,
                "{}",
                path.display()
            );
            count += 1;
        }
        assert!(count > 0, "expected at least one RGB JP2 page");
    }

    #[test]
    #[ignore = "decodes representative full-size Archive.org RGB JP2 pages"]
    fn archive_org_rgb_representative_pages_decode() {
        for name in [
            "moreboysgirlsofh0000rhod_e0h1_orig_0000.jp2",
            "moreboysgirlsofh0000rhod_e0h1_orig_0138.jp2",
            "moreboysgirlsofh0000rhod_e0h1_orig_0291.jp2",
        ] {
            let path = archive_org_rgb_path(name);
            let bytes = std::fs::read(&path).expect("read rgb jp2 page");
            let image =
                decode_jp2(&bytes).unwrap_or_else(|err| panic!("decode {}: {err}", path.display()));

            assert_eq!(image.width, 6000, "{}", path.display());
            assert_eq!(image.height, 4000, "{}", path.display());
            assert_eq!(image.colorspace, ColorSpace::Srgb, "{}", path.display());
            assert_eq!(image.components.len(), 3, "{}", path.display());
            assert_decoded_components_are_8bit_full_size(&image);
            assert!(image.components.iter().all(|component| {
                component.data.iter().any(|&sample| sample != 0)
                    && component.data.iter().any(|&sample| sample != 255)
            }));
        }
    }

    #[test]
    #[ignore = "decodes every provided Archive.org RGB JP2 page; expensive in debug builds"]
    fn archive_org_rgb_directory_decodes_all_pages() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/moreboysgirlsofh0000rhod_e0h1_orig_jp2"
        );
        let mut paths = std::fs::read_dir(dir)
            .expect("read rgb jp2 directory")
            .map(|entry| entry.expect("directory entry").path())
            .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("jp2"))
            .collect::<Vec<_>>();
        paths.sort();

        let mut count = 0usize;
        for path in paths {
            let bytes = std::fs::read(&path).expect("read rgb jp2 page");
            let image =
                decode_jp2(&bytes).unwrap_or_else(|err| panic!("decode {}: {err}", path.display()));
            assert_eq!(image.colorspace, ColorSpace::Srgb, "{}", path.display());
            assert_decoded_components_are_8bit_full_size(&image);
            count += 1;
        }
        assert!(count > 0, "expected at least one RGB JP2 page");
    }

    #[test]
    #[ignore = "requires ImageMagick; compares decoder output against an independent JP2 decoder"]
    fn archive_org_gray_crop_matches_imagemagick() {
        if !imagemagick_available() {
            eprintln!("skipping ImageMagick comparison because `magick` is not available");
            return;
        }

        let bytes = read_archive_org_sample();
        let image = decode_jp2(&bytes).expect("decode grayscale sample");
        let reference = imagemagick_raw_crop(
            &archive_org_gray_path(),
            RawCrop {
                x: 256,
                y: 256,
                width: 96,
                height: 96,
                channels: 1,
            },
        );

        assert_crop_close_to_reference(&image, 256, 256, 96, 96, &reference, 1, 1, 0.05);
    }

    #[test]
    #[ignore = "requires ImageMagick; compares decoder output against an independent JP2 decoder"]
    fn archive_org_rgb_crop_matches_imagemagick() {
        if !imagemagick_available() {
            eprintln!("skipping ImageMagick comparison because `magick` is not available");
            return;
        }

        let path = archive_org_rgb_path("moreboysgirlsofh0000rhod_e0h1_orig_0000.jp2");
        let bytes = std::fs::read(&path).expect("read rgb jp2 page");
        let image = decode_jp2(&bytes).expect("decode rgb sample");
        let reference = imagemagick_raw_crop(
            &path,
            RawCrop {
                x: 128,
                y: 128,
                width: 64,
                height: 64,
                channels: 3,
            },
        );

        assert_crop_close_to_reference(&image, 128, 128, 64, 64, &reference, 3, 3, 0.25);
    }

    #[test]
    fn archive_org_sample_packet_headers_split_tile_payload() {
        let Some(bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let parsed = jp2_parse::parse_jp2(&bytes).expect("parse jp2");
        let parts =
            codestream::parse_codestream_view(parsed.codestream, usize::MAX).expect("parse j2k");
        let codestream = CodestreamHeader::from_marker_segments_with_tile_headers(
            parts.main_header_segments.iter().copied(),
            parts.tile_parts[0].header_segments.iter().copied(),
            parts.tile_parts[0].header,
            parts.tile_parts.len(),
        )
        .expect("decode headers");
        let payload = parts.tile_parts[0].payload;
        let packets =
            t2::parse_tile_part_payload(&codestream, payload).expect("parse packet headers");

        assert_eq!(
            packets.packets.len(),
            codestream.cod.layers as usize * (usize::from(codestream.cod.decomposition_levels) + 1)
        );
        assert_eq!(
            packets
                .packets
                .iter()
                .map(|packet| packet.header_len + packet.body_len)
                .sum::<usize>(),
            payload.len()
        );
        assert!(!packets.codeblocks.is_empty());
        assert!(packets.codeblocks.iter().any(|block| block.passes > 0));
    }

    #[test]
    fn archive_org_sample_tier1_decodes_quantized_coefficients() {
        let Some(bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let parsed = jp2_parse::parse_jp2(&bytes).expect("parse jp2");
        let parts =
            codestream::parse_codestream_view(parsed.codestream, usize::MAX).expect("parse j2k");
        let codestream = CodestreamHeader::from_marker_segments_with_tile_headers(
            parts.main_header_segments.iter().copied(),
            parts.tile_parts[0].header_segments.iter().copied(),
            parts.tile_parts[0].header,
            parts.tile_parts.len(),
        )
        .expect("decode headers");
        let payload = parts.tile_parts[0].payload;
        let packets =
            t2::parse_tile_part_payload(&codestream, payload).expect("parse packet headers");
        let tile =
            t1::decode_tile_coefficients(&codestream, &packets).expect("decode tier1 blocks");

        assert_eq!(tile.width, 3494);
        assert_eq!(tile.height, 4967);
        // The Archive.org grayscale sample is irreversible 9/7, so Tier-1 now
        // emits the fused, already-dequantized `f32` subband plane.
        let plane = tile.into_real().expect("irreversible coefficient plane");
        assert_eq!(plane.len(), 3494 * 4967);
        assert!(plane.iter().any(|&coefficient| coefficient != 0.0));
    }

    #[test]
    fn archive_org_sample_reconstructs_grayscale_image() {
        let Some(bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let image = decode_jp2(&bytes).expect("decode sample jp2");

        assert_eq!(image.width, 3494);
        assert_eq!(image.height, 4967);
        assert_eq!(image.colorspace, ColorSpace::Gray);
        assert_eq!(image.components.len(), 1);
        assert_eq!(image.components[0].data.len(), 3494 * 4967);
        assert!(
            image.components[0]
                .data
                .iter()
                .all(|&sample| (0..=255).contains(&sample))
        );
        assert!(image.components[0].data.iter().any(|&sample| sample != 0));
        assert!(image.components[0].data.iter().any(|&sample| sample != 255));
    }

    /// Splice a `pclr`+`cmap` pair into a JP2's `jp2h` box, turning a
    /// single-component grayscale file into a palettized one whose palette
    /// expands that component to `columns` channels. This is the shape
    /// `Tirpitz-and-the-Imperial-German-Navy.pdf` carries: `ihdr` nc=1, a
    /// 256-entry 3-column `pclr`, and a `cmap` mapping all outputs from
    /// component 0.
    fn splice_palette(jp2: &[u8], columns: usize, entry: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut pclr = Vec::new();
        pclr.extend_from_slice(&256u16.to_be_bytes());
        pclr.push(columns as u8);
        pclr.extend(std::iter::repeat_n(7u8, columns)); // 8-bit unsigned columns
        for index in 0..256 {
            for column in 0..columns {
                pclr.push(entry(index, column));
            }
        }
        let mut cmap = Vec::new();
        for column in 0..columns {
            cmap.extend_from_slice(&0u16.to_be_bytes()); // CMP: component 0
            cmap.push(1); // MTYP: palette mapping
            cmap.push(column as u8); // PCOL
        }

        let boxed = |kind: &[u8; 4], payload: &[u8]| {
            let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
            out.extend_from_slice(kind);
            out.extend_from_slice(payload);
            out
        };
        let extra = [boxed(b"pclr", &pclr), boxed(b"cmap", &cmap)].concat();

        // Find jp2h, append the two boxes to it, and grow its length field.
        let mut out = Vec::new();
        let mut i = 0;
        while i + 8 <= jp2.len() {
            let len = u32::from_be_bytes(jp2[i..i + 4].try_into().unwrap()) as usize;
            let kind = &jp2[i + 4..i + 8];
            let len = if len == 0 { jp2.len() - i } else { len };
            if kind == b"jp2h" {
                out.extend_from_slice(&((len + extra.len()) as u32).to_be_bytes());
                out.extend_from_slice(&jp2[i + 4..i + len]);
                out.extend_from_slice(&extra);
            } else {
                out.extend_from_slice(&jp2[i..i + len]);
            }
            i += len;
        }
        out
    }

    fn gray_ramp_jp2(width: u32, height: u32) -> (Vec<u8>, Vec<u8>) {
        let samples = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 7 + y * 11) & 0xff) as u8))
            .collect::<Vec<_>>();
        let image = Image::from_gray_bytes(width, height, &samples).expect("source image");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("encode jp2");
        (encoded, samples)
    }

    #[test]
    fn container_palette_expands_the_index_component_by_default() {
        let (jp2, samples) = gray_ramp_jp2(32, 32);
        // Palette column c maps index i to `i + c` — so an expanded channel is
        // recognisably *not* the raw index.
        let palettized = splice_palette(&jp2, 3, |index, column| (index + column) as u8);

        let meta = inspect_jp2(&palettized).expect("inspect");
        assert_eq!(meta.container_palette_channels, Some(3));
        assert_eq!(
            meta.colorspace,
            ColorSpace::Srgb,
            "palette drives the space"
        );

        let decoded = decode_jp2(&palettized).expect("decode");
        assert_eq!(decoded.components.len(), 3);
        for (channel, component) in decoded.components.iter().enumerate() {
            let expected: Vec<i32> = samples
                .iter()
                .map(|s| (*s as usize + channel) as u8 as i32)
                .collect();
            assert_eq!(component.data, expected, "channel {channel}");
        }
    }

    #[test]
    fn palette_packed_rgb_matches_expanded_native_planes() {
        let (jp2, samples) = gray_ramp_jp2(32, 32);
        let palettized = splice_palette(&jp2, 3, |index, column| (index + column * 17) as u8);
        let result = decode_jp2_request(
            &palettized,
            &DecodeRequest {
                output: DecodeOutputFormat::Rgb8,
                ..Default::default()
            },
        )
        .expect("packed palette decode");
        let DecodeResult::Raster(raster) = result else {
            panic!("expected packed palette raster");
        };
        let expected: Vec<u8> = samples
            .iter()
            .flat_map(|&index| [index, index.wrapping_add(17), index.wrapping_add(34)])
            .collect();
        assert_eq!(raster.stride, 32 * 3);
        assert_eq!(raster.data, expected);
    }

    #[test]
    fn ignoring_the_container_palette_yields_the_raw_index_component() {
        // PDF `/Indexed` over `/JPXDecode`: §7.4.9 makes the PDF colour space
        // authoritative, so the consumer wants the index, not the container's
        // expansion of it. Without this, `Tirpitz-and-the-Imperial-German-Navy`
        // handed back three channels that looked like RGB but held DeviceN
        // inks, and the cover portrait was dropped as unpaintable.
        let (jp2, samples) = gray_ramp_jp2(32, 32);
        let palettized = splice_palette(&jp2, 3, |index, column| (index + column) as u8);

        let result = decode_jp2_request(
            &palettized,
            &DecodeRequest {
                output: DecodeOutputFormat::Gray8,
                ignore_container_palette: true,
                ..Default::default()
            },
        )
        .expect("decode ignoring the palette");
        let DecodeResult::Raster(raster) = result else {
            panic!("expected a packed raster");
        };
        assert_eq!(raster.format, DecodeOutputFormat::Gray8);
        let rows: Vec<u8> = (0..32usize)
            .flat_map(|y| raster.data[y * raster.stride..y * raster.stride + 32].to_vec())
            .collect();
        assert_eq!(rows, samples, "raw index samples, palette not applied");
    }

    #[test]
    fn ignoring_an_absent_container_palette_changes_nothing() {
        let (jp2, samples) = gray_ramp_jp2(32, 32);
        let plain = decode_jp2(&jp2).expect("decode");
        let ignored = decode_jp2_request(
            &jp2,
            &DecodeRequest {
                ignore_container_palette: true,
                ..Default::default()
            },
        )
        .expect("decode");
        let DecodeResult::Native(ignored) = ignored else {
            panic!("expected a native image");
        };
        assert_eq!(plain.components[0].data, ignored.components[0].data);
        let expected: Vec<i32> = samples.iter().map(|s| *s as i32).collect();
        assert_eq!(ignored.components[0].data, expected);
    }

    #[test]
    fn inspect_reports_a_palette_the_container_space_cannot_interpret() {
        // A `pclr` producing two channels over a Gray container space has no
        // valid standalone expansion, but an embedding format (PDF `/Indexed`,
        // ISO 32000-1 §7.4.9) overrides the space and only needs the raw index.
        // Inspection must therefore describe the palette instead of rejecting
        // the file, so the caller can choose an index-passthrough decode — the
        // dropped cover photo in The-Uyghurs-Strangers-in-Their-Own-Land.
        let (jp2, samples) = gray_ramp_jp2(32, 32);
        let palettized = splice_palette(&jp2, 2, |index, column| (index + column) as u8);

        let meta = inspect_jp2(&palettized).expect("inspect must not reject the palette");
        assert_eq!(meta.container_palette_channels, Some(2));

        // The default (validating) decode still declines it: there is no
        // standalone reading of a 2-channel Gray palette.
        assert!(decode_jp2(&palettized).is_err());

        // Index passthrough recovers the raw index samples for the PDF layer.
        let DecodeResult::Raster(raster) = decode_jp2_request(
            &palettized,
            &DecodeRequest {
                output: DecodeOutputFormat::Gray8,
                ignore_container_palette: true,
                ..Default::default()
            },
        )
        .expect("passthrough decode") else {
            panic!("expected a packed raster");
        };
        let rows: Vec<u8> = (0..32usize)
            .flat_map(|y| raster.data[y * raster.stride..y * raster.stride + 32].to_vec())
            .collect();
        assert_eq!(rows, samples, "raw index samples, palette not applied");
    }

    #[test]
    fn decode_jp2_roundtrips_native_gray_lossless() {
        let width = 32;
        let height = 32;
        let samples = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 7 + y * 11 + (x ^ y)) & 0xff) as u8))
            .collect::<Vec<_>>();
        let image = Image::from_gray_bytes(width, height, &samples).expect("source image");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("encode jp2");

        let decoded = decode_jp2(&encoded).expect("decode jp2");
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.height, height);
        assert_eq!(decoded.colorspace, ColorSpace::Gray);
        assert_eq!(decoded.components[0].data, image.components[0].data);
    }

    #[test]
    fn reduced_gray_decode_omits_high_resolution_codeblocks() {
        let width = 257;
        let height = 129;
        let image =
            Image::from_gray_bytes(width, height, &gray_fixture(width, height)).expect("source");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 75,
                format: crate::OutputFormat::Jp2,
                tile_policy: crate::TilePolicy::Single,
                ..Default::default()
            },
        )
        .expect("encode lossy jp2");

        let result = decode_jp2_request(
            &encoded,
            &DecodeRequest {
                resolution: DecodeResolution::ReduceLevels(1),
                output: DecodeOutputFormat::Gray8,
                ..Default::default()
            },
        )
        .expect("reduced decode");
        let DecodeResult::Raster(raster) = result else {
            panic!("expected packed raster");
        };
        assert_eq!((raster.width, raster.height), (129, 65));
        assert_eq!(raster.stride, 129);
        assert_eq!(raster.data.len(), 129 * 65);
        assert!(raster.data.iter().any(|&sample| sample != 0));

        let at_least = decode_jp2_request(
            &encoded,
            &DecodeRequest {
                resolution: DecodeResolution::AtLeast {
                    width: 100,
                    height: 50,
                    quality_margin: 1.25,
                },
                output: DecodeOutputFormat::Gray8,
                ..Default::default()
            },
        )
        .expect("AtLeast decode");
        let DecodeResult::Raster(at_least) = at_least else {
            panic!("expected packed AtLeast raster");
        };
        assert_eq!((at_least.width, at_least.height), (129, 65));
    }

    /// `DecodeMetadata::reduce_levels` is the reduction a decode actually
    /// uses: footprints that select one level decode to the same raster, at
    /// that level's size, so it is a sound cache identity for reduced decodes.
    #[test]
    fn reduce_levels_names_the_resolution_a_decode_uses() {
        let (width, height) = (257, 129);
        let image =
            Image::from_gray_bytes(width, height, &gray_fixture(width, height)).expect("source");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 75,
                format: crate::OutputFormat::Jp2,
                tile_policy: crate::TilePolicy::Single,
                ..Default::default()
            },
        )
        .expect("encode lossy jp2");
        let meta = inspect_jp2(&encoded).expect("inspect");
        assert!(meta.codestream.cod.decomposition_levels >= 3);

        let at_least = |width: u32, height: u32| DecodeResolution::AtLeast {
            width,
            height,
            quality_margin: 1.0,
        };
        let level = |resolution| meta.reduce_levels(resolution).expect("reduce levels");
        assert_eq!(level(DecodeResolution::Full), 0);
        assert_eq!(level(DecodeResolution::ReduceLevels(2)), 2);
        // Level 1 is 129x65 and level 2 is 65x33: a footprint keeps the
        // smallest level that still covers it.
        assert_eq!(level(at_least(257, 129)), 0);
        assert_eq!(level(at_least(129, 65)), 1);
        assert_eq!(level(at_least(66, 34)), 1);
        assert_eq!(level(at_least(65, 33)), 2);
        assert!(meta.reduce_levels(at_least(0, 33)).is_err());

        let decode = |resolution| {
            let request = DecodeRequest {
                resolution,
                output: DecodeOutputFormat::Gray8,
                ..Default::default()
            };
            let DecodeResult::Raster(raster) =
                decode_jp2_request(&encoded, &request).expect("decode")
            else {
                panic!("expected packed raster");
            };
            raster
        };
        let one_level = decode(DecodeResolution::ReduceLevels(1));
        assert_eq!(decode(at_least(129, 65)), one_level);
        assert_eq!(decode(at_least(70, 40)), one_level);
        assert_eq!(
            (one_level.width, one_level.height),
            meta.decoded_dimensions(at_least(70, 40))
                .expect("dimensions")
        );
        assert_ne!(decode(at_least(65, 33)), one_level);
    }

    #[test]
    fn reduced_rgb_decode_interleaves_directly() {
        let width = 129;
        let height = 65;
        let samples = (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    [
                        ((x * 5 + y * 3) & 0xff) as u8,
                        ((x * 2 + y * 11) & 0xff) as u8,
                        ((x * 13 + y * 7) & 0xff) as u8,
                    ]
                })
            })
            .collect::<Vec<_>>();
        let image = Image::from_rgb_bytes(width, height, &samples).expect("source");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 75,
                format: crate::OutputFormat::Jp2,
                tile_policy: crate::TilePolicy::Single,
                ..Default::default()
            },
        )
        .expect("encode lossy RGB jp2");

        let result = decode_jp2_request(
            &encoded,
            &DecodeRequest {
                resolution: DecodeResolution::ReduceLevels(1),
                output: DecodeOutputFormat::Rgb8,
                ..Default::default()
            },
        )
        .expect("reduced RGB decode");
        let DecodeResult::Raster(raster) = result else {
            panic!("expected packed RGB raster");
        };
        assert_eq!((raster.width, raster.height), (65, 33));
        assert_eq!(raster.stride, 65 * 3);
        assert_eq!(raster.data.len(), 65 * 33 * 3);
        assert!(raster.data.iter().any(|&sample| sample != 0));
    }

    #[test]
    fn decoder_session_reuses_scratch_without_changing_output() {
        let width = 127;
        let height = 67;
        let image =
            Image::from_gray_bytes(width, height, &gray_fixture(width, height)).expect("source");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 75,
                format: crate::OutputFormat::Jp2,
                tile_policy: crate::TilePolicy::Single,
                ..Default::default()
            },
        )
        .expect("encode lossy jp2");
        let request = DecodeRequest {
            resolution: DecodeResolution::ReduceLevels(1),
            output: DecodeOutputFormat::Gray8,
            ..Default::default()
        };
        let mut decoder = Jp2Decoder::new();

        let first = decoder.decode(&encoded, &request).expect("first decode");
        let mut parallel_request = request.clone();
        parallel_request.concurrency = DecodeConcurrency::Budgeted(2);
        let second = decoder
            .decode(&encoded, &parallel_request)
            .expect("second decode");
        let (DecodeResult::Raster(first), DecodeResult::Raster(second)) = (first, second) else {
            panic!("expected packed rasters");
        };
        assert_eq!(first, second);
    }

    #[test]
    fn decode_into_matches_decode_with_stride_padding() {
        let width = 32u32;
        let height = 24u32;
        let samples: Vec<u8> = (0..width * height * 3)
            .map(|i| ((i * 13 + 7) % 256) as u8)
            .collect();
        let image = Image::from_rgb_bytes(width, height, &samples).expect("source");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                tile_policy: crate::TilePolicy::Single,
                ..Default::default()
            },
        )
        .expect("encode");

        let request = DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            ..Default::default()
        };
        let mut decoder = Jp2Decoder::new();
        let DecodeResult::Raster(owned) = decoder.decode(&encoded, &request).expect("decode")
        else {
            panic!("expected raster");
        };

        let bpp = 3usize;
        let pad = 17usize;
        let stride = width as usize * bpp + pad;
        let mut buf = vec![0xA5u8; stride * height as usize];
        let info = decoder
            .decode_into(
                &encoded,
                &request,
                DecodeTarget {
                    data: &mut buf,
                    width,
                    height,
                    stride,
                    format: DecodeOutputFormat::Rgb8,
                    premultiplied: false,
                },
            )
            .expect("decode_into");
        assert_eq!(info.width, width);
        assert_eq!(info.height, height);
        assert_eq!(info.stride, stride);

        for y in 0..height as usize {
            let src = y * owned.stride;
            let dst = y * stride;
            assert_eq!(
                &buf[dst..dst + width as usize * bpp],
                &owned.data[src..src + width as usize * bpp],
                "row {y} active pixels"
            );
            assert!(
                buf[dst + width as usize * bpp..dst + stride]
                    .iter()
                    .all(|&b| b == 0xA5),
                "row {y} padding must be untouched"
            );
        }
    }

    #[test]
    fn decode_into_reduced_multi_tile_matches_owned_output() {
        let width = 95u32;
        let height = 70u32;
        let samples: Vec<u8> = (0..width * height * 3)
            .map(|i| ((i * 29 + 11) % 256) as u8)
            .collect();
        let image = Image::from_rgb_bytes(width, height, &samples).expect("source");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                tile_policy: crate::TilePolicy::Fixed {
                    width: 32,
                    height: 24,
                },
                ..Default::default()
            },
        )
        .expect("encode multi-tile");
        let request = DecodeRequest {
            resolution: DecodeResolution::ReduceLevels(1),
            output: DecodeOutputFormat::Rgb8,
            ..Default::default()
        };
        let metadata = inspect_jp2(&encoded).expect("inspect");
        let (decoded_width, decoded_height) = metadata
            .decoded_dimensions(request.resolution)
            .expect("reduced dimensions");
        let mut decoder = Jp2Decoder::new();
        let DecodeResult::Raster(owned) = decoder.decode(&encoded, &request).expect("decode")
        else {
            panic!("expected raster");
        };
        assert_eq!((owned.width, owned.height), (decoded_width, decoded_height));

        let row_bytes = decoded_width as usize * 3;
        let stride = row_bytes + 13;
        let mut target = vec![0xA5; stride * decoded_height as usize];
        let info = decoder
            .decode_into(
                &encoded,
                &request,
                DecodeTarget {
                    data: &mut target,
                    width: decoded_width,
                    height: decoded_height,
                    stride,
                    format: DecodeOutputFormat::Rgb8,
                    premultiplied: false,
                },
            )
            .expect("decode_into reduced multi-tile");
        assert_eq!(info.width, decoded_width);
        assert_eq!(info.height, decoded_height);
        for y in 0..decoded_height as usize {
            let src = y * owned.stride;
            let dst = y * stride;
            assert_eq!(
                &target[dst..dst + row_bytes],
                &owned.data[src..src + row_bytes],
                "row {y} active pixels"
            );
            assert!(
                target[dst + row_bytes..dst + stride]
                    .iter()
                    .all(|&byte| byte == 0xA5)
            );
        }
    }

    #[test]
    fn decode_into_rejects_short_buffer_and_native_format() {
        let width = 8u32;
        let height = 8u32;
        let samples = vec![0u8; (width * height * 3) as usize];
        let image = Image::from_rgb_bytes(width, height, &samples).expect("source");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                ..Default::default()
            },
        )
        .expect("encode");
        let mut decoder = Jp2Decoder::new();
        let request = DecodeRequest::default();
        let mut tiny = [0u8; 4];
        assert!(
            decoder
                .decode_into(
                    &encoded,
                    &request,
                    DecodeTarget {
                        data: &mut tiny,
                        width,
                        height,
                        stride: width as usize * 3,
                        format: DecodeOutputFormat::Rgb8,
                        premultiplied: false,
                    },
                )
                .is_err()
        );
        let mut buf = vec![0u8; (width * height * 3) as usize];
        assert!(
            decoder
                .decode_into(
                    &encoded,
                    &request,
                    DecodeTarget {
                        data: &mut buf,
                        width,
                        height,
                        stride: width as usize * 3,
                        format: DecodeOutputFormat::NativePlanarI32,
                        premultiplied: false,
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn rgbx_and_bgra_direct_match_rgb8_with_opaque_pad() {
        // Opaque pad formats must stay on the packed-direct path (no planar
        // fallback) for ordinary 3-component sRGB, and must match Rgb8 channel
        // values with X/A = 255 (and BGRA channel order for Bgra8).
        let width = 48u32;
        let height = 32u32;
        let samples = (0..width * height * 3)
            .map(|i| ((i * 17 + 41) % 256) as u8)
            .collect::<Vec<_>>();
        let image = Image::from_rgb_bytes(width, height, &samples).expect("source");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                tile_policy: crate::TilePolicy::Single,
                ..Default::default()
            },
        )
        .expect("encode RGB");

        let rgb = match decode_jp2_request(
            &encoded,
            &DecodeRequest {
                output: DecodeOutputFormat::Rgb8,
                ..Default::default()
            },
        )
        .expect("rgb8")
        {
            DecodeResult::Raster(r) => r,
            _ => panic!("expected rgb8 raster"),
        };
        let rgbx = match decode_jp2_request(
            &encoded,
            &DecodeRequest {
                output: DecodeOutputFormat::Rgbx8,
                ..Default::default()
            },
        )
        .expect("rgbx8")
        {
            DecodeResult::Raster(r) => r,
            _ => panic!("expected rgbx raster"),
        };
        let bgra = match decode_jp2_request(
            &encoded,
            &DecodeRequest {
                output: DecodeOutputFormat::Bgra8,
                ..Default::default()
            },
        )
        .expect("bgra8")
        {
            DecodeResult::Raster(r) => r,
            _ => panic!("expected bgra raster"),
        };

        assert_eq!(rgbx.format, DecodeOutputFormat::Rgbx8);
        assert_eq!(bgra.format, DecodeOutputFormat::Bgra8);
        assert_eq!(rgbx.stride, width as usize * 4);
        assert_eq!(bgra.stride, width as usize * 4);
        let pixels = (width * height) as usize;
        for i in 0..pixels {
            let r = rgb.data[i * 3];
            let g = rgb.data[i * 3 + 1];
            let b = rgb.data[i * 3 + 2];
            assert_eq!(&rgbx.data[i * 4..i * 4 + 4], &[r, g, b, 255]);
            assert_eq!(&bgra.data[i * 4..i * 4 + 4], &[b, g, r, 255]);
        }
    }

    #[test]
    fn serial_and_budgeted_tier1_are_byte_identical() {
        // Large enough that every high-frequency subband holds several 64x64
        // code blocks, so the parallel Tier-1 loop fans real work across
        // workers and its disjoint plane writes must reproduce the serial path.
        let width = 300;
        let height = 220;
        for quality in [75, 100] {
            let image = Image::from_gray_bytes(width, height, &gray_fixture(width, height))
                .expect("source image");
            let encoded = crate::encode(
                &image,
                &crate::EncodeOptions {
                    quality,
                    format: crate::OutputFormat::Jp2,
                    tile_policy: crate::TilePolicy::Single,
                    ..Default::default()
                },
            )
            .expect("encode jp2");

            let serial = decode_jp2_request(
                &encoded,
                &DecodeRequest {
                    concurrency: DecodeConcurrency::Serial,
                    ..Default::default()
                },
            )
            .expect("serial decode");
            let budgeted = decode_jp2_request(
                &encoded,
                &DecodeRequest {
                    concurrency: DecodeConcurrency::Budgeted(4),
                    ..Default::default()
                },
            )
            .expect("budgeted decode");
            let budget_one = decode_jp2_request(
                &encoded,
                &DecodeRequest {
                    concurrency: DecodeConcurrency::Budgeted(1),
                    ..Default::default()
                },
            )
            .expect("single-worker budgeted decode");
            let (
                DecodeResult::Native(serial),
                DecodeResult::Native(budgeted),
                DecodeResult::Native(budget_one),
            ) = (serial, budgeted, budget_one)
            else {
                panic!("expected native images");
            };
            assert_eq!(
                serial.components[0].data, budgeted.components[0].data,
                "quality {quality}: serial and Budgeted(4) Tier-1 output diverged"
            );
            assert_eq!(
                serial.components[0].data, budget_one.components[0].data,
                "quality {quality}: serial and Budgeted(1) Tier-1 output diverged"
            );
            // The compatibility path remains serial; confirm it too matches
            // the explicitly budgeted output bit-for-bit.
            let compat = decode_jp2(&encoded).expect("compat decode");
            assert_eq!(
                serial.components[0].data, compat.components[0].data,
                "quality {quality}: decode_jp2 diverged from serial Tier-1"
            );
        }
    }

    #[test]
    fn concurrent_budgeted_decoders_share_one_stable_executor() {
        let first = shared_decode_pool().expect("shared decode pool");
        let second = shared_decode_pool().expect("shared decode pool reused");
        assert!(std::ptr::eq(first, second));

        let width = 160;
        let height = 120;
        let image = Image::from_gray_bytes(width, height, &gray_fixture(width, height))
            .expect("source image");
        let encoded = std::sync::Arc::new(
            crate::encode(
                &image,
                &crate::EncodeOptions {
                    quality: 75,
                    format: crate::OutputFormat::Jp2,
                    tile_policy: crate::TilePolicy::Single,
                    ..Default::default()
                },
            )
            .expect("encode jp2"),
        );
        let expected = match decode_jp2_request(
            &encoded,
            &DecodeRequest {
                concurrency: DecodeConcurrency::Serial,
                ..Default::default()
            },
        )
        .expect("serial decode")
        {
            DecodeResult::Native(image) => image.components[0].data.clone(),
            DecodeResult::Raster(_) => panic!("expected native image"),
        };

        let decoders = (0..4)
            .map(|_| {
                let encoded = encoded.clone();
                std::thread::spawn(move || {
                    let mut decoder = Jp2Decoder::new();
                    match decoder
                        .decode(
                            &encoded,
                            &DecodeRequest {
                                concurrency: DecodeConcurrency::Budgeted(4),
                                ..Default::default()
                            },
                        )
                        .expect("concurrent budgeted decode")
                    {
                        DecodeResult::Native(image) => {
                            image
                                .components
                                .into_iter()
                                .next()
                                .expect("decoded component")
                                .data
                        }
                        DecodeResult::Raster(_) => panic!("expected native image"),
                    }
                })
            })
            .collect::<Vec<_>>();
        for decoder in decoders {
            assert_eq!(decoder.join().expect("decode worker"), expected);
        }
    }

    #[test]
    fn multi_tile_reduced_decode_stitches_reduced_tiles() {
        let width = 300u32;
        let height = 220u32;
        // A smooth gradient so a reduced (LL-band) reconstruction tracks a 2:1
        // subsample of the source; a mis-placed tile would shift whole regions.
        let samples: Vec<u8> = (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| ((x * 200 / width + y * 200 / height).min(255)) as u8)
            })
            .collect();
        let image = Image::from_gray_bytes(width, height, &samples).expect("source image");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                tile_policy: crate::TilePolicy::Fixed {
                    width: 128,
                    height: 128,
                },
                ..Default::default()
            },
        )
        .expect("encode multi-tile jp2");

        let metadata = inspect_jp2(&encoded).expect("inspect multi-tile jp2");
        assert!(
            metadata.tile_part_count >= 4,
            "expected several tiles, found {}",
            metadata.tile_part_count
        );

        // Full-resolution multi-tile decode round-trips losslessly.
        let full = decode_jp2(&encoded).expect("full multi-tile decode");
        assert_eq!((full.width, full.height), (width, height));
        assert_eq!(
            full.components[0].data,
            samples.iter().map(|&s| i32::from(s)).collect::<Vec<_>>()
        );

        // Reduced-by-one decode across every tile (previously rejected).
        let reduced = decode_jp2_request(
            &encoded,
            &DecodeRequest {
                resolution: DecodeResolution::ReduceLevels(1),
                output: DecodeOutputFormat::NativePlanarI32,
                ..Default::default()
            },
        )
        .expect("reduced multi-tile decode");
        let DecodeResult::Native(reduced) = reduced else {
            panic!("expected native image");
        };
        assert_eq!((reduced.width, reduced.height), (150, 110));
        assert_eq!(
            reduced.components[0].data.len(),
            150 * 110,
            "reduced canvas sample count"
        );

        let rw = reduced.width as usize;
        let (mut total, mut count) = (0i64, 0i64);
        for ry in 0..reduced.height as usize {
            for rx in 0..rw {
                let got = reduced.components[0].data[ry * rw + rx];
                let sx = (rx * 2).min(width as usize - 1);
                let sy = (ry * 2).min(height as usize - 1);
                let want = i32::from(samples[sy * width as usize + sx]);
                total += i64::from((got - want).abs());
                count += 1;
            }
        }
        let mad = total as f64 / count as f64;
        assert!(
            mad < 12.0,
            "reduced multi-tile decode diverged from a 2:1 source subsample: MAD={mad}"
        );
    }

    #[test]
    fn b11_multi_tile_parts_reassemble_one_tile_packet_sequence() {
        let width = 64;
        let height = 64;
        let samples = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 13 + y * 29 + (x ^ y)) & 0xff) as u8))
            .collect::<Vec<_>>();
        let image = Image::from_gray_bytes(width, height, &samples).expect("source image");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("encode jp2");

        // ISO/IEC 15444-1 B.11 permits both the exact part count and zero
        // (unspecified) for TNsot. Both streams contain the same two ordered
        // packet-boundary tile-parts.
        for declared_part_count in [2, 0] {
            let multi_part =
                split_native_jp2_tile_at_packet_boundary(&encoded, declared_part_count);
            let metadata = inspect_jp2(&multi_part).expect("inspect multi-part jp2");
            assert_eq!(metadata.tile_part_count, 2);

            let decoded = decode_jp2(&multi_part).expect("decode multi-part jp2");
            assert_eq!(decoded.components[0].data, image.components[0].data);
        }
    }

    #[test]
    fn a42_rejects_out_of_order_tile_part_indices() {
        let image = Image::from_gray_bytes(64, 64, &gray_fixture(64, 64)).expect("source image");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("encode jp2");
        let mut multi_part = split_native_jp2_tile_at_packet_boundary(&encoded, 2);
        let (codestream_start, codestream_end) = top_level_box_range(&multi_part, b"jp2c");
        let second_sot = multi_part[codestream_start..codestream_end]
            .windows(2)
            .enumerate()
            .filter_map(|(offset, marker)| (marker == [0xff, 0x90]).then_some(offset))
            .nth(1)
            .expect("second SOT marker");
        // TPsot is byte 10 of the fixed 12-byte SOT segment. Repeating zero
        // violates A.4.2's required per-tile ordering.
        multi_part[codestream_start + second_sot + 10] = 0;

        let err = decode_jp2(&multi_part)
            .expect_err("out-of-order tile-parts must be rejected")
            .to_string();
        assert!(err.contains("tile-part order is invalid"), "{err}");
    }

    #[test]
    fn b11_groups_interleaved_tile_parts_by_their_tile() {
        let image = Image::from_gray_bytes(64, 64, &gray_fixture(64, 64)).expect("source image");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("encode jp2");
        let mut header = inspect_jp2(&encoded).expect("inspect jp2").codestream;
        header.siz.width = 128;
        header.siz.tile_width = 64;

        let parts = codestream::CodestreamView {
            main_header_segments: Vec::new(),
            tile_parts: vec![
                tile_part_view(0, 0, 2),
                tile_part_view(1, 0, 2),
                tile_part_view(0, 1, 2),
                tile_part_view(1, 1, 2),
            ],
            structural_bytes: 0,
        };

        assert_eq!(
            tile_part_indices_by_tile(&parts, &header).expect("valid B.11 order"),
            vec![vec![0, 2], vec![1, 3]]
        );
    }

    #[test]
    fn tnsot_is_advisory_extra_tile_part_is_accepted() {
        // Real Kakadu-encoded archive.org scans emit one more tile-part than
        // TNsot declares (here TPsot 0..=5 with TNsot=5). OpenJPEG and PDFium
        // decode these; we must too, treating TNsot as advisory while still
        // requiring TPsot to arrive in order. See `tile_part_indices_by_tile`.
        let image = Image::from_gray_bytes(64, 64, &gray_fixture(64, 64)).expect("source image");
        let encoded = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                format: crate::OutputFormat::Jp2,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("encode jp2");
        let header = inspect_jp2(&encoded).expect("inspect jp2").codestream;

        let parts = codestream::CodestreamView {
            main_header_segments: Vec::new(),
            tile_parts: vec![
                tile_part_view(0, 0, 5),
                tile_part_view(0, 1, 5),
                tile_part_view(0, 2, 5),
                tile_part_view(0, 3, 5),
                tile_part_view(0, 4, 5),
                tile_part_view(0, 5, 5), // one past the declared TNsot=5
            ],
            structural_bytes: 0,
        };

        assert_eq!(
            tile_part_indices_by_tile(&parts, &header).expect("TNsot must be advisory"),
            vec![vec![0, 1, 2, 3, 4, 5]]
        );
    }

    #[test]
    fn decode_from_reader_matches_slice_decode() {
        let Some(bytes) = maybe_read_archive_org_sample() else {
            return;
        };
        let from_slice = decode_jp2(&bytes).expect("decode slice");
        let mut cursor = std::io::Cursor::new(&bytes);
        let from_reader = decode_from_reader(&mut cursor).expect("decode reader");

        assert_eq!(from_reader.width, from_slice.width);
        assert_eq!(from_reader.height, from_slice.height);
        assert_eq!(from_reader.colorspace, from_slice.colorspace);
        assert_eq!(
            from_reader.components[0].data,
            from_slice.components[0].data
        );
    }

    struct ObservedReader<'a> {
        bytes: &'a [u8],
        offset: usize,
        reads: usize,
        largest_request: usize,
    }

    impl Read for ObservedReader<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            self.reads += 1;
            self.largest_request = self.largest_request.max(buffer.len());
            let remaining = &self.bytes[self.offset..];
            let count = remaining.len().min(buffer.len());
            buffer[..count].copy_from_slice(&remaining[..count]);
            self.offset += count;
            Ok(count)
        }
    }

    #[test]
    fn reader_decode_spools_in_fixed_chunks_without_heap_buffering_the_source() {
        let mut state = 0x1234_5678u32;
        let samples = (0..512 * 512)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect::<Vec<_>>();
        let image = Image::from_gray_bytes(512, 512, &samples).expect("reader fixture");
        let bytes = crate::encode(
            &image,
            &crate::EncodeOptions {
                quality: 100,
                ..Default::default()
            },
        )
        .expect("reader fixture encode");
        assert!(bytes.len() > 64 * 1024, "fixture must span several chunks");
        let mut reader = ObservedReader {
            bytes: &bytes,
            offset: 0,
            reads: 0,
            largest_request: 0,
        };
        let decoded = decode_from_reader(&mut reader).expect("spill-backed reader decode");
        assert_eq!((decoded.width, decoded.height), (512, 512));
        assert!(reader.reads >= 3, "expected multiple source reads");
        assert_eq!(reader.largest_request, 64 * 1024);
    }

    #[test]
    fn reader_input_limit_stops_ingestion_before_the_complete_source() {
        let source = vec![0u8; 256 * 1024];
        let mut reader = ObservedReader {
            bytes: &source,
            offset: 0,
            reads: 0,
            largest_request: 0,
        };
        let request = DecodeRequest {
            limits: DecodeLimits {
                max_input_bytes: 64 * 1024,
                ..DecodeLimits::default()
            },
            ..DecodeRequest::default()
        };
        let error = decode_from_reader_request(&mut reader, &request)
            .expect_err("input ceiling must stop the reader")
            .to_string();
        assert!(error.contains("input length"), "{error}");
        assert!(reader.offset < source.len());
    }

    #[test]
    fn decode_limits_reject_pixels_packets_precincts_and_codeblocks() {
        let (bytes, _) = gray_ramp_jp2(32, 32);
        for (name, expected, limits) in [
            (
                "pixels",
                "pixel",
                DecodeLimits {
                    max_pixels: 100,
                    ..DecodeLimits::default()
                },
            ),
            (
                "packets",
                "packet",
                DecodeLimits {
                    max_packets: 0,
                    ..DecodeLimits::default()
                },
            ),
            (
                "precincts",
                "precinct",
                DecodeLimits {
                    max_precincts: 0,
                    ..DecodeLimits::default()
                },
            ),
            (
                "code-block",
                "code-block",
                DecodeLimits {
                    max_code_blocks: 0,
                    ..DecodeLimits::default()
                },
            ),
        ] {
            let request = DecodeRequest {
                limits,
                ..DecodeRequest::default()
            };
            let error = decode_jp2_request(&bytes, &request)
                .expect_err(name)
                .to_string();
            assert!(error.contains(expected), "{name}: {error}");
        }
    }

    #[test]
    fn inspection_honors_input_pixel_and_working_set_limits() {
        let (bytes, _) = gray_ramp_jp2(32, 32);
        for (name, limits) in [
            (
                "input length",
                DecodeLimits {
                    max_input_bytes: bytes.len() - 1,
                    ..DecodeLimits::default()
                },
            ),
            (
                "pixel count",
                DecodeLimits {
                    max_pixels: 100,
                    ..DecodeLimits::default()
                },
            ),
            (
                "working set",
                DecodeLimits {
                    max_working_bytes: 1,
                    ..DecodeLimits::default()
                },
            ),
        ] {
            let error = inspect_jp2_with_limits(&bytes, &limits)
                .expect_err(name)
                .to_string();
            assert!(error.contains(name), "{name}: {error}");
        }
    }

    #[test]
    fn working_set_limit_combines_pixels_and_retained_codestream_structure() {
        let (bytes, _) = gray_ramp_jp2(32, 32);
        let decode_within = |max_working_bytes| {
            decode_jp2_request(
                &bytes,
                &DecodeRequest {
                    limits: DecodeLimits {
                        max_working_bytes,
                        ..DecodeLimits::default()
                    },
                    ..DecodeRequest::default()
                },
            )
        };
        let error = decode_within(4096).unwrap_err();
        assert!(error.is_limit_exceeded(), "{error:?}");
        assert!(error.to_string().contains("including"));
        assert!(error.to_string().contains("codestream structure"));
        // Inspecting allocates no planes, so only the structure counts.
        let limits = DecodeLimits {
            max_working_bytes: 4096,
            ..DecodeLimits::default()
        };
        inspect_jp2_with_limits(&bytes, &limits).expect("inspect needs no plane memory");
    }

    fn maybe_read_archive_org_sample() -> Option<Vec<u8>> {
        read_optional_fixture(&archive_org_gray_path(), "Archive.org grayscale JP2")
    }

    fn read_archive_org_sample() -> Vec<u8> {
        maybe_read_archive_org_sample().expect("read sample jp2")
    }

    fn maybe_read_archive_org_rgb_sample() -> Option<Vec<u8>> {
        read_optional_fixture(
            &archive_org_rgb_path("moreboysgirlsofh0000rhod_e0h1_orig_0000.jp2"),
            "Archive.org RGB JP2",
        )
    }

    fn maybe_read_rgba_alpha_sample() -> Option<Vec<u8>> {
        read_optional_fixture(
            &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("rgba_gradient_alpha_sample.jp2"),
            "sRGB+alpha JP2",
        )
    }

    /// An sRGB image with an in-data (`cdef`) opacity channel decodes to packed
    /// RGBA8: the three colour planes take the inverse ICT, the 4th (alpha) plane
    /// is reconstructed straight and interleaved. The fixture's alpha is a
    /// horizontal 0..255 gradient (losslessly coded), so it reconstructs exactly.
    #[test]
    fn srgb_alpha_decodes_to_rgba_with_gradient_mask() {
        let Some(bytes) = maybe_read_rgba_alpha_sample() else {
            return;
        };
        let meta = inspect_jp2(&bytes).expect("inspect rgba");
        assert_eq!(meta.colorspace, ColorSpace::Srgb);
        let alpha = meta.in_data_alpha.expect("in-data alpha channel");
        assert_eq!(alpha.component, 3);
        assert!(!alpha.premultiplied);

        let mut decoder = Jp2Decoder::new();
        let rgba = match decoder
            .decode(
                &bytes,
                &DecodeRequest {
                    resolution: DecodeResolution::Full,
                    output: DecodeOutputFormat::Rgba8,
                    region: None,
                    concurrency: DecodeConcurrency::Serial,
                    ignore_container_palette: false,
                    limits: DecodeLimits::default(),
                },
            )
            .expect("rgba decode")
        {
            DecodeResult::Raster(raster) => raster,
            other => panic!("expected packed raster, got {other:?}"),
        };
        let w = rgba.width as usize;
        let h = rgba.height as usize;
        assert_eq!(rgba.stride, w * 4);
        for y in 0..h {
            let mut prev = 0u8;
            for x in 0..w {
                let a = rgba.data[(y * w + x) * 4 + 3];
                assert!(
                    a >= prev,
                    "alpha must be non-decreasing across x at row {y}"
                );
                prev = a;
            }
            assert_eq!(rgba.data[y * w * 4 + 3], 0, "left column transparent");
            assert_eq!(
                rgba.data[(y * w + w - 1) * 4 + 3],
                255,
                "right column opaque"
            );
        }

        // Rgb8 on the same stream drops the alpha (three interleaved planes).
        let rgb = match decoder
            .decode(
                &bytes,
                &DecodeRequest {
                    resolution: DecodeResolution::Full,
                    output: DecodeOutputFormat::Rgb8,
                    region: None,
                    concurrency: DecodeConcurrency::Serial,
                    ignore_container_palette: false,
                    limits: DecodeLimits::default(),
                },
            )
            .expect("rgb decode")
        {
            DecodeResult::Raster(raster) => raster,
            other => panic!("expected packed raster, got {other:?}"),
        };
        assert_eq!(rgb.stride, w * 3);
    }

    fn read_optional_fixture(path: &std::path::Path, label: &str) -> Option<Vec<u8>> {
        match std::fs::read(path) {
            Ok(bytes) => Some(bytes),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                eprintln!(
                    "skipping {label} fixture test because {} is not present",
                    path.display()
                );
                None
            }
            Err(err) => panic!("read {}: {err}", path.display()),
        }
    }

    /// Payload offset of the first `box_type` box in `bytes`, descending into
    /// `jp2h`.
    fn find_box_payload(bytes: &[u8], box_type: &[u8; 4]) -> Option<usize> {
        let mut pos = 0usize;
        while pos + 8 <= bytes.len() {
            let start = pos;
            let lbox =
                u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                    as usize;
            let current_type = &bytes[pos + 4..pos + 8];
            pos += 8;
            let (payload_start, end) = if lbox == 1 {
                if pos + 8 > bytes.len() {
                    return None;
                }
                let xlbox = u64::from_be_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]) as usize;
                pos += 8;
                (pos, start.checked_add(xlbox)?)
            } else if lbox == 0 {
                (pos, bytes.len())
            } else {
                (pos, start.checked_add(lbox)?)
            };
            if end > bytes.len() || end < payload_start {
                return None;
            }
            if current_type == box_type {
                return Some(payload_start);
            }
            if current_type == b"jp2h" {
                if let Some(found) = find_box_payload(&bytes[payload_start..end], box_type) {
                    return Some(payload_start + found);
                }
            }
            pos = end;
        }
        None
    }

    fn split_native_jp2_tile_at_packet_boundary(bytes: &[u8], total_parts: u8) -> Vec<u8> {
        let (codestream_start, codestream_end) = top_level_box_range(bytes, b"jp2c");
        let codestream = &bytes[codestream_start..codestream_end];
        let parts = codestream::parse_codestream_view(codestream, usize::MAX)
            .expect("parse native codestream");
        assert_eq!(
            parts.tile_parts.len(),
            1,
            "native fixture has one tile-part"
        );
        assert!(parts.tile_parts[0].header_segments.is_empty());
        let header = CodestreamHeader::from_marker_segments(
            parts.main_header_segments.iter().copied(),
            parts.tile_parts[0].header,
            1,
        )
        .expect("parse native headers");
        let packets = t2::parse_tile_part_payload(&header, parts.tile_parts[0].payload)
            .expect("parse native packet boundaries");
        assert!(packets.packets.len() >= 2, "fixture needs multiple packets");
        let split_at = packets.packets[0].header_len + packets.packets[0].body_len;
        let payload = parts.tile_parts[0].payload;
        assert!(split_at > 0 && split_at < payload.len());

        let sot_start = codestream
            .windows(2)
            .position(|marker| marker == [0xff, 0x90])
            .expect("native SOT marker");
        let payload_start = sot_start + 14;
        assert_eq!(&codestream[sot_start + 12..payload_start], &[0xff, 0x93]);
        assert_eq!(
            &codestream[payload_start..codestream.len() - 2],
            payload,
            "native fixture has no tile header markers"
        );

        let mut split_codestream = Vec::with_capacity(codestream.len() + 14);
        split_codestream.extend_from_slice(&codestream[..sot_start]);
        append_tile_part(
            &mut split_codestream,
            0,
            0,
            total_parts,
            &payload[..split_at],
        );
        append_tile_part(
            &mut split_codestream,
            0,
            1,
            total_parts,
            &payload[split_at..],
        );
        split_codestream.extend_from_slice(&[0xff, 0xd9]);

        let mut output = Vec::with_capacity(bytes.len() + 14);
        output.extend_from_slice(&bytes[..codestream_start - 8]);
        let box_len = u32::try_from(split_codestream.len() + 8).expect("jp2c box length");
        output.extend_from_slice(&box_len.to_be_bytes());
        output.extend_from_slice(b"jp2c");
        output.extend_from_slice(&split_codestream);
        output.extend_from_slice(&bytes[codestream_end..]);
        output
    }

    fn append_tile_part(
        output: &mut Vec<u8>,
        tile_index: u16,
        part_index: u8,
        total_parts: u8,
        payload: &[u8],
    ) {
        let psot = u32::try_from(14usize + payload.len()).expect("tile-part length");
        output.extend_from_slice(&[0xff, 0x90]);
        output.extend_from_slice(&10u16.to_be_bytes());
        output.extend_from_slice(&tile_index.to_be_bytes());
        output.extend_from_slice(&psot.to_be_bytes());
        output.push(part_index);
        output.push(total_parts);
        output.extend_from_slice(&[0xff, 0x93]);
        output.extend_from_slice(payload);
    }

    /// Like [`append_tile_part`] but injects `header_segments` (e.g. a QCD/QCC
    /// override) between the SOT and SOD markers, recomputing Psot.
    fn append_tile_part_with_header(
        output: &mut Vec<u8>,
        tile_index: u16,
        part_index: u8,
        total_parts: u8,
        header_segments: &[Vec<u8>],
        payload: &[u8],
    ) {
        let header_len: usize = header_segments.iter().map(Vec::len).sum();
        let psot = u32::try_from(14usize + header_len + payload.len()).expect("tile-part length");
        output.extend_from_slice(&[0xff, 0x90]);
        output.extend_from_slice(&10u16.to_be_bytes());
        output.extend_from_slice(&tile_index.to_be_bytes());
        output.extend_from_slice(&psot.to_be_bytes());
        output.push(part_index);
        output.push(total_parts);
        for segment in header_segments {
            output.extend_from_slice(segment);
        }
        output.extend_from_slice(&[0xff, 0x93]);
        output.extend_from_slice(payload);
    }

    /// Re-emit a single-tile native JP2 with `header_segments` placed in the
    /// tile-part header, preserving the main header, payload, and container.
    fn rebuild_with_tile_header_segments(bytes: &[u8], header_segments: &[Vec<u8>]) -> Vec<u8> {
        let (codestream_start, codestream_end) = top_level_box_range(bytes, b"jp2c");
        let codestream = &bytes[codestream_start..codestream_end];
        let parts = codestream::parse_codestream_view(codestream, usize::MAX)
            .expect("parse native codestream");
        assert_eq!(
            parts.tile_parts.len(),
            1,
            "native fixture has one tile-part"
        );
        let payload = parts.tile_parts[0].payload;

        let sot_start = codestream
            .windows(2)
            .position(|marker| marker == [0xff, 0x90])
            .expect("native SOT marker");

        let mut split_codestream = Vec::with_capacity(codestream.len() + 64);
        split_codestream.extend_from_slice(&codestream[..sot_start]);
        append_tile_part_with_header(&mut split_codestream, 0, 0, 1, header_segments, payload);
        split_codestream.extend_from_slice(&[0xff, 0xd9]);

        let mut output = Vec::with_capacity(bytes.len() + 64);
        output.extend_from_slice(&bytes[..codestream_start - 8]);
        let box_len = u32::try_from(split_codestream.len() + 8).expect("jp2c box length");
        output.extend_from_slice(&box_len.to_be_bytes());
        output.extend_from_slice(b"jp2c");
        output.extend_from_slice(&split_codestream);
        output.extend_from_slice(&bytes[codestream_end..]);
        output
    }

    /// A scalar-expounded QCD marker (0xff5c) with `step_count` steps all at
    /// `exponent` (mantissa 0), for injecting a tile-part quantization override.
    fn qcd_override_segment(step_count: usize, exponent: u16) -> Vec<u8> {
        let packed = exponent << 11;
        let mut body = vec![0x22u8]; // 1 guard bit, scalar-expounded
        for _ in 0..step_count {
            body.extend_from_slice(&packed.to_be_bytes());
        }
        let mut segment = vec![0xff, 0x5c];
        let len = u16::try_from(body.len() + 2).expect("qcd length");
        segment.extend_from_slice(&len.to_be_bytes());
        segment.extend_from_slice(&body);
        segment
    }

    #[test]
    fn tile_part_qcd_override_is_applied_end_to_end() {
        // Encode a single-tile 9/7 gray image, then re-emit the codestream with a
        // QCD override in the tile-part header. It must decode (this marker was
        // previously a hard reject) and produce different samples than the same
        // stream without the override — proving the tile QCD is parsed and
        // applied through the whole dequant pipeline, not silently ignored.
        let width = 64u32;
        let height = 64u32;
        let image = Image::from_gray_bytes(width, height, &gray_fixture(width, height))
            .expect("source image");
        let encoded = crate::encode(&image, &region_opts(75)).expect("encode 9/7 jp2");

        let meta = inspect_jp2(&encoded).expect("inspect encoded");
        assert_eq!(
            meta.codestream.cod.transform,
            WaveletTransform::Irreversible97
        );
        let step_count = 1 + usize::from(meta.codestream.cod.decomposition_levels) * 3;
        let base_exp = meta.codestream.qcd.steps[0].exponent;
        let new_exp = u16::from(if base_exp >= 3 {
            base_exp - 2
        } else {
            base_exp + 2
        });

        let base = rebuild_with_tile_header_segments(&encoded, &[]);
        let overridden = rebuild_with_tile_header_segments(
            &encoded,
            &[qcd_override_segment(step_count, new_exp)],
        );

        let base_px = decode_jp2(&base)
            .expect("decode without override")
            .components[0]
            .data
            .clone();
        let over_px = decode_jp2(&overridden)
            .expect("decode with tile QCD override")
            .components[0]
            .data
            .clone();

        assert_eq!(base_px.len(), over_px.len());
        assert_ne!(
            base_px, over_px,
            "tile-part QCD override must change the decoded samples"
        );
    }

    fn top_level_box_range(bytes: &[u8], box_type: &[u8; 4]) -> (usize, usize) {
        let mut start = 0usize;
        while start + 8 <= bytes.len() {
            let length = u32::from_be_bytes(bytes[start..start + 4].try_into().expect("LBox"));
            assert_ne!(length, 0, "test fixture uses bounded JP2 boxes");
            assert_ne!(length, 1, "test fixture uses 32-bit JP2 box lengths");
            let end = start
                .checked_add(length as usize)
                .expect("JP2 box length overflow");
            assert!(end <= bytes.len(), "JP2 box exceeds fixture length");
            if &bytes[start + 4..start + 8] == box_type {
                return (start + 8, end);
            }
            start = end;
        }
        panic!("missing top-level JP2 box {:?}", box_type);
    }

    fn gray_fixture(width: u32, height: u32) -> Vec<u8> {
        (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 7 + y * 11 + (x ^ y)) & 0xff) as u8))
            .collect()
    }

    fn rgb_fixture(width: u32, height: u32) -> Vec<u8> {
        (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    [
                        ((x * 5 + y * 3 + (x ^ y)) & 0xff) as u8,
                        ((x * 2 + y * 11) & 0xff) as u8,
                        ((x * 13 + y * 7 + y) & 0xff) as u8,
                    ]
                })
            })
            .collect()
    }

    fn region_opts(quality: u8) -> crate::EncodeOptions {
        crate::EncodeOptions {
            quality,
            format: crate::OutputFormat::Jp2,
            tile_policy: crate::TilePolicy::Single,
            ..Default::default()
        }
    }

    /// Decode `region` and assert it is byte-for-byte the crop of a full decode
    /// at the same resolution/format, and that Serial and Budgeted region
    /// decodes agree.
    fn assert_region_matches_full_crop(
        encoded: &[u8],
        resolution: DecodeResolution,
        output: DecodeOutputFormat,
        region: DecodeRegion,
    ) {
        let base = DecodeRequest {
            resolution,
            output,
            region: None,
            concurrency: DecodeConcurrency::Serial,
            ignore_container_palette: false,
            limits: DecodeLimits::default(),
        };
        let full = decode_jp2_request(encoded, &base).expect("full decode");
        let roi = decode_jp2_request(
            encoded,
            &DecodeRequest {
                region: Some(region),
                ..base.clone()
            },
        )
        .expect("region decode");
        let roi_budgeted = decode_jp2_request(
            encoded,
            &DecodeRequest {
                region: Some(region),
                concurrency: DecodeConcurrency::Budgeted(4),
                ..base.clone()
            },
        )
        .expect("budgeted region decode");

        let meta = inspect_jp2(encoded).expect("inspect");
        let reduce = select_reduce_levels(&meta.codestream, resolution).expect("reduce");
        let (_, crop) = project_region(&meta.codestream.siz, region, reduce).expect("project");
        let label = format!("{output:?} {resolution:?} region {region:?}");

        match (full, roi, roi_budgeted) {
            (DecodeResult::Native(full), DecodeResult::Native(roi), DecodeResult::Native(bud)) => {
                let cropped = crop_image(&full, crop).expect("crop full");
                assert_eq!(
                    (cropped.width, cropped.height),
                    (roi.width, roi.height),
                    "{label}"
                );
                for (c, r) in cropped.components.iter().zip(&roi.components) {
                    assert_eq!(c.data, r.data, "region native mismatch: {label}");
                }
                for (r, b) in roi.components.iter().zip(&bud.components) {
                    assert_eq!(r.data, b.data, "serial vs budgeted region: {label}");
                }
            }
            (DecodeResult::Raster(full), DecodeResult::Raster(roi), DecodeResult::Raster(bud)) => {
                let cropped = crop_raster(&full, crop).expect("crop full");
                assert_eq!(cropped, roi, "region packed mismatch: {label}");
                assert_eq!(roi, bud, "serial vs budgeted region: {label}");
            }
            _ => panic!("mismatched result kinds: {label}"),
        }
    }

    #[test]
    fn region_decode_matches_full_crop_gray_and_rgb() {
        let width = 200u32;
        let height = 168u32;
        // Corner, interior odd-offset, right edge, odd extent, and a small far
        // corner — the offsets/parities where inverse-DWT region math misaligns.
        let regions = [
            DecodeRegion {
                x: 0,
                y: 0,
                width: 40,
                height: 40,
            },
            DecodeRegion {
                x: 71,
                y: 53,
                width: 49,
                height: 33,
            },
            DecodeRegion {
                x: 138,
                y: 0,
                width: 62,
                height: 90,
            },
            DecodeRegion {
                x: 15,
                y: 137,
                width: 33,
                height: 31,
            },
            DecodeRegion {
                x: 191,
                y: 159,
                width: 9,
                height: 9,
            },
        ];
        // quality 100 -> reversible 5/3, quality 75 -> irreversible 9/7.
        for quality in [100u8, 75u8] {
            let gray = Image::from_gray_bytes(width, height, &gray_fixture(width, height))
                .expect("gray source");
            let gray_enc = crate::encode(&gray, &region_opts(quality)).expect("encode gray");
            let rgb =
                Image::from_rgb_bytes(width, height, &rgb_fixture(width, height)).expect("rgb");
            let rgb_enc = crate::encode(&rgb, &region_opts(quality)).expect("encode rgb");

            for resolution in [DecodeResolution::Full, DecodeResolution::ReduceLevels(1)] {
                for &region in &regions {
                    assert_region_matches_full_crop(
                        &gray_enc,
                        resolution,
                        DecodeOutputFormat::NativePlanarI32,
                        region,
                    );
                    assert_region_matches_full_crop(
                        &gray_enc,
                        resolution,
                        DecodeOutputFormat::Gray8,
                        region,
                    );
                    assert_region_matches_full_crop(
                        &rgb_enc,
                        resolution,
                        DecodeOutputFormat::NativePlanarI32,
                        region,
                    );
                    assert_region_matches_full_crop(
                        &rgb_enc,
                        resolution,
                        DecodeOutputFormat::Rgb8,
                        region,
                    );
                }
            }
        }
    }

    #[test]
    fn region_decode_matches_full_crop_multi_tile() {
        let width = 300u32;
        let height = 220u32;
        let gray = Image::from_gray_bytes(width, height, &gray_fixture(width, height))
            .expect("gray source");
        for quality in [100u8, 75u8] {
            let encoded = crate::encode(
                &gray,
                &crate::EncodeOptions {
                    quality,
                    format: crate::OutputFormat::Jp2,
                    tile_policy: crate::TilePolicy::Fixed {
                        width: 128,
                        height: 128,
                    },
                    ..Default::default()
                },
            )
            .expect("encode multi-tile");
            let regions = [
                DecodeRegion {
                    x: 10,
                    y: 12,
                    width: 50,
                    height: 44,
                },
                DecodeRegion {
                    x: 150,
                    y: 100,
                    width: 90,
                    height: 70,
                },
                DecodeRegion {
                    x: 260,
                    y: 190,
                    width: 40,
                    height: 30,
                },
            ];
            for resolution in [DecodeResolution::Full, DecodeResolution::ReduceLevels(1)] {
                for &region in &regions {
                    assert_region_matches_full_crop(
                        &encoded,
                        resolution,
                        DecodeOutputFormat::NativePlanarI32,
                        region,
                    );
                    assert_region_matches_full_crop(
                        &encoded,
                        resolution,
                        DecodeOutputFormat::Gray8,
                        region,
                    );
                }
            }
        }
    }

    #[test]
    fn multi_tile_packed_direct_matches_native_pack() {
        // Gray8 and Rgb8 exercise the multi-tile packed-direct stitch (1- and
        // 3-channel interleave, inverse RCT/ICT for RGB). Cmyk8 shares the same
        // channel-generic stitch but the encoder is CMYK-decode-only, so it
        // cannot be round-tripped here.
        let width = 300u32;
        let height = 220u32;
        let tile_policy = crate::TilePolicy::Fixed {
            width: 128,
            height: 128,
        };
        let gray = Image::from_gray_bytes(width, height, &gray_fixture(width, height)).unwrap();
        let rgb = Image::from_rgb_bytes(width, height, &rgb_fixture(width, height)).unwrap();

        let cases: [(&Image, DecodeOutputFormat); 2] = [
            (&gray, DecodeOutputFormat::Gray8),
            (&rgb, DecodeOutputFormat::Rgb8),
        ];
        for (image, format) in cases {
            let encoded = crate::encode(
                image,
                &crate::EncodeOptions {
                    quality: 75,
                    format: crate::OutputFormat::Jp2,
                    tile_policy,
                    ..Default::default()
                },
            )
            .expect("encode multi-tile");
            // Confirm the fixture is genuinely multi-tile.
            assert!(
                inspect_jp2(&encoded).unwrap().tile_part_count >= 4,
                "expected multi-tile fixture"
            );
            for resolution in [DecodeResolution::Full, DecodeResolution::ReduceLevels(1)] {
                let packed = decode_jp2_request(
                    &encoded,
                    &DecodeRequest {
                        resolution,
                        output: format,
                        region: None,
                        concurrency: DecodeConcurrency::Serial,
                        ignore_container_palette: false,
                        limits: DecodeLimits::default(),
                    },
                )
                .expect("packed multi-tile decode");
                let native = decode_jp2_request(
                    &encoded,
                    &DecodeRequest {
                        resolution,
                        output: DecodeOutputFormat::NativePlanarI32,
                        region: None,
                        concurrency: DecodeConcurrency::Serial,
                        ignore_container_palette: false,
                        limits: DecodeLimits::default(),
                    },
                )
                .expect("native multi-tile decode");
                let (DecodeResult::Raster(packed), DecodeResult::Native(native)) = (packed, native)
                else {
                    panic!("unexpected result kinds");
                };
                let expected = pack_image_8bit(&native, format).expect("pack native");
                assert_eq!(
                    packed, expected,
                    "{format:?} {resolution:?}: multi-tile packed-direct diverged from native+pack"
                );
            }
        }
    }

    #[test]
    fn region_decode_rejects_out_of_bounds() {
        let width = 96u32;
        let height = 64u32;
        let gray = Image::from_gray_bytes(width, height, &gray_fixture(width, height))
            .expect("gray source");
        let encoded = crate::encode(&gray, &region_opts(75)).expect("encode");
        let err = decode_jp2_request(
            &encoded,
            &DecodeRequest {
                region: Some(DecodeRegion {
                    x: 80,
                    y: 0,
                    width: 32,
                    height: 16,
                }),
                ..Default::default()
            },
        )
        .expect_err("region past right edge must fail");
        assert!(err.to_string().contains("outside"), "{err}");
    }

    fn tile_part_view(
        tile_index: u16,
        part_index: u8,
        total_parts: u8,
    ) -> codestream::TilePartView<'static> {
        codestream::TilePartView {
            header: crate::j2k::TilePartHeader {
                tile_index,
                part_index,
                total_parts,
            },
            header_segments: Vec::new(),
            payload: &[],
        }
    }

    fn archive_org_gray_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("2015.207614.Finnegans-Wake_0012.jp2")
    }

    fn archive_org_rgb_path(name: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("moreboysgirlsofh0000rhod_e0h1_orig_jp2")
            .join(name)
    }

    fn assert_decoded_components_are_8bit_full_size(image: &Image) {
        let pixel_count = image.width as usize * image.height as usize;
        for component in &image.components {
            assert_eq!(component.width, image.width);
            assert_eq!(component.height, image.height);
            assert_eq!(component.precision, 8);
            assert!(!component.signed);
            assert_eq!(component.dx, 1);
            assert_eq!(component.dy, 1);
            assert_eq!(component.data.len(), pixel_count);
            assert!(
                component
                    .data
                    .iter()
                    .all(|&sample| (0..=255).contains(&sample))
            );
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct RawCrop {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        channels: usize,
    }

    fn imagemagick_available() -> bool {
        std::process::Command::new("magick")
            .arg("-version")
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false)
    }

    fn imagemagick_raw_crop(path: &std::path::Path, crop: RawCrop) -> Vec<u8> {
        let raw_path = std::env::temp_dir().join(format!(
            "jp2lam_ref_{}_{}_{}_{}.raw",
            std::process::id(),
            crop.x,
            crop.y,
            crop.channels
        ));
        let format = if crop.channels == 1 { "gray" } else { "rgb" };
        let output_arg = format!("{}:{}", format, raw_path.display());
        let status = std::process::Command::new("magick")
            .arg(path)
            .arg("-crop")
            .arg(format!(
                "{}x{}+{}+{}",
                crop.width, crop.height, crop.x, crop.y
            ))
            .arg("+repage")
            .arg("-depth")
            .arg("8")
            .arg(output_arg)
            .status()
            .expect("run ImageMagick");
        assert!(
            status.success(),
            "ImageMagick failed for {}",
            path.display()
        );
        let bytes = std::fs::read(&raw_path).expect("read ImageMagick raw crop");
        let _ = std::fs::remove_file(raw_path);
        assert_eq!(
            bytes.len(),
            crop.width as usize * crop.height as usize * crop.channels
        );
        bytes
    }

    fn assert_crop_close_to_reference(
        image: &Image,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        reference: &[u8],
        channels: usize,
        max_abs_allowed: i32,
        mean_abs_allowed: f64,
    ) {
        assert_eq!(image.components.len(), channels);
        let mut max_abs = 0i32;
        let mut total_abs = 0u64;
        let mut count = 0u64;
        for yy in 0..height {
            for xx in 0..width {
                let src_idx = ((y + yy) * image.width + (x + xx)) as usize;
                let ref_idx = ((yy * width + xx) as usize) * channels;
                for channel in 0..channels {
                    let actual = image.components[channel].data[src_idx];
                    let expected = i32::from(reference[ref_idx + channel]);
                    let delta = (actual - expected).abs();
                    max_abs = max_abs.max(delta);
                    total_abs += delta as u64;
                    count += 1;
                }
            }
        }
        let mean_abs = total_abs as f64 / count as f64;
        assert!(
            max_abs <= max_abs_allowed,
            "max abs diff {max_abs} exceeded {max_abs_allowed}"
        );
        assert!(
            mean_abs <= mean_abs_allowed,
            "mean abs diff {mean_abs:.4} exceeded {mean_abs_allowed:.4}"
        );
    }
}
