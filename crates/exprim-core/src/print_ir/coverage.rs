//! Device-independent monochrome strip coverage emitter.
//!
//! This module turns a paired [`PrintPageCapture`] into an immutable, thread-safe
//! ([`Send`] + [`Sync`]) [`PageCoveragePlan`] that emits analytic monochrome
//! geometric coverage runs and authored-space decoded image rows over arbitrary
//! horizontal device strips.
//!
//! Downstream prepress renderers (such as `print-pdf`'s N-channel plate
//! compositor) own color conversion, ink channel assignment, overprint/OPM
//! rules, and transparency blending, while `exprim` owns PDF geometry
//! flattening, anisotropic stroke expansion, glyph outline lowering, clip
//! masking, and pure-Rust image codec decoding.
//!
//! # Determinism
//!
//! Every emitted scanline `y` is bit-for-bit identical regardless of strip
//! boundaries or caller thread count:
//! - [`PageCoveragePlan`] holds immutable lowered geometry and contains no
//!   mutable shared state.
//! - [`PageCoveragePlan::emit_strip`] keeps all rasterization and clip-mask
//!   scratch on the calling thread and never spawns background threads that
//!   could reorder events.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use crate::CancellationToken;
use crate::color::{ColorSpaceDesc, ColorSpaceFamily};
use crate::content::semantic::{SemFont, SemImage, SemanticOp, SemanticPage, TextElement, TextRun};
use crate::document::{DocumentSnapshot, PageIndex, ParseContext};
use crate::font::FontProgram;
use crate::geom::{Matrix, Point, Rect};
use crate::image::{
    CcittCodec, CcittParams, DecodeLimits, DecodeParameters, DecodedFormat, DecodedImage,
    ImageCodec, ImageDescriptor, Jbig2Codec, JpegCodec, JpxCodec, StreamFilter,
};
use crate::page_ir::{
    BlendMode, CodecParms, DeviceRect, DeviceSize, FillRule as IrFillRule, FontId as IrFontId,
    GlyphRun, ImageCodecKind, ImageColorSpace, ImageMask, ImageSMask, LineCap, LineJoin, MaskKind,
    StrokeStyle, TransferLut,
};
use crate::print_ir::{
    ColorSpaceDeclaration, PrintGroupId, PrintOperationRef, PrintPageCapture, RetainedPagePrint,
};
pub use crate::render_cpu::prepared::SharedFontProgramCache;
use crate::render_cpu::prepared::{
    ClipKind, GlyphSynthesis, PreparedClip, append_glyph_outlines_into, append_stroke_outline_into,
    build_glyph_stroke_path, device_bounds, device_bounds_sane, flatten_into, intersect,
    is_integer_rect, resolve_font_program_bytes, sanity_extent,
};
use crate::render_cpu::raster::{CovRun, CovRunU16, FillRule as KernelFillRule, RasterKernel};

/// Default maximum device pixels (`width * height`) accepted by [`CoverageLimits`].
const DEFAULT_MAX_PAGE_PIXELS: u64 = 64_000_000;
/// Default live byte ceiling for strip-local clip masks (64 MiB).
const DEFAULT_CLIP_MASK_BUDGET_BYTES: usize = 64 << 20;
/// Default byte ceiling for lowered geometry and kept images (256 MiB). An A4
/// page scanned at 600 dpi keeps 104 MB in RGB and 139 MB in CMYK.
const DEFAULT_SCRATCH_BUDGET_BYTES: usize = 256 << 20;
/// Default maximum source pixels decoded by image codecs on one page.
const DEFAULT_MAX_CODEC_PIXELS: u64 = 64_000_000;
/// Codec working memory allowed for each byte of scratch budget left. A
/// decoder holds several bytes per sample while it runs and keeps one, so a
/// budget sized for the pixels alone refuses images whose pixels fit.
const CODEC_WORKING_BYTES_PER_SCRATCH_BYTE: u64 = 20;

/// Output quantization depth for analytic coverage spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoveragePrecision {
    /// 8-bit coverage (`0..=255`), matching `render_cpu` display coverage.
    U8,
    /// 16-bit coverage (`0..=65535`), native to `PlateStrip` compositing.
    U16,
}

impl CoveragePrecision {
    /// Full-coverage sentinel value for this precision (`255` for `U8`, `65535` for `U16`).
    pub const fn max_value(self) -> u16 {
        match self {
            Self::U8 => 255,
            Self::U16 => 65_535,
        }
    }
}

/// Resource ceilings for strip coverage preparation and emission.
#[derive(Debug, Clone)]
pub struct CoverageLimits {
    /// Maximum device `width * height` in pixels.
    pub max_page_pixels: u64,
    /// Byte ceiling for live clip masks during strip emission.
    pub clip_mask_budget_bytes: usize,
    /// Byte ceiling for lowered geometry and the decoded images a plan keeps.
    /// An image drawn repeatedly is decoded and counted once. While it runs, a
    /// codec may hold up to 20 times the budget still free, and never more
    /// than the codecs' own default ceiling.
    pub scratch_budget_bytes: usize,
    /// Maximum source pixels decoded by image codecs in one page, in 8-bit
    /// pixels: eight bilevel pixels count as one.
    pub max_codec_pixels: u64,
    /// Optional cooperative cancellation token.
    pub cancellation: Option<CancellationToken>,
}

impl Default for CoverageLimits {
    fn default() -> Self {
        Self {
            max_page_pixels: DEFAULT_MAX_PAGE_PIXELS,
            clip_mask_budget_bytes: DEFAULT_CLIP_MASK_BUDGET_BYTES,
            scratch_budget_bytes: DEFAULT_SCRATCH_BUDGET_BYTES,
            max_codec_pixels: DEFAULT_MAX_CODEC_PIXELS,
            cancellation: None,
        }
    }
}

impl CoverageLimits {
    fn is_cancelled(&self) -> bool {
        self.cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
    }

    fn cancel_probe(&self) -> Option<Arc<dyn Fn() -> bool + Send + Sync>> {
        self.cancellation.clone().map(|token| {
            Arc::new(move || token.is_cancelled()) as Arc<dyn Fn() -> bool + Send + Sync>
        })
    }
}

/// Failure while preparing or emitting a [`PageCoveragePlan`].
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum CoverageError {
    /// Invalid resolution, page box, rotation, or strip row range.
    #[error("invalid coverage parameters: {0}")]
    Invalid(&'static str),
    /// A configured pixel or byte ceiling was exceeded.
    #[error("coverage limit exceeded: {0}")]
    Limit(&'static str),
    /// Preparation or emission stopped because the cancellation token fired.
    #[error("coverage operation cancelled")]
    Cancelled,
    /// A pure-Rust image codec failed to decode an image or mask stream.
    #[error("image decode failed: {0}")]
    ImageDecode(String),
    /// The paired semantic page and retained print capture were inconsistent.
    #[error("inconsistent print capture: {0}")]
    InconsistentCapture(&'static str),
}

/// Error returned by [`PageCoveragePlan::emit_strip`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CoverageEmitError<E> {
    /// Coverage engine failure (invalid strip, limit, cancellation, decode).
    #[error(transparent)]
    Coverage(#[from] CoverageError),
    /// Error returned by the caller's event sink.
    #[error(transparent)]
    Sink(E),
}

/// Page-to-device coordinate mapping derived from CropBox, `/UserUnit`,
/// `/Rotate`, and target DPI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverageGrid {
    /// Output raster width in pixels.
    pub width: u32,
    /// Output raster height in pixels.
    pub height: u32,
    /// Mapping from PDF page user space (matching [`SemanticPage`], before
    /// `/UserUnit` scaling) to top-left rotated device pixels.
    pub user_to_device: Matrix,
}

/// One horizontal run of analytic coverage on a single device scanline `y`.
///
/// Coverage values lie in `0..=precision.max_value()` (`0..=255` for
/// [`CoveragePrecision::U8`], `0..=65535` for [`CoveragePrecision::U16`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageRun<'a> {
    /// Constant non-zero coverage across half-open device columns `[x0, x1)`.
    Solid {
        /// First covered device column (inclusive).
        x0: u32,
        /// End device column (exclusive).
        x1: u32,
        /// Constant coverage value across `[x0, x1)`.
        coverage: u16,
    },
    /// Per-pixel coverage values starting at `x0` (`x1 = x0 + samples.len()`).
    Samples {
        /// First device column of `samples`.
        x0: u32,
        /// Per-pixel coverage slice.
        samples: &'a [u16],
    },
}

/// One scanline slice of a draw's clipped geometric coverage.
#[derive(Debug, Clone, Copy)]
pub struct CoverageRow<'a> {
    /// Absolute device row index inside the requested strip `rows`.
    pub y: u32,
    /// Contiguous non-zero runs in strictly increasing column order.
    pub runs: &'a [CoverageRun<'a>],
}

/// Authored-space decoded image row mapped to a device scanline `y`.
///
/// Component values are emitted post-`/Decode` and strictly pre-color-conversion:
/// - Continuous color spaces (`DeviceGray`, `DeviceRGB`, `DeviceCMYK`,
///   `Separation`, `DeviceN`, `CalGray`, `CalRGB`, `ICCBased`): normalized to
///   `0..=65535` (`[0.0, 1.0]` clamped).
/// - `Indexed`: raw post-`/Decode` palette index (`0..=255`) stored directly as
///   `u16` so downstream callers can look up the authored base palette without
///   rounding loss.
/// - `Lab`: `L*` mapped from `[0, 100]` and `a*`/`b*` mapped from `[-128, 127]`
///   into `0..=65535`.
#[derive(Debug, Clone, Copy)]
pub struct ImageRowSlice<'a> {
    /// Absolute device row index inside the requested strip.
    pub y: u32,
    /// First covered device column.
    pub x0: u32,
    /// Number of device pixels in this span.
    pub len: u32,
    /// Number of authored color components per pixel (1=Gray/Sep/Indexed,
    /// 3=RGB/Lab, 4=CMYK, N=DeviceN).
    pub components_per_pixel: u8,
    /// Interleaved authored source components (`len * components_per_pixel`).
    pub components: &'a [u16],
    /// Combined per-pixel geometric clip * image `/Mask` * `/SMask` coverage
    /// (`len`), quantized to `0..=precision.max_value()`.
    pub coverage: &'a [u16],
}

/// Strip-local soft-mask coverage plane active on subsequent draws.
#[derive(Debug, Clone, Copy)]
pub struct SoftMaskStripRef<'a> {
    /// Bounding device rectangle `[x0, y0, x1, y1]` (half-open) covered by `samples`.
    pub bounds_px: [u32; 4],
    /// Coverage value for pixels outside `bounds_px`, quantized to the plan's precision.
    pub outside: u16,
    /// Row-major coverage values for `bounds_px` (`(x1 - x0) * (y1 - y0)`),
    /// quantized to the plan's precision.
    pub samples: &'a [u16],
}

/// Which sub-paint of a [`PrintOperationRef`] a coverage stream belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CoverageRole {
    /// Path fill (`f`, `f*`, or fill half of `B`/`B*`/`b`/`b*`).
    Fill,
    /// Path stroke (`S`, `s`, or stroke half of `B`/`B*`/`b`/`b*`).
    Stroke,
    /// Text glyph fill (`Tr` 0, 2, 4, or 6).
    TextFill,
    /// Text glyph stroke (`Tr` 1, 2, 5, or 6).
    TextStroke,
    /// Sampled image XObject or inline image.
    Image,
    /// 1-bit `/ImageMask true` stencil painted with the active fill paint.
    ImageMaskStencil,
    /// Standalone shading (`sh`).
    Shading,
    /// Tiling pattern cell draw keyed by the cell's local operation reference.
    TilingCell {
        /// Cell-scoped operation reference (`pattern_index().is_some()`).
        pattern_op: PrintOperationRef,
    },
}

/// Painter-order coverage, image, group, and soft-mask events emitted per strip.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CoverageEvent<'a> {
    /// Begin a draw operation's geometry; subsequent row events belong to it.
    BeginDraw {
        /// Stable operation reference matching [`crate::print_ir::PrintDraw::operation`].
        operation: PrintOperationRef,
        /// Sub-paint role within the operation.
        role: CoverageRole,
        /// Graphics-state constant alpha quantized to `0..=65535`.
        alpha: u16,
        /// Active PDF blend mode.
        blend_mode: BlendMode,
    },
    /// Emit one clipped analytic coverage scanline for the active draw.
    CoverageRow(CoverageRow<'a>),
    /// Emit one authored-component image scanline for an [`CoverageRole::Image`] draw.
    ImageRow(ImageRowSlice<'a>),
    /// End the active draw operation.
    EndDraw {
        /// Operation reference matching the paired [`Self::BeginDraw`].
        operation: PrintOperationRef,
    },
    /// Begin a transparency group (ISO 32000-1 §11.4).
    BeginGroup {
        /// Group handle into [`RetainedPagePrint::group`].
        group_id: PrintGroupId,
        /// Conservative group device bounds `[x0, y0, x1, y1]`.
        bounds_px: [u32; 4],
        /// Whether the group is isolated from its backdrop (`/I`).
        isolated: bool,
        /// Whether children knock out earlier siblings (`/K`).
        knockout: bool,
        /// Group composite constant alpha quantized to `0..=65535`.
        alpha: u16,
        /// Group composite blend mode.
        blend_mode: BlendMode,
    },
    /// End the innermost transparency group and composite into its parent.
    EndGroup {
        /// Group handle matching the paired [`Self::BeginGroup`].
        group_id: PrintGroupId,
    },
    /// Push, replace, or clear the active soft-mask coverage plane.
    SetSoftMask {
        /// Active strip-scoped soft mask, or `None` when cleared.
        mask: Option<SoftMaskStripRef<'a>>,
    },
}

// ---------------------------------------------------------------------------
// Internal immutable plan representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct PlannedPathDraw {
    operation: PrintOperationRef,
    role: CoverageRole,
    alpha: u16,
    blend_mode: BlendMode,
    subpath_range: (u32, u32),
    rule: KernelFillRule,
    bounds: DeviceRect,
    clip: Option<u32>,
    clip_has_mask: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthoredEncoding {
    Normalized,
    Indexed,
    Lab,
}

#[derive(Debug, Clone)]
struct DecodedMaskPlane {
    width: u32,
    height: u32,
    bpc: u8,
    decode: Option<Arc<[[f32; 2]]>>,
    samples: Arc<[u8]>,
    inverted: bool,
}

#[derive(Debug, Clone)]
enum PlannedImageOpacity {
    SoftMask(DecodedMaskPlane),
    StencilMask(DecodedMaskPlane),
    ColorKey(Arc<[[u32; 2]]>),
    InDataAlpha {
        width: u32,
        height: u32,
        samples: Arc<[u8]>,
    },
}

#[derive(Debug, Clone)]
struct PlannedImageDraw {
    operation: PrintOperationRef,
    alpha: u16,
    blend_mode: BlendMode,
    bounds: DeviceRect,
    clip: Option<u32>,
    clip_has_mask: bool,
    device_to_image: Matrix,
    width: u32,
    height: u32,
    bpc: u8,
    components_per_pixel: u8,
    encoding: AuthoredEncoding,
    interpolate: bool,
    is_stencil: bool,
    decode: Option<Arc<[[f32; 2]]>>,
    samples: Arc<[u8]>,
    opacity: Option<PlannedImageOpacity>,
}

#[derive(Debug, Clone)]
struct PlannedSoftMask {
    kind: MaskKind,
    transfer: Option<TransferLut>,
    draws: Vec<PlannedPathDraw>,
    bounds: DeviceRect,
}

#[derive(Debug, Clone)]
enum PlannedOp {
    Path(PlannedPathDraw),
    Image(Box<PlannedImageDraw>),
    BeginGroup {
        group_id: PrintGroupId,
        bounds: DeviceRect,
        isolated: bool,
        knockout: bool,
        alpha: u16,
        blend_mode: BlendMode,
        end_index: usize,
    },
    EndGroup {
        group_id: PrintGroupId,
    },
    SetSoftMask(Option<usize>),
    Noop,
}

/// Prepared, immutable, thread-safe (`Send + Sync`) page coverage plan.
///
/// Allocates no output raster; callers stream deterministic horizontal strips
/// on demand through [`PageCoveragePlan::emit_strip`].
#[derive(Debug)]
pub struct PageCoveragePlan {
    grid: CoverageGrid,
    precision: CoveragePrecision,
    points: Arc<[[f32; 2]]>,
    subpaths: Arc<[(usize, usize)]>,
    clips: Arc<[PreparedClip]>,
    ops: Arc<[PlannedOp]>,
    soft_masks: Arc<[PlannedSoftMask]>,
}

const fn _assert_send_sync<T: Send + Sync>() {}
const _: () = _assert_send_sync::<PageCoveragePlan>();

impl PageCoveragePlan {
    /// Prepare a page coverage plan from an already-captured [`PrintPageCapture`].
    pub fn prepare(
        document: &DocumentSnapshot,
        page: PageIndex,
        capture: &PrintPageCapture,
        dpi: f64,
        precision: CoveragePrecision,
        limits: &CoverageLimits,
        ctx: &mut ParseContext,
    ) -> Result<Self, CoverageError> {
        Self::prepare_with_font_cache(document, page, capture, dpi, precision, limits, None, ctx)
    }

    /// Prepare a page coverage plan while sharing a document-scoped
    /// [`SharedFontProgramCache`] across pages.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_font_cache(
        document: &DocumentSnapshot,
        page: PageIndex,
        capture: &PrintPageCapture,
        dpi: f64,
        precision: CoveragePrecision,
        limits: &CoverageLimits,
        font_cache: Option<&SharedFontProgramCache>,
        ctx: &mut ParseContext,
    ) -> Result<Self, CoverageError> {
        Self::prepare_with_caches(
            document,
            page,
            capture,
            dpi,
            precision,
            limits,
            font_cache,
            None,
            ctx,
        )
    }

    /// Prepare a page coverage plan while sharing document-scoped font and
    /// JBIG2-globals caches across pages.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_caches(
        document: &DocumentSnapshot,
        _page: PageIndex,
        capture: &PrintPageCapture,
        dpi: f64,
        precision: CoveragePrecision,
        limits: &CoverageLimits,
        font_cache: Option<&SharedFontProgramCache>,
        jbig2_codec: Option<&Jbig2Codec>,
        ctx: &mut ParseContext,
    ) -> Result<Self, CoverageError> {
        if limits.is_cancelled() {
            return Err(CoverageError::Cancelled);
        }
        let grid = build_coverage_grid(capture, dpi, limits)?;
        let mut builder = PlanBuilder::new(
            document,
            capture,
            grid,
            precision,
            limits,
            font_cache,
            jbig2_codec,
        );
        builder.lower_page(ctx)?;
        Ok(builder.finish())
    }

    /// Output pixel grid and user-to-device matrix for this plan.
    pub fn grid(&self) -> CoverageGrid {
        self.grid
    }

    /// Quantization precision configured when this plan was prepared.
    pub fn precision(&self) -> CoveragePrecision {
        self.precision
    }

    /// Emit deterministic painter-order coverage events for device rows `rows`.
    ///
    /// Every row emitted is byte-identical regardless of strip boundaries or
    /// caller thread count.
    pub fn emit_strip<E>(
        &self,
        rows: Range<u32>,
        limits: &CoverageLimits,
        sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
    ) -> Result<(), CoverageEmitError<E>> {
        if rows.start > rows.end || rows.end > self.grid.height {
            return Err(CoverageError::Invalid("strip row range out of page bounds").into());
        }
        if limits.is_cancelled() {
            return Err(CoverageError::Cancelled.into());
        }
        if rows.is_empty() || self.grid.width == 0 {
            return Ok(());
        }
        let mut emitter = StripEmitter::new(self, rows, limits);
        emitter.run(sink)
    }
}

// ---------------------------------------------------------------------------
// Grid & coordinate helpers
// ---------------------------------------------------------------------------

fn build_coverage_grid(
    capture: &PrintPageCapture,
    dpi: f64,
    limits: &CoverageLimits,
) -> Result<CoverageGrid, CoverageError> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(CoverageError::Invalid("dpi must be positive and finite"));
    }
    let user_unit = capture.retained.metadata.user_unit;
    if !user_unit.is_finite() || user_unit <= 0.0 {
        return Err(CoverageError::Invalid(
            "user_unit must be positive and finite",
        ));
    }
    let crop = capture.semantic.bounds.crop.normalized();
    if !(crop.x0.is_finite() && crop.y0.is_finite() && crop.x1.is_finite() && crop.y1.is_finite())
        || crop.x1 <= crop.x0
        || crop.y1 <= crop.y0
    {
        return Err(CoverageError::Invalid("invalid page CropBox"));
    }
    let rotate = capture.semantic.bounds.rotate % 360;
    if !matches!(rotate, 0 | 90 | 180 | 270) {
        return Err(CoverageError::Invalid(
            "page rotation must be a quarter turn",
        ));
    }
    let scale = user_unit * dpi / 72.0;
    let (disp_w, disp_h) = if rotate.is_multiple_of(180) {
        (crop.width(), crop.height())
    } else {
        (crop.height(), crop.width())
    };
    let width = ceil_dimension(disp_w * scale)?;
    let height = ceil_dimension(disp_h * scale)?;
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(CoverageError::Limit("page pixel count overflow"))?;
    if pixels > limits.max_page_pixels {
        return Err(CoverageError::Limit("page exceeds max_page_pixels"));
    }
    let user_to_device = grid_matrix(crop, rotate, scale);
    Ok(CoverageGrid {
        width,
        height,
        user_to_device,
    })
}

fn ceil_dimension(value: f64) -> Result<u32, CoverageError> {
    let ceiled = value.ceil();
    if !(ceiled.is_finite() && ceiled >= 1.0 && ceiled <= f64::from(u32::MAX)) {
        return Err(CoverageError::Invalid("invalid raster dimension"));
    }
    Ok(ceiled as u32)
}

fn grid_matrix(crop: Rect, rotate: u16, scale: f64) -> Matrix {
    match rotate {
        90 => Matrix {
            a: 0.0,
            b: scale,
            c: scale,
            d: 0.0,
            e: -crop.y0 * scale,
            f: -crop.x0 * scale,
        },
        180 => Matrix {
            a: -scale,
            b: 0.0,
            c: 0.0,
            d: scale,
            e: crop.x1 * scale,
            f: -crop.y0 * scale,
        },
        270 => Matrix {
            a: 0.0,
            b: -scale,
            c: -scale,
            d: 0.0,
            e: crop.y1 * scale,
            f: crop.x1 * scale,
        },
        _ => Matrix {
            a: scale,
            b: 0.0,
            c: 0.0,
            d: -scale,
            e: -crop.x0 * scale,
            f: crop.y1 * scale,
        },
    }
}

fn quantize_alpha_u16(alpha: f32) -> u16 {
    if !alpha.is_finite() {
        return 65_535;
    }
    (f64::from(alpha.clamp(0.0, 1.0)) * 65_535.0).round() as u16
}

fn kernel_rule(rule: IrFillRule) -> KernelFillRule {
    match rule {
        IrFillRule::NonZero => KernelFillRule::NonZero,
        IrFillRule::EvenOdd => KernelFillRule::EvenOdd,
    }
}

#[inline(always)]
fn mul_u16(a: u16, b: u16) -> u16 {
    ((u64::from(a) * u64::from(b) + 32_767) / 65_535) as u16
}

#[inline(always)]
fn mul_u8(a: u16, b: u16) -> u16 {
    let t = a * b + 128;
    (t + (t >> 8)) >> 8
}

#[inline(always)]
fn mul_precision(a: u16, b: u16, precision: CoveragePrecision) -> u16 {
    match precision {
        CoveragePrecision::U8 => mul_u8(a, b),
        CoveragePrecision::U16 => mul_u16(a, b),
    }
}

fn rect_to_device(rect: Rect, transform: Matrix, size: DeviceSize) -> DeviceRect {
    let transformed = transform.transform_rect(rect.normalized());
    let x0 = transformed.x0.floor().clamp(0.0, f64::from(size.width)) as i32;
    let y0 = transformed.y0.floor().clamp(0.0, f64::from(size.height)) as i32;
    let x1 = transformed.x1.ceil().clamp(0.0, f64::from(size.width)) as i32;
    let y1 = transformed.y1.ceil().clamp(0.0, f64::from(size.height)) as i32;
    DeviceRect {
        x: x0,
        y: y0,
        width: (x1 - x0).max(0) as u32,
        height: (y1 - y0).max(0) as u32,
    }
}

fn device_rect_to_px(rect: DeviceRect) -> [u32; 4] {
    let x0 = rect.x.max(0) as u32;
    let y0 = rect.y.max(0) as u32;
    [
        x0,
        y0,
        x0.saturating_add(rect.width),
        y0.saturating_add(rect.height),
    ]
}

fn rect_to_subpath(
    rect: DeviceRect,
    points: &mut Vec<[f32; 2]>,
    subpaths: &mut Vec<(usize, usize)>,
) -> (u32, u32) {
    let range_start = subpaths.len() as u32;
    let pt_start = points.len();
    let x0 = rect.x as f32;
    let y0 = rect.y as f32;
    let x1 = (rect.x + rect.width as i32) as f32;
    let y1 = (rect.y + rect.height as i32) as f32;
    points.push([x0, y0]);
    points.push([x1, y0]);
    points.push([x1, y1]);
    points.push([x0, y1]);
    subpaths.push((pt_start, points.len()));
    (range_start, subpaths.len() as u32)
}

// ---------------------------------------------------------------------------
// Plan builder (immutable lowering during PageCoveragePlan::prepare)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct PlanGs {
    ctm: Matrix,
    fill_alpha: f32,
    stroke_alpha: f32,
    blend: BlendMode,
    line_width: f64,
    line_cap: LineCap,
    line_join: LineJoin,
    miter_limit: f64,
    dash_pattern: Vec<f64>,
    dash_phase: f64,
    clip_depth: usize,
    soft_mask: Option<usize>,
}

impl Default for PlanGs {
    fn default() -> Self {
        Self {
            ctm: Matrix::IDENTITY,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            blend: BlendMode::Normal,
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
            dash_pattern: Vec::new(),
            dash_phase: 0.0,
            clip_depth: 0,
            soft_mask: None,
        }
    }
}

impl PlanGs {
    fn stroke_style(&self) -> StrokeStyle {
        StrokeStyle {
            width: self.line_width,
            cap: self.line_cap,
            join: self.line_join,
            miter_limit: self.miter_limit,
            dash_pattern: Arc::from(self.dash_pattern.as_slice()),
            dash_phase: self.dash_phase,
        }
    }
}

struct OpenGroup {
    begin_op_index: usize,
    group_id: Option<PrintGroupId>,
    has_draws: bool,
}

struct OpenSoftMask {
    kind: MaskKind,
    transfer: Option<TransferLut>,
    draws: Vec<PlannedPathDraw>,
}

struct PlanBuilder<'a> {
    document: &'a DocumentSnapshot,
    semantic: &'a SemanticPage,
    retained: &'a RetainedPagePrint,
    grid: CoverageGrid,
    size: DeviceSize,
    sanity: f32,
    precision: CoveragePrecision,
    limits: &'a CoverageLimits,
    font_cache: Option<&'a SharedFontProgramCache>,
    local_fonts: HashMap<u32, Option<FontProgram>>,
    draw_by_op: HashMap<usize, usize>,

    points: Vec<[f32; 2]>,
    subpaths: Vec<(usize, usize)>,
    clips: Vec<PreparedClip>,
    ops: Vec<PlannedOp>,
    soft_masks: Vec<PlannedSoftMask>,

    gs: PlanGs,
    gs_stack: Vec<PlanGs>,
    clip_stack: Vec<u32>,
    group_stack: Vec<OpenGroup>,
    soft_mask_stack: Vec<OpenSoftMask>,
    scratch_bytes: usize,
    codec_pixels: u64,
    /// Codec-encoded images already decoded for this page.
    decoded_images: HashMap<CodecImageKey, DecodedSemImage>,
    /// Shared document-scoped JBIG2 codec when provided, else one per page, so
    /// images reuse decoded `/JBIG2Globals` across a document's plates.
    jbig2: Jbig2Source<'a>,
    jpx: JpxCodec,
}

enum Jbig2Source<'a> {
    Shared(&'a Jbig2Codec),
    Owned(Jbig2Codec),
}

impl Jbig2Source<'_> {
    fn codec(&self) -> &Jbig2Codec {
        match self {
            Self::Shared(codec) => codec,
            Self::Owned(codec) => codec,
        }
    }
}

/// A codec-encoded image or mask, as its dictionary describes it.
struct CodecImage<'a> {
    kind: ImageCodecKind,
    data: &'a [u8],
    width: u32,
    height: u32,
    bits_per_component: u8,
    is_mask: bool,
    want_alpha: bool,
    components: u8,
    space: Option<&'a ImageColorSpace>,
    parms: Option<&'a CodecParms>,
}

/// Identity of one decode. The semantic page owns every payload for as long
/// as the builder lives, so an address and length name the stream; the rest is
/// what a second dictionary over the same stream could change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CodecImageKey {
    data: (usize, usize),
    globals: Option<(usize, usize)>,
    size: (u32, u32),
    bits_per_component: u8,
    is_mask: bool,
    want_alpha: bool,
    components: u8,
    space: Option<ColorSpaceFamily>,
}

impl CodecImage<'_> {
    fn key(&self) -> CodecImageKey {
        let address = |bytes: &[u8]| (bytes.as_ptr() as usize, bytes.len());
        CodecImageKey {
            data: address(self.data),
            globals: self
                .parms
                .and_then(|parms| parms.jbig2_globals.as_deref())
                .map(address),
            size: (self.width, self.height),
            bits_per_component: self.bits_per_component,
            is_mask: self.is_mask,
            want_alpha: self.want_alpha,
            components: self.components,
            space: self.space.map(image_space_family),
        }
    }
}

#[derive(Clone)]
struct DecodedSemImage {
    width: u32,
    height: u32,
    bpc: u8,
    samples: Arc<[u8]>,
    in_data_alpha: Option<Arc<[u8]>>,
    decoded_components: Option<u8>,
    /// The codec shrank the image to stay within its limits.
    reduced: bool,
}

impl DecodedSemImage {
    /// Refuse a raster the codec shrank below the size it is drawn at. Plates
    /// would come out soft with nothing to show for it.
    fn check_detail(&self, drawn: (f64, f64)) -> Result<(), CoverageError> {
        if self.reduced && (f64::from(self.width) < drawn.0 || f64::from(self.height) < drawn.1) {
            return Err(CoverageError::Limit(
                "image does not fit the codec limits at the plate resolution",
            ));
        }
        Ok(())
    }
}

/// Device pixels the unit image square spans along its two axes.
fn drawn_size(image_to_device: Matrix) -> (f64, f64) {
    (
        image_to_device.a.hypot(image_to_device.b),
        image_to_device.c.hypot(image_to_device.d),
    )
}

struct UnpackedCodecImage {
    bpc: u8,
    samples: Arc<[u8]>,
    alpha: Option<Arc<[u8]>>,
    components: u8,
}

struct SplitAlphaPlanes {
    color: Arc<[u8]>,
    alpha: Arc<[u8]>,
}

impl<'a> PlanBuilder<'a> {
    fn new(
        document: &'a DocumentSnapshot,
        capture: &'a PrintPageCapture,
        grid: CoverageGrid,
        precision: CoveragePrecision,
        limits: &'a CoverageLimits,
        font_cache: Option<&'a SharedFontProgramCache>,
        jbig2_codec: Option<&'a Jbig2Codec>,
    ) -> Self {
        let size = DeviceSize {
            width: grid.width,
            height: grid.height,
        };
        let sanity = sanity_extent(capture.semantic.bounds.crop, grid.user_to_device, size);
        let mut draw_by_op = HashMap::with_capacity(capture.retained.draws().len());
        for (draw_idx, draw) in capture.retained.draws().iter().enumerate() {
            if let Some(op_idx) = draw.operation().page_index() {
                draw_by_op.entry(op_idx).or_insert(draw_idx);
            }
        }
        Self {
            document,
            semantic: &capture.semantic,
            retained: &capture.retained,
            grid,
            size,
            sanity,
            precision,
            limits,
            font_cache,
            local_fonts: HashMap::new(),
            draw_by_op,
            points: Vec::new(),
            subpaths: Vec::new(),
            clips: Vec::new(),
            ops: Vec::new(),
            soft_masks: Vec::new(),
            gs: PlanGs::default(),
            gs_stack: Vec::new(),
            clip_stack: Vec::new(),
            group_stack: Vec::new(),
            soft_mask_stack: Vec::new(),
            scratch_bytes: 0,
            codec_pixels: 0,
            decoded_images: HashMap::new(),
            jbig2: match jbig2_codec {
                Some(codec) => Jbig2Source::Shared(codec),
                None => Jbig2Source::Owned(Jbig2Codec::new()),
            },
            jpx: JpxCodec::new(),
        }
    }

    fn finish(self) -> PageCoveragePlan {
        PageCoveragePlan {
            grid: self.grid,
            precision: self.precision,
            points: self.points.into(),
            subpaths: self.subpaths.into(),
            clips: self.clips.into(),
            ops: self.ops.into(),
            soft_masks: self.soft_masks.into(),
        }
    }

    fn device_ctm(&self) -> Matrix {
        self.gs.ctm.then(self.grid.user_to_device)
    }

    fn active_clip(&self) -> Option<u32> {
        self.clip_stack.last().copied()
    }

    fn charge_arena(&mut self) -> Result<(), CoverageError> {
        let arena_bytes = self
            .points
            .len()
            .saturating_mul(std::mem::size_of::<[f32; 2]>())
            .saturating_add(
                self.subpaths
                    .len()
                    .saturating_mul(std::mem::size_of::<(usize, usize)>()),
            );
        if arena_bytes.saturating_add(self.scratch_bytes) > self.limits.scratch_budget_bytes {
            return Err(CoverageError::Limit("geometry scratch budget exceeded"));
        }
        Ok(())
    }

    fn charge_scratch(&mut self, bytes: usize) -> Result<(), CoverageError> {
        self.scratch_bytes = self
            .scratch_bytes
            .checked_add(bytes)
            .ok_or(CoverageError::Limit("scratch budget overflow"))?;
        self.charge_arena()
    }

    fn lower_page(&mut self, ctx: &mut ParseContext) -> Result<(), CoverageError> {
        let ops = self.semantic.ops.clone();
        for (op_index, op) in ops.iter().enumerate() {
            if op_index & 0xff == 0 && self.limits.is_cancelled() {
                return Err(CoverageError::Cancelled);
            }
            self.lower_op(op_index, op, ctx)?;
        }
        while let Some(open) = self.group_stack.pop() {
            if let Some(slot) = self.ops.get_mut(open.begin_op_index) {
                *slot = PlannedOp::Noop;
            }
        }
        Ok(())
    }

    fn lower_op(
        &mut self,
        op_index: usize,
        op: &SemanticOp,
        ctx: &mut ParseContext,
    ) -> Result<(), CoverageError> {
        match op {
            SemanticOp::Save => {
                self.gs_stack.push(self.gs.clone());
                Ok(())
            }
            SemanticOp::Restore => {
                self.handle_restore();
                Ok(())
            }
            SemanticOp::Concat(m) => {
                self.gs.ctm = m.then(self.gs.ctm);
                Ok(())
            }
            SemanticOp::SetLineWidth(w) => {
                self.gs.line_width = *w;
                Ok(())
            }
            SemanticOp::SetLineCap(c) => {
                self.gs.line_cap = *c;
                Ok(())
            }
            SemanticOp::SetLineJoin(j) => {
                self.gs.line_join = *j;
                Ok(())
            }
            SemanticOp::SetMiterLimit(m) => {
                self.gs.miter_limit = *m;
                Ok(())
            }
            SemanticOp::SetDash { pattern, phase } => {
                self.gs.dash_pattern = pattern.clone();
                self.gs.dash_phase = *phase;
                Ok(())
            }
            SemanticOp::SetFillAlpha(a) => {
                self.gs.fill_alpha = *a;
                Ok(())
            }
            SemanticOp::SetStrokeAlpha(a) => {
                self.gs.stroke_alpha = *a;
                Ok(())
            }
            SemanticOp::SetBlendMode(m) => {
                self.gs.blend = *m;
                Ok(())
            }
            SemanticOp::SetFillColor(_)
            | SemanticOp::SetStrokeColor(_)
            | SemanticOp::BeginPaintOrigin(_)
            | SemanticOp::EndPaintOrigin => Ok(()),
            SemanticOp::Clip { path, rule } => self.lower_clip(path.index(), *rule),
            SemanticOp::ClipText { runs } => self.lower_clip_text(runs),
            SemanticOp::Fill { path, rule } => self.lower_fill(op_index, path.index(), *rule),
            SemanticOp::Stroke { path } => self.lower_stroke(op_index, path.index()),
            SemanticOp::FillStroke { path, rule } => {
                self.lower_fill(op_index, path.index(), *rule)?;
                self.lower_stroke(op_index, path.index())
            }
            SemanticOp::ShowText(run_id) => self.lower_text(op_index, run_id.index()),
            SemanticOp::DrawImage(image_id) => self.lower_image(op_index, image_id.index(), ctx),
            SemanticOp::PaintShading(shading_id) => {
                self.lower_shading(op_index, shading_id.index())
            }
            SemanticOp::BeginGroup {
                isolated,
                knockout,
                bounds,
                opacity,
                blend,
            } => {
                self.begin_group(*isolated, *knockout, *bounds, *opacity, *blend);
                Ok(())
            }
            SemanticOp::EndGroup => {
                self.end_group();
                Ok(())
            }
            SemanticOp::BeginSoftMask { kind, transfer } => {
                self.soft_mask_stack.push(OpenSoftMask {
                    kind: *kind,
                    transfer: transfer.clone(),
                    draws: Vec::new(),
                });
                Ok(())
            }
            SemanticOp::EndSoftMask => {
                self.end_soft_mask();
                Ok(())
            }
            SemanticOp::ClearSoftMask => {
                self.set_soft_mask(None);
                Ok(())
            }
        }
    }

    fn handle_restore(&mut self) {
        let prev_mask = self.gs.soft_mask;
        let restored = self.gs_stack.pop().unwrap_or_default();
        self.clip_stack.truncate(restored.clip_depth);
        let next_mask = restored.soft_mask;
        self.gs = restored;
        if prev_mask != next_mask && self.soft_mask_stack.is_empty() {
            self.ops.push(PlannedOp::SetSoftMask(next_mask));
        }
    }

    fn note_draw_in_groups(&mut self, op_index: usize) {
        let group_id = self
            .draw_by_op
            .get(&op_index)
            .and_then(|&draw_idx| self.retained.draws().get(draw_idx))
            .and_then(|draw| self.retained.state(draw.state))
            .and_then(|state| state.group);
        for open in &mut self.group_stack {
            open.has_draws = true;
        }
        if let Some(open) = self.group_stack.last_mut()
            && open.group_id.is_none()
        {
            open.group_id = group_id;
        }
    }

    fn begin_group(
        &mut self,
        isolated: bool,
        knockout: bool,
        bounds: Rect,
        opacity: f32,
        blend: BlendMode,
    ) {
        if !self.soft_mask_stack.is_empty() {
            self.gs.fill_alpha = 1.0;
            self.gs.stroke_alpha = 1.0;
            self.gs.blend = BlendMode::Normal;
            return;
        }
        // `SemanticOp::BeginGroup.bounds` is already in page user space
        // (transformed by `form_matrix.then(outer_ctm)` during interpretation).
        let dev_bounds = rect_to_device(bounds, self.grid.user_to_device, self.size);
        let begin_op_index = self.ops.len();
        self.ops.push(PlannedOp::BeginGroup {
            group_id: PrintGroupId(0),
            bounds: dev_bounds,
            isolated,
            knockout,
            alpha: quantize_alpha_u16(opacity),
            blend_mode: blend,
            end_index: begin_op_index,
        });
        self.group_stack.push(OpenGroup {
            begin_op_index,
            group_id: None,
            has_draws: false,
        });
        self.gs.fill_alpha = 1.0;
        self.gs.stroke_alpha = 1.0;
        self.gs.blend = BlendMode::Normal;
    }

    fn end_group(&mut self) {
        if !self.soft_mask_stack.is_empty() {
            return;
        }
        let Some(open) = self.group_stack.pop() else {
            return;
        };
        let Some(group_id) = open.group_id else {
            if !open.has_draws {
                self.ops.truncate(open.begin_op_index);
            } else if let Some(slot) = self.ops.get_mut(open.begin_op_index) {
                *slot = PlannedOp::Noop;
            }
            return;
        };
        let end_index = self.ops.len();
        if let Some(PlannedOp::BeginGroup {
            group_id: slot,
            end_index: end_slot,
            ..
        }) = self.ops.get_mut(open.begin_op_index)
        {
            *slot = group_id;
            *end_slot = end_index;
        }
        self.ops.push(PlannedOp::EndGroup { group_id });
    }

    fn end_soft_mask(&mut self) {
        let Some(open) = self.soft_mask_stack.pop() else {
            return;
        };
        let bounds = union_draw_bounds(&open.draws);
        let mask_id = self.soft_masks.len();
        self.soft_masks.push(PlannedSoftMask {
            kind: open.kind,
            transfer: open.transfer,
            draws: open.draws,
            bounds,
        });
        self.set_soft_mask(Some(mask_id));
    }

    fn set_soft_mask(&mut self, mask: Option<usize>) {
        if self.gs.soft_mask == mask {
            return;
        }
        self.gs.soft_mask = mask;
        if self.soft_mask_stack.is_empty() {
            self.ops.push(PlannedOp::SetSoftMask(mask));
        }
    }

    fn op_ref(&self, op_index: usize) -> Result<PrintOperationRef, CoverageError> {
        PrintOperationRef::new(false, op_index)
            .map_err(|_| CoverageError::Limit("operation reference overflow"))
    }

    fn push_clip_entry(&mut self, kind: ClipKind, path_rect: DeviceRect) {
        let parent = self.active_clip();
        let bounds = match parent.map(|p| self.clips[p as usize].bounds) {
            Some(pb) => intersect(pb, path_rect),
            None => path_rect,
        };
        let parent_has_mask = parent.is_some_and(|p| self.clips[p as usize].has_mask);
        let is_path = matches!(kind, ClipKind::Path { .. });
        let has_mask = is_path || parent_has_mask;
        let cid = self.clips.len() as u32;
        let mask_source = if is_path {
            Some(cid)
        } else {
            parent.and_then(|p| self.clips[p as usize].mask_source)
        };
        self.clips.push(PreparedClip {
            parent,
            bounds,
            mask_bounds: bounds,
            kind,
            has_mask,
            mask_source,
        });
        self.clip_stack.push(cid);
        self.gs.clip_depth = self.clip_stack.len();
    }

    fn lower_clip(&mut self, path_index: usize, rule: IrFillRule) -> Result<(), CoverageError> {
        let path = self
            .semantic
            .paths
            .get(path_index)
            .ok_or(CoverageError::InconsistentCapture("clip path missing"))?;
        let pt_start = self.points.len();
        let range_start = self.subpaths.len() as u32;
        flatten_into(
            path,
            self.device_ctm(),
            &mut self.points,
            &mut self.subpaths,
        );
        self.charge_arena()?;
        let range_end = self.subpaths.len() as u32;
        if range_end == range_start {
            let empty = DeviceRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            };
            self.push_clip_entry(ClipKind::Rect, empty);
            return Ok(());
        }
        let (bx0, by0, bx1, by1) = device_bounds(&self.points[pt_start..], self.size);
        let path_rect = DeviceRect {
            x: bx0,
            y: by0,
            width: (bx1 - bx0).max(0) as u32,
            height: (by1 - by0).max(0) as u32,
        };
        let is_int_rect = range_end - range_start == 1
            && is_integer_rect(
                &self.points[pt_start..],
                bx0 as f32,
                by0 as f32,
                bx1 as f32,
                by1 as f32,
            );
        let kind = if is_int_rect {
            self.points.truncate(pt_start);
            self.subpaths.truncate(range_start as usize);
            ClipKind::Rect
        } else {
            ClipKind::Path {
                subpath_range: (range_start, range_end),
                rule: kernel_rule(rule),
            }
        };
        self.push_clip_entry(kind, path_rect);
        Ok(())
    }

    fn lower_clip_text(
        &mut self,
        runs: &[crate::content::semantic::TextRunId],
    ) -> Result<(), CoverageError> {
        let pt_start = self.points.len();
        let range_start = self.subpaths.len() as u32;
        let ctm = self.device_ctm();
        for run_id in runs {
            let Some(sem_run) = self.semantic.text_runs.get(run_id.index()) else {
                continue;
            };
            let Some(sem_font) = self.semantic.fonts.get(sem_run.font.index()) else {
                continue;
            };
            let (glyph_run, program, synth) = self.build_glyph_run(sem_run, sem_font);
            append_glyph_outlines_into(
                &mut self.points,
                &mut self.subpaths,
                &glyph_run,
                program.as_ref(),
                ctm,
                synth,
            );
            self.charge_arena()?;
        }
        let range_end = self.subpaths.len() as u32;
        if range_end == range_start {
            let empty = DeviceRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            };
            self.push_clip_entry(ClipKind::Rect, empty);
            return Ok(());
        }
        let (bx0, by0, bx1, by1) = device_bounds(&self.points[pt_start..], self.size);
        let path_rect = DeviceRect {
            x: bx0,
            y: by0,
            width: (bx1 - bx0).max(0) as u32,
            height: (by1 - by0).max(0) as u32,
        };
        self.push_clip_entry(
            ClipKind::Path {
                subpath_range: (range_start, range_end),
                rule: KernelFillRule::NonZero,
            },
            path_rect,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_path_draw(
        &mut self,
        op_index: usize,
        role: CoverageRole,
        alpha: f32,
        range: (u32, u32),
        pt_start: usize,
        rule: KernelFillRule,
        raw_bounds: (i32, i32, i32, i32),
    ) -> Result<(), CoverageError> {
        let mut bounds = DeviceRect {
            x: raw_bounds.0,
            y: raw_bounds.1,
            width: (raw_bounds.2 - raw_bounds.0).max(0) as u32,
            height: (raw_bounds.3 - raw_bounds.1).max(0) as u32,
        };
        let clip = self.active_clip();
        let clip_has_mask = if let Some(cid) = clip {
            let c = &self.clips[cid as usize];
            bounds = intersect(bounds, c.bounds);
            c.has_mask
        } else {
            false
        };
        if bounds.width == 0 || bounds.height == 0 {
            self.points.truncate(pt_start);
            self.subpaths.truncate(range.0 as usize);
            return Ok(());
        }
        let operation = self.op_ref(op_index)?;
        let draw = PlannedPathDraw {
            operation,
            role,
            alpha: quantize_alpha_u16(alpha),
            blend_mode: self.gs.blend,
            subpath_range: range,
            rule,
            bounds,
            clip,
            clip_has_mask,
        };
        if let Some(open_mask) = self.soft_mask_stack.last_mut() {
            open_mask.draws.push(draw);
        } else {
            self.note_draw_in_groups(op_index);
            self.ops.push(PlannedOp::Path(draw));
        }
        Ok(())
    }

    fn lower_fill(
        &mut self,
        op_index: usize,
        path_index: usize,
        rule: IrFillRule,
    ) -> Result<(), CoverageError> {
        let path = self
            .semantic
            .paths
            .get(path_index)
            .ok_or(CoverageError::InconsistentCapture("fill path missing"))?;
        let pt_start = self.points.len();
        let range_start = self.subpaths.len() as u32;
        flatten_into(
            path,
            self.device_ctm(),
            &mut self.points,
            &mut self.subpaths,
        );
        self.charge_arena()?;
        let range_end = self.subpaths.len() as u32;
        if range_end == range_start {
            return Ok(());
        }
        let Some(raw_bounds) = device_bounds_sane(&self.points[pt_start..], self.size, self.sanity)
        else {
            self.points.truncate(pt_start);
            self.subpaths.truncate(range_start as usize);
            return Ok(());
        };
        self.emit_path_draw(
            op_index,
            CoverageRole::Fill,
            self.gs.fill_alpha,
            (range_start, range_end),
            pt_start,
            kernel_rule(rule),
            raw_bounds,
        )
    }

    fn lower_stroke(&mut self, op_index: usize, path_index: usize) -> Result<(), CoverageError> {
        let path = self
            .semantic
            .paths
            .get(path_index)
            .ok_or(CoverageError::InconsistentCapture("stroke path missing"))?;
        let style = self.gs.stroke_style();
        let ctm = self.device_ctm();
        let Some((range_start, pt_start, raw_bounds)) = append_stroke_outline_into(
            &mut self.points,
            &mut self.subpaths,
            self.size,
            self.sanity,
            path,
            ctm,
            &style,
        ) else {
            return Ok(());
        };
        self.charge_arena()?;
        let range_end = self.subpaths.len() as u32;
        self.emit_path_draw(
            op_index,
            CoverageRole::Stroke,
            self.gs.stroke_alpha,
            (range_start, range_end),
            pt_start,
            KernelFillRule::NonZero,
            raw_bounds,
        )
    }

    fn resolve_sem_font(&mut self, font_index: u32, sem_font: &SemFont) -> Option<FontProgram> {
        if let Some(cached) = self.local_fonts.get(&font_index) {
            return cached.clone();
        }
        let program = sem_font.program.as_ref().and_then(|bytes| {
            resolve_font_program_bytes(bytes, sem_font.face_index, self.font_cache)
        });
        self.local_fonts.insert(font_index, program.clone());
        program
    }

    fn build_glyph_run(
        &mut self,
        sem_run: &TextRun,
        sem_font: &SemFont,
    ) -> (GlyphRun, Option<FontProgram>, GlyphSynthesis) {
        let (transform, glyphs) = lower_text_run_to_glyphs(sem_run, sem_font);
        let program = self.resolve_sem_font(sem_run.font.0, sem_font);
        let synth = GlyphSynthesis::new(
            sem_font.synthesis.oblique_shear,
            if sem_font.synthesis.embolden {
                0.07
            } else {
                0.0
            },
        );
        let glyph_run = GlyphRun {
            font: IrFontId(sem_run.font.0),
            font_size: sem_run.font_size,
            transform,
            glyphs: glyphs.into(),
            render_mode: sem_run.render_mode,
        };
        (glyph_run, program, synth)
    }

    fn lower_text(&mut self, op_index: usize, run_index: usize) -> Result<(), CoverageError> {
        let sem_run = self
            .semantic
            .text_runs
            .get(run_index)
            .ok_or(CoverageError::InconsistentCapture("text run missing"))?;
        let sem_font = self
            .semantic
            .fonts
            .get(sem_run.font.index())
            .ok_or(CoverageError::InconsistentCapture("text font missing"))?;
        if !sem_run.visible || sem_font.subtype == b"Type3" {
            return Ok(());
        }
        let mode = sem_run.render_mode;
        let do_fill = matches!(mode, 0 | 2 | 4 | 6);
        let do_stroke = matches!(mode, 1 | 2 | 5 | 6);
        if !do_fill && !do_stroke {
            return Ok(());
        }
        let (glyph_run, program, synth) = self.build_glyph_run(sem_run, sem_font);
        if do_fill {
            self.lower_text_fill(op_index, &glyph_run, program.as_ref(), synth)?;
        }
        if do_stroke && let Some(prog) = program.as_ref() {
            self.lower_text_stroke(op_index, &glyph_run, prog, synth)?;
        }
        Ok(())
    }

    fn lower_text_fill(
        &mut self,
        op_index: usize,
        glyph_run: &GlyphRun,
        program: Option<&FontProgram>,
        synth: GlyphSynthesis,
    ) -> Result<(), CoverageError> {
        let pt_start = self.points.len();
        let range_start = self.subpaths.len() as u32;
        let ctm = self.device_ctm();
        append_glyph_outlines_into(
            &mut self.points,
            &mut self.subpaths,
            glyph_run,
            program,
            ctm,
            synth,
        );
        self.charge_arena()?;
        let range_end = self.subpaths.len() as u32;
        if range_end == range_start {
            return Ok(());
        }
        let raw_bounds = device_bounds(&self.points[pt_start..], self.size);
        self.emit_path_draw(
            op_index,
            CoverageRole::TextFill,
            self.gs.fill_alpha,
            (range_start, range_end),
            pt_start,
            KernelFillRule::NonZero,
            raw_bounds,
        )
    }

    fn lower_text_stroke(
        &mut self,
        op_index: usize,
        glyph_run: &GlyphRun,
        prog: &FontProgram,
        synth: GlyphSynthesis,
    ) -> Result<(), CoverageError> {
        let Some(stroke_path) = build_glyph_stroke_path(glyph_run, prog, synth) else {
            return Ok(());
        };
        let style = self.gs.stroke_style();
        let ctm = self.device_ctm();
        let Some((range_start, pt_start, raw_bounds)) = append_stroke_outline_into(
            &mut self.points,
            &mut self.subpaths,
            self.size,
            self.sanity,
            &stroke_path,
            ctm,
            &style,
        ) else {
            return Ok(());
        };
        self.charge_arena()?;
        let range_end = self.subpaths.len() as u32;
        self.emit_path_draw(
            op_index,
            CoverageRole::TextStroke,
            self.gs.stroke_alpha,
            (range_start, range_end),
            pt_start,
            KernelFillRule::NonZero,
            raw_bounds,
        )
    }

    fn lower_shading(
        &mut self,
        op_index: usize,
        shading_index: usize,
    ) -> Result<(), CoverageError> {
        let shading = self
            .semantic
            .shadings
            .get(shading_index)
            .ok_or(CoverageError::InconsistentCapture("shading missing"))?;
        let mut bounds = match shading.bbox {
            Some([x0, y0, x1, y1]) => rect_to_device(
                Rect {
                    x0: f64::from(x0),
                    y0: f64::from(y0),
                    x1: f64::from(x1),
                    y1: f64::from(y1),
                },
                self.device_ctm(),
                self.size,
            ),
            None => DeviceRect {
                x: 0,
                y: 0,
                width: self.size.width,
                height: self.size.height,
            },
        };
        if let Some(cid) = self.active_clip() {
            bounds = intersect(bounds, self.clips[cid as usize].bounds);
        }
        if bounds.width == 0 || bounds.height == 0 {
            return Ok(());
        }
        let pt_start = self.points.len();
        let range = rect_to_subpath(bounds, &mut self.points, &mut self.subpaths);
        self.charge_arena()?;
        let raw_bounds = (
            bounds.x,
            bounds.y,
            bounds.x + bounds.width as i32,
            bounds.y + bounds.height as i32,
        );
        self.emit_path_draw(
            op_index,
            CoverageRole::Shading,
            self.gs.fill_alpha,
            range,
            pt_start,
            KernelFillRule::NonZero,
            raw_bounds,
        )
    }

    fn lower_image(
        &mut self,
        op_index: usize,
        image_index: usize,
        ctx: &mut ParseContext,
    ) -> Result<(), CoverageError> {
        let sem_image = self
            .semantic
            .images
            .get(image_index)
            .ok_or(CoverageError::InconsistentCapture("image missing"))?;
        let image_to_device = self.device_ctm();
        if !image_to_device.is_stably_invertible() {
            return Ok(());
        }
        let Some(device_to_image) = image_to_device.invert() else {
            return Ok(());
        };
        let mut bounds = rect_to_device(
            Rect {
                x0: 0.0,
                y0: 0.0,
                x1: 1.0,
                y1: 1.0,
            },
            image_to_device,
            self.size,
        );
        let clip = self.active_clip();
        let clip_has_mask = if let Some(cid) = clip {
            let c = &self.clips[cid as usize];
            bounds = intersect(bounds, c.bounds);
            c.has_mask
        } else {
            false
        };
        if bounds.width == 0 || bounds.height == 0 {
            return Ok(());
        }
        let cs_decl = self
            .draw_by_op
            .get(&op_index)
            .and_then(|&draw_idx| self.retained.draws().get(draw_idx))
            .and_then(|draw| draw.image)
            .and_then(|img_id| self.retained.image(img_id))
            .and_then(|meta| meta.color_space)
            .and_then(|cs_id| self.retained.color_space(cs_id))
            .map(|cs| &cs.declared);

        let (mut components_per_pixel, encoding) =
            resolve_image_space(self.document, ctx, cs_decl, sem_image);
        let Some(decoded) = self.decode_sem_image(sem_image, components_per_pixel)? else {
            return Ok(());
        };
        let drawn = drawn_size(image_to_device);
        decoded.check_detail(drawn)?;
        if let Some(actual) = decoded.decoded_components {
            components_per_pixel = actual;
        }
        components_per_pixel = components_per_pixel.clamp(1, 32);
        let opacity = self.decode_image_opacity(
            sem_image,
            decoded.in_data_alpha,
            decoded.width,
            decoded.height,
            drawn,
        )?;
        let operation = self.op_ref(op_index)?;
        let planned = PlannedImageDraw {
            operation,
            alpha: quantize_alpha_u16(self.gs.fill_alpha),
            blend_mode: self.gs.blend,
            bounds,
            clip,
            clip_has_mask,
            device_to_image,
            width: decoded.width,
            height: decoded.height,
            bpc: decoded.bpc,
            components_per_pixel,
            encoding,
            interpolate: sem_image.interpolate,
            is_stencil: sem_image.is_mask,
            decode: sem_image.decode.clone().map(Arc::from),
            samples: decoded.samples,
            opacity,
        };
        if self.soft_mask_stack.is_empty() {
            self.note_draw_in_groups(op_index);
            self.ops.push(PlannedOp::Image(Box::new(planned)));
        }
        Ok(())
    }

    fn decode_sem_image(
        &mut self,
        sem_image: &SemImage,
        declared_components: u8,
    ) -> Result<Option<DecodedSemImage>, CoverageError> {
        if let Some(samples) = sem_image.samples.as_ref() {
            if sem_image.width == 0 || sem_image.height == 0 {
                return Ok(None);
            }
            return Ok(Some(DecodedSemImage {
                width: sem_image.width,
                height: sem_image.height,
                bpc: sem_image.bits_per_component.clamp(1, 16),
                samples: Arc::clone(samples),
                in_data_alpha: None,
                decoded_components: None,
                reduced: false,
            }));
        }
        let (Some(kind), Some(encoded)) = (sem_image.codec, sem_image.codec_data.as_ref()) else {
            return Ok(None);
        };
        let want_alpha =
            !sem_image.is_mask && sem_image.smask.is_none() && sem_image.smask_in_data != 0;
        self.decode_codec_image(&CodecImage {
            kind,
            data: encoded.as_slice(),
            width: sem_image.width,
            height: sem_image.height,
            bits_per_component: sem_image.bits_per_component,
            is_mask: sem_image.is_mask,
            want_alpha,
            components: declared_components,
            space: sem_image.color_space.as_ref(),
            parms: sem_image.codec_parms.as_ref(),
        })
        .map(Some)
    }

    /// Decode a codec-encoded image, or reuse this page's earlier decode of
    /// it. Only the first decode counts against the budgets: every draw shares
    /// its samples.
    fn decode_codec_image(
        &mut self,
        image: &CodecImage<'_>,
    ) -> Result<DecodedSemImage, CoverageError> {
        let key = image.key();
        if let Some(decoded) = self.decoded_images.get(&key) {
            return Ok(decoded.clone());
        }
        let (raster, reduced) = self.run_codec(image)?;
        let unpacked = unpack_decoded_image(&raster)?;
        self.charge_scratch(
            unpacked
                .samples
                .len()
                .saturating_add(unpacked.alpha.as_ref().map_or(0, |a| a.len())),
        )?;
        let decoded = DecodedSemImage {
            width: raster.width,
            height: raster.height,
            bpc: unpacked.bpc,
            samples: unpacked.samples,
            in_data_alpha: unpacked.alpha,
            decoded_components: Some(unpacked.components),
            reduced,
        };
        self.decoded_images.insert(key, decoded.clone());
        Ok(decoded)
    }

    fn decode_image_opacity(
        &mut self,
        sem_image: &SemImage,
        in_data_alpha: Option<Arc<[u8]>>,
        width: u32,
        height: u32,
        drawn: (f64, f64),
    ) -> Result<Option<PlannedImageOpacity>, CoverageError> {
        if sem_image.is_mask {
            return Ok(None);
        }
        if let Some(smask) = sem_image.smask.as_ref() {
            let plane = self.decode_smask_plane(smask, false, drawn)?;
            return Ok(plane.map(PlannedImageOpacity::SoftMask));
        }
        if let Some(alpha) = in_data_alpha {
            return Ok(Some(PlannedImageOpacity::InDataAlpha {
                width,
                height,
                samples: alpha,
            }));
        }
        match sem_image.mask.as_ref() {
            Some(ImageMask::ColorKey(ranges)) => {
                Ok(Some(PlannedImageOpacity::ColorKey(Arc::clone(ranges))))
            }
            Some(ImageMask::Stencil(mask)) => {
                let plane = self.decode_smask_plane(mask, true, drawn)?;
                Ok(plane.map(PlannedImageOpacity::StencilMask))
            }
            None => Ok(None),
        }
    }

    fn decode_smask_plane(
        &mut self,
        smask: &ImageSMask,
        inverted: bool,
        drawn: (f64, f64),
    ) -> Result<Option<DecodedMaskPlane>, CoverageError> {
        if !smask.samples.is_empty() {
            return Ok(Some(DecodedMaskPlane {
                width: smask.width,
                height: smask.height,
                bpc: smask.bits_per_component.clamp(1, 16),
                decode: smask.decode.clone(),
                samples: Arc::clone(&smask.samples),
                inverted,
            }));
        }
        let (Some(kind), Some(encoded)) = (smask.codec, smask.codec_data.as_ref()) else {
            return Ok(None);
        };
        let decoded = self.decode_codec_image(&CodecImage {
            kind,
            data: encoded.as_slice(),
            width: smask.width,
            height: smask.height,
            bits_per_component: smask.bits_per_component,
            is_mask: inverted,
            want_alpha: false,
            components: 1,
            space: Some(&ImageColorSpace::Gray),
            parms: smask.codec_parms.as_ref(),
        })?;
        decoded.check_detail(drawn)?;
        Ok(Some(DecodedMaskPlane {
            width: decoded.width,
            height: decoded.height,
            bpc: decoded.bpc,
            decode: smask.decode.clone(),
            samples: decoded.samples,
            inverted,
        }))
    }

    /// Decode `image`, and say whether the codec had to shrink it to do so.
    fn run_codec(&mut self, image: &CodecImage<'_>) -> Result<(DecodedImage, bool), CoverageError> {
        let data = image.data;
        let remaining_pixels = self
            .limits
            .max_codec_pixels
            .saturating_sub(self.codec_pixels);
        let remaining_bytes = self
            .limits
            .scratch_budget_bytes
            .saturating_sub(self.scratch_bytes) as u64;
        let working_bytes = remaining_bytes
            .saturating_mul(CODEC_WORKING_BYTES_PER_SCRATCH_BYTE)
            .max(16 << 20)
            .min(DecodeLimits::default().max_working_bytes);
        let decode_limits = DecodeLimits {
            max_input_bytes: remaining_bytes.max(data.len() as u64),
            max_pixels: remaining_pixels,
            // The JPEG decoder counts its coefficients and planes, about four
            // times the raster, against the output limit. The raster itself is
            // charged to the scratch budget once it is decoded.
            max_output_bytes: match image.kind {
                ImageCodecKind::Dct => working_bytes,
                _ => remaining_bytes,
            },
            max_working_bytes: working_bytes,
            should_cancel: self.limits.cancel_probe(),
        };
        let filter = match image.kind {
            ImageCodecKind::Dct => StreamFilter::DctDecode,
            ImageCodecKind::Jpx => StreamFilter::Jpx,
            ImageCodecKind::Jbig2 => StreamFilter::Jbig2,
            ImageCodecKind::CcittFax => StreamFilter::CcittFax,
        };
        let descriptor = ImageDescriptor {
            width: image.width,
            height: image.height,
            bits_per_component: image.bits_per_component,
            color_space: image.space.map(|cs| ColorSpaceDesc {
                family: image_space_family(cs),
                components: image.components,
                object: None,
            }),
            is_mask: image.is_mask,
            interpolate: false,
            filters: vec![filter],
            object: None,
        };
        let params = build_decode_params(image.parms, !image.want_alpha);
        let reduced = image.kind == ImageCodecKind::Dct
            && JpegCodec
                .reduction_level(data, &descriptor, &params, &decode_limits)
                .is_some_and(|level| level > 0);
        let result = match image.kind {
            ImageCodecKind::Dct => JpegCodec.decode(data, &descriptor, &params, &decode_limits),
            ImageCodecKind::Jpx => self.jpx.decode(data, &descriptor, &params, &decode_limits),
            ImageCodecKind::Jbig2 => self
                .jbig2
                .codec()
                .decode(data, &descriptor, &params, &decode_limits),
            ImageCodecKind::CcittFax => {
                CcittCodec.decode(data, &descriptor, &params, &decode_limits)
            }
        };
        let decoded = result.map_err(|err| match err {
            crate::image::ImageError::Cancelled => CoverageError::Cancelled,
            crate::image::ImageError::TooLarge { .. } => {
                CoverageError::Limit("codec image exceeds pixel or scratch limit")
            }
            crate::image::ImageError::LimitExceeded(_) => CoverageError::Limit(
                "codec image needs more working memory than the scratch limit allows",
            ),
            other => CoverageError::ImageDecode(other.to_string()),
        })?;
        decoded.validate(&decode_limits).map_err(|err| match err {
            crate::image::ImageError::Cancelled => CoverageError::Cancelled,
            crate::image::ImageError::TooLarge { .. } => {
                CoverageError::Limit("decoded image exceeds pixel or scratch limit")
            }
            other => CoverageError::ImageDecode(other.to_string()),
        })?;
        // The codecs scale the pixel limit by density for bilevel output
        // (`DecodeLimits::max_pixels_at_bpp`), so the tally has to as well.
        let bits = u64::from(decoded.format.bits_per_pixel()).min(8);
        let px = u64::from(decoded.width)
            .saturating_mul(u64::from(decoded.height))
            .saturating_mul(bits)
            .div_ceil(8);
        self.codec_pixels = self.codec_pixels.saturating_add(px);
        Ok((decoded, reduced))
    }
}

fn union_draw_bounds(draws: &[PlannedPathDraw]) -> DeviceRect {
    let mut x0 = i32::MAX;
    let mut y0 = i32::MAX;
    let mut x1 = i32::MIN;
    let mut y1 = i32::MIN;
    for draw in draws {
        if draw.bounds.width == 0 || draw.bounds.height == 0 {
            continue;
        }
        x0 = x0.min(draw.bounds.x);
        y0 = y0.min(draw.bounds.y);
        x1 = x1.max(draw.bounds.x + draw.bounds.width as i32);
        y1 = y1.max(draw.bounds.y + draw.bounds.height as i32);
    }
    if x1 <= x0 || y1 <= y0 {
        DeviceRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        }
    } else {
        DeviceRect {
            x: x0,
            y: y0,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        }
    }
}

fn image_space_family(space: &ImageColorSpace) -> ColorSpaceFamily {
    match space {
        ImageColorSpace::Gray => ColorSpaceFamily::DeviceGray,
        ImageColorSpace::Rgb => ColorSpaceFamily::DeviceRgb,
        ImageColorSpace::Cmyk => ColorSpaceFamily::DeviceCmyk,
        ImageColorSpace::Indexed { .. } => ColorSpaceFamily::Indexed,
        ImageColorSpace::TintLut { .. } | ImageColorSpace::TintLut2 { .. } => {
            ColorSpaceFamily::DeviceN
        }
        ImageColorSpace::Lab { .. } => ColorSpaceFamily::Lab,
        ImageColorSpace::IccRgb { .. } | ImageColorSpace::IccCmyk { .. } => {
            ColorSpaceFamily::IccBased
        }
    }
}

fn build_decode_params(parms: Option<&CodecParms>, ignore_alpha: bool) -> DecodeParameters {
    match parms {
        Some(p) => DecodeParameters {
            decode: None,
            jbig2_globals: p.jbig2_globals.clone(),
            ccitt: Some(CcittParams {
                k: p.k,
                columns: p.columns,
                rows: p.rows,
                black_is_1: p.black_is_1,
                byte_align: p.byte_align,
                end_of_line: p.end_of_line,
                end_of_block: p.end_of_block,
            }),
            target_size: None,
            ignore_alpha,
        },
        None => DecodeParameters {
            ignore_alpha,
            ..DecodeParameters::default()
        },
    }
}

fn resolve_image_space(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    decl: Option<&ColorSpaceDeclaration>,
    sem_image: &SemImage,
) -> (u8, AuthoredEncoding) {
    if sem_image.is_mask {
        return (1, AuthoredEncoding::Normalized);
    }
    if let Some(decl) = decl {
        let family = decl.family.as_ref();
        if family == b"Indexed" {
            return (1, AuthoredEncoding::Indexed);
        }
        if family == b"Lab" {
            return (3, AuthoredEncoding::Lab);
        }
        if let Some(n) = declared_component_count(document, ctx, decl) {
            return (n, AuthoredEncoding::Normalized);
        }
    }
    match sem_image.color_space.as_ref() {
        Some(ImageColorSpace::Indexed { .. }) => (1, AuthoredEncoding::Indexed),
        Some(ImageColorSpace::Lab { .. }) => (3, AuthoredEncoding::Lab),
        Some(cs) => (
            cs.components().clamp(1, 32) as u8,
            AuthoredEncoding::Normalized,
        ),
        None => (1, AuthoredEncoding::Normalized),
    }
}

fn declared_component_count(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    decl: &ColorSpaceDeclaration,
) -> Option<u8> {
    match decl.family.as_ref() {
        b"DeviceGray" | b"CalGray" | b"Separation" | b"Indexed" => Some(1),
        b"DeviceRGB" | b"CalRGB" | b"Lab" => Some(3),
        b"DeviceCMYK" => Some(4),
        b"DeviceN" => decl
            .spot_colorants(document, ctx)
            .ok()
            .flatten()
            .and_then(|names| u8::try_from(names.len()).ok())
            .filter(|&n| (1..=32).contains(&n)),
        b"ICCBased" => {
            let crate::object::PdfObject::Array(items) = decl.definition.as_ref() else {
                return None;
            };
            let stream = crate::print_ir::resolve(document, ctx, items.get(1)?).ok()?;
            let dict = stream.as_dict()?;
            let n = crate::print_ir::entry(document, dict, b"N")
                .and_then(crate::object::PdfObject::as_int)?;
            u8::try_from(n).ok().filter(|&v| (1..=32).contains(&v))
        }
        _ => None,
    }
}

fn unpack_decoded_image(decoded: &DecodedImage) -> Result<UnpackedCodecImage, CoverageError> {
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    match decoded.format {
        DecodedFormat::Mono1 => {
            let row_bytes = w.div_ceil(8);
            let samples = copy_tight_rows(&decoded.data, decoded.stride, row_bytes, h)?;
            Ok(UnpackedCodecImage {
                bpc: 1,
                samples,
                alpha: None,
                components: 1,
            })
        }
        DecodedFormat::Gray8 => {
            let samples = copy_tight_rows(&decoded.data, decoded.stride, w, h)?;
            Ok(UnpackedCodecImage {
                bpc: 8,
                samples,
                alpha: None,
                components: 1,
            })
        }
        DecodedFormat::Gray16 => {
            let samples = copy_tight_rows(&decoded.data, decoded.stride, w * 2, h)?;
            Ok(UnpackedCodecImage {
                bpc: 16,
                samples,
                alpha: None,
                components: 1,
            })
        }
        DecodedFormat::Multi2 => {
            let samples = copy_tight_rows(&decoded.data, decoded.stride, w * 2, h)?;
            Ok(UnpackedCodecImage {
                bpc: 8,
                samples,
                alpha: None,
                components: 2,
            })
        }
        DecodedFormat::Rgb8 => {
            let samples = copy_tight_rows(&decoded.data, decoded.stride, w * 3, h)?;
            Ok(UnpackedCodecImage {
                bpc: 8,
                samples,
                alpha: None,
                components: 3,
            })
        }
        DecodedFormat::Cmyk8 => {
            let samples = copy_tight_rows(&decoded.data, decoded.stride, w * 4, h)?;
            Ok(UnpackedCodecImage {
                bpc: 8,
                samples,
                alpha: None,
                components: 4,
            })
        }
        DecodedFormat::GrayA8 => {
            let split = split_interleaved_alpha(&decoded.data, decoded.stride, w, h, 1)?;
            Ok(UnpackedCodecImage {
                bpc: 8,
                samples: split.color,
                alpha: Some(split.alpha),
                components: 1,
            })
        }
        DecodedFormat::Rgba8 => {
            let split = split_interleaved_alpha(&decoded.data, decoded.stride, w, h, 3)?;
            Ok(UnpackedCodecImage {
                bpc: 8,
                samples: split.color,
                alpha: Some(split.alpha),
                components: 3,
            })
        }
    }
}

fn copy_tight_rows(
    data: &Arc<[u8]>,
    stride: usize,
    row_bytes: usize,
    height: usize,
) -> Result<Arc<[u8]>, CoverageError> {
    if stride == row_bytes && Some(data.len()) == row_bytes.checked_mul(height) {
        return Ok(Arc::clone(data));
    }
    if stride == row_bytes && data.len() >= row_bytes.saturating_mul(height) {
        return Ok(Arc::from(&data[..row_bytes * height]));
    }
    let total = row_bytes
        .checked_mul(height)
        .ok_or(CoverageError::Limit("decoded image byte size overflow"))?;
    let mut out = Vec::with_capacity(total);
    for row in 0..height {
        let start = row * stride;
        let end = start + row_bytes;
        let slice = data
            .get(start..end)
            .ok_or_else(|| CoverageError::ImageDecode("truncated decoded image row".into()))?;
        out.extend_from_slice(slice);
    }
    Ok(Arc::from(out))
}

fn split_interleaved_alpha(
    data: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    color_channels: usize,
) -> Result<SplitAlphaPlanes, CoverageError> {
    let pixel_bytes = color_channels + 1;
    let color_total = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(color_channels))
        .ok_or(CoverageError::Limit("decoded image byte size overflow"))?;
    let alpha_total = width
        .checked_mul(height)
        .ok_or(CoverageError::Limit("decoded image byte size overflow"))?;
    let mut color = Vec::with_capacity(color_total);
    let mut alpha = Vec::with_capacity(alpha_total);
    for row in 0..height {
        let row_start = row * stride;
        let row_end = row_start + width * pixel_bytes;
        let slice = data
            .get(row_start..row_end)
            .ok_or_else(|| CoverageError::ImageDecode("truncated decoded alpha row".into()))?;
        for px in slice.chunks_exact(pixel_bytes) {
            color.extend_from_slice(&px[..color_channels]);
            alpha.push(px[color_channels]);
        }
    }
    Ok(SplitAlphaPlanes {
        color: Arc::from(color),
        alpha: Arc::from(alpha),
    })
}

// ---------------------------------------------------------------------------
// Strip-local clip mask cache (bounded by CoverageLimits::clip_mask_budget_bytes)
// ---------------------------------------------------------------------------

struct StripClipMask {
    bounds: DeviceRect,
    samples: Vec<u16>,
    all_opaque: bool,
    last_used: u64,
}

impl StripClipMask {
    fn byte_len(&self) -> usize {
        self.samples
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
    }

    #[inline]
    fn sample(&self, x: usize, y: usize) -> u16 {
        let (Some(lx), Some(ly)) = (
            x.checked_sub(self.bounds.x as usize),
            y.checked_sub(self.bounds.y as usize),
        ) else {
            return 0;
        };
        let w = self.bounds.width as usize;
        let h = self.bounds.height as usize;
        if lx < w && ly < h {
            self.samples[ly * w + lx]
        } else {
            0
        }
    }
}

struct StripClipCache {
    slots: Vec<Option<StripClipMask>>,
    live_bytes: usize,
    budget_bytes: usize,
    clock: u64,
}

impl StripClipCache {
    fn new(clip_count: usize, budget_bytes: usize) -> Self {
        Self {
            slots: (0..clip_count).map(|_| None).collect(),
            live_bytes: 0,
            budget_bytes,
            clock: 0,
        }
    }

    fn get(&self, source: usize) -> Option<&StripClipMask> {
        self.slots.get(source).and_then(Option::as_ref)
    }

    fn touch(&mut self, source: usize) {
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        if let Some(Some(mask)) = self.slots.get_mut(source) {
            mask.last_used = stamp;
        }
    }

    fn evict_for(&mut self, keep: usize, incoming: usize) -> Result<(), CoverageError> {
        if incoming > self.budget_bytes {
            return Err(CoverageError::Limit("clip mask budget exceeded"));
        }
        while self.live_bytes.saturating_add(incoming) > self.budget_bytes {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(idx, slot)| {
                    if idx == keep {
                        return None;
                    }
                    slot.as_ref().map(|m| (idx, m.last_used))
                })
                .min_by_key(|&(_, stamp)| stamp)
                .map(|(idx, _)| idx);
            let Some(victim) = victim else {
                return Err(CoverageError::Limit("clip mask budget exceeded"));
            };
            if let Some(old) = self.slots[victim].take() {
                self.live_bytes = self.live_bytes.saturating_sub(old.byte_len());
            }
        }
        Ok(())
    }

    fn insert(&mut self, source: usize, mut mask: StripClipMask) {
        self.clock = self.clock.wrapping_add(1);
        mask.last_used = self.clock;
        let bytes = mask.byte_len();
        if let Some(old) = self.slots[source].replace(mask) {
            self.live_bytes = self.live_bytes.saturating_sub(old.byte_len());
        }
        self.live_bytes = self.live_bytes.saturating_add(bytes);
    }
}

// ---------------------------------------------------------------------------
// Strip emitter (strictly single-threaded per strip, zero shared mutable state)
// ---------------------------------------------------------------------------

struct StripEmitter<'a> {
    plan: &'a PageCoveragePlan,
    strip_rect: DeviceRect,
    rows: Range<u32>,
    limits: &'a CoverageLimits,
    cancel_probe: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    raster: RasterKernel,
    clip_cache: StripClipCache,
    /// Scratch per-row `u16` samples for emitting `CoverageRun::Samples`.
    row_samples: Vec<u16>,
    /// Scratch per-row authored image components.
    img_components: Vec<u16>,
    /// Scratch per-row combined image coverage.
    img_coverage: Vec<u16>,
    /// Scratch evaluated soft-mask plane for the active soft mask in this strip.
    soft_mask_buf: Vec<u16>,
}

impl<'a> StripEmitter<'a> {
    fn new(plan: &'a PageCoveragePlan, rows: Range<u32>, limits: &'a CoverageLimits) -> Self {
        let strip_rect = DeviceRect {
            x: 0,
            y: rows.start as i32,
            width: plan.grid.width,
            height: rows.end - rows.start,
        };
        Self {
            plan,
            strip_rect,
            rows,
            limits,
            cancel_probe: limits.cancel_probe(),
            raster: RasterKernel::default(),
            clip_cache: StripClipCache::new(plan.clips.len(), limits.clip_mask_budget_bytes),
            row_samples: vec![0; plan.grid.width as usize],
            img_components: Vec::new(),
            img_coverage: Vec::new(),
            soft_mask_buf: Vec::new(),
        }
    }

    fn run<E>(
        &mut self,
        sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
    ) -> Result<(), CoverageEmitError<E>> {
        let mut idx = 0usize;
        while idx < self.plan.ops.len() {
            if idx & 0x3f == 0 && self.limits.is_cancelled() {
                return Err(CoverageError::Cancelled.into());
            }
            match &self.plan.ops[idx] {
                PlannedOp::Path(draw) => {
                    self.emit_path_draw(draw, sink)?;
                    idx += 1;
                }
                PlannedOp::Image(draw) => {
                    self.emit_image_draw(draw, sink)?;
                    idx += 1;
                }
                PlannedOp::BeginGroup {
                    group_id,
                    bounds,
                    isolated,
                    knockout,
                    alpha,
                    blend_mode,
                    end_index,
                } => {
                    let clipped = intersect(*bounds, self.strip_rect);
                    if clipped.width == 0 || clipped.height == 0 {
                        idx = end_index.saturating_add(1);
                        continue;
                    }
                    sink(CoverageEvent::BeginGroup {
                        group_id: *group_id,
                        bounds_px: device_rect_to_px(clipped),
                        isolated: *isolated,
                        knockout: *knockout,
                        alpha: *alpha,
                        blend_mode: *blend_mode,
                    })
                    .map_err(CoverageEmitError::Sink)?;
                    idx += 1;
                }
                PlannedOp::EndGroup { group_id } => {
                    sink(CoverageEvent::EndGroup {
                        group_id: *group_id,
                    })
                    .map_err(CoverageEmitError::Sink)?;
                    idx += 1;
                }
                PlannedOp::SetSoftMask(mask_idx) => {
                    self.emit_soft_mask(*mask_idx, sink)?;
                    idx += 1;
                }
                PlannedOp::Noop => {
                    idx += 1;
                }
            }
        }
        Ok(())
    }

    fn ensure_clip_mask(
        &mut self,
        clip: Option<u32>,
        has_mask: bool,
    ) -> Result<Option<usize>, CoverageError> {
        if !has_mask {
            return Ok(None);
        }
        let Some(cid) = clip else {
            return Ok(None);
        };
        let source = self
            .plan
            .clips
            .get(cid as usize)
            .and_then(|c| c.mask_source)
            .unwrap_or(cid) as usize;
        if self.clip_cache.get(source).is_some() {
            self.clip_cache.touch(source);
            return Ok(Some(source));
        }
        let clip_bounds = intersect(self.plan.clips[source].bounds, self.strip_rect);
        let pixel_count = (clip_bounds.width as usize)
            .checked_mul(clip_bounds.height as usize)
            .ok_or(CoverageError::Limit("clip mask dimensions overflow"))?;
        let byte_size = pixel_count
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or(CoverageError::Limit("clip mask byte size overflow"))?;
        self.clip_cache.evict_for(source, byte_size)?;
        let mask = self.build_strip_clip_mask(source as u32, clip_bounds)?;
        self.clip_cache.insert(source, mask);
        Ok(Some(source))
    }

    fn build_strip_clip_mask(
        &mut self,
        cid: u32,
        cb: DeviceRect,
    ) -> Result<StripClipMask, CoverageError> {
        let w = cb.width as usize;
        let h = cb.height as usize;
        let mut acc = vec![0u16; w * h];
        let mut tmp: Vec<u16> = Vec::new();
        let mut path_seen = 0u32;
        let mut cur = Some(cid);
        while let Some(id) = cur {
            let clip = &self.plan.clips[id as usize];
            cur = clip.parent;
            let ClipKind::Path {
                subpath_range,
                rule,
            } = clip.kind
            else {
                continue;
            };
            let subs = &self.plan.subpaths[subpath_range.0 as usize..subpath_range.1 as usize];
            path_seen += 1;
            if path_seen == 1 {
                self.fill_clip_envelope(subs, rule, cb, &mut acc)?;
                continue;
            }
            if tmp.is_empty() {
                tmp.resize(w * h, 0);
            } else {
                tmp.fill(0);
            }
            self.fill_clip_envelope(subs, rule, cb, &mut tmp)?;
            intersect_clip_planes(&mut acc, &tmp, self.plan.precision, self.limits)?;
        }
        let max_val = self.plan.precision.max_value();
        let all_opaque = acc.iter().all(|&v| v == max_val);
        Ok(StripClipMask {
            bounds: cb,
            samples: acc,
            all_opaque,
            last_used: 0,
        })
    }

    fn fill_clip_envelope(
        &mut self,
        subs: &[(usize, usize)],
        rule: KernelFillRule,
        cb: DeviceRect,
        dst: &mut [u16],
    ) -> Result<(), CoverageError> {
        let w = cb.width as usize;
        let h = cb.height as usize;
        let (bx, by) = (cb.x as usize, cb.y as usize);
        let page_w = self.plan.grid.width as usize;
        let page_h = self.plan.grid.height as usize;
        let cancel = self.cancel_probe.as_deref();
        let completed = match self.plan.precision {
            CoveragePrecision::U8 => self.raster.fill_cancellable_in(
                &self.plan.points,
                subs,
                page_w,
                page_h,
                rule,
                by..by + h,
                cancel,
                |y, x0, x1, cov| {
                    copy_u8_envelope_row(dst, w, bx, by, h, y, x0, x1, cov);
                },
            ),
            CoveragePrecision::U16 => self.raster.fill_runs_u16_cancellable_in(
                &self.plan.points,
                subs,
                page_w,
                page_h,
                rule,
                by..by + h,
                cancel,
                |y, _x0, _x1, cov, runs| {
                    copy_u16_envelope_row(dst, w, bx, by, h, y, cov, runs);
                    false
                },
            ),
        };
        if !completed {
            return Err(CoverageError::Cancelled);
        }
        Ok(())
    }

    fn emit_path_draw<E>(
        &mut self,
        draw: &PlannedPathDraw,
        sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
    ) -> Result<(), CoverageEmitError<E>> {
        let draw_strip = intersect(draw.bounds, self.strip_rect);
        if draw_strip.width == 0 || draw_strip.height == 0 {
            return Ok(());
        }
        let mask_source = self.ensure_clip_mask(draw.clip, draw.clip_has_mask)?;
        let subs =
            &self.plan.subpaths[draw.subpath_range.0 as usize..draw.subpath_range.1 as usize];
        let row_range =
            (draw_strip.y as usize)..(draw_strip.y as usize + draw_strip.height as usize);
        let clip_x0 = draw_strip.x as usize;
        let clip_x1 = (draw_strip.x as usize) + (draw_strip.width as usize);

        sink(CoverageEvent::BeginDraw {
            operation: draw.operation,
            role: draw.role,
            alpha: draw.alpha,
            blend_mode: draw.blend_mode,
        })
        .map_err(CoverageEmitError::Sink)?;

        let mut sink_err: Option<E> = None;
        let mask_ref = mask_source
            .and_then(|src| self.clip_cache.get(src))
            .filter(|m| !m.all_opaque);
        let page_w = self.plan.grid.width as usize;
        let page_h = self.plan.grid.height as usize;
        let precision = self.plan.precision;
        let cancel = self.cancel_probe.as_deref();
        let row_samples = &mut self.row_samples;

        let completed = match precision {
            CoveragePrecision::U8 => self.raster.fill_runs_cancellable_in(
                &self.plan.points,
                subs,
                page_w,
                page_h,
                draw.rule,
                row_range,
                cancel,
                |y, _first, _last, cov, runs| {
                    if sink_err.is_some() {
                        return false;
                    }
                    if let Err(err) = emit_u8_runs_row(
                        y as u32,
                        clip_x0,
                        clip_x1,
                        cov,
                        runs,
                        mask_ref,
                        row_samples,
                        sink,
                    ) {
                        sink_err = Some(err);
                    }
                    false
                },
            ),
            CoveragePrecision::U16 => self.raster.fill_runs_u16_cancellable_in(
                &self.plan.points,
                subs,
                page_w,
                page_h,
                draw.rule,
                row_range,
                cancel,
                |y, _first, _last, cov, runs| {
                    if sink_err.is_some() {
                        return false;
                    }
                    if let Err(err) = emit_u16_runs_row(
                        y as u32,
                        clip_x0,
                        clip_x1,
                        cov,
                        runs,
                        mask_ref,
                        row_samples,
                        sink,
                    ) {
                        sink_err = Some(err);
                    }
                    false
                },
            ),
        };
        if let Some(err) = sink_err {
            return Err(CoverageEmitError::Sink(err));
        }
        if !completed {
            return Err(CoverageError::Cancelled.into());
        }
        sink(CoverageEvent::EndDraw {
            operation: draw.operation,
        })
        .map_err(CoverageEmitError::Sink)
    }

    fn emit_image_draw<E>(
        &mut self,
        draw: &PlannedImageDraw,
        sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
    ) -> Result<(), CoverageEmitError<E>> {
        let draw_strip = intersect(draw.bounds, self.strip_rect);
        if draw_strip.width == 0 || draw_strip.height == 0 {
            return Ok(());
        }
        let mask_source = self.ensure_clip_mask(draw.clip, draw.clip_has_mask)?;
        let role = if draw.is_stencil {
            CoverageRole::ImageMaskStencil
        } else {
            CoverageRole::Image
        };
        sink(CoverageEvent::BeginDraw {
            operation: draw.operation,
            role,
            alpha: draw.alpha,
            blend_mode: draw.blend_mode,
        })
        .map_err(CoverageEmitError::Sink)?;

        let clip_mask = mask_source
            .and_then(|src| self.clip_cache.get(src))
            .filter(|m| !m.all_opaque);
        let x0 = draw_strip.x as u32;
        let x1 = x0 + draw_strip.width;
        let y0 = draw_strip.y as u32;
        let y1 = y0 + draw_strip.height;
        let span_len = (x1 - x0) as usize;
        let comps = draw.components_per_pixel as usize;
        if draw.is_stencil {
            if self.row_samples.len() < span_len {
                self.row_samples.resize(span_len, 0);
            }
        } else {
            self.img_components.resize(span_len * comps, 0);
            self.img_coverage.resize(span_len, 0);
        }

        for y in y0..y1 {
            if (y - y0) & 0xf == 0 && self.limits.is_cancelled() {
                return Err(CoverageError::Cancelled.into());
            }
            if draw.is_stencil {
                sample_stencil_row(
                    draw,
                    y,
                    x0,
                    x1,
                    clip_mask,
                    self.plan.precision,
                    &mut self.row_samples[..span_len],
                );
                emit_dense_coverage_row(y, x0, &self.row_samples[..span_len], sink)
                    .map_err(CoverageEmitError::Sink)?;
            } else {
                sample_authored_image_row(
                    draw,
                    y,
                    x0,
                    x1,
                    clip_mask,
                    self.plan.precision,
                    &mut self.img_components[..span_len * comps],
                    &mut self.img_coverage[..span_len],
                );
                emit_image_row_slices(
                    y,
                    x0,
                    draw.components_per_pixel,
                    &self.img_components[..span_len * comps],
                    &self.img_coverage[..span_len],
                    sink,
                )
                .map_err(CoverageEmitError::Sink)?;
            }
        }

        sink(CoverageEvent::EndDraw {
            operation: draw.operation,
        })
        .map_err(CoverageEmitError::Sink)
    }

    fn emit_soft_mask<E>(
        &mut self,
        mask_idx: Option<usize>,
        sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
    ) -> Result<(), CoverageEmitError<E>> {
        let Some(mask_idx) = mask_idx else {
            return sink(CoverageEvent::SetSoftMask { mask: None })
                .map_err(CoverageEmitError::Sink);
        };
        let planned = &self.plan.soft_masks[mask_idx];
        let clipped = intersect(planned.bounds, self.strip_rect);
        let outside = soft_mask_outside_value(planned, self.plan.precision);
        if clipped.width == 0 || clipped.height == 0 {
            return sink(CoverageEvent::SetSoftMask {
                mask: Some(SoftMaskStripRef {
                    bounds_px: [0, self.rows.start, 0, self.rows.start],
                    outside,
                    samples: &[],
                }),
            })
            .map_err(CoverageEmitError::Sink);
        }
        let w = clipped.width as usize;
        let h = clipped.height as usize;
        let len = w
            .checked_mul(h)
            .ok_or(CoverageError::Limit("soft mask dimensions overflow"))?;
        if len.saturating_mul(std::mem::size_of::<u16>()) > self.limits.clip_mask_budget_bytes {
            return Err(CoverageError::Limit("soft mask exceeds clip mask budget").into());
        }
        self.soft_mask_buf.clear();
        self.soft_mask_buf.resize(len, 0);
        for draw in &planned.draws {
            self.accumulate_soft_mask_draw(draw, clipped)?;
        }
        if let Some(lut) = planned.transfer.as_ref() {
            apply_transfer_lut(&mut self.soft_mask_buf, lut, self.plan.precision);
        }
        sink(CoverageEvent::SetSoftMask {
            mask: Some(SoftMaskStripRef {
                bounds_px: device_rect_to_px(clipped),
                outside,
                samples: &self.soft_mask_buf,
            }),
        })
        .map_err(CoverageEmitError::Sink)
    }

    fn accumulate_soft_mask_draw(
        &mut self,
        draw: &PlannedPathDraw,
        target: DeviceRect,
    ) -> Result<(), CoverageError> {
        let area = intersect(draw.bounds, target);
        if area.width == 0 || area.height == 0 {
            return Ok(());
        }
        let mask_source = self.ensure_clip_mask(draw.clip, draw.clip_has_mask)?;
        let clip_mask = mask_source
            .and_then(|src| self.clip_cache.get(src))
            .filter(|m| !m.all_opaque);
        let subs =
            &self.plan.subpaths[draw.subpath_range.0 as usize..draw.subpath_range.1 as usize];
        let row_range = (area.y as usize)..(area.y as usize + area.height as usize);
        let page_w = self.plan.grid.width as usize;
        let page_h = self.plan.grid.height as usize;
        let precision = self.plan.precision;
        let alpha_q = match precision {
            CoveragePrecision::U8 => ((u32::from(draw.alpha) * 255 + 32_767) / 65_535) as u16,
            CoveragePrecision::U16 => draw.alpha,
        };
        let buf = &mut self.soft_mask_buf;
        let cancel = self.cancel_probe.as_deref();
        let completed = match precision {
            CoveragePrecision::U8 => self.raster.fill_cancellable_in(
                &self.plan.points,
                subs,
                page_w,
                page_h,
                draw.rule,
                row_range,
                cancel,
                |y, x0, x1, cov| {
                    blend_soft_mask_u8_row(buf, target, area, clip_mask, alpha_q, y, x0, x1, cov);
                },
            ),
            CoveragePrecision::U16 => self.raster.fill_runs_u16_cancellable_in(
                &self.plan.points,
                subs,
                page_w,
                page_h,
                draw.rule,
                row_range,
                cancel,
                |y, _x0, _x1, cov, runs| {
                    blend_soft_mask_u16_row(buf, target, area, clip_mask, alpha_q, y, cov, runs);
                    false
                },
            ),
        };
        if !completed {
            return Err(CoverageError::Cancelled);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Flat row conversion, clip intersection, and soft-mask helpers
// ---------------------------------------------------------------------------

fn intersect_clip_planes(
    acc: &mut [u16],
    tmp: &[u16],
    precision: CoveragePrecision,
    limits: &CoverageLimits,
) -> Result<(), CoverageError> {
    for (idx, (a, &t)) in acc.iter_mut().zip(tmp).enumerate() {
        if idx & 0xffff == 0 && limits.is_cancelled() {
            return Err(CoverageError::Cancelled);
        }
        *a = mul_precision(*a, t, precision);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_u8_envelope_row(
    dst: &mut [u16],
    w: usize,
    bx: usize,
    by: usize,
    h: usize,
    y: usize,
    x0: usize,
    x1: usize,
    cov: &[u8],
) {
    if y < by || y >= by + h {
        return;
    }
    let ly = y - by;
    let lx0 = x0.max(bx);
    let lx1 = x1.min(bx + w - 1);
    if lx0 > lx1 {
        return;
    }
    let dst_row = &mut dst[ly * w + (lx0 - bx)..=ly * w + (lx1 - bx)];
    for (out, &src) in dst_row.iter_mut().zip(&cov[lx0..=lx1]) {
        *out = u16::from(src);
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_u16_envelope_row(
    dst: &mut [u16],
    w: usize,
    bx: usize,
    by: usize,
    h: usize,
    y: usize,
    cov: &[u16],
    runs: &[CovRunU16],
) {
    if y < by || y >= by + h {
        return;
    }
    let ly = y - by;
    let row_base = ly * w;
    for run in runs {
        let rx0 = (run.x0 as usize).max(bx);
        let rx1 = (run.x1 as usize).min(bx + w);
        if rx0 >= rx1 {
            continue;
        }
        let target = &mut dst[row_base + (rx0 - bx)..row_base + (rx1 - bx)];
        match run.fill {
            Some(val) => target.fill(val),
            None => target.copy_from_slice(&cov[rx0..rx1]),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_u8_runs_row<E>(
    y: u32,
    clip_x0: usize,
    clip_x1: usize,
    cov: &[u8],
    runs: &[CovRun],
    clip_mask: Option<&StripClipMask>,
    scratch: &mut [u16],
    sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
) -> Result<(), E> {
    if let Some(mask) = clip_mask {
        return emit_masked_u8_row(y, clip_x0, clip_x1, cov, runs, mask, scratch, sink);
    }
    let mut out_runs: Vec<CoverageRun<'_>> = Vec::with_capacity(runs.len());
    let mut scratch_pos = 0usize;
    let mut sample_ranges: Vec<(u32, usize, usize)> = Vec::new();
    for run in runs {
        let rx0 = (run.x0 as usize).max(clip_x0);
        let rx1 = (run.x1 as usize).min(clip_x1);
        if rx0 >= rx1 {
            continue;
        }
        if let Some(fill) = run.fill {
            if fill != 0 {
                out_runs.push(CoverageRun::Solid {
                    x0: rx0 as u32,
                    x1: rx1 as u32,
                    coverage: u16::from(fill),
                });
            }
            continue;
        }
        collect_nonzero_u8_spans(
            &cov[rx0..rx1],
            rx0 as u32,
            scratch,
            &mut scratch_pos,
            &mut sample_ranges,
        );
    }
    emit_combined_runs(y, &mut out_runs, &sample_ranges, scratch, sink)
}

fn collect_nonzero_u8_spans(
    slice: &[u8],
    base_x: u32,
    scratch: &mut [u16],
    scratch_pos: &mut usize,
    ranges: &mut Vec<(u32, usize, usize)>,
) {
    let mut i = 0usize;
    while i < slice.len() {
        while i < slice.len() && slice[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < slice.len() && slice[i] != 0 {
            i += 1;
        }
        if i > start {
            let dst_start = *scratch_pos;
            for &b in &slice[start..i] {
                scratch[*scratch_pos] = u16::from(b);
                *scratch_pos += 1;
            }
            ranges.push((base_x + start as u32, dst_start, *scratch_pos));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_u16_runs_row<E>(
    y: u32,
    clip_x0: usize,
    clip_x1: usize,
    cov: &[u16],
    runs: &[CovRunU16],
    clip_mask: Option<&StripClipMask>,
    scratch: &mut [u16],
    sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
) -> Result<(), E> {
    if let Some(mask) = clip_mask {
        return emit_masked_u16_row(y, clip_x0, clip_x1, cov, runs, mask, scratch, sink);
    }
    let mut out_runs: Vec<CoverageRun<'_>> = Vec::with_capacity(runs.len());
    for run in runs {
        let rx0 = (run.x0 as usize).max(clip_x0);
        let rx1 = (run.x1 as usize).min(clip_x1);
        if rx0 >= rx1 {
            continue;
        }
        if let Some(fill) = run.fill {
            if fill != 0 {
                out_runs.push(CoverageRun::Solid {
                    x0: rx0 as u32,
                    x1: rx1 as u32,
                    coverage: fill,
                });
            }
            continue;
        }
        push_nonzero_u16_spans(&cov[rx0..rx1], rx0 as u32, &mut out_runs);
    }
    if out_runs.is_empty() {
        return Ok(());
    }
    sink(CoverageEvent::CoverageRow(CoverageRow {
        y,
        runs: &out_runs,
    }))
}

fn push_nonzero_u16_spans<'a>(slice: &'a [u16], base_x: u32, out: &mut Vec<CoverageRun<'a>>) {
    let mut i = 0usize;
    while i < slice.len() {
        while i < slice.len() && slice[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < slice.len() && slice[i] != 0 {
            i += 1;
        }
        if i > start {
            out.push(CoverageRun::Samples {
                x0: base_x + start as u32,
                samples: &slice[start..i],
            });
        }
    }
}

fn emit_combined_runs<E>(
    y: u32,
    solid_runs: &mut Vec<CoverageRun<'_>>,
    sample_ranges: &[(u32, usize, usize)],
    scratch: &[u16],
    sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let mut combined: Vec<CoverageRun<'_>> =
        Vec::with_capacity(solid_runs.len() + sample_ranges.len());
    for run in solid_runs.drain(..) {
        combined.push(run);
    }
    for &(x0, s0, s1) in sample_ranges {
        combined.push(CoverageRun::Samples {
            x0,
            samples: &scratch[s0..s1],
        });
    }
    if combined.is_empty() {
        return Ok(());
    }
    combined.sort_unstable_by_key(|run| match *run {
        CoverageRun::Solid { x0, .. } | CoverageRun::Samples { x0, .. } => x0,
    });
    sink(CoverageEvent::CoverageRow(CoverageRow {
        y,
        runs: &combined,
    }))
}

#[allow(clippy::too_many_arguments)]
fn emit_masked_u8_row<E>(
    y: u32,
    clip_x0: usize,
    clip_x1: usize,
    cov: &[u8],
    runs: &[CovRun],
    mask: &StripClipMask,
    scratch: &mut [u16],
    sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let width = clip_x1.saturating_sub(clip_x0);
    let row = &mut scratch[..width];
    row.fill(0);
    for run in runs {
        let rx0 = (run.x0 as usize).max(clip_x0);
        let rx1 = (run.x1 as usize).min(clip_x1);
        for x in rx0..rx1 {
            let geom = match run.fill {
                Some(b) => u16::from(b),
                None => u16::from(cov[x]),
            };
            row[x - clip_x0] = mul_u8(geom, mask.sample(x, y as usize));
        }
    }
    emit_dense_coverage_row(y, clip_x0 as u32, row, sink)
}

#[allow(clippy::too_many_arguments)]
fn emit_masked_u16_row<E>(
    y: u32,
    clip_x0: usize,
    clip_x1: usize,
    cov: &[u16],
    runs: &[CovRunU16],
    mask: &StripClipMask,
    scratch: &mut [u16],
    sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let width = clip_x1.saturating_sub(clip_x0);
    let row = &mut scratch[..width];
    row.fill(0);
    for run in runs {
        let rx0 = (run.x0 as usize).max(clip_x0);
        let rx1 = (run.x1 as usize).min(clip_x1);
        for x in rx0..rx1 {
            let geom = run.fill.unwrap_or(cov[x]);
            row[x - clip_x0] = mul_u16(geom, mask.sample(x, y as usize));
        }
    }
    emit_dense_coverage_row(y, clip_x0 as u32, row, sink)
}

fn emit_dense_coverage_row<E>(
    y: u32,
    base_x: u32,
    row: &[u16],
    sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let mut runs: Vec<CoverageRun<'_>> = Vec::new();
    push_nonzero_u16_spans(row, base_x, &mut runs);
    if runs.is_empty() {
        return Ok(());
    }
    sink(CoverageEvent::CoverageRow(CoverageRow { y, runs: &runs }))
}

fn soft_mask_outside_value(planned: &PlannedSoftMask, precision: CoveragePrecision) -> u16 {
    let base = match planned.kind {
        MaskKind::Alpha | MaskKind::Luminosity => 0.0f32,
        MaskKind::LuminosityBc { backdrop } => {
            let r = f32::from(backdrop[0]) / 255.0;
            let g = f32::from(backdrop[1]) / 255.0;
            let b = f32::from(backdrop[2]) / 255.0;
            (0.30 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0)
        }
    };
    let mut val = match precision {
        CoveragePrecision::U8 => (base * 255.0 + 0.5) as u16,
        CoveragePrecision::U16 => (f64::from(base) * 65_535.0 + 0.5) as u16,
    };
    if let Some(lut) = planned.transfer.as_ref() {
        let mut one = [val];
        apply_transfer_lut(&mut one, lut, precision);
        val = one[0];
    }
    val
}

fn apply_transfer_lut(samples: &mut [u16], lut: &TransferLut, precision: CoveragePrecision) {
    match precision {
        CoveragePrecision::U8 => {
            for s in samples {
                let idx = (*s as usize).min(255);
                *s = u16::from(lut[idx]);
            }
        }
        CoveragePrecision::U16 => {
            for s in samples {
                let idx = ((u32::from(*s) * 255 + 32_767) / 65_535).min(255) as usize;
                *s = u16::from(lut[idx]) * 257;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_soft_mask_u8_row(
    buf: &mut [u16],
    target: DeviceRect,
    area: DeviceRect,
    clip_mask: Option<&StripClipMask>,
    alpha_q: u16,
    y: usize,
    x0: usize,
    x1: usize,
    cov: &[u8],
) {
    let ay0 = area.y as usize;
    let ay1 = ay0 + area.height as usize;
    if y < ay0 || y >= ay1 {
        return;
    }
    let ly = y.saturating_sub(target.y as usize);
    let w = target.width as usize;
    let rx0 = x0.max(area.x as usize);
    let rx1 = x1.min(area.x as usize + area.width as usize - 1);
    if rx0 > rx1 {
        return;
    }
    for (offset, &cov_byte) in cov[rx0..=rx1].iter().enumerate() {
        let x = rx0 + offset;
        let mut src = mul_u8(u16::from(cov_byte), alpha_q);
        if let Some(mask) = clip_mask {
            src = mul_u8(src, mask.sample(x, y));
        }
        let idx = ly * w + (x - target.x as usize);
        let inv = 255u16.saturating_sub(src);
        buf[idx] = src.saturating_add(mul_u8(buf[idx], inv)).min(255);
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_soft_mask_u16_row(
    buf: &mut [u16],
    target: DeviceRect,
    area: DeviceRect,
    clip_mask: Option<&StripClipMask>,
    alpha_q: u16,
    y: usize,
    cov: &[u16],
    runs: &[CovRunU16],
) {
    let ay0 = area.y as usize;
    let ay1 = ay0 + area.height as usize;
    if y < ay0 || y >= ay1 {
        return;
    }
    let ly = y.saturating_sub(target.y as usize);
    let w = target.width as usize;
    let ax0 = area.x as usize;
    let ax1 = ax0 + area.width as usize;
    for run in runs {
        let rx0 = (run.x0 as usize).max(ax0);
        let rx1 = (run.x1 as usize).min(ax1);
        if rx0 >= rx1 {
            continue;
        }
        for (offset, &cov_val) in cov[rx0..rx1].iter().enumerate() {
            let x = rx0 + offset;
            let geom = run.fill.unwrap_or(cov_val);
            let mut src = mul_u16(geom, alpha_q);
            if let Some(mask) = clip_mask {
                src = mul_u16(src, mask.sample(x, y));
            }
            let idx = ly * w + (x - target.x as usize);
            let inv = 65_535u16.saturating_sub(src);
            buf[idx] = src.saturating_add(mul_u16(buf[idx], inv));
        }
    }
}

// ---------------------------------------------------------------------------
// Authored-space image sampling (post-/Decode, pre-color-conversion)
// ---------------------------------------------------------------------------

#[inline]
fn read_bits_be(data: &[u8], bit: usize, bits: usize) -> u32 {
    if bit.is_multiple_of(8) {
        match bits {
            8 => return data.get(bit / 8).copied().unwrap_or(0) as u32,
            16 => {
                let i = bit / 8;
                let hi = data.get(i).copied().unwrap_or(0) as u32;
                let lo = data.get(i + 1).copied().unwrap_or(0) as u32;
                return (hi << 8) | lo;
            }
            _ => {}
        }
    }
    let mut v = 0u32;
    for i in 0..bits {
        let b = bit + i;
        let shift = 7 - (b % 8);
        let bitval = data.get(b / 8).map_or(0, |byte| (byte >> shift) & 1);
        v = (v << 1) | u32::from(bitval);
    }
    v
}

#[inline]
fn clamp_texel(v: i64, limit: u32) -> u32 {
    if limit == 0 {
        return 0;
    }
    v.clamp(0, i64::from(limit) - 1) as u32
}

#[inline]
fn image_row_bits(width: u32, components: usize, bpc: u8) -> usize {
    (width as usize)
        .saturating_mul(components)
        .saturating_mul(bpc as usize)
        .div_ceil(8)
        .saturating_mul(8)
}

/// Lower a semantic text run into its text-space matrix (with horizontal scale
/// folded in) and positioned glyphs matching `content::lower`.
fn lower_text_run_to_glyphs(
    run: &TextRun,
    font: &SemFont,
) -> (Matrix, Vec<crate::page_ir::PlacedGlyph>) {
    let th_raw = run.horizontal_scale / 100.0;
    let folded_th = if th_raw.is_normal() { th_raw } else { 1.0 };
    let transform = if folded_th == 1.0 {
        run.text_matrix
    } else {
        Matrix::scale(folded_th, 1.0).then(run.text_matrix)
    };
    let th = th_raw / folded_th;
    let fs = run.font_size;
    let vertical = font.metrics.is_vertical();
    let mut cursor = 0.0f64;
    let mut out = Vec::new();
    for el in run.elements.iter() {
        match el {
            TextElement::Show(bytes) => {
                place_shown_glyphs(run, font, bytes, fs, th, vertical, &mut cursor, &mut out)
            }
            TextElement::Adjust(n) => {
                cursor += if vertical {
                    -n / 1000.0 * fs
                } else {
                    -n / 1000.0 * fs * th
                };
            }
        }
    }
    (transform, out)
}

#[allow(clippy::too_many_arguments)]
fn place_shown_glyphs(
    run: &TextRun,
    font: &SemFont,
    bytes: &[u8],
    fs: f64,
    th: f64,
    vertical: bool,
    cursor: &mut f64,
    out: &mut Vec<crate::page_ir::PlacedGlyph>,
) {
    for dc in font.metrics.decode(bytes) {
        let word = if dc.word_space { run.word_spacing } else { 0.0 };
        if let Some(vp) = vertical.then(|| font.metrics.vertical(dc.cid)).flatten() {
            let (vx, vy) = vp.origin;
            out.push(crate::page_ir::PlacedGlyph {
                glyph: font.glyph_map.gid(dc.cid),
                x: -(vx as f64) / 1000.0 * fs * th,
                y: *cursor + run.rise - (vy as f64) / 1000.0 * fs,
            });
            *cursor += vp.advance as f64 / 1000.0 * fs + run.char_spacing + word;
        } else {
            out.push(crate::page_ir::PlacedGlyph {
                glyph: font.glyph_map.gid(dc.cid),
                x: *cursor,
                y: run.rise,
            });
            let w = dc.advance as f64 / 1000.0 * fs;
            *cursor += (w + run.char_spacing + word) * th;
        }
    }
}

#[inline]
fn decode_component(
    raw: u32,
    max_raw: f32,
    pair: Option<[f32; 2]>,
    encoding: AuthoredEncoding,
    component_idx: usize,
) -> u16 {
    let norm = raw as f32 / max_raw;
    match encoding {
        AuthoredEncoding::Indexed => {
            let val = match pair {
                Some([lo, hi]) => lo + norm * (hi - lo),
                None => raw as f32,
            };
            val.round().clamp(0.0, 255.0) as u16
        }
        AuthoredEncoding::Lab => {
            let (default_lo, default_hi) = if component_idx == 0 {
                (0.0, 100.0)
            } else {
                (-128.0, 127.0)
            };
            let [lo, hi] = pair.unwrap_or([default_lo, default_hi]);
            let decoded = lo + norm * (hi - lo);
            let scaled = ((decoded - default_lo) / (default_hi - default_lo)).clamp(0.0, 1.0);
            (f64::from(scaled) * 65_535.0 + 0.5) as u16
        }
        AuthoredEncoding::Normalized => {
            let decoded = match pair {
                Some([lo, hi]) => lo + norm * (hi - lo),
                None => norm,
            }
            .clamp(0.0, 1.0);
            (f64::from(decoded) * 65_535.0 + 0.5) as u16
        }
    }
}

fn sample_mask_plane(plane: &DecodedMaskPlane, u: f64, v: f64) -> f32 {
    if plane.width == 0 || plane.height == 0 {
        return 1.0;
    }
    let row_bits = image_row_bits(plane.width, 1, plane.bpc);
    let max_raw = ((1u64 << plane.bpc) - 1).max(1) as f32;
    let col = clamp_texel((u * f64::from(plane.width)).floor() as i64, plane.width);
    let row = clamp_texel(
        ((1.0 - v) * f64::from(plane.height)).floor() as i64,
        plane.height,
    );
    let bit = (row as usize)
        .saturating_mul(row_bits)
        .saturating_add((col as usize).saturating_mul(plane.bpc as usize));
    let raw = read_bits_be(&plane.samples, bit, plane.bpc as usize) as f32 / max_raw;
    let decoded = match plane.decode.as_deref().and_then(|d| d.first()).copied() {
        Some([lo, hi]) => lo + raw * (hi - lo),
        None => raw,
    }
    .clamp(0.0, 1.0);
    if plane.inverted {
        1.0 - decoded
    } else {
        decoded
    }
}

fn sample_stencil_row(
    draw: &PlannedImageDraw,
    y: u32,
    x0: u32,
    x1: u32,
    clip_mask: Option<&StripClipMask>,
    precision: CoveragePrecision,
    out: &mut [u16],
) {
    let max_q = precision.max_value();
    let row_bits = image_row_bits(draw.width, 1, draw.bpc);
    let max_raw = ((1u64 << draw.bpc) - 1).max(1) as f32;
    let decode_pair = draw.decode.as_deref().and_then(|d| d.first()).copied();
    let py = f64::from(y) + 0.5;
    for (idx, x) in (x0..x1).enumerate() {
        let p = draw.device_to_image.apply(Point {
            x: f64::from(x) + 0.5,
            y: py,
        });
        if !(0.0..1.0).contains(&p.x) || !(0.0..1.0).contains(&p.y) {
            out[idx] = 0;
            continue;
        }
        let col = clamp_texel((p.x * f64::from(draw.width)).floor() as i64, draw.width);
        let row = clamp_texel(
            ((1.0 - p.y) * f64::from(draw.height)).floor() as i64,
            draw.height,
        );
        let bit = (row as usize)
            .saturating_mul(row_bits)
            .saturating_add((col as usize).saturating_mul(draw.bpc as usize));
        let raw = read_bits_be(&draw.samples, bit, draw.bpc as usize) as f32 / max_raw;
        let decoded = match decode_pair {
            Some([lo, hi]) => lo + raw * (hi - lo),
            None => raw,
        }
        .clamp(0.0, 1.0);
        let opacity = 1.0 - decoded;
        let mut cov = (f64::from(opacity) * f64::from(max_q) + 0.5) as u16;
        if let Some(mask) = clip_mask {
            cov = mul_precision(cov, mask.sample(x as usize, y as usize), precision);
        }
        out[idx] = cov;
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_authored_image_row(
    draw: &PlannedImageDraw,
    y: u32,
    x0: u32,
    x1: u32,
    clip_mask: Option<&StripClipMask>,
    precision: CoveragePrecision,
    out_components: &mut [u16],
    out_coverage: &mut [u16],
) {
    let comps = draw.components_per_pixel as usize;
    let row_bits = image_row_bits(draw.width, comps, draw.bpc);
    let max_raw = ((1u64 << draw.bpc) - 1).max(1) as f32;
    let max_q = precision.max_value();
    let py = f64::from(y) + 0.5;
    let mut raw_buf = [0u32; 32];
    let use_bilinear = draw.interpolate && draw.encoding != AuthoredEncoding::Indexed;

    for (idx, x) in (x0..x1).enumerate() {
        let p = draw.device_to_image.apply(Point {
            x: f64::from(x) + 0.5,
            y: py,
        });
        if !(0.0..1.0).contains(&p.x) || !(0.0..1.0).contains(&p.y) {
            out_coverage[idx] = 0;
            continue;
        }
        let col = clamp_texel((p.x * f64::from(draw.width)).floor() as i64, draw.width);
        let row = clamp_texel(
            ((1.0 - p.y) * f64::from(draw.height)).floor() as i64,
            draw.height,
        );
        read_texel_raw(draw, row_bits, col, row, &mut raw_buf[..comps]);
        let dst = &mut out_components[idx * comps..(idx + 1) * comps];
        if use_bilinear {
            sample_bilinear_components(draw, row_bits, max_raw, p.x, p.y, dst);
        } else {
            for c in 0..comps {
                let pair = draw.decode.as_deref().and_then(|d| d.get(c)).copied();
                dst[c] = decode_component(raw_buf[c], max_raw, pair, draw.encoding, c);
            }
        }
        let opacity = sample_image_opacity(draw.opacity.as_ref(), p.x, p.y, &raw_buf[..comps]);
        let mut cov = (f64::from(opacity) * f64::from(max_q) + 0.5) as u16;
        if let Some(mask) = clip_mask {
            cov = mul_precision(cov, mask.sample(x as usize, y as usize), precision);
        }
        out_coverage[idx] = cov;
    }
}

fn read_texel_raw(draw: &PlannedImageDraw, row_bits: usize, col: u32, row: u32, out: &mut [u32]) {
    let comps = out.len();
    let bpc = draw.bpc as usize;
    let base_bit = (row as usize)
        .saturating_mul(row_bits)
        .saturating_add((col as usize).saturating_mul(comps).saturating_mul(bpc));
    for (c, slot) in out.iter_mut().enumerate() {
        *slot = read_bits_be(&draw.samples, base_bit + c * bpc, bpc);
    }
}

fn sample_bilinear_components(
    draw: &PlannedImageDraw,
    row_bits: usize,
    max_raw: f32,
    u: f64,
    v: f64,
    dst: &mut [u16],
) {
    let fx = u * f64::from(draw.width) - 0.5;
    let fy = (1.0 - v) * f64::from(draw.height) - 0.5;
    let x0 = fx.floor() as i64;
    let y0 = fy.floor() as i64;
    let wx = (fx - x0 as f64).clamp(0.0, 1.0);
    let wy = (fy - y0 as f64).clamp(0.0, 1.0);
    let c0 = clamp_texel(x0, draw.width);
    let c1 = clamp_texel(x0 + 1, draw.width);
    let r0 = clamp_texel(y0, draw.height);
    let r1 = clamp_texel(y0 + 1, draw.height);
    let comps = dst.len();
    let (mut t00, mut t10, mut t01, mut t11) = ([0u32; 32], [0u32; 32], [0u32; 32], [0u32; 32]);
    read_texel_raw(draw, row_bits, c0, r0, &mut t00[..comps]);
    read_texel_raw(draw, row_bits, c1, r0, &mut t10[..comps]);
    read_texel_raw(draw, row_bits, c0, r1, &mut t01[..comps]);
    read_texel_raw(draw, row_bits, c1, r1, &mut t11[..comps]);
    for c in 0..comps {
        let pair = draw.decode.as_deref().and_then(|d| d.get(c)).copied();
        let v00 = f64::from(decode_component(t00[c], max_raw, pair, draw.encoding, c));
        let v10 = f64::from(decode_component(t10[c], max_raw, pair, draw.encoding, c));
        let v01 = f64::from(decode_component(t01[c], max_raw, pair, draw.encoding, c));
        let v11 = f64::from(decode_component(t11[c], max_raw, pair, draw.encoding, c));
        let top = v00 * (1.0 - wx) + v10 * wx;
        let bot = v01 * (1.0 - wx) + v11 * wx;
        dst[c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 65_535.0) as u16;
    }
}

fn sample_image_opacity(
    opacity: Option<&PlannedImageOpacity>,
    u: f64,
    v: f64,
    raw_components: &[u32],
) -> f32 {
    let Some(opacity) = opacity else {
        return 1.0;
    };
    match opacity {
        PlannedImageOpacity::SoftMask(plane) | PlannedImageOpacity::StencilMask(plane) => {
            sample_mask_plane(plane, u, v)
        }
        PlannedImageOpacity::ColorKey(ranges) => {
            let masked = !ranges.is_empty()
                && ranges.len() == raw_components.len()
                && raw_components
                    .iter()
                    .zip(ranges.iter())
                    .all(|(&val, &[lo, hi])| val >= lo && val <= hi);
            if masked { 0.0 } else { 1.0 }
        }
        PlannedImageOpacity::InDataAlpha {
            width,
            height,
            samples,
        } => {
            if *width == 0 || *height == 0 {
                return 1.0;
            }
            let col = clamp_texel((u * f64::from(*width)).floor() as i64, *width);
            let row = clamp_texel(((1.0 - v) * f64::from(*height)).floor() as i64, *height);
            let idx = row as usize * *width as usize + col as usize;
            samples.get(idx).copied().unwrap_or(255) as f32 / 255.0
        }
    }
}

fn emit_image_row_slices<E>(
    y: u32,
    base_x: u32,
    components_per_pixel: u8,
    components: &[u16],
    coverage: &[u16],
    sink: &mut impl FnMut(CoverageEvent<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let comps = components_per_pixel as usize;
    let mut i = 0usize;
    while i < coverage.len() {
        while i < coverage.len() && coverage[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < coverage.len() && coverage[i] != 0 {
            i += 1;
        }
        if i > start {
            sink(CoverageEvent::ImageRow(ImageRowSlice {
                y,
                x0: base_x + start as u32,
                len: (i - start) as u32,
                components_per_pixel,
                components: &components[start * comps..i * comps],
                coverage: &coverage[start..i],
            }))?;
        }
    }
    Ok(())
}
