//! General native plate separation renderer backed by `exprim_core::inspect` and
//! `exprim_core::print_ir::coverage`.
//!
//! This renderer consumes analytic `u16` strip coverage spans, clip masks,
//! glyph outlines, authored-space decoded image rows, shadings, transparency
//! groups, and soft masks from `exprim`, while owning ink channel identity,
//! overprint/OPM semantics, ICC color conversion via `color-cmm`, bounded
//! N-channel compositing, and per-pixel draw-stack attribution.
//!
//! Any PDF feature outside the supported set fails closed with
//! [`NativePlateError::Unsupported`] during [`NativePagePlates::prepare`] /
//! [`NativePagePlates::prepare_with_options`] before any raster allocation or
//! output publication.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use exprim_color::cie::{IccD50, Lab, WhitePoint, Xyz};
use exprim_color::cmm::{
    ColorManagementModule, Intent, Options, Transform, builtin, production_backend,
};
use exprim_color::icc::{Limits as IccLimits, Profile};
use exprim_core::inspect::{
    content::{SemColor, SemanticOp},
    document::{DocumentSnapshot, PageIndex, ParseContext},
    function::Function,
    geom::{Matrix, Point},
    object::PdfObject,
    page_ir::BlendMode,
};
use exprim_core::page_ir::MaskKind;
use exprim_core::print_ir::{
    ColorSpaceDeclaration, PdfRenderingIntent, PrintDraw, PrintInspectionError, PrintOperationRef,
    PrintPatternKind, PrintRetentionLimits, RetainedColorSpace, RetainedPagePrint,
    capture_page_print,
    coverage::{
        CoverageEmitError, CoverageError, CoverageEvent, CoverageLimits, CoveragePrecision,
        CoverageRole, CoverageRow, CoverageRun, ImageRowSlice, PageCoveragePlan,
        SharedFontProgramCache, SoftMaskStripRef,
    },
    inspect_document_print,
};
use sha2::{Digest, Sha256};

use crate::ObjectRef;
use crate::plates::{
    InkPaint, PROCESS_PLANES, PaintMode, PlateBlendMode, PlateError, PlateGroupStack, PlateLayout,
    PlateStrip, StripSoftMask, mul_u16,
};

const PROCESS_NAMES: [&str; PROCESS_PLANES] = ["Cyan", "Magenta", "Yellow", "Black"];
const MAX_PAGE_PIXELS: u64 = 64_000_000;
const MAX_INDEXED_LOOKUP_BYTES: usize = 256 * 32;

/// Failure of a native plate preparation, strip render, or pixel trace.
#[derive(Debug, thiserror::Error)]
pub enum NativePlateError {
    /// The page or an operation uses a feature outside the supported set.
    #[error("unsupported print feature at operation {operation:?}: {reason}")]
    Unsupported {
        /// Semantic operation index for unsupported draws.
        operation: Option<usize>,
        /// Short static description of the refused feature.
        reason: &'static str,
    },
    /// Exprim print capture or retention failed.
    #[error(transparent)]
    Print(#[from] PrintInspectionError),
    /// Exprim coverage preparation or emission failed.
    #[error(transparent)]
    Coverage(#[from] CoverageError),
    /// The underlying plate strip or group stack refused the request.
    #[error(transparent)]
    Plate(#[from] PlateError),
}

/// Optional color-management and resource configuration for native plates.
pub struct NativePlateOptions<'a> {
    /// Destination press CMYK ICC profile for converting non-CMYK paints and
    /// images (DeviceRGB, CalRGB, CalGray, Lab, ICCBased). When `None`, the
    /// document's first embedded PDF/X CMYK OutputIntent profile is used if
    /// present; otherwise non-CMYK color conversion fails closed with
    /// [`NativePlateError::Unsupported`].
    pub destination_press_icc: Option<&'a Profile<'a>>,
    /// Color management module used to compile ICC transforms. Defaults to
    /// [`exprim_color::cmm::production_backend`].
    pub cmm: &'a dyn ColorManagementModule,
    /// Enable black-point compensation on compiled ICC transforms.
    pub bpc: bool,
    /// Honor PDF resource `/DefaultGray`, `/DefaultRGB`, and `/DefaultCMYK`
    /// scoped substitutions when a conversion target is available.
    pub allow_device_default_substitution: bool,
    /// Render PDF `/Separation /All` registration marks onto every plate on the
    /// page per ISO 32000-1 §8.6.6.4 (`true` by default). Set `false` to refuse
    /// `/All` with [`NativePlateError::Unsupported`].
    pub allow_registration_all: bool,
    /// Optional document-scoped font cache shared across pages.
    pub font_cache: Option<&'a SharedFontProgramCache>,
    /// Resource ceilings forwarded to [`PageCoveragePlan`].
    pub coverage_limits: CoverageLimits,
}

impl Default for NativePlateOptions<'_> {
    fn default() -> Self {
        Self {
            destination_press_icc: None,
            cmm: production_backend(),
            bpc: false,
            allow_device_default_substitution: false,
            allow_registration_all: true,
            font_cache: None,
            coverage_limits: CoverageLimits::default(),
        }
    }
}

impl std::fmt::Debug for NativePlateOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativePlateOptions")
            .field(
                "destination_press_icc",
                &self.destination_press_icc.map(Profile::hash),
            )
            .field("bpc", &self.bpc)
            .field(
                "allow_device_default_substitution",
                &self.allow_device_default_substitution,
            )
            .field("allow_registration_all", &self.allow_registration_all)
            .field("font_cache", &self.font_cache.is_some())
            .field("coverage_limits", &self.coverage_limits)
            .finish()
    }
}

/// One draw operation that contributed nonzero clipped coverage to a traced
/// pixel returned by [`NativePagePlates::trace_pixel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixelDrawContribution {
    /// Stable operation reference matching `exprim_core::print_ir::PrintDraw::operation`.
    pub operation: PrintOperationRef,
    /// Sub-paint role within the operation (fill, stroke, text, image, shading).
    pub role: CoverageRole,
    /// Effective coverage applied at the traced pixel (`0..=65535`), combining
    /// geometric coverage, clip mask, graphics-state alpha, and soft mask.
    pub effective_coverage: u16,
    /// Active paint/overprint mode for this draw.
    pub mode: PaintMode,
    /// Active PDF blend mode for this draw.
    pub blend_mode: PlateBlendMode,
    /// Authored PDF color space family name (e.g. `"DeviceCMYK"`, `"Separation"`).
    pub color_space_family: String,
    /// Source content stream indirect object, if known.
    pub stream_object: Option<ObjectRef>,
    /// Indirect resource object (image, font, shading), if known.
    pub resource_object: Option<ObjectRef>,
    /// Process CMYK ink contribution when determinable at this pixel.
    pub process_cmyk: Option<[u16; 4]>,
    /// Spot colorant names touched by this draw.
    pub spot_names: Vec<String>,
}

/// Backward-compatible alias preserving existing callers of `RectanglePlates`.
pub type RectanglePlates = NativePagePlates;

/// Prepared, immutable, thread-safe (`Send + Sync`) native separations for one page.
///
/// Allocates no output raster; strips are rendered deterministically on demand.
#[derive(Debug, Clone)]
pub struct NativePagePlates {
    inner: Arc<PreparedPageInner>,
}

const fn _assert_send_sync<T: Send + Sync>() {}
const _: () = _assert_send_sync::<NativePagePlates>();

#[derive(Debug)]
struct PreparedPageInner {
    width: u32,
    height: u32,
    spots: Vec<String>,
    plate_names: Vec<String>,
    plan: PageCoveragePlan,
    coverage_limits: CoverageLimits,
    draws: HashMap<PrintOperationRef, PreparedDraw>,
    luminosity_mask_scale: Option<LuminosityMaskAdjust>,
}

#[derive(Debug, Clone, Copy)]
struct LuminosityMaskAdjust {
    draw_lum: f32,
    backdrop_lum: f32,
}

#[derive(Debug)]
struct PreparedDraw {
    stream_object: Option<ObjectRef>,
    resource_object: Option<ObjectRef>,
    fill: Option<PreparedSubPaint>,
    stroke: Option<PreparedSubPaint>,
    image: Option<PreparedImagePaint>,
    shading: Option<PreparedShadingPaint>,
}

#[derive(Debug)]
struct PreparedSubPaint {
    paint: ResolvedPaint,
    mode: PaintMode,
    color_space_family: String,
    spot_names: Vec<String>,
}

#[derive(Debug)]
struct PreparedImagePaint {
    space: ResolvedImageSpace,
    mode: PaintMode,
    color_space_family: String,
    spot_names: Vec<String>,
}

#[derive(Debug)]
struct PreparedShadingPaint {
    shading: ResolvedShading,
    mode: PaintMode,
    color_space_family: String,
    spot_names: Vec<String>,
}

#[derive(Debug, Clone)]
enum ResolvedPaint {
    /// DeviceCMYK (eligible for OPM=1 zero-preservation when `device_cmyk`).
    Process { cmyk: [u16; 4], device_cmyk: bool },
    /// DeviceGray (`k = 65535 - g`): knocks out all planes in Knockout mode,
    /// updates only Black plane in Overprint0 / Overprint1.
    DeviceGray(u16),
    /// Named separation/DeviceN channels mapped to destination plane indices.
    Named(Vec<(usize, u16)>),
    /// `/Separation /All` registration colorant painted to every plate (ISO 32000-1 §8.6.6.4).
    All(u16),
    /// `/Separation /None` guaranteed no-op per ISO 32000-1 §8.6.6.4.
    Noop,
    /// PatternType 2 shading fill/stroke evaluated in authored color space.
    Shading(Box<ResolvedShading>),
}

#[derive(Clone)]
struct SharedTransform(Arc<Transform>);

impl std::fmt::Debug for SharedTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SharedTransform")
            .field(&self.0.provenance)
            .finish()
    }
}

#[derive(Debug)]
enum ResolvedImageSpace {
    DeviceCmyk {
        device_cmyk: bool,
    },
    DeviceGray,
    Named {
        /// Destination plane index per source component (`None` for `/None`).
        channel_planes: Vec<Option<usize>>,
        /// Total number of source components expected per pixel.
        components: usize,
    },
    Indexed {
        entries: Vec<IndexedEntry>,
        /// True when the base space is `DeviceCMYK` (eligible for OPM=1).
        device_cmyk: bool,
        /// True when the base space is `DeviceGray`.
        is_gray: bool,
        /// Destination planes touched across entries (for Named base spaces).
        named_planes: Vec<usize>,
    },
    IccToPress {
        transform: SharedTransform,
        in_channels: usize,
        device_cmyk: bool,
    },
    CalibratedToPress {
        spec: CalibratedSpec,
        lab_to_press: SharedTransform,
    },
    All,
    Noop,
}

#[derive(Debug, Clone)]
enum IndexedEntry {
    Process([u16; 4]),
    Gray(u16),
    Named(Vec<(usize, u16)>),
    All(u16),
    Noop,
}

#[derive(Debug, Clone)]
enum CalibratedSpec {
    CalGray {
        white: [f64; 3],
        gamma: f64,
    },
    CalRgb {
        white: [f64; 3],
        gamma: [f64; 3],
        matrix: [f64; 9],
    },
    Lab {
        white: [f64; 3],
        range: [f64; 4],
        /// When true, incoming `u16` components are already encoded as
        /// `L* in [0,100]` and `a*, b* in [-128,127]` (from `ImageRowSlice`).
        from_image_u16: bool,
    },
}

#[derive(Debug, Clone)]
struct ResolvedShading {
    kind: ShadingGeometry,
    device_to_shading: Matrix,
    domain: [f32; 4],
    extend: [bool; 2],
    functions: Vec<Function>,
    output_space: ShadingOutputSpace,
}

#[derive(Debug, Clone)]
enum ShadingGeometry {
    FunctionBased {
        shading_to_domain: Matrix,
    },
    Axial {
        x0: f64,
        y0: f64,
        dx: f64,
        dy: f64,
        denom: f64,
    },
    Radial {
        x0: f64,
        y0: f64,
        r0: f64,
        dx: f64,
        dy: f64,
        dr: f64,
    },
}

#[derive(Debug, Clone)]
enum ShadingOutputSpace {
    DeviceCmyk {
        device_cmyk: bool,
    },
    DeviceGray,
    Named {
        channel_planes: Vec<Option<usize>>,
        components: usize,
    },
    IccToPress {
        transform: SharedTransform,
        in_channels: usize,
    },
    CalibratedToPress {
        spec: CalibratedSpec,
        lab_to_press: SharedTransform,
    },
    All,
    Noop,
}

impl NativePagePlates {
    /// Prepare native separations for `page` at `dpi` using default options
    /// (automatic PDF/X embedded OutputIntent detection when present, fail-closed
    /// on uncharacterized non-CMYK color otherwise). No output raster is allocated.
    pub fn prepare(
        document: &DocumentSnapshot,
        page: PageIndex,
        context: &mut ParseContext,
        limits: &PrintRetentionLimits,
        dpi: u32,
    ) -> Result<Self, NativePlateError> {
        Self::prepare_with_options(
            document,
            page,
            context,
            limits,
            dpi,
            &NativePlateOptions::default(),
        )
    }

    /// Prepare native separations for `page` at `dpi` with explicit color
    /// management and coverage resource options. No output raster is allocated.
    pub fn prepare_with_options(
        document: &DocumentSnapshot,
        page: PageIndex,
        context: &mut ParseContext,
        limits: &PrintRetentionLimits,
        dpi: u32,
        options: &NativePlateOptions<'_>,
    ) -> Result<Self, NativePlateError> {
        if dpi == 0 {
            return unsupported(None, "resolution must be non-zero");
        }
        let capture = capture_page_print(document, page, context, limits)?;
        let semantic = &capture.semantic;
        let retained = &capture.retained;

        let mut cov_limits = options.coverage_limits.clone();
        cov_limits.max_page_pixels = cov_limits.max_page_pixels.min(MAX_PAGE_PIXELS);

        let plan = PageCoveragePlan::prepare_with_font_cache(
            document,
            page,
            &capture,
            f64::from(dpi),
            CoveragePrecision::U16,
            &cov_limits,
            options.font_cache,
            context,
        )?;
        let grid = plan.grid();
        if u64::from(grid.width)
            .checked_mul(u64::from(grid.height))
            .is_none_or(|px| px > MAX_PAGE_PIXELS)
        {
            return unsupported(None, "page exceeds the pixel limit");
        }

        let mut resolver = ColorResolver::new(document, context, limits, options)?;

        // Validate page-level transparency group if declared.
        let page_has_transparency = has_transparency_ops(&semantic.ops);
        if let Some(page_group) = retained.metadata.group.as_ref() {
            validate_group_blend_space(
                page_group.color_space.as_ref(),
                retained,
                &resolver,
                page_has_transparency,
                None,
            )?;
        }

        // Walk semantic operations to record per-op CTMs, validate soft masks,
        // and refuse unsupported features (e.g. visible Type3 text).
        let walk = walk_semantic_ops(semantic)?;

        // First pass: collect all spot colorant names across retained draws so
        // plane indices are known before building per-draw resolved paints.
        let mut spot_set = BTreeSet::new();
        for draw in retained.draws() {
            let op_idx = draw.operation().page_index();
            collect_draw_spots(
                document,
                context,
                retained,
                draw,
                options,
                op_idx,
                &mut spot_set,
            )?;
        }

        let spots: Vec<String> = spot_set.into_iter().collect();
        let mut plate_names = Vec::with_capacity(PROCESS_PLANES + spots.len());
        plate_names.extend(PROCESS_NAMES.iter().map(|name| (*name).to_owned()));
        plate_names.extend(spots.iter().cloned());

        // Validate PlateLayout invariants upfront so invalid spot names fail before render.
        let _ = PlateLayout::new(spots.clone())?;

        // Second pass: resolve every draw's paint, image space, shading, and group.
        let mut draws = HashMap::with_capacity(retained.draws().len());
        for draw in retained.draws() {
            let op_ref = draw.operation();
            let op_idx = op_ref.page_index();
            let Some(state) = retained.state(draw.state) else {
                return unsupported(op_idx, "retained graphics state is missing");
            };
            if let Some(group_id) = state.group
                && !op_idx.is_some_and(|i| walk.soft_mask_ops.contains(&i))
            {
                let Some(group) = retained.group(group_id) else {
                    return unsupported(op_idx, "retained transparency group is missing");
                };
                validate_group_blend_space(
                    group.color_space.as_ref(),
                    retained,
                    &resolver,
                    true,
                    op_idx,
                )?;
            }

            let op_ctm = op_idx
                .and_then(|idx| walk.op_ctms.get(&idx).copied())
                .unwrap_or(Matrix::IDENTITY);
            let op_device_ctm = op_ctm.then(grid.user_to_device);

            let prepared = build_prepared_draw(
                document,
                context,
                retained,
                draw,
                state,
                op_idx,
                op_device_ctm,
                grid.user_to_device,
                &spots,
                options,
                &mut resolver,
            )?;
            draws.insert(op_ref, prepared);
        }

        Ok(Self {
            inner: Arc::new(PreparedPageInner {
                width: grid.width,
                height: grid.height,
                spots,
                plate_names,
                plan,
                coverage_limits: cov_limits,
                draws,
                luminosity_mask_scale: walk.luminosity_mask_scale,
            }),
        })
    }

    /// Output raster size in pixels, `[width, height]`.
    pub fn dimensions(&self) -> [u32; 2] {
        [self.inner.width, self.inner.height]
    }

    /// Cyan, Magenta, Yellow, Black followed by sorted spot names.
    pub fn plate_names(&self) -> &[String] {
        &self.inner.plate_names
    }

    /// Render only the requested row range, replaying overlapping draws,
    /// images, shadings, clips, soft masks, and transparency groups in painter order.
    pub fn render_strip(
        &self,
        start_row: u32,
        rows: u32,
        budget_bytes: usize,
    ) -> Result<PlateStrip, NativePlateError> {
        let end_row = start_row
            .checked_add(rows)
            .ok_or(NativePlateError::Unsupported {
                operation: None,
                reason: "strip rows overflow",
            })?;
        if end_row > self.inner.height {
            return unsupported(None, "strip rows exceed the page");
        }
        let layout = PlateLayout::new(self.inner.spots.clone())?;
        let strip = PlateStrip::new(layout, self.inner.width, rows, budget_bytes)?;
        let strip_limits = self.inner.coverage_limits.clone();
        let group_budget = strip
            .allocated_bytes()
            .saturating_add(strip_limits.clip_mask_budget_bytes)
            .max(budget_bytes);

        let mut ctx = StripRenderContext::new(
            self.inner.as_ref(),
            PlateGroupStack::new(strip, group_budget),
            start_row,
            group_budget,
        );

        let emit_result =
            self.inner
                .plan
                .emit_strip(start_row..end_row, &strip_limits, &mut |event| {
                    ctx.handle_event(event)
                });

        match emit_result {
            Ok(()) => {}
            Err(CoverageEmitError::Coverage(CoverageError::Limit(_))) => {
                return Err(NativePlateError::Plate(PlateError::BudgetExceeded));
            }
            Err(CoverageEmitError::Coverage(err)) => return Err(NativePlateError::Coverage(err)),
            Err(CoverageEmitError::Sink(err)) => return Err(err),
            Err(_) => return unsupported(None, "unknown coverage emission error"),
        }

        // Unwind any unclosed groups defensively.
        while ctx.stack.depth() > 0 {
            let _ = ctx.stack.pop_group(start_row)?;
        }
        Ok(ctx.stack.into_strip())
    }

    /// Replay a single-row strip at `(x, y)` and return every draw operation
    /// that contributed nonzero clipped coverage at that pixel in painter order
    /// (capped to the topmost `max_depth` draws).
    pub fn trace_pixel(
        &self,
        x: u32,
        y: u32,
        max_depth: usize,
    ) -> Result<Vec<PixelDrawContribution>, NativePlateError> {
        if x >= self.inner.width || y >= self.inner.height {
            return Err(NativePlateError::Plate(PlateError::InvalidCoordinate));
        }
        if max_depth == 0 {
            return Ok(Vec::new());
        }

        let mut tracer = PixelTracer::new(self.inner.as_ref(), x, y, max_depth);
        let emit_result =
            self.inner
                .plan
                .emit_strip(y..y + 1, &self.inner.coverage_limits, &mut |event| {
                    tracer.handle_event(event)
                });
        match emit_result {
            Ok(()) => Ok(tracer.finish()),
            Err(CoverageEmitError::Coverage(err)) => Err(NativePlateError::Coverage(err)),
            Err(CoverageEmitError::Sink(err)) => Err(err),
            Err(_) => unsupported(None, "unknown coverage emission error"),
        }
    }
}

// ---------------------------------------------------------------------------
// Semantic walk (CTMs, transparency detection, Type3 & Luminosity mask checks)
// ---------------------------------------------------------------------------

struct SemanticWalk {
    op_ctms: HashMap<usize, Matrix>,
    soft_mask_ops: HashSet<usize>,
    luminosity_mask_scale: Option<LuminosityMaskAdjust>,
}

fn has_transparency_ops(ops: &[SemanticOp]) -> bool {
    for op in ops {
        match op {
            SemanticOp::SetFillAlpha(a) | SemanticOp::SetStrokeAlpha(a) if *a < 1.0 - 1e-6 => {
                return true;
            }
            SemanticOp::SetBlendMode(m) if *m != BlendMode::Normal => {
                return true;
            }
            SemanticOp::BeginGroup { .. } | SemanticOp::BeginSoftMask { .. } => {
                return true;
            }
            _ => {}
        }
    }
    false
}

#[derive(Debug, Clone)]
struct WalkGs {
    ctm: Matrix,
    fill_color: Option<SemColor>,
    stroke_color: Option<SemColor>,
}

impl Default for WalkGs {
    fn default() -> Self {
        Self {
            ctm: Matrix::IDENTITY,
            fill_color: Some(SemColor::DeviceGray(0.0)),
            stroke_color: Some(SemColor::DeviceGray(0.0)),
        }
    }
}

struct OpenLuminosityMask {
    op_index: usize,
    backdrop_lum: f32,
    has_transfer: bool,
    uniform_lum: Option<f32>,
    draw_count: usize,
}

fn walk_semantic_ops(
    semantic: &exprim_core::inspect::content::SemanticPage,
) -> Result<SemanticWalk, NativePlateError> {
    let mut gs = WalkGs::default();
    let mut gs_stack: Vec<WalkGs> = Vec::new();
    let mut op_ctms = HashMap::new();
    let mut soft_mask_ops = HashSet::new();
    let mut soft_mask_depth = 0usize;
    let mut open_lum: Option<OpenLuminosityMask> = None;
    let mut luminosity_mask_scale: Option<LuminosityMaskAdjust> = None;
    let mut seen_lum_masks = 0usize;

    for (index, op) in semantic.ops.iter().enumerate() {
        if soft_mask_depth > 0 {
            soft_mask_ops.insert(index);
        }
        match op {
            SemanticOp::Save => gs_stack.push(gs.clone()),
            SemanticOp::Restore => {
                gs = gs_stack.pop().unwrap_or_default();
            }
            SemanticOp::Concat(m) => {
                gs.ctm = m.then(gs.ctm);
            }
            SemanticOp::SetFillColor(c) => gs.fill_color = Some(c.clone()),
            SemanticOp::SetStrokeColor(c) => gs.stroke_color = Some(c.clone()),
            SemanticOp::ShowText(run_id) => {
                if let Some(run) = semantic.text_runs.get(run_id.index())
                    && let Some(font) = semantic.fonts.get(run.font.index())
                    && run.visible
                    && font.subtype == b"Type3"
                {
                    return unsupported(Some(index), "Type 3 font glyphs are not supported");
                }
                if let Some(lum) = open_lum.as_mut() {
                    record_luminosity_draw(lum, gs.fill_color.as_ref(), index)?;
                }
            }
            SemanticOp::Fill { .. } | SemanticOp::FillStroke { .. } => {
                op_ctms.insert(index, gs.ctm);
                if let Some(lum) = open_lum.as_mut() {
                    record_luminosity_draw(lum, gs.fill_color.as_ref(), index)?;
                }
            }
            SemanticOp::Stroke { .. } => {
                op_ctms.insert(index, gs.ctm);
                if let Some(lum) = open_lum.as_mut() {
                    record_luminosity_draw(lum, gs.stroke_color.as_ref(), index)?;
                }
            }
            SemanticOp::PaintShading(_) => {
                op_ctms.insert(index, gs.ctm);
                if open_lum.is_some() {
                    return unsupported(
                        Some(index),
                        "shading inside luminosity soft mask is not supported",
                    );
                }
            }
            SemanticOp::DrawImage(_) => {
                if open_lum.is_some() {
                    return unsupported(
                        Some(index),
                        "image inside luminosity soft mask is not supported",
                    );
                }
            }
            SemanticOp::BeginSoftMask { kind, transfer } => {
                soft_mask_depth += 1;
                if soft_mask_depth > 1 {
                    return unsupported(Some(index), "nested soft masks are not supported");
                }
                match *kind {
                    MaskKind::Alpha => {}
                    MaskKind::Luminosity => {
                        open_lum = Some(OpenLuminosityMask {
                            op_index: index,
                            backdrop_lum: 0.0,
                            has_transfer: transfer.is_some(),
                            uniform_lum: None,
                            draw_count: 0,
                        });
                    }
                    MaskKind::LuminosityBc { backdrop } => {
                        let r = f32::from(backdrop[0]) / 255.0;
                        let g = f32::from(backdrop[1]) / 255.0;
                        let b = f32::from(backdrop[2]) / 255.0;
                        let bc = (0.30 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0);
                        open_lum = Some(OpenLuminosityMask {
                            op_index: index,
                            backdrop_lum: bc,
                            has_transfer: transfer.is_some(),
                            uniform_lum: None,
                            draw_count: 0,
                        });
                    }
                }
            }
            SemanticOp::EndSoftMask => {
                soft_mask_depth = soft_mask_depth.saturating_sub(1);
                if let Some(lum) = open_lum.take() {
                    let draw_lum = lum.uniform_lum.unwrap_or(1.0);
                    if lum.has_transfer && (draw_lum - 1.0).abs() > 1e-4 {
                        return unsupported(
                            Some(lum.op_index),
                            "transfer function on colored luminosity soft mask is not supported",
                        );
                    }
                    let adj = LuminosityMaskAdjust {
                        draw_lum,
                        backdrop_lum: lum.backdrop_lum,
                    };
                    if seen_lum_masks > 0
                        && let Some(prev) = luminosity_mask_scale
                        && ((prev.draw_lum - adj.draw_lum).abs() > 1e-4
                            || (prev.backdrop_lum - adj.backdrop_lum).abs() > 1e-4)
                    {
                        return unsupported(
                            Some(lum.op_index),
                            "multiple distinct luminosity soft masks are not supported",
                        );
                    }
                    seen_lum_masks += 1;
                    if (adj.draw_lum - 1.0).abs() > 1e-4 || adj.backdrop_lum > 1e-4 {
                        luminosity_mask_scale = Some(adj);
                    }
                }
            }
            _ => {}
        }
    }

    Ok(SemanticWalk {
        op_ctms,
        soft_mask_ops,
        luminosity_mask_scale,
    })
}

fn record_luminosity_draw(
    lum: &mut OpenLuminosityMask,
    color: Option<&SemColor>,
    op_index: usize,
) -> Result<(), NativePlateError> {
    let draw_l = sem_color_luminance(color).ok_or(NativePlateError::Unsupported {
        operation: Some(op_index),
        reason: "unsupported color inside luminosity soft mask",
    })?;
    if let Some(prev) = lum.uniform_lum
        && (prev - draw_l).abs() > 1e-4
    {
        return unsupported(
            Some(op_index),
            "multi-tone luminosity soft mask is not supported",
        );
    }
    lum.uniform_lum = Some(draw_l);
    lum.draw_count += 1;
    Ok(())
}

fn sem_color_luminance(color: Option<&SemColor>) -> Option<f32> {
    match color? {
        SemColor::DeviceGray(g) => Some((*g as f32).clamp(0.0, 1.0)),
        SemColor::DeviceRgb(r, g, b) => {
            Some((0.30 * *r as f32 + 0.59 * *g as f32 + 0.11 * *b as f32).clamp(0.0, 1.0))
        }
        SemColor::DeviceCmyk(c, m, y, k) => {
            let r = (1.0 - (*c as f32).clamp(0.0, 1.0)) * (1.0 - (*k as f32).clamp(0.0, 1.0));
            let g = (1.0 - (*m as f32).clamp(0.0, 1.0)) * (1.0 - (*k as f32).clamp(0.0, 1.0));
            let b = (1.0 - (*y as f32).clamp(0.0, 1.0)) * (1.0 - (*k as f32).clamp(0.0, 1.0));
            Some((0.30 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Color resolution & CMM caching
// ---------------------------------------------------------------------------

struct ColorResolver<'a> {
    cmm: &'a dyn ColorManagementModule,
    bpc: bool,
    allow_registration_all: bool,
    press_bytes: Option<Vec<u8>>,
    press_hash: Option<[u8; 32]>,
    srgb_bytes: Option<Vec<u8>>,
    lab_bytes: Option<Vec<u8>>,
    transforms: HashMap<([u8; 32], Intent), Arc<Transform>>,
}

impl<'a> ColorResolver<'a> {
    fn new(
        document: &DocumentSnapshot,
        context: &mut ParseContext,
        limits: &PrintRetentionLimits,
        options: &NativePlateOptions<'a>,
    ) -> Result<Self, NativePlateError> {
        let (press_bytes, press_hash) = if let Some(press) = options.destination_press_icc {
            if press.space != *b"CMYK" {
                return unsupported(None, "destination press ICC profile must be CMYK");
            }
            let bytes = press.bytes().to_vec();
            let hash = sha256_bytes(&bytes);
            (Some(bytes), Some(hash))
        } else {
            find_document_cmyk_output_intent(document, context, limits)?
        };

        Ok(Self {
            cmm: options.cmm,
            bpc: options.bpc,
            allow_registration_all: options.allow_registration_all,
            press_bytes,
            press_hash,
            srgb_bytes: None,
            lab_bytes: None,
            transforms: HashMap::new(),
        })
    }

    fn has_press_profile(&self) -> bool {
        self.press_bytes.is_some()
    }

    fn press_hash(&self) -> Option<[u8; 32]> {
        self.press_hash
    }

    fn compile_to_press(
        &mut self,
        source_bytes: &[u8],
        source_hash: [u8; 32],
        intent: Intent,
        operation: Option<usize>,
    ) -> Result<Arc<Transform>, NativePlateError> {
        if let Some(existing) = self.transforms.get(&(source_hash, intent)) {
            return Ok(Arc::clone(existing));
        }
        let Some(press_bytes) = self.press_bytes.as_deref() else {
            return unsupported(operation, "press profile required for color conversion");
        };
        let icc_limits = IccLimits::default();
        let src_profile = Profile::parse(source_bytes, &icc_limits).map_err(|_| {
            NativePlateError::Unsupported {
                operation,
                reason: "malformed source ICC profile",
            }
        })?;
        let dst_profile = Profile::parse(press_bytes, &icc_limits).map_err(|_| {
            NativePlateError::Unsupported {
                operation,
                reason: "malformed destination press ICC profile",
            }
        })?;
        let transform = self
            .cmm
            .compile(
                &src_profile,
                &dst_profile,
                Options {
                    intent,
                    bpc: self.bpc,
                    ..Options::default()
                },
            )
            .map_err(|_| NativePlateError::Unsupported {
                operation,
                reason: "color transform unsupported by CMM",
            })?;
        let arc = Arc::new(transform);
        self.transforms
            .insert((source_hash, intent), Arc::clone(&arc));
        Ok(arc)
    }

    fn srgb_to_press(
        &mut self,
        intent: Intent,
        operation: Option<usize>,
    ) -> Result<Arc<Transform>, NativePlateError> {
        if self.press_bytes.is_none() {
            return unsupported(operation, "press profile required for color conversion");
        }
        if self.srgb_bytes.is_none() {
            let bytes = builtin("srgb").map_err(|_| NativePlateError::Unsupported {
                operation,
                reason: "builtin sRGB profile unavailable",
            })?;
            self.srgb_bytes = Some(bytes);
        }
        let bytes = self.srgb_bytes.clone().unwrap_or_default();
        let hash = sha256_bytes(&bytes);
        self.compile_to_press(&bytes, hash, intent, operation)
    }

    fn lab_to_press(
        &mut self,
        intent: Intent,
        operation: Option<usize>,
    ) -> Result<Arc<Transform>, NativePlateError> {
        if self.press_bytes.is_none() {
            return unsupported(operation, "press profile required for color conversion");
        }
        if self.lab_bytes.is_none() {
            let bytes = builtin("lab").map_err(|_| NativePlateError::Unsupported {
                operation,
                reason: "builtin Lab profile unavailable",
            })?;
            self.lab_bytes = Some(bytes);
        }
        let bytes = self.lab_bytes.clone().unwrap_or_default();
        let hash = sha256_bytes(&bytes);
        self.compile_to_press(&bytes, hash, intent, operation)
    }
}

type EmbeddedPressProfile = (Option<Vec<u8>>, Option<[u8; 32]>);

fn find_document_cmyk_output_intent(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    limits: &PrintRetentionLimits,
) -> Result<EmbeddedPressProfile, NativePlateError> {
    let doc_meta = match inspect_document_print(document, context, limits) {
        Ok(meta) => meta,
        Err(_) => return Ok((None, None)),
    };
    let icc_limits = IccLimits::default();
    for intent in doc_meta.output_intents() {
        let Some(prof_id) = intent.profile else {
            continue;
        };
        let Some(embedded) = doc_meta.profile(prof_id) else {
            continue;
        };
        if let Ok(parsed) = Profile::parse(embedded.bytes.as_ref(), &icc_limits)
            && parsed.space == *b"CMYK"
        {
            return Ok((Some(embedded.bytes.to_vec()), Some(embedded.sha256)));
        }
    }
    Ok((None, None))
}

fn validate_group_blend_space(
    space: Option<&ColorSpaceDeclaration>,
    retained: &RetainedPagePrint,
    resolver: &ColorResolver<'_>,
    require_cmyk: bool,
    operation: Option<usize>,
) -> Result<(), NativePlateError> {
    let Some(decl) = space else {
        return Ok(());
    };
    match decl.family.as_ref() {
        b"DeviceCMYK" => Ok(()),
        b"ICCBased" => {
            let Some(icc_obj) = decl.icc_object() else {
                return unsupported(operation, "transparency group ICCBased profile missing");
            };
            let Some(embedded) = retained.icc_profile(icc_obj) else {
                return unsupported(operation, "transparency group ICCBased profile missing");
            };
            let parsed =
                Profile::parse(embedded.bytes.as_ref(), &IccLimits::default()).map_err(|_| {
                    NativePlateError::Unsupported {
                        operation,
                        reason: "malformed transparency group ICC profile",
                    }
                })?;
            if parsed.space == *b"CMYK" {
                if !require_cmyk
                    || resolver.press_hash().is_none()
                    || resolver.press_hash() == Some(embedded.sha256)
                {
                    return Ok(());
                }
                // Even if CMYK profile differs slightly from destination, allow
                // CMYK blend space when require_cmyk is true only if same press space.
                return unsupported(
                    operation,
                    "transparency group ICCBased CMYK space differs from press profile",
                );
            }
            if !require_cmyk {
                return Ok(());
            }
            unsupported(operation, "non-CMYK transparency group blend space")
        }
        _ => {
            if !require_cmyk {
                return Ok(());
            }
            unsupported(operation, "non-CMYK transparency group blend space")
        }
    }
}

fn resolve_intent(
    pdf_intent: &PdfRenderingIntent,
    operation: Option<usize>,
) -> Result<Intent, NativePlateError> {
    match pdf_intent {
        PdfRenderingIntent::RelativeColorimetric => Ok(Intent::RelativeColorimetric),
        PdfRenderingIntent::AbsoluteColorimetric => Ok(Intent::AbsoluteColorimetric),
        PdfRenderingIntent::Perceptual => Ok(Intent::Perceptual),
        PdfRenderingIntent::Saturation => Ok(Intent::Saturation),
        PdfRenderingIntent::Other(_) => unsupported(operation, "unsupported rendering intent"),
    }
}

fn active_space_decl<'a>(
    space: &'a RetainedColorSpace,
    options: &NativePlateOptions<'_>,
    operation: Option<usize>,
) -> Result<&'a ColorSpaceDeclaration, NativePlateError> {
    if let Some(default_sub) = space.device_default.as_ref() {
        if options.allow_device_default_substitution {
            Ok(default_sub)
        } else {
            unsupported(operation, "scoped device substitution")
        }
    } else {
        Ok(&space.declared)
    }
}

// ---------------------------------------------------------------------------
// Spot collection pass
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn collect_draw_spots(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    retained: &RetainedPagePrint,
    draw: &PrintDraw,
    options: &NativePlateOptions<'_>,
    op_idx: Option<usize>,
    spots: &mut BTreeSet<String>,
) -> Result<(), NativePlateError> {
    for paint_id in [draw.fill, draw.stroke].into_iter().flatten() {
        let Some(paint) = retained.paint(paint_id) else {
            return unsupported(op_idx, "retained paint is missing");
        };
        if let Some(pattern_id) = paint.pattern_id {
            let Some(pattern) = retained.pattern(pattern_id) else {
                return unsupported(op_idx, "retained pattern is missing");
            };
            match &pattern.kind {
                PrintPatternKind::Shading {
                    color_space: Some(cs_id),
                    ..
                } => {
                    let Some(cs) = retained.color_space(*cs_id) else {
                        return unsupported(op_idx, "shading colour space is missing");
                    };
                    let decl = active_space_decl(cs, options, op_idx)?;
                    collect_decl_spots(
                        document,
                        context,
                        decl,
                        options.allow_registration_all,
                        op_idx,
                        spots,
                    )?;
                }
                PrintPatternKind::Shading {
                    color_space: None, ..
                } => return unsupported(op_idx, "shading colour space is missing"),
                PrintPatternKind::Tiling { .. } => {
                    return unsupported(op_idx, "tiling patterns are not supported");
                }
            }
            continue;
        }
        if paint.pattern.is_some() {
            return unsupported(op_idx, "patterns are not supported");
        }
        let Some(cs) = retained.color_space(paint.space) else {
            return unsupported(op_idx, "retained colour space is missing");
        };
        let decl = active_space_decl(cs, options, op_idx)?;
        collect_decl_spots(
            document,
            context,
            decl,
            options.allow_registration_all,
            op_idx,
            spots,
        )?;
    }
    if let Some(img_id) = draw.image
        && let Some(meta) = retained.image(img_id)
        && !meta.is_mask
        && let Some(cs_id) = meta.color_space
    {
        let Some(cs) = retained.color_space(cs_id) else {
            return unsupported(op_idx, "image colour space is missing");
        };
        let decl = active_space_decl(cs, options, op_idx)?;
        collect_decl_spots(
            document,
            context,
            decl,
            options.allow_registration_all,
            op_idx,
            spots,
        )?;
    }
    if let Some(sh_id) = draw.shading
        && let Some(sh) = retained.shading(sh_id)
    {
        let Some(cs_id) = sh.color_space else {
            return unsupported(op_idx, "shading colour space is missing");
        };
        let Some(cs) = retained.color_space(cs_id) else {
            return unsupported(op_idx, "shading colour space is missing");
        };
        let decl = active_space_decl(cs, options, op_idx)?;
        collect_decl_spots(
            document,
            context,
            decl,
            options.allow_registration_all,
            op_idx,
            spots,
        )?;
    }
    Ok(())
}

fn collect_decl_spots(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    decl: &ColorSpaceDeclaration,
    allow_registration_all: bool,
    op_idx: Option<usize>,
    spots: &mut BTreeSet<String>,
) -> Result<(), NativePlateError> {
    match decl.family.as_ref() {
        b"Separation" | b"DeviceN" => {
            let names =
                read_colorant_names(document, context, decl, allow_registration_all, op_idx)?;
            for name in names {
                if name != "None" && name != "All" && process_channel(&name).is_none() {
                    spots.insert(name);
                }
            }
            Ok(())
        }
        b"Indexed" => {
            let base = decl
                .alternate(document, context)?
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Indexed base colour space is missing",
                })?;
            collect_decl_spots(
                document,
                context,
                &base,
                allow_registration_all,
                op_idx,
                spots,
            )
        }
        _ => Ok(()),
    }
}

fn read_colorant_names(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    decl: &ColorSpaceDeclaration,
    allow_registration_all: bool,
    op_idx: Option<usize>,
) -> Result<Vec<String>, NativePlateError> {
    let names = decl
        .spot_colorants(document, context)
        .map_err(|_| NativePlateError::Unsupported {
            operation: op_idx,
            reason: "could not read colourant names",
        })?
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "colourant names are missing",
        })?;
    let is_separation = decl.family.as_ref() == b"Separation";
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(names.len());
    for raw in &names {
        let name = std::str::from_utf8(raw.as_ref())
            .map_err(|_| NativePlateError::Unsupported {
                operation: op_idx,
                reason: "colourant name is not valid UTF-8",
            })?
            .to_owned();
        if name == "All" {
            if !(is_separation && allow_registration_all) {
                return unsupported(op_idx, "reserved colourant name");
            }
        } else if name != "None" {
            if name.is_empty() {
                return unsupported(op_idx, "empty colourant name");
            }
            if !seen.insert(name.clone()) {
                return unsupported(op_idx, "duplicate colourant name");
            }
        }
        out.push(name);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Draw preparation (paints, images, shadings)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_prepared_draw(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    retained: &RetainedPagePrint,
    draw: &PrintDraw,
    state: &exprim_core::print_ir::PrintGraphicsState,
    op_idx: Option<usize>,
    op_device_ctm: Matrix,
    page_user_to_device: Matrix,
    spots: &[String],
    options: &NativePlateOptions<'_>,
    resolver: &mut ColorResolver<'_>,
) -> Result<PreparedDraw, NativePlateError> {
    let fill_mode = paint_mode(state.fill_overprint, state.overprint_mode);
    let stroke_mode = paint_mode(state.stroke_overprint, state.overprint_mode);

    let fill = if let Some(paint_id) = draw.fill {
        let intent = resolve_intent(&state.rendering_intent, op_idx)?;
        Some(resolve_sub_paint(
            document,
            context,
            retained,
            paint_id,
            fill_mode,
            intent,
            page_user_to_device,
            spots,
            options,
            op_idx,
            resolver,
        )?)
    } else {
        None
    };

    let stroke = if let Some(paint_id) = draw.stroke {
        let intent = resolve_intent(&state.rendering_intent, op_idx)?;
        Some(resolve_sub_paint(
            document,
            context,
            retained,
            paint_id,
            stroke_mode,
            intent,
            page_user_to_device,
            spots,
            options,
            op_idx,
            resolver,
        )?)
    } else {
        None
    };

    let image = if let Some(img_id) = draw.image {
        let Some(meta) = retained.image(img_id) else {
            return unsupported(op_idx, "retained image metadata is missing");
        };
        if meta.is_mask {
            None
        } else {
            let pdf_intent = meta.intent.as_ref().unwrap_or(&state.rendering_intent);
            let intent = resolve_intent(pdf_intent, op_idx)?;
            let Some(cs_id) = meta.color_space else {
                return unsupported(op_idx, "image colour space is missing");
            };
            let Some(cs) = retained.color_space(cs_id) else {
                return unsupported(op_idx, "image colour space is missing");
            };
            let decl = active_space_decl(cs, options, op_idx)?;
            let (space, spot_names) = resolve_image_space(
                document, context, retained, decl, intent, spots, op_idx, resolver,
            )?;
            Some(PreparedImagePaint {
                space,
                mode: fill_mode,
                color_space_family: String::from_utf8_lossy(decl.family.as_ref()).into_owned(),
                spot_names,
            })
        }
    } else {
        None
    };

    let shading = if let Some(sh_id) = draw.shading {
        let Some(sh) = retained.shading(sh_id) else {
            return unsupported(op_idx, "retained shading is missing");
        };
        let intent = resolve_intent(&state.rendering_intent, op_idx)?;
        let Some(cs_id) = sh.color_space else {
            return unsupported(op_idx, "shading colour space is missing");
        };
        let Some(cs) = retained.color_space(cs_id) else {
            return unsupported(op_idx, "shading colour space is missing");
        };
        let decl = active_space_decl(cs, options, op_idx)?;
        let (resolved, spot_names) = resolve_shading(
            document,
            context,
            retained,
            &sh.definition,
            decl,
            op_device_ctm,
            intent,
            spots,
            op_idx,
            resolver,
        )?;
        Some(PreparedShadingPaint {
            shading: resolved,
            mode: fill_mode,
            color_space_family: String::from_utf8_lossy(decl.family.as_ref()).into_owned(),
            spot_names,
        })
    } else {
        None
    };

    Ok(PreparedDraw {
        stream_object: draw.stream_object.map(ObjectRef::from),
        resource_object: draw.resource_object.map(ObjectRef::from),
        fill,
        stroke,
        image,
        shading,
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_sub_paint(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    retained: &RetainedPagePrint,
    paint_id: exprim_core::print_ir::PaintId,
    mode: PaintMode,
    intent: Intent,
    page_user_to_device: Matrix,
    spots: &[String],
    options: &NativePlateOptions<'_>,
    op_idx: Option<usize>,
    resolver: &mut ColorResolver<'_>,
) -> Result<PreparedSubPaint, NativePlateError> {
    let Some(paint) = retained.paint(paint_id) else {
        return unsupported(op_idx, "retained paint is missing");
    };
    if let Some(pattern_id) = paint.pattern_id {
        let Some(pattern) = retained.pattern(pattern_id) else {
            return unsupported(op_idx, "retained pattern is missing");
        };
        match &pattern.kind {
            PrintPatternKind::Shading {
                color_space,
                definition,
                ..
            } => {
                let Some(cs_id) = color_space else {
                    return unsupported(op_idx, "shading pattern colour space is missing");
                };
                let Some(cs) = retained.color_space(*cs_id) else {
                    return unsupported(op_idx, "shading pattern colour space is missing");
                };
                let decl = active_space_decl(cs, options, op_idx)?;
                let shading_to_device = pattern.transform.then(page_user_to_device);
                let (resolved, spot_names) = resolve_shading(
                    document,
                    context,
                    retained,
                    definition,
                    decl,
                    shading_to_device,
                    intent,
                    spots,
                    op_idx,
                    resolver,
                )?;
                return Ok(PreparedSubPaint {
                    paint: ResolvedPaint::Shading(Box::new(resolved)),
                    mode,
                    color_space_family: String::from_utf8_lossy(decl.family.as_ref()).into_owned(),
                    spot_names,
                });
            }
            PrintPatternKind::Tiling { .. } => {
                return unsupported(op_idx, "tiling patterns are not supported");
            }
        }
    }
    if paint.pattern.is_some() {
        return unsupported(op_idx, "patterns are not supported");
    }
    let Some(cs) = retained.color_space(paint.space) else {
        return unsupported(op_idx, "retained colour space is missing");
    };
    let decl = active_space_decl(cs, options, op_idx)?;
    let (resolved, spot_names) = resolve_vector_paint(
        document,
        context,
        retained,
        decl,
        paint.components.as_ref(),
        intent,
        spots,
        op_idx,
        resolver,
    )?;
    Ok(PreparedSubPaint {
        paint: resolved,
        mode,
        color_space_family: String::from_utf8_lossy(decl.family.as_ref()).into_owned(),
        spot_names,
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_vector_paint(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    retained: &RetainedPagePrint,
    decl: &ColorSpaceDeclaration,
    components: &[f32],
    intent: Intent,
    spots: &[String],
    op_idx: Option<usize>,
    resolver: &mut ColorResolver<'_>,
) -> Result<(ResolvedPaint, Vec<String>), NativePlateError> {
    match decl.family.as_ref() {
        b"DeviceCMYK" => {
            if components.len() != PROCESS_PLANES {
                return unsupported(op_idx, "DeviceCMYK component count");
            }
            let mut cmyk = [0u16; PROCESS_PLANES];
            for (slot, &c) in cmyk.iter_mut().zip(components) {
                *slot = component_u16(c, op_idx)?;
            }
            Ok((
                ResolvedPaint::Process {
                    cmyk,
                    device_cmyk: true,
                },
                Vec::new(),
            ))
        }
        b"DeviceGray" => {
            let &[g] = components else {
                return unsupported(op_idx, "DeviceGray component count");
            };
            let g_u16 = component_u16(g, op_idx)?;
            Ok((ResolvedPaint::DeviceGray(65_535 - g_u16), Vec::new()))
        }
        b"Separation" | b"DeviceN" => {
            let names = read_colorant_names(
                document,
                context,
                decl,
                resolver.allow_registration_all,
                op_idx,
            )?;
            if names.len() != components.len() {
                return unsupported(op_idx, "colourant component count mismatch");
            }
            if decl.family.as_ref() == b"Separation" {
                match names.first().map(String::as_str) {
                    Some("None") => return Ok((ResolvedPaint::Noop, Vec::new())),
                    Some("All") => {
                        let val = component_u16(components[0], op_idx)?;
                        return Ok((ResolvedPaint::All(val), spots.to_vec()));
                    }
                    _ => {}
                }
            }
            let mut entries = Vec::with_capacity(names.len());
            let mut spot_names = Vec::new();
            for (name, &c) in names.iter().zip(components) {
                let value = component_u16(c, op_idx)?;
                if name == "None" {
                    continue;
                }
                if let Some(plane) = map_colorant_plane(name, spots) {
                    if plane >= PROCESS_PLANES {
                        spot_names.push(name.clone());
                    }
                    entries.push((plane, value));
                }
            }
            if entries.is_empty() {
                Ok((ResolvedPaint::Noop, Vec::new()))
            } else {
                Ok((ResolvedPaint::Named(entries), spot_names))
            }
        }
        b"Indexed" => {
            let &[idx_f] = components else {
                return unsupported(op_idx, "Indexed component count");
            };
            if !idx_f.is_finite() {
                return unsupported(op_idx, "non-finite Indexed operand");
            }
            let base = decl
                .alternate(document, context)?
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Indexed base colour space is missing",
                })?;
            let (hival, lookup) = decl
                .indexed_lookup(document, context, MAX_INDEXED_LOOKUP_BYTES)?
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Indexed lookup table is missing",
                })?;
            let base_comps = space_component_count(document, context, &base, op_idx)?;
            let index = idx_f.round().clamp(0.0, f32::from(hival)) as usize;
            let base_values =
                decode_indexed_entry(document, context, &base, &lookup, index, base_comps, op_idx)?;
            resolve_vector_paint(
                document,
                context,
                retained,
                &base,
                &base_values,
                intent,
                spots,
                op_idx,
                resolver,
            )
        }
        b"DeviceRGB" => {
            if components.len() != 3 {
                return unsupported(op_idx, "DeviceRGB component count");
            }
            let src = [
                component_u16(components[0], op_idx)?,
                component_u16(components[1], op_idx)?,
                component_u16(components[2], op_idx)?,
            ];
            let transform = resolver.srgb_to_press(intent, op_idx)?;
            let mut cmyk = [0u16; 4];
            transform
                .apply(&src, &mut cmyk)
                .map_err(|_| NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "DeviceRGB to press conversion failed",
                })?;
            Ok((
                ResolvedPaint::Process {
                    cmyk,
                    device_cmyk: false,
                },
                Vec::new(),
            ))
        }
        b"ICCBased" => {
            let Some(icc_obj) = decl.icc_object() else {
                return unsupported(op_idx, "ICCBased stream reference missing");
            };
            let Some(embedded) = retained.icc_profile(icc_obj) else {
                return unsupported(op_idx, "ICCBased profile stream missing");
            };
            let parsed =
                Profile::parse(embedded.bytes.as_ref(), &IccLimits::default()).map_err(|_| {
                    NativePlateError::Unsupported {
                        operation: op_idx,
                        reason: "malformed ICCBased profile",
                    }
                })?;
            let expected = exprim_color::cmm::channels(parsed.space).map_err(|_| {
                NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "unsupported ICCBased color space",
                }
            })?;
            if components.len() != expected {
                return unsupported(op_idx, "ICCBased component count mismatch");
            }
            let mut src = Vec::with_capacity(expected);
            if parsed.space == *b"Lab " {
                let lab16 = encode_pdf_lab_to_icc_u16(components, op_idx)?;
                src.extend_from_slice(&lab16);
            } else {
                for &c in components {
                    src.push(component_u16(c, op_idx)?);
                }
            }
            if parsed.space == *b"CMYK" && resolver.press_hash() == Some(embedded.sha256) {
                return Ok((
                    ResolvedPaint::Process {
                        cmyk: [src[0], src[1], src[2], src[3]],
                        device_cmyk: true,
                    },
                    Vec::new(),
                ));
            }
            let transform = resolver.compile_to_press(
                embedded.bytes.as_ref(),
                embedded.sha256,
                intent,
                op_idx,
            )?;
            let mut cmyk = [0u16; 4];
            transform
                .apply(&src, &mut cmyk)
                .map_err(|_| NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "ICCBased to press conversion failed",
                })?;
            Ok((
                ResolvedPaint::Process {
                    cmyk,
                    device_cmyk: parsed.space == *b"CMYK",
                },
                Vec::new(),
            ))
        }
        b"CalGray" | b"CalRGB" | b"Lab" => {
            if !resolver.has_press_profile() {
                return unsupported(op_idx, "press profile required for color conversion");
            }
            let spec = parse_calibrated_spec(document, context, decl, false, op_idx)?;
            let lab_u16 = calibrated_f32_to_lab16(&spec, components, op_idx)?;
            let transform = resolver.lab_to_press(intent, op_idx)?;
            let mut cmyk = [0u16; 4];
            transform
                .apply(&lab_u16, &mut cmyk)
                .map_err(|_| NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "calibrated to press conversion failed",
                })?;
            Ok((
                ResolvedPaint::Process {
                    cmyk,
                    device_cmyk: false,
                },
                Vec::new(),
            ))
        }
        _ => unsupported(op_idx, "unsupported colour space family"),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_image_space(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    retained: &RetainedPagePrint,
    decl: &ColorSpaceDeclaration,
    intent: Intent,
    spots: &[String],
    op_idx: Option<usize>,
    resolver: &mut ColorResolver<'_>,
) -> Result<(ResolvedImageSpace, Vec<String>), NativePlateError> {
    match decl.family.as_ref() {
        b"DeviceCMYK" => Ok((
            ResolvedImageSpace::DeviceCmyk { device_cmyk: true },
            Vec::new(),
        )),
        b"DeviceGray" => Ok((ResolvedImageSpace::DeviceGray, Vec::new())),
        b"Separation" | b"DeviceN" => {
            let names = read_colorant_names(
                document,
                context,
                decl,
                resolver.allow_registration_all,
                op_idx,
            )?;
            if decl.family.as_ref() == b"Separation" {
                match names.first().map(String::as_str) {
                    Some("None") => return Ok((ResolvedImageSpace::Noop, Vec::new())),
                    Some("All") => return Ok((ResolvedImageSpace::All, spots.to_vec())),
                    _ => {}
                }
            }
            let mut channel_planes = Vec::with_capacity(names.len());
            let mut spot_names = Vec::new();
            for name in &names {
                if name == "None" {
                    channel_planes.push(None);
                } else {
                    let plane = map_colorant_plane(name, spots);
                    if let Some(p) = plane
                        && p >= PROCESS_PLANES
                    {
                        spot_names.push(name.clone());
                    }
                    channel_planes.push(plane);
                }
            }
            if channel_planes.iter().all(Option::is_none) {
                Ok((ResolvedImageSpace::Noop, Vec::new()))
            } else {
                Ok((
                    ResolvedImageSpace::Named {
                        components: names.len(),
                        channel_planes,
                    },
                    spot_names,
                ))
            }
        }
        b"Indexed" => {
            let base = decl
                .alternate(document, context)?
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Indexed base colour space is missing",
                })?;
            let (hival, lookup) = decl
                .indexed_lookup(document, context, MAX_INDEXED_LOOKUP_BYTES)?
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Indexed lookup table is missing",
                })?;
            let base_comps = space_component_count(document, context, &base, op_idx)?;
            let count = usize::from(hival) + 1;
            let mut entries = Vec::with_capacity(count);
            let mut named_planes_set = BTreeSet::new();
            let mut spot_names_set = BTreeSet::new();
            let mut device_cmyk = false;
            let mut is_gray = false;
            for i in 0..count {
                let raw =
                    decode_indexed_entry(document, context, &base, &lookup, i, base_comps, op_idx)?;
                let (resolved, entry_spots) = resolve_vector_paint(
                    document, context, retained, &base, &raw, intent, spots, op_idx, resolver,
                )?;
                for s in entry_spots {
                    spot_names_set.insert(s);
                }
                match resolved {
                    ResolvedPaint::Process {
                        cmyk,
                        device_cmyk: dc,
                    } => {
                        device_cmyk = dc;
                        entries.push(IndexedEntry::Process(cmyk));
                    }
                    ResolvedPaint::DeviceGray(k) => {
                        is_gray = true;
                        entries.push(IndexedEntry::Gray(k));
                    }
                    ResolvedPaint::Named(pairs) => {
                        for &(p, _) in &pairs {
                            named_planes_set.insert(p);
                        }
                        entries.push(IndexedEntry::Named(pairs));
                    }
                    ResolvedPaint::All(v) => entries.push(IndexedEntry::All(v)),
                    ResolvedPaint::Noop => entries.push(IndexedEntry::Noop),
                    ResolvedPaint::Shading(_) => {
                        return unsupported(op_idx, "unsupported Indexed base colour space");
                    }
                }
            }
            Ok((
                ResolvedImageSpace::Indexed {
                    entries,
                    device_cmyk,
                    is_gray,
                    named_planes: named_planes_set.into_iter().collect(),
                },
                spot_names_set.into_iter().collect(),
            ))
        }
        b"DeviceRGB" => {
            let transform = SharedTransform(resolver.srgb_to_press(intent, op_idx)?);
            Ok((
                ResolvedImageSpace::IccToPress {
                    transform,
                    in_channels: 3,
                    device_cmyk: false,
                },
                Vec::new(),
            ))
        }
        b"ICCBased" => {
            let Some(icc_obj) = decl.icc_object() else {
                return unsupported(op_idx, "ICCBased stream reference missing");
            };
            let Some(embedded) = retained.icc_profile(icc_obj) else {
                return unsupported(op_idx, "ICCBased profile stream missing");
            };
            let parsed =
                Profile::parse(embedded.bytes.as_ref(), &IccLimits::default()).map_err(|_| {
                    NativePlateError::Unsupported {
                        operation: op_idx,
                        reason: "malformed ICCBased profile",
                    }
                })?;
            let in_channels = exprim_color::cmm::channels(parsed.space).map_err(|_| {
                NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "unsupported ICCBased color space",
                }
            })?;
            if parsed.space == *b"CMYK" && resolver.press_hash() == Some(embedded.sha256) {
                return Ok((
                    ResolvedImageSpace::DeviceCmyk { device_cmyk: true },
                    Vec::new(),
                ));
            }
            let transform = SharedTransform(resolver.compile_to_press(
                embedded.bytes.as_ref(),
                embedded.sha256,
                intent,
                op_idx,
            )?);
            Ok((
                ResolvedImageSpace::IccToPress {
                    transform,
                    in_channels,
                    device_cmyk: parsed.space == *b"CMYK",
                },
                Vec::new(),
            ))
        }
        b"CalGray" | b"CalRGB" | b"Lab" => {
            if !resolver.has_press_profile() {
                return unsupported(op_idx, "press profile required for color conversion");
            }
            let spec = parse_calibrated_spec(document, context, decl, true, op_idx)?;
            let lab_to_press = SharedTransform(resolver.lab_to_press(intent, op_idx)?);
            Ok((
                ResolvedImageSpace::CalibratedToPress { spec, lab_to_press },
                Vec::new(),
            ))
        }
        _ => unsupported(op_idx, "unsupported image colour space family"),
    }
}

// ---------------------------------------------------------------------------
// Shading resolution & evaluation (Types 1, 2, 3 in authored color space)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn resolve_shading(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    retained: &RetainedPagePrint,
    definition: &PdfObject,
    decl: &ColorSpaceDeclaration,
    shading_to_device: Matrix,
    intent: Intent,
    spots: &[String],
    op_idx: Option<usize>,
    resolver: &mut ColorResolver<'_>,
) -> Result<(ResolvedShading, Vec<String>), NativePlateError> {
    let device_to_shading = shading_to_device
        .invert()
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "non-invertible shading transform",
        })?;
    let dict = definition.as_dict().ok_or(NativePlateError::Unsupported {
        operation: op_idx,
        reason: "shading definition is not a dictionary",
    })?;
    let shading_type = dict_entry(document, dict, b"ShadingType")
        .and_then(|v| resolve_obj(document, context, v))
        .and_then(|v| v.as_int())
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "missing shading type",
        })?;

    let (kind, default_domain, dims) = match shading_type {
        1 => {
            let domain = read_number_array::<4>(document, context, dict, b"Domain")
                .unwrap_or([0.0, 1.0, 0.0, 1.0]);
            let mat = read_number_array::<6>(document, context, dict, b"Matrix")
                .map(|m| Matrix {
                    a: m[0],
                    b: m[1],
                    c: m[2],
                    d: m[3],
                    e: m[4],
                    f: m[5],
                })
                .unwrap_or(Matrix::IDENTITY);
            let shading_to_domain = mat.invert().ok_or(NativePlateError::Unsupported {
                operation: op_idx,
                reason: "non-invertible Type 1 shading matrix",
            })?;
            (
                ShadingGeometry::FunctionBased { shading_to_domain },
                [
                    domain[0] as f32,
                    domain[1] as f32,
                    domain[2] as f32,
                    domain[3] as f32,
                ],
                2usize,
            )
        }
        2 => {
            let coords = read_number_array::<4>(document, context, dict, b"Coords").ok_or(
                NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "invalid axial shading Coords",
                },
            )?;
            let dx = coords[2] - coords[0];
            let dy = coords[3] - coords[1];
            let denom = dx * dx + dy * dy;
            if !denom.is_finite() || denom <= 1e-18 {
                return unsupported(op_idx, "degenerate axial shading Coords");
            }
            let d2 =
                read_number_array::<2>(document, context, dict, b"Domain").unwrap_or([0.0, 1.0]);
            (
                ShadingGeometry::Axial {
                    x0: coords[0],
                    y0: coords[1],
                    dx,
                    dy,
                    denom,
                },
                [d2[0] as f32, d2[1] as f32, 0.0, 1.0],
                1usize,
            )
        }
        3 => {
            let coords = read_number_array::<6>(document, context, dict, b"Coords").ok_or(
                NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "invalid radial shading Coords",
                },
            )?;
            let d2 =
                read_number_array::<2>(document, context, dict, b"Domain").unwrap_or([0.0, 1.0]);
            (
                ShadingGeometry::Radial {
                    x0: coords[0],
                    y0: coords[1],
                    r0: coords[2],
                    dx: coords[3] - coords[0],
                    dy: coords[4] - coords[1],
                    dr: coords[5] - coords[2],
                },
                [d2[0] as f32, d2[1] as f32, 0.0, 1.0],
                1usize,
            )
        }
        _ => return unsupported(op_idx, "unsupported shading type"),
    };

    let extend = read_bool_pair(document, context, dict, b"Extend").unwrap_or([false, false]);
    let fn_obj = dict_entry(document, dict, b"Function")
        .and_then(|v| resolve_obj(document, context, v))
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "shading Function missing",
        })?;
    let functions = parse_function_list(document, context, &fn_obj, dims, op_idx)?;
    let (output_space, spot_names) = resolve_shading_space(
        document, context, retained, decl, intent, spots, op_idx, resolver,
    )?;

    Ok((
        ResolvedShading {
            kind,
            device_to_shading,
            domain: default_domain,
            extend,
            functions,
            output_space,
        },
        spot_names,
    ))
}

#[allow(clippy::too_many_arguments)]
fn resolve_shading_space(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    retained: &RetainedPagePrint,
    decl: &ColorSpaceDeclaration,
    intent: Intent,
    spots: &[String],
    op_idx: Option<usize>,
    resolver: &mut ColorResolver<'_>,
) -> Result<(ShadingOutputSpace, Vec<String>), NativePlateError> {
    match decl.family.as_ref() {
        b"DeviceCMYK" => Ok((
            ShadingOutputSpace::DeviceCmyk { device_cmyk: true },
            Vec::new(),
        )),
        b"DeviceGray" => Ok((ShadingOutputSpace::DeviceGray, Vec::new())),
        b"Separation" | b"DeviceN" => {
            let names = read_colorant_names(
                document,
                context,
                decl,
                resolver.allow_registration_all,
                op_idx,
            )?;
            if decl.family.as_ref() == b"Separation" {
                match names.first().map(String::as_str) {
                    Some("None") => return Ok((ShadingOutputSpace::Noop, Vec::new())),
                    Some("All") => return Ok((ShadingOutputSpace::All, spots.to_vec())),
                    _ => {}
                }
            }
            let mut channel_planes = Vec::with_capacity(names.len());
            let mut spot_names = Vec::new();
            for name in &names {
                if name == "None" {
                    channel_planes.push(None);
                } else {
                    let p = map_colorant_plane(name, spots);
                    if let Some(plane) = p
                        && plane >= PROCESS_PLANES
                    {
                        spot_names.push(name.clone());
                    }
                    channel_planes.push(p);
                }
            }
            Ok((
                ShadingOutputSpace::Named {
                    components: names.len(),
                    channel_planes,
                },
                spot_names,
            ))
        }
        b"DeviceRGB" => {
            let transform = SharedTransform(resolver.srgb_to_press(intent, op_idx)?);
            Ok((
                ShadingOutputSpace::IccToPress {
                    transform,
                    in_channels: 3,
                },
                Vec::new(),
            ))
        }
        b"ICCBased" => {
            let Some(icc_obj) = decl.icc_object() else {
                return unsupported(op_idx, "ICCBased stream reference missing");
            };
            let Some(embedded) = retained.icc_profile(icc_obj) else {
                return unsupported(op_idx, "ICCBased profile stream missing");
            };
            let parsed =
                Profile::parse(embedded.bytes.as_ref(), &IccLimits::default()).map_err(|_| {
                    NativePlateError::Unsupported {
                        operation: op_idx,
                        reason: "malformed ICCBased profile",
                    }
                })?;
            let in_channels = exprim_color::cmm::channels(parsed.space).map_err(|_| {
                NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "unsupported ICCBased color space",
                }
            })?;
            if parsed.space == *b"CMYK" && resolver.press_hash() == Some(embedded.sha256) {
                return Ok((
                    ShadingOutputSpace::DeviceCmyk { device_cmyk: true },
                    Vec::new(),
                ));
            }
            let transform = SharedTransform(resolver.compile_to_press(
                embedded.bytes.as_ref(),
                embedded.sha256,
                intent,
                op_idx,
            )?);
            Ok((
                ShadingOutputSpace::IccToPress {
                    transform,
                    in_channels,
                },
                Vec::new(),
            ))
        }
        b"CalGray" | b"CalRGB" | b"Lab" => {
            if !resolver.has_press_profile() {
                return unsupported(op_idx, "press profile required for color conversion");
            }
            let spec = parse_calibrated_spec(document, context, decl, false, op_idx)?;
            let lab_to_press = SharedTransform(resolver.lab_to_press(intent, op_idx)?);
            Ok((
                ShadingOutputSpace::CalibratedToPress { spec, lab_to_press },
                Vec::new(),
            ))
        }
        _ => unsupported(op_idx, "unsupported shading colour space"),
    }
}

fn eval_shading_param(shading: &ResolvedShading, x: u32, y: u32) -> Option<[f32; 2]> {
    let p = shading.device_to_shading.apply(Point {
        x: f64::from(x) + 0.5,
        y: f64::from(y) + 0.5,
    });
    match shading.kind {
        ShadingGeometry::FunctionBased { shading_to_domain } => {
            let d = shading_to_domain.apply(p);
            let u = d.x as f32;
            let v = d.y as f32;
            if u < shading.domain[0]
                || u > shading.domain[1]
                || v < shading.domain[2]
                || v > shading.domain[3]
            {
                return None;
            }
            Some([u, v])
        }
        ShadingGeometry::Axial {
            x0,
            y0,
            dx,
            dy,
            denom,
        } => {
            let mut s = ((p.x - x0) * dx + (p.y - y0) * dy) / denom;
            if s < 0.0 {
                if !shading.extend[0] {
                    return None;
                }
                s = 0.0;
            } else if s > 1.0 {
                if !shading.extend[1] {
                    return None;
                }
                s = 1.0;
            }
            let t =
                f64::from(shading.domain[0]) + s * f64::from(shading.domain[1] - shading.domain[0]);
            Some([t as f32, 0.0])
        }
        ShadingGeometry::Radial {
            x0,
            y0,
            r0,
            dx,
            dy,
            dr,
        } => {
            let px = p.x - x0;
            let py = p.y - y0;
            let a = dx * dx + dy * dy - dr * dr;
            let b = -2.0 * (px * dx + py * dy + r0 * dr);
            let c = px * px + py * py - r0 * r0;
            let mut chosen: Option<f64> = None;
            let try_root = |s: f64, best: &mut Option<f64>| {
                if !s.is_finite() || r0 + s * dr < 0.0 {
                    return;
                }
                if s < 0.0 && !shading.extend[0] {
                    return;
                }
                if s > 1.0 && !shading.extend[1] {
                    return;
                }
                if best.is_none_or(|cur| s > cur) {
                    *best = Some(s);
                }
            };
            if a.abs() <= 1e-12 {
                if b.abs() > 1e-12 {
                    try_root(-c / b, &mut chosen);
                }
            } else {
                let disc = b * b - 4.0 * a * c;
                if disc >= 0.0 {
                    let sq = disc.sqrt();
                    try_root((-b + sq) / (2.0 * a), &mut chosen);
                    try_root((-b - sq) / (2.0 * a), &mut chosen);
                }
            }
            let s = chosen?.clamp(0.0, 1.0);
            let t =
                f64::from(shading.domain[0]) + s * f64::from(shading.domain[1] - shading.domain[0]);
            Some([t as f32, 0.0])
        }
    }
}

fn eval_shading_components(shading: &ResolvedShading, param: [f32; 2], out: &mut Vec<f32>) {
    out.clear();
    let dims = match shading.kind {
        ShadingGeometry::FunctionBased { .. } => 2,
        ShadingGeometry::Axial { .. } | ShadingGeometry::Radial { .. } => 1,
    };
    for func in &shading.functions {
        out.extend(func.eval_n(&param[..dims]));
    }
}

fn parse_function_list(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    obj: &PdfObject,
    expected_inputs: usize,
    op_idx: Option<usize>,
) -> Result<Vec<Function>, NativePlateError> {
    match obj {
        PdfObject::Array(items) if !items.is_empty() && items.len() <= 32 => {
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                let resolved =
                    resolve_obj(document, context, item).ok_or(NativePlateError::Unsupported {
                        operation: op_idx,
                        reason: "unresolved shading function",
                    })?;
                out.push(parse_single_function(
                    document,
                    context,
                    &resolved,
                    expected_inputs,
                    op_idx,
                )?);
            }
            Ok(out)
        }
        _ => Ok(vec![parse_single_function(
            document,
            context,
            obj,
            expected_inputs,
            op_idx,
        )?]),
    }
}

fn parse_single_function(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    obj: &PdfObject,
    expected_inputs: usize,
    op_idx: Option<usize>,
) -> Result<Function, NativePlateError> {
    let dict = obj.as_dict().ok_or(NativePlateError::Unsupported {
        operation: op_idx,
        reason: "shading function is not a dictionary",
    })?;
    let ftype = dict_entry(document, dict, b"FunctionType")
        .and_then(|v| resolve_obj(document, context, v))
        .and_then(|v| v.as_int())
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "missing FunctionType",
        })?;
    let domain_vec = read_number_vec(document, context, dict, b"Domain").ok_or(
        NativePlateError::Unsupported {
            operation: op_idx,
            reason: "missing function Domain",
        },
    )?;
    if domain_vec.len() != expected_inputs * 2 {
        return unsupported(op_idx, "function Domain arity mismatch");
    }
    match ftype {
        2 => {
            if expected_inputs != 1 {
                return unsupported(op_idx, "Type 2 function requires 1 input");
            }
            let c0 = read_number_vec(document, context, dict, b"C0").unwrap_or_else(|| vec![0.0]);
            let c1 = read_number_vec(document, context, dict, b"C1").unwrap_or_else(|| vec![1.0]);
            if c0.len() != c1.len() || c0.is_empty() {
                return unsupported(op_idx, "Type 2 C0/C1 length mismatch");
            }
            let n = dict_entry(document, dict, b"N")
                .and_then(|v| resolve_obj(document, context, v))
                .and_then(|v| v.as_number())
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Type 2 missing exponent N",
                })?;
            Ok(Function::Exponential {
                domain: [domain_vec[0] as f32, domain_vec[1] as f32],
                c0: c0.into_iter().map(|v| v as f32).collect(),
                c1: c1.into_iter().map(|v| v as f32).collect(),
                n: n as f32,
            })
        }
        3 => {
            if expected_inputs != 1 {
                return unsupported(op_idx, "Type 3 function requires 1 input");
            }
            let subs_obj = dict_entry(document, dict, b"Functions")
                .and_then(|v| resolve_obj(document, context, v))
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Type 3 Functions missing",
                })?;
            let PdfObject::Array(sub_items) = subs_obj.as_ref() else {
                return unsupported(op_idx, "Type 3 Functions not an array");
            };
            let mut functions = Vec::with_capacity(sub_items.len());
            for item in sub_items.iter() {
                let resolved =
                    resolve_obj(document, context, item).ok_or(NativePlateError::Unsupported {
                        operation: op_idx,
                        reason: "Type 3 subfunction missing",
                    })?;
                functions.push(parse_single_function(
                    document, context, &resolved, 1, op_idx,
                )?);
            }
            let bounds = read_number_vec(document, context, dict, b"Bounds").unwrap_or_default();
            let encode_raw = read_number_vec(document, context, dict, b"Encode").ok_or(
                NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Type 3 Encode missing",
                },
            )?;
            if encode_raw.len() != functions.len() * 2 {
                return unsupported(op_idx, "Type 3 Encode length mismatch");
            }
            let encode = encode_raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| [c[0] as f32, c[1] as f32])
                .collect();
            Ok(Function::Stitching {
                domain: [domain_vec[0] as f32, domain_vec[1] as f32],
                functions,
                bounds: bounds.into_iter().map(|v| v as f32).collect(),
                encode,
            })
        }
        0 => parse_sampled_function(
            document,
            context,
            obj,
            dict,
            &domain_vec,
            expected_inputs,
            op_idx,
        ),
        _ => unsupported(op_idx, "unsupported shading FunctionType"),
    }
}

fn parse_sampled_function(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    obj: &PdfObject,
    dict: &exprim_core::inspect::object::Dictionary,
    domain_vec: &[f64],
    expected_inputs: usize,
    op_idx: Option<usize>,
) -> Result<Function, NativePlateError> {
    let PdfObject::Stream(stream) = obj else {
        return unsupported(op_idx, "Type 0 function must be a stream");
    };
    let size_raw =
        read_number_vec(document, context, dict, b"Size").ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Type 0 Size missing",
        })?;
    if size_raw.len() != expected_inputs {
        return unsupported(op_idx, "Type 0 Size arity mismatch");
    }
    let size: Vec<usize> = size_raw
        .iter()
        .map(|&v| v.round().max(1.0) as usize)
        .collect();
    let range_raw = read_number_vec(document, context, dict, b"Range").ok_or(
        NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Type 0 Range missing",
        },
    )?;
    if range_raw.is_empty() || !range_raw.len().is_multiple_of(2) {
        return unsupported(op_idx, "Type 0 Range invalid");
    }
    let n_out = range_raw.len() / 2;
    let bps = dict_entry(document, dict, b"BitsPerSample")
        .and_then(|v| resolve_obj(document, context, v))
        .and_then(|v| v.as_int())
        .filter(|&b| matches!(b, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32))
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Type 0 BitsPerSample invalid",
        })? as usize;
    let total_points = size
        .iter()
        .try_fold(1usize, |acc, &s| acc.checked_mul(s))
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Type 0 grid size overflow",
        })?;
    let total_samples = total_points
        .checked_mul(n_out)
        .filter(|&n| n <= 1_048_576)
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Type 0 sample count exceeds limit",
        })?;
    let max_bytes = total_samples
        .checked_mul(bps)
        .map(|bits| bits.div_ceil(8))
        .unwrap_or(0)
        .max(1024);
    let bytes = document.decode_stream_data(stream, context).map_err(|_| {
        NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Type 0 sample stream decode failed",
        }
    })?;
    if bytes.len() > max_bytes.saturating_add(4096) {
        return unsupported(op_idx, "Type 0 sample stream exceeds limit");
    }
    let max_val = ((1u64 << bps) - 1) as f64;
    let mut samples = Vec::with_capacity(total_samples);
    for i in 0..total_samples {
        let raw = read_bits_be(&bytes, i * bps, bps);
        samples.push((f64::from(raw) / max_val) as f32);
    }
    let decode: Vec<[f32; 2]> = read_number_vec(document, context, dict, b"Decode")
        .filter(|d| d.len() == n_out * 2)
        .unwrap_or(range_raw)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32])
        .collect();
    let encode: Vec<[f32; 2]> = read_number_vec(document, context, dict, b"Encode")
        .filter(|e| e.len() == expected_inputs * 2)
        .map(|e| {
            e.as_chunks::<2>()
                .0
                .iter()
                .map(|c| [c[0] as f32, c[1] as f32])
                .collect()
        })
        .unwrap_or_else(|| size.iter().map(|&s| [0.0, (s - 1) as f32]).collect());

    if expected_inputs == 1 {
        Ok(Function::Sampled {
            domain: [domain_vec[0] as f32, domain_vec[1] as f32],
            encode: encode[0],
            size: size[0],
            n_out,
            decode,
            samples,
        })
    } else {
        Ok(Function::SampledN {
            domain: domain_vec
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| [c[0] as f32, c[1] as f32])
                .collect(),
            encode,
            size,
            n_out,
            decode,
            samples,
        })
    }
}

fn read_bits_be(data: &[u8], bit: usize, bits: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..bits {
        let b = bit + i;
        let shift = 7 - (b % 8);
        let bitval = data.get(b / 8).map_or(0, |byte| (byte >> shift) & 1);
        v = (v << 1) | u32::from(bitval);
    }
    v
}

// ---------------------------------------------------------------------------
// Strip rendering engine
// ---------------------------------------------------------------------------

struct ActiveDrawState<'a> {
    operation: PrintOperationRef,
    role: CoverageRole,
    alpha: u16,
    blend: PlateBlendMode,
    prepared: &'a PreparedDraw,
}

struct StripRenderContext<'a> {
    page: &'a PreparedPageInner,
    stack: PlateGroupStack,
    start_row: u32,
    budget_bytes: usize,
    active_draw: Option<ActiveDrawState<'a>>,
    active_soft_mask: Option<StripSoftMask>,
    plane_count: usize,
    named_scratch: Vec<Option<u16>>,
    shape_scratch: Vec<u16>,
    opacity_scratch: Vec<u16>,
    img_planes: Vec<Vec<u16>>,
    icc_in_scratch: Vec<u16>,
    icc_out_scratch: Vec<u16>,
    shading_comps: Vec<f32>,
}

impl<'a> StripRenderContext<'a> {
    fn new(
        page: &'a PreparedPageInner,
        stack: PlateGroupStack,
        start_row: u32,
        budget_bytes: usize,
    ) -> Self {
        let plane_count = PROCESS_PLANES + page.spots.len();
        Self {
            page,
            stack,
            start_row,
            budget_bytes,
            active_draw: None,
            active_soft_mask: None,
            plane_count,
            named_scratch: Vec::with_capacity(plane_count),
            shape_scratch: Vec::new(),
            opacity_scratch: Vec::new(),
            img_planes: (0..plane_count).map(|_| Vec::new()).collect(),
            icc_in_scratch: Vec::new(),
            icc_out_scratch: Vec::new(),
            shading_comps: Vec::new(),
        }
    }

    #[allow(
        clippy::excessive_nesting,
        reason = "PDF coverage event state machine dispatching draws, clips, and transparency groups"
    )]
    fn handle_event(&mut self, event: CoverageEvent<'_>) -> Result<(), NativePlateError> {
        match event {
            CoverageEvent::BeginDraw {
                operation,
                role,
                alpha,
                blend_mode,
            } => {
                let prepared =
                    self.page
                        .draws
                        .get(&operation)
                        .ok_or(NativePlateError::Unsupported {
                            operation: operation.page_index(),
                            reason: "draw missing from retained print table",
                        })?;
                self.active_draw = Some(ActiveDrawState {
                    operation,
                    role,
                    alpha,
                    blend: PlateBlendMode::from(blend_mode),
                    prepared,
                });
                Ok(())
            }
            CoverageEvent::CoverageRow(row) => self.handle_coverage_row(row),
            CoverageEvent::ImageRow(slice) => self.handle_image_row(slice),
            CoverageEvent::EndDraw { .. } => {
                self.active_draw = None;
                Ok(())
            }
            CoverageEvent::BeginGroup {
                bounds_px,
                isolated,
                knockout,
                alpha,
                blend_mode,
                ..
            } => {
                // ISO 32000-1 §11.6.6: suspend active soft mask on group entry
                // and apply it when compositing the group on EndGroup.
                let entry_mask = self.active_soft_mask.take();
                self.stack.push_group(
                    bounds_px,
                    self.start_row,
                    isolated,
                    knockout,
                    alpha,
                    PlateBlendMode::from(blend_mode),
                    entry_mask,
                )?;
                Ok(())
            }
            CoverageEvent::EndGroup { .. } => {
                let restored_mask = self.stack.pop_group(self.start_row)?;
                self.active_soft_mask = restored_mask;
                Ok(())
            }
            CoverageEvent::SetSoftMask { mask } => {
                self.active_soft_mask = match mask {
                    None => None,
                    Some(m) => Some(self.copy_soft_mask(m)?),
                };
                Ok(())
            }
            _ => unsupported(None, "unrecognized coverage event"),
        }
    }

    fn copy_soft_mask(
        &self,
        mask: SoftMaskStripRef<'_>,
    ) -> Result<StripSoftMask, NativePlateError> {
        let byte_len = mask
            .samples
            .len()
            .saturating_mul(std::mem::size_of::<u16>());
        if byte_len > self.budget_bytes {
            return Err(NativePlateError::Plate(PlateError::BudgetExceeded));
        }
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(mask.samples.len())
            .map_err(|_| PlateError::AllocationFailed)?;
        if let Some(adj) = self.page.luminosity_mask_scale {
            for &s in mask.samples {
                let cov = f32::from(s) / 65_535.0;
                let lum = ((1.0 - cov) * adj.backdrop_lum + cov * adj.draw_lum).clamp(0.0, 1.0);
                samples.push((f64::from(lum) * 65_535.0 + 0.5) as u16);
            }
        } else {
            samples.extend_from_slice(mask.samples);
        }
        Ok(StripSoftMask {
            bounds_px: mask.bounds_px,
            outside: mask.outside,
            samples,
        })
    }

    fn handle_coverage_row(&mut self, row: CoverageRow<'_>) -> Result<(), NativePlateError> {
        let Some(active) = self.active_draw.as_ref() else {
            return Ok(());
        };
        if active.alpha == 0 {
            return Ok(());
        }
        let y_abs = row.y;
        let y_local = y_abs.saturating_sub(self.start_row);
        let alpha = active.alpha;
        let blend = active.blend;
        let role = active.role;
        let prepared = active.prepared;

        match role {
            CoverageRole::Shading => {
                let Some(sh_paint) = prepared.shading.as_ref() else {
                    return Ok(());
                };
                self.paint_shading_row(
                    y_abs,
                    y_local,
                    row.runs,
                    &sh_paint.shading,
                    sh_paint.mode,
                    blend,
                    alpha,
                )
            }
            CoverageRole::Fill | CoverageRole::TextFill | CoverageRole::ImageMaskStencil => {
                let Some(sub) = prepared.fill.as_ref() else {
                    return Ok(());
                };
                self.paint_sub_paint_row(y_abs, y_local, row.runs, sub, blend, alpha)
            }
            CoverageRole::Stroke | CoverageRole::TextStroke => {
                let Some(sub) = prepared.stroke.as_ref() else {
                    return Ok(());
                };
                self.paint_sub_paint_row(y_abs, y_local, row.runs, sub, blend, alpha)
            }
            _ => unsupported(
                active.operation.page_index(),
                "unsupported coverage role for vector draw",
            ),
        }
    }

    #[allow(
        clippy::excessive_nesting,
        reason = "per-span planar ink compositing numeric kernel"
    )]
    fn paint_sub_paint_row(
        &mut self,
        y_abs: u32,
        y_local: u32,
        runs: &[CoverageRun<'_>],
        sub: &PreparedSubPaint,
        blend: PlateBlendMode,
        alpha: u16,
    ) -> Result<(), NativePlateError> {
        let mode = sub.mode;
        if let ResolvedPaint::Shading(ref shading) = sub.paint {
            return self.paint_shading_row(y_abs, y_local, runs, shading, mode, blend, alpha);
        }
        if matches!(sub.paint, ResolvedPaint::Noop) {
            return Ok(());
        }

        // Prepare source InkPaint into scratch if Named/DeviceGray-overprint.
        let use_cmyk = match &sub.paint {
            ResolvedPaint::Process {
                cmyk,
                device_cmyk: true,
            } => Some(*cmyk),
            ResolvedPaint::DeviceGray(k) if mode == PaintMode::Knockout => Some([0, 0, 0, *k]),
            _ => None,
        };
        if use_cmyk.is_none() {
            self.named_scratch.clear();
            self.named_scratch.resize(self.plane_count, None);
            match &sub.paint {
                ResolvedPaint::Process { cmyk, .. } => {
                    for (slot, &v) in self.named_scratch.iter_mut().zip(cmyk.iter()) {
                        *slot = Some(v);
                    }
                }
                ResolvedPaint::DeviceGray(k) => {
                    // ISO 32000-1 §8.6.7: DeviceGray sets all four process
                    // channels (C=M=Y=0, K=1-g) and is never eligible for OPM=1
                    // zero-preservation; overprinting only preserves spot plates.
                    self.named_scratch[0] = Some(0);
                    self.named_scratch[1] = Some(0);
                    self.named_scratch[2] = Some(0);
                    self.named_scratch[3] = Some(*k);
                }
                ResolvedPaint::Named(entries) => {
                    for &(plane, val) in entries {
                        if let Some(slot) = self.named_scratch.get_mut(plane) {
                            *slot = Some(val);
                        }
                    }
                }
                ResolvedPaint::All(val) => {
                    self.named_scratch.fill(Some(*val));
                }
                ResolvedPaint::Noop | ResolvedPaint::Shading(_) => {}
            }
        }
        let has_mask = self.active_soft_mask.is_some();
        for run in runs {
            match *run {
                CoverageRun::Solid { x0, x1, coverage } => {
                    if !has_mask {
                        let source = match use_cmyk {
                            Some(cmyk) => InkPaint::DeviceCmyk(cmyk),
                            None => InkPaint::Named(&self.named_scratch),
                        };
                        self.stack.paint_solid_span(
                            y_local, x0, x1, source, mode, blend, coverage, alpha,
                        )?;
                    } else {
                        let len = (x1 - x0) as usize;
                        self.shape_scratch.clear();
                        self.shape_scratch.resize(len, coverage);
                        Self::fill_opacity_into(
                            self.active_soft_mask.as_ref(),
                            &mut self.opacity_scratch,
                            x0,
                            y_abs,
                            len,
                            alpha,
                        );
                        let source = match use_cmyk {
                            Some(cmyk) => InkPaint::DeviceCmyk(cmyk),
                            None => InkPaint::Named(&self.named_scratch),
                        };
                        self.stack.paint_coverage_span(
                            y_local,
                            x0,
                            source,
                            mode,
                            blend,
                            &self.shape_scratch,
                            &self.opacity_scratch,
                        )?;
                    }
                }
                CoverageRun::Samples { x0, samples } => {
                    let len = samples.len();
                    Self::fill_opacity_into(
                        self.active_soft_mask.as_ref(),
                        &mut self.opacity_scratch,
                        x0,
                        y_abs,
                        len,
                        alpha,
                    );
                    let source = match use_cmyk {
                        Some(cmyk) => InkPaint::DeviceCmyk(cmyk),
                        None => InkPaint::Named(&self.named_scratch),
                    };
                    self.stack.paint_coverage_span(
                        y_local,
                        x0,
                        source,
                        mode,
                        blend,
                        samples,
                        &self.opacity_scratch,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::excessive_nesting,
        reason = "per-pixel shading evaluation numeric kernel across ink planes"
    )]
    fn paint_shading_row(
        &mut self,
        y_abs: u32,
        y_local: u32,
        runs: &[CoverageRun<'_>],
        shading: &ResolvedShading,
        mode: PaintMode,
        blend: PlateBlendMode,
        alpha: u16,
    ) -> Result<(), NativePlateError> {
        if matches!(shading.output_space, ShadingOutputSpace::Noop) {
            return Ok(());
        }
        for run in runs {
            let (x0, len) = match *run {
                CoverageRun::Solid { x0, x1, .. } => (x0, (x1 - x0) as usize),
                CoverageRun::Samples { x0, samples } => (x0, samples.len()),
            };
            if len == 0 {
                continue;
            }
            self.shape_scratch.clear();
            self.opacity_scratch.clear();
            for plane in &mut self.img_planes {
                plane.clear();
            }

            let mut active_planes = vec![false; self.plane_count];
            let mut device_cmyk = false;
            match &shading.output_space {
                ShadingOutputSpace::DeviceCmyk { device_cmyk: dc } => {
                    device_cmyk = *dc;
                    for slot in active_planes.iter_mut().take(PROCESS_PLANES) {
                        *slot = true;
                    }
                }
                ShadingOutputSpace::DeviceGray => {
                    for slot in active_planes.iter_mut().take(PROCESS_PLANES) {
                        *slot = true;
                    }
                }
                ShadingOutputSpace::Named { channel_planes, .. } => {
                    for p in channel_planes.iter().flatten() {
                        active_planes[*p] = true;
                    }
                }
                ShadingOutputSpace::IccToPress { .. }
                | ShadingOutputSpace::CalibratedToPress { .. } => {
                    for slot in active_planes.iter_mut().take(PROCESS_PLANES) {
                        *slot = true;
                    }
                }
                ShadingOutputSpace::All => {
                    active_planes.fill(true);
                }
                ShadingOutputSpace::Noop => return Ok(()),
            }
            for (p, &active) in active_planes.iter().enumerate() {
                if active {
                    self.img_planes[p].resize(len, 0);
                }
            }

            let mut icc_tmp = [0u16; 4];
            let mut cmyk_tmp = [0u16; 4];

            for offset in 0..len {
                let x = x0 + offset as u32;
                let geom_cov = match *run {
                    CoverageRun::Solid { coverage, .. } => coverage,
                    CoverageRun::Samples { samples, .. } => samples[offset],
                };
                let Some(param) = eval_shading_param(shading, x, y_abs) else {
                    self.shape_scratch.push(0);
                    self.opacity_scratch.push(0);
                    continue;
                };
                eval_shading_components(shading, param, &mut self.shading_comps);
                self.shape_scratch.push(geom_cov);
                let mask_q = self
                    .active_soft_mask
                    .as_ref()
                    .map_or(65_535, |m| m.sample(x, y_abs));
                self.opacity_scratch.push(mul_u16(alpha, mask_q));

                match &shading.output_space {
                    ShadingOutputSpace::DeviceCmyk { .. } => {
                        for p in 0..PROCESS_PLANES {
                            let v = self.shading_comps.get(p).copied().unwrap_or(0.0);
                            self.img_planes[p][offset] = f32_norm_to_u16(v);
                        }
                    }
                    ShadingOutputSpace::DeviceGray => {
                        let g = self.shading_comps.first().copied().unwrap_or(0.0);
                        let k = 65_535 - f32_norm_to_u16(g);
                        self.img_planes[3][offset] = k;
                    }
                    ShadingOutputSpace::Named {
                        channel_planes,
                        components,
                    } => {
                        for (c_idx, plane_opt) in
                            channel_planes.iter().enumerate().take(*components)
                        {
                            if let Some(p) = plane_opt {
                                let v = self.shading_comps.get(c_idx).copied().unwrap_or(0.0);
                                self.img_planes[*p][offset] = f32_norm_to_u16(v);
                            }
                        }
                    }
                    ShadingOutputSpace::IccToPress {
                        transform,
                        in_channels,
                    } => {
                        for (c, slot) in icc_tmp.iter_mut().enumerate().take(*in_channels) {
                            let v = self.shading_comps.get(c).copied().unwrap_or(0.0);
                            *slot = f32_norm_to_u16(v);
                        }
                        transform
                            .0
                            .apply(&icc_tmp[..*in_channels], &mut cmyk_tmp)
                            .map_err(|_| NativePlateError::Unsupported {
                                operation: None,
                                reason: "shading ICC conversion failed",
                            })?;
                        for (plane, &val) in self.img_planes.iter_mut().zip(cmyk_tmp.iter()) {
                            plane[offset] = val;
                        }
                    }
                    ShadingOutputSpace::CalibratedToPress { spec, lab_to_press } => {
                        let lab16 = calibrated_f32_to_lab16(spec, &self.shading_comps, None)?;
                        lab_to_press.0.apply(&lab16, &mut cmyk_tmp).map_err(|_| {
                            NativePlateError::Unsupported {
                                operation: None,
                                reason: "shading calibrated conversion failed",
                            }
                        })?;
                        for (plane, &val) in self.img_planes.iter_mut().zip(cmyk_tmp.iter()) {
                            plane[offset] = val;
                        }
                    }
                    ShadingOutputSpace::All => {
                        let v = f32_norm_to_u16(self.shading_comps.first().copied().unwrap_or(0.0));
                        for plane in &mut self.img_planes {
                            plane[offset] = v;
                        }
                    }
                    ShadingOutputSpace::Noop => {}
                }
            }

            let plane_refs: Vec<Option<&[u16]>> = (0..self.plane_count)
                .map(|p| active_planes[p].then_some(self.img_planes[p].as_slice()))
                .collect();
            self.stack.paint_image_span(
                y_local,
                x0,
                &plane_refs,
                device_cmyk,
                mode,
                blend,
                &self.shape_scratch,
                &self.opacity_scratch,
            )?;
        }
        Ok(())
    }

    #[allow(
        clippy::excessive_nesting,
        reason = "per-row authored-space image color conversion and plane dispatch kernel"
    )]
    fn handle_image_row(&mut self, slice: ImageRowSlice<'_>) -> Result<(), NativePlateError> {
        let Some(active) = self.active_draw.as_ref() else {
            return Ok(());
        };
        if active.alpha == 0 || slice.len == 0 {
            return Ok(());
        }
        let op_idx = active.operation.page_index();
        let alpha = active.alpha;
        let blend = active.blend;
        let Some(img) = active.prepared.image.as_ref() else {
            return Ok(());
        };
        let len = slice.len as usize;
        let comps = slice.components_per_pixel as usize;
        let y_abs = slice.y;
        let y_local = y_abs.saturating_sub(self.start_row);
        let mode = img.mode;

        Self::fill_opacity_into(
            self.active_soft_mask.as_ref(),
            &mut self.opacity_scratch,
            slice.x0,
            y_abs,
            len,
            alpha,
        );
        for plane in &mut self.img_planes {
            plane.clear();
        }
        let mut active_planes = vec![false; self.plane_count];
        let mut device_cmyk = false;

        match &img.space {
            ResolvedImageSpace::Noop => return Ok(()),
            ResolvedImageSpace::All => {
                if comps != 1 {
                    return unsupported(op_idx, "Separation /All image component count mismatch");
                }
                for (active_slot, plane) in active_planes.iter_mut().zip(self.img_planes.iter_mut())
                {
                    *active_slot = true;
                    plane.resize(len, 0);
                    plane.copy_from_slice(&slice.components[..len]);
                }
            }
            ResolvedImageSpace::DeviceCmyk { device_cmyk: dc } => {
                if comps != 4 {
                    return unsupported(op_idx, "DeviceCMYK image component count mismatch");
                }
                device_cmyk = *dc;
                for (active_slot, plane) in active_planes
                    .iter_mut()
                    .zip(self.img_planes.iter_mut())
                    .take(PROCESS_PLANES)
                {
                    *active_slot = true;
                    plane.resize(len, 0);
                }
                for i in 0..len {
                    let base = i * 4;
                    self.img_planes[0][i] = slice.components[base];
                    self.img_planes[1][i] = slice.components[base + 1];
                    self.img_planes[2][i] = slice.components[base + 2];
                    self.img_planes[3][i] = slice.components[base + 3];
                }
            }
            ResolvedImageSpace::DeviceGray => {
                if comps != 1 {
                    return unsupported(op_idx, "DeviceGray image component count mismatch");
                }
                for (active_slot, plane) in active_planes
                    .iter_mut()
                    .zip(self.img_planes.iter_mut())
                    .take(PROCESS_PLANES)
                {
                    *active_slot = true;
                    plane.resize(len, 0);
                }
                for (i, &g) in slice.components.iter().take(len).enumerate() {
                    self.img_planes[3][i] = 65_535 - g;
                }
            }
            ResolvedImageSpace::Named {
                channel_planes,
                components: expected_comps,
            } => {
                if comps != *expected_comps {
                    return unsupported(
                        op_idx,
                        "Separation/DeviceN image component count mismatch",
                    );
                }
                for p in channel_planes.iter().flatten() {
                    active_planes[*p] = true;
                    self.img_planes[*p].resize(len, 0);
                }
                for i in 0..len {
                    let base = i * comps;
                    for (c, plane_opt) in channel_planes.iter().enumerate() {
                        if let Some(p) = plane_opt {
                            self.img_planes[*p][i] = slice.components[base + c];
                        }
                    }
                }
            }
            ResolvedImageSpace::Indexed {
                entries,
                device_cmyk: dc,
                is_gray,
                named_planes,
            } => {
                if comps != 1 || entries.is_empty() {
                    return unsupported(op_idx, "Indexed image component count mismatch");
                }
                device_cmyk = *dc;
                if *is_gray || named_planes.is_empty() {
                    for (active_slot, plane) in active_planes
                        .iter_mut()
                        .zip(self.img_planes.iter_mut())
                        .take(PROCESS_PLANES)
                    {
                        *active_slot = true;
                        plane.resize(len, 0);
                    }
                } else {
                    for &p in named_planes {
                        active_planes[p] = true;
                        self.img_planes[p].resize(len, 0);
                    }
                }
                let last_idx = entries.len() - 1;
                for (i, &raw_idx) in slice.components.iter().take(len).enumerate() {
                    let entry = &entries[(raw_idx as usize).min(last_idx)];
                    match entry {
                        IndexedEntry::Process(cmyk) => {
                            for (plane, &val) in self.img_planes.iter_mut().zip(cmyk.iter()) {
                                plane[i] = val;
                            }
                        }
                        IndexedEntry::Gray(k) => {
                            self.img_planes[3][i] = *k;
                        }
                        IndexedEntry::Named(pairs) => {
                            for &(p, v) in pairs {
                                self.img_planes[p][i] = v;
                            }
                        }
                        IndexedEntry::All(v) => {
                            for (&is_active, plane) in
                                active_planes.iter().zip(self.img_planes.iter_mut())
                            {
                                if is_active {
                                    plane[i] = *v;
                                }
                            }
                        }
                        IndexedEntry::Noop => {}
                    }
                }
            }
            ResolvedImageSpace::IccToPress {
                transform,
                in_channels,
                device_cmyk: dc,
            } => {
                if comps != *in_channels {
                    return unsupported(op_idx, "ICCBased image component count mismatch");
                }
                device_cmyk = *dc;
                self.icc_out_scratch.resize(len * PROCESS_PLANES, 0);
                transform
                    .0
                    .apply(slice.components, &mut self.icc_out_scratch)
                    .map_err(|_| NativePlateError::Unsupported {
                        operation: op_idx,
                        reason: "image ICC conversion failed",
                    })?;
                for (active_slot, plane) in active_planes
                    .iter_mut()
                    .zip(self.img_planes.iter_mut())
                    .take(PROCESS_PLANES)
                {
                    *active_slot = true;
                    plane.resize(len, 0);
                }
                for i in 0..len {
                    let base = i * 4;
                    self.img_planes[0][i] = self.icc_out_scratch[base];
                    self.img_planes[1][i] = self.icc_out_scratch[base + 1];
                    self.img_planes[2][i] = self.icc_out_scratch[base + 2];
                    self.img_planes[3][i] = self.icc_out_scratch[base + 3];
                }
            }
            ResolvedImageSpace::CalibratedToPress { spec, lab_to_press } => {
                self.icc_in_scratch.clear();
                self.icc_in_scratch.reserve(len * 3);
                for i in 0..len {
                    let src = &slice.components[i * comps..(i + 1) * comps];
                    let lab16 = calibrated_u16_to_lab16(spec, src, op_idx)?;
                    self.icc_in_scratch.extend_from_slice(&lab16);
                }
                self.icc_out_scratch.resize(len * PROCESS_PLANES, 0);
                lab_to_press
                    .0
                    .apply(&self.icc_in_scratch, &mut self.icc_out_scratch)
                    .map_err(|_| NativePlateError::Unsupported {
                        operation: op_idx,
                        reason: "calibrated image conversion failed",
                    })?;
                for (active_slot, plane) in active_planes
                    .iter_mut()
                    .zip(self.img_planes.iter_mut())
                    .take(PROCESS_PLANES)
                {
                    *active_slot = true;
                    plane.resize(len, 0);
                }
                for i in 0..len {
                    let base = i * 4;
                    self.img_planes[0][i] = self.icc_out_scratch[base];
                    self.img_planes[1][i] = self.icc_out_scratch[base + 1];
                    self.img_planes[2][i] = self.icc_out_scratch[base + 2];
                    self.img_planes[3][i] = self.icc_out_scratch[base + 3];
                }
            }
        }

        let plane_refs: Vec<Option<&[u16]>> = (0..self.plane_count)
            .map(|p| active_planes[p].then_some(self.img_planes[p].as_slice()))
            .collect();
        self.stack.paint_image_span(
            y_local,
            slice.x0,
            &plane_refs,
            device_cmyk,
            mode,
            blend,
            slice.coverage,
            &self.opacity_scratch,
        )?;
        Ok(())
    }

    fn fill_opacity_into(
        mask: Option<&StripSoftMask>,
        out: &mut Vec<u16>,
        x0: u32,
        y_abs: u32,
        len: usize,
        alpha: u16,
    ) {
        out.clear();
        if let Some(mask) = mask {
            for offset in 0..len {
                let m = mask.sample(x0 + offset as u32, y_abs);
                out.push(mul_u16(alpha, m));
            }
        } else {
            out.resize(len, alpha);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-pixel draw-stack attribution tracer
// ---------------------------------------------------------------------------

struct ActiveTraceDraw<'a> {
    operation: PrintOperationRef,
    role: CoverageRole,
    alpha: u16,
    blend: PlateBlendMode,
    prepared: &'a PreparedDraw,
    hit_coverage: u16,
    hit_cmyk: Option<[u16; 4]>,
}

struct PixelTracer<'a> {
    page: &'a PreparedPageInner,
    x: u32,
    y: u32,
    max_depth: usize,
    active_soft_mask: Option<StripSoftMask>,
    group_mask_stack: Vec<Option<StripSoftMask>>,
    active: Option<ActiveTraceDraw<'a>>,
    contributions: Vec<PixelDrawContribution>,
}

impl<'a> PixelTracer<'a> {
    fn new(page: &'a PreparedPageInner, x: u32, y: u32, max_depth: usize) -> Self {
        Self {
            page,
            x,
            y,
            max_depth,
            active_soft_mask: None,
            group_mask_stack: Vec::new(),
            active: None,
            contributions: Vec::new(),
        }
    }

    #[allow(
        clippy::excessive_nesting,
        reason = "PDF coverage event state machine dispatching draws, clips, and transparency groups"
    )]
    fn handle_event(&mut self, event: CoverageEvent<'_>) -> Result<(), NativePlateError> {
        match event {
            CoverageEvent::BeginDraw {
                operation,
                role,
                alpha,
                blend_mode,
            } => {
                if let Some(prepared) = self.page.draws.get(&operation) {
                    self.active = Some(ActiveTraceDraw {
                        operation,
                        role,
                        alpha,
                        blend: PlateBlendMode::from(blend_mode),
                        prepared,
                        hit_coverage: 0,
                        hit_cmyk: None,
                    });
                }
                Ok(())
            }
            CoverageEvent::CoverageRow(row) => {
                if row.y != self.y {
                    return Ok(());
                }
                let Some(active) = self.active.as_mut() else {
                    return Ok(());
                };
                for run in row.runs {
                    let cov = match *run {
                        CoverageRun::Solid { x0, x1, coverage } => {
                            if self.x >= x0 && self.x < x1 {
                                coverage
                            } else {
                                0
                            }
                        }
                        CoverageRun::Samples { x0, samples } => {
                            let x1 = x0.saturating_add(samples.len() as u32);
                            if self.x >= x0 && self.x < x1 {
                                samples[(self.x - x0) as usize]
                            } else {
                                0
                            }
                        }
                    };
                    if cov > active.hit_coverage {
                        active.hit_coverage = cov;
                    }
                }
                Ok(())
            }
            CoverageEvent::ImageRow(slice) => {
                if slice.y != self.y {
                    return Ok(());
                }
                let Some(active) = self.active.as_mut() else {
                    return Ok(());
                };
                let x1 = slice.x0.saturating_add(slice.len);
                if self.x >= slice.x0 && self.x < x1 {
                    let offset = (self.x - slice.x0) as usize;
                    let cov = slice.coverage[offset];
                    if cov > active.hit_coverage {
                        active.hit_coverage = cov;
                        if let Some(img) = active.prepared.image.as_ref() {
                            let comps = slice.components_per_pixel as usize;
                            let sample = &slice.components[offset * comps..(offset + 1) * comps];
                            active.hit_cmyk = match &img.space {
                                ResolvedImageSpace::DeviceCmyk { .. } if sample.len() == 4 => {
                                    Some([sample[0], sample[1], sample[2], sample[3]])
                                }
                                ResolvedImageSpace::DeviceGray if sample.len() == 1 => {
                                    Some([0, 0, 0, 65_535 - sample[0]])
                                }
                                _ => None,
                            };
                        }
                    }
                }
                Ok(())
            }
            CoverageEvent::EndDraw { .. } => {
                let Some(done) = self.active.take() else {
                    return Ok(());
                };
                if done.hit_coverage == 0 || done.alpha == 0 {
                    return Ok(());
                }
                let mask_q = self
                    .active_soft_mask
                    .as_ref()
                    .map_or(65_535, |m| m.sample(self.x, self.y));
                let eff = mul_u16(mul_u16(done.hit_coverage, done.alpha), mask_q);
                if eff == 0 {
                    return Ok(());
                }
                let (mode, family, spot_names, cmyk) = match done.role {
                    CoverageRole::Fill
                    | CoverageRole::TextFill
                    | CoverageRole::ImageMaskStencil => {
                        let Some(sub) = done.prepared.fill.as_ref() else {
                            return Ok(());
                        };
                        if matches!(sub.paint, ResolvedPaint::Noop) {
                            return Ok(());
                        }
                        (
                            sub.mode,
                            sub.color_space_family.clone(),
                            sub.spot_names.clone(),
                            paint_process_cmyk(&sub.paint),
                        )
                    }
                    CoverageRole::Stroke | CoverageRole::TextStroke => {
                        let Some(sub) = done.prepared.stroke.as_ref() else {
                            return Ok(());
                        };
                        if matches!(sub.paint, ResolvedPaint::Noop) {
                            return Ok(());
                        }
                        (
                            sub.mode,
                            sub.color_space_family.clone(),
                            sub.spot_names.clone(),
                            paint_process_cmyk(&sub.paint),
                        )
                    }
                    CoverageRole::Image => {
                        let Some(img) = done.prepared.image.as_ref() else {
                            return Ok(());
                        };
                        (
                            img.mode,
                            img.color_space_family.clone(),
                            img.spot_names.clone(),
                            done.hit_cmyk,
                        )
                    }
                    CoverageRole::Shading => {
                        let Some(sh) = done.prepared.shading.as_ref() else {
                            return Ok(());
                        };
                        if eval_shading_param(&sh.shading, self.x, self.y).is_none() {
                            return Ok(());
                        }
                        (
                            sh.mode,
                            sh.color_space_family.clone(),
                            sh.spot_names.clone(),
                            None,
                        )
                    }
                    _ => return Ok(()),
                };

                self.contributions.push(PixelDrawContribution {
                    operation: done.operation,
                    role: done.role,
                    effective_coverage: eff,
                    mode,
                    blend_mode: done.blend,
                    color_space_family: family,
                    stream_object: done.prepared.stream_object,
                    resource_object: done.prepared.resource_object,
                    process_cmyk: cmyk,
                    spot_names,
                });
                Ok(())
            }
            CoverageEvent::BeginGroup { .. } => {
                self.group_mask_stack.push(self.active_soft_mask.take());
                Ok(())
            }
            CoverageEvent::EndGroup { .. } => {
                self.active_soft_mask = self.group_mask_stack.pop().flatten();
                Ok(())
            }
            CoverageEvent::SetSoftMask { mask } => {
                self.active_soft_mask = mask.map(|m| {
                    let samples = if let Some(adj) = self.page.luminosity_mask_scale {
                        m.samples
                            .iter()
                            .map(|&s| {
                                let cov = f32::from(s) / 65_535.0;
                                let lum = ((1.0 - cov) * adj.backdrop_lum + cov * adj.draw_lum)
                                    .clamp(0.0, 1.0);
                                (f64::from(lum) * 65_535.0 + 0.5) as u16
                            })
                            .collect()
                    } else {
                        m.samples.to_vec()
                    };
                    StripSoftMask {
                        bounds_px: m.bounds_px,
                        outside: m.outside,
                        samples,
                    }
                });
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn finish(mut self) -> Vec<PixelDrawContribution> {
        if self.contributions.len() > self.max_depth {
            let drop_count = self.contributions.len() - self.max_depth;
            self.contributions.drain(..drop_count);
        }
        self.contributions
    }
}

fn paint_process_cmyk(paint: &ResolvedPaint) -> Option<[u16; 4]> {
    match paint {
        ResolvedPaint::Process { cmyk, .. } => Some(*cmyk),
        ResolvedPaint::DeviceGray(k) => Some([0, 0, 0, *k]),
        ResolvedPaint::Named(entries) => {
            let mut cmyk = [0u16; 4];
            let mut touched = false;
            for &(plane, val) in entries {
                if plane < PROCESS_PLANES {
                    cmyk[plane] = val;
                    touched = true;
                }
            }
            touched.then_some(cmyk)
        }
        ResolvedPaint::All(v) => Some([*v; 4]),
        ResolvedPaint::Noop | ResolvedPaint::Shading(_) => None,
    }
}

// ---------------------------------------------------------------------------
// Calibrated & Indexed color helpers
// ---------------------------------------------------------------------------

fn parse_calibrated_spec(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    decl: &ColorSpaceDeclaration,
    from_image_u16: bool,
    op_idx: Option<usize>,
) -> Result<CalibratedSpec, NativePlateError> {
    let white = calibration_numbers::<3>(document, decl, b"WhitePoint", context).ok_or(
        NativePlateError::Unsupported {
            operation: op_idx,
            reason: "calibrated space missing WhitePoint",
        },
    )?;
    if calibration_numbers::<3>(document, decl, b"BlackPoint", context)
        .is_some_and(|black| black != [0.0; 3])
    {
        return unsupported(op_idx, "nonzero calibrated BlackPoint is not supported");
    }
    match decl.family.as_ref() {
        b"CalGray" => {
            let gamma = calibration_entry(document, decl, b"Gamma", context)
                .and_then(|v| v.as_number())
                .unwrap_or(1.0);
            if !gamma.is_finite() || gamma <= 0.0 {
                return unsupported(op_idx, "invalid CalGray Gamma");
            }
            Ok(CalibratedSpec::CalGray { white, gamma })
        }
        b"CalRGB" => {
            let gamma =
                calibration_numbers::<3>(document, decl, b"Gamma", context).unwrap_or([1.0; 3]);
            if gamma.iter().any(|&g| !g.is_finite() || g <= 0.0) {
                return unsupported(op_idx, "invalid CalRGB Gamma");
            }
            let matrix = calibration_numbers::<9>(document, decl, b"Matrix", context)
                .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
            Ok(CalibratedSpec::CalRgb {
                white,
                gamma,
                matrix,
            })
        }
        b"Lab" => {
            let range = calibration_numbers::<4>(document, decl, b"Range", context)
                .unwrap_or([-100.0, 100.0, -100.0, 100.0]);
            if range[1] < range[0] || range[3] < range[2] {
                return unsupported(op_idx, "invalid Lab Range");
            }
            Ok(CalibratedSpec::Lab {
                white,
                range,
                from_image_u16,
            })
        }
        _ => unsupported(op_idx, "unsupported calibrated colour space"),
    }
}

fn calibrated_f32_to_lab16(
    spec: &CalibratedSpec,
    raw: &[f32],
    op_idx: Option<usize>,
) -> Result<[u16; 3], NativePlateError> {
    if raw.iter().any(|v| !v.is_finite()) {
        return unsupported(op_idx, "non-finite calibrated colour component");
    }
    let (xyz, white) = match *spec {
        CalibratedSpec::CalGray { white, gamma } => {
            let &[a] = raw else {
                return unsupported(op_idx, "CalGray component count");
            };
            let p = f64::from(a).clamp(0.0, 1.0).powf(gamma);
            (white.map(|w| w * p), white)
        }
        CalibratedSpec::CalRgb {
            white,
            gamma,
            matrix,
        } => {
            let &[r, g, b] = raw else {
                return unsupported(op_idx, "CalRGB component count");
            };
            let inp = [
                f64::from(r).clamp(0.0, 1.0).powf(gamma[0]),
                f64::from(g).clamp(0.0, 1.0).powf(gamma[1]),
                f64::from(b).clamp(0.0, 1.0).powf(gamma[2]),
            ];
            let xyz = std::array::from_fn(|i| {
                matrix[i] * inp[0] + matrix[i + 3] * inp[1] + matrix[i + 6] * inp[2]
            });
            (xyz, white)
        }
        CalibratedSpec::Lab { white, range, .. } => {
            let &[l, a, b] = raw else {
                return unsupported(op_idx, "Lab component count");
            };
            let lab = Lab::<IccD50>::new(
                f64::from(l).clamp(0.0, 100.0),
                f64::from(a).clamp(range[0], range[1]),
                f64::from(b).clamp(range[2], range[3]),
            )
            .map_err(|_| NativePlateError::Unsupported {
                operation: op_idx,
                reason: "Lab sample out of range",
            })?;
            let n = lab
                .to_xyz()
                .map_err(|_| NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "Lab to XYZ failed",
                })?
                .components();
            let xyz = std::array::from_fn(|i| n[i] * white[i] / IccD50::XYZ[i]);
            (xyz, white)
        }
    };
    let d50 = Xyz::<IccD50>::adapt_from(xyz, white)
        .and_then(Xyz::to_lab)
        .map_err(|_| NativePlateError::Unsupported {
            operation: op_idx,
            reason: "calibrated white-point adaptation failed",
        })?;
    let [l, a, b] = d50.components();
    Ok([
        norm_f64_to_u16(l / 100.0),
        norm_f64_to_u16((a + 128.0) / 255.0),
        norm_f64_to_u16((b + 128.0) / 255.0),
    ])
}

fn calibrated_u16_to_lab16(
    spec: &CalibratedSpec,
    raw: &[u16],
    op_idx: Option<usize>,
) -> Result<[u16; 3], NativePlateError> {
    match *spec {
        CalibratedSpec::CalGray { .. } => {
            let &[g] = raw else {
                return unsupported(op_idx, "CalGray image component count");
            };
            calibrated_f32_to_lab16(spec, &[f32::from(g) / 65_535.0], op_idx)
        }
        CalibratedSpec::CalRgb { .. } => {
            let &[r, g, b] = raw else {
                return unsupported(op_idx, "CalRGB image component count");
            };
            calibrated_f32_to_lab16(
                spec,
                &[
                    f32::from(r) / 65_535.0,
                    f32::from(g) / 65_535.0,
                    f32::from(b) / 65_535.0,
                ],
                op_idx,
            )
        }
        CalibratedSpec::Lab {
            from_image_u16: true,
            ..
        } => {
            let &[l_u, a_u, b_u] = raw else {
                return unsupported(op_idx, "Lab image component count");
            };
            let l = f32::from(l_u) * 100.0 / 65_535.0;
            let a = f32::from(a_u) * 255.0 / 65_535.0 - 128.0;
            let b = f32::from(b_u) * 255.0 / 65_535.0 - 128.0;
            calibrated_f32_to_lab16(spec, &[l, a, b], op_idx)
        }
        CalibratedSpec::Lab {
            from_image_u16: false,
            ..
        } => {
            let &[l_u, a_u, b_u] = raw else {
                return unsupported(op_idx, "Lab component count");
            };
            let l = f32::from(l_u) * 100.0 / 65_535.0;
            let a = f32::from(a_u) * 255.0 / 65_535.0 - 128.0;
            let b = f32::from(b_u) * 255.0 / 65_535.0 - 128.0;
            calibrated_f32_to_lab16(spec, &[l, a, b], op_idx)
        }
    }
}

fn encode_pdf_lab_to_icc_u16(
    components: &[f32],
    op_idx: Option<usize>,
) -> Result<[u16; 3], NativePlateError> {
    let &[l, a, b] = components else {
        return unsupported(op_idx, "Lab component count");
    };
    if !(l.is_finite() && a.is_finite() && b.is_finite()) {
        return unsupported(op_idx, "non-finite Lab component");
    }
    Ok([
        norm_f64_to_u16(f64::from(l) / 100.0),
        norm_f64_to_u16((f64::from(a) + 128.0) / 255.0),
        norm_f64_to_u16((f64::from(b) + 128.0) / 255.0),
    ])
}

fn space_component_count(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    decl: &ColorSpaceDeclaration,
    op_idx: Option<usize>,
) -> Result<usize, NativePlateError> {
    match decl.family.as_ref() {
        b"DeviceGray" | b"CalGray" | b"Separation" | b"Indexed" => Ok(1),
        b"DeviceRGB" | b"CalRGB" | b"Lab" => Ok(3),
        b"DeviceCMYK" => Ok(4),
        b"DeviceN" => Ok(read_colorant_names(document, context, decl, false, op_idx)?.len()),
        b"ICCBased" => {
            let PdfObject::Array(items) = decl.definition.as_ref() else {
                return unsupported(op_idx, "ICCBased definition invalid");
            };
            let stream = items
                .get(1)
                .and_then(|v| resolve_obj(document, context, v))
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "ICCBased stream missing",
                })?;
            let n = stream
                .as_dict()
                .and_then(|d| dict_entry(document, d, b"N"))
                .and_then(|v| v.as_int())
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "ICCBased /N missing",
                })?;
            usize::try_from(n)
                .ok()
                .filter(|&v| matches!(v, 1 | 3 | 4))
                .ok_or(NativePlateError::Unsupported {
                    operation: op_idx,
                    reason: "unsupported ICCBased /N",
                })
        }
        _ => unsupported(op_idx, "unsupported base colour space"),
    }
}

fn decode_indexed_entry(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    base: &ColorSpaceDeclaration,
    lookup: &[u8],
    index: usize,
    base_comps: usize,
    op_idx: Option<usize>,
) -> Result<Vec<f32>, NativePlateError> {
    let start = index
        .checked_mul(base_comps)
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Indexed lookup offset overflow",
        })?;
    let end = start
        .checked_add(base_comps)
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Indexed lookup offset overflow",
        })?;
    let slice = lookup
        .get(start..end)
        .ok_or(NativePlateError::Unsupported {
            operation: op_idx,
            reason: "Indexed lookup table truncated",
        })?;
    let mut values: Vec<f32> = slice.iter().map(|&b| f32::from(b) / 255.0).collect();
    if base.family.as_ref() == b"Lab" && values.len() == 3 {
        let range = calibration_numbers::<4>(document, base, b"Range", context)
            .unwrap_or([-100.0, 100.0, -100.0, 100.0]);
        values[0] *= 100.0;
        values[1] = values[1] * (range[1] - range[0]) as f32 + range[0] as f32;
        values[2] = values[2] * (range[3] - range[2]) as f32 + range[2] as f32;
    }
    Ok(values)
}

// ---------------------------------------------------------------------------
// Low-level PDF dictionary & numeric helpers
// ---------------------------------------------------------------------------

fn dict_entry<'a>(
    document: &DocumentSnapshot,
    dict: &'a exprim_core::inspect::object::Dictionary,
    key: &[u8],
) -> Option<&'a PdfObject> {
    document.names().lookup(key).and_then(|name| dict.get(name))
}

fn resolve_obj(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    value: &PdfObject,
) -> Option<Arc<PdfObject>> {
    if let Some(id) = value.as_reference() {
        document.objects().resolve(document, id, context).ok()
    } else {
        Some(Arc::new(value.clone()))
    }
}

fn read_number_vec(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    dict: &exprim_core::inspect::object::Dictionary,
    key: &[u8],
) -> Option<Vec<f64>> {
    let val = resolve_obj(document, context, dict_entry(document, dict, key)?)?;
    let PdfObject::Array(items) = val.as_ref() else {
        return None;
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items.iter() {
        let n = resolve_obj(document, context, item)?.as_number()?;
        if !n.is_finite() {
            return None;
        }
        out.push(n);
    }
    Some(out)
}

fn read_number_array<const N: usize>(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    dict: &exprim_core::inspect::object::Dictionary,
    key: &[u8],
) -> Option<[f64; N]> {
    let vec = read_number_vec(document, context, dict, key)?;
    if vec.len() != N {
        return None;
    }
    let mut out = [0.0; N];
    out.copy_from_slice(&vec);
    Some(out)
}

fn read_bool_pair(
    document: &DocumentSnapshot,
    context: &mut ParseContext,
    dict: &exprim_core::inspect::object::Dictionary,
    key: &[u8],
) -> Option<[bool; 2]> {
    let val = resolve_obj(document, context, dict_entry(document, dict, key)?)?;
    let PdfObject::Array(items) = val.as_ref() else {
        return None;
    };
    if items.len() != 2 {
        return None;
    }
    let a = match *resolve_obj(document, context, &items[0])? {
        PdfObject::Boolean(b) => b,
        _ => return None,
    };
    let b = match *resolve_obj(document, context, &items[1])? {
        PdfObject::Boolean(b) => b,
        _ => return None,
    };
    Some([a, b])
}

fn calibration_entry(
    document: &DocumentSnapshot,
    decl: &ColorSpaceDeclaration,
    key: &[u8],
    context: &mut ParseContext,
) -> Option<Arc<PdfObject>> {
    let PdfObject::Array(items) = decl.definition.as_ref() else {
        return None;
    };
    let dict = resolve_obj(document, context, items.get(1)?)?;
    let val = dict_entry(document, dict.as_dict()?, key)?;
    resolve_obj(document, context, val)
}

fn calibration_numbers<const N: usize>(
    document: &DocumentSnapshot,
    decl: &ColorSpaceDeclaration,
    key: &[u8],
    context: &mut ParseContext,
) -> Option<[f64; N]> {
    let val = calibration_entry(document, decl, key, context)?;
    let PdfObject::Array(items) = val.as_ref() else {
        return None;
    };
    if items.len() != N {
        return None;
    }
    let mut out = [0.0; N];
    for (slot, item) in out.iter_mut().zip(items.iter()) {
        let n = resolve_obj(document, context, item)?.as_number()?;
        if !n.is_finite() {
            return None;
        }
        *slot = n;
    }
    Some(out)
}

fn unsupported<T>(operation: Option<usize>, reason: &'static str) -> Result<T, NativePlateError> {
    Err(NativePlateError::Unsupported { operation, reason })
}

fn paint_mode(overprint: bool, overprint_mode: u8) -> PaintMode {
    if !overprint {
        PaintMode::Knockout
    } else if overprint_mode == 1 {
        PaintMode::Overprint1
    } else {
        PaintMode::Overprint0
    }
}

fn process_channel(name: &str) -> Option<usize> {
    PROCESS_NAMES.iter().position(|process| *process == name)
}

fn map_colorant_plane(name: &str, spots: &[String]) -> Option<usize> {
    if let Some(ch) = process_channel(name) {
        return Some(ch);
    }
    spots
        .iter()
        .position(|s| s == name)
        .map(|idx| PROCESS_PLANES + idx)
}

fn component_u16(value: f32, operation: Option<usize>) -> Result<u16, NativePlateError> {
    if !value.is_finite() {
        return unsupported(operation, "non-finite colour component");
    }
    Ok(norm_f64_to_u16(f64::from(value)))
}

#[inline]
fn f32_norm_to_u16(value: f32) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    norm_f64_to_u16(f64::from(value))
}

#[inline]
fn norm_f64_to_u16(value: f64) -> u16 {
    (value.clamp(0.0, 1.0) * 65_535.0).round() as u16
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}
