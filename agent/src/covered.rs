//! Text a page does not show: text in the text layer that opaque paint drawn
//! after it covers, so extraction returns words a reader of the page cannot
//! see. A failed redaction (a black or white box drawn over text that was
//! never removed), a patched-over figure, and a stamp or redaction annotation
//! over text all look like this.
//!
//! Adapted from the occlusion and annotation-overlay analyses of Lege's
//! `pdf-forensics` (lege-pdf/pdf-integrity, `occlusion.rs` and
//! `overlays.rs`, both built on exprim). Painter order and opacity come
//! from the semantic page; whether the cover really reaches the glyphs comes
//! from exprim's attribution render, which records the topmost paint of each
//! pixel and where the text pass stamped. The page image of a scan drawn over
//! its own OCR text is told apart ([`CoverKind::PageImage`]); text in render
//! mode 3 (invisible, the usual OCR layer) or 7 (clip only) was never visible
//! and is never reported.
//!
//! Only solid paint at full alpha and normal blend without a soft mask counts
//! as opaque: translucent paint, blend modes, shadings and patterns never
//! yield a cover. Text drawn as outlines (stroke modes, Type 3 glyphs) is not
//! in the text pass's stamp, which limits recall, never precision; and an
//! annotation that covers text with text alone, no opaque fill, is not found.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use exprim::content::semantic::{ImageId, PathId, TextRunId};
use exprim::content::{PageCompiler, SemColor, SemanticOp, SemanticPage};
use exprim::document::{DocumentSnapshot, PageAnnotation, PageIndex};
use exprim::page_ir::{BlendMode, DeviceSize, Matrix, PaintLeaf, PaintOrigin, Point, Rect};
use exprim::render_api::{
    AnnotationMode, Background, OutputFormat, OutputResidency, PageTransform, RenderQuality,
    RenderRequest,
};
use exprim::render_cpu::CpuBackend;
use exprim::render_cpu::attribution::{AttributionMap, glyph_stamp_mask, render_attribution};
use exprim::text::{CharInfo, CharType, TextPage};

use crate::commands::{parse_context, render_limits};
use crate::pages::PageZero;

/// A character is hidden when paint on top takes this share of its glyph
/// pixels: a box or image patch over it takes them all; a rule through its
/// descenders, a strike-through or the edge of a box take fewer, and it
/// stays legible.
const MIN_HIDDEN: f64 = 0.75;
/// A character counts as under a cover when the cover's box takes this share
/// of the character's box. A strike-through or underline takes less.
const MIN_CHAR_OVERLAP: f64 = 0.25;
/// An image over this share of the page is the page image of a scan.
const PAGE_IMAGE_SHARE: f64 = 0.9;
/// Device pixels per point of the attribution render, and its pixel cap.
const ATTRIBUTION_SCALE: f64 = 1.5;
const ATTRIBUTION_MAX_PIXELS: f64 = 6_000_000.0;
/// Annotations that sit over text by design: text markup marks it, a widget
/// is a form field.
const EXCLUDED_SUBTYPES: [&str; 5] = ["Highlight", "Underline", "Squiggly", "StrikeOut", "Widget"];

/// What covers the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoverKind {
    /// An opaque fill or stroke in the page content.
    Paint,
    /// An opaque image in the page content, smaller than the page.
    Image,
    /// An image over (nearly) the whole page: a scan drawn over its own text
    /// layer, which is normal for some OCR tools.
    PageImage,
    /// An annotation's appearance.
    Annotation,
}

/// Text in the text layer that a later paint covers.
#[derive(Debug, Clone)]
pub(crate) struct Cover {
    pub kind: CoverKind,
    /// The annotation's `/Subtype`, for [`CoverKind::Annotation`].
    pub subtype: Option<String>,
    /// The covering paint's box, in PDF points.
    pub bbox: [f64; 4],
    /// The covered characters.
    pub char_count: usize,
    /// The covered text, in extraction order.
    pub covered_text: String,
    /// Text drawn after the cover inside its box: what the page shows instead.
    pub replacement_text: String,
    /// Share of the covered characters' glyph pixels the cover paints over;
    /// `None` for a page image, which is judged by its box alone.
    pub coverage: Option<f64>,
}

impl Cover {
    /// The cover in a few words: `an opaque fill`, `a FreeText annotation`.
    pub fn what(&self) -> String {
        match self.kind {
            CoverKind::Paint => "an opaque fill".to_owned(),
            CoverKind::Image => "an opaque image".to_owned(),
            CoverKind::PageImage => "the page image".to_owned(),
            CoverKind::Annotation => match &self.subtype {
                Some(subtype) => format!("a {subtype} annotation"),
                None => "an annotation".to_owned(),
            },
        }
    }

    /// One line on the cover: what covers how much of which text, and where.
    pub fn describe(&self) -> String {
        let [x0, y0, x1, y1] = self.bbox;
        let mut line = format!(
            "{} character{} painted over by {} at [{x0:.0},{y0:.0},{x1:.0},{y1:.0}]: {:?}",
            self.char_count,
            if self.char_count == 1 { "" } else { "s" },
            self.what(),
            sample(&self.covered_text),
        );
        if !self.replacement_text.trim().is_empty() {
            line.push_str(&format!(
                "; drawn on top: {:?}",
                sample(&self.replacement_text)
            ));
        }
        line
    }
}

/// The start of `text`, at most 60 characters.
fn sample(text: &str) -> String {
    const MAX: usize = 60;
    let text = text.trim();
    match text.char_indices().nth(MAX) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text.to_owned(),
    }
}

/// Find the text of one page that later opaque paint covers.
///
/// `semantic` and `text` are the page as already compiled and extracted (with
/// `compiler`, whose annotation setting decides whether annotations are
/// looked at). The cheap part runs on them; a page with a candidate cover is
/// compiled once more and given an attribution render on `backend`.
pub(crate) fn find_covers(
    snapshot: &DocumentSnapshot,
    compiler: &PageCompiler,
    pz: PageZero,
    semantic: &SemanticPage,
    text: &TextPage,
    backend: &CpuBackend,
) -> Result<Vec<Cover>> {
    let annotations = snapshot
        .page(PageIndex(pz.0))
        .map(|page| Arc::clone(&page.annotations))
        .unwrap_or_else(|_| Arc::from(Vec::new()));
    let gated = gate(snapshot, semantic, text, &annotations);
    if gated.is_empty() {
        return Ok(Vec::new());
    }
    let mut covers = Vec::new();
    let mut measured = Vec::new();
    for candidate in gated {
        // A scan over its own text layer is judged by its box: rendering every
        // page of such a scan would cost more than it could tell.
        if candidate.kind == CoverKind::PageImage {
            covers.push(candidate.into_cover(text, None));
        } else {
            measured.push(candidate);
        }
    }
    if measured.is_empty() {
        return Ok(covers);
    }
    let pixels = Attribution::render(snapshot, compiler, pz, backend)?;
    let mut seen: Vec<Vec<usize>> = Vec::new();
    for mut candidate in measured {
        // The text under the cover drawn again on top of it (a knockout or
        // shadow effect) shows the same words: judged before the glyphs it
        // redraws are counted as visible.
        if candidate.redrawn(text) {
            continue;
        }
        let (hidden, coverage) = pixels.hidden(text, &candidate.covered);
        candidate.covered = hidden;
        // Punctuation alone says nothing; the same text under a second cover
        // (a fill and its outline, nested boxes) is one finding.
        if !candidate.has_content(text) || seen.contains(&candidate.covered) {
            continue;
        }
        seen.push(candidate.covered.clone());
        covers.push(candidate.into_cover(text, Some(coverage)));
    }
    Ok(covers)
}

/// A paint that may cover earlier text, with the characters under it.
struct Gated {
    kind: CoverKind,
    subtype: Option<String>,
    bbox: Rect,
    covered: Vec<usize>,
    replacement: Vec<usize>,
}

impl Gated {
    /// Some covered character is a letter or a digit.
    fn has_content(&self, text: &TextPage) -> bool {
        chars_text(text, &self.covered)
            .chars()
            .any(char::is_alphanumeric)
    }

    /// The covered text is drawn again on top of the cover: the page shows
    /// the same words, nothing is hidden.
    fn redrawn(&self, text: &TextPage) -> bool {
        let squeeze = |chars: &[usize]| -> String {
            chars_text(text, chars)
                .chars()
                .filter(|character| !character.is_whitespace())
                .flat_map(char::to_lowercase)
                .collect()
        };
        squeeze(&self.replacement).contains(&squeeze(&self.covered))
    }

    fn into_cover(self, text: &TextPage, coverage: Option<f64>) -> Cover {
        Cover {
            kind: self.kind,
            subtype: self.subtype,
            bbox: [self.bbox.x0, self.bbox.y0, self.bbox.x1, self.bbox.y1],
            char_count: self.covered.len(),
            covered_text: chars_text(text, &self.covered),
            replacement_text: chars_text(text, &self.replacement),
            coverage,
        }
    }
}

/// The opaque paints drawn over earlier visible text, by geometry alone.
fn gate(
    snapshot: &DocumentSnapshot,
    semantic: &SemanticPage,
    text: &TextPage,
    annotations: &[PageAnnotation],
) -> Vec<Gated> {
    let (candidates, run_op) = collect_candidates(semantic);
    if candidates.is_empty() {
        return Vec::new();
    }
    let visible: Vec<usize> = text
        .chars()
        .iter()
        .enumerate()
        .filter(|(_, info)| is_visible_text(info, semantic, &run_op))
        .map(|(index, _)| index)
        .collect();
    let Some(text_bounds) = visible
        .iter()
        .map(|&index| text.chars()[index].char_box.normalized())
        .reduce(Rect::union)
    else {
        return Vec::new();
    };
    let crop = semantic.bounds.crop;
    let mut out = Vec::new();
    for candidate in candidates {
        if !intersects(candidate.bbox, text_bounds) {
            continue;
        }
        let covered = chars_under(text, &visible, &run_op, &candidate, false);
        if covered.is_empty() {
            continue;
        }
        let Some((kind, subtype)) = classify(snapshot, &candidate, crop, annotations) else {
            continue;
        };
        out.push(Gated {
            kind,
            subtype,
            bbox: candidate.bbox,
            replacement: chars_under(text, &visible, &run_op, &candidate, true),
            covered,
        });
    }
    out
}

/// What a candidate is, or `None` for an annotation that marks text by design.
fn classify(
    snapshot: &DocumentSnapshot,
    candidate: &Candidate,
    crop: Rect,
    annotations: &[PageAnnotation],
) -> Option<(CoverKind, Option<String>)> {
    if candidate.in_annotation {
        let subtype = annotation_subtype(snapshot, annotations, candidate.bbox);
        if subtype
            .as_deref()
            .is_some_and(|subtype| EXCLUDED_SUBTYPES.contains(&subtype))
        {
            return None;
        }
        return Some((CoverKind::Annotation, subtype));
    }
    let kind = match candidate.paint {
        Paint::Path => CoverKind::Paint,
        Paint::Image if area(overlap(candidate.bbox, crop)) >= PAGE_IMAGE_SHARE * area(crop) => {
            CoverKind::PageImage
        }
        Paint::Image => CoverKind::Image,
    };
    Some((kind, None))
}

/// The `/Subtype` of the shown annotation whose rectangle holds the centre of
/// `bbox`.
fn annotation_subtype(
    snapshot: &DocumentSnapshot,
    annotations: &[PageAnnotation],
    bbox: Rect,
) -> Option<String> {
    let centre = Point {
        x: (bbox.x0 + bbox.x1) / 2.0,
        y: (bbox.y0 + bbox.y1) / 2.0,
    };
    let annotation = annotations.iter().find(|annotation| {
        let [x0, y0, x1, y1] = annotation.rect;
        !annotation.hidden_for_display()
            && centre.x >= x0.min(x1) - 1.0
            && centre.x <= x0.max(x1) + 1.0
            && centre.y >= y0.min(y1) - 1.0
            && centre.y <= y0.max(y1) + 1.0
    })?;
    let id = annotation.subtype?;
    Some(String::from_utf8_lossy(&snapshot.names().resolve(id)).into_owned())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Paint {
    Path,
    Image,
}

/// An opaque paint in painter order.
struct Candidate {
    op_index: usize,
    paint: Paint,
    bbox: Rect,
    /// Drawn by an annotation's appearance.
    in_annotation: bool,
}

#[derive(Debug, Clone)]
struct CoverState {
    ctm: Matrix,
    fill: SemColor,
    fill_alpha: f32,
    stroke: SemColor,
    stroke_alpha: f32,
    blend: BlendMode,
    line_width: f64,
    soft_mask: bool,
}

impl Default for CoverState {
    fn default() -> Self {
        Self {
            ctm: Matrix::IDENTITY,
            fill: SemColor::DeviceGray(0.0),
            fill_alpha: 1.0,
            stroke: SemColor::DeviceGray(0.0),
            stroke_alpha: 1.0,
            blend: BlendMode::Normal,
            line_width: 1.0,
            soft_mask: false,
        }
    }
}

/// Where in the page's nested streams the walk is.
#[derive(Default)]
struct Scope {
    state: CoverState,
    saved: Vec<CoverState>,
    groups: Vec<(f32, BlendMode)>,
    soft_content: u32,
    origins: Vec<PaintOrigin>,
}

impl Scope {
    /// Paint here reaches the page itself: page content, a form, or an
    /// annotation appearance; not a pattern cell, a Type 3 glyph or a mask.
    fn reaches_page(&self) -> bool {
        self.origins.iter().all(|origin| {
            matches!(
                origin,
                PaintOrigin::PageContent
                    | PaintOrigin::FormXObject
                    | PaintOrigin::AnnotationAppearance
            )
        })
    }

    fn in_annotation(&self) -> bool {
        self.origins.contains(&PaintOrigin::AnnotationAppearance)
    }

    fn shared_is_opaque(&self) -> bool {
        self.state.blend == BlendMode::Normal
            && !self.state.soft_mask
            && self.soft_content == 0
            && self
                .groups
                .iter()
                .all(|(opacity, blend)| *opacity == 1.0 && *blend == BlendMode::Normal)
    }

    fn paint_is_opaque(&self, fill: bool, stroke: bool) -> bool {
        let state = &self.state;
        self.reaches_page()
            && self.shared_is_opaque()
            && ((fill && is_solid(&state.fill) && state.fill_alpha == 1.0)
                || (stroke && is_solid(&state.stroke) && state.stroke_alpha == 1.0))
    }

    fn image_is_opaque(&self, page: &SemanticPage, id: ImageId) -> bool {
        if !self.reaches_page() || !self.shared_is_opaque() || self.state.fill_alpha != 1.0 {
            return false;
        }
        let Some(image) = page.images.get(id.index()) else {
            return false;
        };
        if image.smask.is_some()
            || image.mask.is_some()
            || image.smask_in_data != 0
            || image.lowering_degraded
        {
            return false;
        }
        !image.is_mask || is_solid(&self.state.fill)
    }
}

/// Walk the page in painter order: every opaque paint, and the op at which
/// each text run outside an annotation is shown.
fn collect_candidates(page: &SemanticPage) -> (Vec<Candidate>, HashMap<TextRunId, usize>) {
    let mut scope = Scope::default();
    let mut run_op: HashMap<TextRunId, usize> = HashMap::new();
    let mut candidates = Vec::new();
    for (index, op) in page.ops.iter().enumerate() {
        let path = match op {
            SemanticOp::Fill { path, .. } => {
                scope.paint_is_opaque(true, false).then_some((*path, false))
            }
            SemanticOp::Stroke { path } => {
                scope.paint_is_opaque(false, true).then_some((*path, true))
            }
            SemanticOp::FillStroke { path, .. } => {
                scope.paint_is_opaque(true, true).then_some((*path, true))
            }
            SemanticOp::DrawImage(id) => {
                if scope.image_is_opaque(page, *id) {
                    candidates.extend(image_candidate(index, &scope));
                }
                None
            }
            SemanticOp::ShowText(id) => {
                if !scope.in_annotation() {
                    run_op.entry(*id).or_insert(index);
                }
                None
            }
            other => {
                track_state(&mut scope, other);
                None
            }
        };
        if let Some((path, stroked)) = path {
            candidates.extend(path_candidate(page, index, path, &scope, stroked));
        }
    }
    (candidates, run_op)
}

/// Follow the graphics state through an op that paints nothing.
fn track_state(scope: &mut Scope, op: &SemanticOp) {
    let state = &mut scope.state;
    match op {
        SemanticOp::Save => scope.saved.push(state.clone()),
        SemanticOp::Restore => {
            if let Some(popped) = scope.saved.pop() {
                *state = popped;
            }
        }
        SemanticOp::Concat(matrix) => state.ctm = matrix.then(state.ctm),
        SemanticOp::SetLineWidth(width) => state.line_width = *width,
        SemanticOp::SetFillColor(color) => state.fill = color.clone(),
        SemanticOp::SetStrokeColor(color) => state.stroke = color.clone(),
        SemanticOp::SetFillAlpha(alpha) => state.fill_alpha = *alpha,
        SemanticOp::SetStrokeAlpha(alpha) => state.stroke_alpha = *alpha,
        SemanticOp::SetBlendMode(blend) => state.blend = *blend,
        // Inside a transparency group alpha and blend start afresh; the outer
        // values become the group's (as the lowering replays it).
        SemanticOp::BeginGroup { opacity, blend, .. } => {
            scope.groups.push((*opacity, *blend));
            state.fill_alpha = 1.0;
            state.stroke_alpha = 1.0;
            state.blend = BlendMode::Normal;
        }
        SemanticOp::EndGroup => {
            scope.groups.pop();
        }
        SemanticOp::BeginSoftMask { .. } => {
            scope.soft_content = scope.soft_content.saturating_add(1)
        }
        SemanticOp::EndSoftMask => {
            scope.soft_content = scope.soft_content.saturating_sub(1);
            state.soft_mask = true;
        }
        SemanticOp::ClearSoftMask => state.soft_mask = false,
        SemanticOp::BeginPaintOrigin(origin) => scope.origins.push(*origin),
        SemanticOp::EndPaintOrigin => {
            scope.origins.pop();
        }
        _ => {}
    }
}

// Pattern and shading paints are never solid: a patterned fill may paint sparsely.
fn is_solid(color: &SemColor) -> bool {
    matches!(
        color,
        SemColor::DeviceGray(_)
            | SemColor::DeviceRgb(..)
            | SemColor::DeviceCmyk(..)
            | SemColor::Components { .. }
    )
}

fn path_candidate(
    page: &SemanticPage,
    index: usize,
    path: PathId,
    scope: &Scope,
    stroked: bool,
) -> Option<Candidate> {
    let data = page.paths.get(path.index())?;
    let ctm = scope.state.ctm;
    if !ctm.is_finite() {
        return None;
    }
    let mut bounds: Option<Rect> = None;
    for point in data.points.iter() {
        if !point.x.is_finite() || !point.y.is_finite() {
            continue;
        }
        let here = point_rect(ctm.apply(*point))?;
        bounds = Some(bounds.map_or(here, |acc| acc.union(here)));
    }
    let mut bbox = bounds?;
    let by = scope.state.line_width.max(0.0) / 2.0;
    if stroked && by.is_finite() && by > 0.0 {
        bbox = Rect {
            x0: bbox.x0 - by,
            y0: bbox.y0 - by,
            x1: bbox.x1 + by,
            y1: bbox.y1 + by,
        };
    }
    candidate(index, Paint::Path, bbox, scope)
}

fn image_candidate(index: usize, scope: &Scope) -> Option<Candidate> {
    let ctm = scope.state.ctm;
    if !ctm.is_finite() {
        return None;
    }
    let mut bounds: Option<Rect> = None;
    for (x, y) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
        let here = point_rect(ctm.apply(Point { x, y }))?;
        bounds = Some(bounds.map_or(here, |acc| acc.union(here)));
    }
    candidate(index, Paint::Image, bounds?, scope)
}

/// A point as a rectangle, or `None` when it is not finite.
fn point_rect(point: Point) -> Option<Rect> {
    (point.x.is_finite() && point.y.is_finite()).then_some(Rect {
        x0: point.x,
        y0: point.y,
        x1: point.x,
        y1: point.y,
    })
}

fn candidate(index: usize, paint: Paint, bbox: Rect, scope: &Scope) -> Option<Candidate> {
    let bbox = bbox.normalized();
    if !is_finite_rect(bbox) || bbox.x0 >= bbox.x1 || bbox.y0 >= bbox.y1 {
        return None;
    }
    Some(Candidate {
        op_index: index,
        paint,
        bbox,
        in_annotation: scope.in_annotation(),
    })
}

/// Text drawn in a painting mode, outside annotations, with a box.
fn is_visible_text(
    info: &CharInfo,
    semantic: &SemanticPage,
    run_op: &HashMap<TextRunId, usize>,
) -> bool {
    info.char_type != CharType::NotUnicode
        && info.char_type != CharType::Generated
        && info.unicode != 0
        && is_finite_rect(info.char_box)
        && area(info.char_box.normalized()) > 0.0
        && run_op.contains_key(&info.text_object)
        && semantic
            .text_runs
            .get(info.text_object.index())
            // Painting modes only: invisible (3) and clip-only (7) text was never visible.
            .is_some_and(|run| matches!(run.render_mode, 0 | 1 | 2 | 4 | 5 | 6))
}

/// The visible characters mostly under `candidate`, shown before it (or, with
/// `later`, after it).
fn chars_under(
    text: &TextPage,
    visible: &[usize],
    run_op: &HashMap<TextRunId, usize>,
    candidate: &Candidate,
    later: bool,
) -> Vec<usize> {
    visible
        .iter()
        .copied()
        .filter(|&index| {
            let info = &text.chars()[index];
            let shown = run_op.get(&info.text_object).copied().unwrap_or(0);
            let side = if later {
                shown > candidate.op_index
            } else {
                shown < candidate.op_index
            };
            let char_box = info.char_box.normalized();
            side && area(overlap(char_box, candidate.bbox)) >= MIN_CHAR_OVERLAP * area(char_box)
        })
        .collect()
}

/// The topmost paint of each device pixel and where the text pass stamped.
struct Attribution {
    matrix: Matrix,
    width: u32,
    height: u32,
    map: AttributionMap,
    glyphs: Vec<bool>,
}

impl Attribution {
    fn render(
        snapshot: &DocumentSnapshot,
        compiler: &PageCompiler,
        pz: PageZero,
        backend: &CpuBackend,
    ) -> Result<Self> {
        let mut ctx = parse_context();
        let page = Arc::new(compiler.compile(snapshot, PageIndex(pz.0), &mut ctx)?);
        let crop = page.bounds.crop;
        let full = crop.width() * crop.height() * ATTRIBUTION_SCALE * ATTRIBUTION_SCALE;
        let scale = if full > ATTRIBUTION_MAX_PIXELS {
            ATTRIBUTION_SCALE * (ATTRIBUTION_MAX_PIXELS / full).sqrt()
        } else {
            ATTRIBUTION_SCALE
        };
        let width = (crop.width() * scale).ceil().max(1.0) as u32;
        let height = (crop.height() * scale).ceil().max(1.0) as u32;
        // Upright whatever the page's /Rotate: only which paint wins matters.
        let matrix = crate::commands::render::display_matrix(0, crop, scale);
        let request = RenderRequest {
            page,
            transform: PageTransform { matrix },
            crop: None,
            output_size: DeviceSize { width, height },
            output_format: OutputFormat::Rgba8PremultipliedSrgb,
            background: Background::White,
            color_policy: exprim::render_api::RenderColorPolicy::Original,
            annotations: AnnotationMode::StaticAppearances,
            quality: RenderQuality::Normal,
            limits: render_limits(),
            residency: OutputResidency::HostRequired,
        };
        let prepared = backend.prepare_attribution(&request)?;
        let map = render_attribution(&prepared);
        let glyphs = glyph_stamp_mask(&prepared, map.coverage_threshold);
        Ok(Self {
            matrix,
            width: map.width,
            height: map.height,
            map,
            glyphs,
        })
    }

    /// The characters of `chars` that are hidden: an opaque path or image is
    /// the topmost paint on at least [`MIN_HIDDEN`] of their glyph pixels.
    /// With them, the share of their glyph pixels hidden.
    fn hidden(&self, text: &TextPage, chars: &[usize]) -> (Vec<usize>, f64) {
        let pixel_count = (self.width as usize).saturating_mul(self.height as usize);
        if self.map.leaf.len() != pixel_count || self.glyphs.len() != pixel_count {
            return (Vec::new(), 0.0);
        }
        let mut hidden = Vec::new();
        let (mut area, mut won) = (0u64, 0u64);
        for &index in chars {
            let Some(device) = self.device_box(text.chars()[index].char_box) else {
                continue;
            };
            let (char_area, char_won) = self.count_box(device);
            if char_area == 0 || (char_won as f64) < MIN_HIDDEN * char_area as f64 {
                continue;
            }
            hidden.push(index);
            area += char_area;
            won += char_won;
        }
        let share = if area == 0 {
            0.0
        } else {
            won as f64 / area as f64
        };
        (hidden, share)
    }

    /// The glyph pixels of a device box, and how many of them a cover won.
    fn count_box(&self, (x0, y0, x1, y1): (u32, u32, u32, u32)) -> (u64, u64) {
        let (mut area, mut won) = (0u64, 0u64);
        let width = self.width as usize;
        for y in y0 as usize..y1 as usize {
            for at in y * width + x0 as usize..y * width + x1 as usize {
                if self.glyphs[at] {
                    area += 1;
                    won += u64::from(self.is_cover(at));
                }
            }
        }
        (area, won)
    }

    fn is_cover(&self, at: usize) -> bool {
        let leaf = self.map.leaf[at];
        let origin = self.map.origin[at];
        (leaf == PaintLeaf::Path as u8 || leaf == PaintLeaf::Image as u8)
            && (origin == PaintOrigin::PageContent as u8
                || origin == PaintOrigin::FormXObject as u8
                || origin == PaintOrigin::AnnotationAppearance as u8)
    }

    /// `rect` in device pixels, clamped to the render.
    fn device_box(&self, rect: Rect) -> Option<(u32, u32, u32, u32)> {
        if !is_finite_rect(rect) {
            return None;
        }
        let corners = [
            (rect.x0, rect.y0),
            (rect.x0, rect.y1),
            (rect.x1, rect.y0),
            (rect.x1, rect.y1),
        ]
        .map(|(x, y)| self.matrix.apply(Point { x, y }));
        let x0 = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let y0 = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let x1 = corners
            .iter()
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let y1 = corners
            .iter()
            .map(|p| p.y)
            .fold(f64::NEG_INFINITY, f64::max);
        let clamp = |value: f64, extent: u32| value.clamp(0.0, f64::from(extent)) as u32;
        let (x0, y0) = (
            clamp(x0.floor(), self.width),
            clamp(y0.floor(), self.height),
        );
        let (x1, y1) = (clamp(x1.ceil(), self.width), clamp(y1.ceil(), self.height));
        (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
    }
}

fn chars_text(text: &TextPage, chars: &[usize]) -> String {
    let units: Vec<u16> = chars
        .iter()
        .map(|&index| text.chars()[index].unicode as u16)
        .collect();
    String::from_utf16_lossy(&units)
}

fn intersects(a: Rect, b: Rect) -> bool {
    a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1
}

fn overlap(a: Rect, b: Rect) -> Rect {
    Rect {
        x0: a.x0.max(b.x0),
        y0: a.y0.max(b.y0),
        x1: a.x1.min(b.x1),
        y1: a.y1.min(b.y1),
    }
}

/// Area of a normalized rectangle; zero when it is empty.
fn area(rect: Rect) -> f64 {
    (rect.x1 - rect.x0).max(0.0) * (rect.y1 - rect.y0).max(0.0)
}

fn is_finite_rect(rect: Rect) -> bool {
    [rect.x0, rect.y0, rect.x1, rect.y1]
        .iter()
        .all(|value| value.is_finite())
}
