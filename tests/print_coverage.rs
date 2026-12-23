#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests for `exprim::inspect` and `exprim::print_ir::coverage`.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::thread;

use exprim::CancellationToken;
use exprim::inspect::{
    color::{ColorSpaceDesc, ColorSpaceFamily},
    content::{SemanticOp, SemanticPage},
    doctor::examine_snapshot,
    document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext},
    function::Function,
    geom::{Matrix, Point, Rect},
    image::{
        DecodeLimits, DecodeParameters, DecodedFormat, ImageCodec, ImageDescriptor, JpegCodec,
        JpxCodec,
    },
    object::{Dictionary, NameId, ObjectId, PdfObject},
    page_ir::{
        BlendMode, FillRule, ImageCodecKind, LineCap, LineJoin, PaintOrigin, PathData, PathVerb,
        StrokeStyle,
    },
    source::OwnedBytesSource,
};
use exprim::print_ir::coverage::{
    CoverageEmitError, CoverageError, CoverageEvent, CoverageLimits, CoveragePrecision,
    CoverageRole, CoverageRun, PageCoveragePlan,
};
use exprim::print_ir::{PrintOperationRef, PrintRetentionLimits, capture_page_print};
use exprim::test_support::builder::PdfBuilder;
use exprim::test_support::fonts::minimal_ttf;

fn open_pdf(bytes: Vec<u8>) -> DocumentSnapshot {
    DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(bytes)),
        DocumentLimits::default(),
    )
    .expect("open synthetic PDF")
}

fn single_page_pdf(page_extra: &str, resources: &str, content: &[u8]) -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R {page_extra} /Resources {resources} /Contents 4 0 R >>"
        ),
    );
    pdf.add_stream(4, "", content);
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

/// Owned, comparable per-row record of emitted coverage & image events.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RowRecord {
    Coverage {
        operation: PrintOperationRef,
        role: CoverageRole,
        alpha: u16,
        blend_mode: BlendMode,
        pixels: Vec<(u32, u16)>,
    },
    Image {
        operation: PrintOperationRef,
        alpha: u16,
        blend_mode: BlendMode,
        components_per_pixel: u8,
        pixels: Vec<(u32, Vec<u16>, u16)>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DrawSummary {
    operation: PrintOperationRef,
    role: CoverageRole,
    alpha: u16,
    blend_mode: BlendMode,
    coverage: BTreeMap<(u32, u32), u16>,
    image_pixels: BTreeMap<(u32, u32), (u8, Vec<u16>, u16)>,
}

fn record_coverage_row(draw: &mut DrawSummary, y: u32, runs: &[CoverageRun<'_>]) {
    let mut prev_x = 0u32;
    let mut first = true;
    for run in runs {
        match *run {
            CoverageRun::Solid { x0, x1, coverage } => {
                assert!(x0 < x1);
                assert!(coverage > 0);
                assert!(first || x0 >= prev_x, "runs out of order");
                prev_x = x1;
                first = false;
                for x in x0..x1 {
                    draw.coverage.insert((x, y), coverage);
                }
            }
            CoverageRun::Samples { x0, samples } => {
                assert!(!samples.is_empty());
                assert!(first || x0 >= prev_x, "runs out of order");
                prev_x = x0 + samples.len() as u32;
                first = false;
                for (i, &cov) in samples.iter().enumerate() {
                    assert!(cov > 0, "zero sample inside non-zero run");
                    draw.coverage.insert((x0 + i as u32, y), cov);
                }
            }
        }
    }
}

fn row_records_for_y(draws: &[DrawSummary], row_y: u32) -> Vec<RowRecord> {
    let mut records = Vec::new();
    for draw in draws {
        let cov_pixels: Vec<(u32, u16)> = draw
            .coverage
            .iter()
            .filter(|&(&(_, py), _)| py == row_y)
            .map(|(&(px, _), &v)| (px, v))
            .collect();
        if !cov_pixels.is_empty() {
            records.push(RowRecord::Coverage {
                operation: draw.operation,
                role: draw.role,
                alpha: draw.alpha,
                blend_mode: draw.blend_mode,
                pixels: cov_pixels,
            });
        }
        let img_pixels: Vec<(u32, Vec<u16>, u16)> = draw
            .image_pixels
            .iter()
            .filter(|&(&(_, py), _)| py == row_y)
            .map(|(&(px, _), (_, c, cov))| (px, c.clone(), *cov))
            .collect();
        if !img_pixels.is_empty() {
            let comps = draw
                .image_pixels
                .values()
                .next()
                .map_or(0, |(cpp, _, _)| *cpp);
            records.push(RowRecord::Image {
                operation: draw.operation,
                alpha: draw.alpha,
                blend_mode: draw.blend_mode,
                components_per_pixel: comps,
                pixels: img_pixels,
            });
        }
    }
    records
}

fn collect_draws(
    plan: &PageCoveragePlan,
    rows: std::ops::Range<u32>,
    limits: &CoverageLimits,
) -> Result<Vec<DrawSummary>, CoverageEmitError<()>> {
    let mut draws: Vec<DrawSummary> = Vec::new();
    let mut active: Option<DrawSummary> = None;
    plan.emit_strip(rows, limits, &mut |event| {
        match event {
            CoverageEvent::BeginDraw {
                operation,
                role,
                alpha,
                blend_mode,
            } => {
                assert!(active.is_none(), "nested BeginDraw");
                active = Some(DrawSummary {
                    operation,
                    role,
                    alpha,
                    blend_mode,
                    coverage: BTreeMap::new(),
                    image_pixels: BTreeMap::new(),
                });
            }
            CoverageEvent::CoverageRow(row) => {
                let draw = active.as_mut().expect("CoverageRow inside draw");
                record_coverage_row(draw, row.y, row.runs);
            }
            CoverageEvent::ImageRow(slice) => {
                let draw = active.as_mut().expect("ImageRow inside draw");
                let comps = slice.components_per_pixel as usize;
                assert_eq!(slice.coverage.len(), slice.len as usize);
                assert_eq!(slice.components.len(), slice.len as usize * comps);
                for i in 0..slice.len as usize {
                    let c = slice.components[i * comps..(i + 1) * comps].to_vec();
                    draw.image_pixels.insert(
                        (slice.x0 + i as u32, slice.y),
                        (slice.components_per_pixel, c, slice.coverage[i]),
                    );
                }
            }
            CoverageEvent::EndDraw { operation } => {
                let draw = active.take().expect("EndDraw matches BeginDraw");
                assert_eq!(draw.operation, operation);
                draws.push(draw);
            }
            CoverageEvent::BeginGroup { .. }
            | CoverageEvent::EndGroup { .. }
            | CoverageEvent::SetSoftMask { .. } => {}
            _ => {}
        }
        Ok(())
    })?;
    assert!(active.is_none());
    Ok(draws)
}

fn collect_rows_by_strip_height(
    plan: &PageCoveragePlan,
    strip_height: u32,
    limits: &CoverageLimits,
) -> BTreeMap<u32, Vec<RowRecord>> {
    let height = plan.grid().height;
    let mut per_row: BTreeMap<u32, Vec<RowRecord>> = BTreeMap::new();
    let mut y = 0u32;
    while y < height {
        let end = (y + strip_height).min(height);
        let draws = collect_draws(plan, y..end, limits).expect("emit strip");
        for row_y in y..end {
            per_row.insert(row_y, row_records_for_y(&draws, row_y));
        }
        y = end;
    }
    per_row
}

#[test]
fn inspect_surface_and_operation_ref_traits() {
    let bytes = single_page_pdf(
        "/MediaBox [0 0 60 40]",
        "<< >>",
        b"0 0 0 1 k 5 5 20 10 re f 1 0 0 0 k 30 10 15 15 re f",
    );
    let doc = open_pdf(bytes);
    let report = examine_snapshot(&doc, None);
    assert_eq!(report.pages.len(), 1);

    let mut ctx = ParseContext::new();
    let page_ref = doc.page(PageIndex(0)).expect("page 0");
    assert!(page_ref.object.is_some());

    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture page print");
    let semantic: &SemanticPage = &capture.semantic;
    assert!(
        semantic
            .ops
            .iter()
            .any(|op| matches!(op, SemanticOp::Fill { .. }))
    );

    // Verify PrintOperationRef derives Hash, Ord, PartialOrd, Eq, Copy, Debug.
    let ops: Vec<PrintOperationRef> = capture
        .retained
        .draws()
        .iter()
        .map(|d| d.operation())
        .collect();
    assert_eq!(ops.len(), 2);
    let set: HashSet<PrintOperationRef> = ops.iter().copied().collect();
    assert_eq!(set.len(), 2);
    let mut map: BTreeMap<PrintOperationRef, usize> = BTreeMap::new();
    for (i, &op) in ops.iter().enumerate() {
        map.insert(op, i);
    }
    assert_eq!(map.len(), 2);
    assert!(ops[0] < ops[1]);

    // Smoke-check remaining re-exported inspect types compile and construct cleanly.
    let _m = Matrix::IDENTITY;
    let _p = Point { x: 1.0, y: 2.0 };
    let _r = Rect {
        x0: 0.0,
        y0: 0.0,
        x1: 10.0,
        y1: 10.0,
    };
    let _obj_id = ObjectId::new(1, 0);
    let _null = PdfObject::Null;
    let _dict: Option<&Dictionary> = None;
    let _name_id: Option<NameId> = None;
    let _path = PathData {
        verbs: Arc::from([]),
        points: Arc::from([]),
    };
    let _verb = PathVerb::MoveTo;
    let _rule = FillRule::NonZero;
    let _cap = LineCap::Butt;
    let _join = LineJoin::Miter;
    let _style = StrokeStyle {
        width: 1.0,
        cap: _cap,
        join: _join,
        miter_limit: 10.0,
        dash_pattern: Arc::from([]),
        dash_phase: 0.0,
    };
    let _blend = BlendMode::Normal;
    let _codec_kind = ImageCodecKind::Dct;
    let _origin = PaintOrigin::default();
    let _cs = ColorSpaceDesc {
        family: ColorSpaceFamily::DeviceCmyk,
        components: 4,
        object: None,
    };
    let _limits = DecodeLimits::default();
    let _parms = DecodeParameters::default();
    let _fmt = DecodedFormat::Cmyk8;
    let _desc = ImageDescriptor {
        width: 1,
        height: 1,
        bits_per_component: 8,
        color_space: Some(_cs),
        is_mask: false,
        interpolate: false,
        filters: Vec::new(),
        object: None,
    };
    let _jpeg: &dyn ImageCodec = &JpegCodec;
    let _jpx = JpxCodec::new();
    let _jpx_ref: &dyn ImageCodec = &_jpx;
    let _fn = Function::Identity { n_out: 1 };
}

#[test]
fn fractional_coordinates_curves_and_precision_u8_vs_u16() {
    // Fractional page extent 100.3 x 50.7 pt at 72 DPI -> 101 x 51 px.
    // Draw 1: rectangle with fractional edge x = 10.002..30.0 (tests U16 vs U8 precision).
    // Draw 2: cubic curve blob.
    // Draw 3: EvenOdd donut (outer 40..80, inner 50..70) leaving center empty.
    let content = b"\
0 0 0 1 k
10.002 10 20 30 re f
0 1 0 0 k
5 5 m 5 45 35 45 35 5 c h f
1 0 0 0 k
40 5 40 40 re 50 15 20 20 re f*
";
    let doc = open_pdf(single_page_pdf(
        "/MediaBox [0 0 100.3 50.7]",
        "<< >>",
        content,
    ));
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture");
    let limits = CoverageLimits::default();

    let plan_u8 = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U8,
        &limits,
        &mut ctx,
    )
    .expect("prepare u8");
    let plan_u16 = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        &limits,
        &mut ctx,
    )
    .expect("prepare u16");

    assert_eq!(plan_u8.grid().width, 101);
    assert_eq!(plan_u8.grid().height, 51);
    assert_eq!(plan_u8.grid(), plan_u16.grid());

    let draws_u8 = collect_draws(&plan_u8, 0..51, &limits).expect("emit u8");
    let draws_u16 = collect_draws(&plan_u16, 0..51, &limits).expect("emit u16");
    assert_eq!(draws_u8.len(), 3);
    assert_eq!(draws_u16.len(), 3);

    // Every emitted draw matches the exact PrintOperationRef in capture.retained.draws().
    for (i, retained_draw) in capture.retained.draws().iter().enumerate() {
        assert_eq!(draws_u8[i].operation, retained_draw.operation());
        assert_eq!(draws_u16[i].operation, retained_draw.operation());
        assert_eq!(draws_u16[i].role, CoverageRole::Fill);
    }

    // Draw 1: interior pixel (20, 25) is full coverage; left fractional edge x=10 has 0.998 area:
    // U8 rounds 0.998*255 = 254.49 -> 254 (or 255); U16 gives ~65404 (< 65535), strictly distinguishing sub-1/255 shifts!
    assert_eq!(draws_u8[0].coverage.get(&(20, 25)), Some(&255));
    assert_eq!(draws_u16[0].coverage.get(&(20, 25)), Some(&65_535));
    let edge_u16 = *draws_u16[0].coverage.get(&(10, 25)).expect("edge pixel");
    assert!(
        edge_u16 > 65_000 && edge_u16 < 65_535,
        "expected U16 subpixel edge coverage near 0.998*65535, got {edge_u16}"
    );

    // Draw 2: cubic curve has partial anti-aliased boundary pixels and solid interior.
    assert!(draws_u16[1].coverage.values().any(|&v| v > 0 && v < 65_535));
    assert!(draws_u16[1].coverage.values().any(|&v| v == 65_535));

    // Draw 3: EvenOdd hole — outer ring covered, center (60, 25) empty!
    assert_eq!(draws_u16[2].coverage.get(&(45, 25)), Some(&65_535));
    assert_eq!(draws_u16[2].coverage.get(&(60, 25)), None);

    // Verify /Rotate 90 and /UserUnit 2.0 scale and swap axes properly.
    let doc_rot = open_pdf(single_page_pdf(
        "/MediaBox [0 0 40 20] /Rotate 90 /UserUnit 2",
        "<< >>",
        b"0 0 0 1 k 0 0 10 10 re f",
    ));
    let mut ctx_rot = ParseContext::new();
    let cap_rot = capture_page_print(
        &doc_rot,
        PageIndex(0),
        &mut ctx_rot,
        &PrintRetentionLimits::default(),
    )
    .expect("capture rot");
    let plan_rot = PageCoveragePlan::prepare(
        &doc_rot,
        PageIndex(0),
        &cap_rot,
        72.0,
        CoveragePrecision::U16,
        &limits,
        &mut ctx_rot,
    )
    .expect("prepare rot");
    // Unrotated with UserUnit=2 is 80x40 pt; Rotate 90 swaps to 40x80 px.
    assert_eq!(plan_rot.grid().width, 40);
    assert_eq!(plan_rot.grid().height, 80);
    let rot_draws = collect_draws(&plan_rot, 0..80, &limits).expect("emit rot");
    assert_eq!(rot_draws.len(), 1);
    assert_eq!(rot_draws[0].coverage.get(&(5, 5)), Some(&65_535));
}

#[test]
fn stroked_paths_dashes_and_fill_stroke_pairing() {
    let content = b"\
0 0 0 1 K
4 w
[8 8] 0 d
10 30 m 70 30 l S
[] 0 d
1 0 0 0 k 0 1 0 0 K
2 w
20 5 20 15 re B
";
    let doc = open_pdf(single_page_pdf("/MediaBox [0 0 80 40]", "<< >>", content));
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture");
    let limits = CoverageLimits::default();
    let plan = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        &limits,
        &mut ctx,
    )
    .expect("prepare");
    let draws = collect_draws(&plan, 0..40, &limits).expect("emit");
    // 1 dashed stroke + 2 sub-draws (Fill then Stroke) for B.
    assert_eq!(draws.len(), 3);
    assert_eq!(draws[0].role, CoverageRole::Stroke);
    assert_eq!(draws[0].operation, capture.retained.draws()[0].operation());

    // Dashed line at y=30 (device row y = 40 - 30 = 10): on at x=12, off at x=22, on at x=28.
    assert_eq!(draws[0].coverage.get(&(12, 10)), Some(&65_535));
    assert_eq!(draws[0].coverage.get(&(22, 10)), None);
    assert_eq!(draws[0].coverage.get(&(28, 10)), Some(&65_535));

    // FillStroke (B): Fill first, then Stroke, both keyed to the exact same PrintOperationRef!
    assert_eq!(draws[1].role, CoverageRole::Fill);
    assert_eq!(draws[2].role, CoverageRole::Stroke);
    assert_eq!(draws[1].operation, capture.retained.draws()[1].operation());
    assert_eq!(draws[2].operation, capture.retained.draws()[1].operation());
    // Fill covers interior (30, 27); stroke covers perimeter (20, 27) and leaves center (30, 27) empty.
    assert_eq!(draws[1].coverage.get(&(30, 27)), Some(&65_535));
    assert_eq!(draws[2].coverage.get(&(20, 27)), Some(&65_535));
    assert_eq!(draws[2].coverage.get(&(30, 27)), None);
}

#[test]
fn non_rectangular_clip_masks_restore_and_budget_enforcement() {
    // Diagonal triangle clip covering bottom-left half (x + (40 - y) <= 40 => y_dev >= x_dev),
    // then Q restores unclipped state for a second draw.
    let content = b"\
q
0 0 m 40 0 l 0 40 l h W n
1 0 0 0 k 0 0 40 40 re f
Q
0 1 0 0 k 30 30 8 8 re f
";
    let doc = open_pdf(single_page_pdf("/MediaBox [0 0 40 40]", "<< >>", content));
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture");
    let limits = CoverageLimits::default();
    let plan = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        &limits,
        &mut ctx,
    )
    .expect("prepare");
    let draws = collect_draws(&plan, 0..40, &limits).expect("emit");
    assert_eq!(draws.len(), 2);

    // Draw 0: clipped to triangle (0,0)-(40,0)-(0,40) in user space => (0,40)-(40,40)-(0,0) in device space.
    // (5, 35) is deep inside triangle; (35, 5) is outside triangle; (20, 20) sits on diagonal edge.
    assert_eq!(draws[0].coverage.get(&(5, 35)), Some(&65_535));
    assert_eq!(draws[0].coverage.get(&(35, 5)), None);
    let diag = *draws[0].coverage.get(&(20, 20)).expect("diagonal pixel");
    assert!(
        diag > 0 && diag < 65_535,
        "diagonal clip edge should be anti-aliased, got {diag}"
    );

    // Draw 1 (after Q): unclipped at user (30..38, 30..38) => device (30..38, 2..10).
    assert_eq!(draws[1].coverage.get(&(34, 6)), Some(&65_535));

    // Tiny clip_mask_budget_bytes triggers CoverageError::Limit cleanly.
    let tiny_limits = CoverageLimits {
        clip_mask_budget_bytes: 16,
        ..CoverageLimits::default()
    };
    let err = collect_draws(&plan, 0..40, &tiny_limits).expect_err("budget should fail");
    assert!(matches!(
        err,
        CoverageEmitError::Coverage(CoverageError::Limit(_))
    ));
}

#[test]
fn glyph_outlines_fill_stroke_and_invisible_modes() {
    let ttf = minimal_ttf();
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 60] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    // Minimal TTF maps ASCII 'A' (0x41) to triangle glyph (100,50)-(900,50)-(500,650) in 1000 upem.
    // Emit Tr 0 (fill), Tr 2 (fill + stroke), Tr 3 (invisible — must emit nothing).
    let content = b"\
0 0 0 1 k 1 0 0 0 K 1 w
BT /F1 40 Tf 0 Tr 10 10 Td (A) Tj ET
BT /F1 40 Tf 2 Tr 55 10 Td (A) Tj ET
BT /F1 40 Tf 3 Tr 90 10 Td (A) Tj ET
";
    pdf.add_stream(4, "", content);
    pdf.add_object(
        5,
        "<< /Type /Font /Subtype /TrueType /BaseFont /TriFont /FirstChar 65 /LastChar 65 /Widths [1000] /FontDescriptor 6 0 R >>",
    );
    pdf.add_object(
        6,
        "<< /Type /FontDescriptor /FontName /TriFont /Flags 32 /FontBBox [0 0 1000 1000] /FontFile2 7 0 R >>",
    );
    pdf.add_stream(7, &format!("/Length1 {}", ttf.len()), &ttf);
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes());
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture text");
    let limits = CoverageLimits::default();
    let plan = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        &limits,
        &mut ctx,
    )
    .expect("prepare text");
    let draws = collect_draws(&plan, 0..60, &limits).expect("emit text");
    // Tr 0 -> 1 TextFill, Tr 2 -> 1 TextFill + 1 TextStroke, Tr 3 -> 0 draws.
    assert_eq!(draws.len(), 3);
    assert_eq!(draws[0].role, CoverageRole::TextFill);
    assert_eq!(draws[1].role, CoverageRole::TextFill);
    assert_eq!(draws[2].role, CoverageRole::TextStroke);
    assert_eq!(draws[1].operation, draws[2].operation);
    assert_ne!(draws[0].operation, draws[1].operation);

    // Triangle glyph at (10, 10), size 40:
    // User vertices: (14, 12), (46, 12), (30, 36) -> device vertices: (14, 48), (46, 48), (30, 24).
    // Center (30, 40) is covered; top-left bbox corner (15, 25) is empty (proving real outline, not box).
    assert_eq!(draws[0].coverage.get(&(30, 40)), Some(&65_535));
    assert_eq!(draws[0].coverage.get(&(15, 25)), None);
}

#[test]
fn authored_cmyk_image_rows_smask_and_stencil_preserve_channels() {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 10] /Resources << /XObject << /ImCmyk 5 0 R /ImMask 7 0 R >> >> /Contents 4 0 R >>",
    );
    // Place 2x1 CMYK image with SMask at [0..10, 0..10], and 2x1 ImageMask stencil at [10..20, 0..10].
    let content = b"\
q 10 0 0 10 0 0 cm /ImCmyk Do Q
0 0 0 1 k
q 10 0 0 10 10 0 cm /ImMask Do Q
";
    pdf.add_stream(4, "", content);
    // 2x1 8-bit DeviceCMYK image:
    // pixel 0: C=255, M=0, Y=128, K=64
    // pixel 1: C=0, M=255, Y=0, K=255
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Image /Width 2 /Height 1 /ColorSpace /DeviceCMYK /BitsPerComponent 8 /SMask 6 0 R",
        &[255, 0, 128, 64, 0, 255, 0, 255],
    );
    // 2x1 8-bit grayscale SMask: pixel 0 = 255 (opaque), pixel 1 = 128 (~50% opacity).
    pdf.add_stream(
        6,
        "/Type /XObject /Subtype /Image /Width 2 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &[255, 128],
    );
    // 2x1 1-bit /ImageMask true: bit0=0 (painted), bit1=1 (transparent) -> byte 0b0100_0000 = 0x40.
    pdf.add_stream(
        7,
        "/Type /XObject /Subtype /Image /Width 2 /Height 1 /ImageMask true /BitsPerComponent 1",
        &[0x40],
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes());
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture image");
    let limits = CoverageLimits::default();
    let plan = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        &limits,
        &mut ctx,
    )
    .expect("prepare image");
    let draws = collect_draws(&plan, 0..10, &limits).expect("emit image");
    assert_eq!(draws.len(), 2);

    // Draw 0: authored 4-channel CMYK + SMask opacity (no sRGB conversion).
    assert_eq!(draws[0].role, CoverageRole::Image);
    assert_eq!(draws[0].operation, capture.retained.draws()[0].operation());
    let (cpp0, ref c0, cov0) = draws[0].image_pixels[&(2, 5)];
    assert_eq!(cpp0, 4);
    assert_eq!(c0.as_slice(), &[65_535, 0, 128 * 257, 64 * 257]);
    assert_eq!(cov0, 65_535);

    let (cpp1, ref c1, cov1) = draws[0].image_pixels[&(7, 5)];
    assert_eq!(cpp1, 4);
    assert_eq!(c1.as_slice(), &[0, 65_535, 0, 65_535]);
    assert_eq!(cov1, 128 * 257);

    // Draw 1: 1-bit ImageMask stencil: left half (x=10..15) painted, right half (x=15..20) transparent.
    assert_eq!(draws[1].role, CoverageRole::ImageMaskStencil);
    assert_eq!(draws[1].operation, capture.retained.draws()[1].operation());
    assert_eq!(draws[1].coverage.get(&(12, 5)), Some(&65_535));
    assert_eq!(draws[1].coverage.get(&(17, 5)), None);
}

#[test]
fn strip_height_and_multithread_bit_exact_determinism() {
    let ttf = minimal_ttf();
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 96.4 80.2] /Resources << /Font << /F1 5 0 R >> /XObject << /Im 8 0 R >> >> /Contents 4 0 R >>",
    );
    let content = b"\
0.2 0.4 0.6 0.1 k
5.25 6.5 m 90.5 10.2 85.1 72.8 12.3 70.4 c h f
q
10 10 m 85 15 l 50 75 l h W n
0 0.8 0 0 k 0 0 96 80 re f
0 0 0 1 K 2.5 w [5 4] 1 d 8 20 m 88 60 l S
Q
0 0 0 1 k
BT /F1 36 Tf 2 Tr 12 20 Td (A) Tj ET
q 24 0 0 24 62 12 cm /Im Do Q
";
    pdf.add_stream(4, "", content);
    pdf.add_object(
        5,
        "<< /Type /Font /Subtype /TrueType /BaseFont /TriFont /FirstChar 65 /LastChar 65 /Widths [1000] /FontDescriptor 6 0 R >>",
    );
    pdf.add_object(
        6,
        "<< /Type /FontDescriptor /FontName /TriFont /Flags 32 /FontBBox [0 0 1000 1000] /FontFile2 7 0 R >>",
    );
    pdf.add_stream(7, &format!("/Length1 {}", ttf.len()), &ttf);
    pdf.add_stream(
        8,
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceCMYK /BitsPerComponent 8 /SMask 9 0 R",
        &[
            255, 0, 0, 0, 0, 255, 0, 0, // row 0
            0, 0, 255, 0, 0, 0, 0, 255, // row 1
        ],
    );
    pdf.add_stream(
        9,
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8",
        &[255, 192, 128, 64],
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes());
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture multi");
    let limits = CoverageLimits::default();

    for precision in [CoveragePrecision::U8, CoveragePrecision::U16] {
        let plan = Arc::new(
            PageCoveragePlan::prepare(
                &doc,
                PageIndex(0),
                &capture,
                72.0,
                precision,
                &limits,
                &mut ctx,
            )
            .expect("prepare multi"),
        );
        let height = plan.grid().height;
        let full = collect_rows_by_strip_height(&plan, height, &limits);
        assert!(full.values().any(|rows| !rows.is_empty()));

        for strip_h in [1u32, 13, 16, 64] {
            let striped = collect_rows_by_strip_height(&plan, strip_h, &limits);
            assert_eq!(
                striped, full,
                "strip height {strip_h} diverged from full-page strip at {precision:?}"
            );
        }

        // Concurrent 8-thread strip emission sharing immutable &PageCoveragePlan.
        let parallel = collect_rows_parallel(&plan, height, &limits);
        assert_eq!(
            parallel, full,
            "8-thread strip emission diverged from single-thread full-page at {precision:?}"
        );
    }
}

fn collect_rows_parallel(
    plan: &Arc<PageCoveragePlan>,
    height: u32,
    limits: &CoverageLimits,
) -> BTreeMap<u32, Vec<RowRecord>> {
    let mut handles = Vec::new();
    for tid in 0..8u32 {
        let plan_clone = Arc::clone(plan);
        let limits_clone = limits.clone();
        handles.push(thread::spawn(move || {
            let mut rows_out = Vec::new();
            let mut y = tid;
            while y < height {
                let draws =
                    collect_draws(&plan_clone, y..y + 1, &limits_clone).expect("emit 1-row strip");
                rows_out.push((y, row_records_for_y(&draws, y)));
                y += 8;
            }
            rows_out
        }));
    }
    let mut parallel: BTreeMap<u32, Vec<RowRecord>> = BTreeMap::new();
    for h in handles {
        for (y, rec) in h.join().expect("worker thread") {
            parallel.insert(y, rec);
        }
    }
    parallel
}

#[test]
fn cancellation_and_resource_limits_are_enforced() {
    let doc = open_pdf(single_page_pdf(
        "/MediaBox [0 0 100 100]",
        "<< >>",
        b"0 0 0 1 k 10 10 80 80 re f",
    ));
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture");

    // Pre-cancelled token aborts prepare().
    let token = CancellationToken::new();
    token.cancel();
    let cancelled_limits = CoverageLimits {
        cancellation: Some(token.clone()),
        ..CoverageLimits::default()
    };
    let err = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        &cancelled_limits,
        &mut ctx,
    )
    .expect_err("cancelled prepare");
    assert!(matches!(err, CoverageError::Cancelled));

    // max_page_pixels limit aborts prepare().
    let small_px = CoverageLimits {
        max_page_pixels: 500,
        ..CoverageLimits::default()
    };
    let err = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        &small_px,
        &mut ctx,
    )
    .expect_err("max_page_pixels");
    assert!(matches!(err, CoverageError::Limit(_)));

    // Valid plan + cancelled emit_strip + out-of-range strip.
    let plan = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        &CoverageLimits::default(),
        &mut ctx,
    )
    .expect("prepare");
    let err = collect_draws(&plan, 0..100, &cancelled_limits).expect_err("cancelled strip");
    assert!(matches!(
        err,
        CoverageEmitError::Coverage(CoverageError::Cancelled)
    ));
    let err =
        collect_draws(&plan, 0..101, &CoverageLimits::default()).expect_err("out of range strip");
    assert!(matches!(
        err,
        CoverageEmitError::Coverage(CoverageError::Invalid(_))
    ));
}

#[test]
fn stencil_followed_by_wider_masked_path_and_soft_mask() {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 30] /Resources << /XObject << /ImMask 5 0 R >> /ExtGState << /GS1 6 0 R >> >> /Contents 4 0 R >>",
    );
    // Narrow 4px stencil followed by a full-width diagonally clipped fill, then a soft-masked fill.
    let content = b"\
0 0 0 1 k
q 4 0 0 4 2 2 cm /ImMask Do Q
q
0 0 m 60 0 l 60 30 l h W n
1 0 0 0 k 0 0 60 30 re f
Q
q /GS1 gs 0 1 0 0 k 10 5 40 20 re f Q
";
    pdf.add_stream(4, "", content);
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Image /Width 2 /Height 1 /ImageMask true /BitsPerComponent 1",
        &[0x40],
    );
    pdf.add_object(
        6,
        "<< /Type /ExtGState /SMask << /Type /Mask /S /Alpha /G 7 0 R >> >>",
    );
    pdf.add_stream(
        7,
        "/Type /XObject /Subtype /Form /BBox [0 0 60 30] /Group << /S /Transparency /I true >>",
        b"0 0 0 1 k 15 5 30 20 re f",
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes());
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture");
    let limits = CoverageLimits::default();

    for precision in [CoveragePrecision::U8, CoveragePrecision::U16] {
        let plan = PageCoveragePlan::prepare(
            &doc,
            PageIndex(0),
            &capture,
            72.0,
            precision,
            &limits,
            &mut ctx,
        )
        .expect("prepare");
        let full = collect_rows_by_strip_height(&plan, 30, &limits);
        let striped = collect_rows_by_strip_height(&plan, 7, &limits);
        assert_eq!(striped, full);

        let mut saw_soft_mask = false;
        let mut group_depth = 0isize;
        plan.emit_strip(0..30, &limits, &mut |ev| {
            match ev {
                CoverageEvent::BeginGroup { .. } => group_depth += 1,
                CoverageEvent::EndGroup { .. } => group_depth -= 1,
                CoverageEvent::SetSoftMask { mask: Some(_) } => saw_soft_mask = true,
                _ => {}
            }
            Ok::<(), ()>(())
        })
        .expect("emit full");
        assert_eq!(group_depth, 0);
        assert!(saw_soft_mask);
    }
}

#[test]
fn mutated_pdf_bytes_never_panic_in_coverage_pipeline() {
    let base = single_page_pdf(
        "/MediaBox [0 0 40 30]",
        "<< >>",
        b"q 0 0 m 40 0 l 0 30 l h W n 0 0 0 1 k 4 4 30 20 re f Q 2 w [4 2] 0 d 2 15 m 38 15 l S",
    );
    let limits = CoverageLimits {
        max_page_pixels: 1 << 18,
        clip_mask_budget_bytes: 1 << 20,
        scratch_budget_bytes: 1 << 20,
        max_codec_pixels: 1 << 18,
        cancellation: None,
    };
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..80 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let rand = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let mut mutated = base.clone();
        let idx = (rand as usize) % mutated.len();
        mutated[idx] ^= ((rand >> 32) as u8).max(1);

        let Ok(doc) = DocumentSnapshot::open(
            Arc::new(OwnedBytesSource::new(mutated)),
            DocumentLimits::default(),
        ) else {
            continue;
        };
        if doc.page_count() == 0 {
            continue;
        }
        let mut ctx = ParseContext::new();
        let Ok(capture) = capture_page_print(
            &doc,
            PageIndex(0),
            &mut ctx,
            &PrintRetentionLimits::default(),
        ) else {
            continue;
        };
        let Ok(plan) = PageCoveragePlan::prepare(
            &doc,
            PageIndex(0),
            &capture,
            72.0,
            CoveragePrecision::U16,
            &limits,
            &mut ctx,
        ) else {
            continue;
        };
        let strip_end = plan.grid().height.min(16);
        let _ = plan.emit_strip(0..strip_end, &limits, &mut |_| Ok::<(), ()>(()));
    }
}

#[test]
fn translated_and_scaled_transparency_group_bounds_not_double_transformed() {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Fm1 5 0 R >> >> /Contents 4 0 R >>",
    );
    // Outer CTM scales by 2 and translates by (40, 20).
    pdf.add_stream(4, "", b"q 2 0 0 2 40 20 cm /Fm1 Do Q");
    // Form XObject with /BBox [0 0 20 15], /Matrix [1 0 0 1 5 5], and /Group /Transparency.
    // Page-space group bounds:
    //   BBox [0,0..20,15] -> Matrix -> [5,5..25,20] -> outer cm -> [50,30..90,60].
    // At 72 DPI on MediaBox [0 0 100 100] (y_dev = 100 - y_pdf):
    //   device bounds_px = [50, 40, 90, 70].
    // Inner fill `2 3 10 8 re f` -> [2,3..12,11] -> Matrix -> [7,8..17,16]
    //   -> outer cm -> [54,36..74,52] -> device x in 54..74, y in 48..64 (20x16 = 320 px).
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Form /BBox [0 0 20 15] /Matrix [1 0 0 1 5 5] /Group << /S /Transparency /I true >>",
        b"0 0 0 1 k 2 3 10 8 re f",
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes());
    let mut ctx = ParseContext::new();
    let capture = capture_page_print(
        &doc,
        PageIndex(0),
        &mut ctx,
        &PrintRetentionLimits::default(),
    )
    .expect("capture");
    let limits = CoverageLimits::default();

    for precision in [CoveragePrecision::U8, CoveragePrecision::U16] {
        let plan = PageCoveragePlan::prepare(
            &doc,
            PageIndex(0),
            &capture,
            72.0,
            precision,
            &limits,
            &mut ctx,
        )
        .expect("prepare");

        let mut begin_groups = Vec::new();
        let mut end_groups = Vec::new();
        let mut draws_inside_group = 0usize;
        let mut group_depth = 0usize;
        plan.emit_strip(0..100, &limits, &mut |ev| {
            match ev {
                CoverageEvent::BeginGroup {
                    group_id,
                    bounds_px,
                    isolated,
                    knockout,
                    ..
                } => {
                    group_depth += 1;
                    begin_groups.push((group_id, bounds_px, isolated, knockout));
                }
                CoverageEvent::BeginDraw { .. } => {
                    draws_inside_group += usize::from(group_depth > 0);
                }
                CoverageEvent::EndGroup { group_id } => {
                    group_depth -= 1;
                    end_groups.push(group_id);
                }
                _ => {}
            }
            Ok::<(), ()>(())
        })
        .expect("emit full strip");

        assert_eq!(group_depth, 0);
        assert_eq!(begin_groups.len(), 1, "expected translated group to emit");
        assert_eq!(begin_groups[0].1, [50, 40, 90, 70]);
        assert!(begin_groups[0].2, "group should be isolated");
        assert!(!begin_groups[0].3, "group should not be knockout");
        assert_eq!(end_groups, vec![begin_groups[0].0]);
        assert_eq!(draws_inside_group, 1);

        let full_cov = match precision {
            CoveragePrecision::U8 => 255u16,
            CoveragePrecision::U16 => 65_535u16,
        };
        let draws = collect_draws(&plan, 0..100, &limits).expect("collect draws");
        assert_eq!(draws.len(), 1);
        assert_eq!(draws[0].coverage.len(), 20 * 16);
        assert_eq!(draws[0].coverage.get(&(54, 48)), Some(&full_cov));
        assert_eq!(draws[0].coverage.get(&(73, 63)), Some(&full_cov));
        assert_eq!(draws[0].coverage.get(&(53, 48)), None);
        assert_eq!(draws[0].coverage.get(&(74, 63)), None);
        assert_eq!(draws[0].coverage.get(&(54, 47)), None);
        assert_eq!(draws[0].coverage.get(&(54, 64)), None);

        // Strip emission must remain bit-exact against full-page emission.
        let full = collect_rows_by_strip_height(&plan, 100, &limits);
        let striped = collect_rows_by_strip_height(&plan, 13, &limits);
        assert_eq!(striped, full);
    }
}

// ---------------------------------------------------------------------------
// Image decode budgets
// ---------------------------------------------------------------------------

/// A 64 x 64 pt page drawing each of `images` (dictionary entries, data) in
/// turn, `repeats` times over, on a grid of 8 pt cells.
fn image_grid_pdf(images: &[(String, Vec<u8>)], repeats: usize) -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    let names: String = (0..images.len())
        .map(|i| format!("/I{i} {} 0 R ", i + 5))
        .collect();
    pdf.add_object(
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 64 64] \
             /Resources << /XObject << {names}>> >> /Contents 4 0 R >>"
        ),
    );
    let content: String = (0..images.len() * repeats)
        .map(|n| {
            let (x, y) = (n % 8 * 8, n / 8 * 8);
            format!("q 8 0 0 8 {x} {y} cm /I{} Do Q\n", n % images.len())
        })
        .collect();
    pdf.add_stream(4, "", content.as_bytes());
    for (number, (dict, data)) in (5u32..).zip(images) {
        pdf.add_stream(number, dict, data);
    }
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn image_dict(side: u16, rest: &str) -> String {
    format!(
        "/Type /XObject /Subtype /Image /Width {side} /Height {side} \
         /ColorSpace /DeviceGray {rest}"
    )
}

fn gray_ramp(side: u16, step: usize) -> Vec<u8> {
    let side = usize::from(side);
    (0..side * side).map(|i| (i * step / 7) as u8).collect()
}

fn gray_jpeg(side: u16, step: usize) -> (String, Vec<u8>) {
    let mut data = Vec::new();
    jpeg_encoder::Encoder::new(&mut data, 90)
        .encode(
            &gray_ramp(side, step),
            side,
            side,
            jpeg_encoder::ColorType::Luma,
        )
        .expect("encode jpeg");
    let dict = image_dict(side, "/BitsPerComponent 8 /Filter /DCTDecode");
    (dict, data)
}

fn plan_images(
    pdf: Vec<u8>,
    limits: &CoverageLimits,
) -> Result<Vec<DrawSummary>, exprim::print_ir::coverage::CoverageError> {
    let doc = open_pdf(pdf);
    let mut ctx = ParseContext::new();
    let retention = PrintRetentionLimits::default();
    let capture = capture_page_print(&doc, PageIndex(0), &mut ctx, &retention).expect("capture");
    let plan = PageCoveragePlan::prepare(
        &doc,
        PageIndex(0),
        &capture,
        72.0,
        CoveragePrecision::U16,
        limits,
        &mut ctx,
    )?;
    Ok(collect_draws(&plan, 0..64, limits).expect("emit"))
}

/// A repeated image is one decode and one charge. Each draw used to decode it
/// again and count it again, so a logo on every line ran out of budget.
#[test]
fn a_repeated_image_is_charged_once() {
    let side = 200u16;
    let one_image = usize::from(side) * usize::from(side);
    let limits = CoverageLimits {
        scratch_budget_bytes: one_image * 3 / 2,
        max_codec_pixels: one_image as u64 * 3 / 2,
        ..CoverageLimits::default()
    };
    let logo = gray_jpeg(side, 1);
    let draws = plan_images(image_grid_pdf(std::slice::from_ref(&logo), 64), &limits)
        .expect("64 draws of one image fit where one does");
    assert_eq!(draws.len(), 64);
    let roomy = CoverageLimits::default();
    let single = plan_images(image_grid_pdf(std::slice::from_ref(&logo), 1), &roomy).expect("one");
    let pixels = |draw: &DrawSummary| -> Vec<Vec<u16>> {
        draw.image_pixels
            .values()
            .map(|(_, components, _)| components.clone())
            .collect()
    };
    for draw in &draws {
        assert_eq!(pixels(draw), pixels(&single[0]));
    }

    // The budget still holds: two different images are two charges.
    let two = image_grid_pdf(&[logo, gray_jpeg(side, 3)], 1);
    let scratch_only = CoverageLimits {
        max_codec_pixels: CoverageLimits::default().max_codec_pixels,
        ..limits
    };
    let error = plan_images(two, &scratch_only).expect_err("two images exceed it");
    assert!(
        matches!(error, exprim::print_ir::coverage::CoverageError::Limit(_)),
        "{error:?}"
    );
}

/// The JPEG decoder shrinks what its limits cannot hold. On plates that is
/// only acceptable when the plate cannot show the difference; otherwise the
/// image used to come out at half its resolution without a word.
#[test]
fn a_jpeg_is_never_shrunk_below_the_plate_resolution() {
    // Drawn 8 x 8 px in the grid, so a reduced decode still has detail to
    // spare; drawn over 64 x 64 px at 1/8 of 200 px it would not.
    let side = 200u16;
    let limits = CoverageLimits {
        max_codec_pixels: 2_500,
        ..CoverageLimits::default()
    };
    let jpeg = gray_jpeg(side, 1);
    let small = plan_images(image_grid_pdf(std::slice::from_ref(&jpeg), 1), &limits);
    assert_eq!(small.expect("a 50 px decode covers 8 px").len(), 1);

    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 64 64] \
         /Resources << /XObject << /I0 5 0 R >> >> /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", b"q 64 0 0 64 0 0 cm /I0 Do Q");
    pdf.add_stream(5, &jpeg.0, &jpeg.1);
    pdf.finish_classic_xref("/Root 1 0 R");
    let error = plan_images(pdf.into_bytes(), &limits).expect_err("50 px cannot cover 64 px");
    assert!(
        matches!(error, exprim::print_ir::coverage::CoverageError::Limit(_)),
        "{error:?}"
    );
}

/// JPEG 2000 needs several working bytes per sample it keeps. The budget is
/// for what the plan keeps, so an image whose pixels fit decodes.
#[test]
fn jpeg_2000_working_memory_does_not_count_as_kept_pixels() {
    let side = 2048u16;
    let pixels = usize::from(side) * usize::from(side);
    let image = jp2lam::Image::from_gray_bytes(side.into(), side.into(), &gray_ramp(side, 1))
        .expect("gray");
    let data = jp2lam::encode(&image, &jp2lam::EncodeOptions::default()).expect("encode jp2");
    let dict = image_dict(side, "/BitsPerComponent 8 /Filter /JPXDecode");
    let pdf = image_grid_pdf(&[(dict, data)], 1);
    let within = |scratch_budget_bytes| {
        let limits = CoverageLimits {
            scratch_budget_bytes,
            ..CoverageLimits::default()
        };
        plan_images(pdf.clone(), &limits)
    };
    assert_eq!(within(pixels * 5 / 4).expect("the pixels fit").len(), 1);
    within(pixels / 2).expect_err("the pixels do not fit");
}

/// Bilevel pixels count at their density, as the codecs' own limits do.
#[test]
fn bilevel_images_count_an_eighth_of_the_pixel_limit() {
    // Group 4: one `V0` bit per row that repeats the white row above.
    let side = 800u16;
    let parms = format!(
        "/BitsPerComponent 1 /Filter /CCITTFaxDecode \
         /DecodeParms << /K -1 /Columns {side} /Rows {side} /EndOfBlock false >>"
    );
    let scan = |padding: usize| {
        let data = vec![0xFF; usize::from(side) / 8 + padding];
        (image_dict(side, &parms), data)
    };
    let limits = CoverageLimits {
        max_codec_pixels: 170_000,
        ..CoverageLimits::default()
    };
    let draws = plan_images(image_grid_pdf(&[scan(0), scan(1)], 1), &limits)
        .expect("two 640,000-pixel scans count as 160,000");
    assert_eq!(draws.len(), 2);
}

/// Sharing a document-scoped `Jbig2Codec` across pages decodes `/JBIG2Globals`
/// once for the whole document rather than once per page of plates.
#[test]
fn shared_jbig2_codec_decodes_globals_once_across_pages() {
    // 12x5 embedded JBIG2 generic-region stream (no file header).
    const JBIG2_L_12X5: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x30, 0x00, 0x01, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x0c,
        0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x01, 0x2c, 0x00, 0x00, 0x01, 0x2c, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x02, 0x26, 0x00, 0x01, 0x00, 0x00, 0x00, 0x22, 0x00, 0x00, 0x00, 0x0c,
        0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
        0xff, 0xfd, 0xff, 0x02, 0xfe, 0xfe, 0xfe, 0xd2, 0x47, 0xc5, 0xc3, 0x1b, 0xff, 0xff, 0xac,
    ];
    // Minimal valid JBIG2Globals stream: one empty Huffman symbol dictionary
    // segment (seg 0, type 0, 0 referred, page 0, len 11: SDHUFF=1, ex=0, new=0,
    // B.1 run-length 0).
    const JBIG2_EMPTY_GLOBALS: &[u8] = &[
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 12 5] \
         /Resources << /XObject << /Im 7 0 R >> >> /Contents 5 0 R >>",
    );
    pdf.add_object(
        4,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 12 5] \
         /Resources << /XObject << /Im 7 0 R >> >> /Contents 6 0 R >>",
    );
    pdf.add_stream(5, "", b"q 12 0 0 5 0 0 cm /Im Do Q");
    pdf.add_stream(6, "", b"q 12 0 0 5 0 0 cm /Im Do Q");
    pdf.add_stream(
        7,
        "/Type /XObject /Subtype /Image /Width 12 /Height 5 /BitsPerComponent 1 \
         /ColorSpace /DeviceGray /Filter /JBIG2Decode \
         /DecodeParms << /JBIG2Globals 8 0 R >>",
        JBIG2_L_12X5,
    );
    pdf.add_stream(8, "", JBIG2_EMPTY_GLOBALS);
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes());
    let shared_jbig2 = exprim::image::Jbig2Codec::new();
    let limits = CoverageLimits::default();
    let mut ctx = ParseContext::new();

    for page_num in 0..2 {
        let capture = capture_page_print(
            &doc,
            PageIndex(page_num),
            &mut ctx,
            &PrintRetentionLimits::default(),
        )
        .expect("capture");
        let plan = PageCoveragePlan::prepare_with_caches(
            &doc,
            PageIndex(page_num),
            &capture,
            72.0,
            CoveragePrecision::U8,
            &limits,
            None,
            Some(&shared_jbig2),
            &mut ctx,
        )
        .expect("prepare");
        let draws = collect_draws(&plan, 0..plan.grid().height, &limits).expect("emit");
        assert_eq!(draws.len(), 1);
    }
    assert_eq!(
        shared_jbig2.globals_decode_count(),
        1,
        "shared JBIG2 codec must decode /JBIG2Globals once across both pages"
    );
}
