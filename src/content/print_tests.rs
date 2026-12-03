use std::sync::Arc;

use crate::content::PageCompiler;
use crate::document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext};
use crate::object::{ObjectId, PdfObject};
use crate::page_ir::{CompiledPage, DeviceSize, Matrix};
use crate::print_ir::{
    PdfRenderingIntent, PrintDrawKind, PrintInspectionError, PrintRetentionLimits,
    capture_page_print, inspect_document_print, inspect_page_print,
};
use crate::render_api::{
    AnnotationMode, Background, OutputFormat, OutputResidency, PageTransform, RenderColorPolicy,
    RenderLimits, RenderQuality, RenderRequest,
};
use crate::render_cpu::CpuBackend;
use crate::source::OwnedBytesSource;
use crate::test_support::{builder::PdfBuilder, page_content_hash};

#[test]
fn paired_print_capture_addresses_geometry_through_repeated_forms()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::content::SemanticOp;

    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Form 5 0 R >> >> /Contents 4 0 R >>");
    pdf.add_stream(4, "", b"q 1 0 0 1 5 5 cm /Form Do Q 0 .5 0 0 k 0 0 0 1 K 20 20 10 10 re B q 1 0 0 1 45 45 cm /Form Do Q");
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Form /BBox [0 0 10 10]",
        b".25 0 0 0 k 0 0 8 8 re f",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    let doc = DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(pdf.into_bytes())),
        DocumentLimits::default(),
    )?;
    let page = PageIndex(0);
    let ordinary = PageCompiler::new().compile_semantic(&doc, page, &mut ParseContext::new())?;
    let paired = capture_page_print(
        &doc,
        page,
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
    )?;
    assert_eq!(ordinary, paired.semantic);
    assert!(paired.semantic.ops.len() > 3);
    let authored: Vec<_> = paired
        .semantic
        .ops
        .iter()
        .enumerate()
        .filter_map(|(index, op)| {
            matches!(op, SemanticOp::Fill { .. } | SemanticOp::FillStroke { .. }).then_some(index)
        })
        .collect();
    assert_eq!(authored.len(), 3);
    let draws = paired.retained.draws();
    assert_eq!(draws.len(), 3);
    for ((draw, op_index), expected_ink) in draws.iter().zip(authored).zip([
        [0.25, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.0],
        [0.25, 0.0, 0.0, 0.0],
    ]) {
        assert_eq!(draw.operation().page_index(), Some(op_index));
        assert_eq!(draw.operation().pattern_index(), None);
        let paint = draw
            .fill
            .and_then(|id| paired.retained.paint(id))
            .ok_or("missing fill")?;
        assert_eq!(paint.components.as_ref(), &expected_ink);
    }
    assert_eq!(draws[0].stream_object, draws[2].stream_object);
    assert_ne!(draws[0].operation(), draws[2].operation());
    assert_eq!(draws[0].stream_object, Some(ObjectId::new(5, 0)));
    let stroke = draws[1]
        .stroke
        .and_then(|id| paired.retained.paint(id))
        .ok_or("missing stroke")?;
    assert_eq!(stroke.components.as_ref(), &[0.0, 0.0, 0.0, 1.0]);
    Ok(())
}

#[test]
fn print_capture_preserves_rendering_across_fixture_corpus()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::test_support::builder;

    let fixtures = [
        builder::xref_stream_fixture(2),
        builder::hybrid_fixture(2),
        builder::raster_scan(2, true),
        builder::vector_with_raster_outlier(3, 1),
        builder::incremental_redefined_content(),
        builder::encrypted_fixture(),
        builder::form_rect_replacement(),
        builder::translucent_rect_over_text(),
        builder::stamp_image_overlay(),
    ];
    let compiler = PageCompiler::new().with_annotations(true);
    let limits = PrintRetentionLimits::default();
    for bytes in fixtures {
        let document = DocumentSnapshot::open(
            Arc::new(OwnedBytesSource::new(bytes)),
            DocumentLimits::default(),
        )?;
        for index in 0..document.page_count() {
            let page = PageIndex(index);
            let normal = compiler.compile_semantic(&document, page, &mut ParseContext::new())?;
            let (captured, recorder) = compiler.compile_print_sidecar(
                &document,
                page,
                &mut ParseContext::new(),
                limits.clone(),
            )?;
            let mut context = ParseContext::new();
            let metadata =
                crate::print_ir::inspect_page_print_metadata(&document, page, &mut context)?;
            recorder.finish(&document, &mut context, metadata)?;
            assert_eq!(normal, captured);
            let normal = super::lower::lower(&normal);
            let captured = super::lower::lower(&captured);
            assert_eq!(normal.debug_dump(), captured.debug_dump());
            assert_eq!(raster_hash(normal)?, raster_hash(captured)?);
        }
    }
    Ok(())
}

#[test]
#[ignore = "run in a fresh process for each fixture and capture setting"]
fn print_capture_working_set_probe() -> Result<(), Box<dyn std::error::Error>> {
    let case = std::env::var("EXPRIM_PRINT_MEASURE_CASE")?;
    let capture = std::env::var("EXPRIM_PRINT_MEASURE_CAPTURE")? == "on";
    let document = match case.as_str() {
        "dense" => color_fixture(
            "<< >>",
            "0.2 0.4 0.6 rg 0 0 10 10 re f\n".repeat(10_000).as_bytes(),
        )?,
        "text" | "image" => {
            let key = if case == "text" {
                "EXPRIM_PRINT_TEXT_FIXTURE"
            } else {
                "EXPRIM_PRINT_IMAGE_FIXTURE"
            };
            let path = std::env::var_os(key).ok_or("missing measurement fixture")?;
            DocumentSnapshot::open(
                Arc::new(crate::source::FileReadAtSource::open(path)?),
                DocumentLimits::default(),
            )?
        }
        _ => return Err("unknown measurement fixture".into()),
    };
    let page = PageIndex(0);
    let compiler = PageCompiler::new();
    let limits = PrintRetentionLimits::default();
    let mut times = Vec::new();
    let mut table_bytes = 0;
    for iteration in 0..9 {
        let mut ctx = ParseContext::new();
        let start = std::time::Instant::now();
        let (semantic, report) = if capture {
            let metadata = crate::print_ir::inspect_page_print_metadata(&document, page, &mut ctx)?;
            let (semantic, recorder) =
                compiler.compile_print_sidecar(&document, page, &mut ctx, limits.clone())?;
            (
                semantic,
                Some(recorder.finish(&document, &mut ctx, metadata)?),
            )
        } else {
            (compiler.compile_semantic(&document, page, &mut ctx)?, None)
        };
        if iteration > 1 {
            times.push(start.elapsed());
        }
        table_bytes = report
            .as_ref()
            .map_or(0, crate::print_ir::RetainedPagePrint::retained_table_bytes);
        if iteration == 8 {
            std::thread::sleep(std::time::Duration::from_millis(125));
            std::hint::black_box((&semantic, &report));
        }
    }
    times.sort_unstable();
    let median = times[times.len() / 2].as_secs_f64() * 1000.0;
    println!(
        "MEASURE {case} capture={capture} median_ms={median:.3} report_table_bytes={table_bytes}"
    );
    Ok(())
}

#[test]
fn print_capture_retains_patterns_in_separate_cells_with_shared_limits()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources 5 0 R /Contents 4 0 R >>",
    );
    pdf.add_stream(
        4,
        "",
        b"/Pattern cs /Tile scn 0 0 40 40 re f /Gradient scn 40 40 40 40 re f",
    );
    pdf.add_object(5, "<< /Pattern << /Tile 6 0 R /Gradient 7 0 R >> >>");
    pdf.add_stream(6, "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources << /ExtGState << /Local 9 0 R >> /XObject << /Nested 10 0 R >> >>",
        b"q /Local gs 0 1 1 0 k 0 0 5 5 re f /Nested Do Q");
    pdf.add_object(
        7,
        "<< /Type /Pattern /PatternType 2 /Shading 8 0 R /ExtGState 9 0 R >>",
    );
    pdf.add_object(8, "<< /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [0 0 100 50] /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [1 0 0 0] /N 1 >> >>");
    pdf.add_object(9, "<< /Type /ExtGState /OP true /OPM 1 >>");
    pdf.add_stream(10, "/Type /XObject /Subtype /Form /BBox [0 0 4 4] /Group << /S /Transparency /CS /DeviceCMYK /I true >>",
        b"0 0 0 1 k 0 0 4 4 re f");
    pdf.finish_classic_xref("/Root 1 0 R");
    let document = DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(pdf.into_bytes())),
        DocumentLimits::default(),
    )?;
    let page = PageIndex(0);
    let limits = PrintRetentionLimits::default();
    let compiler = PageCompiler::new();
    let normal = compiler.compile_semantic(&document, page, &mut ParseContext::new())?;
    let (captured, recorder) = compiler.compile_print_sidecar(
        &document,
        page,
        &mut ParseContext::new(),
        limits.clone(),
    )?;
    assert_eq!(normal, captured);
    assert_eq!(
        raster_hash(super::lower::lower(&normal))?,
        raster_hash(super::lower::lower(&captured))?
    );
    let metadata =
        crate::print_ir::inspect_page_print_metadata(&document, page, &mut ParseContext::new())?;
    let report = recorder.finish(&document, &mut ParseContext::new(), metadata)?;
    let draws = report.draws();
    assert_eq!(draws.len(), 2);
    let pattern = |draw: &crate::print_ir::PrintDraw| {
        draw.fill
            .and_then(|id| report.paint(id))
            .and_then(|paint| paint.pattern_id)
            .and_then(|id| report.pattern(id))
    };

    let tiling = pattern(&draws[0]).ok_or("tiling resource missing")?;
    assert_eq!(tiling.object, Some(ObjectId::new(6, 0)));
    let crate::print_ir::PrintPatternKind::Tiling {
        draws: cell, step, ..
    } = &tiling.kind
    else {
        return Err("pattern is not a tiling cell".into());
    };
    assert_eq!(*step, [10.0, 10.0]);
    assert_eq!(cell.len(), 2);
    let cell_semantic = &captured
        .tilings
        .first()
        .ok_or("missing semantic tiling")?
        .cell;
    let cell_fills: Vec<_> = cell_semantic
        .ops
        .iter()
        .enumerate()
        .filter_map(|(index, op)| {
            matches!(op, crate::content::SemanticOp::Fill { .. }).then_some(index)
        })
        .collect();
    assert_eq!(cell_fills.len(), 2);
    for (draw, index) in cell.iter().zip(cell_fills) {
        assert_eq!(draw.operation().page_index(), None);
        assert_eq!(draw.operation().pattern_index(), Some(index));
    }
    assert_eq!(
        cell[0].origin,
        crate::page_ir::PaintOrigin::TilingPatternCell
    );
    assert_eq!(cell[0].stream_object, Some(ObjectId::new(6, 0)));
    assert_eq!(cell[1].stream_object, Some(ObjectId::new(10, 0)));
    let cell_state = report.state(cell[0].state).ok_or("cell state missing")?;
    let page_state = report.state(draws[0].state).ok_or("page state missing")?;
    assert!(cell_state.fill_overprint);
    assert!(!page_state.fill_overprint);
    let nested = report
        .state(cell[1].state)
        .and_then(|state| state.group)
        .and_then(|id| report.group(id))
        .ok_or("cell form group missing")?;
    assert!(nested.isolated);

    let gradient = pattern(&draws[1]).ok_or("shading pattern missing")?;
    let crate::print_ir::PrintPatternKind::Shading {
        object,
        color_space,
        graphics_state,
        ..
    } = &gradient.kind
    else {
        return Err("pattern is not a shading".into());
    };
    assert_eq!(*object, Some(ObjectId::new(8, 0)));
    assert_eq!(
        graphics_state.as_ref().and_then(PdfObject::as_reference),
        Some(ObjectId::new(9, 0))
    );
    let shading_space = color_space
        .and_then(|id| report.color_space(id))
        .ok_or("shading colour missing")?;
    assert_eq!(shading_space.declared.family.as_ref(), b"DeviceCMYK");

    let limits = PrintRetentionLimits {
        max_draws: 3,
        ..limits
    };
    let result = inspect_page_print(&document, page, &mut ParseContext::new(), &limits);
    assert!(matches!(
        result,
        Err(PrintInspectionError::Limit("draw operations"))
    ));
    Ok(())
}

#[test]
fn print_capture_preserves_inline_indexed_image_metadata() -> Result<(), PrintInspectionError> {
    let document = color_fixture(
        "<< >>",
        b"q 20 0 0 10 3 5 cm BI /W 1 /H 1 /BPC 8 /CS [/I /RGB 1 <ffffff006699>] /Intent /Saturation /I true ID \x01 EI Q",
    )?;
    let report = inspect_page_print(
        &document,
        PageIndex(0),
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
    )?;
    assert_eq!(report.draws().len(), 1);
    let image = report.draws()[0]
        .image
        .and_then(|id| report.image(id))
        .ok_or(PrintInspectionError::Invalid("inline image"))?;
    let space = image
        .color_space
        .and_then(|id| report.color_space(id))
        .ok_or(PrintInspectionError::Invalid("inline image space"))?;
    assert_eq!(image.object, None);
    assert!(image.interpolate);
    assert_eq!(image.intent, Some(PdfRenderingIntent::Saturation));
    assert_eq!(image.original_samples.as_deref(), Some([1u8].as_slice()));
    assert_eq!(space.declared.family.as_ref(), b"Indexed");
    let alternative = space
        .declared
        .alternate(&document, &mut ParseContext::new())?
        .ok_or(PrintInspectionError::Invalid(
            "inline image base colour space",
        ))?;
    assert_eq!(alternative.family.as_ref(), b"DeviceRGB");
    Ok(())
}

#[test]
#[ignore = "set EXPRIM_PRINT_TEXT_FIXTURE and EXPRIM_PRINT_IMAGE_FIXTURE to representative public PDF files"]
fn print_capture_compares_real_document_samples() -> Result<(), Box<dyn std::error::Error>> {
    for (label, key) in [
        ("text", "EXPRIM_PRINT_TEXT_FIXTURE"),
        ("image", "EXPRIM_PRINT_IMAGE_FIXTURE"),
    ] {
        let path = std::env::var_os(key).ok_or("missing PDF fixture environment variable")?;
        let source = Arc::new(OwnedBytesSource::new(std::fs::read(path)?));
        let document = DocumentSnapshot::open(source, DocumentLimits::default())?;
        let compiler = PageCompiler::new();
        let limits = PrintRetentionLimits::default();
        for index in 0..document.page_count().min(3) {
            let page = PageIndex(index);
            let start = std::time::Instant::now();
            let normal = compiler.compile_semantic(&document, page, &mut ParseContext::new())?;
            let normal_time = start.elapsed();

            let mut context = ParseContext::new();
            let start = std::time::Instant::now();
            let metadata =
                crate::print_ir::inspect_page_print_metadata(&document, page, &mut context)?;
            let (captured, recorder) =
                compiler.compile_print_sidecar(&document, page, &mut context, limits.clone())?;
            let report = recorder.finish(&document, &mut context, metadata)?;
            let capture_time = start.elapsed();

            assert_eq!(normal, captured);
            let normal = super::lower::lower(&normal);
            let captured = super::lower::lower(&captured);
            assert_eq!(normal.debug_dump(), captured.debug_dump());
            assert_eq!(raster_hash(normal)?, raster_hash(captured)?);
            println!(
                "{label} page {index}: {} draws, {} table bytes, compile {:.2} ms, inspect {:.2} ms",
                report.draws().len(),
                report.retained_table_bytes(),
                normal_time.as_secs_f64() * 1000.0,
                capture_time.as_secs_f64() * 1000.0,
            );
        }
    }
    Ok(())
}

fn raster_hash(page: CompiledPage) -> Result<u64, crate::render_api::RenderError> {
    let crop = page.bounds.crop;
    let scale = 256.0 / crop.width().max(crop.height()).max(1.0);
    let matrix = Matrix {
        a: scale,
        b: 0.0,
        c: 0.0,
        d: -scale,
        e: -crop.x0 * scale,
        f: crop.y1 * scale,
    };
    let (host, _) = CpuBackend::default().render_to_host(&RenderRequest {
        page: Arc::new(page),
        transform: PageTransform { matrix },
        crop: None,
        output_size: DeviceSize {
            width: 256,
            height: 256,
        },
        output_format: OutputFormat::Rgba8PremultipliedSrgb,
        background: Background::White,
        annotations: AnnotationMode::None,
        color_policy: RenderColorPolicy::Original,
        quality: RenderQuality::Normal,
        limits: RenderLimits::default(),
        residency: OutputResidency::HostRequired,
    })?;
    Ok(page_content_hash(&host))
}

fn fixture() -> Result<DocumentSnapshot, crate::document::DocumentError> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(
        1,
        "<< /Type /Catalog /Pages 2 0 R /OutputIntents [9 0 R 10 0 R] >>",
    );
    pdf.add_object(
        2,
        "<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources 5 0 R /UserUnit 42 >>",
    );
    pdf.add_object(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 160 160] /UserUnit 2.5 /Group << /S /Transparency /CS /LabCS /I true >> /Contents [4 0 R 12 0 R] >>");
    pdf.add_stream(
        4,
        "",
        b"
        /Preserve gs
        /Spot cs .25 scn 0 0 12 12 re f
        q
          /FillOff gs /AbsoluteColorimetric ri
          0 0 0 1 k 10 10 12 12 re B
          /Form Do
        Q
        30 30 12 12 re f
    ",
    );
    pdf.add_object(
        5,
        "<< /ExtGState << /Preserve 6 0 R /FillOff 7 0 R >>
        /ColorSpace <<
            /LabCS [/Lab << /WhitePoint [.9642 1 .8249] >>]
            /Spot [/Separation /Brand /DeviceCMYK << /FunctionType 2
                /Domain [0 1] /C0 [0 0 0 0] /C1 [.8 .2 0 0] /N 1 >>]
            /DefaultCMYK [/ICCBased 11 0 R]
            /ImageCS [/CalRGB << /WhitePoint [.9642 1 .8249] >>]
        >>
        /XObject << /Form 8 0 R /Im 13 0 R >>
    >>",
    );
    pdf.add_object(6, "<< /Type /ExtGState /OP true /OPM 1 /RI /Perceptual >>");
    pdf.add_object(7, "<< /Type /ExtGState /op false >>");
    pdf.add_stream(
        8,
        "/Type /XObject /Subtype /Form /BBox [0 0 20 20]
        /Resources << /ColorSpace << /DefaultRGB [/CalRGB << /WhitePoint [.9642 1 .8249] >>] >> >>
        /Group << /S /Transparency /CS /DeviceGray /K true >>",
        b"/RelativeColorimetric ri 1 0 0 rg 0 0 12 12 re f",
    );
    pdf.add_object(9, "<< /Type /OutputIntent /S /GTS_PDFX /OutputConditionIdentifier (Press A) /DestOutputProfile 11 0 R >>");
    pdf.add_object(10, "<< /Type /OutputIntent /S /GTS_PDFA1 /OutputConditionIdentifier <FEFF0042> /DestOutputProfile 11 0 R >>");
    pdf.add_stream(11, "/N 4", b"profile bytes");
    pdf.add_stream(
        12,
        "",
        b"q 0 72 -72 0 120 10 cm /Im Do Q 1 0 0 rg 80 80 10 10 re f",
    );
    pdf.add_stream(13, "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /ImageCS /Intent /Saturation", &[255, 0, 0]);
    pdf.finish_classic_xref("/Root 1 0 R");
    DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(pdf.into_bytes())),
        DocumentLimits::default(),
    )
}

#[test]
fn print_document_retains_output_intents_and_enforces_budgets() -> Result<(), PrintInspectionError>
{
    let document = fixture()?;
    let metadata = inspect_document_print(
        &document,
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
    )?;
    let intents = metadata.output_intents();
    assert_eq!(metadata.catalog, ObjectId::new(1, 0));
    assert_eq!(intents.len(), 2);
    assert_eq!(intents[0].subtype.as_deref(), Some(b"GTS_PDFX".as_slice()));
    assert_eq!(intents[0].object, Some(ObjectId::new(9, 0)));
    assert_eq!(intents[1].output_condition_identifier.as_deref(), Some("B"));
    assert_eq!(intents[0].profile, intents[1].profile);
    assert_eq!(metadata.profiles().len(), 1);
    assert_eq!(&*metadata.profiles()[0].bytes, b"profile bytes");
    assert_eq!(
        metadata.profiles()[0].sha256,
        crate::security::sha256(b"profile bytes")
    );
    let limits = PrintRetentionLimits {
        max_icc_bytes: 3,
        ..PrintRetentionLimits::default()
    };
    assert!(matches!(
        inspect_document_print(&document, &mut ParseContext::new(), &limits),
        Err(PrintInspectionError::Document(
            crate::document::DocumentError::LimitExceeded(_)
        ))
    ));
    Ok(())
}

fn color_fixture(
    resources: &str,
    contents: &[u8],
) -> Result<DocumentSnapshot, crate::document::DocumentError> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 /UserUnit 42 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 160 160] /Resources 5 0 R /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", contents);
    pdf.add_object(5, resources);
    pdf.finish_classic_xref("/Root 1 0 R");
    DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(pdf.into_bytes())),
        DocumentLimits::default(),
    )
}

#[test]
fn print_capture_retains_calibrated_indexed_and_multichannel_values()
-> Result<(), PrintInspectionError> {
    let fixture = color_fixture(
        "<< /ColorSpace <<
            /Wide [/DeviceN [/Cyan /Magenta /Yellow /Black /Brand] /DeviceCMYK
                   << /FunctionType 2 /Domain [0 1] /C1 [1 0 0 0] /N 1 >>
                   << /Subtype /NChannel >>]
            /Pal [/Indexed /DeviceRGB 1 <ffffff336699>]
            /CIE [/Lab << /WhitePoint [.9642 1 .8249] /Range [-80 80 -100 100] >>]
            /GrayCal [/CalGray << /WhitePoint [.9642 1 .8249] /Gamma 2.2 >>]
        >> /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >>",
        b"/Wide cs .1 .2 .3 .4 .5 scn 0 0 12 12 re f
          /Pal cs 1 sc 15 15 12 12 re f
          /CIE cs 50 -20 32 scn 30 30 12 12 re f
          /GrayCal cs .6 scn BT /F1 10 Tf 48 48 Td (print) Tj ET",
    )?;
    let mut context = ParseContext::new();
    let report = inspect_page_print(
        &fixture,
        PageIndex(0),
        &mut context,
        &PrintRetentionLimits::default(),
    )?;
    assert_eq!(report.metadata.user_unit, 1.0);
    let mut spaces = Vec::new();
    for (draw, (family, values)) in report.draws().iter().zip([
        (
            b"DeviceN".as_slice(),
            [0.1f32, 0.2, 0.3, 0.4, 0.5].as_slice(),
        ),
        (b"Indexed".as_slice(), [1.0].as_slice()),
        (b"Lab".as_slice(), [50.0, -20.0, 32.0].as_slice()),
        (b"CalGray".as_slice(), [0.6].as_slice()),
    ]) {
        let paint = draw
            .fill
            .and_then(|id| report.paint(id))
            .ok_or(PrintInspectionError::Invalid("paint"))?;
        assert_eq!(paint.components.as_ref(), values);
        let owned = report
            .color_space(paint.space)
            .ok_or(PrintInspectionError::Invalid("colour space"))?;
        assert_eq!(owned.declared.family.as_ref(), family);
        spaces.push(owned);
    }
    assert_eq!(spaces.len(), 4);
    assert_eq!(report.draws()[3].kind, PrintDrawKind::Text);
    assert_eq!(report.draws()[3].font_size, Some(10.0));
    let colors = spaces[0]
        .declared
        .spot_colorants(&fixture, &mut context)?
        .ok_or(PrintInspectionError::Invalid("colourants"))?;
    assert_eq!(colors.len(), 5);
    assert_eq!(colors[4].as_ref(), b"Brand");
    let base = spaces[1]
        .declared
        .alternate(&fixture, &mut context)?
        .ok_or(PrintInspectionError::Invalid("base colour space"))?;
    assert_eq!(base.family.as_ref(), b"DeviceRGB");
    Ok(())
}

#[test]
fn print_capture_rejects_circular_alternates_and_invalid_device_n()
-> Result<(), PrintInspectionError> {
    for (space, expected) in [
        (
            "[/Separation /Brand /Paint << /FunctionType 2 /Domain [0 1] /N 1 >>]",
            "alternate colour space depth",
        ),
        (
            "[/DeviceN [] /DeviceCMYK << /FunctionType 2 /Domain [0 1] /N 1 >>]",
            "spot colourants",
        ),
    ] {
        let fixture = color_fixture(
            &format!("<< /ColorSpace << /Paint {space} >> >>"),
            b"/Paint cs .5 scn 0 0 12 12 re f",
        )?;
        let normal = PageCompiler::new().compile_semantic(
            &fixture,
            PageIndex(0),
            &mut ParseContext::new(),
        )?;
        let result = inspect_page_print(
            &fixture,
            PageIndex(0),
            &mut ParseContext::new(),
            &PrintRetentionLimits::default(),
        );
        assert!(
            matches!(result, Err(PrintInspectionError::Invalid(key) | PrintInspectionError::Limit(key)) if key == expected)
        );
        assert!(!normal.ops.is_empty());
    }
    Ok(())
}

#[test]
fn print_capture_bounds_dense_page_storage() -> Result<(), PrintInspectionError> {
    let count = 10_000;
    let content = "0.2 0.4 0.6 rg 0 0 10 10 re f\n".repeat(count);
    let fixture = color_fixture("<< >>", content.as_bytes())?;
    let report = inspect_page_print(
        &fixture,
        PageIndex(0),
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
    )?;
    let draws = report.draws();
    assert_eq!(draws.len(), count);
    assert!(
        draws
            .iter()
            .all(|d| d.state == draws[0].state && d.fill == draws[0].fill)
    );
    let bytes = report.retained_table_bytes();
    assert!(bytes <= count * 128);
    println!("retained report tables: {bytes} bytes for {count} draws");
    Ok(())
}

#[test]
fn print_capture_retains_scoped_colour_and_graphics_state() -> Result<(), PrintInspectionError> {
    let document = fixture()?;
    let report = inspect_page_print(
        &document,
        PageIndex(0),
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
    )?;
    assert_eq!(report.metadata.user_unit, 2.5);
    let page_group = report
        .metadata
        .group
        .as_ref()
        .ok_or(PrintInspectionError::Invalid("page group"))?;
    assert!(page_group.isolated);
    assert_eq!(
        page_group.color_space.as_ref().map(|cs| cs.family.as_ref()),
        Some(b"Lab".as_slice())
    );
    let draws = report.draws();
    assert_eq!(draws.len(), 6);
    let first = report
        .state(draws[0].state)
        .ok_or(PrintInspectionError::Invalid("state"))?;
    assert!(first.stroke_overprint && first.fill_overprint);
    assert_eq!(first.overprint_mode, 1);
    assert_eq!(first.rendering_intent, PdfRenderingIntent::Perceptual);
    assert_eq!(draws[0].stream_object, Some(ObjectId::new(4, 0)));
    let spot = draws[0]
        .fill
        .and_then(|id| report.paint(id))
        .ok_or(PrintInspectionError::Invalid("spot paint"))?;
    let space = report
        .color_space(spot.space)
        .ok_or(PrintInspectionError::Invalid("spot space"))?;
    assert_eq!(&*space.declared.family, b"Separation");
    assert_eq!(&*spot.components, &[0.25]);
    let PdfObject::Array(operands) = &*space.declared.definition else {
        return Err(PrintInspectionError::Invalid("Separation declaration"));
    };
    let ink = operands[1]
        .as_name()
        .ok_or(PrintInspectionError::Invalid("Separation name"))?;
    assert_eq!(&*document.names().resolve(ink), b"Brand");
    let tint = space
        .declared
        .tint_function(&document, &mut ParseContext::new())
        .ok_or(PrintInspectionError::Invalid("tint function"))?;
    assert_eq!(tint.eval_n(&[0.25]), vec![0.2, 0.05, 0.0, 0.0]);
    let second = report
        .state(draws[1].state)
        .ok_or(PrintInspectionError::Invalid("state"))?;
    assert!(second.stroke_overprint && !second.fill_overprint);
    assert_eq!(
        second.rendering_intent,
        PdfRenderingIntent::AbsoluteColorimetric
    );
    let black = draws[1]
        .fill
        .and_then(|id| report.paint(id))
        .ok_or(PrintInspectionError::Invalid("black paint"))?;
    assert_eq!(&*black.components, &[0.0, 0.0, 0.0, 1.0]);
    let cmyk = report
        .color_space(black.space)
        .ok_or(PrintInspectionError::Invalid("CMYK space"))?;
    assert_eq!(
        cmyk.device_default.as_ref().map(|cs| cs.family.as_ref()),
        Some(b"ICCBased".as_slice())
    );

    let form_state = report
        .state(draws[2].state)
        .ok_or(PrintInspectionError::Invalid("state"))?;
    let group = form_state
        .group
        .and_then(|id| report.group(id))
        .ok_or(PrintInspectionError::Invalid("form group"))?;
    assert!(group.knockout);
    assert_eq!(draws[2].stream_object, Some(ObjectId::new(8, 0)));
    assert_eq!(draws[0].state, draws[3].state);
    assert_eq!(draws[0].fill, draws[3].fill);

    let inside = draws[2]
        .fill
        .and_then(|id| report.paint(id))
        .and_then(|p| report.color_space(p.space))
        .ok_or(PrintInspectionError::Invalid("form RGB"))?;
    let outside = draws[5]
        .fill
        .and_then(|id| report.paint(id))
        .and_then(|p| report.color_space(p.space))
        .ok_or(PrintInspectionError::Invalid("page RGB"))?;
    assert!(inside.device_default.is_some());
    assert!(outside.device_default.is_none());
    Ok(())
}

#[test]
fn print_capture_retains_icc_and_image_placement() -> Result<(), PrintInspectionError> {
    let document = fixture()?;
    let report = inspect_page_print(
        &document,
        PageIndex(0),
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
    )?;
    let draws = report.draws();
    assert_eq!(draws[4].kind, PrintDrawKind::Image);
    assert_eq!(draws[4].stream_object, Some(ObjectId::new(12, 0)));
    assert!(draws[4].bounds.is_some());
    let profile = report
        .icc_profile(ObjectId::new(11, 0))
        .ok_or(PrintInspectionError::Invalid("page ICC profile"))?;
    assert_eq!(&*profile.bytes, b"profile bytes");
    let image = draws[4]
        .image
        .and_then(|id| report.image(id))
        .ok_or(PrintInspectionError::Invalid("image"))?;
    assert_eq!(image.object, Some(ObjectId::new(13, 0)));
    assert_eq!(image.intent, Some(PdfRenderingIntent::Saturation));
    assert_eq!(
        image.effective_ppi(report.metadata.user_unit),
        Some([0.4, 0.4])
    );
    let image_space = image
        .color_space
        .and_then(|id| report.color_space(id))
        .ok_or(PrintInspectionError::Invalid("image space"))?;
    assert_eq!(&*image_space.declared.family, b"CalRGB");

    Ok(())
}

#[test]
fn print_capture_preserves_compiled_page_and_rgba_hash() -> Result<(), Box<dyn std::error::Error>> {
    let document = fixture()?;
    let page = PageIndex(0);
    let compiler = PageCompiler::new();
    let normal = compiler.compile_semantic(&document, page, &mut ParseContext::new())?;
    let (captured, _) = compiler.compile_print_sidecar(
        &document,
        page,
        &mut ParseContext::new(),
        PrintRetentionLimits::default(),
    )?;
    assert_eq!(normal, captured);
    let normal = super::lower::lower(&normal);
    let captured = super::lower::lower(&captured);
    assert_eq!(normal.debug_dump(), captured.debug_dump());
    assert_eq!(raster_hash(normal)?, raster_hash(captured)?);

    let limits = PrintRetentionLimits {
        max_draws: 2,
        ..PrintRetentionLimits::default()
    };
    assert!(matches!(
        inspect_page_print(&document, page, &mut ParseContext::new(), &limits),
        Err(PrintInspectionError::Limit("draw operations"))
    ));
    Ok(())
}
