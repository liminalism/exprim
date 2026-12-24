#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)] // test code: panics are the assertion mechanism

//! `RenderSession::render_with_report`: content a render leaves out is
//! reported, and told apart from content a page never had.

use std::sync::Arc;

use exprim::test_support::builder::PdfBuilder;
use exprim::{RasterPlane, RasterProduct, RenderReport, RenderSession};

/// One 200 x 200 page drawing `content`, with XObjects `/X0`, `/X1`, ... from
/// `(dictionary entries, data)`.
fn page(content: &str, xobjects: &[(&str, &[u8])]) -> Arc<[u8]> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    let names: String = (0..xobjects.len())
        .map(|i| format!("/X{i} {} 0 R ", i + 5))
        .collect();
    pdf.add_object(
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
             /Resources << /XObject << {names}>> >> /Contents 4 0 R >>"
        ),
    );
    pdf.add_stream(4, "", content.as_bytes());
    for (number, (dict, data)) in (5u32..).zip(xobjects) {
        pdf.add_stream(number, dict, data);
    }
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes().into()
}

const JPEG_IMAGE: &str = "/Type /XObject /Subtype /Image /Width 8 /Height 8 \
     /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode";
const BROKEN_FORM: &str = "/Type /XObject /Subtype /Form /BBox [0 0 9 9] /Filter /FlateDecode";
const BLACK_SQUARE: &str = "0 g 10 10 50 50 re f\n";

/// A baseline JPEG header declaring 65000 x 65000 samples, and no data.
const HUGE_JPEG: &[u8] = &[
    0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0xFD, 0xE8, 0xFD, 0xE8, 0x01, 0x01, 0x11, 0x00, 0xFF,
    0xD9,
];

fn render(bytes: Arc<[u8]>, side: u32) -> (RasterPlane, RenderReport) {
    let session = RenderSession::open(bytes, None).expect("open");
    let compiled = session.compile(0).expect("compile");
    let product = RasterProduct::rgb8(side, side);
    let rendered = session
        .render_with_report(&compiled, &product, None)
        .expect("render");
    let plain = session.render(&compiled, &product).expect("render");
    assert!(rendered.plane == plain, "the report changed the pixels");
    (rendered.plane, rendered.report)
}

#[test]
fn a_page_drawn_in_full_reports_nothing() {
    let (_, report) = render(page(BLACK_SQUARE, &[]), 100);
    assert_eq!(report, RenderReport::default());
    assert!(!report.has_dropped_content());
    // Empty by design is not the same as blank by loss.
    let (_, report) = render(page("", &[]), 100);
    assert_eq!(report, RenderReport::default());
}

#[test]
fn a_page_whose_only_image_is_damaged_is_blank() {
    let (plane, report) = render(
        page(
            "q 200 0 0 200 0 0 cm /X0 Do Q",
            &[(JPEG_IMAGE, b"not a jpeg")],
        ),
        100,
    );
    let RasterPlane::Rgb8(surface) = plane else {
        panic!("RGB expected");
    };
    assert!(surface.as_bytes().iter().all(|&sample| sample == 255));
    assert_eq!((report.dropped_images, report.dropped_operations), (1, 0));
    assert!(report.blank);
    assert!(!report.limit_reached, "{report:?}");
    assert!(report.notes[0].contains("DctDecode"), "{report:?}");
}

#[test]
fn a_resource_limit_is_told_apart_from_damage() {
    let (_, report) = render(
        page("q 200 0 0 200 0 0 cm /X0 Do Q", &[(JPEG_IMAGE, HUGE_JPEG)]),
        100,
    );
    assert_eq!(report.dropped_images, 1);
    assert!(report.limit_reached, "{report:?}");
}

#[test]
fn an_undecodable_form_counts_as_an_operation_and_keeps_the_rest() {
    let content = format!("{BLACK_SQUARE}/X0 Do");
    let (_, report) = render(page(&content, &[(BROKEN_FORM, b"not deflate")]), 100);
    assert_eq!((report.dropped_images, report.dropped_operations), (0, 1));
    assert!(!report.blank, "the square was painted");
    assert!(!report.notes.is_empty());

    let (_, report) = render(page("/X0 Do", &[(BROKEN_FORM, b"not deflate")]), 100);
    assert!(report.blank);
}

/// An image whose stream filters fail never reaches a codec; the report still
/// names the cause.
#[test]
fn an_image_lost_in_its_stream_filters_is_reported() {
    let image = "/Type /XObject /Subtype /Image /Width 8 /Height 8 \
         /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode";
    let content = "q 200 0 0 200 0 0 cm /X0 Do Q";
    let (_, report) = render(page(content, &[(image, b"not deflate")]), 100);
    assert_eq!(report.dropped_images, 1);
    assert!(report.blank);
    let cause = "image stream filters failed";
    assert!(report.notes.iter().any(|n| n.contains(cause)), "{report:?}");
}

/// A large page renders in strips, and every strip meets the draws that cross
/// it. Each lost draw counts once, wherever it sits.
#[test]
fn lost_images_count_once_across_strips() {
    let content = "q 200 0 0 200 0 0 cm /X0 Do Q\n\
         q 20 0 0 20 10 170 cm /X1 Do Q\n\
         q 20 0 0 20 10 10 cm /X2 Do Q\n";
    let images: [(&str, &[u8]); 3] = [
        (JPEG_IMAGE, b"broken over the page"),
        (JPEG_IMAGE, b"broken at the top"),
        (JPEG_IMAGE, b"broken at the bottom"),
    ];
    for side in [100, 6000] {
        let (_, report) = render(page(content, &images), side);
        assert_eq!(report.dropped_images, 3, "at {side}: {report:?}");
        assert!(!report.notes.is_empty(), "at {side}: {report:?}");
    }
}

/// The report comes from the compiled page, which the session caches: a
/// second render says the same as the first.
#[test]
fn a_cached_page_still_reports_its_losses() {
    let bytes = page("/X0 Do", &[(BROKEN_FORM, b"not deflate")]);
    let session = RenderSession::open(bytes, None).expect("open");
    let product = RasterProduct::gray8(50, 50);
    let mut reports = Vec::new();
    for _ in 0..2 {
        let compiled = session.compile(0).expect("compile");
        let rendered = session.render_with_report(&compiled, &product, None);
        reports.push(rendered.expect("render").report);
    }
    assert_eq!(reports[0].dropped_operations, 1);
    assert_eq!(reports[0], reports[1]);
}

/// A repeated Form XObject is decompressed and charged against the decode
/// budget once per page, not once per invocation.
#[test]
fn repeated_form_xobject_is_decompressed_and_charged_once_per_page() {
    use exprim::content::PageCompiler;
    use exprim::document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext};
    use exprim::source::OwnedBytesSource;

    // A 32 KiB uncompressed form stream (padding comment + one square).
    let mut form_body = vec![b'%'; 32 * 1024];
    form_body.extend_from_slice(b"\n0 g 1 1 2 2 re f\n");
    let draws = 40usize;
    let content: String = (0..draws).map(|_| "/X0 Do\n").collect();
    let pdf = page(
        &content,
        &[("/Type /XObject /Subtype /Form /BBox [0 0 10 10]", &form_body)],
    );

    // Budget comfortably fits one decode of the form (32 KiB) plus the page
    // stream, but is far below 40 × 32 KiB = 1.28 MiB.
    let mut limits = DocumentLimits::default();
    limits.max_decoded_bytes_per_context = 128 * 1024;
    let snapshot =
        DocumentSnapshot::open(Arc::new(OwnedBytesSource::new(pdf)), limits).expect("open");
    let mut ctx = ParseContext::new();
    let semantic = PageCompiler::new()
        .compile_semantic(&snapshot, PageIndex(0), &mut ctx)
        .expect("compile");

    assert_eq!(
        semantic.drops.operations, 0,
        "no form draw should be dropped: {:?}",
        semantic.drops
    );
    assert!(
        ctx.decoded_bytes_used < 64 * 1024,
        "form should be charged once, got {} bytes",
        ctx.decoded_bytes_used
    );
    let fill_count = semantic
        .ops
        .iter()
        .filter(|op| matches!(op, exprim::content::SemanticOp::Fill { .. }))
        .count();
    assert_eq!(fill_count, draws);
}

#[test]
fn unresolved_pattern_and_shading_report_blank() {
    let (_, report) = render(
        page("/Pattern cs /MissingPat scn 10 10 80 80 re f", &[]),
        100,
    );
    assert_eq!(report.dropped_operations, 1, "{report:?}");
    assert!(report.blank, "{report:?}");

    let (_, report) = render(page("/MissingSh sh", &[]), 100);
    assert_eq!(report.dropped_operations, 1, "{report:?}");
    assert!(report.blank, "{report:?}");
}

#[test]
fn missing_or_null_xobject_reports_blank() {
    let (_, report) = render(page("q 100 0 0 100 0 0 cm /MissingXObj Do Q", &[]), 100);
    assert_eq!(report.dropped_operations, 1, "{report:?}");
    assert!(report.blank, "{report:?}");

    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
         /Resources << /XObject << /Im0 99 0 R >> >> /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", b"q 100 0 0 100 0 0 cm /Im0 Do Q");
    pdf.finish_classic_xref("/Root 1 0 R");
    let (_, report) = render(pdf.into_bytes().into(), 100);
    assert_eq!(report.dropped_operations, 1, "{report:?}");
    assert!(report.blank, "{report:?}");
}

#[test]
fn truncated_flate_content_stream_reports_blank() {
    use std::io::Write;
    // Compress a non-drawing prefix followed by a real fill, then truncate mid-stream
    // so only the state setup ops salvage while the fill is lost.
    let mut plain = b"q 1 0 0 1 0 0 cm ".repeat(24);
    plain.extend_from_slice(b"0 g 10 10 80 80 re f Q\n");
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(&plain).unwrap();
    let full = enc.finish().unwrap();
    let truncated = &full[..full.len() - 8];

    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "/Filter /FlateDecode", truncated);
    pdf.finish_classic_xref("/Root 1 0 R");
    let (_, report) = render(pdf.into_bytes().into(), 100);
    assert!(report.dropped_operations >= 1, "{report:?}");
    assert!(report.blank, "{report:?}");
}

#[test]
fn dangling_contents_and_placeholder_page_report_blank() {
    // Dangling /Contents reference (resolves to Null).
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 99 0 R >>",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    let (_, report) = render(pdf.into_bytes().into(), 100);
    assert_eq!(report.dropped_operations, 1, "{report:?}");
    assert!(report.blank, "{report:?}");

    // Page-tree kid pointing at a stream (not a dictionary) synthesizes a blank placeholder.
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_stream(3, "", b"not a page dict");
    pdf.finish_classic_xref("/Root 1 0 R");
    let (_, report) = render(pdf.into_bytes().into(), 100);
    assert!(report.dropped_operations >= 1, "{report:?}");
    assert!(report.blank, "{report:?}");
}
