use std::sync::Arc;

use exprim_core::{
    document::{DocumentLimits, DocumentSnapshot},
    source::OwnedBytesSource,
    test_support::builder::PdfBuilder,
};
use exprim_prepress::{InspectLimits, ObjectRef, inspect_document};

#[test]
fn inventory_preserves_spot_and_image_provenance_and_serializes_deterministically()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(
        1,
        "<< /Type /Catalog /Pages 2 0 R /OutputIntents [8 0 R] >>",
    );
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 160 160] /TrimBox [10 10 150 150] /UserUnit 2 /Resources 5 0 R /Contents 4 0 R >>");
    pdf.add_stream(
        4,
        "",
        b"/Over gs /Spot cs .8 scn 20 30 10 12 re f q 72 0 0 72 0 0 cm /Image Do Q",
    );
    pdf.add_object(
        5,
        "<< /ExtGState << /Over 6 0 R >> /XObject << /Image 7 0 R >>
        /ColorSpace << /Spot [/Separation /Brand /DeviceCMYK
        << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [1 0 0 0] /N 1 >>] >> >>",
    );
    pdf.add_object(6, "<< /OP true /OPM 1 >>");
    pdf.add_stream(7, "/Type /XObject /Subtype /Image /Width 2 /Height 3 /BitsPerComponent 8 /ColorSpace /DeviceGray", &[0; 6]);
    pdf.add_object(8, "<< /Type /OutputIntent /S /GTS_PDFX /OutputConditionIdentifier (Proof) /DestOutputProfile 9 0 R >>");
    pdf.add_stream(9, "/N 4", b"non-ICC metadata fixture");
    pdf.finish_classic_xref("/Root 1 0 R");
    let document = DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(pdf.into_bytes())),
        DocumentLimits::default(),
    )?;
    let limits = InspectLimits::default();
    let one = inspect_document(&document, &limits)?;
    let two = inspect_document(&document, &limits)?;
    assert_eq!(serde_json::to_vec(&one)?, serde_json::to_vec(&two)?);
    assert_eq!(one.output_intents[0].subtype.as_deref(), Some("GTS_PDFX"));
    assert_eq!(one.embedded_icc_profiles.len(), 1);
    assert!(one.embedded_icc_profiles[0].parse_error.is_some());
    assert_eq!(one.spot_colorants[0].name, "Brand");
    assert!(
        one.spot_colorants[0]
            .alternate_spaces
            .contains("DeviceCMYK")
    );
    let page = &one.pages[0];
    assert_eq!(page.boxes.trim, [20.0, 20.0, 300.0, 300.0]);
    assert_eq!(page.overprint_ops, 2);
    assert_eq!(
        page.draws[0].object,
        Some(ObjectRef {
            number: 4,
            generation: 0
        })
    );
    assert_eq!(page.draws[0].bbox_pt, Some([40.0, 60.0, 60.0, 84.0]));
    assert_eq!(
        page.draws[1].resource,
        Some(ObjectRef {
            number: 7,
            generation: 0
        })
    );
    assert_eq!(page.draws[1].effective_ppi, Some([1.0, 1.5]));
    Ok(())
}
