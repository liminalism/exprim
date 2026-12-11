//! Integration test proving external callers consume ONE coherent `exprim`
//! crate with `--features full` across core rendering, CIE/ICC/CMM, gamut/ink,
//! CGATS measurement, prepress inventory/preflight, soft proofing, native
//! plates, and plate separation orchestration.

use std::num::NonZeroU32;
use std::sync::Arc;

use exprim::cie::{D65, IccD50, Lab, metrics::delta_e_2000};
use exprim::cmm::{Intent, Options, builtin, production_backend};
use exprim::icc::{Limits, Profile};
use exprim::ink::{InkLimit, InkTable};
use exprim::measure;
use exprim::plates::{PlateLayout, PlateStrip, PlateViewMode, render_plate_without_press};
use exprim::prepress::{
    Cancellation, DocumentRef, InspectLimits, PreflightRequest, PrintDocument, preflight,
};
use exprim::proof::{ProofFormat, ProofMode, f16};
use exprim::separation::{Backend, BackendChoice, SeparationRequest, separate};
use exprim::{ExportOptions, RenderSession};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn minimal_cmyk_pdf() -> Vec<u8> {
    let content = "1 0 0 0 k 10 10 40 40 re f\nBT /F1 12 Tf 10 60 Td (Exprim) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!(
            "<< /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", index + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn unified_exprim_facade_spans_core_color_ink_measure_prepress_proof_plates_and_separation()
-> TestResult {
    let pdf_bytes: Arc<[u8]> = minimal_cmyk_pdf().into();

    // 1. Core reader + renderer facade (`exprim::*`)
    let session = RenderSession::open(Arc::clone(&pdf_bytes), None)?;
    assert_eq!(session.page_count(), 1);
    let text = exprim::page_text(&session, 0)?;
    assert!(text.contains("Exprim"));
    let png = session.export_page(0, &ExportOptions::png(72.0))?;
    assert!(png.starts_with(b"\x89PNG"));

    // 2. Colorimetry, ICC parsing, and pure-Rust native CMM (`exprim::{cie, icc, cmm}`)
    let a = Lab::<D65>::new(50.0, 20.0, -10.0)?;
    let b = Lab::<D65>::new(52.0, 20.0, -10.0)?;
    let de = delta_e_2000(a, b, [1.0; 3])?;
    assert!(de > 1.0 && de < 3.0, "unexpected deltaE00: {de}");

    let srgb_bytes = builtin("srgb")?;
    let p3_bytes = builtin("p3")?;
    let srgb = Profile::parse(&srgb_bytes, &Limits::default())?;
    let p3 = Profile::parse(&p3_bytes, &Limits::default())?;
    let xform = production_backend().compile(
        &srgb,
        &p3,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        },
    )?;
    let mut dst = [0u16; 3];
    xform.apply(&[65_535, 0, 0], &mut dst)?;
    assert!(dst[0] > 50_000, "sRGB red should stay red in P3: {dst:?}");

    // 3. Ink optimization (`exprim::ink`)
    let limit = InkLimit::new(131_070)?;
    let table = InkTable::build(limit, 3, |cmyk| {
        Lab::<IccD50>::new(100.0 * f64::from(cmyk[0]) / 65_535.0, 0.0, 0.0)
            .map_err(|_| exprim::ink::InkError::Readback)
    })?;
    let limited = table.evaluate([65_535, 65_535, 65_535, 0]);
    let sum: u32 = limited.into_iter().map(u32::from).sum();
    assert!(sum <= 131_070, "TAC exceeded limit: {limited:?}");

    // 4. CGATS measurement parser (`exprim::measure`)
    let cgats = "CGATS.17\nNUMBER_OF_FIELDS 4\nBEGIN_DATA_FORMAT\nSAMPLE_ID LAB_L LAB_A LAB_B\nEND_DATA_FORMAT\nNUMBER_OF_SETS 1\nBEGIN_DATA\nA1 50.0 0.0 0.0\nEND_DATA\n";
    let parsed = measure::parse(cgats)?;
    assert_eq!(parsed.patches.len(), 1);

    // 5. Prepress inventory, preflight, DocumentRef & shared ownership (`exprim::prepress`)
    let envelope = preflight(&PreflightRequest::new(&pdf_bytes))?;
    assert_eq!(envelope.report.findings.len(), 1); // unembedded Type1 Helvetica

    let doc = Arc::new(PrintDocument::open(
        Arc::clone(&pdf_bytes),
        InspectLimits::default(),
    )?);
    let doc_ref = DocumentRef::shared(Arc::clone(&doc));
    assert_eq!(doc_ref.page_count(), 1);
    let inspect_env = doc.inspect()?;
    assert_eq!(inspect_env.report.page_count, 1);

    // 6. Proof types & f16 conversion (`exprim::proof`)
    assert_eq!(ProofFormat::RgbF16.bytes_per_pixel(), 6);
    let half_one = f16::u16_norm_to_f16_bits(65_535);
    assert!((f16::f16_bits_to_f32(half_one) - 1.0).abs() < 1e-4);
    assert_eq!(ProofMode::Paper, ProofMode::Paper);

    // 7. Native plates & plate-proof surface (`exprim::plates`)
    let layout = PlateLayout::new(Vec::new())?;
    let strip = PlateStrip::new(layout, 4, 4, 1024)?;
    assert_eq!(strip.width(), 4);

    let page1 = NonZeroU32::new(1).ok_or("page 1")?;
    let dpi72 = NonZeroU32::new(72).ok_or("dpi 72")?;
    // Vector-only PDF (no unembedded font draw) for native separation & PlateSet
    let rect_pdf: Arc<[u8]> = {
        let mut pdf = exprim::test_support::builder::PdfBuilder::new();
        pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
        pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        pdf.add_object(
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 40] /Contents 4 0 R >>",
        );
        pdf.add_stream(4, "", b"1 0 0 0 k 4 4 32 32 re f");
        pdf.finish_classic_xref("/Root 1 0 R");
        pdf.into_bytes().into()
    };
    let rect_doc = Arc::new(PrintDocument::open(
        Arc::clone(&rect_pdf),
        InspectLimits::default(),
    )?);
    let prepared = PrintDocument::prepare_plates_shared(Arc::clone(&rect_doc), page1, dpi72)?;
    assert_eq!(prepared.plate_count(), 4);
    let plate_set = exprim::plates::PlateSet::from_prepared_plates(
        &rect_doc,
        &prepared,
        exprim::plates::MAX_PLATE_PROOF_PIXELS,
        &Cancellation::default(),
    )?;
    let tac_preview = render_plate_without_press(
        &plate_set,
        PlateViewMode::SinglePlate { index: 0 },
        &Cancellation::default(),
    )?;
    assert_eq!(tac_preview.width, 40);
    assert_eq!(tac_preview.height, 40);

    // 8. Plate separation orchestration (`exprim::separation`)
    let dir = tempfile::tempdir()?;
    let input_path = dir.path().join("rect.pdf");
    std::fs::write(&input_path, &rect_pdf)?;
    let out_dir = dir.path().join("sep-out");
    let outcome = separate(&SeparationRequest::new(
        &input_path,
        &out_dir,
        1,
        72,
        BackendChoice::NativeOnly,
    ))?;
    assert_eq!(outcome.backend(), Backend::Native);
    assert_eq!(outcome.report().plates.len(), 4);
    assert!(out_dir.join("separations.json").is_file());

    Ok(())
}
