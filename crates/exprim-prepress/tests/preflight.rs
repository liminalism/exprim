mod common;

use std::{error::Error, sync::Arc};

use exprim_core::{
    document::{DocumentLimits, DocumentSnapshot, ParseContext},
    object::{ObjectId, PdfObject},
    print_ir::{PrintRetentionLimits, inspect_document_print},
    source::OwnedBytesSource,
    test_support::builder::{PdfBuilder, encrypted_fixture},
};
use exprim_prepress::{
    FindingCode, InspectLimits, ObjectRef, PreflightProfile, Severity, SimulationTarget,
    inspect_with_simulation, preflight_document, preflight_with_simulation,
};

fn open(bytes: Vec<u8>) -> Result<DocumentSnapshot, Box<dyn Error>> {
    Ok(DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(bytes)),
        DocumentLimits::default(),
    )?)
}

fn profile(rules: &str) -> Result<PreflightProfile, exprim_prepress::ProfileError> {
    PreflightProfile::from_toml(&format!("schema_version = 1\nname = 'fixture'\n{rules}"))
}

fn fixture(catalog: &str, page: &str, content: &[u8]) -> PdfBuilder {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, &format!("<< /Type /Catalog /Pages 2 0 R {catalog} >>"));
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(3, &format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /UserUnit 2 /Resources 5 0 R /Contents 4 0 R {page} >>"));
    pdf.add_stream(4, "", content);
    pdf.add_object(5, "<< /Font << /F 6 0 R >> /ExtGState << /OverOne 7 0 R /OverZero 8 0 R >> /XObject << /Im 9 0 R >> /ColorSpace << /Brand [/Separation /BrandInk /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>] >> >>");
    pdf.add_object(6, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 97 /LastChar 97 /Widths [600] >>");
    pdf.add_object(7, "<< /OP true /op true /OPM 1 >>");
    pdf.add_object(8, "<< /OP true /op true /OPM 0 >>");
    pdf.add_stream(9, "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceRGB", &[255, 0, 0]);
    pdf
}

fn finish(mut pdf: PdfBuilder) -> Result<DocumentSnapshot, Box<dyn Error>> {
    pdf.finish_classic_xref("/Root 1 0 R");
    open(pdf.into_bytes())
}

fn verify_provenance(
    document: &DocumentSnapshot,
    report: &exprim_prepress::PreflightReport,
) -> Result<(), Box<dyn Error>> {
    let mut ctx = ParseContext::new();
    for finding in &report.findings {
        assert!(finding.page <= document.page_count());
        assert!(
            finding
                .bbox_pt
                .iter()
                .all(|coordinate| coordinate.is_finite())
        );
        for ObjectRef { number, generation } in [Some(finding.obj_ref), finding.resource_obj]
            .into_iter()
            .flatten()
        {
            let source_object =
                document
                    .objects()
                    .resolve(document, ObjectId { number, generation }, &mut ctx)?;
            assert!(!matches!(source_object.as_ref(), PdfObject::Null));
        }
    }
    Ok(())
}

#[test]
fn static_rule_fixtures_match_codes_objects_and_physical_bounds() -> Result<(), Box<dyn Error>> {
    use FindingCode::*;
    let shape = [20.0, 30.0, 40.0, 50.0];
    let tests = [
        (
            DocumentCondition,
            "[document]\nrequire_output_intent=true",
            "",
            "",
            "",
            0,
            1,
            [0.0; 4],
        ),
        (
            JavaScript,
            "[document]\nforbid_javascript=true",
            "/OpenAction << /S /JavaScript /JS (0) >>",
            "",
            "",
            0,
            1,
            [0.0; 4],
        ),
        (
            PageGeometry,
            "[geometry]\nrequire_trim_box=true",
            "",
            "",
            "",
            1,
            3,
            [0.0, 0.0, 240.0, 240.0],
        ),
        (
            PageGeometry,
            "[geometry]\nmin_bleed_pt=10",
            "",
            "/TrimBox [10 10 110 110] /BleedBox [6 6 114 114]",
            "",
            1,
            3,
            [20.0, 20.0, 220.0, 220.0],
        ),
        (
            ImageResolution,
            "[images]\nmin_color_gray_ppi=250",
            "",
            "",
            "q 36 0 0 36 10 15 cm /Im Do Q",
            1,
            4,
            [20.0, 30.0, 92.0, 102.0],
        ),
        (
            DisallowedRgb,
            "[color]\nforbid_device_rgb=true",
            "",
            "",
            "1 0 0 rg 10 15 10 10 re f",
            1,
            4,
            shape,
        ),
        (
            DisallowedSpot,
            "[color]\nallow_spot_colorants=false",
            "",
            "",
            "/Brand cs 1 scn 10 15 10 10 re f",
            1,
            4,
            shape,
        ),
        (
            Registration,
            "[ink_and_overprint]\nforbid_registration_color_on_content=true",
            "",
            "/TrimBox [1 1 119 119]",
            "1 1 1 1 k 10 15 10 10 re f",
            1,
            4,
            shape,
        ),
        (
            RichBlack,
            "[ink_and_overprint]\nmax_rich_black_thin_stroke_pt=0.75",
            "",
            "",
            ".1 w .5 0 0 1 K 10 15 10 10 re S",
            1,
            4,
            shape,
        ),
        (
            WhiteOverprint,
            "[ink_and_overprint]\nwarn_white_knockout_overprint=true",
            "",
            "",
            "/OverOne gs 0 0 0 0 k 10 15 10 10 re f",
            1,
            4,
            shape,
        ),
        (
            OverprintModeZero,
            "[ink_and_overprint]\nwarn_opm0_cmyk_overprint=true\nwarn_white_knockout_overprint=true",
            "",
            "",
            "/OverZero gs 0 0 0 0 k 10 15 10 10 re f",
            1,
            4,
            shape,
        ),
    ];
    let limits = InspectLimits::default();
    for (code, rules, catalog, page, content, page_number, object, bounds) in tests {
        let document = finish(fixture(catalog, page, content.as_bytes()))?;
        let profile = profile(rules)?;
        let report = preflight_document(&document, &profile, &limits)?;
        verify_provenance(&document, &report)?;
        assert_eq!(report.findings.len(), 1, "{code:?}: {:?}", report.findings);
        let item = &report.findings[0];
        assert_eq!(item.code, code);
        assert_eq!(item.page, page_number);
        assert_eq!(
            item.obj_ref,
            ObjectRef {
                number: object,
                generation: 0
            }
        );
        assert_eq!(item.bbox_pt, bounds, "{code:?}");
        let second = preflight_document(&document, &profile, &limits)?;
        assert_eq!(serde_json::to_vec(&report)?, serde_json::to_vec(&second)?);
    }
    Ok(())
}

#[test]
fn encrypted_document_and_unembedded_font_are_detected() -> Result<(), Box<dyn Error>> {
    let limits = InspectLimits::default();
    let encrypted = open(encrypted_fixture())?;
    let report = preflight_document(
        &encrypted,
        &profile("[document]\nforbid_encryption=true")?,
        &limits,
    )?;
    verify_provenance(&encrypted, &report)?;
    assert_eq!(report.findings.len(), 1);
    let condition = &report.findings[0];
    assert_eq!(condition.code, FindingCode::DocumentCondition);
    assert_eq!(condition.page, 0);
    assert_eq!(condition.obj_ref, encrypted.structure().trailer.root.into());
    assert_eq!(condition.bbox_pt, [0.0; 4]);
    let text = finish(fixture("", "", b"BT /F 5 Tf 10 15 Td (a) Tj ET"))?;
    let report = preflight_document(&text, &profile("[fonts]\nrequire_embedded=true")?, &limits)?;
    verify_provenance(&text, &report)?;
    assert_eq!(report.findings.len(), 1, "{:?}", report.findings);
    let font = &report.findings[0];
    assert_eq!(font.code, FindingCode::UnembeddedFont);
    assert_eq!(font.page, 1);
    assert_eq!(font.obj_ref.number, 4);
    assert_eq!(font.resource_obj.map(|r| r.number), Some(6));
    assert_eq!(font.bbox_pt, [20.0, 30.0, 26.0, 40.0]);
    assert!(!font.bbox_is_page_fallback);
    Ok(())
}

#[test]
fn press_shift_is_deduplicated_and_reports_vector_and_raster_provenance()
-> Result<(), Box<dyn Error>> {
    let rgb = exprim_color::cmm::builtin("srgb")?;
    let p3 = exprim_color::cmm::builtin("p3")?;
    let rgb_profile =
        exprim_color::icc::Profile::parse(&rgb, &exprim_color::icc::Limits::default())?;
    let mut pdf = fixture(
        "/OutputIntents [10 0 R]",
        "",
        b"/Wide cs 1 0 0 scn 10 15 10 10 re f 30 40 10 10 re f q 10 0 0 10 60 60 cm /Im Do Q",
    );
    pdf.add_object(
        5,
        "<< /XObject << /Im 9 0 R >> /ColorSpace << /Wide [/ICCBased 11 0 R] >> >>",
    );
    pdf.add_stream(9, "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace [/ICCBased 11 0 R]", &[255, 0, 0]);
    pdf.add_object(10, "<< /Type /OutputIntent /S /GTS_PDFX /OutputConditionIdentifier (sRGB) /DestOutputProfile 12 0 R >>");
    pdf.add_stream(11, "/N 3", &p3);
    pdf.add_stream(12, "/N 3", &rgb);
    let document = finish(pdf)?;
    let limits = InspectLimits::default();
    let settings = SimulationTarget {
        destination_profile: Some(&rgb_profile),
        compare_intents: true,
        ..Default::default()
    };
    let run = || inspect_with_simulation(&document, &settings, &limits);
    let inspection = run()?;
    assert_eq!(
        serde_json::to_vec(&inspection)?,
        serde_json::to_vec(&run()?)?
    );
    let reproduction = inspection.reproduction.ok_or("missing press prediction")?;
    assert_eq!(reproduction.unique_vector_colors_tested, 1);
    assert_eq!(reproduction.vector_shifts[0].first_seen.obj_ref.number, 4);
    assert_eq!(
        reproduction.vector_shifts[0].first_seen.bbox_pt,
        [20.0, 30.0, 40.0, 50.0]
    );
    assert!(reproduction.vector_shifts[0].delta_e00 > 1.0);
    assert!(!reproduction.vector_shifts[0].by_intent_delta_e00.is_empty());
    assert_eq!(reproduction.image_shifts[0].samples, 1);
    assert_eq!(
        reproduction.image_shifts[0]
            .first_seen
            .resource_obj
            .map(|r| r.number),
        Some(9)
    );
    let checks = profile("[color]\nerror_gamut_shift_delta_e00=1")?;
    let preflight = preflight_with_simulation(&document, &checks, &settings, &limits)?;
    verify_provenance(&document, &preflight)?;
    assert_eq!(preflight.findings.len(), 2);
    for (finding, resource, bbox) in [
        (&preflight.findings[0], None, [20.0, 30.0, 40.0, 50.0]),
        (
            &preflight.findings[1],
            Some(9),
            [120.0, 120.0, 140.0, 140.0],
        ),
    ] {
        assert_eq!(finding.page, 1);
        assert_eq!(finding.obj_ref.number, 4);
        assert_eq!(finding.resource_obj.map(|obj| obj.number), resource);
        assert_eq!(finding.bbox_pt, bbox);
    }
    assert!(
        preflight
            .findings
            .iter()
            .all(|f| f.code == FindingCode::GamutShift
                && f.severity == Severity::Error
                && f.delta_e00.is_some_and(|d| d > 1.0))
    );
    Ok(())
}

#[test]
fn offset_profile_accepts_clean_geometry_and_output_intent() -> Result<(), Box<dyn Error>> {
    let rgb = exprim_color::cmm::builtin("srgb")?;
    let mut pdf = fixture(
        "/OutputIntents [10 0 R]",
        "/TrimBox [10 10 110 110] /BleedBox [2 2 118 118]",
        b"",
    );
    pdf.add_object(10, "<< /Type /OutputIntent /S /GTS_PDFX /OutputConditionIdentifier (sRGB) /DestOutputProfile 12 0 R >>");
    pdf.add_stream(12, "/N 3", &rgb);
    let document = finish(pdf)?;
    let profile = PreflightProfile::from_toml(include_str!("../profiles/offset-cmyk-x4.toml"))?;
    let report = preflight_document(&document, &profile, &InspectLimits::default())?;
    assert!(report.findings.is_empty());
    assert!(report.unevaluated_checks.is_empty());
    Ok(())
}

fn verify_clean_pdfx4_control(press_sample: &DocumentSnapshot) -> Result<(), Box<dyn Error>> {
    let limits = InspectLimits::default();
    let original = inspect_document_print(
        press_sample,
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
    )?;
    let embedded = original
        .output_intents()
        .iter()
        .find(|intent| intent.subtype.as_deref() == Some(b"GTS_PDFX"))
        .and_then(|intent| intent.profile)
        .and_then(|id| original.profile(id))
        .ok_or("missing the Ghent patch's embedded press profile")?;
    let profile =
        exprim_color::icc::Profile::parse(&embedded.bytes, &exprim_color::icc::Limits::default())?;
    assert_eq!(&profile.class, b"prtr");
    assert_eq!(&profile.space, b"CMYK");

    const XMP: &str = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:pdfxid="http://www.npes.org/pdfx/ns/id/" pdfxid:GTS_PDFXVersion="PDF/X-4"
      xmlns:pdf="http://ns.adobe.com/pdf/1.3/" pdf:Trapped="False"
      xmlns:xmp="http://ns.adobe.com/xap/1.0/"
      xmp:CreateDate="2026-12-03T00:00:00Z" xmp:ModifyDate="2026-12-03T00:00:00Z"
      xmp:MetadataDate="2026-12-03T00:00:00Z"
      xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
      xmpMM:DocumentID="uuid:aa9bc0fc-b661-42e1-ae18-dc3c7e0c176e" xmpMM:VersionID="1"
      xmlns:dc="http://purl.org/dc/elements/1.1/">
      <dc:title><rdf:Alt><rdf:li xml:lang="x-default">CMYK preflight control</rdf:li></rdf:Alt></dc:title>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;
    let mut pdf = PdfBuilder::new();
    pdf.patch_bytes(7, b"6");
    pdf.add_object(
        1,
        "<< /Type /Catalog /Pages 2 0 R /Metadata 7 0 R /OutputIntents [5 0 R] >>",
    );
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 144 144] /TrimBox [12 12 132 132] /BleedBox [2 2 142 142] /Resources << >> /Contents 4 0 R >>");
    pdf.add_stream(4, "", b"0 0 0 .45 k 28 28 36 36 re f");
    pdf.add_object(5, "<< /Type /OutputIntent /S /GTS_PDFX /OutputConditionIdentifier (Embedded CMYK press condition) /Info (Embedded CMYK press condition) /DestOutputProfile 6 0 R >>");
    pdf.add_stream(6, "/N 4", &embedded.bytes);
    pdf.add_stream(7, "/Type /Metadata /Subtype /XML", XMP.as_bytes());
    pdf.add_object(8, "<< /Title (CMYK preflight control) /Trapped /False /CreationDate (D:20261203000000Z) /ModDate (D:20261203000000Z) >>");
    pdf.finish_classic_xref("/Root 1 0 R /Info 8 0 R /ID [<aa9bc0fcb66142e1ae18dc3c7e0c176e> <aa9bc0fcb66142e1ae18dc3c7e0c176e>]");

    let document = open(pdf.into_bytes())?;
    let checks = PreflightProfile::from_toml(include_str!("../profiles/offset-cmyk-x4.toml"))?;
    let report = preflight_document(&document, &checks, &limits)?;
    assert!(report.findings.is_empty(), "{:?}", report.findings);
    assert!(
        report.unevaluated_checks.is_empty(),
        "{:?}",
        report.unevaluated_checks
    );
    let reproduction = report
        .reproduction
        .ok_or("missing PDF/X-4 press prediction")?;
    assert_eq!(reproduction.vector_shifts.len(), 1);
    assert_eq!(reproduction.vector_shifts[0].source_space, "DeviceCMYK");
    assert_eq!(reproduction.target_sha256, profile.hash());
    Ok(())
}

#[test]
fn predicts_authored_shading_components_and_checks_pattern_rgb() -> Result<(), Box<dyn Error>> {
    let colors = b"/Gradient sh /Pattern cs /P scn 20 20 30 40 re f";
    let mut pdf = fixture("", "", colors);
    pdf.add_object(
        5,
        "<< /Shading << /Gradient 10 0 R >> /Pattern << /P 11 0 R >> >>",
    );
    pdf.add_object(10, "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 5 10] /BBox [0 0 5 10] /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [1 0 0] /N 1 >> >>");
    pdf.add_object(11, "<< /Type /Pattern /PatternType 2 /Shading 10 0 R >>");
    let document = finish(pdf)?;
    let bytes = exprim_color::cmm::builtin("srgb")?;
    let target = exprim_color::icc::Profile::parse(&bytes, &exprim_color::icc::Limits::default())?;
    let settings = SimulationTarget {
        destination_profile: Some(&target),
        ..Default::default()
    };
    let report = preflight_with_simulation(
        &document,
        &profile("[color]\nforbid_device_rgb = true")?,
        &settings,
        &InspectLimits::default(),
    )?;
    verify_provenance(&document, &report)?;
    let findings: Vec<_> = report
        .findings
        .iter()
        .filter(|item| item.code == FindingCode::DisallowedRgb)
        .collect();
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert_eq!(
        findings[0].resource_obj.map(|source| source.number),
        Some(10)
    );
    assert_eq!(
        findings[1].resource_obj.map(|source| source.number),
        Some(11)
    );
    let reproduction = report.reproduction.ok_or("missing shading prediction")?;
    assert_eq!(reproduction.unique_vector_colors_tested, 5);
    assert!(
        reproduction
            .vector_shifts
            .iter()
            .any(|shift| shift.raw_components == [0.25, 0.0, 0.0])
    );
    assert!(
        reproduction
            .vector_shifts
            .iter()
            .all(|shift| shift.first_seen.bbox_pt == [0.0, 0.0, 10.0, 20.0])
    );
    Ok(())
}

#[test]
#[ignore = "cache the official local workflow fixtures with scripts/reference-data.ps1 ghent"]
fn ghent_static_preflight_subset() -> Result<(), Box<dyn Error>> {
    let Some(folder) = common::reference_path("ghent-v50") else {
        return Ok(());
    };
    let checks = profile(
        r#"
[fonts]
require_embedded = true
[images]
min_color_gray_ppi = 275.0
[color]
allow_spot_colorants = false
[ink_and_overprint]
warn_white_knockout_overprint = true
warn_opm0_cmyk_overprint = true
"#,
    )?;
    let limits = InspectLimits::default();
    let report = |file| -> Result<_, Box<dyn Error>> {
        let document = open(std::fs::read(folder.join(file))?)?;
        let report = preflight_document(&document, &checks, &limits)?;
        verify_provenance(&document, &report)?;
        let again = preflight_document(&document, &checks, &limits)?;
        assert_eq!(serde_json::to_vec(&report)?, serde_json::to_vec(&again)?);
        Ok((document, report))
    };
    let (_, white) = report("GWG040_White_OP_x1a.pdf")?;
    let owners: Vec<_> = white
        .findings
        .iter()
        .filter(|f| f.code == FindingCode::WhiteOverprint)
        .map(|f| f.obj_ref.number)
        .collect();
    assert_eq!(owners, [40, 49, 49]);
    let (mode, overprint) = report("GWG011_Overprint-Mode_x3.pdf")?;
    let entries: Vec<_> = overprint
        .findings
        .iter()
        .filter(|f| f.code == FindingCode::OverprintModeZero)
        .map(|f| f.obj_ref.number)
        .collect();
    assert_eq!(entries, [11]);
    let inventory = exprim_prepress::inspect_document(&mode, &limits)?;
    assert!(
        inventory.pages[0]
            .draws
            .iter()
            .any(|draw| draw.overprint_mode == 1
                && draw.fill_overprint
                && draw.fill.as_ref().is_some_and(|p| p.family == "DeviceCMYK"))
    );

    let (fonts, font_report) = report("GWG050_Font_Substitution_x3.pdf")?;
    assert!(
        font_report
            .findings
            .iter()
            .all(|f| f.code != FindingCode::UnembeddedFont)
    );
    let inventory = exprim_prepress::inspect_document(&fonts, &limits)?;
    for font in [14, 15] {
        assert!(
            inventory.pages[0]
                .draws
                .iter()
                .any(|draw| draw.font_embedded == Some(true)
                    && draw.resource.is_some_and(|object| object.number == font))
        );
    }

    let (raster_document, raster) = report("GWG183_16Bit_Images_DeviceGray_x4.pdf")?;
    let images: Vec<_> = raster
        .findings
        .iter()
        .filter(|f| f.code == FindingCode::ImageResolution)
        .filter_map(|f| f.resource_obj.map(|resource| resource.number))
        .collect();
    assert_eq!(images, [17, 18]);
    let reproduction = raster
        .reproduction
        .ok_or("missing Ghent press prediction")?;
    assert!(reproduction.image_shifts.iter().any(|item| {
        item.samples > 0
            && item
                .first_seen
                .resource_obj
                .is_some_and(|source| source.number == 17)
    }));
    assert!(reproduction.image_shifts.iter().any(|item| {
        item.samples > 0
            && item
                .first_seen
                .resource_obj
                .is_some_and(|source| source.number == 18)
    }));
    verify_clean_pdfx4_control(&raster_document)?;

    let (_, spot) = report("GWG081_DeviceN-Support_5c_X1a.pdf")?;
    let spots: Vec<_> = spot
        .findings
        .iter()
        .filter(|f| f.code == FindingCode::DisallowedSpot)
        .collect();
    assert!(spots.iter().any(|f| f.obj_ref.number == 15));
    assert!(spots.iter().all(|f| f.message.contains("GWG Green")));
    Ok(())
}
