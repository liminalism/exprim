use std::{error::Error, sync::Arc};

use exprim_core::{
    document::{DocumentLimits, DocumentSnapshot},
    source::OwnedBytesSource,
    test_support::builder::PdfBuilder,
};
use exprim_prepress::{
    AttributedDraw, DIGITAL_RGB_PROFILE, FindingCode, InspectLimits, ObjectAttribution, ObjectRef,
    PreflightProfile, ProfileError, TacScope, preflight_document,
};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const OFFSET_PROFILE: &str = include_str!("../profiles/offset-cmyk-x4.toml");

fn overlapping_340_pdf() -> TestResult<DocumentSnapshot> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /OPM1 << /op true /OPM 1 >> >> >> /Contents 4 0 R >>",
    );
    pdf.add_stream(
        4,
        "",
        b"0.9 0.9 0 0 k 10 10 60 60 re f q /OPM1 gs 0 0 0.8 0.8 k 30 30 60 60 re f Q",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    Ok(DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(pdf.into_bytes())),
        DocumentLimits::default(),
    )?)
}

fn parse_profile(body: &str) -> Result<PreflightProfile, ProfileError> {
    PreflightProfile::from_toml(&format!("schema_version = 1\nname = 'tac-fixture'\n{body}"))
}

#[test]
fn pf_ink_003_static_preflight_marks_tac_unevaluated_and_emits_no_synthetic_finding() -> TestResult
{
    let doc = overlapping_340_pdf()?;
    let profile = parse_profile(
        r#"
[ink_and_overprint]
error_max_process_tac_percent = 300.0
"#,
    )?;
    assert!(profile.ink_and_overprint.has_tac_limits());

    let report = preflight_document(&doc, &profile, &InspectLimits::default())?;
    assert!(
        report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage),
        "static preflight must mark PF-INK-003 unevaluated when TAC rules are configured"
    );
    assert!(
        report
            .findings
            .iter()
            .all(|finding| finding.code != FindingCode::TotalAreaCoverage),
        "static preflight must never emit synthetic PF-INK-003 findings"
    );
    assert!(report.tac_unavailable.is_none());
    assert_eq!(
        serde_json::to_value(FindingCode::TotalAreaCoverage)?,
        serde_json::json!("PF-INK-003")
    );
    Ok(())
}

#[test]
fn pf_ink_003_existing_profiles_stay_compatible_and_json_stays_clean() -> TestResult {
    let digital = PreflightProfile::from_toml(DIGITAL_RGB_PROFILE)?;
    let offset = PreflightProfile::from_toml(OFFSET_PROFILE)?;
    assert!(!digital.ink_and_overprint.has_tac_limits());
    assert!(!offset.ink_and_overprint.has_tac_limits());

    let doc = overlapping_340_pdf()?;
    let report = preflight_document(&doc, &offset, &InspectLimits::default())?;
    assert!(
        !report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage)
    );
    let json = serde_json::to_value(&report)?;
    assert!(json.get("tac_unavailable").is_none());
    if let Some(findings) = json.get("findings").and_then(serde_json::Value::as_array) {
        for finding in findings {
            for field in [
                "tac_percent",
                "peak_pt",
                "exceeding_pixels",
                "exceeding_area_mm2",
                "tac_scope",
                "draw_attribution",
            ] {
                assert!(
                    finding.get(field).is_none(),
                    "non-TAC finding should omit optional field {field}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn pf_ink_003_profile_validation_enforces_tac_bounds_and_spot_opt_in() -> TestResult {
    let invalid_cases = [
        (
            "[ink_and_overprint]\nwarn_max_process_tac_percent = 0.0",
            "ink_and_overprint.warn_max_process_tac_percent",
        ),
        (
            "[ink_and_overprint]\nwarn_max_process_tac_percent = 400.1",
            "ink_and_overprint.warn_max_process_tac_percent",
        ),
        (
            "[ink_and_overprint]\nerror_max_process_tac_percent = -10.0",
            "ink_and_overprint.error_max_process_tac_percent",
        ),
        (
            "[ink_and_overprint]\nerror_max_process_tac_percent = 401.0",
            "ink_and_overprint.error_max_process_tac_percent",
        ),
        (
            "[ink_and_overprint]\nwarn_max_process_tac_percent = 320.0\nerror_max_process_tac_percent = 300.0",
            "ink_and_overprint.error_max_process_tac_percent",
        ),
        (
            "[ink_and_overprint]\nerror_max_combined_tac_percent = 350.0",
            "ink_and_overprint.error_max_combined_tac_percent",
        ),
        (
            "[ink_and_overprint]\ninclude_spots_in_tac = true",
            "ink_and_overprint.error_max_combined_tac_percent",
        ),
        (
            "[ink_and_overprint]\ninclude_spots_in_tac = true\nerror_max_combined_tac_percent = 0.0",
            "ink_and_overprint.error_max_combined_tac_percent",
        ),
        (
            "[ink_and_overprint]\nerror_max_process_tac_percent = 300.0\nmin_tac_exceeding_area_mm2 = -0.1",
            "ink_and_overprint.min_tac_exceeding_area_mm2",
        ),
    ];
    for (toml_body, expected_field) in invalid_cases {
        let err = parse_profile(toml_body)
            .err()
            .ok_or_else(|| format!("expected validation error for:\n{toml_body}"))?;
        assert!(
            matches!(err, ProfileError::Invalid(field) if field == expected_field),
            "expected ProfileError::Invalid({expected_field:?}), got {err:?} for:\n{toml_body}"
        );
    }

    let valid = parse_profile(
        r#"
[ink_and_overprint]
warn_max_process_tac_percent = 280.0
error_max_process_tac_percent = 300.0
include_spots_in_tac = true
error_max_combined_tac_percent = 350.0
tac_excluded_spots = ["CutContour", "Dieline"]
min_tac_exceeding_area_mm2 = 0.5
"#,
    )?;
    assert!(valid.ink_and_overprint.has_tac_limits());
    assert!(
        valid
            .ink_and_overprint
            .tac_excluded_spots
            .contains("CutContour")
    );
    assert!(
        valid
            .ink_and_overprint
            .tac_excluded_spots
            .contains("Dieline")
    );
    Ok(())
}

#[test]
fn pf_ink_003_attribution_and_scope_serialize_internally_tagged() -> TestResult {
    assert_eq!(
        serde_json::to_value(TacScope::ProcessOnly)?,
        serde_json::json!("process_only")
    );
    assert_eq!(
        serde_json::to_value(TacScope::ProcessAndSpots)?,
        serde_json::json!("process_and_spots")
    );

    let draw = AttributedDraw {
        page_operation_index: Some(2),
        pattern_operation_index: None,
        obj_ref: ObjectRef {
            number: 4,
            generation: 0,
        },
        resource_obj: None,
        coverage_u16: Some(65_535),
        paint_mode: Some("overprint1"),
        plates: vec!["Yellow".to_owned(), "Black".to_owned()],
    };
    let native_json = serde_json::to_value(ObjectAttribution::NativeDrawStack {
        operations: vec![draw.clone()],
        truncated: false,
    })?;
    assert_eq!(
        native_json.get("kind").and_then(serde_json::Value::as_str),
        Some("native_draw_stack")
    );
    assert_eq!(
        native_json
            .get("operations")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(1)
    );

    let ext_json = serde_json::to_value(ObjectAttribution::ExternalBoundingBoxCandidate {
        candidates: vec![draw],
        truncated: true,
    })?;
    assert_eq!(
        ext_json.get("kind").and_then(serde_json::Value::as_str),
        Some("external_bounding_box_candidate")
    );
    assert_eq!(
        ext_json
            .get("truncated")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
    Ok(())
}
