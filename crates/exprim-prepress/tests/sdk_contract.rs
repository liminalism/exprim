mod common;

use exprim_prepress::{Error, PreflightRequest, preflight};
use exprim_prepress::{InspectLimits, MAX_PROFILE_BYTES};
use std::sync::{Arc, atomic::AtomicBool};

const FIXTURE: &[u8] = include_bytes!("fixtures/analytical-plates.pdf");

#[test]
fn caller_limits_keep_their_cancellation_token() {
    let limits = InspectLimits {
        cancellation: Some(Arc::new(AtomicBool::new(true))),
        ..InspectLimits::default()
    };
    assert!(matches!(
        preflight(&PreflightRequest::new(FIXTURE).with_limits(limits)),
        Err(Error::Cancelled)
    ));
}

#[test]
fn oversized_rules_are_a_resource_limit() {
    let rules = vec![b' '; MAX_PROFILE_BYTES + 1];
    assert!(matches!(
        preflight(&PreflightRequest::new(FIXTURE).with_rules(&rules)),
        Err(Error::Limit(_))
    ));
}

#[test]
fn document_page_ceiling_is_a_resource_limit() {
    let limits = InspectLimits {
        max_pages: 0,
        ..InspectLimits::default()
    };
    let result = preflight(&PreflightRequest::new(FIXTURE).with_limits(limits));
    assert!(matches!(result, Err(Error::Limit(_))), "{result:?}");
}

#[test]
fn host_can_reuse_source_for_inventory_findings_and_bounded_plates()
-> Result<(), Box<dyn std::error::Error>> {
    use std::num::NonZeroU32;
    use std::sync::atomic::Ordering;
    let cancel = Arc::new(AtomicBool::new(false));
    let document = exprim_prepress::PrintDocument::open(
        Arc::from(FIXTURE),
        InspectLimits {
            cancellation: Some(cancel.clone()),
            ..InspectLimits::default()
        },
    )?;
    let inventory = document.inspect()?;
    let findings = document.preflight(None)?;
    assert_eq!(inventory.source, findings.source);
    assert_eq!(inventory.report.pages.len(), 1);
    let dpi = NonZeroU32::new(72).ok_or("invalid DPI")?;
    let page = document.prepare_plates(NonZeroU32::MIN, dpi)?;
    assert!(page.plate_names().iter().any(|name| name == "Cyan"));
    assert!(document.prepare_plates(NonZeroU32::MAX, dpi).is_err());
    cancel.store(true, Ordering::Relaxed);
    assert_eq!(page.source(), &inventory.source);
    assert!(matches!(
        page.render_strip(0, 1, None),
        Err(Error::Cancelled)
    ));
    assert!(matches!(document.inspect(), Err(Error::Cancelled)));
    Ok(())
}

#[test]
fn v1_json_envelopes_stay_schema_compatible_across_fixtures()
-> Result<(), Box<dyn std::error::Error>> {
    let mut fixtures: Vec<(&str, Vec<u8>)> = vec![("analytical-plates.pdf", FIXTURE.to_vec())];

    // Multi-page synthetic PDF fixture.
    {
        let mut pdf = exprim_core::test_support::builder::PdfBuilder::new();
        pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
        pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
        pdf.add_object(
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 5 0 R >>",
        );
        pdf.add_object(
            4,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 6 0 R >>",
        );
        pdf.add_stream(5, "", b"1 0 0 0 k 10 10 40 40 re f");
        pdf.add_stream(6, "", b"0 1 0 0 k 20 20 40 40 re f");
        pdf.finish_classic_xref("/Root 1 0 R");
        fixtures.push(("synthetic-multipage.pdf", pdf.into_bytes()));
    }

    // Optional Ghent Output Suite v5.0 patches when present in reference-data/.
    if let Some(ghent_dir) = common::reference_path("ghent-v50")
        && let Ok(entries) = std::fs::read_dir(&ghent_dir)
    {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "pdf")
                && let Ok(bytes) = std::fs::read(&path)
            {
                fixtures.push(("ghent-v50", bytes));
            }
        }
    }

    for (label, bytes) in &fixtures {
        let inspect_bytes = exprim_prepress::inspect_json(bytes)?;
        let inspect: serde_json::Value = serde_json::from_slice(&inspect_bytes)?;
        assert_eq!(
            inspect
                .get("schema_version")
                .and_then(serde_json::Value::as_u64),
            Some(u64::from(exprim_prepress::SCHEMA_VERSION)),
            "{label} inspect schema_version"
        );
        assert_eq!(
            inspect.get("operation").and_then(serde_json::Value::as_str),
            Some("inspect"),
            "{label} inspect operation"
        );
        assert!(
            inspect
                .get("source")
                .and_then(|s| s.get("sha256"))
                .is_some()
        );
        assert!(
            inspect
                .get("engine")
                .and_then(|e| e.get("version"))
                .is_some()
        );
        assert!(
            inspect
                .get("report")
                .and_then(|r| r.get("pages"))
                .and_then(serde_json::Value::as_array)
                .is_some(),
            "{label} inspect report.pages"
        );

        let preflight_bytes = exprim_prepress::preflight_json(&PreflightRequest::new(bytes))?;
        let preflight: serde_json::Value = serde_json::from_slice(&preflight_bytes)?;
        assert_eq!(
            preflight
                .get("schema_version")
                .and_then(serde_json::Value::as_u64),
            Some(u64::from(exprim_prepress::SCHEMA_VERSION)),
            "{label} preflight schema_version"
        );
        assert_eq!(
            preflight
                .get("operation")
                .and_then(serde_json::Value::as_str),
            Some("preflight"),
            "{label} preflight operation"
        );
        assert!(
            preflight
                .get("profile")
                .and_then(|p| p.get("sha256"))
                .is_some()
        );
        assert!(
            preflight
                .get("report")
                .and_then(|r| r.get("findings"))
                .and_then(serde_json::Value::as_array)
                .is_some(),
            "{label} preflight report.findings"
        );
        assert!(
            preflight
                .get("report")
                .and_then(|r| r.get("unevaluated_checks"))
                .and_then(serde_json::Value::as_array)
                .is_some(),
            "{label} preflight report.unevaluated_checks"
        );
    }
    Ok(())
}
