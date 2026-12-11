//! Regression tests for the typed host separation fallback library.
//!
//! These use `exprim_cli` exactly as an external Rust crate would, so they also
//! guard that the library target stays usable without the binary.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

use exprim::prepress::Cancellation;
use exprim::test_support::builder::PdfBuilder;
use exprim_cli::fallback::{Backend, BackendChoice, SeparationError, SeparationRequest, separate};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A 72 pt square page whose single content stream is `content`.
fn page_pdf(content: &str) -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] /Resources << >> /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", content.as_bytes());
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

/// A plain rectangle fill the native engine renders.
const RECTANGLE: &str = "0 0 0 0 k 10 10 20 20 re f";
/// Untagged DeviceRGB fill with no OutputIntent or press profile, which the
/// native engine refuses cleanly.
const UNTAGGED_RGB: &str = "1 0 0 rg 10 10 20 20 re f";

fn request<'a>(input: &'a Path, output: &'a Path, backend: BackendChoice) -> SeparationRequest<'a> {
    SeparationRequest::new(input, output, 1, 72, backend)
}

/// A real executable that cannot act as Ghostscript: the CLI rejects its
/// `--version` probe. Any error mentioning it proves the fallback ran it.
fn failing_ghostscript() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_exprim"))
}

fn message(error: &SeparationError) -> String {
    error.to_string()
}

#[test]
fn native_only_publishes_and_reports_its_backend() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("rectangle.pdf");
    std::fs::write(&input, page_pdf(RECTANGLE))?;
    let output = scratch.path().join("plates");
    let outcome = separate(&request(&input, &output, BackendChoice::NativeOnly))?;
    assert_eq!(outcome.backend(), Backend::Native);
    assert_eq!(outcome.backend().as_str(), "native");
    assert!(outcome.reason().is_none());
    assert_eq!(outcome.report().renderer, "native-rectangle-plates");
    assert_eq!(outcome.report().page, 1);
    assert_eq!(outcome.report().dpi, 72);
    assert!(output.join("separations.json").is_file());
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output.join("separations.json"))?)?;
    assert_eq!(report["renderer"], "native-rectangle-plates");
    assert_eq!(report["page"], 1);
    assert_eq!(report["dpi"], 72);

    // Publication is atomic: an existing path is refused and left untouched.
    let existing = scratch.path().join("existing");
    std::fs::create_dir(&existing)?;
    std::fs::write(existing.join("keep"), b"kept")?;
    let refused = separate(&request(&input, &existing, BackendChoice::NativeOnly));
    assert!(matches!(refused, Err(SeparationError::OutputExists(_))));
    assert_eq!(std::fs::read(existing.join("keep"))?, b"kept");
    assert_eq!(std::fs::read_dir(&existing)?.count(), 1);
    Ok(())
}

#[test]
fn native_only_returns_the_typed_unsupported_refusal() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("untagged-rgb.pdf");
    std::fs::write(&input, page_pdf(UNTAGGED_RGB))?;
    let output = scratch.path().join("plates");
    match separate(&request(&input, &output, BackendChoice::NativeOnly)) {
        Err(SeparationError::Unsupported(feature)) => {
            assert!(!feature.reason.is_empty());
            assert!(feature.to_string().contains(&feature.reason));
        }
        other => return Err(format!("expected a typed unsupported refusal, got {other:?}").into()),
    }
    assert!(!output.exists(), "a refused page must publish nothing");
    Ok(())
}

#[test]
fn fallback_retries_the_typed_unsupported_refusal_with_ghostscript() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("untagged-rgb.pdf");
    std::fs::write(&input, page_pdf(UNTAGGED_RGB))?;
    let executable = failing_ghostscript();
    let output = scratch.path().join("plates");
    let choice = BackendChoice::NativeThenGhostscript { executable };
    // The substitute Ghostscript cannot render, but it must have been started:
    // its failure is reported instead of the native refusal.
    match separate(&request(&input, &output, choice)) {
        Err(SeparationError::Unsupported(_)) => Err::<(), Box<dyn std::error::Error>>(
            "the typed refusal must not escape a permitted fallback".into(),
        ),
        Err(error @ SeparationError::Failed(_)) => {
            assert!(
                !message(&error).contains("unsupported"),
                "not a retry: {error}"
            );
            Ok(())
        }
        Err(other) => Err(format!("expected Ghostscript failure, got {other:?}").into()),
        Ok(outcome) => {
            Err(format!("the substitute Ghostscript cannot succeed: {outcome:?}").into())
        }
    }?;
    assert!(!output.exists());
    Ok(())
}

#[test]
fn fallback_does_not_retry_other_native_failures() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("rectangle.pdf");
    std::fs::write(&input, page_pdf(RECTANGLE))?;
    let existing = scratch.path().join("existing");
    std::fs::create_dir(&existing)?;
    let choice = BackendChoice::NativeThenGhostscript {
        executable: failing_ghostscript(),
    };
    let refused = separate(&request(&input, &existing, choice));
    match refused {
        Err(error @ SeparationError::OutputExists(_)) => {
            assert!(
                message(&error).contains("already exists"),
                "fell back instead of reporting the native failure: {error}"
            );
        }
        other => return Err(format!("expected OutputExists failure, got {other:?}").into()),
    }
    assert!(existing.is_dir());
    assert_eq!(std::fs::read_dir(&existing)?.count(), 0);
    Ok(())
}

#[test]
fn ghostscript_only_requires_an_explicit_executable() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("rectangle.pdf");
    std::fs::write(&input, page_pdf(RECTANGLE))?;
    let output = scratch.path().join("plates");
    let outcome = separate(&request(
        &input,
        &output,
        BackendChoice::GhostscriptOnly {
            executable: failing_ghostscript(),
        },
    ));
    assert!(matches!(outcome, Err(SeparationError::Failed(_))));
    assert!(!output.exists());

    // The native engine is never consulted, so even an unsupported page goes
    // straight to Ghostscript.
    let untagged = scratch.path().join("untagged-rgb.pdf");
    std::fs::write(&untagged, page_pdf(UNTAGGED_RGB))?;
    let output = scratch.path().join("plates-2");
    let outcome = separate(&request(
        &untagged,
        &output,
        BackendChoice::GhostscriptOnly {
            executable: failing_ghostscript(),
        },
    ));
    match outcome {
        Err(error @ SeparationError::Failed(_)) => {
            assert!(
                !message(&error).contains("unsupported"),
                "the native engine was consulted: {error}"
            );
        }
        other => return Err(format!("expected a Ghostscript failure, got {other:?}").into()),
    }
    assert!(!output.exists());
    Ok(())
}

#[test]
fn arguments_are_validated_before_any_backend_runs() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("rectangle.pdf");
    std::fs::write(&input, page_pdf(RECTANGLE))?;
    let output = scratch.path().join("plates");
    for (page, dpi) in [(0, 72), (1, 0), (1, 2401)] {
        let invalid = SeparationRequest {
            page,
            dpi,
            ..request(&input, &output, BackendChoice::NativeOnly)
        };
        assert!(matches!(
            separate(&invalid),
            Err(SeparationError::InvalidArgument(_))
        ));
        assert!(!output.exists());
    }
    Ok(())
}

#[test]
fn cancellation_stops_before_any_backend_runs() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("rectangle.pdf");
    std::fs::write(&input, page_pdf(RECTANGLE))?;
    let output = scratch.path().join("plates");
    let cancelled = Cancellation::new(Arc::new(AtomicBool::new(true)));
    let req = request(&input, &output, BackendChoice::NativeOnly).with_cancellation(cancelled);
    assert!(matches!(separate(&req), Err(SeparationError::Cancelled)));
    assert!(!output.exists());
    Ok(())
}

#[test]
fn outcome_reports_backend_and_reason() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("rectangle.pdf");
    std::fs::write(&input, page_pdf(RECTANGLE))?;
    let output = scratch.path().join("plates");
    let outcome = separate(&request(&input, &output, BackendChoice::NativeOnly))?;
    assert_eq!(outcome.backend(), Backend::Native);
    assert!(outcome.reason().is_none());
    assert_eq!(outcome.to_string(), "separations published by native");
    assert_eq!(Backend::Ghostscript.to_string(), "ghostscript");
    Ok(())
}
