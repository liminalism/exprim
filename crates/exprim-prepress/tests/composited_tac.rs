#![cfg(feature = "separation")]

//! End-to-end composited plate TAC preflight (`PF-INK-003`) and
//! [`ObjectAttribution`] verification tests for Track C Part 2.

mod common;

use std::{
    fs::{self, File},
    io::BufWriter,
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use exprim_core::test_support::builder::PdfBuilder;
use exprim_prepress::{
    Cancellation, CompositedTacOptions, Error, InspectLimits, PrintDocument, ProofMode,
    plate_proof::{
        DEFAULT_GAMUT_THRESHOLD_DE00, MAX_PLATE_PROOF_PIXELS, PageGeometry, PlateProofSession,
        PlateSet,
    },
    separation::BackendChoice,
};
use exprim_prepress::{FindingCode, ObjectAttribution, ObjectRef, Severity, TacScope};
use tiff::encoder::{TiffEncoder, colortype::Gray8};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn nz(value: u32) -> TestResult<NonZeroU32> {
    NonZeroU32::new(value).ok_or_else(|| "expected non-zero u32".into())
}

/// Synthetic 1-page `[0 0 100 100]` PDF with two overlapping CMYK rectangles:
/// - Layer 1: `C=90%, M=90%, Y=0%, K=0%` (180% TAC, knockout) on `[10, 10, 70, 70]`
/// - Layer 2: `C=0%, M=0%, Y=80%, K=80%` (160% TAC, OPM=1) on `[30, 30, 90, 90]`
///
/// Overlap `[30, 30, 70, 70]` composites to 340% CMYK TAC.
fn overlapping_340_pdf_bytes() -> Vec<u8> {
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
    pdf.into_bytes()
}

/// Synthetic 1-page `[0 0 100 100]` PDF with:
/// - 250% process CMYK (`0.9 0.8 0.8 0`) on `[10, 10, 90, 90]`
/// - 100% `PANTONE 485 C` spot (OPM=1) on `[20, 20, 70, 70]` -> 350% combined
/// - 100% `CutContour` technical spot (OPM=1) on `[20, 20, 70, 70]` -> 450% if not excluded
fn spot_and_technical_pdf_bytes() -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /OPM1 << /op true /OPM 1 >> >> /ColorSpace << /Brand [/Separation /PANTONE#20485#20C /DeviceCMYK 5 0 R] /Cut [/Separation /CutContour /DeviceCMYK 6 0 R] >> >> /Contents 4 0 R >>",
    );
    pdf.add_stream(
        4,
        "",
        b"0.9 0.8 0.8 0 k 10 10 80 80 re f q /OPM1 gs /Brand cs 1 scn 20 20 50 50 re f /Cut cs 1 scn 20 20 50 50 re f Q",
    );
    pdf.add_object(
        5,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0.95 1 0] /N 1 >>",
    );
    pdf.add_object(
        6,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 1 0 0] /N 1 >>",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

/// 2-page PDF: Page 1 has 340% CMYK overlap; Page 2 has untagged DeviceRGB
/// which `NativeOnly` refuses with `Error::Unsupported`.
fn two_page_with_unsupported_page2_bytes() -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ExtGState << /OPM1 << /op true /OPM 1 >> >> >> /Contents 4 0 R >>",
    );
    pdf.add_stream(
        4,
        "",
        b"0.9 0.9 0 0 k 10 10 60 60 re f q /OPM1 gs 0 0 0.8 0.8 k 30 30 60 60 re f Q",
    );
    pdf.add_object(
        5,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 6 0 R >>",
    );
    pdf.add_stream(6, "", b"1 0 0 rg 10 10 50 50 re f");
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

#[test]
fn tac_preflight_native_overlap_emits_pf_ink_003_and_native_draw_stack() -> TestResult {
    let rules = br#"
schema_version = 1
name = "process-tac-300"

[ink_and_overprint]
error_max_process_tac_percent = 300.0
"#;
    let doc = PrintDocument::open(
        Arc::from(overlapping_340_pdf_bytes()),
        InspectLimits::default(),
    )?;

    // Static preflight leaves PF-INK-003 unevaluated and emits no synthetic finding.
    let static_env = doc.preflight(Some(rules))?;
    assert!(
        static_env
            .report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage)
    );
    assert!(
        static_env
            .report
            .findings
            .iter()
            .all(|f| f.code != FindingCode::TotalAreaCoverage)
    );

    // Composited native preflight clears unevaluated_checks and reports exact overlap + draw stack.
    let opts = CompositedTacOptions::default()
        .with_dpi(nz(72)?)
        .with_backend(BackendChoice::NativeOnly);
    let env = doc.preflight_with_plates(Some(rules), &opts)?;
    assert!(
        !env.report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage),
        "PF-INK-003 should be cleared from unevaluated_checks after native pass"
    );
    assert!(env.report.tac_unavailable.is_none());

    let tac_findings: Vec<_> = env
        .report
        .findings
        .iter()
        .filter(|f| f.code == FindingCode::TotalAreaCoverage)
        .collect();
    assert_eq!(tac_findings.len(), 1);
    let finding = tac_findings[0];
    assert_eq!(finding.severity, Severity::Error);
    assert_eq!(finding.page, 1);
    assert_eq!(finding.tac_scope, Some(TacScope::ProcessOnly));
    assert!(!finding.bbox_is_page_fallback);

    let tac_percent = finding.tac_percent.ok_or("missing tac_percent")?;
    assert!(
        (tac_percent - 340.0).abs() <= 0.05,
        "expected ~340.0% TAC, got {tac_percent}"
    );
    let peak_pt = finding.peak_pt.ok_or("missing peak_pt")?;
    assert!(
        (30.0..=70.0).contains(&peak_pt[0]) && (30.0..=70.0).contains(&peak_pt[1]),
        "peak_pt {peak_pt:?} should lie inside overlap [30..70, 30..70]"
    );
    assert!(
        (finding.bbox_pt[0] - 30.0).abs() <= 1.0
            && (finding.bbox_pt[1] - 30.0).abs() <= 1.0
            && (finding.bbox_pt[2] - 70.0).abs() <= 1.0
            && (finding.bbox_pt[3] - 70.0).abs() <= 1.0,
        "unexpected exceeding bbox_pt: {:?}",
        finding.bbox_pt
    );
    let exceeding_pixels = finding.exceeding_pixels.ok_or("missing exceeding_pixels")?;
    assert_eq!(exceeding_pixels, 40 * 40);
    let expected_area_mm2 = (exceeding_pixels as f64) * (25.4 / 72.0_f64).powi(2);
    let actual_area_mm2 = finding
        .exceeding_area_mm2
        .ok_or("missing exceeding_area_mm2")?;
    assert!(
        (actual_area_mm2 - expected_area_mm2).abs() < 1e-6,
        "expected {expected_area_mm2} mm^2, got {actual_area_mm2}"
    );

    let Some(ObjectAttribution::NativeDrawStack {
        operations,
        truncated,
    }) = finding.draw_attribution.as_ref()
    else {
        return Err(format!(
            "expected NativeDrawStack attribution, got {:?}",
            finding.draw_attribution
        )
        .into());
    };
    assert!(!truncated);
    assert_eq!(operations.len(), 2, "both overlapping layers must appear");
    assert!(operations[0].page_operation_index < operations[1].page_operation_index);
    assert_eq!(operations[0].paint_mode, Some("knockout"));
    assert_eq!(operations[0].plates, vec!["Cyan", "Magenta"]);
    assert_eq!(operations[1].paint_mode, Some("overprint1"));
    assert_eq!(operations[1].plates, vec!["Yellow", "Black"]);
    assert_eq!(
        operations[0].obj_ref,
        ObjectRef {
            number: 4,
            generation: 0
        }
    );
    assert_eq!(
        operations[1].obj_ref,
        ObjectRef {
            number: 4,
            generation: 0
        }
    );
    assert_eq!(
        finding.obj_ref,
        ObjectRef {
            number: 4,
            generation: 0
        }
    );
    Ok(())
}

#[test]
fn tac_preflight_process_only_ignores_spots_and_combined_excludes_technical_spots() -> TestResult {
    let doc = PrintDocument::open(
        Arc::from(spot_and_technical_pdf_bytes()),
        InspectLimits::default(),
    )?;
    let opts = CompositedTacOptions::default()
        .with_dpi(nz(72)?)
        .with_backend(BackendChoice::NativeOnly);

    // 1. Process-only default: 250% CMYK <= 300% -> 0 PF-INK-003 findings; unevaluated cleared.
    let process_only_rules = br#"
schema_version = 1
name = "process-only-300"

[ink_and_overprint]
error_max_process_tac_percent = 300.0
"#;
    let process_env = doc.preflight_with_plates(Some(process_only_rules), &opts)?;
    assert!(
        !process_env
            .report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage)
    );
    assert!(
        process_env
            .report
            .findings
            .iter()
            .all(|f| f.code != FindingCode::TotalAreaCoverage),
        "process-only default must ignore spot inks"
    );

    // 2. Combined mode with CutContour excluded: 250% CMYK + 100% PANTONE 485 C = 350% (> 300%).
    let combined_rules = br#"
schema_version = 1
name = "combined-300-exclude-cut"

[ink_and_overprint]
error_max_process_tac_percent = 300.0
include_spots_in_tac = true
error_max_combined_tac_percent = 300.0
tac_excluded_spots = ["CutContour"]
"#;
    let combined_env = doc.preflight_with_plates(Some(combined_rules), &opts)?;
    assert!(
        !combined_env
            .report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage)
    );
    let tac_findings: Vec<_> = combined_env
        .report
        .findings
        .iter()
        .filter(|f| f.code == FindingCode::TotalAreaCoverage)
        .collect();
    assert_eq!(tac_findings.len(), 1);
    let finding = tac_findings[0];
    assert_eq!(finding.severity, Severity::Error);
    assert_eq!(finding.tac_scope, Some(TacScope::ProcessAndSpots));
    let tac = finding.tac_percent.ok_or("missing combined tac_percent")?;
    assert!(
        (tac - 350.0).abs() <= 0.1,
        "expected ~350.0% combined TAC (excluding CutContour), got {tac}"
    );
    assert!(matches!(
        finding.draw_attribution,
        Some(ObjectAttribution::NativeDrawStack { .. })
    ));
    Ok(())
}

#[test]
fn tac_preflight_warn_threshold_and_min_exceeding_area_filter() -> TestResult {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>",
    );
    // Single 10x10 pt rectangle at 290% CMYK (100 px at 72 DPI => ~12.44 mm^2).
    pdf.add_stream(4, "", b"0.8 0.8 0.8 0.5 k 10 10 10 10 re f");
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = PrintDocument::open(Arc::from(pdf.into_bytes()), InspectLimits::default())?;
    let opts = CompositedTacOptions::default()
        .with_dpi(nz(72)?)
        .with_backend(BackendChoice::NativeOnly);

    let warn_rules = br#"
schema_version = 1
name = "warn-280-err-300"

[ink_and_overprint]
warn_max_process_tac_percent = 280.0
error_max_process_tac_percent = 300.0
"#;
    let warn_env = doc.preflight_with_plates(Some(warn_rules), &opts)?;
    let tac: Vec<_> = warn_env
        .report
        .findings
        .iter()
        .filter(|f| f.code == FindingCode::TotalAreaCoverage)
        .collect();
    assert_eq!(tac.len(), 1);
    assert_eq!(tac[0].severity, Severity::Warning);
    assert!((tac[0].tac_percent.unwrap_or(0.0) - 290.0).abs() <= 0.1);

    // Same page with min_tac_exceeding_area_mm2 = 20.0 mm^2 suppresses the 12.44 mm^2 finding.
    let area_rules = br#"
schema_version = 1
name = "warn-280-min-area-20"

[ink_and_overprint]
warn_max_process_tac_percent = 280.0
error_max_process_tac_percent = 300.0
min_tac_exceeding_area_mm2 = 20.0
"#;
    let area_env = doc.preflight_with_plates(Some(area_rules), &opts)?;
    assert!(
        !area_env
            .report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage)
    );
    assert!(
        area_env
            .report
            .findings
            .iter()
            .all(|f| f.code != FindingCode::TotalAreaCoverage)
    );
    Ok(())
}

#[test]
fn tac_preflight_partial_ok_retains_unevaluated_and_strict_propagates_error() -> TestResult {
    let rules = br#"
schema_version = 1
name = "process-tac-300"

[ink_and_overprint]
error_max_process_tac_percent = 300.0
"#;
    let doc = PrintDocument::open(
        Arc::from(two_page_with_unsupported_page2_bytes()),
        InspectLimits::default(),
    )?;

    // Strict mode propagates Error::Unsupported from page 2.
    let strict_opts = CompositedTacOptions::default()
        .with_dpi(nz(72)?)
        .with_backend(BackendChoice::NativeOnly);
    let err = doc
        .preflight_with_plates(Some(rules), &strict_opts)
        .err()
        .ok_or("expected strict mode to fail on unsupported page 2")?;
    assert!(matches!(err, Error::Unsupported(_)), "got {err:?}");

    // partial_ok keeps PF-INK-003 in unevaluated_checks and reports diagnostic for page 2.
    let partial_opts = strict_opts.with_partial_ok(true);
    let env = doc.preflight_with_plates(Some(rules), &partial_opts)?;
    assert!(
        env.report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage),
        "PF-INK-003 must remain in unevaluated_checks when any page fails"
    );
    let diag = env
        .report
        .tac_unavailable
        .as_deref()
        .ok_or("expected tac_unavailable diagnostic")?;
    assert!(
        diag.contains("page 2"),
        "diagnostic should name page 2: {diag}"
    );
    assert!(
        env.report
            .findings
            .iter()
            .any(|f| f.code == FindingCode::TotalAreaCoverage && f.page == 1),
        "page 1 PF-INK-003 finding should still be reported"
    );

    // Pre-cancelled token must still return Error::Cancelled even with partial_ok = true.
    let flag = Arc::new(AtomicBool::new(true));
    flag.store(true, Ordering::Relaxed);
    let cancelled_opts = partial_opts.with_cancellation(Cancellation::new(flag));
    let cancel_err = doc
        .preflight_with_plates(Some(rules), &cancelled_opts)
        .err()
        .ok_or("expected cancellation error")?;
    assert!(matches!(cancel_err, Error::Cancelled));
    Ok(())
}

// ---------------------------------------------------------------------------
// External Ghostscript attribution honesty gate (deterministic mock GS)
// ---------------------------------------------------------------------------

const MOCK_GS_TAC_SOURCE: &str = r#"
use std::{
    collections::HashMap,
    env,
    fs,
    path::{Path, PathBuf},
    process,
};

fn read_config(exe: &Path) -> HashMap<String, String> {
    let cfg_path = exe.with_extension("cfg");
    let mut map = HashMap::new();
    if let Ok(text) = fs::read_to_string(cfg_path) {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                map.insert(k.trim().to_owned(), v.trim().to_owned());
            }
        }
    }
    map
}

fn main() {
    let Ok(exe) = env::current_exe() else {
        process::exit(90);
    };
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() == 1 && args[0] == "--version" {
        println!("10.08.0-mock-tac");
        return;
    }
    let cfg = read_config(&exe);
    let Some(output_arg) = args.iter().find_map(|arg| arg.strip_prefix("-sOutputFile=")) else {
        process::exit(2);
    };
    let render_path = PathBuf::from(output_arg);
    let Some(parent) = render_path.parent() else {
        process::exit(4);
    };
    for (cfg_key, file_name) in [
        ("composite", "render.tif"),
        ("cyan", "render(Cyan).tif"),
        ("magenta", "render(Magenta).tif"),
        ("yellow", "render(Yellow).tif"),
        ("black", "render(Black).tif"),
    ] {
        let Some(src) = cfg.get(cfg_key) else {
            process::exit(3);
        };
        if fs::copy(src, parent.join(file_name)).is_err() {
            process::exit(5);
        }
    }
}
"#;

static MOCK_GS_TAC_BIN: OnceLock<Result<PathBuf, String>> = OnceLock::new();

fn mock_gs_tac_binary() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let result = MOCK_GS_TAC_BIN.get_or_init(|| {
        let exe_dir = std::env::current_exe()
            .map_err(|err| err.to_string())?
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| "test executable has no parent directory".to_owned())?;
        let pid = std::process::id();
        let src_path = exe_dir.join(format!("mock-gs-tac-{pid}.rs"));
        let bin_path = exe_dir.join(format!("mock-gs-tac-{pid}{}", std::env::consts::EXE_SUFFIX));
        fs::write(&src_path, MOCK_GS_TAC_SOURCE).map_err(|err| err.to_string())?;
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let output = Command::new(rustc)
            .arg("--edition=2024")
            .arg("-O")
            .arg(&src_path)
            .arg("-o")
            .arg(&bin_path)
            .output()
            .map_err(|err| err.to_string())?;
        let _ = fs::remove_file(&src_path);
        if !output.status.success() {
            return Err(format!(
                "failed to compile mock gs tac binary: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(bin_path)
    });
    match result {
        Ok(path) => Ok(path.clone()),
        Err(msg) => Err(msg.clone().into()),
    }
}

fn write_gray8_tiff(path: &Path, width: u32, height: u32, pixels: &[u8]) -> TestResult {
    let file = File::create(path)?;
    let mut encoder = TiffEncoder::new(BufWriter::new(file))?;
    encoder.write_image::<Gray8>(width, height, pixels)?;
    Ok(())
}

#[test]
fn tac_preflight_external_ghostscript_reports_external_bbox_candidate_honestly() -> TestResult {
    let work_dir = tempfile::Builder::new().prefix("tac-mock-gs-").tempdir()?;
    let mock_bin = work_dir
        .path()
        .join(format!("mock-gs{}", std::env::consts::EXE_SUFFIX));
    fs::copy(mock_gs_tac_binary()?, &mock_bin)?;

    // Build 100x100 Gray8 TIFF planes (tiffsep convention: 255 = paper, 0 = 100% ink)
    // matching overlapping_340_pdf_bytes():
    //   Layer 1 [10..70, 10..70] in PDF space => pixel y in 30..90, x in 10..70 (C=90%, M=90%)
    //   Layer 2 [30..90, 30..90] in PDF space => pixel y in 10..70, x in 30..90 (Y=80%, K=80%)
    let w = 100u32;
    let h = 100u32;
    let mut c_px = vec![255u8; (w * h) as usize];
    let mut m_px = vec![255u8; (w * h) as usize];
    let mut y_px = vec![255u8; (w * h) as usize];
    let mut k_px = vec![255u8; (w * h) as usize];
    let c_ink = 255 - (0.9_f64 * 255.0).round() as u8;
    let y_ink = 255 - (0.8_f64 * 255.0).round() as u8;
    for py in 30..90 {
        for px in 10..70 {
            let idx = (py * w + px) as usize;
            c_px[idx] = c_ink;
            m_px[idx] = c_ink;
        }
    }
    for py in 10..70 {
        for px in 30..90 {
            let idx = (py * w + px) as usize;
            y_px[idx] = y_ink;
            k_px[idx] = y_ink;
        }
    }
    let comp_path = work_dir.path().join("comp.tif");
    let c_path = work_dir.path().join("c.tif");
    let m_path = work_dir.path().join("m.tif");
    let y_path = work_dir.path().join("y.tif");
    let k_path = work_dir.path().join("k.tif");
    write_gray8_tiff(&comp_path, w, h, &vec![255u8; (w * h) as usize])?;
    write_gray8_tiff(&c_path, w, h, &c_px)?;
    write_gray8_tiff(&m_path, w, h, &m_px)?;
    write_gray8_tiff(&y_path, w, h, &y_px)?;
    write_gray8_tiff(&k_path, w, h, &k_px)?;

    let cfg = format!(
        "composite={}\ncyan={}\nmagenta={}\nyellow={}\nblack={}\n",
        comp_path.display(),
        c_path.display(),
        m_path.display(),
        y_path.display(),
        k_path.display(),
    );
    fs::write(mock_bin.with_extension("cfg"), cfg)?;

    let doc = PrintDocument::open(
        Arc::from(overlapping_340_pdf_bytes()),
        InspectLimits::default(),
    )?;
    let rules = br#"
schema_version = 1
name = "process-tac-300"

[ink_and_overprint]
error_max_process_tac_percent = 300.0
"#;
    let opts = CompositedTacOptions::default()
        .with_dpi(nz(72)?)
        .with_backend(BackendChoice::GhostscriptOnly {
            executable: mock_bin,
        });
    let env = doc.preflight_with_plates(Some(rules), &opts)?;
    assert!(
        !env.report
            .unevaluated_checks
            .contains(&FindingCode::TotalAreaCoverage)
    );

    let tac_findings: Vec<_> = env
        .report
        .findings
        .iter()
        .filter(|f| f.code == FindingCode::TotalAreaCoverage)
        .collect();
    assert_eq!(tac_findings.len(), 1);
    let finding = tac_findings[0];
    assert_eq!(finding.severity, Severity::Error);
    let tac = finding.tac_percent.ok_or("missing tac_percent")?;
    assert!(
        (tac - 340.0).abs() <= 0.5,
        "expected ~340% TAC from GS rasters, got {tac}"
    );
    let Some(ObjectAttribution::ExternalBoundingBoxCandidate {
        candidates,
        truncated,
    }) = finding.draw_attribution.as_ref()
    else {
        return Err(format!(
            "Ghostscript path MUST report ExternalBoundingBoxCandidate (never NativeDrawStack), got {:?}",
            finding.draw_attribution
        )
        .into());
    };
    assert!(!truncated);
    assert_eq!(
        candidates.len(),
        2,
        "both overlapping static draws should appear as bbox candidates"
    );
    assert!(
        candidates
            .iter()
            .all(|c| c.coverage_u16.is_none() && c.paint_mode.is_none()),
        "external bbox candidates must not claim native coverage or paint_mode"
    );
    // Multiple overlapping candidates -> obj_ref stays the page object (3 0 R), never guessing one.
    assert_eq!(
        finding.obj_ref,
        ObjectRef {
            number: 3,
            generation: 0
        }
    );
    Ok(())
}

#[test]
fn tac_preflight_pixel_rect_mapping_and_sample_with_attribution() -> TestResult {
    for rotation in [0u16, 90, 180, 270] {
        let (width_px, height_px) = match rotation {
            0 | 180 => (100, 200),
            _ => (200, 100),
        };
        let geom = PageGeometry {
            crop_box_pt: [0.0, 0.0, 100.0, 200.0],
            user_unit: 1.0,
            rotation_deg: rotation,
            width_px,
            height_px,
        };
        let rect_px = [10, 20, 30, 50];
        let bbox = geom
            .pixel_rect_to_page_bbox(rect_px)
            .ok_or("expected valid pixel_rect_to_page_bbox")?;
        assert!(bbox[0] < bbox[2] && bbox[1] < bbox[3]);
        // Center of any interior pixel must fall strictly inside the mapped bbox.
        let pt = geom
            .pixel_to_page_pt(15, 25)
            .ok_or("expected valid pixel_to_page_pt")?;
        assert!(
            pt[0] >= bbox[0] && pt[0] <= bbox[2] && pt[1] >= bbox[1] && pt[1] <= bbox[3],
            "rotation {rotation}: point {pt:?} outside mapped bbox {bbox:?}"
        );
    }

    // Verify PlateProofSession::sample_with_attribution populates NativeDrawStack
    // when given PreparedPlates and ExternalBoundingBoxCandidate when given static draws.
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;
    let doc = PrintDocument::open(
        Arc::from(overlapping_340_pdf_bytes()),
        InspectLimits::default(),
    )?;
    let cancel = Cancellation::default();
    let prepared = doc.prepare_plates(nz(1)?, nz(72)?)?;
    let plates = PlateSet::from_prepared_plates(&doc, &prepared, MAX_PLATE_PROOF_PIXELS, &cancel)?;
    let mask = plates.full_mask();
    let page_obj = ObjectRef {
        number: 3,
        generation: 0,
    };

    // Pixel (40, 50) lies inside overlap [30..70, 30..70] in both PDF and pixel space.
    let native_readout = session
        .sample_with_attribution(
            &plates,
            &mask,
            40,
            50,
            300,
            DEFAULT_GAMUT_THRESHOLD_DE00,
            Some(&prepared),
            None,
            page_obj,
        )?
        .ok_or("expected native readout")?;
    assert!(matches!(
        native_readout.attribution,
        Some(ObjectAttribution::NativeDrawStack { ref operations, truncated: false }) if operations.len() == 2
    ));

    let inv = doc.inspect()?;
    let ext_readout = session
        .sample_with_attribution(
            &plates,
            &mask,
            40,
            50,
            300,
            DEFAULT_GAMUT_THRESHOLD_DE00,
            None,
            Some(&inv.report.pages[0].draws),
            page_obj,
        )?
        .ok_or("expected external readout")?;
    assert!(matches!(
        ext_readout.attribution,
        Some(ObjectAttribution::ExternalBoundingBoxCandidate { ref candidates, truncated: false }) if candidates.len() == 2
    ));
    Ok(())
}
