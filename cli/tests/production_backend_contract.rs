mod common;

use exprim::{
    cmm::{Options, builtin, production_backend},
    icc::{Limits, Profile},
    prepress::{PrintDocument, SimulationTarget},
    proof::{ProofMode, ProofRequest},
    test_support::builder::PdfBuilder,
};
use std::{
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const EXPECTED_PRODUCTION_BACKEND: &str = "exprim-color native";

/// Build a minimal valid ICC v4 CMYK->CMYK `link` profile with a 2x2x2x2 u16
/// CLUT that clamps CMY to stay within `max_tac` while preserving K.
fn build_synthetic_cmyk_link(max_tac: f64) -> Vec<u8> {
    let mut lut = Vec::new();
    lut.extend_from_slice(b"mAB ");
    lut.extend_from_slice(&[0u8; 4]);
    lut.push(4);
    lut.push(4);
    lut.extend_from_slice(&[0u8; 2]);
    let b_off = 32u32;
    let b_len = 4u32 * 12;
    let a_off = b_off + b_len;
    let a_len = 4u32 * 12;
    let clut_off = a_off + a_len;
    lut.extend_from_slice(&b_off.to_be_bytes());
    lut.extend_from_slice(&0u32.to_be_bytes());
    lut.extend_from_slice(&0u32.to_be_bytes());
    lut.extend_from_slice(&clut_off.to_be_bytes());
    lut.extend_from_slice(&a_off.to_be_bytes());
    for _ in 0..8 {
        lut.extend_from_slice(b"curv");
        lut.extend_from_slice(&[0u8; 4]);
        lut.extend_from_slice(&0u32.to_be_bytes());
    }
    let mut dims = [0u8; 16];
    dims[..4].copy_from_slice(&[2, 2, 2, 2]);
    lut.extend_from_slice(&dims);
    lut.push(2);
    lut.extend_from_slice(&[0u8; 3]);
    for v in 0..16usize {
        let mut coords = [
            ((v >> 3) & 1) as f64,
            ((v >> 2) & 1) as f64,
            ((v >> 1) & 1) as f64,
            (v & 1) as f64,
        ];
        let sum: f64 = coords.iter().sum();
        if sum > max_tac && sum > 0.0 {
            let k = coords[3];
            let cmy = coords[0] + coords[1] + coords[2];
            if cmy > 0.0 {
                let target_cmy = (max_tac - k).max(0.0);
                let scale = (target_cmy / cmy).min(1.0);
                coords[0] *= scale;
                coords[1] *= scale;
                coords[2] *= scale;
            }
        }
        for val in coords {
            let code = (val.clamp(0.0, 1.0) * 65535.0).round() as u16;
            lut.extend_from_slice(&code.to_be_bytes());
        }
    }

    let data_off = 128 + 4 + 12;
    let total = data_off + lut.len().next_multiple_of(4);
    let mut prof = vec![0u8; total];
    prof[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    prof[8..12].copy_from_slice(&[4, 0x30, 0, 0]);
    prof[12..16].copy_from_slice(b"link");
    prof[16..20].copy_from_slice(b"CMYK");
    prof[20..24].copy_from_slice(b"CMYK");
    prof[36..40].copy_from_slice(b"acsp");
    prof[128..132].copy_from_slice(&1u32.to_be_bytes());
    prof[132..136].copy_from_slice(b"A2B0");
    prof[136..140].copy_from_slice(&(data_off as u32).to_be_bytes());
    prof[140..144].copy_from_slice(&(lut.len() as u32).to_be_bytes());
    prof[data_off..data_off + lut.len()].copy_from_slice(&lut);
    prof
}

fn minimal_rgb_pdf() -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 24] /Resources << >> /Contents 4 0 R >>",
    );
    pdf.add_stream(
        4,
        "",
        b"1 1 1 rg 0 0 24 24 re f 0 0 0 rg 24 0 24 24 re f 0 0 1 rg 48 0 24 24 re f",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn resolve_media_wedge(root: &Path, scratch: &Path, filename: &str) -> Result<Option<PathBuf>> {
    let direct = root.join(filename);
    if direct.is_file() {
        return Ok(Some(direct));
    }
    let archive = root.join("fogra-media-wedge.zip");
    if !archive.is_file() {
        return Ok(None);
    }
    let extracted = scratch.join(filename);
    let status = Command::new("tar")
        .arg("-xf")
        .arg(&archive)
        .arg("-C")
        .arg(scratch)
        .arg(filename)
        .status();
    match status {
        Ok(code) if code.success() && extracted.is_file() => Ok(Some(extracted)),
        _ => Ok(None),
    }
}

#[test]
fn static_prediction_uses_the_builds_production_backend() -> Result<()> {
    let bytes = builtin("srgb")?;
    let source = Profile::parse(&bytes, &Limits::default())?;
    for engine in [production_backend(), SimulationTarget::default().cmm] {
        let transform = engine.compile(&source, &source, Options::default())?;
        assert!(
            transform
                .provenance
                .backend
                .starts_with(EXPECTED_PRODUCTION_BACKEND),
            "unexpected backend: {}",
            transform.provenance.backend
        );
    }
    Ok(())
}

#[test]
fn pure_rust_ink_link_evaluates_synthetic_cmyk_device_link() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let link_path = scratch.path().join("synthetic_tac200.icc");
    std::fs::write(&link_path, build_synthetic_cmyk_link(2.0))?;

    let output = Command::new(env!("CARGO_BIN_EXE_exprim"))
        .args(["ink", "link"])
        .arg(&link_path)
        .args(["65535", "65535", "65535", "65535"])
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cmyk: [u16; 4] = serde_json::from_slice(&output.stdout)?;
    assert_eq!(cmyk[3], 65_535, "K must be preserved: {cmyk:?}");
    let sum: u32 = cmyk.into_iter().map(u32::from).sum();
    assert!(sum <= 131_072, "TAC exceeded 200%: {cmyk:?} (sum={sum})");

    let zero = Command::new(env!("CARGO_BIN_EXE_exprim"))
        .args(["ink", "link"])
        .arg(&link_path)
        .args(["0", "0", "0", "0"])
        .output()?;
    assert!(
        zero.status.success(),
        "{}",
        String::from_utf8_lossy(&zero.stderr)
    );
    let zero_cmyk: [u16; 4] = serde_json::from_slice(&zero.stdout)?;
    assert_eq!(zero_cmyk, [0, 0, 0, 0]);
    Ok(())
}

#[test]
fn pure_rust_paper_proof_bpc_and_measure_profile_work_without_oracle_lcms() -> Result<()> {
    let Some(root) = common::reference_data_dir() else {
        return Ok(());
    };
    let f51 = root.join("PSOcoated_v3.icc");
    let f52 = root.join("PSOuncoated_v3_FOGRA52.icc");
    if !f51.is_file() || !f52.is_file() {
        return Ok(());
    }

    let scratch = tempfile::tempdir()?;
    let pdf_bytes = minimal_rgb_pdf();
    let pdf_path = scratch.path().join("patches.pdf");
    std::fs::write(&pdf_path, &pdf_bytes)?;

    // 1. CLI proof: ProofMode::Paper + --bpc on pure-Rust default Native backend.
    let paper_dir = scratch.path().join("paper-bpc");
    let paper_out = Command::new(env!("CARGO_BIN_EXE_exprim"))
        .arg("proof")
        .arg(&pdf_path)
        .arg(&f52)
        .arg(&paper_dir)
        .args(["--mode", "paper", "--bpc", "--dpi", "36"])
        .output()?;
    assert!(
        paper_out.status.success(),
        "{}",
        String::from_utf8_lossy(&paper_out.stderr)
    );
    let paper_report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(paper_dir.join("proof.json"))?)?;
    assert_eq!(paper_report["mode"], "paper");
    assert_eq!(paper_report["black_point_compensation"], true);
    let stages = paper_report["stages"].as_array().ok_or("missing stages")?;
    assert_eq!(stages.len(), 4);
    for stage in stages {
        let backend = stage["backend"].as_str().ok_or("missing backend")?;
        assert!(
            backend.starts_with(EXPECTED_PRODUCTION_BACKEND),
            "expected Native backend, got {backend}"
        );
    }

    // Compare against relative proof to verify paper white simulation is active.
    let rel_dir = scratch.path().join("relative");
    let rel_out = Command::new(env!("CARGO_BIN_EXE_exprim"))
        .arg("proof")
        .arg(&pdf_path)
        .arg(&f52)
        .arg(&rel_dir)
        .args(["--mode", "relative", "--dpi", "36"])
        .output()?;
    assert!(
        rel_out.status.success(),
        "{}",
        String::from_utf8_lossy(&rel_out.stderr)
    );
    let rel_report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(rel_dir.join("proof.json"))?)?;
    assert_ne!(
        paper_report["source_white_display_rgb16"], rel_report["source_white_display_rgb16"],
        "paper mode must reproduce substrate white rather than media-relative white"
    );

    // 2. SDK ProofRequest: ProofMode::Paper + bpc: true works without oracle-lcms.
    let press_bytes = std::fs::read(&f52)?;
    let doc = PrintDocument::open(Arc::from(pdf_bytes), Default::default())?;
    let req = ProofRequest::new(
        &press_bytes,
        NonZeroU32::MIN,
        NonZeroU32::new(36).ok_or("non-zero dpi")?,
    )
    .with_mode(ProofMode::Paper)
    .with_bpc(true);
    let image = doc.proof(&req)?;
    assert!(
        image.backend.starts_with(EXPECTED_PRODUCTION_BACKEND),
        "unexpected SDK proof backend: {}",
        image.backend
    );
    assert!(image.bpc);
    assert_eq!(image.mode, ProofMode::Paper);

    // 3. Physical 72-patch Fogra MediaWedge verification via `measure profile` on Native.
    for (label, press, cgats_name) in [
        ("FOGRA51", &f51, "FOGRA51_MW3_Subset.txt"),
        ("FOGRA52", &f52, "FOGRA52_MW3_Subset.txt"),
    ] {
        let Some(cgats) = resolve_media_wedge(&root, scratch.path(), cgats_name)? else {
            continue;
        };
        let measured = Command::new(env!("CARGO_BIN_EXE_exprim"))
            .args(["measure", "profile"])
            .arg(&cgats)
            .arg(press)
            .args(["--tolerances", "iso12647-7-2016"])
            .output()?;
        assert!(
            measured.status.success(),
            "{label} measure profile failed: {}",
            String::from_utf8_lossy(&measured.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&measured.stdout)?;
        assert_eq!(report["backend"], EXPECTED_PRODUCTION_BACKEND);
        assert_eq!(report["intent"], "absolute");
        let comparison = &report["comparison"];
        assert_eq!(comparison["verdict"], "pass", "{label}: {comparison}");
        let patches = comparison["patches"].as_array().ok_or("missing patches")?;
        assert_eq!(patches.len(), 72, "{label}: expected 72 MediaWedge patches");
        let mean = comparison["mean_delta_e00"]
            .as_f64()
            .ok_or("missing mean_delta_e00")?;
        let max = comparison["max_delta_e00"]
            .as_f64()
            .ok_or("missing max_delta_e00")?;
        println!("{label} MediaWedge (Native): mean={mean:.4} max={max:.4} ΔE00");
        assert!(
            mean < 0.15 && max < 0.40,
            "{label} MediaWedge exceeded threshold: mean={mean:.4}, max={max:.4}"
        );
    }

    Ok(())
}

#[test]
#[ignore = "requires the pinned FOGRA52 and Ghent fixtures"]
fn default_and_explicit_relative_proofs_report_their_actual_backend() -> Result<()> {
    let fixtures = common::reference_data_dir().ok_or("reference-data directory not found")?;
    let pdf = fixtures.join("ghent-v50/GWG011_Overprint-Mode_x3.pdf");
    let profile = fixtures.join("PSOuncoated_v3_FOGRA52.icc");
    let temporary = tempfile::tempdir()?;
    let mut cases: Vec<(&str, &[&str], &str)> = vec![
        ("default", &[], EXPECTED_PRODUCTION_BACKEND),
        (
            "native",
            &["--backend", "native"],
            EXPECTED_PRODUCTION_BACKEND,
        ),
    ];
    if cfg!(feature = "oracle-mox") {
        cases.push(("mox", &["--backend", "mox"], "moxcms"));
    }
    if cfg!(feature = "oracle-lcms") {
        cases.push(("lcms", &["--backend", "lcms"], "Little CMS"));
    }
    for (name, options, expected) in cases {
        let dest = temporary.path().join(name);
        let result = Command::new(env!("CARGO_BIN_EXE_exprim"))
            .arg("proof")
            .arg(&pdf)
            .arg(&profile)
            .arg(&dest)
            .args(["--dpi", "36", "--mode", "relative"])
            .args(options)
            .output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dest.join("proof.json"))?)?;
        let stages = report["stages"].as_array().ok_or("missing stages")?;
        assert_eq!(stages.len(), 4);
        for stage in stages {
            assert!(
                stage["backend"]
                    .as_str()
                    .ok_or("missing backend")?
                    .starts_with(expected)
            );
        }
    }
    Ok(())
}
