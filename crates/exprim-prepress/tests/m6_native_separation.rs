#![cfg(feature = "separation")]

//! M6 native separation integration tests: Ghostscript `tiffsep` differential
//! parity (analytical, synthetic M6 features, and Ghent PDF Output Suite v5.0),
//! strip-height & multi-thread byte-stability, `trace_pixel`, and fail-closed
//! fallback.

mod common;

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use exprim_color::icc::{Limits as IccLimits, Profile};
use exprim_core::test_support::builder::PdfBuilder;
use exprim_prepress::plates::PaintMode;
use exprim_prepress::{
    Cancellation, Error, InspectLimits, NativePlateOptions, PrintDocument,
    plate_proof::{MAX_PLATE_PROOF_PIXELS, PlateSet},
    separation::{
        Backend, BackendChoice, FallbackReason, SeparationError, SeparationRequest, separate,
    },
};
use sha2::{Digest, Sha256};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const ANALYTICAL_PDF: &[u8] = include_bytes!("fixtures/analytical-plates.pdf");

fn nz(v: u32) -> Result<NonZeroU32, Box<dyn std::error::Error>> {
    NonZeroU32::new(v).ok_or_else(|| "expected non-zero u32".into())
}

fn locate_ghostscript() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("COLOR_PRINT_GS") {
        let candidate = PathBuf::from(path);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fallback = manifest_dir.join("../target/subq-workers/gs10080/bin/gswin64c.exe");
    fallback.is_file().then_some(fallback)
}

struct ParityStats {
    interior_pixels: usize,
    interior_max_diff: u16,
    interior_mismatch_gt_257: usize,
    all_max_diff: u16,
    all_mismatch_gt_257: usize,
}

fn is_uniform_neighborhood(gs: &[u16], gw: usize, x: usize, y: usize, center: u16) -> bool {
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            let ny = (y as isize + dy) as usize;
            let nx = (x as isize + dx) as usize;
            if gs[ny * gw + nx].abs_diff(center) > 257 {
                return false;
            }
        }
    }
    true
}

/// Compare two plate planes over their overlapping region (allowing a 1-px
/// `ceil` vs `round` extent difference on fractional page boxes), distinguishing
/// interior pixels (where all 3x3 neighbors in `gs` agree within 257 u16 units)
/// from anti-aliased edge pixels.
fn compare_planes(nw: u32, nh: u32, native: &[u16], gw: u32, gh: u32, gs: &[u16]) -> ParityStats {
    let nw = nw as usize;
    let gw = gw as usize;
    let w = nw.min(gw);
    let h = (nh as usize).min(gh as usize);
    let mut stats = ParityStats {
        interior_pixels: 0,
        interior_max_diff: 0,
        interior_mismatch_gt_257: 0,
        all_max_diff: 0,
        all_mismatch_gt_257: 0,
    };
    for y in 0..h {
        for x in 0..w {
            let n = native[y * nw + x];
            let g = gs[y * gw + x];
            let diff = n.abs_diff(g);
            stats.all_max_diff = stats.all_max_diff.max(diff);
            if diff > 257 {
                stats.all_mismatch_gt_257 += 1;
            }
            if x > 0 && x + 1 < w && y > 0 && y + 1 < h && is_uniform_neighborhood(gs, gw, x, y, g)
            {
                stats.interior_pixels += 1;
                stats.interior_max_diff = stats.interior_max_diff.max(diff);
                if diff > 257 {
                    stats.interior_mismatch_gt_257 += 1;
                }
            }
        }
    }
    stats
}

#[test]
fn analytical_fixture_matches_ghostscript_with_zero_delta() -> TestResult {
    let Some(gs) = locate_ghostscript() else {
        return Ok(());
    };
    let doc = PrintDocument::open(Arc::from(ANALYTICAL_PDF), InspectLimits::default())?;
    let cancel = Cancellation::default();
    let native = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    let gs_plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::GhostscriptOnly { executable: gs },
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    assert_eq!(native.dimensions(), gs_plates.dimensions());
    assert_eq!(native.plate_names(), gs_plates.plate_names());
    for (n, g) in native.plates.iter().zip(gs_plates.plates.iter()) {
        assert_eq!(n.name, g.name);
        assert_eq!(
            n.ink, g.ink,
            "exact pixel parity failed on plate {}",
            n.name
        );
    }
    Ok(())
}

#[test]
fn ghent_v50_fixtures_render_natively_and_match_ghostscript_tiffsep() -> TestResult {
    let Some(ghent_dir) = common::reference_path("ghent-v50") else {
        return Ok(());
    };
    let gs = locate_ghostscript();
    let cancel = Cancellation::default();

    for name in [
        "GWG011_Overprint-Mode_x3.pdf",
        "GWG040_White_OP_x1a.pdf",
        "GWG050_Font_Substitution_x3.pdf",
        "GWG081_DeviceN-Support_5c_X1a.pdf",
        "GWG183_16Bit_Images_DeviceGray_x4.pdf",
    ] {
        let path = ghent_dir.join(name);
        if !path.is_file() {
            continue;
        }
        let bytes = std::fs::read(&path)?;
        let doc = PrintDocument::open(Arc::from(bytes), InspectLimits::default())?;
        let native = PlateSet::load_page(
            &doc,
            nz(1)?,
            nz(72)?,
            &BackendChoice::NativeOnly,
            MAX_PLATE_PROOF_PIXELS,
            &cancel,
        )?;
        assert_eq!(native.backend, Backend::Native);
        assert!(native.fallback_reason.is_none());

        let Some(ref gs_exe) = gs else {
            continue;
        };
        let gs_plates = PlateSet::load_page(
            &doc,
            nz(1)?,
            nz(72)?,
            &BackendChoice::GhostscriptOnly {
                executable: gs_exe.clone(),
            },
            MAX_PLATE_PROOF_PIXELS,
            &cancel,
        )?;
        let [nw, nh] = native.dimensions();
        let [gw, gh] = gs_plates.dimensions();
        assert!(
            nw.abs_diff(gw) <= 1 && nh.abs_diff(gh) <= 1,
            "{name}: dimensions differ by >1px: native=[{nw},{nh}] gs=[{gw},{gh}]"
        );
        assert_eq!(
            native.plate_names(),
            gs_plates.plate_names(),
            "{name}: plate names mismatch"
        );
        for (n_plane, g_plane) in native.plates.iter().zip(gs_plates.plates.iter()) {
            let stats = compare_planes(nw, nh, &n_plane.ink, gw, gh, &g_plane.ink);
            let interior_match_pct = if stats.interior_pixels > 0 {
                100.0 * (stats.interior_pixels - stats.interior_mismatch_gt_257) as f64
                    / stats.interior_pixels as f64
            } else {
                100.0
            };
            eprintln!(
                "GHENT {name} [{}]: dims=[{nw}x{nh} vs {gw}x{gh}] interior_match={interior_match_pct:.2}% ({}/{} >257, max_int_diff={}, max_all_diff={})",
                n_plane.name,
                stats.interior_mismatch_gt_257,
                stats.interior_pixels,
                stats.interior_max_diff,
                stats.all_max_diff,
            );
            assert!(
                interior_match_pct >= 98.5,
                "{name} [{}] interior parity {interior_match_pct:.2}% below 98.5% threshold",
                n_plane.name
            );
        }
    }
    Ok(())
}

#[test]
fn prepared_plates_trace_pixel_and_press_profile_options() -> TestResult {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 30] /Resources << /ExtGState << /OPM1 << /op true /OPM 1 >> >> /ColorSpace << /Spot [/Separation /Brand /DeviceCMYK 5 0 R] >> >> /Contents 4 0 R >>",
    );
    pdf.add_stream(
        4,
        "",
        b"1 0 0 0 k 4 4 20 20 re f q /OPM1 gs 0 1 0 0 k 10 4 14 20 re f /Spot cs 0.5 scn 14 4 10 20 re f Q",
    );
    pdf.add_object(
        5,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 1 1 0] /N 1 >>",
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = PrintDocument::open(Arc::from(pdf.into_bytes()), InspectLimits::default())?;
    let plates = doc.prepare_plates(nz(1)?, nz(72)?)?;
    assert_eq!(plates.width(), 40);
    assert_eq!(plates.height(), 30);
    assert_eq!(plates.plate_count(), 5);

    // Pixel (16, 15) hits all 3 overlapping fills in exact painter order.
    let stack = plates.trace_pixel(16, 15, 16)?;
    assert_eq!(stack.len(), 3);
    assert_eq!(stack[0].color_space_family, "DeviceCMYK");
    assert_eq!(stack[0].mode, PaintMode::Knockout);
    assert_eq!(stack[0].process_cmyk, Some([65_535, 0, 0, 0]));
    assert_eq!(stack[1].color_space_family, "DeviceCMYK");
    assert_eq!(stack[1].mode, PaintMode::Overprint1);
    assert_eq!(stack[1].process_cmyk, Some([0, 65_535, 0, 0]));
    assert_eq!(stack[2].color_space_family, "Separation");
    assert_eq!(stack[2].spot_names, vec!["Brand".to_owned()]);
    assert!(stack[0].operation < stack[1].operation);
    assert!(stack[1].operation < stack[2].operation);

    // Capped max_depth keeps topmost draws in painter order.
    let capped = plates.trace_pixel(16, 15, 2)?;
    assert_eq!(capped.len(), 2);
    assert_eq!(capped[0].operation, stack[1].operation);
    assert_eq!(capped[1].operation, stack[2].operation);

    // Paper pixel has empty draw stack.
    assert!(plates.trace_pixel(1, 1, 16)?.is_empty());

    // Untagged DeviceRGB fails closed without press profile, succeeds with press profile.
    let mut rgb_pdf = PdfBuilder::new();
    rgb_pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    rgb_pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    rgb_pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Resources << >> /Contents 4 0 R >>",
    );
    rgb_pdf.add_stream(4, "", b"1 0 0 rg 2 2 16 16 re f");
    rgb_pdf.finish_classic_xref("/Root 1 0 R");
    let rgb_doc = PrintDocument::open(Arc::from(rgb_pdf.into_bytes()), InspectLimits::default())?;
    assert!(matches!(
        rgb_doc.prepare_plates(nz(1)?, nz(72)?),
        Err(Error::Unsupported(_))
    ));

    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let press = Profile::parse(press_icc, &IccLimits::default())?;
    let opts = NativePlateOptions {
        destination_press_icc: Some(&press),
        ..NativePlateOptions::default()
    };
    let rgb_plates = rgb_doc.prepare_plates_with_options(nz(1)?, nz(72)?, &opts)?;
    let strip = rgb_plates.render_strip(10, 1, None)?;
    // Red converts to nonzero Magenta + Yellow on FOGRA51.
    let m = strip.plane(1).ok_or("missing magenta")?[10];
    let y = strip.plane(2).ok_or("missing yellow")?[10];
    assert!(
        m > 40_000 && y > 40_000,
        "expected strong M+Y for red, got M={m} Y={y}"
    );
    Ok(())
}

#[test]
fn native_separation_output_is_byte_identical_across_threads_and_fails_closed() -> TestResult {
    let dir = tempfile::tempdir()?;
    let input_path = if let Some(ghent_path) =
        common::reference_path("ghent-v50/GWG081_DeviceN-Support_5c_X1a.pdf")
    {
        ghent_path
    } else {
        let p = dir.path().join("analytical.pdf");
        std::fs::write(&p, ANALYTICAL_PDF)?;
        p
    };

    // Run two concurrent separations in parallel threads and assert byte-identical artifacts.
    let out_a = dir.path().join("out-a");
    let out_b = dir.path().join("out-b");
    let (res_a, res_b) = thread::scope(|s| {
        let h1 = s.spawn(|| {
            separate(&SeparationRequest::new(
                &input_path,
                &out_a,
                1,
                72,
                BackendChoice::NativeOnly,
            ))
        });
        let h2 = s.spawn(|| {
            separate(&SeparationRequest::new(
                &input_path,
                &out_b,
                1,
                72,
                BackendChoice::NativeOnly,
            ))
        });
        (h1.join(), h2.join())
    });
    let outcome_a = res_a.map_err(|_| "thread A panicked")??;
    let outcome_b = res_b.map_err(|_| "thread B panicked")??;
    assert_eq!(outcome_a, outcome_b);
    for entry in &outcome_a.report().plates {
        let ha = Sha256::digest(std::fs::read(out_a.join(&entry.file))?);
        let hb = Sha256::digest(std::fs::read(out_b.join(&entry.file))?);
        assert_eq!(
            ha, hb,
            "plate {} differed between parallel runs",
            entry.name
        );
    }
    assert_eq!(
        Sha256::digest(std::fs::read(out_a.join("tac16.png"))?),
        Sha256::digest(std::fs::read(out_b.join("tac16.png"))?)
    );

    // Fail-closed check: untagged DeviceRGB refuses cleanly with zero output directory leakage.
    let mut rgb_pdf = PdfBuilder::new();
    rgb_pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    rgb_pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    rgb_pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 30] /Resources << >> /Contents 4 0 R >>",
    );
    rgb_pdf.add_stream(4, "", b"1 0 0 rg 4 4 20 20 re f");
    rgb_pdf.finish_classic_xref("/Root 1 0 R");
    let rgb_path = dir.path().join("untagged-rgb.pdf");
    std::fs::write(&rgb_path, rgb_pdf.into_bytes())?;
    let bad_out = dir.path().join("refused-out");
    let err = separate(&SeparationRequest::new(
        &rgb_path,
        &bad_out,
        1,
        72,
        BackendChoice::NativeOnly,
    ));
    assert!(matches!(err, Err(SeparationError::Unsupported(_))));
    assert!(
        !bad_out.exists(),
        "refused page must not create output directory"
    );

    // And NativeThenGhostscript falls back cleanly when Ghostscript is available.
    if let Some(gs) = locate_ghostscript() {
        let fb_out = dir.path().join("fallback-out");
        let fb = separate(&SeparationRequest::new(
            &rgb_path,
            &fb_out,
            1,
            72,
            BackendChoice::NativeThenGhostscript { executable: gs },
        ))?;
        assert_eq!(fb.backend(), Backend::Ghostscript);
        assert!(matches!(
            fb.reason(),
            Some(FallbackReason::NativeUnsupported(_))
        ));
    }
    Ok(())
}
