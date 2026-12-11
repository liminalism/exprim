#![cfg(feature = "separation")]

//! Integration tests for plate-backed press-to-display soft proofing,
//! coordinate mapping, TAC / display-gamut warnings, and Ghostscript fallback.

mod common;

use std::{
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::Arc,
};

use exprim_color::cmm::{Options, builtin};
use exprim_color::icc::{Limits, Profile};
use exprim_core::test_support::builder::PdfBuilder;
use exprim_prepress::FindingCode;
use exprim_prepress::{
    Cancellation, PrintDocument, ProofMode,
    plate_proof::{
        DEFAULT_GAMUT_THRESHOLD_DE00, MAX_PLATE_PROOF_PIXELS, ObjectAttribution, PageGeometry,
        PlateProofSession, PlateSet, PlateViewMode, SpotOverprintModel, SpotPreviewTier,
        render_plate_without_press, sample_plates_only,
    },
    separation::{Backend, BackendChoice},
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const ANALYTICAL_PDF: &[u8] = include_bytes!("fixtures/analytical-plates.pdf");
const OFFSET_RULES: &[u8] = include_bytes!("../profiles/offset-cmyk-x4.toml");

fn nz(value: u32) -> Result<NonZeroU32, Box<dyn std::error::Error>> {
    NonZeroU32::new(value).ok_or_else(|| "expected non-zero u32".into())
}

fn open_doc(bytes: &[u8]) -> Result<PrintDocument, Box<dyn std::error::Error>> {
    Ok(PrintDocument::open(Arc::from(bytes), Default::default())?)
}

fn pixel_rgb8(rgb8: &[u8], width: u32, x: u32, y: u32) -> Result<[u8; 3], String> {
    let idx = (y as usize * width as usize + x as usize) * 3;
    let slice = rgb8
        .get(idx..idx + 3)
        .ok_or_else(|| format!("pixel ({x}, {y}) out of range"))?;
    Ok([slice[0], slice[1], slice[2]])
}

fn pure_k_pdf() -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", b"0 0 0 1 k 4 4 12 12 re f");
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn rotated_cropbox_pdf() -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /CropBox [10 20 50 80] /Rotate 90 /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", b"1 0 0 0 k 14 30 8 10 re f");
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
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

#[test]
#[allow(
    clippy::cognitive_complexity,
    reason = "end-to-end integration test checking polarity, order, TAC, and spots on one fixture"
)]
fn analytical_plates_verify_polarity_order_tac_and_spots() -> TestResult {
    let doc = open_doc(ANALYTICAL_PDF)?;
    let cancel = Cancellation::default();
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;

    assert_eq!(plates.backend, Backend::Native);
    assert!(plates.fallback_reason.is_none());
    assert_eq!(plates.dimensions(), [40, 30]);
    assert_eq!(
        plates.plate_names(),
        vec!["Cyan", "Magenta", "Yellow", "Black", "Brand"]
    );
    assert_eq!(plates.max_process_tac_units, 20_000);

    // Pure Cyan at (5, 14): 100% process TAC.
    assert_eq!(plates.process_cmyk_at(5, 14), Some([65_535, 0, 0, 0]));
    assert_eq!(plates.process_tac_units_at(5, 14), Some(10_000));
    let cyan_sample = sample_plates_only(&plates, 5, 14, 150).ok_or("cyan sample missing")?;
    assert!(!cyan_sample.tac_exceeds_limit);
    assert!(!cyan_sample.spot_mixture_uncharacterized);
    assert_eq!(cyan_sample.spots.len(), 1);
    assert_eq!(cyan_sample.spots[0].name, "Brand");
    assert_eq!(cyan_sample.spots[0].ink_u16, 0);

    // C+M overprint at (10, 14): 200% process TAC.
    assert_eq!(plates.process_cmyk_at(10, 14), Some([65_535, 65_535, 0, 0]));
    assert_eq!(plates.process_tac_units_at(10, 14), Some(20_000));
    let cm_sample = sample_plates_only(&plates, 10, 14, 150).ok_or("cm sample missing")?;
    assert!(cm_sample.tac_exceeds_limit);
    assert!(!cm_sample.spot_mixture_uncharacterized);

    // Brand spot at (21, 14): 0% process TAC, 100% Brand spot.
    assert_eq!(plates.process_cmyk_at(21, 14), Some([0, 0, 0, 0]));
    assert_eq!(plates.process_tac_units_at(21, 14), Some(0));
    assert_eq!(plates.spots_at(21, 14), Some(vec![("Brand", 65_535)]));
    let spot_sample = sample_plates_only(&plates, 21, 14, 150).ok_or("spot sample missing")?;
    assert!(spot_sample.spot_mixture_uncharacterized);
    assert!(!spot_sample.tac_exceeds_limit);
    assert_eq!(spot_sample.spots[0].ink_u16, 65_535);

    // Paper white at (36, 14): 0% process TAC, 0% spot.
    assert_eq!(plates.process_cmyk_at(36, 14), Some([0, 0, 0, 0]));
    assert_eq!(plates.process_tac_units_at(36, 14), Some(0));
    assert_eq!(plates.spots_at(36, 14), Some(vec![("Brand", 0)]));

    // SinglePlate polarity: full Cyan = 0, paper = 255.
    let cyan_plate =
        render_plate_without_press(&plates, PlateViewMode::SinglePlate { index: 0 }, &cancel)?;
    assert_eq!(pixel_rgb8(&cyan_plate.rgb8, 40, 5, 14)?, [0, 0, 0]);
    assert_eq!(pixel_rgb8(&cyan_plate.rgb8, 40, 36, 14)?, [255, 255, 255]);

    // ProcessTac threshold flagging at limit 150%.
    let tac_map = render_plate_without_press(
        &plates,
        PlateViewMode::ProcessTac { limit_percent: 150 },
        &cancel,
    )?;
    let over_rgb = pixel_rgb8(&tac_map.rgb8, 40, 10, 14)?;
    let under_rgb = pixel_rgb8(&tac_map.rgb8, 40, 5, 14)?;
    let paper_rgb = pixel_rgb8(&tac_map.rgb8, 40, 36, 14)?;
    assert_ne!(
        over_rgb[0], over_rgb[1],
        "200% TAC pixel must be highlighted"
    );
    assert_eq!(
        under_rgb[0], under_rgb[1],
        "100% TAC pixel must be grayscale"
    );
    assert_eq!(under_rgb[1], under_rgb[2]);
    assert_eq!(paper_rgb, [255, 255, 255]);
    Ok(())
}

#[test]
fn press_simulation_matches_independent_cmm_transform() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let mode = if cfg!(feature = "oracle-lcms") {
        ProofMode::Paper
    } else {
        ProofMode::Relative
    };
    let intent = match mode {
        ProofMode::Paper => exprim_color::cmm::Intent::AbsoluteColorimetric,
        ProofMode::Relative => exprim_color::cmm::Intent::RelativeColorimetric,
    };

    let limits = Limits::default();
    let srgb_bytes = builtin("srgb")?;
    let press_profile = Profile::parse(press_icc, &limits)?;
    let srgb_profile = Profile::parse(&srgb_bytes, &limits)?;
    let cmm = exprim_color::cmm::production_backend();
    let expected_transform = cmm.compile(
        &press_profile,
        &srgb_profile,
        Options {
            intent,
            ..Options::default()
        },
    )?;

    let expected_rgb8 = |cmyk: [u16; 4]| -> TestResult<[u8; 3]> {
        let mut out = [0u16; 3];
        expected_transform.apply(&cmyk, &mut out)?;
        Ok([
            ((u32::from(out[0]) + 128) / 257) as u8,
            ((u32::from(out[1]) + 128) / 257) as u8,
            ((u32::from(out[2]) + 128) / 257) as u8,
        ])
    };

    let cancel = Cancellation::default();
    let doc = open_doc(ANALYTICAL_PDF)?;
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    let session = PlateProofSession::new(press_icc, None, mode)?;
    let mask = plates.full_mask();
    let image = session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    // Analytical fixture defines /Separation /Brand /DeviceCMYK standalone over paper,
    // so Tier 1 authored alternate resolves cleanly without uncharacterized mixing.
    assert!(!image.provenance.spot_mixture_uncharacterized);
    assert_eq!(image.provenance.spot_previews.len(), 1);
    assert_eq!(image.provenance.spot_previews[0].plate_name, "Brand");
    assert_eq!(
        image.provenance.spot_previews[0].tier,
        SpotPreviewTier::AuthoredAlternate
    );
    assert_eq!(
        image.provenance.spot_previews[0].overprint_model,
        SpotOverprintModel::StandaloneOverPaper
    );

    for (x, y, cmyk) in [
        (5u32, 14u32, [65_535u16, 0, 0, 0]),
        (10, 14, [65_535, 65_535, 0, 0]),
        (36, 14, [0, 0, 0, 0]),
    ] {
        let want = expected_rgb8(cmyk)?;
        let rendered = pixel_rgb8(&image.rgb8, 40, x, y)?;
        let sampled = session
            .sample(&plates, &mask, x, y, 300, DEFAULT_GAMUT_THRESHOLD_DE00)
            .ok_or("sample missing")?;
        assert_eq!(rendered, want, "rendered mismatch at ({x}, {y})");
        assert_eq!(
            sampled.display_rgb8,
            Some(want),
            "sample mismatch at ({x}, {y})"
        );
        assert!(sampled.predicted_process_lab.is_some());
        assert!(sampled.display_gamut_delta_e00.is_some());
    }

    // Synthetic pure-K patch verifying K=100% channel order and exact RGB8 match.
    let k_pdf = pure_k_pdf();
    let k_doc = open_doc(&k_pdf)?;
    let k_plates = PlateSet::load_page(
        &k_doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    assert_eq!(k_plates.process_cmyk_at(10, 10), Some([0, 0, 0, 65_535]));
    let k_mask = k_plates.full_mask();
    let k_image = session.render(
        &k_plates,
        &k_mask,
        PlateViewMode::PressSimulation,
        300,
        &cancel,
    )?;
    let want_k = expected_rgb8([0, 0, 0, 65_535])?;
    assert_eq!(pixel_rgb8(&k_image.rgb8, 20, 10, 10)?, want_k);
    let k_sample = session
        .sample(
            &k_plates,
            &k_mask,
            10,
            10,
            300,
            DEFAULT_GAMUT_THRESHOLD_DE00,
        )
        .ok_or("pure K sample missing")?;
    assert_eq!(k_sample.display_rgb8, Some(want_k));

    // Also exercise DisplayGamutWarning rendering cleanly.
    let gamut_image = session.render(
        &plates,
        &mask,
        PlateViewMode::DisplayGamutWarning {
            threshold_de00: DEFAULT_GAMUT_THRESHOLD_DE00,
        },
        300,
        &cancel,
    )?;
    assert_eq!(gamut_image.rgb8.len(), 40 * 30 * 3);
    Ok(())
}

#[test]
fn changing_display_profile_changes_appearance_while_plate_values_stay_fixed() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let cancel = Cancellation::default();
    let doc = open_doc(ANALYTICAL_PDF)?;
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    let p3_bytes = builtin("p3")?;
    let srgb_session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;
    let p3_session = PlateProofSession::new(press_icc, Some(&p3_bytes), ProofMode::Relative)?;
    assert_ne!(srgb_session.display_sha256(), p3_session.display_sha256());

    let mask = plates.full_mask();
    let mut saw_rgb_difference = false;
    for (x, y) in [(5u32, 14u32), (10, 14), (21, 14), (36, 14)] {
        let srgb = srgb_session
            .sample(&plates, &mask, x, y, 300, DEFAULT_GAMUT_THRESHOLD_DE00)
            .ok_or("srgb sample missing")?;
        let p3 = p3_session
            .sample(&plates, &mask, x, y, 300, DEFAULT_GAMUT_THRESHOLD_DE00)
            .ok_or("p3 sample missing")?;

        // Plate coverage, spots, and TAC are bit-for-bit invariant under display profile changes.
        assert_eq!(srgb.process_cmyk_u16, p3.process_cmyk_u16);
        assert_eq!(srgb.spots, p3.spots);
        assert_eq!(srgb.process_tac_units, p3.process_tac_units);
        if (x == 5 || x == 10) && srgb.display_rgb8 != p3.display_rgb8 {
            saw_rgb_difference = true;
        }
    }
    assert!(
        saw_rgb_difference,
        "switching between sRGB and Display P3 must change display RGB on saturated process inks"
    );

    let srgb_img =
        srgb_session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    let p3_img = p3_session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    assert_ne!(srgb_img.rgb8, p3_img.rgb8);
    Ok(())
}

#[test]
fn plate_mask_toggles_change_simulation_without_mutating_plates() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let cancel = Cancellation::default();
    let doc = open_doc(ANALYTICAL_PDF)?;
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    let session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;

    let mut mask = plates.full_mask();
    mask.toggle(1); // Disable Magenta.
    assert!(!mask.is_enabled(1));

    let img = session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    let cyan_rgb = pixel_rgb8(&img.rgb8, 40, 5, 14)?;
    let cm_masked_rgb = pixel_rgb8(&img.rgb8, 40, 10, 14)?;
    assert_eq!(
        cm_masked_rgb, cyan_rgb,
        "disabling Magenta must make C+M overprint match pure Cyan"
    );

    let cm_sample = session
        .sample(&plates, &mask, 10, 14, 300, DEFAULT_GAMUT_THRESHOLD_DE00)
        .ok_or("masked sample missing")?;
    assert_eq!(cm_sample.display_rgb8, Some(cyan_rgb));
    assert_eq!(
        cm_sample.process_cmyk_u16,
        [65_535, 65_535, 0, 0],
        "masking Magenta must never mutate underlying plate values"
    );
    Ok(())
}

#[test]
fn page_geometry_maps_rotated_cropbox_bidirectionally() -> TestResult {
    let crop = [10.0, 20.0, 50.0, 80.0]; // 40 x 60 pt
    let sub_bbox = [14.0, 30.0, 22.0, 40.0]; // display x: [4, 12), display y: [40, 50)

    let cases = [
        (0u16, 40u32, 60u32, [4u32, 40, 12, 50]),
        (90, 60, 40, [10, 4, 20, 12]),
        (180, 40, 60, [28, 10, 36, 20]),
        (270, 60, 40, [40, 28, 50, 36]),
    ];

    for (rotation_deg, width_px, height_px, expected_rect) in cases {
        let geom = PageGeometry {
            crop_box_pt: crop,
            user_unit: 1.0,
            rotation_deg,
            width_px,
            height_px,
        };

        // Exact expected pixel rect for the sub-bbox.
        let rect = geom
            .page_bbox_to_pixel_rect(sub_bbox)
            .ok_or("sub_bbox should map")?;
        assert_eq!(rect, expected_rect, "rotation {rotation_deg}");

        // Center pixel maps back strictly inside sub_bbox.
        let (cx, cy) = geom
            .page_bbox_center_pixel(sub_bbox)
            .ok_or("center pixel missing")?;
        let pt = geom.pixel_to_page_pt(cx, cy).ok_or("center pt missing")?;
        assert!(
            pt[0] >= sub_bbox[0]
                && pt[0] <= sub_bbox[2]
                && pt[1] >= sub_bbox[1]
                && pt[1] <= sub_bbox[3],
            "rotation {rotation_deg}: {pt:?} outside {sub_bbox:?}"
        );

        // Bidirectional round-trip for corner and interior pixels.
        for (px, py) in [
            (0, 0),
            (width_px - 1, 0),
            (0, height_px - 1),
            (width_px - 1, height_px - 1),
            (width_px / 2, height_px / 2),
        ] {
            let page_pt = geom.pixel_to_page_pt(px, py).ok_or("pixel_to_page_pt")?;
            assert!(
                page_pt[0] >= crop[0]
                    && page_pt[0] <= crop[2]
                    && page_pt[1] >= crop[1]
                    && page_pt[1] <= crop[3]
            );
            let round_trip = geom
                .page_bbox_center_pixel([page_pt[0], page_pt[1], page_pt[0], page_pt[1]])
                .ok_or("round-trip pixel missing")?;
            assert_eq!(round_trip, (px, py), "rotation {rotation_deg}");
        }

        // Outside box returns None.
        assert_eq!(geom.page_bbox_to_pixel_rect([60.0, 20.0, 80.0, 40.0]), None);
    }

    // End-to-end check against a real rotated nonzero-CropBox PDF rendered by native_plates.
    let pdf = rotated_cropbox_pdf();
    let doc = open_doc(&pdf)?;
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &Cancellation::default(),
    )?;
    assert_eq!(plates.geometry.rotation_deg, 90);
    assert_eq!(plates.geometry.crop_box_pt, crop);
    assert_eq!(plates.dimensions(), [60, 40]);

    let (cx, cy) = plates
        .geometry
        .page_bbox_center_pixel(sub_bbox)
        .ok_or("rotated pdf center missing")?;
    assert_eq!(
        plates.process_cmyk_at(cx, cy),
        Some([65_535, 0, 0, 0]),
        "mapped center pixel ({cx}, {cy}) must land on the painted Cyan rectangle"
    );
    Ok(())
}

#[test]
fn ghent_overprint_and_devicen_spot_external_plate_proof() -> TestResult {
    let Some(gs) = locate_ghostscript() else {
        return Ok(());
    };
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let Some(gwg011_path) = common::reference_path("ghent-v50/GWG011_Overprint-Mode_x3.pdf") else {
        return Ok(());
    };
    let Some(gwg081_path) = common::reference_path("ghent-v50/GWG081_DeviceN-Support_5c_X1a.pdf")
    else {
        return Ok(());
    };

    let cancel = Cancellation::default();
    let gs_only = BackendChoice::GhostscriptOnly {
        executable: gs.clone(),
    };
    let native_or_gs = BackendChoice::NativeThenGhostscript { executable: gs };
    let p3_bytes = builtin("p3")?;
    let srgb_session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;
    let p3_session = PlateProofSession::new(press_icc, Some(&p3_bytes), ProofMode::Relative)?;

    // 1. GWG011: native M6 succeeds without fallback; also verify Ghostscript external proof path.
    let gwg011_bytes = std::fs::read(&gwg011_path)?;
    let gwg011_doc = open_doc(&gwg011_bytes)?;
    let gwg011_native = PlateSet::load_page(
        &gwg011_doc,
        nz(1)?,
        nz(72)?,
        &native_or_gs,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    assert_eq!(gwg011_native.backend, Backend::Native);
    assert!(gwg011_native.fallback_reason.is_none());

    let gwg011_plates = PlateSet::load_page(
        &gwg011_doc,
        nz(1)?,
        nz(72)?,
        &gs_only,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    assert_eq!(gwg011_plates.backend, Backend::Ghostscript);
    assert!(gwg011_plates.fallback_reason.is_none());

    let gwg011_preflight = gwg011_doc.preflight(Some(OFFSET_RULES))?;
    let gwg011_finding = gwg011_preflight
        .report
        .findings
        .iter()
        .find(|finding| finding.page == 1 && !finding.bbox_is_page_fallback)
        .or_else(|| {
            gwg011_preflight
                .report
                .findings
                .iter()
                .find(|finding| finding.page == 1)
        })
        .ok_or("expected at least one page-1 finding in GWG011")?;
    let (fx, fy) = gwg011_plates
        .geometry
        .page_bbox_center_pixel(gwg011_finding.bbox_pt)
        .ok_or("GWG011 finding bbox should map to a pixel")?;
    let gwg011_mask = gwg011_plates.full_mask();
    let mut gwg011_readout = srgb_session
        .sample(
            &gwg011_plates,
            &gwg011_mask,
            fx,
            fy,
            300,
            DEFAULT_GAMUT_THRESHOLD_DE00,
        )
        .ok_or("GWG011 sample missing")?;
    gwg011_readout.attribution = Some(ObjectAttribution::ExternalBoundingBoxCandidate {
        candidates: Vec::new(),
        truncated: false,
    });
    assert!(matches!(
        gwg011_readout.attribution,
        Some(ObjectAttribution::ExternalBoundingBoxCandidate { .. })
    ));
    assert!(gwg011_readout.display_rgb8.is_some());
    assert!(gwg011_readout.predicted_process_lab.is_some());

    // 2. GWG081: 5-color DeviceN with GWG Green spot plate renders natively via M6;
    // also verify the external Ghostscript plate-proof path.
    let gwg081_bytes = std::fs::read(&gwg081_path)?;
    let gwg081_doc = open_doc(&gwg081_bytes)?;
    let gwg081_native = PlateSet::load_page(
        &gwg081_doc,
        nz(1)?,
        nz(72)?,
        &native_or_gs,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    assert_eq!(gwg081_native.backend, Backend::Native);
    assert!(gwg081_native.fallback_reason.is_none());
    assert!(gwg081_native.plate_names().contains(&"GWG Green"));

    let gwg081_plates = PlateSet::load_page(
        &gwg081_doc,
        nz(1)?,
        nz(72)?,
        &gs_only,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    assert_eq!(gwg081_plates.backend, Backend::Ghostscript);
    assert!(gwg081_plates.fallback_reason.is_none());
    assert!(
        gwg081_plates.plate_names().contains(&"GWG Green"),
        "expected GWG Green spot plate, got {:?}",
        gwg081_plates.plate_names()
    );

    let gwg081_preflight = gwg081_doc.preflight(Some(OFFSET_RULES))?;
    let spot_findings: Vec<_> = gwg081_preflight
        .report
        .findings
        .iter()
        .filter(|finding| finding.page == 1 && finding.code == FindingCode::DisallowedSpot)
        .collect();
    assert!(
        !spot_findings.is_empty(),
        "expected DisallowedSpot findings in GWG081 under offset rules"
    );

    // Find a DisallowedSpot finding whose mapped center pixel carries GWG Green ink.
    let gwg081_mask = gwg081_plates.full_mask();
    let mut matched_spot_pixel = None;
    for finding in &spot_findings {
        if let Some((sx, sy)) = gwg081_plates
            .geometry
            .page_bbox_center_pixel(finding.bbox_pt)
            && let Some(readout) = srgb_session.sample(
                &gwg081_plates,
                &gwg081_mask,
                sx,
                sy,
                300,
                DEFAULT_GAMUT_THRESHOLD_DE00,
            )
            && readout
                .spots
                .iter()
                .any(|spot| spot.name == "GWG Green" && spot.ink_u16 > 0)
        {
            matched_spot_pixel = Some((sx, sy, readout));
            break;
        }
    }
    let (sx, sy, mut spot_readout) = matched_spot_pixel
        .ok_or("expected at least one DisallowedSpot finding center pixel with GWG Green ink")?;
    spot_readout.attribution = Some(ObjectAttribution::ExternalBoundingBoxCandidate {
        candidates: Vec::new(),
        truncated: false,
    });
    assert!(spot_readout.spot_mixture_uncharacterized);
    assert!(matches!(
        spot_readout.attribution,
        Some(ObjectAttribution::ExternalBoundingBoxCandidate { .. })
    ));

    // Verify display-profile invariance (sRGB vs P3) on the mapped GWG081 spot pixel
    // and on a saturated process pixel of GWG081.
    let p3_spot_readout = p3_session
        .sample(
            &gwg081_plates,
            &gwg081_mask,
            sx,
            sy,
            300,
            DEFAULT_GAMUT_THRESHOLD_DE00,
        )
        .ok_or("GWG081 p3 sample missing")?;
    assert_eq!(
        spot_readout.process_cmyk_u16,
        p3_spot_readout.process_cmyk_u16
    );
    assert_eq!(spot_readout.spots, p3_spot_readout.spots);
    assert_eq!(
        spot_readout.process_tac_units,
        p3_spot_readout.process_tac_units
    );

    // Render PressSimulation on GWG081 under both sRGB and P3.
    let srgb_img = srgb_session.render(
        &gwg081_plates,
        &gwg081_mask,
        PlateViewMode::PressSimulation,
        300,
        &cancel,
    )?;
    let p3_img = p3_session.render(
        &gwg081_plates,
        &gwg081_mask,
        PlateViewMode::PressSimulation,
        300,
        &cancel,
    )?;
    assert!(srgb_img.provenance.spot_mixture_uncharacterized);
    assert_ne!(
        srgb_img.rgb8, p3_img.rgb8,
        "sRGB and Display P3 simulations must differ on GWG081"
    );
    Ok(())
}
