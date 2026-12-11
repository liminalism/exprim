#![cfg(feature = "separation")]

//! Integration tests for Track D Tiers 1–2 provenance-labeled spot previews:
//! - Tier 1: PDF `/Separation` and `/DeviceN` alternate spaces (`DeviceCMYK`,
//!   `Lab`, `ICCBased`, `CalRGB`, `DeviceRGB`), `/Attributes /Colorants`
//!   override, conflict warnings, and multiplicative XYZ overprint flagging.
//! - Tier 2: ICC `namedColor2Type` (`ncl2`) spot libraries, Tier 2 > Tier 1
//!   precedence, opt-in `PreferAuthoredAlternate`, strict coated/uncoated
//!   suffix matching, and linear XYZ tint ramp notes.
//! - Fallback: Raw synthetic `PlateSet` without authored alternate or `ncl2`
//!   degrades cleanly to `UncharacterizedFallback`.

mod common;

use std::{collections::BTreeMap, num::NonZeroU32, sync::Arc};

use exprim_color::cmm::{Intent, Options, builtin};
use exprim_color::icc::{Limits, Profile, Signature};
use exprim_core::test_support::builder::PdfBuilder;
use exprim_prepress::{
    Cancellation, PrintDocument, ProofMode, SourceIdentity,
    plate_proof::{
        DEFAULT_GAMUT_THRESHOLD_DE00, MAX_PLATE_PROOF_PIXELS, NamedColorLibrary, PageGeometry,
        PlatePlane, PlateProofSession, PlateSet, PlateViewMode, SpotOverprintModel,
        SpotPreviewPolicy, SpotPreviewTier,
    },
    separation::{Backend, BackendChoice, PlateKind},
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn nz(value: u32) -> TestResult<NonZeroU32> {
    NonZeroU32::new(value).ok_or_else(|| "expected non-zero u32".into())
}

fn open_doc(bytes: &[u8]) -> TestResult<PrintDocument> {
    Ok(PrintDocument::open(Arc::from(bytes), Default::default())?)
}

fn pixel_rgb8(rgb8: &[u8], width: u32, x: u32, y: u32) -> TestResult<[u8; 3]> {
    let idx = (y as usize * width as usize + x as usize) * 3;
    let slice = rgb8
        .get(idx..idx + 3)
        .ok_or_else(|| format!("pixel ({x}, {y}) out of range"))?;
    Ok([slice[0], slice[1], slice[2]])
}

fn rgb16_to_rgb8(rgb: [u16; 3]) -> [u8; 3] {
    [
        ((u32::from(rgb[0]) + 128) / 257) as u8,
        ((u32::from(rgb[1]) + 128) / 257) as u8,
        ((u32::from(rgb[2]) + 128) / 257) as u8,
    ]
}

fn assert_rgb8_close(actual: [u8; 3], expected: [u8; 3], max_diff: u8, context: &str) {
    for ch in 0..3 {
        assert!(
            actual[ch].abs_diff(expected[ch]) <= max_diff,
            "{context}: channel {ch} actual={actual:?} expected={expected:?} (tol={max_diff})"
        );
    }
}

fn write_u32(buf: &mut [u8], offset: usize, value: u32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn fixed_name(text: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = text.as_bytes();
    let len = bytes.len().min(31);
    out[..len].copy_from_slice(&bytes[..len]);
    out
}

fn encode_v4_lab16(l: f64, a: f64, b: f64) -> [u16; 3] {
    [
        ((l.clamp(0.0, 100.0) / 100.0) * 65_535.0).round() as u16,
        ((a.clamp(-128.0, 127.0) + 128.0) * 257.0).round() as u16,
        ((b.clamp(-128.0, 127.0) + 128.0) * 257.0).round() as u16,
    ]
}

fn build_ncl2_icc(
    pcs: Signature,
    prefix: &str,
    suffix: &str,
    entries: &[(&str, [u16; 3])],
) -> Vec<u8> {
    let mut tag = Vec::new();
    tag.extend_from_slice(b"ncl2");
    tag.extend_from_slice(&[0u8; 4]);
    tag.extend_from_slice(&0u32.to_be_bytes());
    tag.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    tag.extend_from_slice(&0u32.to_be_bytes()); // device_coords = 0
    tag.extend_from_slice(&fixed_name(prefix));
    tag.extend_from_slice(&fixed_name(suffix));
    for &(root, coords) in entries {
        tag.extend_from_slice(&fixed_name(root));
        for ch in coords {
            tag.extend_from_slice(&ch.to_be_bytes());
        }
    }

    let table_end = 132 + 12;
    let mut payload = tag.clone();
    payload.resize(payload.len().next_multiple_of(4), 0);
    let mut bytes = vec![0u8; table_end];
    bytes[8] = 4;
    bytes[12..16].copy_from_slice(b"nmcl");
    bytes[16..20].copy_from_slice(b"CMYK");
    bytes[20..24].copy_from_slice(&pcs);
    bytes[36..40].copy_from_slice(b"acsp");
    write_u32(&mut bytes, 0, (table_end + payload.len()) as u32);
    write_u32(&mut bytes, 128, 1);
    bytes[132..136].copy_from_slice(b"ncl2");
    write_u32(&mut bytes, 136, table_end as u32);
    write_u32(&mut bytes, 140, tag.len() as u32);
    bytes.extend_from_slice(&payload);
    bytes
}

fn reflex_blue_separation_pdf(with_yellow_overprint: bool) -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 20] /Contents 4 0 R \
         /Resources << /ExtGState << /OP << /Type /ExtGState /op true /OP true /OPM 1 >> >> \
         /ColorSpace << /Blue [/Separation /PANTONE#20Reflex#20Blue#20C /DeviceCMYK 5 0 R] >> >> >>",
    );
    let stream = if with_yellow_overprint {
        // Left (2..18): standalone Reflex Blue.
        // Right (20..36): 50% Yellow base + overprinted 100% Reflex Blue.
        b"/Blue cs 1 scn 2 2 16 16 re f \
          0 0 0.5 0 k 20 2 16 16 re f \
          /OP gs /Blue cs 1 scn 20 2 16 16 re f"
            .as_slice()
    } else {
        b"/Blue cs 1 scn 4 4 16 12 re f".as_slice()
    };
    pdf.add_stream(4, "", stream);
    // Reflex Blue CMYK alternate: C=1.0, M=0.72, Y=0.0, K=0.06
    pdf.add_object(
        5,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [1 0.72 0 0.06] /N 1 >>",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn lab_and_icc_separation_pdf(srgb_icc: &[u8]) -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 20] /Contents 4 0 R \
         /Resources << /ColorSpace << \
           /SpotLab [/Separation /LabGreen [/Lab << /WhitePoint [0.9642 1.0 0.8249] /Range [-128 127 -128 127] >>] 5 0 R] \
           /SpotIcc [/Separation /IccBlue [/ICCBased 6 0 R] 7 0 R] \
         >> >> >>",
    );
    pdf.add_stream(
        4,
        "",
        b"/SpotLab cs 1 scn 2 2 14 14 re f /SpotIcc cs 1 scn 20 2 14 14 re f",
    );
    // Lab green: L*=55, a*=-55, b*=35 at t=1; paper white L*=100, a*=0, b*=0 at t=0.
    pdf.add_object(
        5,
        "<< /FunctionType 2 /Domain [0 1] /C0 [100 0 0] /C1 [55 -55 35] /N 1 >>",
    );
    pdf.add_stream(6, "/N 3", srgb_icc);
    // sRGB blue: [0.1, 0.25, 0.9] at t=1; white [1, 1, 1] at t=0.
    pdf.add_object(
        7,
        "<< /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [0.1 0.25 0.9] /N 1 >>",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn devicen_spot_pdf(with_colorants_override: bool) -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    let cs_def = if with_colorants_override {
        // DeviceN tint maps SpotRed to yellow (Y=1), but /Attributes /Colorants
        // overrides SpotRed with vivid red (M=1, Y=1) per ISO 32000-1 §8.6.6.5.
        "[/DeviceN [/Cyan /SpotRed] /DeviceCMYK 5 0 R << /Colorants << /SpotRed [/Separation /SpotRed /DeviceCMYK 6 0 R] >> >>]"
    } else {
        // Without /Attributes /Colorants, projection of DeviceN tint maps SpotRed to M=1, Y=1.
        "[/DeviceN [/Cyan /SpotRed] /DeviceCMYK 5 0 R]"
    };
    pdf.add_object(
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 30 20] /Contents 4 0 R \
             /Resources << /ColorSpace << /DN {cs_def} >> >> >>"
        ),
    );
    // Paint pure SpotRed (0 Cyan, 1 SpotRed).
    pdf.add_stream(4, "", b"/DN cs 0 1 scn 4 4 16 12 re f");
    if with_colorants_override {
        // Type 4 PS: (c, s) -> (c, 0, s, 0)
        pdf.add_stream(
            5,
            "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1 0 1]",
            b"{ 0 exch 0 }",
        );
        // Override /Separation /SpotRed: t -> (0, t, t, 0)
        pdf.add_object(
            6,
            "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 1 1 0] /N 1 >>",
        );
    } else {
        // Type 4 PS: (c, s) -> (c, s, s, 0)
        pdf.add_stream(
            5,
            "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1 0 1]",
            b"{ dup 0 }",
        );
    }
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn conflicting_spot_pdf() -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 20] /Contents 4 0 R \
         /Resources << /ColorSpace << \
           /First [/Separation /BrandConflict [/Lab << /WhitePoint [0.9642 1.0 0.8249] >>] 5 0 R] \
           /Second [/Separation /BrandConflict [/Lab << /WhitePoint [0.9642 1.0 0.8249] >>] 6 0 R] \
         >> >> >>",
    );
    pdf.add_stream(
        4,
        "",
        b"/First cs 1 scn 2 2 14 14 re f /Second cs 1 scn 20 2 14 14 re f",
    );
    // First is blue (L*=30, a*=20, b*=-60); second is red (L*=50, a*=70, b*=50).
    pdf.add_object(
        5,
        "<< /FunctionType 2 /Domain [0 1] /C0 [100 0 0] /C1 [30 20 -60] /N 1 >>",
    );
    pdf.add_object(
        6,
        "<< /FunctionType 2 /Domain [0 1] /C0 [100 0 0] /C1 [50 70 50] /N 1 >>",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

#[test]
fn tier1_reflex_blue_cmyk_alternate_renders_calibrated_blue_and_flags_overprint() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let cancel = Cancellation::default();
    let pdf = reflex_blue_separation_pdf(true);
    let doc = open_doc(&pdf)?;
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    assert!(plates.authored_spots.contains_key("PANTONE Reflex Blue C"));

    let session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;
    let mask = plates.full_mask();
    let image = session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;

    // Expected direct CMM evaluation of Reflex Blue CMYK alternate [1, 0.72, 0, 0.06].
    let limits = Limits::default();
    let press_profile = Profile::parse(press_icc, &limits)?;
    let srgb_bytes = builtin("srgb")?;
    let srgb_profile = Profile::parse(&srgb_bytes, &limits)?;
    let cmm = exprim_color::cmm::production_backend();
    let press_to_srgb = cmm.compile(
        &press_profile,
        &srgb_profile,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        },
    )?;
    let cmyk_blue = [
        65_535u16,
        (0.72 * 65_535.0_f64).round() as u16,
        0,
        (0.06 * 65_535.0_f64).round() as u16,
    ];
    let mut expected_rgb16 = [0u16; 3];
    press_to_srgb.apply(&cmyk_blue, &mut expected_rgb16)?;
    let expected_blue = rgb16_to_rgb8(expected_rgb16);

    // 1. Standalone Reflex Blue pixel at (10, 10): renders calibrated blue (B > R and B > G),
    // matches direct CMM within ±1 RGB8 code, and is honestly marked characterized.
    let rendered_standalone = pixel_rgb8(&image.rgb8, 40, 10, 10)?;
    assert_rgb8_close(
        rendered_standalone,
        expected_blue,
        1,
        "standalone Reflex Blue",
    );
    assert!(
        rendered_standalone[2] > rendered_standalone[0] + 60
            && rendered_standalone[2] > rendered_standalone[1] + 40,
        "Reflex Blue must render clearly blue, not FNV palette: {rendered_standalone:?}"
    );
    let standalone_sample = session
        .sample(&plates, &mask, 10, 10, 300, DEFAULT_GAMUT_THRESHOLD_DE00)
        .ok_or("standalone sample missing")?;
    assert_eq!(standalone_sample.display_rgb8, Some(rendered_standalone));
    assert!(!standalone_sample.spot_mixture_uncharacterized);
    assert_eq!(
        standalone_sample.spot_overprint_model,
        Some(SpotOverprintModel::StandaloneOverPaper)
    );
    assert_eq!(
        standalone_sample.spots[0].preview_tier,
        SpotPreviewTier::AuthoredAlternate
    );
    assert!(
        standalone_sample.spots[0]
            .predicted_standalone_lab
            .is_some()
    );

    // 2. Reflex Blue over 50% Yellow at (28, 10): must flag ApproximateOverprint and
    // spot_mixture_uncharacterized = true, and shift toward green/darker relative to
    // standalone blue (blue channel absorbed by yellow).
    let rendered_overprint = pixel_rgb8(&image.rgb8, 40, 28, 10)?;
    let overprint_sample = session
        .sample(&plates, &mask, 28, 10, 300, DEFAULT_GAMUT_THRESHOLD_DE00)
        .ok_or("overprint sample missing")?;
    assert_eq!(overprint_sample.display_rgb8, Some(rendered_overprint));
    assert!(overprint_sample.spot_mixture_uncharacterized);
    assert_eq!(
        overprint_sample.spot_overprint_model,
        Some(SpotOverprintModel::ApproximateOverprint)
    );
    assert!(
        rendered_overprint[2] < rendered_standalone[2],
        "50% yellow overprint should absorb blue relative to standalone blue: overprint={rendered_overprint:?} standalone={rendered_standalone:?}"
    );

    // 3. Page provenance must report ApproximateOverprint and spot_mixture_uncharacterized = true
    // because the right rectangle overlaps 50% Yellow.
    assert!(image.provenance.spot_mixture_uncharacterized);
    assert_eq!(image.provenance.spot_previews.len(), 1);
    let spot_prov = &image.provenance.spot_previews[0];
    assert_eq!(spot_prov.plate_name, "PANTONE Reflex Blue C");
    assert_eq!(spot_prov.tier, SpotPreviewTier::AuthoredAlternate);
    assert_eq!(
        spot_prov.overprint_model,
        SpotOverprintModel::ApproximateOverprint
    );
    assert!(
        spot_prov
            .note
            .as_deref()
            .is_some_and(|n| n.contains("approximate multiplicative XYZ")),
        "expected overprint note, got {:?}",
        spot_prov.note
    );

    // 4. Standalone-only page has spot_mixture_uncharacterized == false on provenance.
    let standalone_pdf = reflex_blue_separation_pdf(false);
    let standalone_doc = open_doc(&standalone_pdf)?;
    let standalone_plates = PlateSet::load_page(
        &standalone_doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    let standalone_img = session.render(
        &standalone_plates,
        &standalone_plates.full_mask(),
        PlateViewMode::PressSimulation,
        300,
        &cancel,
    )?;
    assert!(!standalone_img.provenance.spot_mixture_uncharacterized);
    assert_eq!(
        standalone_img.provenance.spot_previews[0].overprint_model,
        SpotOverprintModel::StandaloneOverPaper
    );
    Ok(())
}

#[test]
fn tier1_lab_and_iccbased_alternates_match_direct_cmm() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let cancel = Cancellation::default();
    let srgb_bytes = builtin("srgb")?;
    let lab_bytes = builtin("lab")?;
    let pdf = lab_and_icc_separation_pdf(&srgb_bytes);
    let doc = open_doc(&pdf)?;
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;

    let session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;
    let mask = plates.full_mask();
    let image = session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    assert!(!image.provenance.spot_mixture_uncharacterized);

    let limits = Limits::default();
    let lab_profile = Profile::parse(&lab_bytes, &limits)?;
    let srgb_profile = Profile::parse(&srgb_bytes, &limits)?;
    let lab_to_srgb = exprim_color::cmm::production_backend().compile(
        &lab_profile,
        &srgb_profile,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        },
    )?;

    // Verify LabGreen (L*=55, a*=-55, b*=35) at (8, 10) matches direct Lab->sRGB within ±1.
    let mut expected_green16 = [0u16; 3];
    lab_to_srgb.apply(&encode_v4_lab16(55.0, -55.0, 35.0), &mut expected_green16)?;
    let expected_green = rgb16_to_rgb8(expected_green16);
    let rendered_green = pixel_rgb8(&image.rgb8, 40, 8, 10)?;
    assert_rgb8_close(rendered_green, expected_green, 1, "LabGreen");
    assert!(
        rendered_green[1] > rendered_green[0] + 50 && rendered_green[1] > rendered_green[2] + 30,
        "LabGreen must render green: {rendered_green:?}"
    );

    // Verify IccBlue (sRGB [0.1, 0.25, 0.9]) at (26, 10) matches direct CMM
    // evaluation (sRGB -> Lab -> sRGB) within ±1 RGB8 code under both LittleCms and Mox.
    let srgb_to_lab = exprim_color::cmm::production_backend().compile(
        &srgb_profile,
        &lab_profile,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        },
    )?;
    let src_blue16 = [
        (0.1 * 65_535.0_f64).round() as u16,
        (0.25 * 65_535.0_f64).round() as u16,
        (0.9 * 65_535.0_f64).round() as u16,
    ];
    let mut blue_lab16 = [0u16; 3];
    let mut expected_blue16 = [0u16; 3];
    srgb_to_lab.apply(&src_blue16, &mut blue_lab16)?;
    lab_to_srgb.apply(&blue_lab16, &mut expected_blue16)?;
    let expected_blue = rgb16_to_rgb8(expected_blue16);
    let rendered_blue = pixel_rgb8(&image.rgb8, 40, 26, 10)?;
    assert_rgb8_close(rendered_blue, expected_blue, 1, "IccBlue");
    assert!(
        rendered_blue[2] > rendered_blue[0] + 150 && rendered_blue[2] > rendered_blue[1] + 120,
        "IccBlue must render vividly blue: {rendered_blue:?}"
    );
    Ok(())
}

#[test]
fn tier1_devicen_projection_and_colorants_override() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let cancel = Cancellation::default();
    let session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;

    // Expected red (M=1, Y=1) display RGB via press_to_srgb.
    let limits = Limits::default();
    let press_profile = Profile::parse(press_icc, &limits)?;
    let srgb_bytes = builtin("srgb")?;
    let srgb_profile = Profile::parse(&srgb_bytes, &limits)?;
    let press_to_srgb = exprim_color::cmm::production_backend().compile(
        &press_profile,
        &srgb_profile,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        },
    )?;
    let mut red16 = [0u16; 3];
    press_to_srgb.apply(&[0, 65_535, 65_535, 0], &mut red16)?;
    let expected_red = rgb16_to_rgb8(red16);

    // 1. DeviceN without /Attributes /Colorants: projects DeviceN tint function (0, t) -> (0, t, t, 0).
    let proj_pdf = devicen_spot_pdf(false);
    let proj_doc = open_doc(&proj_pdf)?;
    let proj_plates = PlateSet::load_page(
        &proj_doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    let proj_img = session.render(
        &proj_plates,
        &proj_plates.full_mask(),
        PlateViewMode::PressSimulation,
        300,
        &cancel,
    )?;
    assert!(!proj_img.provenance.spot_mixture_uncharacterized);
    assert_eq!(
        proj_img.provenance.spot_previews[0].tier,
        SpotPreviewTier::AuthoredAlternate
    );
    assert_rgb8_close(
        pixel_rgb8(&proj_img.rgb8, 30, 10, 10)?,
        expected_red,
        1,
        "DeviceN projection SpotRed",
    );

    // 2. DeviceN WITH /Attributes /Colorants override: DeviceN tint would produce yellow,
    // but /Attributes /Colorants overrides SpotRed to vivid red (0, 1, 1, 0).
    let override_pdf = devicen_spot_pdf(true);
    let override_doc = open_doc(&override_pdf)?;
    let override_plates = PlateSet::load_page(
        &override_doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    let override_img = session.render(
        &override_plates,
        &override_plates.full_mask(),
        PlateViewMode::PressSimulation,
        300,
        &cancel,
    )?;
    assert!(!override_img.provenance.spot_mixture_uncharacterized);
    assert_rgb8_close(
        pixel_rgb8(&override_img.rgb8, 30, 10, 10)?,
        expected_red,
        1,
        "DeviceN /Colorants override SpotRed",
    );
    Ok(())
}

#[test]
fn tier1_conflicting_spot_definitions_keep_first_and_warn() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let cancel = Cancellation::default();
    let pdf = conflicting_spot_pdf();
    let doc = open_doc(&pdf)?;
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    assert!(
        plates
            .warnings
            .iter()
            .any(|w| w.contains("Conflicting alternate definitions")),
        "expected conflict warning in PlateSet::warnings, got {:?}",
        plates.warnings
    );

    let session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;
    let image = session.render(
        &plates,
        &plates.full_mask(),
        PlateViewMode::PressSimulation,
        300,
        &cancel,
    )?;
    let first_pixel = pixel_rgb8(&image.rgb8, 40, 8, 10)?;
    // First definition in draw order was blue (L*=30, a*=20, b*=-60), so B > R.
    assert!(
        first_pixel[2] > first_pixel[0] + 50,
        "first draw-order blue definition must win: {first_pixel:?}"
    );
    assert!(
        image.provenance.spot_previews[0]
            .note
            .as_deref()
            .is_some_and(|n| n.contains("Conflicting alternate definitions"))
    );
    Ok(())
}

#[test]
fn tier2_ncl2_precedence_normalization_and_substrate_strictness() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let cancel = Cancellation::default();
    // PDF defines PANTONE Reflex Blue C with a CMYK alternate (blue), while the
    // operator attaches an ncl2 library with a distinct red/magenta PCS Lab
    // coordinate (L*=50, a*=70, b*=30) so we can prove Tier 2 overrides Tier 1.
    let pdf = reflex_blue_separation_pdf(false);
    let doc = open_doc(&pdf)?;
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;

    let ncl2_bytes = build_ncl2_icc(
        *b"Lab ",
        "PANTONE ",
        " C",
        &[
            ("Reflex Blue", encode_v4_lab16(50.0, 70.0, 30.0)),
            ("485", encode_v4_lab16(48.0, 68.0, 48.0)),
        ],
    );
    let library = NamedColorLibrary::from_icc(&ncl2_bytes)?;
    assert_eq!(library.len(), 2);
    assert!(!library.is_empty());

    // Case-insensitive + whitespace-collapsed lookup matches.
    let (matched_name, _) = library
        .lookup("  pantone   reflex  blue   c ")
        .ok_or("normalized lookup should match")?;
    assert_eq!(matched_name, "PANTONE Reflex Blue C");

    // Coated vs uncoated suffix MUST NOT cross-match!
    assert!(library.lookup("PANTONE 485 C").is_some());
    assert!(
        library.lookup("PANTONE 485 U").is_none(),
        "485 U must never silently match 485 C"
    );

    // Default policy: Tier 2 NamedColorIcc takes precedence over Tier 1 AuthoredAlternate.
    let tier2_session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?
        .with_named_color_libraries(vec![library.clone()]);
    let mask = plates.full_mask();
    let tier2_img =
        tier2_session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    assert!(!tier2_img.provenance.spot_mixture_uncharacterized);
    let prov = &tier2_img.provenance.spot_previews[0];
    assert_eq!(prov.tier, SpotPreviewTier::NamedColorIcc);
    assert_eq!(
        prov.overprint_model,
        SpotOverprintModel::StandaloneOverPaper
    );
    assert_eq!(prov.library_sha256.as_deref(), Some(library.sha256()));
    assert_eq!(prov.matched_name.as_deref(), Some("PANTONE Reflex Blue C"));

    // Pixel must now render red/magenta (from ncl2), NOT blue (from PDF alternate).
    let tier2_rgb = pixel_rgb8(&tier2_img.rgb8, 40, 10, 10)?;
    assert!(
        tier2_rgb[0] > tier2_rgb[2] + 80,
        "Tier 2 ncl2 entry (red) must override Tier 1 (blue): {tier2_rgb:?}"
    );

    // Opt-in PreferAuthoredAlternate inverts ordering back to Tier 1 (blue).
    let tier1_pref_session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?
        .with_named_color_libraries(vec![library.clone()])
        .with_spot_preview_policy(SpotPreviewPolicy::PreferAuthoredAlternate);
    let tier1_img =
        tier1_pref_session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    assert_eq!(
        tier1_img.provenance.spot_previews[0].tier,
        SpotPreviewTier::AuthoredAlternate
    );
    let tier1_rgb = pixel_rgb8(&tier1_img.rgb8, 40, 10, 10)?;
    assert!(
        tier1_rgb[2] > tier1_rgb[0] + 60,
        "PreferAuthoredAlternate must restore Tier 1 blue: {tier1_rgb:?}"
    );

    // Intermediate tint on Tier 2 records linear-XYZ TVI note.
    let mut half_tint_plates = plates.clone();
    for sample in &mut half_tint_plates.plates[4].ink {
        if *sample == 65_535 {
            *sample = 32_768;
        }
    }
    let half_img = tier2_session.render(
        &half_tint_plates,
        &half_tint_plates.full_mask(),
        PlateViewMode::PressSimulation,
        300,
        &cancel,
    )?;
    assert!(
        half_img.provenance.spot_previews[0]
            .note
            .as_deref()
            .is_some_and(|n| n.contains("tone-value-increase")),
        "expected intermediate TVI note, got {:?}",
        half_img.provenance.spot_previews[0].note
    );

    // Tier 2 XYZ PCS (u1Fixed15) also loads and renders cleanly.
    // D50 green-ish XYZ approx [0.20, 0.45, 0.15] * 32768 = [6554, 14746, 4915].
    let xyz_ncl2 = build_ncl2_icc(
        *b"XYZ ",
        "",
        "",
        &[("PANTONE Reflex Blue C", [6_554, 14_746, 4_915])],
    );
    let xyz_lib = NamedColorLibrary::from_icc(&xyz_ncl2)?;
    let xyz_session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?
        .with_named_color_libraries(vec![xyz_lib]);
    let xyz_img =
        xyz_session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    let xyz_rgb = pixel_rgb8(&xyz_img.rgb8, 40, 10, 10)?;
    assert!(
        xyz_rgb[1] > xyz_rgb[0] + 30 && xyz_rgb[1] > xyz_rgb[2] + 30,
        "XYZ PCS ncl2 green must render green: {xyz_rgb:?}"
    );
    Ok(())
}

#[test]
fn raw_plate_set_without_authored_or_ncl2_degrades_to_uncharacterized_fallback() -> TestResult {
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let cancel = Cancellation::default();
    let width = 8u32;
    let height = 8u32;
    let pixels = (width * height) as usize;

    let plates = PlateSet {
        source: SourceIdentity {
            media_type: "application/pdf",
            bytes: 0,
            sha256: "0".repeat(64),
        },
        page: 1,
        dpi: 72,
        geometry: PageGeometry {
            crop_box_pt: [0.0, 0.0, 8.0, 8.0],
            user_unit: 1.0,
            rotation_deg: 0,
            width_px: width,
            height_px: height,
        },
        backend: Backend::Native,
        backend_version: "test".to_owned(),
        fallback_reason: None,
        plates: vec![
            PlatePlane {
                name: "Cyan".to_owned(),
                kind: PlateKind::Process,
                ink: vec![0; pixels],
            },
            PlatePlane {
                name: "Magenta".to_owned(),
                kind: PlateKind::Process,
                ink: vec![0; pixels],
            },
            PlatePlane {
                name: "Yellow".to_owned(),
                kind: PlateKind::Process,
                ink: vec![0; pixels],
            },
            PlatePlane {
                name: "Black".to_owned(),
                kind: PlateKind::Process,
                ink: vec![0; pixels],
            },
            PlatePlane {
                name: "UnknownCustomSpot".to_owned(),
                kind: PlateKind::Spot,
                ink: vec![65_535; pixels],
            },
        ],
        max_process_tac_units: 0,
        alternate_composite_note: None,
        authored_spots: BTreeMap::new(),
        warnings: Vec::new(),
    };

    let session = PlateProofSession::new(press_icc, None, ProofMode::Relative)?;
    let mask = plates.full_mask();
    let img = session.render(&plates, &mask, PlateViewMode::PressSimulation, 300, &cancel)?;
    assert!(img.provenance.spot_mixture_uncharacterized);
    assert_eq!(img.provenance.spot_previews.len(), 1);
    assert_eq!(
        img.provenance.spot_previews[0].tier,
        SpotPreviewTier::UncharacterizedFallback
    );
    assert_eq!(
        img.provenance.spot_previews[0].overprint_model,
        SpotOverprintModel::UncharacterizedRgbAlpha
    );

    let sample = session
        .sample(&plates, &mask, 4, 4, 300, DEFAULT_GAMUT_THRESHOLD_DE00)
        .ok_or("fallback sample missing")?;
    assert!(sample.spot_mixture_uncharacterized);
    assert_eq!(
        sample.spot_overprint_model,
        Some(SpotOverprintModel::UncharacterizedRgbAlpha)
    );
    assert_eq!(
        sample.spots[0].preview_tier,
        SpotPreviewTier::UncharacterizedFallback
    );
    assert_eq!(sample.spots[0].predicted_standalone_lab, None);
    Ok(())
}
