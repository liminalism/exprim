//! Integration and mutation tests for Phase 1 `color-icc` LUT, curve, and
//! Matrix-TRC decoding (`curv`, `para`, `mft1`, `mft2`, `mAB `, `mBA `).

use exprim_color::icc::{
    Curve, DeviceTransform, Error, LabEncoding, Limits, LutIntent, LutKind, LutStage, LutTag,
    ParametricCurve, Precision, Profile, Signature,
    lut::{decode_pcs_xyz, encode_pcs_xyz},
};
use std::time::Instant;

fn write_word(buf: &mut [u8], offset: usize, n: usize) {
    buf[offset..offset + 4].copy_from_slice(&(n as u32).to_be_bytes());
}

fn write_s15(buf: &mut [u8], offset: usize, value: f64) {
    let fixed = (value * 65536.0).round() as i32;
    buf[offset..offset + 4].copy_from_slice(&fixed.to_be_bytes());
}

fn build_profile(version: u8, header_12_24: &[u8; 12], tags: &[(Signature, &[u8])]) -> Vec<u8> {
    let table_end = 132 + tags.len() * 12;
    let mut header = vec![0u8; table_end];
    header[8] = version;
    header[12..24].copy_from_slice(header_12_24);
    header[36..40].copy_from_slice(b"acsp");
    write_word(&mut header, 128, tags.len());

    let mut payload = Vec::new();
    for (index, (sig, body)) in tags.iter().enumerate() {
        let rel_offset = payload.len();
        payload.extend_from_slice(body);
        payload.resize(payload.len().next_multiple_of(4), 0);
        let row_start = 132 + index * 12;
        header[row_start..row_start + 4].copy_from_slice(sig);
        write_word(&mut header, row_start + 4, table_end + rel_offset);
        write_word(&mut header, row_start + 8, body.len());
    }
    write_word(&mut header, 0, table_end + payload.len());
    header.extend_from_slice(&payload);
    header
}

fn xyz_tag(x: f64, y: f64, z: f64) -> [u8; 20] {
    let mut tag = [0u8; 20];
    tag[..4].copy_from_slice(b"XYZ ");
    write_s15(&mut tag, 8, x);
    write_s15(&mut tag, 12, y);
    write_s15(&mut tag, 16, z);
    tag
}

fn curv_identity() -> [u8; 12] {
    let mut tag = [0u8; 12];
    tag[..4].copy_from_slice(b"curv");
    tag
}

fn curv_gamma(u8_8: u16) -> [u8; 14] {
    let mut tag = [0u8; 14];
    tag[..4].copy_from_slice(b"curv");
    write_word(&mut tag, 8, 1);
    tag[12..14].copy_from_slice(&u8_8.to_be_bytes());
    tag
}

fn curv_sampled(samples: &[u16]) -> Vec<u8> {
    let mut tag = vec![0u8; 12 + samples.len() * 2];
    tag[..4].copy_from_slice(b"curv");
    write_word(&mut tag, 8, samples.len());
    for (idx, &s) in samples.iter().enumerate() {
        let at = 12 + idx * 2;
        tag[at..at + 2].copy_from_slice(&s.to_be_bytes());
    }
    tag
}

fn para_tag(func_type: u16, params: &[f64]) -> Vec<u8> {
    let mut tag = vec![0u8; 12 + params.len() * 4];
    tag[..4].copy_from_slice(b"para");
    tag[8..10].copy_from_slice(&func_type.to_be_bytes());
    for (idx, &p) in params.iter().enumerate() {
        write_s15(&mut tag, 12 + idx * 4, p);
    }
    tag
}

#[test]
fn curv_and_para_forward_and_inverse_roundtrip() -> Result<(), Error> {
    let id_bytes = curv_identity();
    let (id, len) = Curve::parse(&id_bytes)?;
    assert_eq!(len, 12);
    assert!(id.is_identity());
    assert!((id.eval(0.37) - 0.37).abs() < 1e-12);
    assert!((id.eval_inv(0.37) - 0.37).abs() < 1e-12);

    // Gamma 2.2 in u8Fixed8 (563 / 256 = 2.19921875).
    let gamma_bytes = curv_gamma(563);
    let (gamma, g_len) = Curve::parse(&gamma_bytes)?;
    assert_eq!(g_len, 14);
    for step in 0..=20 {
        let x = f64::from(step) / 20.0;
        let round = gamma.eval_inv(gamma.eval(x));
        assert!((round - x).abs() < 1e-9, "gamma roundtrip at {x}: {round}");
    }

    // Sampled ascending with flat shadow toe and descending inverted curve.
    let asc = curv_sampled(&[0, 0, 16384, 49152, 65535]);
    let (asc_curve, _) = Curve::parse(&asc)?;
    assert_eq!(asc_curve.eval_inv(0.0), 0.0);
    let mid_x = 0.625;
    assert!((asc_curve.eval_inv(asc_curve.eval(mid_x)) - mid_x).abs() < 1e-6);

    let desc = curv_sampled(&[65535, 49152, 16384, 0]);
    let (desc_curve, _) = Curve::parse(&desc)?;
    for step in 0..=16 {
        let x = f64::from(step) / 16.0;
        let round = desc_curve.eval_inv(desc_curve.eval(x));
        assert!(
            (round - x).abs() < 1e-6,
            "descending roundtrip at {x}: {round}"
        );
    }

    // IEC 61966-2-1 sRGB Type 3 parametric curve.
    let srgb_para = para_tag(3, &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045]);
    let (srgb_curve, p_len) = Curve::parse(&srgb_para)?;
    assert_eq!(p_len, 32);
    assert!(matches!(
        srgb_curve,
        Curve::Parametric(ParametricCurve::Type3 { .. })
    ));
    for step in 0..=100 {
        let x = f64::from(step) / 100.0;
        let y = srgb_curve.eval(x);
        let x_back = srgb_curve.eval_inv(y);
        assert!(
            (x_back - x).abs() < 2e-4,
            "sRGB para at {x}: y={y}, back={x_back}"
        );
    }

    let table = srgb_curve.tabulate_u16();
    assert_eq!(table.len(), 65_536);
    assert_eq!(table[0], 0.0);
    assert!((table[65_535] - 1.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn sampled_identity_curves_are_recognized() -> Result<(), Error> {
    let linear_u16 = curv_sampled(&[0x0000, 0xFFFF]);
    let (curve, _) = Curve::parse(&linear_u16)?;
    assert!(curve.is_identity());

    let non_linear_u16 = curv_sampled(&[0x0000, 0xFFFE]);
    let (curve, _) = Curve::parse(&non_linear_u16)?;
    assert!(!curve.is_identity());

    let three_pt_u16 = curv_sampled(&[0x0000, 0x8000, 0xFFFF]);
    let (curve, _) = Curve::parse(&three_pt_u16)?;
    assert!(!curve.is_identity());

    let mut ramp_u8 = [0u8; 256];
    for (idx, slot) in ramp_u8.iter_mut().enumerate() {
        *slot = idx as u8;
    }
    assert!(Curve::Sampled8 { bytes: &ramp_u8 }.is_identity());

    let mut tweaked_u8 = ramp_u8;
    tweaked_u8[128] = 127;
    assert!(!Curve::Sampled8 { bytes: &tweaked_u8 }.is_identity());
    Ok(())
}

#[test]
fn parametric_flat_floor_and_non_analytic_tabulate_inv_are_fast_and_accurate() -> Result<(), Error>
{
    // Type 4 flat shadow-floor curve (c == 0.0): y = 0.05 for x < 0.1,
    // y = (a*x + b)^2.2 + 0.05 for x >= 0.1, reaching 1.0 at x = 1.0.
    let g = 2.2f64;
    let d = 0.1f64;
    let floor = 0.05f64;
    let a = (1.0 - floor).powf(1.0 / g) / (1.0 - d);
    let b = -a * d;
    let flat_floor_bytes = para_tag(4, &[g, a, b, 0.0, d, floor, floor]);
    let (flat_floor, _) = Curve::parse(&flat_floor_bytes)?;
    assert_eq!(flat_floor.eval_inv(0.0), 0.0);
    assert_eq!(flat_floor.eval_inv(floor), 0.0);
    for step in 12..=98 {
        let x = f64::from(step) / 100.0;
        let y = flat_floor.eval(x);
        let back = flat_floor.eval_inv(y);
        assert!(
            (back - x).abs() < 2e-4,
            "flat-floor roundtrip at {x}: y={y}, back={back}"
        );
    }
    let start_flat = Instant::now();
    let flat_table = flat_floor.tabulate_inv_u16();
    assert_eq!(flat_table.len(), 65_536);
    assert!(
        start_flat.elapsed().as_secs_f64() < 2.0,
        "flat-floor tabulate_inv_u16 was unexpectedly slow: {:?}",
        start_flat.elapsed()
    );

    // Deliberately non-analytic descending Type 1 curve: y = (1 - x)^2 (a = -1 < 0).
    let non_analytic = Curve::Parametric(ParametricCurve::Type1 {
        g: 2.0,
        a: -1.0,
        b: 1.0,
    });
    let start_fallback = Instant::now();
    let inv_table = non_analytic.tabulate_inv_u16();
    let elapsed = start_fallback.elapsed();
    assert_eq!(inv_table.len(), 65_536);
    assert!(
        elapsed.as_secs_f64() < 2.0,
        "non-analytic tabulate_inv_u16 stalled (O(65536*N) regression): {elapsed:?}"
    );
    for step in 0..=20 {
        let x = f64::from(step) / 20.0;
        let y = non_analytic.eval(x);
        let code = (y * 65535.0).round() as usize;
        let back = f64::from(inv_table[code]);
        assert!(
            (back - x).abs() < 1e-3,
            "non-analytic tabulate_inv_u16 roundtrip at {x}: y={y}, back={back}"
        );
    }
    Ok(())
}

#[test]
fn matrix_trc_forward_reverse_and_fallback_selection() -> Result<(), Error> {
    // D50-adapted sRGB primary columns (sum to ICC D50 = [0.9642, 1.0, 0.8249]).
    let r_xyz = xyz_tag(0.4360657, 0.2224884, 0.0139160);
    let g_xyz = xyz_tag(0.3851471, 0.7168732, 0.0970764);
    let b_xyz = xyz_tag(0.1430664, 0.0606079, 0.7140961);
    let trc = para_tag(3, &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045]);

    let bytes = build_profile(
        4,
        b"mntrRGB XYZ ",
        &[
            (*b"rXYZ", &r_xyz),
            (*b"gXYZ", &g_xyz),
            (*b"bXYZ", &b_xyz),
            (*b"rTRC", &trc),
            (*b"gTRC", &trc),
            (*b"bTRC", &trc),
        ],
    );
    let profile = Profile::parse(&bytes, &Limits::default())?;
    let Some(DeviceTransform::MatrixTrc(shaper)) =
        profile.select_a2b(LutIntent::RelativeColorimetric)?
    else {
        return Err(Error::Directory);
    };
    let white_xyz = shaper.eval_forward([1.0, 1.0, 1.0]);
    assert!((white_xyz[0] - 0.96428).abs() < 2e-4);
    assert!((white_xyz[1] - 1.0000).abs() < 2e-4);
    assert!((white_xyz[2] - 0.8251).abs() < 2e-4);

    let inv = shaper.inverse_matrix().ok_or(Error::Directory)?;
    let sample_rgb = [0.25, 0.61, 0.88];
    let restored = shaper.eval_reverse(&inv, shaper.eval_forward(sample_rgb));
    for (actual, expected) in restored.into_iter().zip(sample_rgb) {
        assert!((actual - expected).abs() < 2e-4);
    }
    assert!(matches!(
        profile.select_b2a(LutIntent::Perceptual)?,
        Some(DeviceTransform::MatrixTrc(_))
    ));
    Ok(())
}

#[test]
fn mft1_and_mft2_matrix_activation_and_lab_v2_vs_v4_packing() -> Result<(), Error> {
    // Build a 3->3 mft1 tag with a 2x scale matrix: active ONLY when input_space == "XYZ ".
    let mut mft1 = vec![0u8; 48 + 256 * 3 + 8 * 3 + 256 * 3];
    mft1[..4].copy_from_slice(b"mft1");
    mft1[8..11].copy_from_slice(&[3, 3, 2]);
    write_s15(&mut mft1, 12, 2.0);
    write_s15(&mut mft1, 28, 2.0);
    write_s15(&mut mft1, 44, 2.0);
    fill_identity_u8_tables(&mut mft1[48..48 + 768]);
    fill_identity_u8_tables(&mut mft1[48 + 768 + 24..]);

    let rgb_profile = build_profile(2, b"prtrRGB Lab ", &[(*b"A2B0", &mft1), (*b"B2A0", &mft1)]);
    let parsed_rgb = Profile::parse(&rgb_profile, &Limits::default())?;
    let a2b = parsed_rgb.lut_tag(*b"A2B0")?.ok_or(Error::Directory)?;
    assert_eq!(a2b.kind, LutKind::Mft1);
    assert_eq!(a2b.lab_encoding, LabEncoding::V4FullRange);
    // Input is RGB -> matrix stage MUST be elided per ICC.1 §10.9.
    assert_eq!(a2b.stages(*b"RGB ").len(), 3);
    // Input is XYZ -> non-identity matrix stage MUST be emitted first.
    assert!(matches!(
        a2b.stages(*b"XYZ ").first(),
        Some(LutStage::Matrix(_))
    ));

    // Build a 4->3 CMYK->Lab mft2 (lut16Type) tag and verify V2Lut16 Lab encoding.
    let clut_vertices = 16usize; // 2^4
    let mut mft2 = vec![0u8; 52 + 2 * (4 * 2 + clut_vertices * 3 + 3 * 2)];
    mft2[..4].copy_from_slice(b"mft2");
    mft2[8..11].copy_from_slice(&[4, 3, 2]);
    write_s15(&mut mft2, 12, 1.0);
    write_s15(&mut mft2, 28, 1.0);
    write_s15(&mut mft2, 44, 1.0);
    mft2[48..50].copy_from_slice(&2u16.to_be_bytes());
    mft2[50..52].copy_from_slice(&2u16.to_be_bytes());
    for ch in 0..4 {
        let at = 52 + ch * 4;
        mft2[at + 2..at + 4].copy_from_slice(&65535u16.to_be_bytes());
    }
    // Vertex 0 (paper CMYK = 0,0,0,0): legacy v2 Lab white = [0xFF00, 0x8000, 0x8000].
    let clut_at = 52 + 16;
    mft2[clut_at..clut_at + 2].copy_from_slice(&0xFF00u16.to_be_bytes());
    mft2[clut_at + 2..clut_at + 4].copy_from_slice(&0x8000u16.to_be_bytes());
    mft2[clut_at + 4..clut_at + 6].copy_from_slice(&0x8000u16.to_be_bytes());

    let cmyk_v2 = build_profile(2, b"prtrCMYKLab ", &[(*b"A2B1", &mft2)]);
    let parsed_v2 = Profile::parse(&cmyk_v2, &Limits::default())?;
    let lut_v2 = parsed_v2.lut_tag(*b"A2B1")?.ok_or(Error::Directory)?;
    assert_eq!(lut_v2.lab_encoding, LabEncoding::V2Lut16);
    let clut = lut_v2.clut().ok_or(Error::Directory)?;
    assert_eq!(clut.precision(), Precision::U16);
    assert_eq!(clut.strides(), &[8, 4, 2, 1]);
    let mut v0 = [0.0; 3];
    clut.read_vertex(0, &mut v0)?;
    let decoded_lab = lut_v2.lab_encoding.decode_norm(v0);
    assert!((decoded_lab[0] - 100.0).abs() < 1e-9);
    assert!(decoded_lab[1].abs() < 1e-9);
    assert!(decoded_lab[2].abs() < 1e-9);
    let reencoded = lut_v2.lab_encoding.encode_norm(decoded_lab);
    for (actual, expected) in reencoded.into_iter().zip(v0) {
        assert!((actual - expected).abs() < 1e-12);
    }

    // Verify PCS XYZ u1Fixed15 round-trip at ICC D50 [0.9642, 1.0, 0.8249].
    let d50 = [0.9642, 1.0, 0.8249];
    let xyz_back = decode_pcs_xyz(encode_pcs_xyz(d50));
    for (actual, expected) in xyz_back.into_iter().zip(d50) {
        assert!((actual - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn mft_stages_omits_matrix_for_non_3_channel_input() -> Result<(), Error> {
    // 4->3 mft1 with non-identity 2x matrix must NOT emit LutStage::Matrix even for "XYZ ".
    let mut mft1 = vec![0u8; 48 + 256 * 4 + 16 * 3 + 256 * 3];
    mft1[..4].copy_from_slice(b"mft1");
    mft1[8..11].copy_from_slice(&[4, 3, 2]);
    write_s15(&mut mft1, 12, 2.0);
    write_s15(&mut mft1, 28, 2.0);
    write_s15(&mut mft1, 44, 2.0);
    fill_identity_u8_tables(&mut mft1[48..48 + 1024]);
    fill_identity_u8_tables(&mut mft1[48 + 1024 + 48..]);

    let lut = LutTag::parse(&mft1, &Limits::default())?;
    let stages = lut.stages(*b"XYZ ");
    assert_eq!(stages.len(), 3);
    assert!(stages.iter().all(|s| !matches!(s, LutStage::Matrix(_))));

    // 1->3 mft2 with non-identity matrix also omits Matrix.
    let mut mft2 = vec![0u8; 52 + 2 * (2 + 2 * 3 + 3 * 2)];
    mft2[..4].copy_from_slice(b"mft2");
    mft2[8..11].copy_from_slice(&[1, 3, 2]);
    write_s15(&mut mft2, 12, 2.0);
    write_s15(&mut mft2, 28, 2.0);
    write_s15(&mut mft2, 44, 2.0);
    mft2[48..50].copy_from_slice(&2u16.to_be_bytes());
    mft2[50..52].copy_from_slice(&2u16.to_be_bytes());

    let lut2 = LutTag::parse(&mft2, &Limits::default())?;
    let stages2 = lut2.stages(*b"XYZ ");
    assert_eq!(stages2.len(), 3);
    assert!(stages2.iter().all(|s| !matches!(s, LutStage::Matrix(_))));
    Ok(())
}

#[test]
fn standalone_lut_tag_parse_enforces_illegal_alias() -> Result<(), Error> {
    let id3 = repeat_identity_curves(3);
    let mut mat3x4 = [0u8; 48];
    write_s15(&mut mat3x4, 0, 1.0);
    write_s15(&mut mat3x4, 16, 1.0);
    write_s15(&mut mat3x4, 32, 1.0);

    // Legal 3->3 mAB: B, M, and A all share 3 curves at offset 32; matrix at 68; CLUT at 116.
    let mut mab = vec![0u8; 116 + 20 + 8 * 3];
    mab[..4].copy_from_slice(b"mAB ");
    mab[8..10].copy_from_slice(&[3, 3]);
    write_word(&mut mab, 12, 32); // B
    write_word(&mut mab, 16, 68); // Matrix
    write_word(&mut mab, 20, 32); // M (legal alias to B)
    write_word(&mut mab, 24, 116); // CLUT
    write_word(&mut mab, 28, 32); // A (legal alias to B/M because ac == bc == 3)
    mab[32..68].copy_from_slice(&id3);
    mab[68..116].copy_from_slice(&mat3x4);
    mab[116..119].copy_from_slice(&[2, 2, 2]);
    mab[132] = 1;

    let limits = Limits::default();
    LutTag::parse(&mab, &limits)?;

    // CLUT aliasing B-curves must be rejected.
    let mut clut_alias = mab.clone();
    write_word(&mut clut_alias, 24, 32);
    assert_eq!(
        LutTag::parse(&clut_alias, &limits),
        Err(Error::Payload(*b"mAB "))
    );

    // Matrix aliasing B-curves must be rejected.
    let mut mat_alias = mab.clone();
    write_word(&mut mat_alias, 16, 32);
    assert_eq!(
        LutTag::parse(&mat_alias, &limits),
        Err(Error::Payload(*b"mAB "))
    );

    // Mismatched curve-set shapes (4-channel A aliasing 3-channel B) must be rejected.
    let mut shape_alias = vec![0u8; 68 + 20 + 16 * 3];
    shape_alias[..4].copy_from_slice(b"mAB ");
    shape_alias[8..10].copy_from_slice(&[4, 3]);
    write_word(&mut shape_alias, 12, 32); // B (3 curves)
    write_word(&mut shape_alias, 24, 68); // CLUT
    write_word(&mut shape_alias, 28, 32); // A (4 curves) aliasing B (3 curves)
    shape_alias[32..68].copy_from_slice(&id3);
    shape_alias[68..72].copy_from_slice(&[2, 2, 2, 2]);
    shape_alias[84] = 1;
    assert_eq!(
        LutTag::parse(&shape_alias, &limits),
        Err(Error::Payload(*b"mAB "))
    );
    Ok(())
}

fn fill_identity_u8_tables(slice: &mut [u8]) {
    for row in slice.as_chunks_mut::<256>().0 {
        for (idx, slot) in row.iter_mut().enumerate() {
            *slot = idx as u8;
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum StageKind {
    Curves(usize),
    Matrix,
    Clut,
}

fn stage_kinds(stages: &[LutStage<'_>]) -> Vec<StageKind> {
    stages
        .iter()
        .map(|stage| match stage {
            LutStage::Curves(c) => StageKind::Curves(c.len()),
            LutStage::Matrix(_) => StageKind::Matrix,
            LutStage::Clut(_) => StageKind::Clut,
        })
        .collect()
}

#[test]
fn mab_mba_stage_ordering_and_intent_fallback() -> Result<(), Error> {
    // Full 4->3 mAB (A -> CLUT -> M -> Matrix -> B) and 3->4 mBA (B -> Matrix -> M -> CLUT -> A).
    let id3 = repeat_identity_curves(3);
    let id4 = repeat_identity_curves(4);
    let mut mat3x4 = [0u8; 48];
    write_s15(&mut mat3x4, 0, 1.0);
    write_s15(&mut mat3x4, 16, 1.0);
    write_s15(&mut mat3x4, 32, 1.0);
    write_s15(&mut mat3x4, 36, 0.05);

    // mAB layout: B@32 (36B), Matrix@68 (48B), M@32 (alias), CLUT@116 (116B), A@232 (48B).
    let mut mab = vec![0u8; 280];
    mab[..4].copy_from_slice(b"mAB ");
    mab[8..10].copy_from_slice(&[4, 3]);
    write_word(&mut mab, 12, 32);
    write_word(&mut mab, 16, 68);
    write_word(&mut mab, 20, 32);
    write_word(&mut mab, 24, 116);
    write_word(&mut mab, 28, 232);
    mab[32..68].copy_from_slice(&id3);
    mab[68..116].copy_from_slice(&mat3x4);
    mab[116..120].copy_from_slice(&[2, 2, 2, 2]);
    mab[132] = 2; // 16-bit CLUT
    mab[232..280].copy_from_slice(&id4);

    // mBA layout: 3->4, B@32 (36B), Matrix@68 (48B), M@32 (alias), CLUT@116 (52B), A@168 (48B).
    let mut mba = vec![0u8; 216];
    mba[..4].copy_from_slice(b"mBA ");
    mba[8..10].copy_from_slice(&[3, 4]);
    write_word(&mut mba, 12, 32);
    write_word(&mut mba, 16, 68);
    write_word(&mut mba, 20, 32);
    write_word(&mut mba, 24, 116);
    write_word(&mut mba, 28, 168);
    mba[32..68].copy_from_slice(&id3);
    mba[68..116].copy_from_slice(&mat3x4);
    mba[116..119].copy_from_slice(&[2, 2, 2]);
    mba[132] = 1; // 8-bit CLUT
    mba[168..216].copy_from_slice(&id4);

    // Only A2B0 and B2A0 exist: Saturation and AbsoluteColorimetric must fall back to A2B0/B2A0.
    let press_bytes = build_profile(4, b"prtrCMYKLab ", &[(*b"A2B0", &mab), (*b"B2A0", &mba)]);
    let press = Profile::parse(&press_bytes, &Limits::default())?;

    let Some(DeviceTransform::Lut {
        signature: a2b_sig,
        lut: a2b_lut,
    }) = press.select_a2b(LutIntent::Saturation)?
    else {
        return Err(Error::Directory);
    };
    assert_eq!(a2b_sig, *b"A2B0");
    assert_eq!(
        stage_kinds(&a2b_lut.stages(*b"CMYK")),
        [
            StageKind::Curves(4),
            StageKind::Clut,
            StageKind::Curves(3),
            StageKind::Matrix,
            StageKind::Curves(3),
        ]
    );

    let Some(DeviceTransform::Lut {
        signature: b2a_sig,
        lut: b2a_lut,
    }) = press.select_b2a(LutIntent::AbsoluteColorimetric)?
    else {
        return Err(Error::Directory);
    };
    assert_eq!(b2a_sig, *b"B2A0");
    assert_eq!(
        stage_kinds(&b2a_lut.stages(*b"Lab ")),
        [
            StageKind::Curves(3),
            StageKind::Matrix,
            StageKind::Curves(3),
            StageKind::Clut,
            StageKind::Curves(4),
        ]
    );

    // DeviceLink profiles always use A2B0 and expose no reverse B2A transform.
    let mut link = vec![0u8; 164];
    link[..4].copy_from_slice(b"mAB ");
    link[8..10].copy_from_slice(&[4, 4]);
    write_word(&mut link, 12, 32);
    write_word(&mut link, 24, 80);
    write_word(&mut link, 28, 32);
    link[32..80].copy_from_slice(&id4);
    link[80..84].copy_from_slice(&[2, 2, 2, 2]);
    link[96] = 1;
    let link_bytes = build_profile(4, b"linkCMYKCMYK", &[(*b"A2B0", &link)]);
    let link_profile = Profile::parse(&link_bytes, &Limits::default())?;
    assert!(link_profile.select_a2b(LutIntent::Saturation)?.is_some());
    assert!(
        link_profile
            .select_b2a(LutIntent::RelativeColorimetric)?
            .is_none()
    );
    Ok(())
}

fn repeat_identity_curves(count: usize) -> Vec<u8> {
    let mut block = Vec::with_capacity(count * 12);
    for _ in 0..count {
        block.extend_from_slice(&curv_identity());
    }
    block
}

#[test]
fn single_bit_mutations_on_lut_and_matrix_profiles_never_panic() -> Result<(), Error> {
    let r_xyz = xyz_tag(0.436, 0.222, 0.014);
    let para3 = para_tag(3, &[2.4, 0.948, 0.052, 0.077, 0.040]);
    let para4 = para_tag(4, &[2.4, 0.948, 0.052, 0.077, 0.040, 0.0, 0.0]);
    let mut mba = vec![0u8; 172];
    mba[..4].copy_from_slice(b"mBA ");
    mba[8..10].copy_from_slice(&[3, 3]);
    write_word(&mut mba, 12, 32);
    write_word(&mut mba, 24, 128);
    write_word(&mut mba, 28, 32);
    for idx in 0..3 {
        let start = 32 + idx * 32;
        mba[start..start + 32].copy_from_slice(&para3);
    }
    mba[128..131].copy_from_slice(&[2, 2, 2]);
    mba[144] = 1;

    let seed = build_profile(
        4,
        b"mntrRGB XYZ ",
        &[
            (*b"rXYZ", &r_xyz),
            (*b"gXYZ", &r_xyz),
            (*b"bXYZ", &r_xyz),
            (*b"rTRC", &para4),
            (*b"gTRC", &para4),
            (*b"bTRC", &para4),
            (*b"B2A0", &mba),
        ],
    );
    let limits = Limits::default();
    let baseline = Profile::parse(&seed, &limits)?;
    exercise_parsed_profile(&baseline);

    for index in 0..seed.len() {
        flip_byte_bits(&seed, index, &limits);
    }
    Ok(())
}

fn reference_data_dir() -> std::path::PathBuf {
    if let Ok(env_dir) = std::env::var("EXPRIM_REFERENCE_DATA") {
        let p = std::path::PathBuf::from(env_dir);
        if p.is_dir() {
            return p;
        }
    }
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for candidate in [
        manifest.join("../../reference-data"),
        manifest.join("../reference-data"),
        manifest.join("../../../color-print-project/reference-data"),
    ] {
        if candidate.is_dir() {
            return candidate;
        }
    }
    manifest.join("../../reference-data")
}

#[test]
#[ignore = "requires untracked reference-data/*.icc fixtures"]
fn pinned_press_profiles_decode_cleanly() -> Result<(), Box<dyn std::error::Error>> {
    let dir = reference_data_dir();
    let profiles = [
        "Coated_Fogra39L_VIGC_300.icc",
        "GRACoL2006_Coated1v2.icc",
        "PSOcoated_v3.icc",
        "PSOuncoated_v3_FOGRA52.icc",
    ];
    let limits = Limits::default();
    for name in profiles {
        let bytes = std::fs::read(dir.join(name))?;
        let profile = Profile::parse(&bytes, &limits)?;
        assert_eq!(profile.space, *b"CMYK");
        assert_eq!(profile.pcs, *b"Lab ");
        assert!(profile.media_white_point()?.is_some());
        let _ = profile.chromatic_adaptation()?;
        let _ = profile.description()?;
        let _ = profile.copyright()?;
        for intent in [
            LutIntent::Perceptual,
            LutIntent::RelativeColorimetric,
            LutIntent::Saturation,
            LutIntent::AbsoluteColorimetric,
        ] {
            let Some(DeviceTransform::Lut { lut: a2b, .. }) = profile.select_a2b(intent)? else {
                return Err(format!("{name}: missing A2B for {intent:?}").into());
            };
            assert_eq!((a2b.in_channels, a2b.out_channels), (4, 3));
            for stage in a2b.stages(profile.space) {
                exercise_stage(&stage);
            }

            let Some(DeviceTransform::Lut { lut: b2a, .. }) = profile.select_b2a(intent)? else {
                return Err(format!("{name}: missing B2A for {intent:?}").into());
            };
            assert_eq!((b2a.in_channels, b2a.out_channels), (3, 4));
            for stage in b2a.stages(profile.pcs) {
                exercise_stage(&stage);
            }
        }
    }
    Ok(())
}

fn flip_byte_bits(seed: &[u8], index: usize, limits: &Limits) {
    for bit in 0..8 {
        let mut mutated = seed.to_vec();
        mutated[index] ^= 1 << bit;
        if let Ok(parsed) = Profile::parse(&mutated, limits) {
            exercise_parsed_profile(&parsed);
        }
    }
}

fn exercise_parsed_profile(parsed: &Profile<'_>) {
    let _ = parsed.matrix_trc();
    let _ = parsed.gray_trc();
    for intent in [
        LutIntent::Perceptual,
        LutIntent::RelativeColorimetric,
        LutIntent::Saturation,
        LutIntent::AbsoluteColorimetric,
    ] {
        exercise_transform(parsed.select_a2b(intent), parsed.space);
        exercise_transform(parsed.select_b2a(intent), parsed.pcs);
    }
}

fn exercise_transform(result: Result<Option<DeviceTransform<'_>>, Error>, space: Signature) {
    let Ok(Some(transform)) = result else {
        return;
    };
    match transform {
        DeviceTransform::Lut { lut, .. } => {
            for stage in lut.stages(space) {
                exercise_stage(&stage);
            }
        }
        DeviceTransform::MatrixTrc(shaper) => {
            let fwd = shaper.eval_forward([0.5, 0.5, 0.5]);
            if let Some(inv) = shaper.inverse_matrix() {
                let _ = shaper.eval_reverse(&inv, fwd);
            }
        }
        DeviceTransform::GrayTrc(gray) => {
            let _ = gray.eval_reverse_y(gray.eval_forward_y(0.5));
        }
    }
}

fn exercise_stage(stage: &LutStage<'_>) {
    match stage {
        LutStage::Curves(curves) => {
            for curve in curves {
                let _ = curve.eval_inv(curve.eval(0.42));
            }
        }
        LutStage::Matrix(matrix) => {
            let _ = matrix.apply([0.2, 0.5, 0.8]);
        }
        LutStage::Clut(clut) => {
            let mut buf = [0.0; 15];
            let _ = clut.read_vertex(0, &mut buf);
        }
    }
}
