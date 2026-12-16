use exprim_color::cie::{
    self, D65, IccD50, Lab, WhitePoint, Xyz, bradford_matrix, metrics::delta_e_2000,
};
use exprim_color::cmm::{self, ColorManagementModule, Intent, Native, Options, builtin};
use exprim_color::icc::{Limits, Profile, Signature};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn decode_lab16([l, a, b]: [u16; 3]) -> Result<Lab<IccD50>, cie::Error> {
    Lab::new(
        f64::from(l) * 100.0 / 65535.0,
        f64::from(a) / 257.0 - 128.0,
        f64::from(b) / 257.0 - 128.0,
    )
}

fn s15_16(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn xyz_tag(xyz: [f64; 3]) -> Vec<u8> {
    let mut b = Vec::with_capacity(20);
    b.extend_from_slice(b"XYZ ");
    b.extend_from_slice(&[0; 4]);
    for c in xyz {
        b.extend_from_slice(&s15_16(c));
    }
    b
}

fn curv_gamma(gamma: f64) -> Vec<u8> {
    let mut b = Vec::with_capacity(14);
    b.extend_from_slice(b"curv");
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(&1u32.to_be_bytes());
    let u8_8 = (gamma * 256.0).round() as u16;
    b.extend_from_slice(&u8_8.to_be_bytes());
    b
}

fn build_profile(
    version: u8,
    class: Signature,
    space: Signature,
    pcs: Signature,
    tags: &[(Signature, Vec<u8>)],
) -> Vec<u8> {
    let start = 128 + 4 + tags.len() * 12;
    let mut offsets = Vec::with_capacity(tags.len());
    let mut cur = start;
    for (_, payload) in tags {
        offsets.push((cur, payload.len()));
        cur += payload.len().next_multiple_of(4);
    }
    let mut out = vec![0u8; cur];
    out[0..4].copy_from_slice(&(cur as u32).to_be_bytes());
    out[8] = version;
    out[12..16].copy_from_slice(&class);
    out[16..20].copy_from_slice(&space);
    out[20..24].copy_from_slice(&pcs);
    out[36..40].copy_from_slice(b"acsp");
    out[68..72].copy_from_slice(&s15_16(IccD50::XYZ[0]));
    out[72..76].copy_from_slice(&s15_16(IccD50::XYZ[1]));
    out[76..80].copy_from_slice(&s15_16(IccD50::XYZ[2]));
    out[128..132].copy_from_slice(&(tags.len() as u32).to_be_bytes());
    for (i, ((sig, payload), &(off, len))) in tags.iter().zip(&offsets).enumerate() {
        let row = 132 + i * 12;
        out[row..row + 4].copy_from_slice(sig);
        out[row + 4..row + 8].copy_from_slice(&(off as u32).to_be_bytes());
        out[row + 8..row + 12].copy_from_slice(&(len as u32).to_be_bytes());
        out[off..off + len].copy_from_slice(payload);
    }
    out
}

#[test]
fn bradford_matrix_adapts_d65_to_d50_and_rejects_invalid_whites() -> TestResult {
    let m = bradford_matrix(D65::XYZ, IccD50::XYZ)?;
    let adapted = cie::mul(m, D65::XYZ);
    for (got, want) in adapted.iter().zip(IccD50::XYZ) {
        assert!(
            (got - want).abs() < 1e-8,
            "{adapted:?} vs {:?}",
            IccD50::XYZ
        );
    }
    let test_xyz = [0.35, 0.42, 0.18];
    let via_matrix = cie::mul(m, test_xyz);
    let via_adapt = Xyz::<D65>::new(test_xyz[0], test_xyz[1], test_xyz[2])?
        .adapt::<IccD50>()?
        .components();
    for (a, b) in via_matrix.iter().zip(via_adapt) {
        assert!((a - b).abs() < 1e-12);
    }
    let id = bradford_matrix(IccD50::XYZ, IccD50::XYZ)?;
    for (r, row) in id.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((v - expected).abs() < 1e-9);
        }
    }
    assert!(bradford_matrix([0.0, 1.0, 1.0], IccD50::XYZ).is_err());
    assert!(bradford_matrix([f64::NAN, 1.0, 1.0], IccD50::XYZ).is_err());
    assert!(bradford_matrix(D65::XYZ, [1.0, -0.1, 1.0]).is_err());
    Ok(())
}

#[test]
fn builtins_are_deterministic_and_round_trip_on_native() -> TestResult {
    let limits = Limits::default();
    let srgb_bytes = builtin("srgb")?;
    let p3_bytes = builtin("p3")?;
    let lab_bytes = builtin("lab")?;
    assert_eq!(srgb_bytes, builtin("srgb")?);
    assert_eq!(p3_bytes, builtin("p3")?);
    assert_eq!(lab_bytes, builtin("lab")?);
    assert!(builtin("unknown").is_err());

    let srgb = Profile::parse(&srgb_bytes, &limits)?;
    let p3 = Profile::parse(&p3_bytes, &limits)?;
    let lab = Profile::parse(&lab_bytes, &limits)?;

    assert_eq!(srgb.description()?.as_deref(), Some("sRGB"));
    assert_eq!(p3.description()?.as_deref(), Some("Display P3"));
    assert_eq!(lab.description()?.as_deref(), Some("CIE Lab"));
    assert!(srgb.chromatic_adaptation()?.is_some());
    assert!(p3.chromatic_adaptation()?.is_some());
    assert!(lab.chromatic_adaptation()?.is_none());

    // Endpoint check: sRGB black & white -> Lab
    let srgb_to_lab = Native.compile(
        &srgb,
        &lab,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        },
    )?;
    let mut encoded = [0u16; 6];
    srgb_to_lab.apply(&[0, 0, 0, u16::MAX, u16::MAX, u16::MAX], &mut encoded)?;
    assert!(encoded[0] < 10 && encoded[3] > 65525, "{encoded:?}");
    for &chroma in &[encoded[1], encoded[2], encoded[4], encoded[5]] {
        assert!(chroma.abs_diff(0x8080) <= 2, "{encoded:?}");
    }

    // sRGB -> sRGB and Lab -> Lab identity across all intents and BPC
    let samples = [0u16, 0, 0, 16384, 32768, 49152, 65535, 65535, 65535];
    for intent in [
        Intent::Perceptual,
        Intent::RelativeColorimetric,
        Intent::Saturation,
        Intent::AbsoluteColorimetric,
    ] {
        for bpc in [false, true] {
            let opts = Options {
                intent,
                bpc,
                ..Options::default()
            };
            let mut out = [0u16; 9];
            Native
                .compile(&srgb, &srgb, opts)?
                .apply(&samples, &mut out)?;
            for (&a, &b) in samples.iter().zip(&out) {
                assert!(
                    a.abs_diff(b) <= 1,
                    "srgb id {intent:?} bpc={bpc}: {a} vs {b}"
                );
            }
            Native
                .compile(&lab, &lab, opts)?
                .apply(&samples, &mut out)?;
            assert_eq!(samples, out, "lab id {intent:?} bpc={bpc}");
        }
    }

    // sRGB -> P3 -> sRGB round trip
    let to_p3 = Native.compile(&srgb, &p3, Options::default())?;
    let to_srgb = Native.compile(&p3, &srgb, Options::default())?;
    let mut grid = Vec::new();
    for r in 0..9 {
        for g in 0..9 {
            for b in 0..9 {
                grid.push((r * 65535 / 8) as u16);
                grid.push((g * 65535 / 8) as u16);
                grid.push((b * 65535 / 8) as u16);
            }
        }
    }
    let mut p3_buf = vec![0u16; grid.len()];
    let mut back = vec![0u16; grid.len()];
    to_p3.apply(&grid, &mut p3_buf)?;
    to_srgb.apply(&p3_buf, &mut back)?;
    let max_diff = grid
        .iter()
        .zip(&back)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(max_diff <= 32, "sRGB->P3->sRGB max u16 diff = {max_diff}");
    // Verify colorimetric round-trip error is negligible (< 0.01 ΔE00)
    let mut lab_orig = vec![0u16; grid.len()];
    let mut lab_back = vec![0u16; grid.len()];
    srgb_to_lab.apply(&grid, &mut lab_orig)?;
    srgb_to_lab.apply(&back, &mut lab_back)?;
    let mut max_de = 0.0f64;
    for (&a, &b) in lab_orig
        .as_chunks::<3>()
        .0
        .iter()
        .zip(lab_back.as_chunks::<3>().0)
    {
        let de = delta_e_2000(decode_lab16(a)?, decode_lab16(b)?, [1.0; 3])?;
        max_de = max_de.max(de);
    }
    assert!(max_de < 0.01, "sRGB->P3->sRGB max ΔE00 = {max_de}");
    Ok(())
}

#[test]
fn gray_profiles_xyz_and_lab_pcs_work_cleanly() -> TestResult {
    let limits = Limits::default();
    let gray_xyz_bytes = build_profile(
        4,
        *b"mntr",
        *b"GRAY",
        *b"XYZ ",
        &[
            (*b"wtpt", xyz_tag(IccD50::XYZ)),
            (*b"kTRC", curv_gamma(2.2)),
        ],
    );
    let gray_lab_bytes = build_profile(
        4,
        *b"mntr",
        *b"GRAY",
        *b"Lab ",
        &[
            (*b"wtpt", xyz_tag(IccD50::XYZ)),
            (*b"kTRC", curv_gamma(2.2)),
        ],
    );
    let srgb_bytes = builtin("srgb")?;
    let lab_bytes = builtin("lab")?;

    let gray_xyz = Profile::parse(&gray_xyz_bytes, &limits)?;
    let gray_lab = Profile::parse(&gray_lab_bytes, &limits)?;
    let srgb = Profile::parse(&srgb_bytes, &limits)?;
    let lab = Profile::parse(&lab_bytes, &limits)?;

    let ramp = [0u16, 16384, 32768, 49152, 65535];
    let mut out_a = [0u16; 15];
    let mut out_b = [0u16; 15];
    Native
        .compile(&gray_xyz, &lab, Options::default())?
        .apply(&ramp, &mut out_a)?;
    Native
        .compile(&gray_lab, &lab, Options::default())?
        .apply(&ramp, &mut out_b)?;
    for (a, b) in out_a.iter().zip(&out_b) {
        assert!(
            a.abs_diff(*b) <= 1,
            "gray XYZ vs Lab PCS: {out_a:?} vs {out_b:?}"
        );
    }

    // Round trip gray -> srgb -> gray
    let mut rgb = [0u16; 15];
    let mut back = [0u16; 5];
    Native
        .compile(&gray_xyz, &srgb, Options::default())?
        .apply(&ramp, &mut rgb)?;
    Native
        .compile(&srgb, &gray_xyz, Options::default())?
        .apply(&rgb, &mut back)?;
    for (a, b) in ramp.iter().zip(&back) {
        assert!(a.abs_diff(*b) <= 2, "gray round trip: {ramp:?} vs {back:?}");
    }
    Ok(())
}

#[test]
fn absolute_colorimetric_paper_white_and_legacy_v2_monitor_chad() -> TestResult {
    let limits = Limits::default();
    let paper_white = [0.85, 0.87, 0.72];

    // Minimal v4 prtr profile with identity Lab mAB/mBA and warm paper wtpt (no chad)
    let mut mab = Vec::new();
    mab.extend_from_slice(b"mAB ");
    mab.extend_from_slice(&[0; 4]);
    mab.push(3);
    mab.push(3);
    mab.extend_from_slice(&[0; 2]);
    mab.extend_from_slice(&32u32.to_be_bytes());
    mab.extend_from_slice(&[0; 16]);
    for _ in 0..3 {
        mab.extend_from_slice(b"curv");
        mab.extend_from_slice(&[0; 8]);
    }
    let mut mba = mab.clone();
    mba[0..4].copy_from_slice(b"mBA ");

    let paper_bytes = build_profile(
        4,
        *b"prtr",
        *b"Lab ",
        *b"Lab ",
        &[
            (*b"wtpt", xyz_tag(paper_white)),
            (*b"A2B1", mab.clone()),
            (*b"B2A1", mba),
        ],
    );
    let lab_bytes = builtin("lab")?;
    let paper = Profile::parse(&paper_bytes, &limits)?;
    let lab = Profile::parse(&lab_bytes, &limits)?;

    let white_lab_u16 = [65535u16, 0x8080, 0x8080];
    let mut abs_out = [0u16; 3];
    let mut rel_out = [0u16; 3];
    Native
        .compile(
            &paper,
            &lab,
            Options {
                intent: Intent::AbsoluteColorimetric,
                ..Options::default()
            },
        )?
        .apply(&white_lab_u16, &mut abs_out)?;
    Native
        .compile(
            &paper,
            &lab,
            Options {
                intent: Intent::RelativeColorimetric,
                ..Options::default()
            },
        )?
        .apply(&white_lab_u16, &mut rel_out)?;

    assert_eq!(rel_out, white_lab_u16);
    let expected_paper_lab =
        Xyz::<IccD50>::new(paper_white[0], paper_white[1], paper_white[2])?.to_lab()?;
    let got_paper_lab = decode_lab16(abs_out)?;
    let de = delta_e_2000(expected_paper_lab, got_paper_lab, [1.0; 3])?;
    assert!(
        de < 0.02,
        "paper white abs ΔE00 = {de} ({got_paper_lab:?} vs {expected_paper_lab:?})"
    );

    // Legacy v2 monitor without chad synthesizes Bradford(wtpt -> D50)
    let srgb_bytes = builtin("srgb")?;
    let srgb_v4 = Profile::parse(&srgb_bytes, &limits)?;
    let m_srgb = srgb_v4.matrix_trc()?.ok_or("srgb matrix_trc")?;
    let r_col = [
        m_srgb.matrix[0][0],
        m_srgb.matrix[1][0],
        m_srgb.matrix[2][0],
    ];
    let g_col = [
        m_srgb.matrix[0][1],
        m_srgb.matrix[1][1],
        m_srgb.matrix[2][1],
    ];
    let b_col = [
        m_srgb.matrix[0][2],
        m_srgb.matrix[1][2],
        m_srgb.matrix[2][2],
    ];
    let trc = srgb_v4.tag(*b"rTRC").ok_or("rTRC")?.to_vec();
    let d65_from_xy = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
    let v2_mntr_bytes = build_profile(
        2,
        *b"mntr",
        *b"RGB ",
        *b"XYZ ",
        &[
            (*b"wtpt", xyz_tag(d65_from_xy)),
            (*b"rXYZ", xyz_tag(r_col)),
            (*b"gXYZ", xyz_tag(g_col)),
            (*b"bXYZ", xyz_tag(b_col)),
            (*b"rTRC", trc.clone()),
            (*b"gTRC", trc.clone()),
            (*b"bTRC", trc),
        ],
    );
    let v2_mntr = Profile::parse(&v2_mntr_bytes, &limits)?;
    let abs_opts = Options {
        intent: Intent::AbsoluteColorimetric,
        ..Options::default()
    };
    let mut v4_white = [0u16; 3];
    let mut v2_white = [0u16; 3];
    Native
        .compile(&srgb_v4, &lab, abs_opts)?
        .apply(&[65535, 65535, 65535], &mut v4_white)?;
    Native
        .compile(&v2_mntr, &lab, abs_opts)?
        .apply(&[65535, 65535, 65535], &mut v2_white)?;
    for (a, b) in v4_white.iter().zip(&v2_white) {
        assert!(
            a.abs_diff(*b) <= 2,
            "v4 vs v2 mntr abs: {v4_white:?} vs {v2_white:?}"
        );
    }

    // Missing wtpt on non-Lab profile fails cleanly on AbsoluteColorimetric
    let no_wtpt_bytes = build_profile(
        4,
        *b"mntr",
        *b"GRAY",
        *b"XYZ ",
        &[(*b"kTRC", curv_gamma(2.2))],
    );
    let no_wtpt = Profile::parse(&no_wtpt_bytes, &limits)?;
    assert!(Native.compile(&no_wtpt, &lab, abs_opts).is_err());
    Ok(())
}

#[test]
fn bpc_maps_black_and_preserves_white_and_is_ignored_on_absolute() -> TestResult {
    let limits = Limits::default();
    // Elevated black-point gray profile: kTRC maps [0, 1] -> [0.02, 1.0] (L* ≈ 15.5)
    let mut ktrc = Vec::new();
    ktrc.extend_from_slice(b"curv");
    ktrc.extend_from_slice(&[0; 4]);
    ktrc.extend_from_slice(&2u32.to_be_bytes());
    let bp_u16 = (0.02 * 65535.0_f64).round() as u16;
    ktrc.extend_from_slice(&bp_u16.to_be_bytes());
    ktrc.extend_from_slice(&65535u16.to_be_bytes());

    let elevated_bytes = build_profile(
        4,
        *b"mntr",
        *b"GRAY",
        *b"XYZ ",
        &[(*b"wtpt", xyz_tag(IccD50::XYZ)), (*b"kTRC", ktrc)],
    );
    let elevated = Profile::parse(&elevated_bytes, &limits)?;
    let srgb_bytes = builtin("srgb")?;
    let srgb = Profile::parse(&srgb_bytes, &limits)?;

    // sRGB (Y_bp = 0) -> elevated (Y_bp = 0.02) WITH BPC:
    // source black [0,0,0] must map to destination black [0], white [65535;3] -> [65535].
    let mut out_bpc = [0u16; 2];
    Native
        .compile(
            &srgb,
            &elevated,
            Options {
                intent: Intent::RelativeColorimetric,
                bpc: true,
                ..Options::default()
            },
        )?
        .apply(&[0, 0, 0, 65535, 65535, 65535], &mut out_bpc)?;
    assert_eq!(out_bpc[0], 0);
    assert_eq!(out_bpc[1], 65535);

    // Mid-shadow [8192, 8192, 8192] should be lifted by BPC vs without BPC.
    let mut mid_no_bpc = [0u16; 1];
    let mut mid_bpc = [0u16; 1];
    Native
        .compile(
            &srgb,
            &elevated,
            Options {
                intent: Intent::RelativeColorimetric,
                bpc: false,
                ..Options::default()
            },
        )?
        .apply(&[8192, 8192, 8192], &mut mid_no_bpc)?;
    Native
        .compile(
            &srgb,
            &elevated,
            Options {
                intent: Intent::RelativeColorimetric,
                bpc: true,
                ..Options::default()
            },
        )?
        .apply(&[8192, 8192, 8192], &mut mid_bpc)?;
    assert!(
        mid_bpc[0] > mid_no_bpc[0],
        "BPC should lift shadows above floor: bpc={} vs no_bpc={}",
        mid_bpc[0],
        mid_no_bpc[0]
    );

    // BPC must be ignored on AbsoluteColorimetric
    let mut abs_no_bpc = [0u16; 3];
    let mut abs_bpc = [0u16; 3];
    Native
        .compile(
            &srgb,
            &elevated,
            Options {
                intent: Intent::AbsoluteColorimetric,
                bpc: false,
                ..Options::default()
            },
        )?
        .apply(
            &[0, 0, 0, 16384, 16384, 16384, 65535, 65535, 65535],
            &mut abs_no_bpc,
        )?;
    Native
        .compile(
            &srgb,
            &elevated,
            Options {
                intent: Intent::AbsoluteColorimetric,
                bpc: true,
                ..Options::default()
            },
        )?
        .apply(
            &[0, 0, 0, 16384, 16384, 16384, 65535, 65535, 65535],
            &mut abs_bpc,
        )?;
    assert_eq!(abs_no_bpc, abs_bpc);
    Ok(())
}

#[test]
fn channel_mismatch_and_single_bit_mutations_never_panic() -> TestResult {
    let limits = Limits::default();
    let lab_bytes = builtin("lab")?;
    let lab = Profile::parse(&lab_bytes, &limits)?;

    // Build an RGB profile whose A2B0 erroneously declares 4 input channels
    let mut bad_mab = Vec::new();
    bad_mab.extend_from_slice(b"mAB ");
    bad_mab.extend_from_slice(&[0; 4]);
    bad_mab.push(4);
    bad_mab.push(3);
    bad_mab.extend_from_slice(&[0; 2]);
    let b_off = 32u32;
    let a_off = 32u32 + 3 * 12;
    let clut_off = a_off + 4 * 12;
    bad_mab.extend_from_slice(&b_off.to_be_bytes());
    bad_mab.extend_from_slice(&0u32.to_be_bytes());
    bad_mab.extend_from_slice(&0u32.to_be_bytes());
    bad_mab.extend_from_slice(&clut_off.to_be_bytes());
    bad_mab.extend_from_slice(&a_off.to_be_bytes());
    for _ in 0..7 {
        bad_mab.extend_from_slice(b"curv");
        bad_mab.extend_from_slice(&[0; 8]);
    }
    let mut dims = [0u8; 16];
    dims[0..4].copy_from_slice(&[2, 2, 2, 2]);
    bad_mab.extend_from_slice(&dims);
    bad_mab.push(1);
    bad_mab.extend_from_slice(&[0; 3]);
    bad_mab.extend(std::iter::repeat_n(0u8, 16 * 3));

    let mismatched_bytes = build_profile(
        4,
        *b"mntr",
        *b"RGB ",
        *b"Lab ",
        &[(*b"wtpt", xyz_tag(IccD50::XYZ)), (*b"A2B0", bad_mab)],
    );
    let mismatched = Profile::parse(&mismatched_bytes, &limits)?;
    assert!(
        Native
            .compile(&mismatched, &lab, Options::default())
            .is_err()
    );

    // Single-bit mutation sweep across builtin sRGB and Lab profiles
    let seeds = [builtin("srgb")?, builtin("lab")?];
    let sample_in = [
        0u16, 16384, 32768, 65535, 32768, 0, 12345, 54321, 0, 65535, 65535, 65535,
    ];
    for seed in &seeds {
        sweep_single_bit_mutations(seed, &lab, &sample_in, &limits);
    }
    Ok(())
}

fn sweep_single_bit_mutations(seed: &[u8], lab: &Profile<'_>, sample_in: &[u16], limits: &Limits) {
    for idx in (0..seed.len()).step_by(3) {
        for bit in [0u8, 3, 7] {
            let mut mutated = seed.to_vec();
            mutated[idx] ^= 1 << bit;
            if let Ok(parsed) = Profile::parse(&mutated, limits) {
                exercise_mutated_profile(&parsed, lab, sample_in);
            }
        }
    }
}

fn exercise_mutated_profile(parsed: &Profile<'_>, lab: &Profile<'_>, sample_in: &[u16]) {
    for intent in [
        Intent::Perceptual,
        Intent::RelativeColorimetric,
        Intent::Saturation,
        Intent::AbsoluteColorimetric,
    ] {
        for bpc in [false, true] {
            let opts = Options {
                intent,
                bpc,
                ..Options::default()
            };
            if let Ok(tr) = Native.compile(parsed, lab, opts)
                && let Ok(in_ch) = cmm::channels(parsed.space)
            {
                let mut dst = vec![0u16; 3];
                let _ = tr.apply(&sample_in[..in_ch], &mut dst);
            }
            if let Ok(tr) = Native.compile(lab, parsed, opts)
                && let Ok(out_ch) = cmm::channels(parsed.space)
            {
                let mut dst = vec![0u16; out_ch];
                let _ = tr.apply(&sample_in[..3], &mut dst);
            }
        }
    }
}

#[test]
fn clut_interpolation_preserves_rgb_diagonal_and_lab_vertical_neutral() -> TestResult {
    let limits = Limits::default();
    let lab_bytes = builtin("lab")?;
    let lab = Profile::parse(&lab_bytes, &limits)?;

    // Build a 3x3x3 Lab B2A mBA profile whose vertical neutral column (a*=0, b*=0 => grid i1=1, i2=1)
    // maps to pure K = 1 - L*, while off-neutral corners carry chromatic ink.
    // Under Trilinear3D, (L*, 0.5, 0.5) interpolates ONLY along the vertical column (zero CMY bleed).
    let mut mba = Vec::new();
    mba.extend_from_slice(b"mBA ");
    mba.extend_from_slice(&[0; 4]);
    mba.push(3);
    mba.push(4);
    mba.extend_from_slice(&[0; 2]);
    let b_off = 32u32;
    let a_off = b_off + 3 * 12;
    let clut_off = a_off + 4 * 12;
    mba.extend_from_slice(&b_off.to_be_bytes());
    mba.extend_from_slice(&0u32.to_be_bytes());
    mba.extend_from_slice(&0u32.to_be_bytes());
    mba.extend_from_slice(&clut_off.to_be_bytes());
    mba.extend_from_slice(&a_off.to_be_bytes());
    for _ in 0..7 {
        mba.extend_from_slice(b"curv");
        mba.extend_from_slice(&[0; 8]);
    }
    let mut dims = [0u8; 16];
    dims[0..3].copy_from_slice(&[3, 3, 3]);
    mba.extend_from_slice(&dims);
    mba.push(2); // u16
    mba.extend_from_slice(&[0; 3]);
    for il in 0..3usize {
        for ia in 0..3usize {
            for ib in 0..3usize {
                push_vertical_neutral_clut_entry(&mut mba, il, ia, ib);
            }
        }
    }
    let cmyk_bytes = build_profile(
        4,
        *b"prtr",
        *b"CMYK",
        *b"Lab ",
        &[(*b"wtpt", xyz_tag(IccD50::XYZ)), (*b"B2A0", mba)],
    );
    let cmyk_prof = Profile::parse(&cmyk_bytes, &limits)?;
    let tr = Native.compile(
        &lab,
        &cmyk_prof,
        Options {
            intent: Intent::Perceptual,
            ..Options::default()
        },
    )?;
    // Neutral L* = 25%, 50%, 75% at a*=0, b*=0 (exact 0x8000 = 0.5 in normalized [0,1] -> grid index 1.0)
    // Note: in V4FullRange, 0.5 corresponds to u16 = 32768 (a* = -0.5), exact grid point ia=1, ib=1.
    let mut out = [0u16; 12];
    tr.apply(
        &[
            16384, 32768, 32768, // L=0.25 -> K=0.75
            32768, 32768, 32768, // L=0.50 -> K=0.50
            49152, 32768, 32768, // L=0.75 -> K=0.25
        ],
        &mut out,
    )?;
    // Exact zero CMY contamination along vertical Lab neutral column!
    for (i, chunk) in out.as_chunks::<4>().0.iter().enumerate() {
        assert!(
            chunk[0] <= 2 && chunk[1] <= 2 && chunk[2] <= 2,
            "neutral sample {i} had CMY bleed: {chunk:?}"
        );
    }
    assert!(out[3].abs_diff(49151) <= 2, "{:?}", &out[0..4]);
    assert!(out[7].abs_diff(32768) <= 2, "{:?}", &out[4..8]);
    assert!(out[11].abs_diff(16384) <= 2, "{:?}", &out[8..12]);
    Ok(())
}

fn push_vertical_neutral_clut_entry(mba: &mut Vec<u8>, il: usize, ia: usize, ib: usize) {
    let entry = if ia == 1 && ib == 1 {
        [0u16, 0, 0, ((2 - il) * 65535 / 2) as u16]
    } else {
        [40000u16, 30000, 20000, 10000]
    };
    for val in entry {
        mba.extend_from_slice(&val.to_be_bytes());
    }
}
