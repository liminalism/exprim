use exprim_color::cie::{IccD50, Lab, metrics::delta_e_2000};
use exprim_color::cmm::{CmykDeviceLink, ColorManagementModule, Intent, Native, Options, builtin};
use exprim_color::icc::{DeviceTransform, Limits, LutIntent, LutKind, Profile};
use exprim_ink::gamut::lab16;
use exprim_ink::ink::{
    BlackPolicy, DeviceLinkFormat, DeviceLinkOptions, InkBuildOptions, InkError, InkLimit,
    InkTable, SmoothnessConfig,
};
use std::path::PathBuf;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn analytical_readback(cmyk: [u16; 4]) -> std::result::Result<Lab<IccD50>, InkError> {
    let c = f64::from(cmyk[0]) / 65535.0;
    let m = f64::from(cmyk[1]) / 65535.0;
    let y = f64::from(cmyk[2]) / 65535.0;
    let k = f64::from(cmyk[3]) / 65535.0;
    let darkness = (0.25 * c + 0.25 * m + 0.25 * y + 0.85 * k).min(1.0);
    Lab::new(100.0 - 90.0 * darkness, 30.0 * (m - c), 30.0 * (y - c))
        .map_err(|_| InkError::Readback)
}

fn axis_code(index: usize, grid: usize) -> u16 {
    let span = grid - 1;
    ((index * 65_535 + span / 2) / span) as u16
}

fn read_clut_node(
    clut_bytes: &[u8],
    grid: usize,
    c: usize,
    m: usize,
    y: usize,
    k: usize,
) -> [u16; 4] {
    let idx = (((c * grid + m) * grid + y) * grid + k) * 8;
    [
        u16::from_be_bytes([clut_bytes[idx], clut_bytes[idx + 1]]),
        u16::from_be_bytes([clut_bytes[idx + 2], clut_bytes[idx + 3]]),
        u16::from_be_bytes([clut_bytes[idx + 4], clut_bytes[idx + 5]]),
        u16::from_be_bytes([clut_bytes[idx + 6], clut_bytes[idx + 7]]),
    ]
}

#[test]
fn icc_v4_and_v2_device_links_parse_cleanly_and_are_deterministic() -> Result<()> {
    let cap = 157_284; // 240%
    let press_sha = [0xab_u8; 32];
    let fixed_table = InkTable::build(InkLimit::new(cap)?, 3, analytical_readback)?;
    let gcr_table = InkTable::build_with_options(
        InkLimit::new(cap)?,
        3,
        InkBuildOptions {
            policy: BlackPolicy::pure_k_gcr_default(),
            smoothness: SmoothnessConfig::new(2.0, 1)?,
        },
        analytical_readback,
    )?;

    for (label, table) in [("fixed-k", &fixed_table), ("pure-k-gcr", &gcr_table)] {
        for format in [DeviceLinkFormat::IccV4Mab, DeviceLinkFormat::IccV2Mft2] {
            for grid_levels in [17_u8, 33_u8] {
                let opts = DeviceLinkOptions {
                    grid_levels,
                    format,
                };
                let bytes = table.to_icc_device_link(press_sha, opts)?;
                let repeat = table.to_icc_device_link(press_sha, opts)?;
                assert_eq!(
                    bytes, repeat,
                    "non-deterministic {label} {format:?} L={grid_levels}"
                );
                assert_eq!(bytes.len() % 4, 0);

                let parsed = Profile::parse(&bytes, &Limits::default())?;
                assert_eq!(
                    parsed.version,
                    match format {
                        DeviceLinkFormat::IccV4Mab => 4,
                        DeviceLinkFormat::IccV2Mft2 => 2,
                    }
                );
                assert_eq!(parsed.class, *b"link");
                assert_eq!(parsed.space, *b"CMYK");
                assert_eq!(parsed.pcs, *b"CMYK");
                assert_eq!(parsed.rendering_intent, 1);

                let desc = parsed.description()?.ok_or("missing desc tag")?;
                assert!(desc.contains(label), "desc missing policy: {desc}");
                assert!(desc.contains("TAC=240%"), "desc missing TAC: {desc}");
                assert!(
                    desc.contains(&format!("L={grid_levels}")),
                    "desc missing grid levels: {desc}"
                );
                assert!(
                    desc.contains("abababababababab"),
                    "desc missing press hash: {desc}"
                );

                let cprt = parsed.copyright()?.ok_or("missing cprt tag")?;
                assert!(cprt.contains("color-print-project"));

                let pseq = parsed.tag(*b"pseq").ok_or("missing pseq tag")?;
                assert_eq!(&pseq[..4], b"pseq");

                let a2b = parsed
                    .select_a2b(LutIntent::RelativeColorimetric)?
                    .ok_or("missing A2B0")?;
                let DeviceTransform::Lut { signature, lut } = a2b else {
                    return Err("expected Lut transform for link A2B0".into());
                };
                assert_eq!(signature, *b"A2B0");
                assert_eq!(lut.in_channels, 4);
                assert_eq!(lut.out_channels, 4);
                assert_eq!(
                    lut.kind,
                    match format {
                        DeviceLinkFormat::IccV4Mab => LutKind::MAb,
                        DeviceLinkFormat::IccV2Mft2 => LutKind::Mft2,
                    }
                );

                // Extract raw CLUT bytes from the parsed A2B0 tag and check pure-K + corners.
                let tag = parsed.tag(*b"A2B0").ok_or("missing A2B0 tag slice")?;
                let clut_data = match format {
                    DeviceLinkFormat::IccV4Mab => &tag[100..],
                    DeviceLinkFormat::IccV2Mft2 => &tag[68..tag.len() - 16],
                };
                let grid = usize::from(grid_levels);
                assert_eq!(clut_data.len(), grid.pow(4) * 8);

                // Pure-K axis is exact identity at every CLUT grid node.
                for k_idx in 0..grid {
                    let expected_k = axis_code(k_idx, grid);
                    assert_eq!(
                        read_clut_node(clut_data, grid, 0, 0, 0, k_idx),
                        [0, 0, 0, expected_k]
                    );
                }

                // Sample corners and interior points match table.evaluate exactly.
                for (c, m, y, k) in [
                    (0, 0, 0, 0),
                    (grid - 1, grid - 1, grid - 1, 0),
                    (grid - 1, grid - 1, grid - 1, grid - 1),
                    (grid / 2, grid - 1, grid / 2, grid / 2),
                ] {
                    let input = [
                        axis_code(c, grid),
                        axis_code(m, grid),
                        axis_code(y, grid),
                        axis_code(k, grid),
                    ];
                    assert_eq!(
                        read_clut_node(clut_data, grid, c, m, y, k),
                        table.evaluate(input)
                    );
                }
            }
        }
    }

    // Unsupported grid sizes must be rejected cleanly.
    for bad_grid in [0_u8, 2, 9, 16, 32, 34, 65] {
        let opts = DeviceLinkOptions {
            grid_levels: bad_grid,
            format: DeviceLinkFormat::IccV4Mab,
        };
        assert_eq!(
            fixed_table.to_icc_device_link(press_sha, opts).err(),
            Some(InkError::InvalidOptions)
        );
    }
    Ok(())
}

#[test]
fn pinned_240_boundary_witness_geometry_33_vs_17_levels() -> Result<()> {
    // Pinned 240% TAC witness:
    // At M=65535, Y=65535, K=0, exact C cap = 26,214.
    let cap = 157_284;
    let press_sha = [0x24_u8; 32];
    let table = InkTable::build(InkLimit::new(cap)?, 3, |_| {
        Lab::new(50.0, 0.0, 0.0).map_err(|_| InkError::Readback)
    })?;

    let w0 = [24_580_u16, 65_535, 65_535, 0]; // feasible
    let w1 = [26_200_u16, 65_535, 65_535, 0]; // feasible (14 codes below cap)
    let w2 = [28_650_u16, 65_535, 65_535, 0]; // violating (+2,436 codes above cap)

    // Native CPINKTAB table enforces exact feasible identity AND strict TAC ceiling.
    assert_eq!(table.evaluate(w0), w0);
    assert_eq!(table.evaluate(w1), w1);
    assert!(table.evaluate(w2).into_iter().map(u32::from).sum::<u32>() <= cap);

    // Along the edge M=65535, Y=65535, K=0, linearly interpolate C inside the uniform CLUT
    // for 17 levels vs 33 levels to verify the exact boundary-cell geometry.
    let interp_c_edge = |clut_data: &[u8], grid: usize, c_val: u16| -> [u16; 4] {
        let span = grid - 1;
        let pos = u32::from(c_val) * span as u32;
        let lo = (pos / 65_535) as usize;
        let rem = pos % 65_535;
        let hi = (lo + 1).min(span);
        let a = read_clut_node(clut_data, grid, lo, span, span, 0);
        let b = read_clut_node(clut_data, grid, hi, span, span, 0);
        let mut out = [0_u16; 4];
        for ch in 0..4 {
            let v = (u64::from(a[ch]) * u64::from(65_535 - rem)
                + u64::from(b[ch]) * u64::from(rem)
                + 32_767)
                / 65_535;
            out[ch] = v as u16;
        }
        out
    };

    let link17 = table.to_icc_device_link(
        press_sha,
        DeviceLinkOptions {
            grid_levels: 17,
            format: DeviceLinkFormat::IccV4Mab,
        },
    )?;
    let link33 = table.to_icc_device_link(
        press_sha,
        DeviceLinkOptions {
            grid_levels: 33,
            format: DeviceLinkFormat::IccV4Mab,
        },
    )?;
    let p17 = Profile::parse(&link17, &Limits::default())?;
    let p33 = Profile::parse(&link33, &Limits::default())?;
    let clut17 = &p17.tag(*b"A2B0").ok_or("missing 17 A2B0")?[100..];
    let clut33 = &p33.tag(*b"A2B0").ok_or("missing 33 A2B0")?[100..];

    let w1_17 = interp_c_edge(clut17, 17, w1[0]);
    let w1_33 = interp_c_edge(clut33, 33, w1[0]);
    let dev17: u32 = w1
        .into_iter()
        .zip(w1_17)
        .map(|(a, b)| u32::from(a.abs_diff(b)))
        .sum();
    let dev33: u32 = w1
        .into_iter()
        .zip(w1_33)
        .map(|(a, b)| u32::from(a.abs_diff(b)))
        .sum();

    // 33-level grid strictly cuts the feasible boundary distortion compared to 17-level,
    // while still honestly exhibiting non-zero cell-straddling deviation because node[13]=26,624 > 26,214.
    assert!(
        dev33 < dev17,
        "expected 33-level witness distortion ({dev33}) < 17-level ({dev17}); w1_33={w1_33:?}, w1_17={w1_17:?}"
    );
    assert!(
        dev33 > 0,
        "33-level uniform CLUT still straddles cap at node[13]=26624; w1_33={w1_33:?}"
    );

    // Also compile and apply both 17-level and 33-level links through pure-Rust CmykDeviceLink.
    let dl17 = CmykDeviceLink::compile(&p17)?;
    let dl33 = CmykDeviceLink::compile(&p33)?;
    let mut out17 = [w0, w1, w2];
    let mut out33 = [w0, w1, w2];
    dl17.apply(&mut out17);
    dl33.apply(&mut out33);
    let cmm_dev17: u32 = w1
        .into_iter()
        .zip(out17[1])
        .map(|(a, b)| u32::from(a.abs_diff(b)))
        .sum();
    let cmm_dev33: u32 = w1
        .into_iter()
        .zip(out33[1])
        .map(|(a, b)| u32::from(a.abs_diff(b)))
        .sum();
    assert!(
        cmm_dev33 < cmm_dev17,
        "CmykDeviceLink 33-level dev ({cmm_dev33}) should be < 17-level ({cmm_dev17}): out33={out33:?} out17={out17:?}"
    );
    assert!(
        cmm_dev33 > 0,
        "CmykDeviceLink 33-level still straddles cap: {out33:?}"
    );

    // Pure-K axis through CmykDeviceLink has 0 drift at exact endpoints (0, 65535) and <= 1 across all codes.
    let mut pure_k = Vec::with_capacity(65);
    for idx in 0..33usize {
        pure_k.push([0, 0, 0, axis_code(idx, 33)]);
    }
    for idx in 0..32usize {
        let mid = (u32::from(axis_code(idx, 33)) + u32::from(axis_code(idx + 1, 33))) / 2;
        pure_k.push([0, 0, 0, mid as u16]);
    }
    let expected_k = pure_k.clone();
    dl33.apply(&mut pure_k);
    for (i, (&got, &want)) in pure_k.iter().zip(&expected_k).enumerate() {
        let tol = if want[3] == 0 || want[3] == u16::MAX {
            0
        } else {
            1
        };
        for ch in 0..4 {
            assert!(
                got[ch].abs_diff(want[ch]) <= tol,
                "pure-K drift at {i}: got={got:?} want={want:?}"
            );
        }
    }
    Ok(())
}

fn held_out_recipes(cap: u32, count: usize, mut state: u32) -> Vec<[u16; 4]> {
    (0..)
        .map(|_| {
            [(); 4].map(|()| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 16) as u16
            })
        })
        .filter(|patch| patch.iter().copied().map(u32::from).sum::<u32>() > cap)
        .take(count)
        .collect()
}

fn ramp_curvature(table: &InkTable) -> u16 {
    let ramps: [fn(u16) -> [u16; 4]; 4] = [
        |t| [t, t, t, 0],
        |t| [t, t, t, 19_660],
        |t| [t, 65_535, 65_535, 0],
        |t| [65_535, t, 65_535, 32_768],
    ];
    let mut max_curv = 0_u16;
    for ramp in ramps {
        let mut samples = Vec::with_capacity(257);
        let mut t = 0_u32;
        while t <= 65_535 {
            samples.push(table.evaluate(ramp(t as u16)));
            if t == 65_535 {
                break;
            }
            t = (t + 256).min(65_535);
        }
        for triple in samples.windows(3) {
            for ((&a, &b), &c) in triple[0].iter().zip(&triple[1]).zip(&triple[2]) {
                let d1 = i32::from(b) - i32::from(a);
                let d2 = i32::from(c) - i32::from(b);
                max_curv = max_curv.max(d2.abs_diff(d1).min(u32::from(u16::MAX)) as u16);
            }
        }
    }
    max_curv
}

fn locate_reference_data() -> PathBuf {
    if let Ok(path) = std::env::var("EXPRIM_REFERENCE_DATA") {
        return PathBuf::from(path);
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for candidate in [
        manifest.join("../../reference-data"),
        manifest.join("../../../color-print-project/reference-data"),
    ] {
        if candidate.is_dir() {
            return candidate;
        }
    }
    manifest.join("../../reference-data")
}

#[test]
#[ignore = "requires reference-data FOGRA51/52 ICC profiles; run in --release with -- --ignored --nocapture"]
fn fogra51_and_fogra52_240_tac_native_cmm_gates() -> Result<()> {
    let ref_dir = locate_reference_data();
    let lab_bytes = builtin("lab")?;
    let lab_profile = Profile::parse(&lab_bytes, &Limits::default())?;
    let cap = 157_284_u32;
    let limit = InkLimit::new(cap)?;
    let source = held_out_recipes(cap, 8192, 0x6570_6d79);
    let source_flat: Vec<u16> = source.iter().copied().flatten().collect();

    for (name, max_gcr_mean, max_gcr_p95) in [
        ("PSOcoated_v3", 0.55_f64, 1.50_f64),
        ("PSOuncoated_v3_FOGRA52", 0.45_f64, 1.25_f64),
    ] {
        let press_bytes = std::fs::read(ref_dir.join(format!("{name}.icc")))?;
        let press_profile = Profile::parse(&press_bytes, &Limits::default())?;
        let hash_hex = press_profile.hash();
        let mut press_sha = [0_u8; 32];
        for (i, slot) in press_sha.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&hash_hex[i * 2..i * 2 + 2], 16)?;
        }
        let readback = Native.compile(
            &press_profile,
            &lab_profile,
            Options {
                intent: Intent::RelativeColorimetric,
                ..Options::default()
            },
        )?;
        let mut target_flat = vec![0_u16; source.len() * 3];
        readback.apply(&source_flat, &mut target_flat)?;

        let eval_stats = |recipes: &[[u16; 4]]| -> Result<(f64, f64)> {
            let flat: Vec<u16> = recipes.iter().copied().flatten().collect();
            let mut out_flat = vec![0_u16; recipes.len() * 3];
            readback.apply(&flat, &mut out_flat)?;
            let mut diffs = Vec::with_capacity(recipes.len());
            for (&t, &p) in target_flat
                .as_chunks::<3>()
                .0
                .iter()
                .zip(out_flat.as_chunks::<3>().0)
            {
                let lt = lab16(t)?;
                let lp = lab16(p)?;
                diffs.push(delta_e_2000(lt, lp, [1.0; 3])?);
            }
            diffs.sort_by(f64::total_cmp);
            let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
            let p95 = diffs[(diffs.len() * 95).div_ceil(100) - 1];
            Ok((mean, p95))
        };

        let build = |opts: InkBuildOptions| -> Result<InkTable> {
            Ok(InkTable::build_with_options(limit, 9, opts, |recipe| {
                let mut lab_out = [0_u16; 3];
                readback
                    .apply(&recipe, &mut lab_out)
                    .map_err(|_| InkError::Readback)?;
                lab16(lab_out).map_err(|_| InkError::Readback)
            })?)
        };

        let fixed = build(InkBuildOptions::default())?;
        let smooth_fixed = build(InkBuildOptions {
            policy: BlackPolicy::FixedK,
            smoothness: SmoothnessConfig::recommended(),
        })?;
        let gcr_raw = build(InkBuildOptions {
            policy: BlackPolicy::pure_k_gcr_default(),
            smoothness: SmoothnessConfig::default(),
        })?;
        let gcr = build(InkBuildOptions {
            policy: BlackPolicy::pure_k_gcr_default(),
            smoothness: SmoothnessConfig::recommended(),
        })?;

        let fixed_out: Vec<_> = source.iter().map(|&p| fixed.evaluate(p)).collect();
        let smooth_out: Vec<_> = source.iter().map(|&p| smooth_fixed.evaluate(p)).collect();
        let gcr_raw_out: Vec<_> = source.iter().map(|&p| gcr_raw.evaluate(p)).collect();
        let gcr_out: Vec<_> = source.iter().map(|&p| gcr.evaluate(p)).collect();

        let (fixed_mean, fixed_p95) = eval_stats(&fixed_out)?;
        let (smooth_mean, smooth_p95) = eval_stats(&smooth_out)?;
        let (gcr_raw_mean, gcr_raw_p95) = eval_stats(&gcr_raw_out)?;
        let (gcr_mean, gcr_p95) = eval_stats(&gcr_out)?;

        let dl_bytes = gcr.to_icc_device_link(press_sha, DeviceLinkOptions::default())?;
        let dl_profile = Profile::parse(&dl_bytes, &Limits::default())?;
        let dl = CmykDeviceLink::compile(&dl_profile)?;
        let mut dl_out = source.clone();
        dl.apply(&mut dl_out);
        let (dl_mean, dl_p95) = eval_stats(&dl_out)?;

        println!(
            "{name} 240% FixedK(w=0): mean={fixed_mean:.4} p95={fixed_p95:.4} jump={} curv={}",
            fixed.max_neighbor_jump(),
            ramp_curvature(&fixed)
        );
        println!(
            "{name} 240% SmoothFixedK: mean={smooth_mean:.4} p95={smooth_p95:.4} jump={} curv={}",
            smooth_fixed.max_neighbor_jump(),
            ramp_curvature(&smooth_fixed)
        );
        println!(
            "{name} 240% PureKGcr(w=0): mean={gcr_raw_mean:.4} p95={gcr_raw_p95:.4} jump={} curv={}",
            gcr_raw.max_neighbor_jump(),
            ramp_curvature(&gcr_raw)
        );
        println!(
            "{name} 240% PureKGcr+Smooth: mean={gcr_mean:.4} p95={gcr_p95:.4} jump={} curv={}",
            gcr.max_neighbor_jump(),
            ramp_curvature(&gcr)
        );
        println!("{name} 240% 33-lvl DeviceLink: mean={dl_mean:.4} p95={dl_p95:.4}");

        assert!(smooth_fixed.max_neighbor_jump() < fixed.max_neighbor_jump());
        assert!(gcr.max_neighbor_jump() < gcr_raw.max_neighbor_jump());
        assert!(ramp_curvature(&gcr) < ramp_curvature(&gcr_raw));
        assert!(smooth_mean <= fixed_mean + 0.03);
        assert!(gcr_mean <= max_gcr_mean && gcr_p95 <= max_gcr_p95);
        assert!((dl_mean - gcr_mean).abs() <= 0.02 && (dl_p95 - gcr_p95).abs() <= 0.02);
        for &p in &gcr_out {
            assert!(p.into_iter().map(u32::from).sum::<u32>() <= cap);
        }
        for k in 0..=u16::MAX {
            assert_eq!(gcr.evaluate([0, 0, 0, k]), [0, 0, 0, k]);
        }
    }
    Ok(())
}
