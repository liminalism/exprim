#[cfg(feature = "oracle-lcms")]
use exprim_color::cie::{self, IccD50, Lab, metrics::delta_e_2000};
#[cfg(feature = "oracle-lcms")]
use exprim_color::cmm::{
    ColorManagementModule, Intent, LittleCms, Native, Options, builtin, channels,
};
#[cfg(feature = "oracle-lcms")]
use exprim_color::icc::{Limits, Profile};
#[cfg(feature = "oracle-lcms")]
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[cfg(any(feature = "oracle-lcms", feature = "oracle-mox"))]
type TestResult = Result<(), Box<dyn std::error::Error>>;

#[cfg(feature = "oracle-lcms")]
fn reference_data_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("EXPRIM_REFERENCE_DATA") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return p;
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for candidate in [
        manifest.join("../../reference-data"),
        manifest.join("../reference-data"),
        PathBuf::from(r"D:\projects\color-print-project\reference-data"),
    ] {
        if candidate.is_dir() {
            return candidate;
        }
    }
    manifest.join("../../reference-data")
}

#[cfg(feature = "oracle-lcms")]
fn decode_lab16([l, a, b]: [u16; 3]) -> Result<Lab<IccD50>, cie::Error> {
    Lab::new(
        f64::from(l) * 100.0 / 65535.0,
        f64::from(a) / 257.0 - 128.0,
        f64::from(b) / 257.0 - 128.0,
    )
}

#[cfg(feature = "oracle-lcms")]
fn rgb_grid_33_plus_neutral() -> Vec<u16> {
    let levels = 33usize;
    let base = levels * levels * levels;
    let mut grid = Vec::with_capacity((base + 1025 * 7) * 3);
    for mut idx in 0..base {
        for _ in 0..3 {
            grid.push(((idx % levels) * 65535 / (levels - 1)) as u16);
            idx /= levels;
        }
    }
    for n in (0..=1024).map(|i| (i * 65535 / 1024) as u16) {
        let d = if n <= 16383 { 32 } else { 128 };
        grid.extend([n; 3]);
        for ch in 0..3 {
            let mut lighter = [n; 3];
            lighter[ch] = n.saturating_add(d);
            grid.extend(lighter);
            let mut darker = [n; 3];
            darker[ch] = n.saturating_sub(d);
            grid.extend(darker);
        }
    }
    grid
}

#[cfg(feature = "oracle-lcms")]
fn cmyk_grid(levels: usize) -> Vec<u16> {
    let total = levels.pow(4);
    let mut grid = Vec::with_capacity(total * 4);
    for mut idx in 0..total {
        for _ in 0..4 {
            grid.push(((idx % levels) * 65535 / (levels - 1)) as u16);
            idx /= levels;
        }
    }
    grid
}

#[cfg(feature = "oracle-lcms")]
struct DiffStats {
    mean_de: f64,
    max_de: f64,
    max_u16: u16,
}

#[cfg(feature = "oracle-lcms")]
fn run_lcms_exact(
    src: &Profile<'_>,
    dst: &Profile<'_>,
    grid: &[u16],
    opts: Options<'_>,
    out_buf: &mut [u16],
) -> TestResult {
    use lcms2::{Flags, PixelFormat as F, ThreadContext};
    let fmt = |s: [u8; 4]| match &s {
        b"RGB " => F::RGB_16,
        b"Lab " => F::Lab_16,
        b"CMYK" => F::CMYK_16,
        _ => F::GRAY_16,
    };
    let intent = match opts.intent {
        Intent::AbsoluteColorimetric => lcms2::Intent::AbsoluteColorimetric,
        Intent::Saturation => lcms2::Intent::Saturation,
        Intent::RelativeColorimetric => lcms2::Intent::RelativeColorimetric,
        Intent::Perceptual => lcms2::Intent::Perceptual,
    };
    let flags = if opts.bpc {
        Flags::NO_CACHE | Flags::NO_OPTIMIZE | Flags::BLACKPOINT_COMPENSATION
    } else {
        Flags::NO_CACHE | Flags::NO_OPTIMIZE
    };
    let ctx = ThreadContext::new();
    let p_src = lcms2::Profile::new_icc_context(&ctx, src.bytes())?;
    let p_dst = lcms2::Profile::new_icc_context(&ctx, dst.bytes())?;
    let tr = lcms2::Transform::<u8, u8, _, _>::new_flags_context(
        &ctx,
        &p_src,
        fmt(src.space),
        &p_dst,
        fmt(dst.space),
        intent,
        flags,
    )?;
    tr.transform_pixels(
        bytemuck::cast_slice(grid),
        bytemuck::cast_slice_mut(out_buf),
    );
    Ok(())
}

#[cfg(feature = "oracle-lcms")]
fn compare_native_vs_lcms(
    src: &Profile<'_>,
    dst: &Profile<'_>,
    lab_pcs: &Profile<'_>,
    grid: &[u16],
    opts: Options<'_>,
    exact_lcms: bool,
) -> Result<DiffStats, Box<dyn std::error::Error>> {
    let in_ch = channels(src.space)?;
    let out_ch = channels(dst.space)?;
    let pixels = grid.len() / in_ch;

    let native_tr = Native.compile(src, dst, opts)?;
    let mut native_dev = vec![0u16; pixels * out_ch];
    native_tr.apply(grid, &mut native_dev)?;

    let mut lcms_dev = vec![0u16; pixels * out_ch];
    if exact_lcms {
        run_lcms_exact(src, dst, grid, opts, &mut lcms_dev)?;
    } else {
        LittleCms
            .compile(src, dst, opts)?
            .apply(grid, &mut lcms_dev)?;
    }

    let max_u16 = native_dev
        .iter()
        .zip(&lcms_dev)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);

    let (native_lab, lcms_lab) = if dst.bytes() == lab_pcs.bytes() {
        (native_dev, lcms_dev)
    } else {
        let mut n_lab = vec![0u16; pixels * 3];
        let mut l_lab = vec![0u16; pixels * 3];
        let rel = Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        };
        run_lcms_exact(dst, lab_pcs, &native_dev, rel, &mut n_lab)?;
        run_lcms_exact(dst, lab_pcs, &lcms_dev, rel, &mut l_lab)?;
        (n_lab, l_lab)
    };

    let mut sum = 0.0;
    let mut max_de = 0.0f64;
    for (&n_px, &l_px) in native_lab
        .as_chunks::<3>()
        .0
        .iter()
        .zip(lcms_lab.as_chunks::<3>().0)
    {
        let a = decode_lab16(n_px)?;
        let b = decode_lab16(l_px)?;
        let de = delta_e_2000(a, b, [1.0; 3])?;
        sum += de;
        if de > max_de {
            max_de = de;
        }
    }
    Ok(DiffStats {
        mean_de: sum / pixels as f64,
        max_de,
        max_u16,
    })
}

#[cfg(feature = "oracle-mox")]
#[test]
fn builtins_parse_in_mox_and_match_native() -> TestResult {
    use exprim_color::cmm::{ColorManagementModule, Mox, Native, Options, builtin};
    use exprim_color::icc::{Limits, Profile};

    let limits = Limits::default();
    let srgb_bytes = builtin("srgb")?;
    let p3_bytes = builtin("p3")?;
    let lab_bytes = builtin("lab")?;

    let srgb = Profile::parse(&srgb_bytes, &limits)?;
    let p3 = Profile::parse(&p3_bytes, &limits)?;
    let lab = Profile::parse(&lab_bytes, &limits)?;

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

    let mut mox_p3 = vec![0u16; grid.len()];
    let mut native_p3 = vec![0u16; grid.len()];
    Mox.compile(&srgb, &p3, Options::default())?
        .apply(&grid, &mut mox_p3)?;
    Native
        .compile(&srgb, &p3, Options::default())?
        .apply(&grid, &mut native_p3)?;
    let max_u16 = mox_p3
        .iter()
        .zip(&native_p3)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_u16 <= 32,
        "sRGB->P3 Mox vs Native max u16 diff = {max_u16}"
    );

    let mut mox_lab = vec![0u16; grid.len()];
    Mox.compile(&srgb, &lab, Options::default())?
        .apply(&grid, &mut mox_lab)?;
    Ok(())
}

#[cfg(feature = "oracle-lcms")]
#[test]
fn builtins_parse_in_lcms_and_mox_and_match_native() -> TestResult {
    let limits = Limits::default();
    let srgb_bytes = builtin("srgb")?;
    let p3_bytes = builtin("p3")?;
    let lab_bytes = builtin("lab")?;

    let srgb = Profile::parse(&srgb_bytes, &limits)?;
    let p3 = Profile::parse(&p3_bytes, &limits)?;
    let lab = Profile::parse(&lab_bytes, &limits)?;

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

    #[cfg(feature = "oracle-mox")]
    {
        // Verify Mox accepts our self-encoded ICC v4 builtins cleanly.
        let mut mox_out = vec![0u16; grid.len()];
        exprim_color::cmm::Mox
            .compile(&srgb, &p3, Options::default())?
            .apply(&grid, &mut mox_out)?;
        exprim_color::cmm::Mox
            .compile(&srgb, &lab, Options::default())?
            .apply(&grid, &mut mox_out)?;
    }

    // sRGB <-> P3 across all 4 intents + BPC matches LittleCms tightly.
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
            let s_p3 = compare_native_vs_lcms(&srgb, &p3, &lab, &grid, opts, true)?;
            assert!(
                s_p3.mean_de < 0.01 && s_p3.max_de < 0.05 && s_p3.max_u16 <= 3,
                "srgb->p3 {intent:?} bpc={bpc}: mean={:.5} max={:.5} u16={}",
                s_p3.mean_de,
                s_p3.max_de,
                s_p3.max_u16
            );
        }
    }

    // sRGB -> Lab colorimetric intents match LittleCms tightly.
    for intent in [Intent::RelativeColorimetric, Intent::AbsoluteColorimetric] {
        for bpc in [false, true] {
            let opts = Options {
                intent,
                bpc,
                ..Options::default()
            };
            let s_lab = compare_native_vs_lcms(&srgb, &lab, &lab, &grid, opts, true)?;
            assert!(
                s_lab.mean_de < 0.01 && s_lab.max_de < 0.05,
                "srgb->lab {intent:?} bpc={bpc}: mean={:.5} max={:.5} u16={}",
                s_lab.mean_de,
                s_lab.max_de,
                s_lab.max_u16
            );
        }
    }
    Ok(())
}

#[cfg(feature = "oracle-lcms")]
#[test]
fn pinned_press_srgb_to_cmyk_matches_lcms_all_intents_and_bpc() -> TestResult {
    let root = reference_data_dir();
    let profiles = [
        "Coated_Fogra39L_VIGC_300.icc",
        "GRACoL2006_Coated1v2.icc",
        "PSOcoated_v3.icc",
        "PSOuncoated_v3_FOGRA52.icc",
    ];
    if !profiles.iter().all(|name| root.join(name).exists()) {
        return Ok(());
    }

    let limits = Limits::default();
    let srgb_bytes = builtin("srgb")?;
    let lab_bytes = builtin("lab")?;
    let srgb = Profile::parse(&srgb_bytes, &limits)?;
    let lab = Profile::parse(&lab_bytes, &limits)?;
    let grid = rgb_grid_33_plus_neutral();
    assert_eq!(grid.len() / 3, 43_112);

    for name in profiles {
        let bytes = std::fs::read(root.join(name))?;
        let press = Profile::parse(&bytes, &limits)?;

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
                // Exact un-resampled Little CMS oracle (NO_CACHE | NO_OPTIMIZE)
                let exact = compare_native_vs_lcms(&srgb, &press, &lab, &grid, opts, true)?;
                println!(
                    "sRGB->{name} {intent:?} bpc={bpc} [exact]: mean={:.5} max={:.5} u16={}",
                    exact.mean_de, exact.max_de, exact.max_u16
                );
                assert!(
                    exact.mean_de < 0.05 && exact.max_de < 0.25,
                    "sRGB->{name} {intent:?} bpc={bpc}: mean={:.5} (limit 0.05), max={:.5} (limit 0.25), u16={}",
                    exact.mean_de,
                    exact.max_de,
                    exact.max_u16
                );

                // Default LittleCms wrapper (NO_CACHE) mean check
                let def = compare_native_vs_lcms(&srgb, &press, &lab, &grid, opts, false)?;
                assert!(
                    def.mean_de < 0.05,
                    "sRGB->{name} {intent:?} bpc={bpc} [default lcms]: mean={:.5} (limit 0.05)",
                    def.mean_de
                );
            }
        }

        // Reverse press -> Lab (Relative & Absolute) and press -> sRGB (ProofMode::Paper & Relative)
        let rev_grid = cmyk_grid(7);
        for intent in [Intent::RelativeColorimetric, Intent::AbsoluteColorimetric] {
            let opts = Options {
                intent,
                ..Options::default()
            };
            let to_lab = compare_native_vs_lcms(&press, &lab, &lab, &rev_grid, opts, true)?;
            assert!(
                to_lab.mean_de < 0.05 && to_lab.max_de < 0.15,
                "{name}->Lab {intent:?}: mean={:.5} max={:.5}",
                to_lab.mean_de,
                to_lab.max_de
            );

            let to_srgb = compare_native_vs_lcms(&press, &srgb, &lab, &rev_grid, opts, true)?;
            assert!(
                to_srgb.mean_de < 0.05 && to_srgb.max_de < 0.20,
                "{name}->sRGB {intent:?}: mean={:.5} max={:.5}",
                to_srgb.mean_de,
                to_srgb.max_de
            );
        }
    }
    Ok(())
}

#[cfg(feature = "oracle-lcms")]
#[test]
fn fogra51_fogra52_17x4_cross_press_matches_lcms_all_intents() -> TestResult {
    let root = reference_data_dir();
    let f51_path = root.join("PSOcoated_v3.icc");
    let f52_path = root.join("PSOuncoated_v3_FOGRA52.icc");
    if !f51_path.exists() || !f52_path.exists() {
        return Ok(());
    }

    let limits = Limits::default();
    let f51_bytes = std::fs::read(&f51_path)?;
    let f52_bytes = std::fs::read(&f52_path)?;
    let lab_bytes = builtin("lab")?;

    let f51 = Profile::parse(&f51_bytes, &limits)?;
    let f52 = Profile::parse(&f52_bytes, &limits)?;
    let lab = Profile::parse(&lab_bytes, &limits)?;

    let grid = cmyk_grid(17);
    assert_eq!(grid.len() / 4, 83_521);

    for (label, src, dst) in [
        ("FOGRA51->FOGRA52", &f51, &f52),
        ("FOGRA52->FOGRA51", &f52, &f51),
    ] {
        for intent in [
            Intent::Perceptual,
            Intent::RelativeColorimetric,
            Intent::Saturation,
            Intent::AbsoluteColorimetric,
        ] {
            let opts = Options {
                intent,
                ..Options::default()
            };
            let stats = compare_native_vs_lcms(src, dst, &lab, &grid, opts, true)?;
            println!(
                "{label} 17^4 {intent:?}: mean={:.5} max={:.5} max_u16={}",
                stats.mean_de, stats.max_de, stats.max_u16
            );
            assert!(
                stats.max_de < 0.15,
                "{label} {intent:?}: max ΔE00={:.5} (limit 0.15), mean={:.5}, max_u16={}",
                stats.max_de,
                stats.mean_de,
                stats.max_u16
            );
        }
    }

    // M5 worst saturation patch: [12446, 2164, 13928, 60185] against exact un-resampled LCMS
    let patch = [12446u16, 2164, 13928, 60185];
    let sat = Options {
        intent: Intent::Saturation,
        ..Options::default()
    };
    for (label, src, dst) in [
        ("FOGRA51->FOGRA52", &f51, &f52),
        ("FOGRA52->FOGRA51", &f52, &f51),
    ] {
        let mut n_out = [0u16; 4];
        let mut l_out = [0u16; 4];
        Native.compile(src, dst, sat)?.apply(&patch, &mut n_out)?;
        run_lcms_exact(src, dst, &patch, sat, &mut l_out)?;
        let worst = n_out
            .iter()
            .zip(&l_out)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        println!(
            "{label} M5 saturation patch: native={n_out:?} lcms_exact={l_out:?} max_u16={worst}"
        );
        assert!(
            worst < 32,
            "{label} M5 worst saturation patch diff = {worst} (limit 32): native={n_out:?} lcms={l_out:?}"
        );
    }

    Ok(())
}

#[cfg(feature = "oracle-lcms")]
#[test]
#[ignore = "release-mode throughput benchmark"]
fn native_strip_throughput_bench() -> TestResult {
    let root = reference_data_dir();
    let f51_path = root.join("PSOcoated_v3.icc");
    let f52_path = root.join("PSOuncoated_v3_FOGRA52.icc");
    if !f51_path.exists() || !f52_path.exists() {
        return Ok(());
    }
    let limits = Limits::default();
    let srgb_bytes = builtin("srgb")?;
    let f51_bytes = std::fs::read(&f51_path)?;
    let f52_bytes = std::fs::read(&f52_path)?;
    let srgb = Profile::parse(&srgb_bytes, &limits)?;
    let f51 = Profile::parse(&f51_bytes, &limits)?;
    let f52 = Profile::parse(&f52_bytes, &limits)?;

    // Realistic smooth raster strip (1000x1000 gradient scanlines)
    let pixels = 1_000_000usize;
    let mut rgb_src = Vec::with_capacity(pixels * 3);
    let mut cmyk_src = Vec::with_capacity(pixels * 4);
    for y in 0..1000usize {
        for x in 0..1000usize {
            let r = (x * 65535 / 999) as u16;
            let g = (y * 65535 / 999) as u16;
            let b = (((x + y) / 2) * 65535 / 999) as u16;
            let k = ((y / 2) * 65535 / 999) as u16;
            rgb_src.extend([r, g, b]);
            cmyk_src.extend([r, g, b, k]);
        }
    }
    let mut cmyk_dst = vec![0u16; pixels * 4];
    let mut rgb_dst = vec![0u16; pixels * 3];

    let rel = Options::default();
    let rgb_to_cmyk = Native.compile(&srgb, &f51, rel)?;
    let cmyk_to_rgb = Native.compile(&f51, &srgb, rel)?;
    let cmyk_to_cmyk = Native.compile(&f51, &f52, rel)?;

    // Warm up
    rgb_to_cmyk.apply(&rgb_src[..3000], &mut cmyk_dst[..4000])?;
    cmyk_to_rgb.apply(&cmyk_src[..4000], &mut rgb_dst[..3000])?;
    cmyk_to_cmyk.apply(&cmyk_src[..4000], &mut cmyk_dst[..4000])?;

    let t0 = Instant::now();
    rgb_to_cmyk.apply(&rgb_src, &mut cmyk_dst)?;
    let dt_r2c = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    cmyk_to_rgb.apply(&cmyk_src, &mut rgb_dst)?;
    let dt_c2r = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    cmyk_to_cmyk.apply(&cmyk_src, &mut cmyk_dst)?;
    let dt_c2c = t2.elapsed().as_secs_f64();

    println!(
        "Native throughput (1M px): RGB->CMYK = {:.1} MPix/s, CMYK->RGB = {:.1} MPix/s, CMYK->CMYK = {:.1} MPix/s",
        (pixels as f64 / 1e6) / dt_r2c,
        (pixels as f64 / 1e6) / dt_c2r,
        (pixels as f64 / 1e6) / dt_c2c,
    );
    Ok(())
}
