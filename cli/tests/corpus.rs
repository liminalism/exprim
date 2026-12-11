#![cfg(feature = "oracle-lcms")]

mod common;

#[cfg(feature = "oracle-mox")]
use exprim::cmm::Mox;
use exprim::{
    cmm::{ColorManagementModule, Intent, LittleCms, Native, Options, builtin},
    icc::{Limits, Profile},
};
use std::{error::Error, process::Command};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn grid(args: &[&str], device: u16, tolerances: [f64; 3]) -> Result<()> {
    let output = Command::new(env!("CARGO_BIN_EXE_exprim"))
        .arg("diff")
        .args(args)
        .output()?;
    let report = String::from_utf8(output.stdout)?;
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let device_row = report
        .lines()
        .find_map(|line| line.strip_prefix("max device difference "))
        .ok_or("missing device statistics")?;
    let (max_device, _) = device_row
        .split_once('/')
        .ok_or("invalid device statistics")?;
    assert!(
        max_device.parse::<u16>()? <= device,
        "{args:?}: {device_row}"
    );
    let row = report
        .lines()
        .find(|line| line.starts_with("grid "))
        .ok_or("missing grid statistics")?;
    println!("{args:?} | {device_row} | {row}");
    let fields: Vec<_> = row.split_whitespace().collect();
    for (index, limit) in [3, 5, 7].into_iter().zip(tolerances) {
        assert!(
            fields[index].parse::<f64>()? <= limit,
            "{args:?}: {row}, limit {limit}"
        );
    }
    Ok(())
}

#[test]
fn matrix_rgb_and_lab_endpoints() -> Result<()> {
    let limits = Limits::default();
    let srgb = builtin("srgb")?;
    let lab = builtin("lab")?;
    assert_eq!(srgb, builtin("srgb")?);
    assert_eq!(lab, builtin("lab")?);
    let srgb = Profile::parse(&srgb, &limits)?;
    let lab = Profile::parse(&lab, &limits)?;
    let options = Options {
        intent: Intent::RelativeColorimetric,
        ..Options::default()
    };
    let mut encoded = [0; 6];
    let mut backends: Vec<&dyn ColorManagementModule> = vec![&Native, &LittleCms];
    #[cfg(feature = "oracle-mox")]
    backends.push(&Mox);
    for backend in backends {
        backend
            .compile(&srgb, &lab, options)?
            .apply(&[0, 0, 0, u16::MAX, u16::MAX, u16::MAX], &mut encoded)?;
        assert!(encoded[0] < 100 && encoded[3] > 65435, "{encoded:?}");
        for &chroma in &[encoded[1], encoded[2], encoded[4], encoded[5]] {
            assert!(chroma.abs_diff(0x8080) <= 32, "{encoded:?}");
        }
    }
    // Default `--oracle` compares Native vs LittleCms (device diff <= 2/65535).
    grid(&["srgb", "p3", "--oracle"], 2, [0.02, 0.10, 0.10])?;
    // Explicit `--backend mox --oracle` remains available when `oracle-mox` is enabled.
    #[cfg(feature = "oracle-mox")]
    grid(
        &["srgb", "p3", "--backend", "mox", "--oracle"],
        16,
        [0.20, 0.45, 0.55],
    )?;
    Ok(())
}

#[test]
#[ignore = "requires the hash-pinned ICC Registry profiles in EXPRIM_REFERENCE_DATA"]
fn press_profiles_match_within_declared_regression_limits() -> Result<()> {
    let root = common::reference_data_dir().ok_or("reference-data directory not found")?;
    let srgb = builtin("srgb")?;
    let lab = builtin("lab")?;
    let limits = Limits::default();
    let source = Profile::parse(&srgb, &limits)?;
    let pcs = Profile::parse(&lab, &limits)?;
    let relative = Options {
        intent: Intent::RelativeColorimetric,
        ..Options::default()
    };
    let absolute = Options {
        intent: Intent::AbsoluteColorimetric,
        ..Options::default()
    };

    for (name, forward_device, forward, reverse_device, reverse) in [
        (
            "Coated_Fogra39L_VIGC_300",
            1_200,
            [0.05, 0.15, 0.50],
            4,
            [0.005, 0.01, 0.015],
        ),
        (
            "GRACoL2006_Coated1v2",
            2_000,
            [0.05, 0.15, 0.70],
            4,
            [0.005, 0.01, 0.015],
        ),
        (
            "PSOcoated_v3",
            2_200,
            [0.05, 0.25, 0.55],
            4,
            [0.005, 0.01, 0.015],
        ),
        (
            "PSOuncoated_v3_FOGRA52",
            3_400,
            [0.05, 0.20, 0.55],
            4,
            [0.005, 0.01, 0.015],
        ),
    ] {
        let file = root.join(format!("{name}.icc"));
        let path = file.to_str().ok_or("profile path is not UTF-8")?;
        let bytes = std::fs::read(&file)?;
        let profile = Profile::parse(&bytes, &limits)?;
        assert_eq!(profile.space, *b"CMYK");
        let mut patches = [0; 9];
        let mut engines: Vec<&dyn ColorManagementModule> = vec![&Native, &LittleCms];
        #[cfg(feature = "oracle-mox")]
        engines.push(&Mox);
        for engine in engines {
            engine.compile(&profile, &pcs, relative)?.apply(
                &[0, 0, 0, 0, 0, 0, 0, u16::MAX, u16::MAX, u16::MAX, 0, 0],
                &mut patches,
            )?;
            assert!(
                patches[0] > patches[3] && patches[0] > patches[6],
                "{name}: {patches:?}"
            );
            assert!(patches[0] - patches[3] > 30_000, "{name}: {patches:?}");
        }
        for intent in ["relative", "perceptual", "saturation", "absolute"] {
            grid(
                &[
                    "srgb",
                    path,
                    "--oracle",
                    "--intent",
                    intent,
                    "--levels",
                    "33",
                    "--neutral-focus",
                ],
                forward_device,
                forward,
            )?;
            grid(
                &[
                    "srgb",
                    path,
                    "--oracle",
                    "--intent",
                    intent,
                    "--bpc",
                    "--levels",
                    "33",
                    "--neutral-focus",
                ],
                forward_device,
                forward,
            )?;
        }
        for intent in ["relative", "absolute"] {
            grid(
                &[path, "lab", "--oracle", "--intent", intent],
                reverse_device,
                reverse,
            )?;
        }

        // Mox still refuses AbsoluteColorimetric CMYK explicitly.
        #[cfg(feature = "oracle-mox")]
        assert!(matches!(
            Mox.compile(&source, &profile, absolute),
            Err(exprim::cmm::Error::Unsupported(_))
        ));

        // Native and LittleCms both support AbsoluteColorimetric CMYK with substrate shift.
        for engine in [&Native as &dyn ColorManagementModule, &LittleCms] {
            let abs = engine.compile(&source, &profile, absolute)?;
            let rel = engine.compile(&source, &profile, relative)?;
            let mut abs_white = [0; 4];
            let mut rel_white = [0; 4];
            abs.apply(&[u16::MAX; 3], &mut abs_white)?;
            rel.apply(&[u16::MAX; 3], &mut rel_white)?;
            assert_ne!(abs_white, rel_white, "{name}");
        }
    }

    let f51 = root.join("PSOcoated_v3.icc");
    let f52 = root.join("PSOuncoated_v3_FOGRA52.icc");
    let f51_path = f51.to_str().ok_or("FOGRA51 path is not UTF-8")?;
    let f52_path = f52.to_str().ok_or("FOGRA52 path is not UTF-8")?;
    for (src, dst) in [(f51_path, f52_path), (f52_path, f51_path)] {
        for intent in ["perceptual", "relative", "saturation", "absolute"] {
            grid(
                &[src, dst, "--oracle", "--intent", intent, "--levels", "17"],
                300,
                [0.08, 0.30, 0.45],
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned FOGRA51 and FOGRA52 profiles in EXPRIM_REFERENCE_DATA"]
fn saturation_worst_patches_approach_the_original_profile_table() -> Result<()> {
    let root = common::reference_data_dir().ok_or("reference-data directory not found")?;
    let srgb = builtin("srgb")?;
    let limits = Limits::default();
    let source = Profile::parse(&srgb, &limits)?;
    let saturation = Options {
        intent: Intent::Saturation,
        ..Options::default()
    };
    for (name, rgb, reference) in [
        (
            "PSOcoated_v3",
            [13599, 13567, 13567],
            [2531, 963, 495, 55233],
        ),
        (
            "PSOuncoated_v3_FOGRA52",
            [15647, 15615, 15615],
            [3081, 1091, 552, 50813],
        ),
    ] {
        let bytes = std::fs::read(root.join(format!("{name}.icc")))?;
        let press = Profile::parse(&bytes, &limits)?;

        let mut native_actual = [0; 4];
        Native
            .compile(&source, &press, saturation)?
            .apply(&rgb, &mut native_actual)?;
        assert!(
            native_actual
                .into_iter()
                .zip(reference)
                .all(|(a, b)| a.abs_diff(b) <= 32),
            "Native {name} at {rgb:?}: {native_actual:?}, direct {reference:?}"
        );

        #[cfg(feature = "oracle-mox")]
        {
            let mut mox_actual = [0; 4];
            Mox.compile(&source, &press, saturation)?
                .apply(&rgb, &mut mox_actual)?;
            assert!(
                mox_actual
                    .into_iter()
                    .zip(reference)
                    .all(|(a, b)| a.abs_diff(b) <= 655),
                "Mox {name} at {rgb:?}: {mox_actual:?}, direct {reference:?}"
            );
        }
    }
    Ok(())
}
