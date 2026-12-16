use exprim_color::cie::{IccD50, Lab, metrics::delta_e_2000};
use exprim_ink::ink::{
    BlackPolicy, InkBuildOptions, InkError, InkLimit, InkTable, SmoothnessConfig,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Analytical press model where K provides much higher darkening per ink unit than CMY.
fn gcr_analytical_readback(cmyk: [u16; 4]) -> std::result::Result<Lab<IccD50>, InkError> {
    let c = f64::from(cmyk[0]) / 65535.0;
    let m = f64::from(cmyk[1]) / 65535.0;
    let y = f64::from(cmyk[2]) / 65535.0;
    let k = f64::from(cmyk[3]) / 65535.0;
    let darkness = (0.25 * c + 0.25 * m + 0.25 * y + 0.85 * k).min(1.0);
    let l = 100.0 - 90.0 * darkness;
    let a = 40.0 * (m - c);
    let b = 40.0 * (y - c);
    Lab::new(l, a, b).map_err(|_| InkError::Readback)
}

fn ink_sum(cmyk: [u16; 4]) -> u32 {
    cmyk.into_iter().map(u32::from).sum()
}

#[test]
fn pure_k_gcr_dramatically_improves_dark_cmy_accuracy_and_locks_pure_k() -> Result<()> {
    let cap = 157_284; // 240%
    let limit = InkLimit::new(cap)?;
    let fixed_k = InkTable::build(limit, 5, gcr_analytical_readback)?;
    let gcr = InkTable::build_with_options(
        limit,
        5,
        InkBuildOptions {
            policy: BlackPolicy::pure_k_gcr_default(),
            smoothness: SmoothnessConfig::default(),
        },
        gcr_analytical_readback,
    )?;

    // Every single pure-K input across the entire 16-bit axis must stay exact identity.
    for k in 0..=u16::MAX {
        assert_eq!(gcr.evaluate([0, 0, 0, k]), [0, 0, 0, k]);
    }

    // Dark 3-color CMY mixture (300% total, 0% K) violates 240% TAC.
    // Fixed-K cannot add K, whereas PureKAnchorGcr substitutes K to recover the target Lab.
    let dark_cmy = [65_535, 65_535, 65_535, 0];
    let target = gcr_analytical_readback(dark_cmy)?;
    let fixed_out = fixed_k.evaluate(dark_cmy);
    let gcr_out = gcr.evaluate(dark_cmy);
    assert_eq!(fixed_out[3], 0);
    assert!(gcr_out[3] > 0, "expected GCR to add K, got {gcr_out:?}");
    assert!(ink_sum(gcr_out) <= cap);

    let de_fixed = delta_e_2000(target, gcr_analytical_readback(fixed_out)?, [1.0; 3])?;
    let de_gcr = delta_e_2000(target, gcr_analytical_readback(gcr_out)?, [1.0; 3])?;
    assert!(
        de_gcr < 0.25 && de_gcr < de_fixed * 0.1,
        "expected GCR ΔE00 ({de_gcr:.4}) << FixedK ΔE00 ({de_fixed:.4})"
    );

    // Feasible recipes stay exact identity; violating recipes obey cap and monotonic K.
    for c in [0_u16, 15_000, 40_000, 65_535] {
        for m in [0_u16, 25_000, 65_535] {
            assert_gcr_yk_grid(&gcr, c, m, cap);
        }
    }
    Ok(())
}

fn assert_gcr_yk_grid(table: &InkTable, c: u16, m: u16, cap: u32) {
    for y in [0_u16, 35_000, 65_535] {
        for k in [0_u16, 20_000, 65_535] {
            assert_gcr_sample(table, [c, m, y, k], cap);
        }
    }
}

fn assert_gcr_sample(table: &InkTable, src: [u16; 4], cap: u32) {
    let out = table.evaluate(src);
    assert!(ink_sum(out) <= cap, "{src:?} -> {out:?}");
    if ink_sum(src) <= cap {
        assert_eq!(out, src);
    } else {
        assert!(out[3] >= src[3], "monotonic_k violated: {src:?} -> {out:?}");
    }
}

#[test]
fn pure_k_gcr_enforces_max_k_and_boundary_continuity() -> Result<()> {
    let cap = 157_284;
    let limit = InkLimit::new(cap)?;
    let max_k = 45_000;
    let monotonic = InkTable::build_with_options(
        limit,
        5,
        InkBuildOptions {
            policy: BlackPolicy::PureKAnchorGcr {
                max_k,
                monotonic_k: true,
                gcr_strength: 0.5,
            },
            smoothness: SmoothnessConfig::new(2.0, 2)?,
        },
        gcr_analytical_readback,
    )?;

    // Violating samples with source K <= max_k must stay within [source_k, max_k].
    for src in [
        [65_535, 65_535, 65_535, 0],
        [65_535, 65_535, 65_535, 20_000],
        [65_535, 65_535, 65_535, 45_000],
    ] {
        let out = monotonic.evaluate(src);
        assert!(ink_sum(out) <= cap);
        assert!(out[3] >= src[3] && out[3] <= max_k, "{src:?} -> {out:?}");
    }

    // Violating sample with source K > max_k under monotonic_k=true never drops K below source.
    let high_k = [65_535, 65_535, 65_535, 60_000];
    let high_k_out = monotonic.evaluate(high_k);
    assert!(ink_sum(high_k_out) <= cap);
    assert_eq!(high_k_out[3], high_k[3]);

    // Non-monotonic GCR caps violating samples (beyond ramp) at max_k even when source K > max_k.
    let non_monotonic = InkTable::build_with_options(
        limit,
        5,
        InkBuildOptions {
            policy: BlackPolicy::PureKAnchorGcr {
                max_k,
                monotonic_k: false,
                gcr_strength: 0.0,
            },
            smoothness: SmoothnessConfig::default(),
        },
        gcr_analytical_readback,
    )?;
    let nm_out = non_monotonic.evaluate(high_k);
    assert!(ink_sum(nm_out) <= cap);
    assert!(nm_out[3] <= max_k, "{high_k:?} -> {nm_out:?}");

    // Pure-K anchor remains exact even above max_k!
    assert_eq!(non_monotonic.evaluate([0, 0, 0, 65_535]), [0, 0, 0, 65_535]);

    // One-code crossing of the TAC boundary stays <= 34 codes across all 4 channels.
    for edge in [
        [26_214, 65_535, 65_535, 0],
        [65_535, 40_000, 31_749, 20_000],
        [65_535, 26_214, 0, 65_535],
    ] {
        let mut one_over = edge;
        if one_over[0] < u16::MAX {
            one_over[0] += 1;
        } else {
            one_over[1] += 1;
        }
        for table in [&monotonic, &non_monotonic] {
            assert_eq!(table.evaluate(edge), edge);
            let out = table.evaluate(one_over);
            assert!(ink_sum(out) <= cap);
            assert!(
                edge.into_iter().zip(out).all(|(a, b)| a.abs_diff(b) <= 34),
                "{edge:?} -> {out:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn invalid_gcr_options_are_rejected() -> Result<()> {
    let limit = InkLimit::new(157_284)?;
    for policy in [
        BlackPolicy::PureKAnchorGcr {
            max_k: 0,
            monotonic_k: true,
            gcr_strength: 0.0,
        },
        BlackPolicy::PureKAnchorGcr {
            max_k: 65_535,
            monotonic_k: true,
            gcr_strength: -0.01,
        },
        BlackPolicy::PureKAnchorGcr {
            max_k: 65_535,
            monotonic_k: true,
            gcr_strength: 1.01,
        },
        BlackPolicy::PureKAnchorGcr {
            max_k: 65_535,
            monotonic_k: true,
            gcr_strength: f32::NAN,
        },
        BlackPolicy::PureKAnchorGcr {
            max_k: 65_535,
            monotonic_k: true,
            gcr_strength: f32::INFINITY,
        },
    ] {
        let opts = InkBuildOptions {
            policy,
            smoothness: SmoothnessConfig::default(),
        };
        assert_eq!(
            InkTable::build_with_options(limit, 3, opts, gcr_analytical_readback).err(),
            Some(InkError::InvalidOptions)
        );
    }
    Ok(())
}
