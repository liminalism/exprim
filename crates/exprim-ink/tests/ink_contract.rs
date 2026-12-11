use exprim_color::cie::{IccD50, Lab};
use exprim_ink::ink::{
    BlackPolicy, InkBuildOptions, InkError, InkLimit, InkTable, SmoothnessConfig,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn lightness(cmyk: [u16; 4]) -> std::result::Result<Lab<IccD50>, InkError> {
    Lab::new(100.0 * f64::from(cmyk[0]) / 65535.0, 0.0, 0.0).map_err(|_| InkError::Readback)
}

#[test]
fn dark_ink_budget_is_preserved_at_nodes_and_between_them() -> Result<()> {
    let limit = InkLimit::new(131_070)?;
    let table = InkTable::build(limit, 3, lightness)?;
    for input in [
        [65_535, 65_535, 65_535, 65_535],
        [24_813, 59_127, 44_529, 35_471],
        [1, 65_535, 1, 65_535],
        [0, 0, 0, 44_509],
        [22, 13_333, 1, 932],
    ] {
        let result = table.evaluate(input);
        let sum = |recipe: [u16; 4]| recipe.into_iter().map(u32::from).sum::<u32>();
        assert_eq!(result[3], input[3]);
        assert!(sum(result) <= 131_070, "{input:?} -> {result:?}");
        if sum(input) <= 131_070 {
            assert_eq!(result, input);
        }
        assert_eq!(result, table.evaluate(input));
    }
    Ok(())
}

#[test]
fn table_search_exploits_colour_under_the_same_cap() -> Result<()> {
    let mut samples = 0usize;
    let table = InkTable::build(InkLimit::new(65_535)?, 3, |input| {
        samples += 1;
        lightness(input)
    })?;
    assert!(samples > 0);
    // With L*=100*C/65535, the authored corner has L*=100. Scaling its three
    // equal chromatic inks by 1/3 gives L*=33 1/3, while a pure C keeps L*=100.
    assert_eq!(
        table.evaluate([65_535, 65_535, 65_535, 0]),
        [65_535, 0, 0, 0]
    );
    Ok(())
}

#[test]
fn invalid_budgets_and_failed_readback_are_rejected() -> Result<()> {
    assert!(InkLimit::new(65_534).is_err());
    assert!(InkLimit::new(262_141).is_err());
    let limit = InkLimit::new(65_535)?;
    assert!(InkTable::build(limit, 1, lightness).is_err());
    assert!(InkTable::build(limit, 18, lightness).is_err());
    assert!(matches!(
        InkTable::build(limit, 3, |_| Err(InkError::Readback)),
        Err(InkError::Readback)
    ));
    Ok(())
}

#[test]
fn every_k_code_is_preserved_between_lattice_nodes() -> Result<()> {
    let cap = 157_284;
    let table = InkTable::build(InkLimit::new(cap)?, 9, lightness)?;
    for k in 0..=u16::MAX {
        let [c, m, y, actual_k] = table.evaluate([u16::MAX, u16::MAX, u16::MAX, k]);
        assert_eq!(actual_k, k);
        assert!(u32::from(c) + u32::from(m) + u32::from(y) + u32::from(k) <= cap);
    }
    Ok(())
}

#[test]
fn one_code_above_the_cap_does_not_produce_a_plate_step() -> Result<()> {
    let table = InkTable::build(InkLimit::new(65_535)?, 3, lightness)?;
    for c in [9_000, 18_000, 30_000, 43_000] {
        for m in [4_000, 10_000, 15_000] {
            let edge = [c, m, 65_535 - c - m, 0];
            let one_over = [c, m, edge[2] + 1, 0];
            assert_eq!(table.evaluate(edge), edge);
            let inks = table.evaluate(one_over);
            assert!(
                edge.into_iter().zip(inks).all(|(a, b)| a.abs_diff(b) <= 34),
                "{edge:?} -> {inks:?} after crossing the cap by one code"
            );
        }
    }
    Ok(())
}

fn metamer_flip_readback(cmyk: [u16; 4]) -> std::result::Result<Lab<IccD50>, InkError> {
    // C and M contribute equally to L*, while a tiny a* bias flips sign across Y+K=65535.
    // Independent per-node optimization flips between pure C and pure M across adjacent slices.
    let c = f64::from(cmyk[0]) / 65535.0;
    let m = f64::from(cmyk[1]) / 65535.0;
    let yk = u32::from(cmyk[2]) + u32::from(cmyk[3]);
    let l = 50.0 * (c + m).min(2.0);
    let sign = if yk > 65_535 { 1.0 } else { -1.0 };
    let a = sign * 0.4 * (c - m);
    Lab::new(l, a, 0.0).map_err(|_| InkError::Readback)
}

#[test]
fn laplacian_smoothness_reduces_neighbor_jumps_and_preserves_invariants() -> Result<()> {
    let cap = 131_070;
    let limit = InkLimit::new(cap)?;
    let unregularized = InkTable::build(limit, 5, metamer_flip_readback)?;
    let zero_smooth = InkTable::build_with_options(
        limit,
        5,
        InkBuildOptions {
            policy: BlackPolicy::FixedK,
            smoothness: SmoothnessConfig::default(),
        },
        metamer_flip_readback,
    )?;
    assert_eq!(unregularized.nodes(), zero_smooth.nodes());

    let smooth_opts = InkBuildOptions {
        policy: BlackPolicy::FixedK,
        smoothness: SmoothnessConfig::new(4.0, 2)?,
    };
    let smooth = InkTable::build_with_options(limit, 5, smooth_opts, metamer_flip_readback)?;
    let smooth_repeat = InkTable::build_with_options(limit, 5, smooth_opts, metamer_flip_readback)?;
    assert_eq!(smooth.nodes(), smooth_repeat.nodes());

    assert!(
        smooth.max_neighbor_jump() < unregularized.max_neighbor_jump(),
        "expected smoothness to reduce max neighbor jump: smooth={} vs unregularized={}",
        smooth.max_neighbor_jump(),
        unregularized.max_neighbor_jump()
    );

    // Verify fixed-K, TAC cap, feasible identity, and one-code boundary continuity hold.
    for input in [
        [65_535, 65_535, 65_535, 65_535],
        [65_535, 65_535, 30_000, 12_345],
        [30_000, 30_000, 30_000, 30_000],
        [0, 0, 0, 50_000],
    ] {
        let out = smooth.evaluate(input);
        let sum = |r: [u16; 4]| r.into_iter().map(u32::from).sum::<u32>();
        assert_eq!(out[3], input[3]);
        assert!(sum(out) <= cap);
        if sum(input) <= cap {
            assert_eq!(out, input);
        }
    }

    let edge = [65_535, 65_535, 0, 0];
    let one_over = [65_535, 65_535, 1, 0];
    assert_eq!(smooth.evaluate(edge), edge);
    let step_out = smooth.evaluate(one_over);
    assert!(
        edge.into_iter()
            .zip(step_out)
            .all(|(a, b)| a.abs_diff(b) <= 34),
        "{edge:?} -> {step_out:?}"
    );
    Ok(())
}

#[test]
fn invalid_smoothness_options_are_rejected() -> Result<()> {
    let limit = InkLimit::new(157_284)?;
    for bad in [
        SmoothnessConfig {
            weight: -0.1,
            passes: 2,
        },
        SmoothnessConfig {
            weight: f32::NAN,
            passes: 1,
        },
        SmoothnessConfig {
            weight: f32::INFINITY,
            passes: 1,
        },
        SmoothnessConfig {
            weight: 1.0,
            passes: 9,
        },
    ] {
        let opts = InkBuildOptions {
            policy: BlackPolicy::FixedK,
            smoothness: bad,
        };
        assert_eq!(
            InkTable::build_with_options(limit, 3, opts, lightness).err(),
            Some(InkError::InvalidOptions)
        );
    }
    Ok(())
}
