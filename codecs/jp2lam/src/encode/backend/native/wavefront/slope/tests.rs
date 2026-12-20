use super::{
    SlopeTuning, calibrated_lambda, lambda_multiplier, max_slope_steps, prefix_score_steps,
};

#[test]
fn lambda_multiplier_holds_then_tapers_on_the_high_quality_shoulder() {
    assert_eq!(lambda_multiplier(0), 0.19);
    assert_eq!(lambda_multiplier(90), 0.19);
    assert_eq!(lambda_multiplier(92), 0.18);
    assert_eq!(lambda_multiplier(95), 0.165);
    assert_eq!(lambda_multiplier(99), 0.165);
    assert_eq!(lambda_multiplier(100), 0.165);
}

#[test]
fn shallow_cutoffs_preserve_the_quality_ladder_and_weak_chroma() {
    for depth in 0..=3 {
        let mut last = [f64::MAX; 2];
        for quality in 0..=99 {
            let target = super::SlopeTarget::ApproxQuality {
                quality,
                pixels: 4096,
                depth,
            };
            let mut luma = None;
            let y = target.component_tuning(1e9, &mut luma).lambda;
            let c = target.component_tuning(10.0, &mut luma).lambda;
            assert!(y <= last[0] && c <= last[1]);
            assert!(quality == 0 || c < 10.0);
            last = [y, c];
        }
        assert_eq!(last, [0.0, 0.0]);
    }
}

#[test]
fn calibrated_lambda_keeps_the_existing_quality_curve_shape() {
    // q100 is the mathematical lossless point: zero lambda.
    assert_eq!(calibrated_lambda(100, 4096, 1.0, 5), 0.0);
    // No slope information or an enormous slope leaves the raw curve alone.
    assert_eq!(
        calibrated_lambda(75, 4096, 0.0, 5),
        calibrated_lambda(75, 4096, f64::MAX, 5)
    );
    // A weak image scales the whole curve down toward its best slope.
    let weak = calibrated_lambda(75, 4096, 1.0, 5);
    let strong = calibrated_lambda(75, 4096, 1.0e12, 5);
    assert!(weak < strong);
}

#[test]
fn hull_slope_ignores_zero_byte_prefixes() {
    let slope = max_slope_steps([(0.0, 0.0), (4.0, 2.0)].into_iter(), 1.0);
    assert!((slope - 4.0 / (2.0 + 2.0)).abs() < 1e-12, "slope {slope}");
}

#[test]
fn prefix_score_includes_the_empty_prefix_and_charges_header() {
    let steps = [(4.0, 2.0), (1.0, 1.0)];
    // A huge lambda rejects even the first plane: the empty prefix wins at 0.
    assert_eq!(
        prefix_score_steps(steps.iter().copied(), 1.0, 100.0, 1.0, 2.0),
        0.0
    );
    // A small lambda keeps both planes.
    let all = prefix_score_steps(steps.iter().copied(), 1.0, 0.1, 1.0, 2.0);
    assert!(all > 0.0);
}

#[test]
fn cost_factor_uses_committed_ratio_with_shrinkage() {
    let tuning = SlopeTuning {
        lambda: 1.0,
        document: false,
    };
    assert!((tuning.cost_factor(100, 100.0) - 1.0).abs() < 1e-12);
    assert!(tuning.cost_factor(0, 1000.0) < 1.0);
    assert!(tuning.cost_factor(1000, 1.0) > 1.0);
}
