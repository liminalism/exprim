use exprim_color::cie::{metrics::*, raster::*, *};
use palette::color_difference::Ciede2000;
#[test]
fn palette_and_conversions() -> Result<(), Error> {
    let mut seed = 19u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut max_error = 0.0_f64;
    for _ in 0..16384 {
        let mut sample = || [next() * 100., next() * 240. - 120., next() * 240. - 120.];
        let [l, a, b] = sample();
        let [m, c, d] = sample();
        let first = Lab::<D65>::new(l, a, b)?;
        let second = Lab::new(m, c, d)?;
        let reference = palette::Lab::<palette::white_point::D65, f64>::new(l, a, b)
            .difference(palette::Lab::new(m, c, d));
        max_error = max_error.max((reference - delta_e_2000(first, second, [1.; 3])?).abs());
        let xyz = first.to_xyz()?;
        for round in [
            xyz.to_lab()?,
            first.to_lch()?.to_lab()?,
            xyz.to_xyy()?.to_xyz()?.to_lab()?,
            xyz.adapt::<CieD50>()?.adapt::<D65>()?.to_lab()?,
        ] {
            assert!(delta_e_76(first, round)? < 1e-5)
        }
    }
    // Palette 0.7.7 can leave mean hue above 360 degrees in the rotation term.
    assert!(max_error < 2e-4, "{max_error}");
    Ok(())
}
#[test]
fn discontinuity() -> Result<(), Error> {
    let at = |angle| Lch::<CieD50>::new(50., 2.5, angle)?.to_lab();
    let de = |angle| delta_e_2000(at(143.)?, at(angle)?, [1.; 3]);
    let jump = (de(323. - 1e-7)? - de(323. + 1e-7)?).abs();
    assert!((jump - 0.2734).abs() < 1e-4, "{jump}");
    Ok(())
}
#[test]
fn raster_metrics_and_errors() -> Result<(), Error> {
    let samples = [0., 1., 2., 3., 2., 1.];
    for method in [Quantiles::Exact, Quantiles::Histogram] {
        let s = summarize(samples.map(Ok), 3, 2, 2., method)?;
        assert_eq!(s.position, (0, 1));
        assert_eq!(s.p99, 3.);
        assert_eq!(s.p95, 3.);
        assert_eq!(s.mean, 1.5);
        assert_eq!(s.fraction_above, 1. / 6.);
    }
    assert!(Lab::<D65>::new(0., f64::NAN, 0.).is_err());
    let a = Lab::<D65>::new(50., 0., 0.)?;
    let b = Lab::new(54., 0., 0.)?;
    assert_eq!(delta_e_94(a, b, Application::GraphicArts)?, 4.);
    assert_eq!(delta_e_94(a, b, Application::Textiles)?, 2.);
    assert!((cmc(a, b, 2., 1.)? - 2. / (0.040975 * 50. / (1. + 0.01765 * 50.))).abs() < 1e-12);
    assert!(delta_e_2000(a, b, [0., 1., 1.]).is_err());
    assert_eq!(
        compare_rgba_bgra(&[255, 0, 0, 255], &[0, 0, 255, 255], 1, 1, 2.)?.maximum,
        0.
    );
    assert!(compare_rgba_bgra(&[], &[], usize::MAX, 2, 2.).is_err());
    for x in [-1., 0., 0.003, 0.25, 1., 2.] {
        assert!((srgb_decode(srgb_encode(x)?)? - x).abs() < 1e-12)
    }
    Ok(())
}
