use exprim_color::cie::{IccD50, Lab};
use exprim_color::cmm::{Intent, Native, Options, builtin};
use exprim_color::icc::{Limits, Profile};
use exprim_ink::gamut::{RoundTrip, SearchLimits, nearest};

#[test]
fn boundary_search_returns_achievable_and_stable_values() -> Result<(), Box<dyn std::error::Error>>
{
    let rgb = builtin("srgb")?;
    let lab = builtin("lab")?;
    let limits = Limits::default();
    let rgb = Profile::parse(&rgb, &limits)?;
    let lab = Profile::parse(&lab, &limits)?;
    let target = Lab::<IccD50>::new(50., 106., 85.)?;
    let coarse = SearchLimits {
        levels: 5,
        refinements: 0,
        ..Default::default()
    };
    let refined = SearchLimits {
        refinements: 8,
        ..coarse
    };
    let first = nearest(&Native, &rgb, &lab, target, coarse)?;
    let best = nearest(&Native, &rgb, &lab, target, refined)?;
    let again = nearest(&Native, &rgb, &lab, target, refined)?;
    assert!(best.delta_e00 <= first.delta_e00 && best.delta_e00 > 1.);
    assert_eq!(best.lab_d50, again.lab_d50);
    assert_eq!(best.device, again.device);
    let round = RoundTrip::compile(
        &Native,
        &rgb,
        &rgb,
        &lab,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Default::default()
        },
    )?;
    let samples = round.assess(&[0, 0, 0, 65535, 65535, 65535])?;
    assert_eq!(samples.delta_e00.len(), 2);
    assert!(samples.delta_e00.iter().all(|e| *e < 0.005));
    assert!(round.assess(&[1, 2]).is_err());
    Ok(())
}
