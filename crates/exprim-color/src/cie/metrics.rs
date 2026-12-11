//! Scalar colour differences on Lab values sharing a reference white.
//! CIEDE2000 has jumps in the mean hue and signed hue difference at opposing
//! hues, and a small rotation-term discontinuity at the 0/360-degree seam.
//! Preserve these branches when using this implementation as a reference.
use super::*;

fn sin_deg(x: f64) -> f64 {
    x.to_radians().sin()
}

fn cos_deg(x: f64) -> f64 {
    x.to_radians().cos()
}

fn hue(a: f64, b: f64) -> f64 {
    if a == 0.0 && b == 0.0 {
        return 0.0;
    }

    b.atan2(a).to_degrees().rem_euclid(360.0)
}

fn chroma_ratio(c: f64) -> f64 {
    let c7 = c.powi(7);
    (c7 / (c7 + 25.0_f64.powi(7))).sqrt()
}

fn terms<W: WhitePoint>(reference: Lab<W>, sample: Lab<W>, weights: [f64; 3]) -> ([f64; 13], f64) {
    let c1 = reference.a.hypot(reference.b);
    let c2 = sample.a.hypot(sample.b);

    let c_mean = (c1 + c2) * 0.5;
    let g = 0.5 * (1.0 - chroma_ratio(c_mean));

    let a1p = (1.0 + g) * reference.a;
    let a2p = (1.0 + g) * sample.a;

    let c1p = a1p.hypot(reference.b);
    let c2p = a2p.hypot(sample.b);

    let h1p = hue(a1p, reference.b);
    let h2p = hue(a2p, sample.b);

    let dl = sample.l - reference.l;
    let dc = c2p - c1p;

    let achromatic = c1p == 0.0 || c2p == 0.0;
    let raw_dh = h2p - h1p;

    let short_arc = raw_dh.abs() <= 180.0;

    let dh = if achromatic {
        0.0
    } else if short_arc {
        raw_dh
    } else if raw_dh > 180.0 {
        raw_dh - 360.0
    } else {
        raw_dh + 360.0
    };

    let d_big_h = 2.0 * (c1p * c2p).sqrt() * sin_deg(dh * 0.5);

    let lp = (reference.l + sample.l) * 0.5;
    let cp = (c1p + c2p) * 0.5;

    let hue_sum = h1p + h2p;

    let hp = if achromatic {
        hue_sum
    } else if short_arc {
        hue_sum * 0.5
    } else if hue_sum < 360.0 {
        (hue_sum + 360.0) * 0.5
    } else {
        (hue_sum - 360.0) * 0.5
    };

    let t =
        1.0 - 0.17 * cos_deg(hp - 30.0) + 0.24 * cos_deg(2.0 * hp) + 0.32 * cos_deg(3.0 * hp + 6.0)
            - 0.20 * cos_deg(4.0 * hp - 63.0);

    let dtheta = 30.0 * (-((hp - 275.0) / 25.0).powi(2)).exp();

    let rc = 2.0 * chroma_ratio(cp);

    let l50 = (lp - 50.0).powi(2);

    let sl = 1.0 + 0.015 * l50 / (20.0 + l50).sqrt();
    let sc = 1.0 + 0.045 * cp;
    let sh = 1.0 + 0.015 * cp * t;

    let rt = -sin_deg(2.0 * dtheta) * rc;

    let x = dl / sl / weights[0];
    let y = dc / sc / weights[1];
    let z = d_big_h / sh / weights[2];

    (
        [a1p, c1p, h1p, a2p, c2p, h2p, hp, g, t, sl, sc, sh, rt],
        (x * x + y * y + z * z + rt * y * z).sqrt(),
    )
}

/// Weights are kL, kC, kH. Sharma equations 7, 10 and 14 use exact branch tests.
pub fn delta_e_2000<W: WhitePoint>(a: Lab<W>, b: Lab<W>, weights: [f64; 3]) -> Result<f64, Error> {
    if weights.iter().any(|&v| !v.is_finite() || v <= 0.) {
        return Err(Error::InvalidParameter);
    }
    finite(terms(a, b, weights).1)
}

pub fn delta_e_76<W: WhitePoint>(a: Lab<W>, b: Lab<W>) -> Result<f64, Error> {
    finite((a.l - b.l).hypot((a.a - b.a).hypot(a.b - b.b)))
}

fn chromatic<W: WhitePoint>(a: Lab<W>, b: Lab<W>) -> (f64, f64, f64) {
    let c = a.a.hypot(a.b);
    let dc = b.a.hypot(b.b) - c;
    // Chord of the hue angle avoids subtracting nearly equal squared lengths.
    let dh =
        2. * c.sqrt() * b.a.hypot(b.b).sqrt() * ((a.b.atan2(a.a) - b.b.atan2(b.a)) * 0.5).sin();
    (c, dc, dh)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Application {
    GraphicArts,
    Textiles,
}

pub fn delta_e_94<W: WhitePoint>(
    reference: Lab<W>,
    sample: Lab<W>,
    application: Application,
) -> Result<f64, Error> {
    let (kl, k1, k2) = match application {
        Application::GraphicArts => (1., 0.045, 0.015),
        Application::Textiles => (2., 0.048, 0.014),
    };
    let (c, dc, dh) = chromatic(reference, sample);
    finite(
        ((sample.l - reference.l) / kl)
            .hypot(dc / (1. + k1 * c))
            .hypot(dh / (1. + k2 * c)),
    )
}

pub fn cmc<W: WhitePoint>(
    reference: Lab<W>,
    sample: Lab<W>,
    lightness: f64,
    chroma: f64,
) -> Result<f64, Error> {
    if !(finite(lightness)? > 0. && finite(chroma)? > 0.) {
        return Err(Error::InvalidParameter);
    }
    let (c, dc, dh) = chromatic(reference, sample);
    let h = hue(reference.a, reference.b);
    let t = if (164. ..=345.).contains(&h) {
        0.56 + (0.2 * cos_deg(h + 168.)).abs()
    } else {
        0.36 + (0.4 * cos_deg(h + 35.)).abs()
    };
    let f = (1. + 1900. / c.powi(4)).sqrt().recip();
    let l = reference.l;
    let sl = if l < 16. {
        0.511
    } else {
        0.040975 * l / (1. + 0.01765 * l)
    };
    let sc = 0.0638 * c / (1. + 0.0131 * c) + 0.638;
    finite(
        ((l - sample.l) / (lightness * sl))
            .hypot(dc / (chroma * sc))
            .hypot(dh / (sc * (f * t + 1. - f))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharma_table() -> Result<(), Box<dyn std::error::Error>> {
        let rows = include_str!("../../tests/sharma.txt")
            .lines()
            .map(|line| {
                line.split_whitespace()
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 68);
        for pair in rows.as_chunks::<2>().0 {
            let (r, s) = (&pair[0], &pair[1]);
            let a = Lab::<CieD50>::new(r[2], r[3], r[4])?;
            let b = Lab::new(s[1], s[2], s[3])?;
            let (values, de) = terms(a, b, [1.; 3]);
            // The four-decimal input coordinates round the sample hue in these low-chroma rows.
            for (i, (got, want)) in values
                .iter()
                .zip(r[5..8].iter().chain(&s[4..7]).chain(&r[8..15]))
                .enumerate()
            {
                assert!(
                    (got - want).abs()
                        < if matches!(i, 5 | 6) && matches!(r[0] as u8, 21 | 23 | 24) {
                            0.0012
                        } else {
                            0.0001
                        },
                    "pair {} column {i}: {got} vs {want}",
                    r[0]
                );
            }
            assert!((de - r[15]).abs() < 0.0001);
            assert!((de - delta_e_2000(b, a, [1.; 3])?).abs() < 1e-12);
            assert_eq!(delta_e_2000(a, a, [1.; 3])?, 0.);
        }
        Ok(())
    }
}
