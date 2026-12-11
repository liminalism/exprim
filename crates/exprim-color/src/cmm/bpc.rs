use super::{Error, Intent, backend, native};
use crate::cie::{IccD50, WhitePoint};
use crate::icc::{AffineMatrix, DeviceTransform, LutIntent, Profile};

const DELTA: f64 = 6.0 / 29.0;
const EPS: f64 = 1e-12;
/// ICC v4 Perceptual Reference Medium Gamut (PRMG) black point luminance (`L* ≈ 3.1373`).
const V4_PERCEPTUAL_BLACK_Y: f64 = 0.003_473_1;

fn lab_l_to_y(l_star: f64) -> f64 {
    let l = if l_star.is_finite() {
        l_star.clamp(0.0, 50.0)
    } else {
        0.0
    };
    let fy = (l + 16.0) / 116.0;
    let y = if fy > DELTA {
        fy.powi(3)
    } else {
        3.0 * DELTA * DELTA * (fy - 4.0 / 29.0)
    };
    y.clamp(0.0, 1.0)
}

fn to_lut_intent(intent: Intent) -> LutIntent {
    match intent {
        Intent::Perceptual => LutIntent::Perceptual,
        Intent::RelativeColorimetric => LutIntent::RelativeColorimetric,
        Intent::Saturation => LutIntent::Saturation,
        Intent::AbsoluteColorimetric => LutIntent::AbsoluteColorimetric,
    }
}

fn is_lut_output(profile: &Profile<'_>, lut_intent: LutIntent) -> Result<bool, Error> {
    Ok(matches!(
        profile.select_b2a(lut_intent).map_err(backend)?,
        Some(DeviceTransform::Lut { .. })
    ))
}

fn is_matrix_or_gray_shaper(profile: &Profile<'_>, lut_intent: LutIntent) -> Result<bool, Error> {
    Ok(matches!(
        profile.select_a2b(lut_intent).map_err(backend)?,
        Some(DeviceTransform::MatrixTrc(_) | DeviceTransform::GrayTrc(_))
    ))
}

/// Round-trip `Lab(0, 0, 0) -> B2A0 (Perceptual) -> A2B1 (Relative)` to measure the
/// darkest ink-limited CMYK black point on output CMYK profiles (ISO 18619 §4.2.4).
fn cmyk_perceptual_roundtrip_black_l(profile: &Profile<'_>) -> Result<f64, Error> {
    if profile
        .select_b2a(LutIntent::Perceptual)
        .map_err(backend)?
        .is_none()
    {
        return Ok(0.0);
    }
    let rev = native::compile_lab_to_profile(profile, LutIntent::Perceptual)?;
    let fwd = native::compile_profile_to_lab(profile, LutIntent::RelativeColorimetric)?;
    let mut cmyk = [0.0f64; 4];
    let mut lab = [0.0f64; 3];
    rev.eval_f64(&[0.0, 0.0, 0.0], &mut cmyk);
    fwd.eval_f64(&cmyk, &mut lab);
    Ok(if lab[0].is_finite() {
        lab[0].clamp(0.0, 50.0)
    } else {
        0.0
    })
}

/// ISO 18619:2015 §4.2 source black point luminance `Y_src` in D50 media-relative XYZ.
pub fn source_black_point_y(src: &Profile<'_>, intent: Intent) -> Result<f64, Error> {
    if src.space == *b"Lab " || matches!(&src.class, b"link" | b"abst") {
        return Ok(0.0);
    }
    let lut_intent = to_lut_intent(intent);

    // ICC v4 LUT profiles define a fixed PRMG black point for Perceptual & Saturation.
    if src.version >= 4
        && matches!(intent, Intent::Perceptual | Intent::Saturation)
        && !is_matrix_or_gray_shaper(src, lut_intent)?
    {
        return Ok(V4_PERCEPTUAL_BLACK_Y);
    }

    if intent == Intent::RelativeColorimetric && src.class == *b"prtr" && src.space == *b"CMYK" {
        return Ok(lab_l_to_y(cmyk_perceptual_roundtrip_black_l(src)?));
    }

    if src.space == *b"RGB " || src.space == *b"GRAY" {
        let fwd = native::compile_profile_to_lab(src, lut_intent)?;
        let zeros = vec![0.0; fwd.in_channels()];
        let mut lab = [0.0; 3];
        fwd.eval_f64(&zeros, &mut lab);
        let l = if !lab[0].is_finite() || lab[0] > 95.0 {
            0.0
        } else {
            lab[0].clamp(0.0, 50.0)
        };
        return Ok(lab_l_to_y(l));
    }

    if src.space == *b"CMYK" {
        if src.select_b2a(lut_intent).map_err(backend)?.is_none() {
            return Ok(0.0);
        }
        let rev = native::compile_lab_to_profile(src, lut_intent)?;
        let fwd = native::compile_profile_to_lab(src, LutIntent::RelativeColorimetric)?;
        let mut cmyk = [0.0; 4];
        let mut lab = [0.0; 3];
        rev.eval_f64(&[0.0, 0.0, 0.0], &mut cmyk);
        fwd.eval_f64(&cmyk, &mut lab);
        return Ok(lab_l_to_y(lab[0]));
    }
    Ok(0.0)
}

/// ISO 18619:2015 §4.3 destination black point luminance `Y_dst` in D50 media-relative XYZ.
pub fn dest_black_point_y(dst: &Profile<'_>, intent: Intent) -> Result<f64, Error> {
    if dst.space == *b"Lab " || matches!(&dst.class, b"link" | b"abst") {
        return Ok(0.0);
    }
    let lut_intent = to_lut_intent(intent);

    // ICC v4 LUT profiles define a fixed PRMG black point for Perceptual & Saturation.
    if dst.version >= 4
        && matches!(intent, Intent::Perceptual | Intent::Saturation)
        && !is_matrix_or_gray_shaper(dst, lut_intent)?
    {
        return Ok(V4_PERCEPTUAL_BLACK_Y);
    }

    let lut_based = is_lut_output(dst, lut_intent)?;
    if !lut_based || !matches!(&dst.space, b"GRAY" | b"RGB " | b"CMYK") {
        return source_black_point_y(dst, intent);
    }

    lut_destination_black_point_y(dst, intent, lut_intent)
}

/// ISO 18619:2015 §4.3.3 neutral-ramp round-trip and mid-shadow quadratic least-squares fit.
fn lut_destination_black_point_y(
    dst: &Profile<'_>,
    intent: Intent,
    lut_intent: LutIntent,
) -> Result<f64, Error> {
    let initial_l = if intent == Intent::RelativeColorimetric {
        if dst.class == *b"prtr" && dst.space == *b"CMYK" {
            cmyk_perceptual_roundtrip_black_l(dst)?
        } else {
            let y_init = source_black_point_y(dst, intent)?;
            y_to_lab_l(y_init)
        }
    } else {
        0.0
    };

    let b2a = native::compile_lab_to_profile(dst, lut_intent)?;
    let a2b = native::compile_profile_to_lab(dst, LutIntent::RelativeColorimetric)?;

    let mut in_ramp = [0.0f64; 256];
    let mut out_ramp = [0.0f64; 256];
    let mut dev = vec![0.0f64; b2a.out_channels()];
    let mut lab = [0.0f64; 3];

    for k in 0..256 {
        let lin = (k as f64) * 100.0 / 255.0;
        in_ramp[k] = lin;
        b2a.eval_f64(&[lin, 0.0, 0.0], &mut dev);
        a2b.eval_f64(&dev, &mut lab);
        out_ramp[k] = if lab[0].is_finite() { lab[0] } else { 0.0 };
    }

    // Enforce monotonicity from highlight down toward shadow (ISO 18619 §4.3.3).
    for k in (1..255).rev() {
        out_ramp[k] = out_ramp[k].min(out_ramp[k + 1]);
    }

    let min_l = out_ramp[0];
    let max_l = out_ramp[255];
    if !min_l.is_finite() || !max_l.is_finite() || (max_l - min_l) <= 1e-6 {
        return Ok(0.0);
    }

    if intent == Intent::RelativeColorimetric {
        let threshold = min_l + 0.2 * (max_l - min_l);
        let nearly_straight = in_ramp
            .iter()
            .zip(&out_ramp)
            .all(|(&li, &lo)| li <= threshold || (li - lo).abs() < 4.0);
        if nearly_straight {
            return Ok(lab_l_to_y(initial_l));
        }
    }

    let (y_lo, y_hi) = if intent == Intent::RelativeColorimetric {
        (0.10, 0.50)
    } else {
        (0.03, 0.25)
    };

    let mut samples: Vec<(f64, f64)> = Vec::with_capacity(256);
    for k in 0..256 {
        let y_norm = (out_ramp[k] - min_l) / (max_l - min_l);
        if y_norm >= y_lo && y_norm < y_hi {
            samples.push((in_ramp[k] / 100.0, y_norm));
        }
    }
    if samples.len() < 4 {
        return Ok(0.0);
    }

    let l_dst = match fit_quadratic_root(&samples) {
        Some(u_root) if u_root.is_finite() => (u_root * 100.0).clamp(0.0, 50.0),
        _ => 0.0,
    };
    Ok(lab_l_to_y(l_dst))
}

fn y_to_lab_l(y: f64) -> f64 {
    const EPSILON: f64 = 216.0 / 24389.0;
    const KAPPA: f64 = 24389.0 / 27.0;
    let fy = if y > EPSILON {
        y.cbrt()
    } else {
        (KAPPA * y + 16.0) / 116.0
    };
    (116.0 * fy - 16.0).clamp(0.0, 50.0)
}

fn fit_quadratic_root(samples: &[(f64, f64)]) -> Option<f64> {
    if samples.len() < 4 {
        return None;
    }
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut s4 = 0.0;
    let mut t0 = 0.0;
    let mut t1 = 0.0;
    let mut t2 = 0.0;

    for &(u, v) in samples {
        let u2 = u * u;
        s0 += 1.0;
        s1 += u;
        s2 += u2;
        s3 += u2 * u;
        s4 += u2 * u2;
        t0 += v;
        t1 += u * v;
        t2 += u2 * v;
    }

    // Normal equations for [a, b, c] in a*u^2 + b*u + c = v
    let mat = [[s4, s3, s2], [s3, s2, s1], [s2, s1, s0]];
    let rhs = [t2, t1, t0];
    let [a, b, c] = solve_3x3_pivoted(mat, rhs)?;

    if a.abs() < 1e-10 {
        if b.abs() < 1e-10 {
            return None;
        }
        return Some((-c / b).clamp(0.0, 0.5));
    }

    let disc = b * b - 4.0 * a * c;
    if disc <= 0.0 {
        return Some(0.0);
    }
    let sqrt_d = disc.sqrt();
    let root = if b > 0.0 {
        (-2.0 * c) / (b + sqrt_d)
    } else {
        (-b + sqrt_d) / (2.0 * a)
    };
    if root.is_finite() {
        Some(root.clamp(0.0, 0.5))
    } else {
        None
    }
}

fn solve_3x3_pivoted(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let val = row[col].abs();
            if val > pivot_abs {
                pivot_abs = val;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= EPS {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        let pivot_vals = a[col];
        let pivot_b = b[col];
        for r in (col + 1)..3 {
            let factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for (dst, &src) in a[r][col + 1..].iter_mut().zip(&pivot_vals[col + 1..]) {
                *dst -= factor * src;
            }
            b[r] -= factor * pivot_b;
        }
    }

    let mut x = [0.0; 3];
    for r in (0..3).rev() {
        let mut sum = b[r];
        for (&coeff, &x_val) in a[r][r + 1..].iter().zip(&x[r + 1..]) {
            sum -= coeff * x_val;
        }
        let val = sum / a[r][r];
        if !val.is_finite() {
            return None;
        }
        x[r] = val;
    }
    Some(x)
}

/// Compute the white-anchored neutral-axis BPC affine matrix in media-relative D50 PCS XYZ.
///
/// Returns `Ok(None)` when BPC is ignored (`AbsoluteColorimetric`) or is a no-op
/// (`|Y_src - Y_dst| <= 1e-7`).
pub fn compute_bpc_affine(
    src: &Profile<'_>,
    dst: &Profile<'_>,
    intent: Intent,
) -> Result<Option<AffineMatrix>, Error> {
    if intent == Intent::AbsoluteColorimetric {
        return Ok(None);
    }
    let y_src = source_black_point_y(src, intent)?;
    let y_dst = dest_black_point_y(dst, intent)?;
    if !y_src.is_finite() || !y_dst.is_finite() {
        return Err(Error::Backend("non-finite black point".into()));
    }
    if 1.0 - y_src <= 1e-6 {
        return Err(Error::Backend("degenerate source black point".into()));
    }
    if (y_src - y_dst).abs() <= 1e-7 {
        return Ok(None);
    }
    let s = (1.0 - y_dst) / (1.0 - y_src);
    let d50 = IccD50::XYZ;
    let offset = [d50[0] * (1.0 - s), d50[1] * (1.0 - s), d50[2] * (1.0 - s)];
    Ok(Some(AffineMatrix {
        linear: [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]],
        offset,
    }))
}
