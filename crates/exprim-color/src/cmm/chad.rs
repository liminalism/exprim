use super::{Error, backend};
use crate::cie::{self, IccD50, WhitePoint};
use crate::icc::{AffineMatrix, Profile};

pub const IDENTITY_3X3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

const D50_TOL: f64 = 5e-4;
const DET_EPS: f64 = 1e-12;

pub fn mul_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c])
    })
}

pub fn mul_mat3_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

pub fn diag_mat3(d: [f64; 3]) -> [[f64; 3]; 3] {
    [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]
}

pub fn compose_affine(first: &AffineMatrix, second: &AffineMatrix) -> AffineMatrix {
    let linear = mul_mat3(&second.linear, &first.linear);
    let shifted = mul_mat3_vec3(&second.linear, first.offset);
    let offset = std::array::from_fn(|i| shifted[i] + second.offset[i]);
    AffineMatrix { linear, offset }
}

pub fn invert_mat3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    if !m.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];

    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);

    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() <= DET_EPS {
        return None;
    }
    let inv_det = 1.0 / det;
    let inv = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    if inv.iter().flatten().all(|v| v.is_finite()) {
        Some(inv)
    } else {
        None
    }
}

fn validate_positive_xyz(v: [f64; 3], label: &str) -> Result<[f64; 3], Error> {
    if v.iter().all(|c| c.is_finite() && *c > 0.0) {
        Ok(v)
    } else {
        Err(Error::Backend(format!("invalid {label} XYZ: {v:?}")))
    }
}

fn max_diff(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}

/// Recover the true unadapted media white point and chromatic adaptation matrix (`chad`)
/// mapping unadapted illuminant XYZ -> ICC D50 PCS XYZ.
pub fn unadapted_white_and_chad(profile: &Profile<'_>) -> Result<([f64; 3], [[f64; 3]; 3]), Error> {
    let wtpt = match profile.media_white_point().map_err(backend)? {
        Some(w) => w,
        None if profile.space == *b"Lab " || profile.class == *b"abst" => IccD50::XYZ,
        None => {
            return Err(Error::Backend(
                "missing wtpt for absolute colorimetric".into(),
            ));
        }
    };
    let wtpt = validate_positive_xyz(wtpt, "wtpt")?;

    if let Some(m_chad) = profile.chromatic_adaptation().map_err(backend)? {
        let m_chad_inv = invert_mat3(&m_chad)
            .ok_or_else(|| Error::Backend("singular or non-finite chad matrix".into()))?;
        let unadapted = if profile.version >= 4 || max_diff(wtpt, IccD50::XYZ) <= D50_TOL {
            validate_positive_xyz(mul_mat3_vec3(&m_chad_inv, wtpt), "unadapted wtpt")?
        } else {
            wtpt
        };
        return Ok((unadapted, m_chad));
    }

    if profile.class == *b"mntr" && max_diff(wtpt, IccD50::XYZ) > D50_TOL {
        let m_chad = cie::bradford_matrix(wtpt, IccD50::XYZ).map_err(backend)?;
        return Ok((wtpt, m_chad));
    }

    Ok((wtpt, IDENTITY_3X3))
}

/// Compute the Absolute Colorimetric PCS XYZ matrix (`M_abs`) matching ICC v4 and
/// Little CMS 2's default fully-adapted observer (`cmsSetAdaptationState(1.0)`).
pub fn absolute_pcs_matrix(src: &Profile<'_>, dst: &Profile<'_>) -> Result<[[f64; 3]; 3], Error> {
    absolute_pcs_matrix_for_state(src, dst, 1.0)
}

/// Compute the Absolute Colorimetric PCS XYZ matrix for an observer adaptation state
/// `adaptation_state` in `[0.0, 1.0]` (`1.0` = fully adapted / Little CMS 2 default;
/// `0.0` = completely unadapted observer).
pub fn absolute_pcs_matrix_for_state(
    src: &Profile<'_>,
    dst: &Profile<'_>,
    adaptation_state: f64,
) -> Result<[[f64; 3]; 3], Error> {
    let (w_in, chad_in) = unadapted_white_and_chad(src)?;
    let (w_out, chad_out) = unadapted_white_and_chad(dst)?;

    let w_in_prime = validate_positive_xyz(mul_mat3_vec3(&chad_in, w_in), "adapted source white")?;
    let w_out_prime =
        validate_positive_xyz(mul_mat3_vec3(&chad_out, w_out), "adapted destination white")?;

    let m = if (adaptation_state - 1.0).abs() <= 1e-12 {
        diag_mat3([
            w_in_prime[0] / w_out_prime[0],
            w_in_prime[1] / w_out_prime[1],
            w_in_prime[2] / w_out_prime[2],
        ])
    } else {
        let chad_in_inv = invert_mat3(&chad_in)
            .ok_or_else(|| Error::Backend("singular source chad matrix".into()))?;
        let d50 = IccD50::XYZ;
        let scale_in = diag_mat3([
            w_in_prime[0] / d50[0],
            w_in_prime[1] / d50[1],
            w_in_prime[2] / d50[2],
        ]);
        let scale_out = diag_mat3([
            d50[0] / w_out_prime[0],
            d50[1] / w_out_prime[1],
            d50[2] / w_out_prime[2],
        ]);
        mul_mat3(
            &scale_out,
            &mul_mat3(&chad_out, &mul_mat3(&chad_in_inv, &scale_in)),
        )
    };
    if !m.iter().flatten().all(|v| v.is_finite()) {
        return Err(Error::Backend(
            "non-finite absolute colorimetric matrix".into(),
        ));
    }
    Ok(m)
}
