use crate::error::Result;

use super::{AnalyzePrimitives, ColorPrimitives, DwtPrimitives, Primitives, QuantPrimitives};

pub(crate) fn primitives() -> Primitives {
    Primitives {
        dwt: DwtPrimitives {
            inverse_97_2d,
            inverse_97_2d_owned,
            inverse_53_2d,
        },
        analyze: AnalyzePrimitives {
            i32_max_magnitude_and_nnz,
        },
        quant: QuantPrimitives { quantize_f32_rect },
        color: ColorPrimitives {
            level_shift_f32,
            level_shift_i32,
            forward_ict_component,
            forward_rct_component,
            inverse_ict,
            inverse_rct,
        },
        backend: "scalar",
        kernel: super::Kernel::Scalar,
    }
}

/// Not part of the live [`super::PRIMITIVES`] dispatch table: production
/// always calls `crate::dwt::forward_97_2d_in_place_at` directly (the
/// tile-origin variant), never through this dispatch mechanism. Kept as the
/// scalar reference for the `wide`-vs-scalar equivalence tests in
/// `simd::wide`, so this is only used with the `simd` feature enabled.
#[cfg(all(test, feature = "simd"))]
pub(crate) fn forward_97_2d(
    data: &mut [f32],
    width: usize,
    height: usize,
    levels: u8,
) -> Result<()> {
    crate::dwt::forward_97_2d_in_place(data, width, height, levels)
}

pub(crate) fn inverse_97_2d_owned(
    data: Vec<f32>,
    width: usize,
    height: usize,
    levels: u8,
) -> crate::error::Result<Vec<f32>> {
    Ok(crate::dwt::inverse_97_2d_even(
        data,
        width,
        height,
        levels,
        super::Kernel::Scalar,
        None,
    ))
}

pub(crate) fn inverse_97_2d(
    data: &mut [f32],
    width: usize,
    height: usize,
    levels: u8,
) -> Result<()> {
    crate::dwt::inverse_97_2d_in_place(data, width, height, levels);
    Ok(())
}

/// Not part of the live dispatch table; see [`forward_97_2d`]. Only used
/// with the `simd` feature enabled (see [`forward_97_2d`]'s doc).
#[cfg(all(test, feature = "simd"))]
pub(crate) fn forward_53_2d(
    data: &mut [i32],
    width: usize,
    height: usize,
    levels: u8,
) -> Result<()> {
    crate::dwt::forward_53_2d_in_place(data, width, height, levels)
}

pub(crate) fn inverse_53_2d(
    data: &mut [i32],
    width: usize,
    height: usize,
    levels: u8,
) -> Result<()> {
    crate::dwt::inverse_53_2d_in_place(data, width, height, levels)
}

pub(crate) fn i32_max_magnitude_and_nnz(coefficients: &[i32]) -> (u32, usize) {
    coefficients
        .iter()
        .fold((0u32, 0usize), |(max_mag, nonzero), &value| {
            let mag = value.unsigned_abs();
            let new_max = max_mag.max(mag);
            let new_nonzero = if value != 0 { nonzero + 1 } else { nonzero };
            (new_max, new_nonzero)
        })
}

pub(crate) fn quantize_f32_rect(
    data: &[f32],
    out: &mut [i32],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    step: f32,
) {
    for y in y0..y1 {
        let row = y * stride;
        for x in x0..x1 {
            out[row + x] = quantize_f32_to_i32(data[row + x], step);
        }
    }
}

pub(crate) fn quantize_f32_to_i32(v: f32, step: f32) -> i32 {
    if step <= 0.0 || !v.is_finite() {
        return 0;
    }
    let q = (v / step).trunc();
    q.clamp(i32::MIN as f32, i32::MAX as f32) as i32
}

/// Not part of the live dispatch table: production always dequantizes
/// per-sample via [`dequantize_i32_to_f32`] directly (see
/// `crate::decode::t1::dequantize_block_to_tile`). Kept as the scalar
/// reference for the `wide`-vs-scalar equivalence test below.
#[cfg(test)]
pub(crate) fn dequantize_i32_rect(
    input: &[i32],
    output: &mut [f32],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    step: f32,
) {
    for y in y0..y1 {
        let row = y * stride;
        for x in x0..x1 {
            output[row + x] = dequantize_i32_to_f32(input[row + x], step);
        }
    }
}

pub(crate) fn dequantize_i32_to_f32(q: i32, step: f32) -> f32 {
    if q == 0 {
        0.0
    } else {
        let sign = if q >= 0 { 1.0 } else { -1.0 };
        sign * (q.unsigned_abs() as f32 + 0.5) * step
    }
}

pub(crate) fn level_shift_f32(input: &[i32], shift: i32, out: &mut [f32]) {
    debug_assert_eq!(input.len(), out.len());
    for (&sample, dst) in input.iter().zip(out.iter_mut()) {
        *dst = (sample - shift) as f32;
    }
}

pub(crate) fn level_shift_i32(input: &[i32], shift: i32, out: &mut [i32]) {
    debug_assert_eq!(input.len(), out.len());
    for (&sample, dst) in input.iter().zip(out.iter_mut()) {
        *dst = sample - shift;
    }
}

const fn build_ict_lut(coeff: f32) -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = coeff * ((i as i32 - 128) as f32);
        i += 1;
    }
    lut
}

const fn build_neg_ict_lut(coeff: f32) -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = -(coeff * ((i as i32 - 128) as f32));
        i += 1;
    }
    lut
}

const ICT_Y_R: [f32; 256] = build_ict_lut(0.299f32);
const ICT_Y_G: [f32; 256] = build_ict_lut(0.587f32);
const ICT_Y_B: [f32; 256] = build_ict_lut(0.114f32);
const ICT_CB_R: [f32; 256] = build_ict_lut(-0.168_75f32);
const ICT_CB_G: [f32; 256] = build_ict_lut(-0.331_26f32);
const ICT_CB_B: [f32; 256] = build_ict_lut(0.5f32);
const ICT_CR_R: [f32; 256] = build_ict_lut(0.5f32);
const ICT_CR_G: [f32; 256] = build_neg_ict_lut(0.418_69f32);
const ICT_CR_B: [f32; 256] = build_neg_ict_lut(0.081_31f32);

/// Forward ICT for packed 8-bit RGB rows (Annex G.1 + G.3).
///
/// Uses compile-time 256-entry `f32` tables so each pixel avoids `u8 -> i32 -> f32`
/// conversions, multiplies, and component branches while preserving the exact
/// IEEE-754 rounding of [`forward_ict_sample`].
pub(crate) fn forward_ict_packed_rgb8(
    bytes: &[u8],
    pitch: usize,
    row_len: usize,
    height: usize,
    component_index: usize,
) -> Vec<f32> {
    let (lr, lg, lb) = match component_index {
        0 => (&ICT_Y_R, &ICT_Y_G, &ICT_Y_B),
        1 => (&ICT_CB_R, &ICT_CB_G, &ICT_CB_B),
        2 => (&ICT_CR_R, &ICT_CR_G, &ICT_CR_B),
        _ => unreachable!("ICT only has components 0..2"),
    };
    let mut out = Vec::with_capacity(row_len / 3 * height);
    for row in bytes.chunks(pitch) {
        let (pixels, _) = row[..row_len].as_chunks::<3>();
        out.extend(
            pixels
                .iter()
                .map(|&[r, g, b]| (lr[usize::from(r)] + lg[usize::from(g)]) + lb[usize::from(b)]),
        );
    }
    out
}

#[inline]
pub(crate) fn forward_ict_sample(rf: f32, gf: f32, bf: f32, component_index: usize) -> f32 {
    match component_index {
        0 => 0.299f32 * rf + 0.587f32 * gf + 0.114f32 * bf,
        1 => -0.168_75f32 * rf + -0.331_26f32 * gf + 0.5f32 * bf,
        2 => 0.5f32 * rf - 0.418_69f32 * gf - 0.081_31f32 * bf,
        _ => unreachable!("ICT only has components 0..2"),
    }
}

pub(crate) fn forward_ict_component(
    r: &[i32],
    g: &[i32],
    b: &[i32],
    component_index: usize,
    shift: i32,
    out: &mut [f32],
) {
    debug_assert_eq!(r.len(), g.len());
    debug_assert_eq!(r.len(), b.len());
    debug_assert_eq!(r.len(), out.len());
    for i in 0..r.len() {
        let rf = (r[i] - shift) as f32;
        let gf = (g[i] - shift) as f32;
        let bf = (b[i] - shift) as f32;
        out[i] = forward_ict_sample(rf, gf, bf, component_index);
    }
}

#[inline]
pub(crate) fn forward_rct_sample(rv: i32, gv: i32, bv: i32, component_index: usize) -> i32 {
    match component_index {
        0 => (rv + 2 * gv + bv) >> 2,
        1 => bv - gv,
        2 => rv - gv,
        _ => unreachable!("RCT only has components 0..2"),
    }
}

pub(crate) fn forward_rct_component(
    r: &[i32],
    g: &[i32],
    b: &[i32],
    component_index: usize,
    shift: i32,
    out: &mut [i32],
) {
    debug_assert_eq!(r.len(), g.len());
    debug_assert_eq!(r.len(), b.len());
    debug_assert_eq!(r.len(), out.len());
    for i in 0..r.len() {
        let rv = r[i] - shift;
        let gv = g[i] - shift;
        let bv = b[i] - shift;
        out[i] = forward_rct_sample(rv, gv, bv, component_index);
    }
}

pub(crate) fn inverse_ict(y: &mut [f32], cb: &mut [f32], cr: &mut [f32]) {
    debug_assert_eq!(y.len(), cb.len());
    debug_assert_eq!(y.len(), cr.len());
    for i in 0..y.len() {
        let yy = y[i];
        let cbb = cb[i];
        let crr = cr[i];
        y[i] = yy + 1.402f32 * crr;
        cb[i] = yy - 0.344_13f32 * cbb - 0.714_14f32 * crr;
        cr[i] = yy + 1.772f32 * cbb;
    }
}

pub(crate) fn inverse_rct(y: &mut [i32], db: &mut [i32], dr: &mut [i32]) {
    debug_assert_eq!(y.len(), db.len());
    debug_assert_eq!(y.len(), dr.len());
    for i in 0..y.len() {
        let yy = y[i];
        let dbv = db[i];
        let drv = dr[i];
        let g = yy - ((dbv + drv) >> 2);
        y[i] = drv + g;
        db[i] = g;
        dr[i] = dbv + g;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_analysis_handles_signed_extremes() {
        let input = [0, 1, -2, i32::MAX, i32::MIN + 1];
        assert_eq!(
            i32_max_magnitude_and_nnz(&input),
            ((i32::MIN + 1).unsigned_abs(), 4)
        );
    }

    #[test]
    fn scalar_quantization_truncates_toward_zero() {
        let input = [-3.9, -1.0, -0.9, 0.0, 0.9, 1.0, 3.9];
        let mut out = [0; 7];
        quantize_f32_rect(&input, &mut out, 7, 0, 0, 7, 1, 1.0);
        assert_eq!(out, [-3, -1, 0, 0, 0, 1, 3]);
    }

    #[test]
    fn scalar_dequantization_uses_midpoint_reconstruction() {
        let input = [-2, -1, 0, 1, 2];
        let mut out = [0.0; 5];
        dequantize_i32_rect(&input, &mut out, 5, 0, 0, 5, 1, 0.5);
        assert_eq!(out, [-1.25, -0.75, 0.0, 0.75, 1.25]);
    }

    #[test]
    fn packed_rgb8_forward_ict_matches_scalar_bits() {
        // Cover every byte value in every channel plus odd-pitch rows.
        let width = 256usize;
        let height = 3usize;
        let row_len = width * 3;
        let pitch = row_len + 5;
        let mut bytes = vec![0xaa; pitch * height];
        for y in 0..height {
            for x in 0..width {
                let offset = y * pitch + x * 3;
                bytes[offset] = x as u8;
                bytes[offset + 1] = ((x * 7 + y * 53) & 0xff) as u8;
                bytes[offset + 2] = ((255 - x + y * 97) & 0xff) as u8;
            }
        }
        for component in 0..3 {
            let actual = forward_ict_packed_rgb8(&bytes, pitch, row_len, height, component);
            assert_eq!(actual.len(), width * height);
            for y in 0..height {
                for x in 0..width {
                    let offset = y * pitch + x * 3;
                    let expected = forward_ict_sample(
                        (i32::from(bytes[offset]) - 128) as f32,
                        (i32::from(bytes[offset + 1]) - 128) as f32,
                        (i32::from(bytes[offset + 2]) - 128) as f32,
                        component,
                    );
                    assert_eq!(
                        actual[y * width + x].to_bits(),
                        expected.to_bits(),
                        "component={component} x={x} y={y}"
                    );
                }
            }
        }
    }
}
