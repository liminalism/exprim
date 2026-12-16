//! Native `aarch64` NEON kernels using `std::arch::aarch64`.
//!
//! Available under `--no-default-features` (no `wide` dependency). Every
//! floating-point kernel uses non-FMA `vmulq_f32` + `vaddq_f32`/`vsubq_f32`
//! (never `vfmaq_f32`) to preserve exact IEEE-754 bit-identity with scalar.

use super::Primitives;
use crate::decode::reconstruct::{PackRowI32Params, PackRowParams, PackedLayout};
use crate::decode::t1::Tier1Scratch;
use crate::simd::Kernel;
use std::arch::aarch64::*;

pub(crate) fn setup(primitives: &mut Primitives) {
    primitives.dwt.inverse_97_2d_owned = inverse_97_2d_owned;
    primitives.dwt.inverse_53_2d = inverse_53_2d;
    primitives.analyze.i32_max_magnitude_and_nnz = i32_max_magnitude_and_nnz;
    primitives.quant.quantize_f32_rect = quantize_f32_rect;
    primitives.color.level_shift_f32 = level_shift_f32;
    primitives.color.level_shift_i32 = level_shift_i32;
    primitives.color.inverse_ict = inverse_ict;
    primitives.color.inverse_rct = inverse_rct;
    primitives.kernel = Kernel::Neon;
    primitives.backend = "neon";
}

fn inverse_97_2d_owned(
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
        Kernel::Neon,
        None,
    ))
}

fn inverse_53_2d(
    data: &mut [i32],
    width: usize,
    height: usize,
    levels: u8,
) -> crate::error::Result<()> {
    if width == 0 || height == 0 || levels == 0 {
        return Ok(());
    }
    // SAFETY: NEON is baseline on aarch64.
    let max_abs = unsafe { max_abs_i32_neon(data) };
    if crate::dwt::i32_lifting_is_safe(max_abs, levels, false) {
        let out = crate::dwt::inverse_53_2d_even(
            data.to_vec(),
            width,
            height,
            levels,
            Kernel::Neon,
            None,
        );
        data.copy_from_slice(&out);
        Ok(())
    } else {
        crate::dwt::inverse_53_2d_in_place(data, width, height, levels)
    }
}

unsafe fn max_abs_i32_neon(data: &[i32]) -> u32 {
    let mut acc = unsafe { vdupq_n_u32(0) };
    let mut i = 0usize;
    while i + 4 <= data.len() {
        // SAFETY: `i + 4 <= data.len()`. Note `vabsq_s32(i32::MIN)` wraps to
        // `i32::MIN as u32 == i32::MIN.unsigned_abs()`, so `vreinterpretq_u32_s32`
        // produces the exact `unsigned_abs()`.
        unsafe {
            let v = vld1q_s32(data.as_ptr().add(i));
            let abs = vreinterpretq_u32_s32(vabsq_s32(v));
            acc = vmaxq_u32(acc, abs);
        }
        i += 4;
    }
    let mut m = unsafe { vmaxvq_u32(acc) };
    while i < data.len() {
        m = m.max(data[i].unsigned_abs());
        i += 1;
    }
    m
}

fn i32_max_magnitude_and_nnz(coefficients: &[i32]) -> (u32, usize) {
    // SAFETY: NEON is baseline on aarch64.
    unsafe { i32_max_magnitude_and_nnz_neon(coefficients) }
}

unsafe fn i32_max_magnitude_and_nnz_neon(coefficients: &[i32]) -> (u32, usize) {
    let mut max_vec = unsafe { vdupq_n_u32(0) };
    let mut nnz = 0usize;
    let mut i = 0usize;
    let zero = unsafe { vdupq_n_s32(0) };
    let ones = unsafe { vdupq_n_u32(1) };
    while i + 4 <= coefficients.len() {
        // SAFETY: `i + 4 <= coefficients.len()`.
        unsafe {
            let v = vld1q_s32(coefficients.as_ptr().add(i));
            max_vec = vmaxq_u32(max_vec, vreinterpretq_u32_s32(vabsq_s32(v)));
            let is_zero = vceqq_s32(v, zero);
            let nz = vbicq_u32(ones, is_zero);
            nnz += vaddvq_u32(nz) as usize;
        }
        i += 4;
    }
    let mut m = unsafe { vmaxvq_u32(max_vec) };
    while i < coefficients.len() {
        let v = coefficients[i];
        m = m.max(v.unsigned_abs());
        nnz += usize::from(v != 0);
        i += 1;
    }
    (m, nnz)
}

fn quantize_f32_rect(
    data: &[f32],
    out: &mut [i32],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    step: f32,
) {
    if y0 >= y1 || x0 >= x1 {
        return;
    }
    let last_end = (y1 - 1).checked_mul(stride).and_then(|off| off.checked_add(x1));
    if step <= 0.0
        || !step.is_finite()
        || stride < x1
        || last_end.is_none_or(|end| end > data.len() || end > out.len())
    {
        super::scalar::quantize_f32_rect(data, out, stride, x0, y0, x1, y1, step);
        return;
    }
    // SAFETY: NEON is baseline on aarch64 and `[y0..y1) x [x0..x1)` row bounds
    // are verified against `stride`, `data.len()`, and `out.len()` above.
    unsafe { quantize_f32_rect_neon(data, out, stride, x0, y0, x1, y1, step) };
}

#[allow(clippy::too_many_arguments)]
unsafe fn quantize_f32_rect_neon(
    data: &[f32],
    out: &mut [i32],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    step: f32,
) {
    let (step_v, inf_v) = unsafe { (vdupq_n_f32(step), vdupq_n_f32(f32::INFINITY)) };
    for y in y0..y1 {
        let row = y * stride;
        let mut x = x0;
        while x + 4 <= x1 {
            // SAFETY: `x + 4 <= x1` and caller verified `y * stride + x1 <= data.len().min(out.len())`.
            unsafe {
                let v = vld1q_f32(data.as_ptr().add(row + x));
                let is_finite = vcltq_f32(vabsq_f32(v), inf_v);
                let q = vcvtq_s32_f32(vdivq_f32(v, step_v));
                let masked = vandq_s32(q, vreinterpretq_s32_u32(is_finite));
                vst1q_s32(out.as_mut_ptr().add(row + x), masked);
            }
            x += 4;
        }
        while x < x1 {
            out[row + x] = super::scalar::quantize_f32_to_i32(data[row + x], step);
            x += 1;
        }
    }
}

fn level_shift_f32(input: &[i32], shift: i32, out: &mut [f32]) {
    debug_assert_eq!(input.len(), out.len());
    // SAFETY: NEON is baseline on aarch64.
    unsafe { level_shift_f32_neon(input, shift, out) };
}

unsafe fn level_shift_f32_neon(input: &[i32], shift: i32, out: &mut [f32]) {
    let n = input.len().min(out.len());
    let shift_v = unsafe { vdupq_n_s32(shift) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let v = vsubq_s32(vld1q_s32(input.as_ptr().add(i)), shift_v);
            vst1q_f32(out.as_mut_ptr().add(i), vcvtq_f32_s32(v));
        }
        i += 4;
    }
    super::scalar::level_shift_f32(&input[i..n], shift, &mut out[i..n]);
}

fn level_shift_i32(input: &[i32], shift: i32, out: &mut [i32]) {
    debug_assert_eq!(input.len(), out.len());
    // SAFETY: NEON is baseline on aarch64.
    unsafe { level_shift_i32_neon(input, shift, out) };
}

unsafe fn level_shift_i32_neon(input: &[i32], shift: i32, out: &mut [i32]) {
    let n = input.len().min(out.len());
    let shift_v = unsafe { vdupq_n_s32(shift) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let v = vsubq_s32(vld1q_s32(input.as_ptr().add(i)), shift_v);
            vst1q_s32(out.as_mut_ptr().add(i), v);
        }
        i += 4;
    }
    super::scalar::level_shift_i32(&input[i..n], shift, &mut out[i..n]);
}

fn inverse_ict(y: &mut [f32], cb: &mut [f32], cr: &mut [f32]) {
    // SAFETY: NEON is baseline on aarch64.
    unsafe { inverse_ict_neon(y, cb, cr) };
}

unsafe fn inverse_ict_neon(y: &mut [f32], cb: &mut [f32], cr: &mut [f32]) {
    let n = y.len().min(cb.len()).min(cr.len());
    let (c_r, c_g1, c_g2, c_b) = unsafe {
        (
            vdupq_n_f32(1.402f32),
            vdupq_n_f32(0.344_13f32),
            vdupq_n_f32(0.714_14f32),
            vdupq_n_f32(1.772f32),
        )
    };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`; non-FMA `vmulq_f32` + `vaddq_f32`/`vsubq_f32`.
        unsafe {
            let yy = vld1q_f32(y.as_ptr().add(i));
            let cbb = vld1q_f32(cb.as_ptr().add(i));
            let crr = vld1q_f32(cr.as_ptr().add(i));
            let r = vaddq_f32(yy, vmulq_f32(c_r, crr));
            let g = vsubq_f32(
                vsubq_f32(yy, vmulq_f32(c_g1, cbb)),
                vmulq_f32(c_g2, crr),
            );
            let b = vaddq_f32(yy, vmulq_f32(c_b, cbb));
            vst1q_f32(y.as_mut_ptr().add(i), r);
            vst1q_f32(cb.as_mut_ptr().add(i), g);
            vst1q_f32(cr.as_mut_ptr().add(i), b);
        }
        i += 4;
    }
    super::scalar::inverse_ict(&mut y[i..n], &mut cb[i..n], &mut cr[i..n]);
}

fn inverse_rct(y: &mut [i32], db: &mut [i32], dr: &mut [i32]) {
    // SAFETY: NEON is baseline on aarch64.
    unsafe { inverse_rct_neon(y, db, dr) };
}

unsafe fn inverse_rct_neon(y: &mut [i32], db: &mut [i32], dr: &mut [i32]) {
    let n = y.len().min(db.len()).min(dr.len());
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let yy = vld1q_s32(y.as_ptr().add(i));
            let dbv = vld1q_s32(db.as_ptr().add(i));
            let drv = vld1q_s32(dr.as_ptr().add(i));
            let g = vsubq_s32(yy, vshrq_n_s32::<2>(vaddq_s32(dbv, drv)));
            vst1q_s32(y.as_mut_ptr().add(i), vaddq_s32(drv, g));
            vst1q_s32(db.as_mut_ptr().add(i), g);
            vst1q_s32(dr.as_mut_ptr().add(i), vaddq_s32(dbv, g));
        }
        i += 4;
    }
    super::scalar::inverse_rct(&mut y[i..n], &mut db[i..n], &mut dr[i..n]);
}

// ---------------------------------------------------------------------------
// Tier-1 4x4 in-register transpose + midpoint dequantization
// ---------------------------------------------------------------------------

#[inline]
unsafe fn transpose_4x4_s32(
    cols_ptr: *const [i32; 4],
) -> (int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
    // SAFETY: caller guarantees 4 `[i32; 4]` columns are readable.
    unsafe {
        let c0 = vld1q_s32(cols_ptr.cast());
        let c1 = vld1q_s32(cols_ptr.add(1).cast());
        let c2 = vld1q_s32(cols_ptr.add(2).cast());
        let c3 = vld1q_s32(cols_ptr.add(3).cast());
        let t0 = vtrn1q_s32(c0, c1);
        let t1 = vtrn2q_s32(c0, c1);
        let t2 = vtrn1q_s32(c2, c3);
        let t3 = vtrn2q_s32(c2, c3);
        let r0 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let r1 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));
        let r2 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let r3 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));
        (r0, r1, r2, r3)
    }
}

/// # Safety
/// Caller must guarantee write bounds over `(y0..y0 + bh)` at `stride` from `x0`
/// for `bw` samples, disjoint from concurrent writers.
pub(crate) unsafe fn write_integer_block(
    ptr: *mut i32,
    stride: usize,
    x0: usize,
    y0: usize,
    block: &Tier1Scratch,
) -> u32 {
    let bw = block.width();
    let bh = block.height();
    let full_stripes = bh / 4;
    let mut max_vec = unsafe { vdupq_n_u32(0) };
    let mut scalar_max = 0u32;

    for s in 0..full_stripes {
        let (columns, _) = block.row(4 * s);
        let row0 = (y0 + 4 * s) * stride + x0;
        let mut x = 0usize;
        while x + 4 <= bw {
            // SAFETY: `x + 4 <= bw` and all 4 rows in stripe `s` are in bounds.
            unsafe {
                let (r0, r1, r2, r3) = transpose_4x4_s32(columns.as_ptr().add(x));
                max_vec = vmaxq_u32(max_vec, vreinterpretq_u32_s32(vabsq_s32(r0)));
                max_vec = vmaxq_u32(max_vec, vreinterpretq_u32_s32(vabsq_s32(r1)));
                max_vec = vmaxq_u32(max_vec, vreinterpretq_u32_s32(vabsq_s32(r2)));
                max_vec = vmaxq_u32(max_vec, vreinterpretq_u32_s32(vabsq_s32(r3)));
                vst1q_s32(ptr.add(row0 + x), r0);
                vst1q_s32(ptr.add(row0 + stride + x), r1);
                vst1q_s32(ptr.add(row0 + 2 * stride + x), r2);
                vst1q_s32(ptr.add(row0 + 3 * stride + x), r3);
            }
            x += 4;
        }
        while x < bw {
            let col = columns[x];
            for (ci, &v) in col.iter().enumerate() {
                // SAFETY: caller verified bounds.
                unsafe { *ptr.add(row0 + ci * stride + x) = v };
                scalar_max = scalar_max.max(v.unsigned_abs());
            }
            x += 1;
        }
    }
    for y in (full_stripes * 4)..bh {
        let dst = (y0 + y) * stride + x0;
        let (columns, ci) = block.row(y);
        for (x, column) in columns.iter().enumerate() {
            let v = column[ci];
            // SAFETY: caller verified bounds.
            unsafe { *ptr.add(dst + x) = v };
            scalar_max = scalar_max.max(v.unsigned_abs());
        }
    }
    let lane_max = unsafe { vmaxvq_u32(max_vec) };
    lane_max.max(scalar_max)
}

/// # Safety
/// Same bounds and disjointness requirements as [`write_integer_block`].
pub(crate) unsafe fn write_real_block(
    ptr: *mut f32,
    stride: usize,
    x0: usize,
    y0: usize,
    block: &Tier1Scratch,
    step: f32,
) {
    let bw = block.width();
    let bh = block.height();
    let full_stripes = bh / 4;
    let zero_i = unsafe { vdupq_n_s32(0) };
    let zero_f = unsafe { vdupq_n_f32(0.0) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let step_v = unsafe { vdupq_n_f32(step) };
    let sign_bit = unsafe { vdupq_n_u32(0x8000_0000) };

    let dequant = |qv: int32x4_t| -> float32x4_t {
        // SAFETY: NEON intrinsics only; non-FMA `(abs_q + 0.5) * step`.
        unsafe {
            let abs_q = vreinterpretq_u32_s32(vabsq_s32(qv));
            let mag = vmulq_f32(vaddq_f32(vcvtq_f32_u32(abs_q), half), step_v);
            let signed = vreinterpretq_f32_u32(veorq_u32(
                vreinterpretq_u32_f32(mag),
                vandq_u32(vreinterpretq_u32_s32(qv), sign_bit),
            ));
            let is_zero = vceqq_s32(qv, zero_i);
            vbslq_f32(is_zero, zero_f, signed)
        }
    };

    for s in 0..full_stripes {
        let (columns, _) = block.row(4 * s);
        let row0 = (y0 + 4 * s) * stride + x0;
        let mut x = 0usize;
        while x + 4 <= bw {
            // SAFETY: `x + 4 <= bw` and all 4 rows in stripe `s` are in bounds.
            unsafe {
                let (r0, r1, r2, r3) = transpose_4x4_s32(columns.as_ptr().add(x));
                vst1q_f32(ptr.add(row0 + x), dequant(r0));
                vst1q_f32(ptr.add(row0 + stride + x), dequant(r1));
                vst1q_f32(ptr.add(row0 + 2 * stride + x), dequant(r2));
                vst1q_f32(ptr.add(row0 + 3 * stride + x), dequant(r3));
            }
            x += 4;
        }
        while x < bw {
            let col = columns[x];
            for (ci, &v) in col.iter().enumerate() {
                // SAFETY: caller verified bounds.
                unsafe {
                    *ptr.add(row0 + ci * stride + x) =
                        super::scalar::dequantize_i32_to_f32(v, step);
                }
            }
            x += 1;
        }
    }
    for y in (full_stripes * 4)..bh {
        let dst = (y0 + y) * stride + x0;
        let (columns, ci) = block.row(y);
        for (x, column) in columns.iter().enumerate() {
            // SAFETY: caller verified bounds.
            unsafe {
                *ptr.add(dst + x) = super::scalar::dequantize_i32_to_f32(column[ci], step);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9/7 & 5/3 streaming DWT row kernels (non-FMA for 9/7)
// ---------------------------------------------------------------------------

pub(crate) fn dwt97_lift_row(target: &mut [f32], left: &[f32], right: &[f32], coeff: f32) {
    let n = target.len().min(left.len()).min(right.len());
    let coeff_v = unsafe { vdupq_n_f32(coeff) };
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n`; non-FMA `vmulq_f32` + `vaddq_f32`.
        unsafe {
            let t = vld1q_f32(target.as_ptr().add(x));
            let l = vld1q_f32(left.as_ptr().add(x));
            let r = vld1q_f32(right.as_ptr().add(x));
            let res = vaddq_f32(t, vmulq_f32(coeff_v, vaddq_f32(l, r)));
            vst1q_f32(target.as_mut_ptr().add(x), res);
        }
        x += 4;
    }
    while x < n {
        target[x] += coeff * (left[x] + right[x]);
        x += 1;
    }
}

pub(crate) fn dwt97_scale_into(out: &mut [f32], input: &[f32], scale: f32) {
    let n = out.len().min(input.len());
    let scale_v = unsafe { vdupq_n_f32(scale) };
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n`.
        unsafe {
            let v = vld1q_f32(input.as_ptr().add(x));
            vst1q_f32(out.as_mut_ptr().add(x), vmulq_f32(v, scale_v));
        }
        x += 4;
    }
    while x < n {
        out[x] = input[x] * scale;
        x += 1;
    }
}

pub(crate) fn dwt97_interleave_scaled(lo: &[f32], hi: &[f32], out: &mut [f32], scale: f32) {
    let dn = hi.len().min(lo.len());
    let scale_v = unsafe { vdupq_n_f32(scale) };
    let mut i = 0usize;
    while i + 4 <= dn && 2 * i + 8 <= out.len() {
        // SAFETY: `i + 4 <= dn` and `2 * i + 8 <= out.len()`.
        unsafe {
            let l = vmulq_f32(vld1q_f32(lo.as_ptr().add(i)), scale_v);
            let h = vmulq_f32(vld1q_f32(hi.as_ptr().add(i)), scale_v);
            vst2q_f32(out.as_mut_ptr().add(2 * i), float32x4x2_t(l, h));
        }
        i += 4;
    }
    while i < dn && 2 * i + 1 < out.len() {
        out[2 * i] = lo[i] * scale;
        out[2 * i + 1] = hi[i] * scale;
        i += 1;
    }
    if lo.len() > dn && 2 * dn < out.len() {
        out[2 * dn] = lo[dn] * scale;
    }
}

pub(crate) fn dwt53_undo_update_into(out: &mut [i32], lo: &[i32], left: &[i32], right: &[i32]) {
    let n = out.len().min(lo.len()).min(left.len()).min(right.len());
    let two = unsafe { vdupq_n_s32(2) };
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n`.
        unsafe {
            let v = vld1q_s32(lo.as_ptr().add(x));
            let l = vld1q_s32(left.as_ptr().add(x));
            let r = vld1q_s32(right.as_ptr().add(x));
            let d = vshrq_n_s32::<2>(vaddq_s32(vaddq_s32(l, r), two));
            vst1q_s32(out.as_mut_ptr().add(x), vsubq_s32(v, d));
        }
        x += 4;
    }
    while x < n {
        out[x] = lo[x] - ((left[x] + right[x] + 2) >> 2);
        x += 1;
    }
}

pub(crate) fn dwt53_undo_update_in_place(target: &mut [i32], left: &[i32], right: &[i32]) {
    let n = target.len().min(left.len()).min(right.len());
    let two = unsafe { vdupq_n_s32(2) };
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n`.
        unsafe {
            let t = vld1q_s32(target.as_ptr().add(x));
            let l = vld1q_s32(left.as_ptr().add(x));
            let r = vld1q_s32(right.as_ptr().add(x));
            let d = vshrq_n_s32::<2>(vaddq_s32(vaddq_s32(l, r), two));
            vst1q_s32(target.as_mut_ptr().add(x), vsubq_s32(t, d));
        }
        x += 4;
    }
    while x < n {
        target[x] -= (left[x] + right[x] + 2) >> 2;
        x += 1;
    }
}

pub(crate) fn dwt53_undo_predict_in_place(target: &mut [i32], left: &[i32], right: &[i32]) {
    let n = target.len().min(left.len()).min(right.len());
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n`.
        unsafe {
            let t = vld1q_s32(target.as_ptr().add(x));
            let l = vld1q_s32(left.as_ptr().add(x));
            let r = vld1q_s32(right.as_ptr().add(x));
            let d = vshrq_n_s32::<1>(vaddq_s32(l, r));
            vst1q_s32(target.as_mut_ptr().add(x), vaddq_s32(t, d));
        }
        x += 4;
    }
    while x < n {
        target[x] += (left[x] + right[x]) >> 1;
        x += 1;
    }
}

pub(crate) fn dwt53_interleave_i32(lo: &[i32], hi: &[i32], out: &mut [i32]) {
    let dn = hi.len().min(lo.len());
    let mut i = 0usize;
    while i + 4 <= dn && 2 * i + 8 <= out.len() {
        // SAFETY: `i + 4 <= dn` and `2 * i + 8 <= out.len()`.
        unsafe {
            let l = vld1q_s32(lo.as_ptr().add(i));
            let h = vld1q_s32(hi.as_ptr().add(i));
            vst2q_s32(out.as_mut_ptr().add(2 * i), int32x4x2_t(l, h));
        }
        i += 4;
    }
    while i < dn && 2 * i + 1 < out.len() {
        out[2 * i] = lo[i];
        out[2 * i + 1] = hi[i];
        i += 1;
    }
    if lo.len() > dn && 2 * dn < out.len() {
        out[2 * dn] = lo[dn];
    }
}

// ---------------------------------------------------------------------------
// RGB/RGBA/Gray packers (`vst3_u8` / `vst4_u8` / `vst1_u8`)
// ---------------------------------------------------------------------------

#[inline]
unsafe fn f32x4_pair_to_u8x8(
    lo: float32x4_t,
    hi: float32x4_t,
    shift: float32x4_t,
    half: float32x4_t,
    zero: float32x4_t,
    max: float32x4_t,
) -> uint8x8_t {
    unsafe {
        let a = vminnmq_f32(vmaxnmq_f32(vaddq_f32(vaddq_f32(lo, shift), half), zero), max);
        let b = vminnmq_f32(vmaxnmq_f32(vaddq_f32(vaddq_f32(hi, shift), half), zero), max);
        let u_lo = vqmovn_u32(vcvtq_u32_f32(a));
        let u_hi = vqmovn_u32(vcvtq_u32_f32(b));
        vqmovn_u16(vcombine_u16(u_lo, u_hi))
    }
}

#[inline]
unsafe fn i32x4_pair_to_u8x8(lo: int32x4_t, hi: int32x4_t, shift: int32x4_t) -> uint8x8_t {
    unsafe {
        let a = vqmovun_s32(vqaddq_s32(lo, shift));
        let b = vqmovun_s32(vqaddq_s32(hi, shift));
        vqmovn_u16(vcombine_u16(a, b))
    }
}

pub(crate) fn pack_row_f32_prefix(
    y: &[f32],
    cb: &[f32],
    cr: &[f32],
    aux: Option<&[u8]>,
    params: PackRowParams,
    out: &mut [u8],
) -> usize {
    let channels = params.channels;
    let supported = matches!(
        (params.layout, channels),
        (PackedLayout::Sequential, 3 | 4) | (PackedLayout::Rgbx | PackedLayout::Bgra, 4)
    );
    if !supported {
        return 0;
    }
    let width = y.len().min(cb.len()).min(cr.len()).min(out.len() / channels);
    let width = match aux {
        Some(p) => width.min(p.len()),
        None => width,
    };
    let count = width & !7;
    if count == 0 {
        return 0;
    }
    let (c_r, c_g1, c_g2, c_b, shift, half, zero, max, opaque) = unsafe {
        (
            vdupq_n_f32(1.402f32),
            vdupq_n_f32(0.344_13f32),
            vdupq_n_f32(0.714_14f32),
            vdupq_n_f32(1.772f32),
            vdupq_n_f32(128.0),
            vdupq_n_f32(0.5),
            vdupq_n_f32(0.0),
            vdupq_n_f32(255.0),
            vdup_n_u8(255),
        )
    };
    let mut x = 0usize;
    while x < count {
        // SAFETY: `count <= width` guarantees `y`, `cb`, `cr`, `aux` have `>= count` elements
        // and `out` has `>= count * channels` bytes; `(params.layout, channels)` is validated above.
        unsafe {
            let y0 = vld1q_f32(y.as_ptr().add(x));
            let y1 = vld1q_f32(y.as_ptr().add(x + 4));
            let cb0 = vld1q_f32(cb.as_ptr().add(x));
            let cb1 = vld1q_f32(cb.as_ptr().add(x + 4));
            let cr0 = vld1q_f32(cr.as_ptr().add(x));
            let cr1 = vld1q_f32(cr.as_ptr().add(x + 4));

            let (r0, r1, g0, g1, b0, b1) = if params.apply_ict {
                (
                    vaddq_f32(y0, vmulq_f32(c_r, cr0)),
                    vaddq_f32(y1, vmulq_f32(c_r, cr1)),
                    vsubq_f32(vsubq_f32(y0, vmulq_f32(c_g1, cb0)), vmulq_f32(c_g2, cr0)),
                    vsubq_f32(vsubq_f32(y1, vmulq_f32(c_g1, cb1)), vmulq_f32(c_g2, cr1)),
                    vaddq_f32(y0, vmulq_f32(c_b, cb0)),
                    vaddq_f32(y1, vmulq_f32(c_b, cb1)),
                )
            } else {
                (y0, y1, cb0, cb1, cr0, cr1)
            };

            let r8 = f32x4_pair_to_u8x8(r0, r1, shift, half, zero, max);
            let g8 = f32x4_pair_to_u8x8(g0, g1, shift, half, zero, max);
            let b8 = f32x4_pair_to_u8x8(b0, b1, shift, half, zero, max);
            let a8 = match aux {
                Some(p) => vld1_u8(p.as_ptr().add(x)),
                None => opaque,
            };

            match (params.layout, channels) {
                (PackedLayout::Sequential, 3) => {
                    vst3_u8(out.as_mut_ptr().add(3 * x), uint8x8x3_t(r8, g8, b8));
                }
                (PackedLayout::Sequential, 4) => {
                    vst4_u8(out.as_mut_ptr().add(4 * x), uint8x8x4_t(r8, g8, b8, a8));
                }
                (PackedLayout::Rgbx, 4) => {
                    vst4_u8(out.as_mut_ptr().add(4 * x), uint8x8x4_t(r8, g8, b8, opaque));
                }
                (PackedLayout::Bgra, 4) => {
                    vst4_u8(out.as_mut_ptr().add(4 * x), uint8x8x4_t(b8, g8, r8, a8));
                }
                _ => unreachable!(),
            }
        }
        x += 8;
    }
    count
}

pub(crate) fn pack_row_i32_prefix(
    y: &[i32],
    db: &[i32],
    dr: &[i32],
    aux: Option<&[u8]>,
    params: PackRowI32Params,
    out: &mut [u8],
) -> usize {
    let channels = params.channels;
    let supported = matches!(
        (params.layout, channels),
        (PackedLayout::Sequential, 3 | 4) | (PackedLayout::Rgbx | PackedLayout::Bgra, 4)
    );
    if !supported {
        return 0;
    }
    let width = y.len().min(db.len()).min(dr.len()).min(out.len() / channels);
    let width = match aux {
        Some(p) => width.min(p.len()),
        None => width,
    };
    let count = width & !7;
    if count == 0 {
        return 0;
    }
    let (shift, opaque) = unsafe { (vdupq_n_s32(128), vdup_n_u8(255)) };
    let mut x = 0usize;
    while x < count {
        // SAFETY: `count <= width` guarantees `y`, `db`, `dr`, `aux` have `>= count` elements
        // and `out` has `>= count * channels` bytes; `(params.layout, channels)` is validated above.
        unsafe {
            let y0 = vld1q_s32(y.as_ptr().add(x));
            let y1 = vld1q_s32(y.as_ptr().add(x + 4));
            let db0 = vld1q_s32(db.as_ptr().add(x));
            let db1 = vld1q_s32(db.as_ptr().add(x + 4));
            let dr0 = vld1q_s32(dr.as_ptr().add(x));
            let dr1 = vld1q_s32(dr.as_ptr().add(x + 4));

            let (r0, r1, g0, g1, b0, b1) = if params.apply_rct {
                let g0 = vsubq_s32(y0, vshrq_n_s32::<2>(vaddq_s32(db0, dr0)));
                let g1 = vsubq_s32(y1, vshrq_n_s32::<2>(vaddq_s32(db1, dr1)));
                (
                    vaddq_s32(dr0, g0),
                    vaddq_s32(dr1, g1),
                    g0,
                    g1,
                    vaddq_s32(db0, g0),
                    vaddq_s32(db1, g1),
                )
            } else {
                (y0, y1, db0, db1, dr0, dr1)
            };

            let r8 = i32x4_pair_to_u8x8(r0, r1, shift);
            let g8 = i32x4_pair_to_u8x8(g0, g1, shift);
            let b8 = i32x4_pair_to_u8x8(b0, b1, shift);
            let a8 = match aux {
                Some(p) => vld1_u8(p.as_ptr().add(x)),
                None => opaque,
            };

            match (params.layout, channels) {
                (PackedLayout::Sequential, 3) => {
                    vst3_u8(out.as_mut_ptr().add(3 * x), uint8x8x3_t(r8, g8, b8));
                }
                (PackedLayout::Sequential, 4) => {
                    vst4_u8(out.as_mut_ptr().add(4 * x), uint8x8x4_t(r8, g8, b8, a8));
                }
                (PackedLayout::Rgbx, 4) => {
                    vst4_u8(out.as_mut_ptr().add(4 * x), uint8x8x4_t(r8, g8, b8, opaque));
                }
                (PackedLayout::Bgra, 4) => {
                    vst4_u8(out.as_mut_ptr().add(4 * x), uint8x8x4_t(b8, g8, r8, a8));
                }
                _ => unreachable!(),
            }
        }
        x += 8;
    }
    count
}

pub(crate) fn finalize_gray_row_f32_prefix(out: &mut [u8], row: &[f32], shift: f32) -> usize {
    let n = out.len().min(row.len()) & !7;
    if n == 0 {
        return 0;
    }
    let (shift_v, half, zero, max) = unsafe {
        (
            vdupq_n_f32(shift),
            vdupq_n_f32(0.5),
            vdupq_n_f32(0.0),
            vdupq_n_f32(255.0),
        )
    };
    let mut x = 0usize;
    while x < n {
        // SAFETY: `x + 8 <= n`.
        unsafe {
            let s0 = vld1q_f32(row.as_ptr().add(x));
            let s1 = vld1q_f32(row.as_ptr().add(x + 4));
            let bytes = f32x4_pair_to_u8x8(s0, s1, shift_v, half, zero, max);
            vst1_u8(out.as_mut_ptr().add(x), bytes);
        }
        x += 8;
    }
    n
}

pub(crate) fn finalize_gray_row_i32_prefix(out: &mut [u8], row: &[i32], shift: i32) -> usize {
    let n = out.len().min(row.len()) & !7;
    if n == 0 {
        return 0;
    }
    let shift_v = unsafe { vdupq_n_s32(shift) };
    let mut x = 0usize;
    while x < n {
        // SAFETY: `x + 8 <= n`.
        unsafe {
            let s0 = vld1q_s32(row.as_ptr().add(x));
            let s1 = vld1q_s32(row.as_ptr().add(x + 4));
            let bytes = i32x4_pair_to_u8x8(s0, s1, shift_v);
            vst1_u8(out.as_mut_ptr().add(x), bytes);
        }
        x += 8;
    }
    n
}
