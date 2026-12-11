//! Pure-Rust, zero-`unsafe` IEEE 754-2008 binary16 (`f16`) bit conversion.
//!
//! Used to emit [`crate::ProofFormat::RgbF16`] soft-proof buffers without
//! external crates or `unsafe` code. Rounding follows IEEE 754 round-to-nearest,
//! ties-to-even (RNE) across all normal, subnormal, boundary, infinity, and NaN
//! inputs.

/// Convert an IEEE 754 binary32 (`f32`) value to IEEE 754-2008 binary16 (`f16`)
/// bits using round-to-nearest, ties-to-even (RNE).
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    // NaN or Infinity.
    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        // Quiet NaN preserving high payload bits (and guaranteeing non-zero payload).
        let payload = ((mant >> 13) as u16).max(1);
        return sign | 0x7E00 | payload;
    }

    // Rebiased exponent from binary32 (bias 127) to binary16 (bias 15).
    let e = exp - 127 + 15;

    // Overflow to +/- Infinity.
    if e >= 31 {
        return sign | 0x7C00;
    }

    // Normal binary16 range (1..=30).
    if e >= 1 {
        let low = mant & 0x1FFF;
        let round_up = low > 0x1000 || (low == 0x1000 && (mant & 0x2000) != 0);
        let mut frac = (mant >> 13) as u16;
        let mut out_exp = e as u16;
        if round_up {
            frac += 1;
            if frac == 0x0400 {
                frac = 0;
                out_exp += 1;
            }
        }
        if out_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | (out_exp << 10) | frac;
    }

    // Subnormal binary16 range (-10..=0). Because `exp == 0` gives `e == -112`,
    // every value entering this branch is a normal `f32` with an implicit
    // leading 1 bit in its significand.
    if e >= -10 {
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32; // 14..=24
        let half = 1u32 << (shift - 1);
        let low_mask = (1u32 << shift) - 1;
        let low = m & low_mask;
        let mut frac = m >> shift;
        if low > half || (low == half && (frac & 1) != 0) {
            frac += 1;
        }
        // If `frac` carries from `0x03FF` to `0x0400`, it forms the exact bit
        // pattern of the smallest normal binary16 (`exp = 1, frac = 0`).
        return sign | (frac as u16);
    }

    // Underflow to +/- 0.0 (including binary32 zeros and subnormals).
    sign
}

/// Convert IEEE 754-2008 binary16 (`f16`) bits back to an `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = bits & 0x03FF;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal binary16: value = (-1)^sign * frac * 2^-24.
        let mut m = u32::from(frac);
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let f32_exp = ((e + 127) as u32) << 23;
        let f32_mant = (m & 0x03FF) << 13;
        return f32::from_bits(sign | f32_exp | f32_mant);
    }

    if exp == 0x1F {
        if frac == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        let f32_mant = u32::from(frac) << 13;
        return f32::from_bits(sign | 0x7FC0_0000 | f32_mant);
    }

    let f32_exp = (u32::from(exp) + 112) << 23;
    let f32_mant = u32::from(frac) << 13;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Convert a normalized 16-bit display channel (`0..=65535` -> `[0.0, 1.0]`) to
/// IEEE 754 binary16 bits.
#[inline]
pub fn u16_norm_to_f16_bits(sample: u16) -> u16 {
    f32_to_f16_bits(f32::from(sample) / 65_535.0)
}

/// Build a heap-allocated 65,536-entry lookup table mapping every `u16`
/// normalized sample directly to its IEEE 754 binary16 bit pattern.
pub fn build_u16_to_f16_lut() -> Box<[u16]> {
    (0..=u16::MAX)
        .map(u16_norm_to_f16_bits)
        .collect::<Vec<u16>>()
        .into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_special_and_canonical_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65_504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(-65_504.0), 0xFBFF);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        // NaN preserves quiet NaN semantics and never produces Inf.
        let qnan = f32_to_f16_bits(f32::NAN);
        assert_eq!(qnan & 0x7C00, 0x7C00);
        assert_ne!(qnan & 0x03FF, 0);
        assert!(f16_bits_to_f32(qnan).is_nan());
        let neg_nan = f32_to_f16_bits(-f32::NAN);
        assert_eq!(neg_nan & 0x8000, 0x8000);
        assert!(f16_bits_to_f32(neg_nan).is_nan());
    }

    #[test]
    fn subnormals_underflow_and_smallest_normal_carry() {
        // Smallest positive subnormal: 2^-24 = 0x0001
        let min_sub = f32::from_bits((127 - 24) << 23);
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
        assert_eq!(f32_to_f16_bits(-min_sub), 0x8001);

        // Exact half of smallest subnormal (2^-25) ties to even -> 0x0000
        let half_sub = f32::from_bits((127 - 25) << 23);
        assert_eq!(f32_to_f16_bits(half_sub), 0x0000);
        assert_eq!(f32_to_f16_bits(-half_sub), 0x8000);

        // Strictly above 2^-25 rounds up to 0x0001
        let just_above_half = f32::from_bits(((127 - 25) << 23) | 1);
        assert_eq!(f32_to_f16_bits(just_above_half), 0x0001);

        // 3 * 2^-25 ties between 0x0001 (odd) and 0x0002 (even) -> 0x0002
        let three_halves = 1.5 * min_sub;
        assert_eq!(f32_to_f16_bits(three_halves), 0x0002);

        // 5 * 2^-25 ties between 0x0002 (even) and 0x0003 (odd) -> 0x0002
        let five_halves = 2.5 * min_sub;
        assert_eq!(f32_to_f16_bits(five_halves), 0x0002);

        // Largest subnormal: 1023 * 2^-24 = 0x03FF
        let max_sub = 1023.0 * min_sub;
        assert_eq!(f32_to_f16_bits(max_sub), 0x03FF);

        // Midpoint between largest subnormal (0x03FF, odd) and smallest normal (0x0400, even)
        // rounds up to smallest normal 0x0400.
        let sub_to_norm_tie = 1023.5 * min_sub;
        assert_eq!(f32_to_f16_bits(sub_to_norm_tie), 0x0400);

        // Smallest normal: 2^-14 = 0x0400
        let min_norm = f32::from_bits((127 - 14) << 23);
        assert_eq!(f32_to_f16_bits(min_norm), 0x0400);

        // Deep underflow preserves sign
        assert_eq!(f32_to_f16_bits(1e-20), 0x0000);
        assert_eq!(f32_to_f16_bits(-1e-20), 0x8000);
    }

    #[test]
    fn normal_rounding_ties_and_overflow() {
        // Near 1.0 (0x3C00), 1 ULP in f16 is 2^-10. Half ULP is 2^-11.
        // 1.0 + 2^-11 ties between 0x3C00 (even) and 0x3C01 (odd) -> 0x3C00.
        assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3C00);
        // 1.0 + 2^-11 + eps -> 0x3C01.
        let above_tie = f32::from_bits((1.0 + 2.0f32.powi(-11)).to_bits() + 1);
        assert_eq!(f32_to_f16_bits(above_tie), 0x3C01);
        // 1.0 + 3 * 2^-11 ties between 0x3C01 (odd) and 0x3C02 (even) -> 0x3C02.
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02);

        // Overflow boundary: max finite f16 is 65504 (0x7BFF, odd), next step is 65536 (Inf).
        // Halfway is 65520: 65519 rounds to 0x7BFF, 65520 ties to even (Inf 0x7C00).
        assert_eq!(f32_to_f16_bits(65_519.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65_520.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-65_520.0), 0xFC00);
        assert_eq!(f32_to_f16_bits(1e10), 0x7C00);
    }

    #[test]
    fn all_non_nan_f16_values_round_trip_identically() {
        for bits in 0u16..=u16::MAX {
            let exp = (bits >> 10) & 0x1F;
            let frac = bits & 0x03FF;
            if exp == 0x1F && frac != 0 {
                // NaN payload bits are canonicalized to quiet NaN.
                assert!(f16_bits_to_f32(bits).is_nan());
                continue;
            }
            let as_f32 = f16_bits_to_f32(bits);
            assert_eq!(
                f32_to_f16_bits(as_f32),
                bits,
                "round-trip failed for 0x{bits:04x} ({as_f32})"
            );
        }
    }

    #[test]
    fn u16_lut_is_monotonic_and_bounded_in_unit_interval() {
        let lut = build_u16_to_f16_lut();
        assert_eq!(lut.len(), 65_536);
        assert_eq!(lut[0], 0x0000);
        assert_eq!(lut[65_535], 0x3C00);
        let mut prev = 0.0f32;
        for (idx, &bits) in lut.iter().enumerate() {
            assert_eq!(bits, u16_norm_to_f16_bits(idx as u16));
            let val = f16_bits_to_f32(bits);
            assert!(val.is_finite() && (0.0..=1.0).contains(&val));
            assert!(val >= prev, "non-monotonic at {idx}: {val} < {prev}");
            prev = val;
        }
    }
}
