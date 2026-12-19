//! Annex F forward transforms for non-degenerate levels. Split before lifting
//! so both axes use contiguous slices, including tiles with odd origins.

use super::irrev97::{ALPHA, BETA, DELTA, GAMMA, INV_K, K};

pub(super) fn transform<T: Copy + Default>(
    data: &mut [T],
    stride: usize,
    steps: &[(usize, usize, bool, bool)],
    lift: impl Fn(&mut [T], &mut [T], usize, bool),
) {
    // Reuse one buffer for a band of columns or one row. Bound the band
    // to 256 KiB for 32-bit samples, except when a single line is longer.
    let height = steps[0].1;
    let columns = (65536 / height).clamp(1, 128).min(stride.div_ceil(2));
    let mut scratch = vec![T::default(); (height * columns).max(stride)];
    crate::encode::counters::record_dwt_scratch(std::mem::size_of_val(&scratch[..]));

    for &(w, h, x_even, y_even) in steps {
        // Vertical first. Each adjacent pair of rows contributes one row
        // to each half of the split, with an optional last unpaired row.
        let low_rows = (h + usize::from(y_even)) / 2;
        for x in (0..w).step_by(columns) {
            let pitch = columns.min(w - x);
            let band = &mut scratch[..h * pitch];
            let (low, high) = band.split_at_mut(low_rows * pitch);
            gather_rows(&data[x..], stride, low, pitch, !y_even);
            gather_rows(&data[x..], stride, high, pitch, y_even);
            lift(low, high, pitch, y_even);
            for (i, src) in band.chunks_exact(pitch).enumerate() {
                let start = i * stride + x;
                data[start..start + pitch].copy_from_slice(src);
            }
        }

        let line = &mut scratch[..w];
        for row in data.chunks_exact_mut(stride).take(h) {
            let (low, high) = line.split_at_mut((w + usize::from(x_even)) / 2);
            gather_samples(&row[..w], low, !x_even);
            gather_samples(&row[..w], high, x_even);
            lift(low, high, 1, x_even);
            row[..w].copy_from_slice(line);
        }
    }
}

#[inline]
fn gather_rows<T: Copy>(data: &[T], stride: usize, rows: &mut [T], pitch: usize, odd: bool) {
    for (i, dst) in rows.chunks_exact_mut(pitch).enumerate() {
        let start = (2 * i + usize::from(odd)) * stride;
        dst.copy_from_slice(&data[start..start + pitch]);
    }
}

#[inline]
fn gather_samples<T: Copy>(row: &[T], dst: &mut [T], odd: bool) {
    for (v, &sample) in dst
        .iter_mut()
        .zip(row[usize::from(odd)..].iter().step_by(2))
    {
        *v = sample;
    }
}

/// Whole-sample symmetric extension duplicates the nearest source at each
/// exposed end. In between, the two neighbors are one pitch apart.
#[inline]
fn neighbors<T>(
    target: &mut [T],
    source: &[T],
    pitch: usize,
    target_first: bool,
    apply: impl Fn(&mut [T], &[T], &[T]),
) {
    let start = if target_first { pitch } else { 0 };
    let (first, rest) = target.split_at_mut(start);
    if target_first {
        apply(first, &source[..pitch], &source[..pitch]);
    }
    let n = source.len() - pitch;
    let (middle, last) = rest.split_at_mut(n);
    apply(middle, &source[..n], &source[pitch..]);
    if !last.is_empty() {
        apply(last, &source[n..], &source[n..]);
    }
}

pub(super) fn lift_53(low: &mut [i32], high: &mut [i32], pitch: usize, even: bool) {
    neighbors(high, low, pitch, !even, |out, left, right| {
        for ((v, &l), &r) in out.iter_mut().zip(left).zip(right) {
            *v -= (l + r) >> 1;
        }
    });
    neighbors(low, high, pitch, even, |out, left, right| {
        for ((v, &l), &r) in out.iter_mut().zip(left).zip(right) {
            *v += (l + r + 2) >> 2;
        }
    });
}

pub(super) fn lift_97(low: &mut [f32], high: &mut [f32], pitch: usize, even: bool) {
    let kernel = crate::simd::PRIMITIVES.kernel;
    for (predict, update) in [(ALPHA, BETA), (GAMMA, DELTA)] {
        neighbors(high, low, pitch, !even, |out, left, right| {
            super::stream97::lift_row(out, left, right, predict, kernel);
        });
        neighbors(low, high, pitch, even, |out, left, right| {
            super::stream97::lift_row(out, left, right, update, kernel);
        });
    }
    for x in low {
        *x *= INV_K;
    }
    for x in high {
        *x *= K;
    }
}

#[cfg(test)]
mod tests {
    use super::super::{forward_53_2d_in_place_at, forward_97_2d_in_place_at};

    #[test]
    fn annex_f_bands_match_line_lifting_at_each_origin_phase() {
        for (w, h, levels) in [
            (2, 2, 1),
            (3, 4, 1),
            (17, 19, 3),
            (128, 64, 5),
            (257, 67, 5),
            (513, 521, 5),
        ] {
            let input: Vec<i32> = (0..w * h)
                .map(|i| ((i * 773 + i / w * 123) % 4093) as i32 - 2046)
                .collect();
            for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1), (6, 11)] {
                let split = |limit| {
                    let mut ints = input.clone();
                    let mut floats: Vec<_> = input.iter().map(|&v| v as f32 * 0.37).collect();
                    forward_53_2d_in_place_at(&mut ints, w, h, levels, x, y, limit).expect("5/3");
                    forward_97_2d_in_place_at(&mut floats, w, h, levels, x, y, limit).expect("9/7");
                    (
                        ints,
                        floats.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    )
                };
                let (a, b) = split(None);
                let (c, d) = split(Some(usize::MAX));
                assert!(a == c, "5/3 {w}x{h} at {x},{y}");
                assert!(b == d, "9/7 {w}x{h} at {x},{y}");
            }
        }
    }
}
