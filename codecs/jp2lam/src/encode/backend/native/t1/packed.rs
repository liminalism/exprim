//! Annex D default MQ passes. The styled encoder retains the general scan.
use super::{MqCoder, T1_CTXNO_AGG, T1_CTXNO_UNI, mr_mse_delta, sig_mse_delta};
use crate::tier1::consts::T1_SIGMA_NEIGHBOURS;
use crate::tier1::helpers::{magnitude_context, orientation_index};
use crate::tier1::luts::{LUT_CTXNO_ZC, LUT_SC_CTX_SPB};
use crate::tier1::stripe::{
    StripeFlags, T1_MU_0, T1_PI_0, T1_PI_ALL, T1_SIGMA_THIS, mark_significant_const,
    refinement_samples, sign_lut_index_const, significance_candidates,
};

/// Route a decision through the branchless-exchange MQ variant when the pass
/// measures distortion; the plain path stays untouched for lossless.
#[inline(always)]
fn encode<const M: bool>(mq: &mut MqCoder, ctx: u8, bit: u8) {
    if M {
        mq.encode_with_ctx_branchless(ctx, bit);
    } else {
        mq.encode_with_ctx(ctx, bit);
    }
}

// For bitplanes 0..=19 every squared midpoint error is below 2^40
// and a legal block has at most 4096 samples. Both the original f64
// deltas and their sum are exact, including quarter-unit intermediates.
// Preserve the original rounding order above this range.
#[derive(Default)]
struct Distortion<const WIDE: bool> {
    exact: i64,
    wide: f64,
}

impl<const WIDE: bool> Distortion<WIDE> {
    #[inline(always)]
    fn add<const REFINEMENT: bool>(&mut self, mag: u32, one: u32) {
        if WIDE {
            self.wide += if REFINEMENT {
                mr_mse_delta(mag, one)
            } else {
                sig_mse_delta(mag, one)
            };
            return;
        }
        let x = if REFINEMENT {
            i64::from(mag & (2 * one - 1)) - i64::from(one)
        } else {
            i64::from(mag)
        };
        let y = i64::from(mag & (one - 1)) - i64::from(one >> 1);
        // (x + 0.5)^2 - (y + 0.5)^2
        self.exact += (x - y) * (x + y + 1);
    }

    fn total(self) -> f64 {
        if WIDE { self.wide } else { self.exact as f64 }
    }
}

#[inline(always)]
fn gather_samples<const STATS: bool>(
    col: &mut [u32; 4],
    samples: [i32; 4],
    max: &mut [u32; 4],
    nnz: &mut [usize; 4],
) {
    for (lane, value) in samples.into_iter().enumerate() {
        let mag = value.unsigned_abs();
        if STATS {
            max[lane] = max[lane].max(mag);
            nnz[lane] += usize::from(mag != 0);
        }
        col[lane] = mag | (value as u32 & (1 << 31));
    }
}

/// Fold one quantized chunk into its packed columns.
///
/// Only `rows` lanes were quantized; the rest of a partial stripe stays zero.
fn fold_chunk(
    columns: &mut [[u32; 4]],
    rows: usize,
    scratch: &[[i32; 64]],
    fold: &mut impl FnMut(u32),
) {
    for (offset, col) in columns.iter_mut().enumerate() {
        for (lane, slot) in col.iter_mut().enumerate() {
            let value = if lane < rows {
                scratch[lane][offset]
            } else {
                0
            };
            let magnitude = value.unsigned_abs();
            fold(magnitude);
            *slot = magnitude | (value as u32 & (1 << 31));
        }
    }
}

/// Sign-magnitude lanes reserve negative zero for the one magnitude
/// that needs 32 bits.
fn signed_coefficient(lane: u32) -> i32 {
    match lane {
        0x8000_0000 => i32::MIN,
        0x8000_0001.. => -(lane as i32 & i32::MAX),
        _ => lane as i32,
    }
}

pub(super) struct Packed {
    columns: Vec<[u32; 4]>,
    flags: StripeFlags,
    width: usize,
    height: usize,
    lut: &'static [u8; 512],
}

impl Packed {
    pub(super) fn new() -> Self {
        Self {
            columns: Vec::new(),
            flags: StripeFlags::new(),
            width: 0,
            height: 0,
            lut: &LUT_CTXNO_ZC[0],
        }
    }

    pub(super) fn load(
        &mut self,
        src: &super::NativeComponentCoefficients,
        rect: &super::CodeBlockRect,
    ) -> (u32, usize) {
        self.load_plane::<true>(&src.data, src.width, rect)
    }

    /// Fill the packed columns from a row-major plane with `stride`.
    ///
    /// `STATS` is false when the caller already knows the maximum magnitude and
    /// non-zero count (the cursor's seed histogram), so the extra reduction is
    /// skipped without changing the packed state.
    pub(super) fn load_plane<const STATS: bool>(
        &mut self,
        plane: &[i32],
        stride: usize,
        rect: &super::CodeBlockRect,
    ) -> (u32, usize) {
        let width = (rect.x1 - rect.x0) as usize;
        let height = (rect.y1 - rect.y0) as usize;
        self.width = width;
        self.height = height;
        self.lut = &LUT_CTXNO_ZC[orientation_index(rect.band)];
        self.columns.resize(width * height.div_ceil(4), [0; 4]);
        let mut max = [0u32; 4];
        let mut nnz = [0usize; 4];
        for (k, stripe) in self.columns.chunks_exact_mut(width).enumerate() {
            let rows = (height - 4 * k).min(4);
            let start = (rect.y0 as usize + 4 * k) * stride + rect.x0 as usize;
            let row = |i: usize| {
                let offset = start + i.min(rows - 1) * stride;
                &plane[offset..offset + width]
            };
            let (a, b, c, d) = (row(0), row(1), row(2), row(3));
            for (x, col) in stripe.iter_mut().enumerate() {
                let mut samples = [a[x], b[x], c[x], d[x]];
                samples[rows..].fill(0);
                gather_samples::<STATS>(col, samples, &mut max, &mut nnz);
            }
        }
        if STATS {
            (*max.iter().max().unwrap(), nnz.iter().sum())
        } else {
            (0, 0)
        }
    }

    /// Fill the packed columns from a floating-point plane, quantizing every
    /// sample with the dispatched kernel and folding each magnitude into
    /// `fold`.
    ///
    /// The plane is only read, so a caller may drop it as soon as this
    /// returns. Rows are quantized in horizontal chunks through the normal
    /// `QuantizeRectFn` dispatch into a fixed stack scratch, so no whole
    /// quantized plane exists and the rounding is exactly the planar path's.
    /// A partial stripe is zero-padded exactly like [`Self::load_plane`]; the
    /// padding bypasses the kernel and folds as a zero magnitude.
    pub(super) fn seed_quantized(
        &mut self,
        plane: &[f32],
        stride: usize,
        rect: &super::CodeBlockRect,
        step: f32,
        mut fold: impl FnMut(u32),
    ) {
        let width = (rect.x1 - rect.x0) as usize;
        let height = (rect.y1 - rect.y0) as usize;
        self.width = width;
        self.height = height;
        self.lut = &LUT_CTXNO_ZC[orientation_index(rect.band)];
        self.columns.resize(width * height.div_ceil(4), [0; 4]);
        // One dispatch capture per block, and at most one stripe's rows of
        // quantized scratch: only the written chunk prefix is ever read.
        let quantize = crate::simd::PRIMITIVES.quant.quantize_f32_rect;
        const CHUNK: usize = 64;
        let mut scratch = [[0i32; CHUNK]; 4];
        for (k, stripe) in self.columns.chunks_exact_mut(width).enumerate() {
            let rows = (height - 4 * k).min(4);
            let start = (rect.y0 as usize + 4 * k) * stride + rect.x0 as usize;
            let row = |i: usize| {
                let offset = start + i.min(rows - 1) * stride;
                &plane[offset..offset + width]
            };
            let source = [row(0), row(1), row(2), row(3)];
            for x0 in (0..width).step_by(CHUNK) {
                let n = (width - x0).min(CHUNK);
                for lane in 0..rows {
                    quantize(
                        &source[lane][x0..x0 + n],
                        &mut scratch[lane][..n],
                        n,
                        0,
                        0,
                        n,
                        1,
                        step,
                    );
                }
                fold_chunk(&mut stripe[x0..x0 + n], rows, &scratch, &mut fold);
            }
        }
    }

    /// Mean of min(|a-b| / 2^bp, 1) over valid horizontal and vertical
    /// neighbors. A gradient contributes its exact magnitude once its bit
    /// length is <= bp. The remaining gradients each contribute one.
    pub(super) fn clipped_gradients(&self) -> [f64; 32] {
        Self::gradient_ratios(self.width, self.height, |x, y| {
            signed_coefficient(self.columns[(y / 4) * self.width + x][y % 4])
        })
    }

    /// Shared with a borrowed coefficient plane. The memory-limited visitor
    /// must use the same predictor without packing a whole tile first.
    pub(super) fn gradient_ratios(
        width: usize,
        height: usize,
        at: impl Fn(usize, usize) -> i32,
    ) -> [f64; 32] {
        let mut counts = [0u32; 33];
        let mut sums = [0u64; 33];
        // At most 4096 samples per code block and two edges per sample.
        let mut pairs = 0u32;
        let mut add = |a: i32, b: i32| {
            let delta = a.abs_diff(b);
            let bits = (u32::BITS - delta.leading_zeros()) as usize;
            counts[bits] += 1;
            sums[bits] += u64::from(delta);
            pairs += 1;
        };
        for y in 0..height {
            for x in 1..width {
                add(at(x - 1, y), at(x, y));
            }
        }
        for y in 1..height {
            for x in 0..width {
                add(at(x, y - 1), at(x, y));
            }
        }
        if pairs == 0 {
            return [1.0; 32];
        }
        let mut clipped = pairs;
        let mut below = 0u64;
        std::array::from_fn(|bp| {
            clipped -= counts[bp];
            below += sums[bp];
            let scale = 1u64 << bp;
            (below + u64::from(clipped) * scale) as f64 / (u64::from(pairs) * scale) as f64
        })
    }

    pub(super) fn reset_flags(&mut self) {
        self.flags.reset(self.width, self.height);
    }

    #[cfg(test)]
    pub(super) fn reset(&mut self, block: &super::NativeTier1CodeBlock) {
        let (width, height) = (block.width, block.height);
        self.width = width;
        self.height = height;
        self.lut = &LUT_CTXNO_ZC[orientation_index(block.band)];

        let columns = &mut self.columns;
        // Unused rows of a partial stripe are masked in every pass.
        columns.resize(width * height.div_ceil(4), [0; 4]);
        for (y, row) in block.coefficients.chunks_exact(width).enumerate() {
            let start = y / 4 * width;
            for (col, &sample) in columns[start..start + width].iter_mut().zip(row) {
                col[y % 4] = sample.unsigned_abs() | ((sample as u32) & (1 << 31));
            }
        }
    }

    pub(super) fn propagate<const M: bool>(&mut self, mq: &mut MqCoder, bp: u8) -> (usize, f64) {
        self.scan::<M, true>(mq, bp)
    }
    pub(super) fn cleanup<const M: bool>(&mut self, mq: &mut MqCoder, bp: u8) -> (usize, f64) {
        self.scan::<M, false>(mq, bp)
    }

    fn scan<const M: bool, const SP: bool>(&mut self, mq: &mut MqCoder, bp: u8) -> (usize, f64) {
        if M && bp >= 20 {
            self.scan_impl::<M, SP, true>(mq, bp)
        } else {
            self.scan_impl::<M, SP, false>(mq, bp)
        }
    }

    fn scan_impl<const M: bool, const SP: bool, const WIDE: bool>(
        &mut self,
        mq: &mut MqCoder,
        bp: u8,
    ) -> (usize, f64) {
        let mut pass = Pass {
            mq,
            one: 1 << bp,
            lut: self.lut,
            count: 0,
            mse: Distortion::<WIDE>::default(),
        };
        let stride = self.flags.stride();
        let flags = self.flags.words_mut();
        for (k, columns) in self.columns.chunks_exact(self.width).enumerate() {
            let (north, rest) = flags[k * stride..].split_at_mut(stride);
            let (mid, rest) = rest.split_at_mut(stride);
            let mut stripe = Stripe {
                north,
                mid,
                south: &mut rest[..stride],
                rows: (self.height - 4 * k).min(4),
            };
            if stripe.rows == 4 {
                for (x, col) in columns.iter().enumerate() {
                    pass.column::<M, SP, true>(&mut stripe, x, col);
                }
            } else {
                for (x, col) in columns.iter().enumerate() {
                    pass.column::<M, SP, false>(&mut stripe, x, col);
                }
            }
        }
        (pass.count, pass.mse.total())
    }

    pub(super) fn refine<const M: bool>(&mut self, mq: &mut MqCoder, bp: u8) -> f64 {
        if M && bp >= 20 {
            self.refine_impl::<M, true>(mq, bp)
        } else {
            self.refine_impl::<M, false>(mq, bp)
        }
    }

    fn refine_impl<const M: bool, const WIDE: bool>(&mut self, mq: &mut MqCoder, bp: u8) -> f64 {
        let mut mse = Distortion::<WIDE>::default();
        let one = 1 << bp;
        let stride = self.flags.stride();
        let words = self.flags.words_mut()[stride..].chunks_exact_mut(stride);
        for (columns, row) in self.columns.chunks_exact(self.width).zip(words) {
            for (col, word) in columns.iter().zip(&mut row[1..]) {
                let active = refinement_samples(*word);
                if active == 0 {
                    continue;
                }
                refine_row::<M, WIDE, 0>(mq, *word, col, active, one, &mut mse);
                refine_row::<M, WIDE, 1>(mq, *word, col, active, one, &mut mse);
                refine_row::<M, WIDE, 2>(mq, *word, col, active, one, &mut mse);
                refine_row::<M, WIDE, 3>(mq, *word, col, active, one, &mut mse);
                *word |= active * T1_MU_0;
            }
        }
        mse.total()
    }
}

#[inline(always)]
fn refine_row<const M: bool, const WIDE: bool, const ROW: usize>(
    mq: &mut MqCoder,
    word: u32,
    col: &[u32; 4],
    active: u32,
    one: u32,
    mse: &mut Distortion<WIDE>,
) {
    let shift = 3 * ROW;
    if active & (1 << shift) == 0 {
        return;
    }
    let local = word >> shift;
    let ctx = magnitude_context(local & T1_SIGMA_NEIGHBOURS != 0, local & T1_MU_0 != 0);
    encode::<M>(mq, ctx, u8::from(col[ROW] & one != 0));
    if M {
        mse.add::<true>(col[ROW] & 0x7fff_ffff, one);
    }
}

struct Stripe<'a> {
    north: &'a mut [u32],
    mid: &'a mut [u32],
    south: &'a mut [u32],
    rows: usize,
}

struct Pass<'a, const WIDE: bool> {
    mq: &'a mut MqCoder,
    one: u32,
    lut: &'static [u8; 512],
    count: usize,
    mse: Distortion<WIDE>,
}

impl<const WIDE: bool> Pass<'_, WIDE> {
    #[inline(always)]
    fn column<const M: bool, const SP: bool, const FULL: bool>(
        &mut self,
        s: &mut Stripe<'_>,
        x: usize,
        col: &[u32; 4],
    ) {
        let mut word = s.mid[x + 1];
        if SP && significance_candidates(word) == 0 {
            return;
        }
        // D.3.4 aggregation is available only for a full inactive column.
        let mut run = None;
        if !SP && word == 0 && FULL {
            let any = (col[0] | col[1] | col[2] | col[3]) & self.one != 0;
            encode::<M>(self.mq, T1_CTXNO_AGG, u8::from(any));
            if !any {
                return;
            }
            let first = col.iter().take_while(|v| **v & self.one == 0).count();
            encode::<M>(self.mq, T1_CTXNO_UNI, (first >> 1) as u8);
            encode::<M>(self.mq, T1_CTXNO_UNI, (first & 1) as u8);
            run = Some(first);
        }
        self.row::<M, SP, FULL, 0>(s, x, &mut word, col[0], run);
        self.row::<M, SP, FULL, 1>(s, x, &mut word, col[1], run);
        self.row::<M, SP, FULL, 2>(s, x, &mut word, col[2], run);
        self.row::<M, SP, FULL, 3>(s, x, &mut word, col[3], run);
        s.mid[x + 1] = if SP { word } else { word & !T1_PI_ALL };
    }

    #[inline(always)]
    fn row<const M: bool, const SP: bool, const FULL: bool, const ROW: usize>(
        &mut self,
        s: &mut Stripe<'_>,
        x: usize,
        word: &mut u32,
        sample: u32,
        run: Option<usize>,
    ) {
        if (!FULL && ROW >= s.rows) || run.is_some_and(|first| ROW < first) {
            return;
        }
        // Read the updated word for each row. Earlier samples in this
        // column can make a later sample eligible for propagation.
        let local = *word >> (3 * ROW);
        let neighbours = local & T1_SIGMA_NEIGHBOURS;
        if local & (T1_SIGMA_THIS | T1_PI_0) != 0 || (SP && neighbours == 0) {
            return;
        }
        if SP {
            *word |= T1_PI_0 << (3 * ROW);
        }
        if run != Some(ROW) {
            let bit = u8::from(sample & self.one != 0);
            encode::<M>(self.mq, self.lut[neighbours as usize], bit);
            if bit == 0 {
                return;
            }
        }
        let sign = sample >> 31;
        let index = sign_lut_index_const::<ROW>(*word, s.mid[x], s.mid[x + 2]);
        let entry = LUT_SC_CTX_SPB[index];
        encode::<M>(self.mq, entry >> 1, sign as u8 ^ (entry & 1));
        mark_significant_const::<false, ROW>(s.north, s.mid, s.south, x, word, sign);
        self.count += 1;
        if M {
            self.mse.add::<false>(sample & 0x7fff_ffff, self.one);
        }
    }
}
