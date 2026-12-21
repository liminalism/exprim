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

/// Split leading-magnitude histogram accumulated during [`Packed::seed_quantized`].
///
/// Separate `counts` and `sums` avoid the 16-byte `MagnitudeBin` stride in the
/// inner loop. Index `31` records `|i32::MIN|` so the branchless update needs
/// neither a zero check nor a 32-bit overflow check per sample.
pub(super) struct MagnitudeHistogram {
    pub(super) counts: [u32; 32],
    pub(super) sums: [u64; 32],
}

impl Default for MagnitudeHistogram {
    fn default() -> Self {
        Self {
            counts: [0; 32],
            sums: [0; 32],
        }
    }
}

#[inline(always)]
fn fold_sample(value: i32, hist: &mut MagnitudeHistogram) -> u32 {
    let magnitude = value.unsigned_abs();
    let nonzero = u32::from(magnitude != 0);
    let idx = (31 - (magnitude | 1).leading_zeros()) as usize;
    hist.counts[idx] += nonzero;
    hist.sums[idx] += u64::from(magnitude);
    magnitude | (value as u32 & (1 << 31))
}

#[inline(always)]
fn fold_sample_u16(value: i32, hist: &mut MagnitudeHistogram, overflow: &mut bool) -> u16 {
    let magnitude = value.unsigned_abs();
    let nonzero = u32::from(magnitude != 0);
    let idx = (31 - (magnitude | 1).leading_zeros()) as usize;
    hist.counts[idx] += nonzero;
    hist.sums[idx] += u64::from(magnitude);
    *overflow |= magnitude >= 0x8000;
    (magnitude as u16) | ((value as u32 >> 16) as u16 & 0x8000)
}

/// Fold one quantized chunk directly into compact `u16` columns, setting
/// `overflow` if any magnitude needs more than 15 bits.
fn fold_chunk_u16(
    columns: &mut [[u16; 4]],
    rows: usize,
    scratch: &[[i32; 64]],
    hist: &mut MagnitudeHistogram,
    overflow: &mut bool,
) {
    if rows == 4 {
        let (r0, r1, r2, r3) = (&scratch[0], &scratch[1], &scratch[2], &scratch[3]);
        for (offset, col) in columns.iter_mut().enumerate() {
            *col = [
                fold_sample_u16(r0[offset], hist, overflow),
                fold_sample_u16(r1[offset], hist, overflow),
                fold_sample_u16(r2[offset], hist, overflow),
                fold_sample_u16(r3[offset], hist, overflow),
            ];
        }
        return;
    }
    for (offset, col) in columns.iter_mut().enumerate() {
        for (lane, slot) in col.iter_mut().enumerate() {
            let value = if lane < rows {
                scratch[lane][offset]
            } else {
                0
            };
            *slot = fold_sample_u16(value, hist, overflow);
        }
    }
}

/// Fold one quantized chunk into its packed columns.
///
/// Only `rows` lanes were quantized; the rest of a partial stripe stays zero.
fn fold_chunk(
    columns: &mut [[u32; 4]],
    rows: usize,
    scratch: &[[i32; 64]],
    hist: &mut MagnitudeHistogram,
) {
    if rows == 4 {
        let (r0, r1, r2, r3) = (&scratch[0], &scratch[1], &scratch[2], &scratch[3]);
        for (offset, col) in columns.iter_mut().enumerate() {
            *col = [
                fold_sample(r0[offset], hist),
                fold_sample(r1[offset], hist),
                fold_sample(r2[offset], hist),
                fold_sample(r3[offset], hist),
            ];
        }
        return;
    }
    for (offset, col) in columns.iter_mut().enumerate() {
        for (lane, slot) in col.iter_mut().enumerate() {
            let value = if lane < rows {
                scratch[lane][offset]
            } else {
                0
            };
            *slot = fold_sample(value, hist);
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

/// Sign-magnitude column word stored by [`Packed`].
///
/// Most lossy 8-bit blocks have magnitudes well below `2^15`, so packing
/// them into `u16` (sign in bit 15, magnitude in bits `0..=14`) halves live
/// cursor coefficient storage and Tier-1 cache pressure. Blocks with any
/// magnitude `>= 2^15` stay in `u32` (sign in bit 31).
trait SampleWord: Copy {
    fn mag(self) -> u32;
    fn sign(self) -> u32;
    fn bit_set(self, one: u32) -> bool;
    fn any_bit_set(col: &[Self; 4], one: u32) -> bool;
    fn signed(self) -> i32;
}

impl SampleWord for u32 {
    #[inline(always)]
    fn mag(self) -> u32 {
        self & 0x7fff_ffff
    }
    #[inline(always)]
    fn sign(self) -> u32 {
        self >> 31
    }
    #[inline(always)]
    fn bit_set(self, one: u32) -> bool {
        self & one != 0
    }
    #[inline(always)]
    fn any_bit_set(col: &[Self; 4], one: u32) -> bool {
        (col[0] | col[1] | col[2] | col[3]) & one != 0
    }
    #[inline(always)]
    fn signed(self) -> i32 {
        signed_coefficient(self)
    }
}

impl SampleWord for u16 {
    #[inline(always)]
    fn mag(self) -> u32 {
        u32::from(self & 0x7fff)
    }
    #[inline(always)]
    fn sign(self) -> u32 {
        u32::from(self >> 15)
    }
    #[inline(always)]
    fn bit_set(self, one: u32) -> bool {
        debug_assert!(one <= (1 << 14));
        (u32::from(self) & one) != 0
    }
    #[inline(always)]
    fn any_bit_set(col: &[Self; 4], one: u32) -> bool {
        debug_assert!(one <= (1 << 14));
        (u32::from(col[0] | col[1] | col[2] | col[3]) & one) != 0
    }
    #[inline(always)]
    fn signed(self) -> i32 {
        let mag = (self & 0x7fff) as i32;
        if self & 0x8000 != 0 { -mag } else { mag }
    }
}

enum Columns {
    Wide(Vec<[u32; 4]>),
    Compact(Vec<[u16; 4]>),
}

impl Columns {
    fn reset_wide(&mut self, len: usize) -> &mut [[u32; 4]] {
        match self {
            Self::Wide(wide) => {
                wide.resize(len, [0; 4]);
                wide.as_mut_slice()
            }
            Self::Compact(_) => {
                *self = Self::Wide(vec![[0; 4]; len]);
                let Self::Wide(wide) = self else {
                    unreachable!();
                };
                wide.as_mut_slice()
            }
        }
    }

    fn reset_compact(&mut self, len: usize) -> &mut [[u16; 4]] {
        match self {
            Self::Compact(compact) => {
                compact.resize(len, [0; 4]);
                compact.as_mut_slice()
            }
            Self::Wide(_) => {
                *self = Self::Compact(vec![[0; 4]; len]);
                let Self::Compact(compact) = self else {
                    unreachable!();
                };
                compact.as_mut_slice()
            }
        }
    }
}

pub(super) struct Packed {
    columns: Columns,
    flags: StripeFlags,
    width: usize,
    height: usize,
    lut: &'static [u8; 512],
}

impl Packed {
    pub(super) fn new() -> Self {
        Self {
            columns: Columns::Wide(Vec::new()),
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
        let columns = self.columns.reset_wide(width * height.div_ceil(4));
        let mut max = [0u32; 4];
        let mut nnz = [0usize; 4];
        for (k, stripe) in columns.chunks_exact_mut(width).enumerate() {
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
    /// sample with the dispatched kernel and accumulating the leading-magnitude
    /// histogram into `hist`.
    ///
    /// Optimistically packs directly into `u16` columns (one allocation, no
    /// post-pass copy) and falls back to `u32` only when a sample's magnitude
    /// exceeds 15 bits.
    pub(super) fn seed_quantized(
        &mut self,
        plane: &[f32],
        stride: usize,
        rect: &super::CodeBlockRect,
        step: f32,
        hist: &mut MagnitudeHistogram,
    ) {
        let width = (rect.x1 - rect.x0) as usize;
        let height = (rect.y1 - rect.y0) as usize;
        self.width = width;
        self.height = height;
        self.lut = &LUT_CTXNO_ZC[orientation_index(rect.band)];
        let columns = self.columns.reset_compact(width * height.div_ceil(4));
        let quantize = crate::simd::PRIMITIVES.quant.quantize_f32_rect;
        const CHUNK: usize = 64;
        let mut scratch = [[0i32; CHUNK]; 4];
        let mut overflow = false;
        for (k, stripe) in columns.chunks_exact_mut(width).enumerate() {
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
                fold_chunk_u16(&mut stripe[x0..x0 + n], rows, &scratch, hist, &mut overflow);
                if overflow {
                    self.seed_quantized_wide(plane, stride, rect, step, hist);
                    return;
                }
            }
        }
    }

    #[cold]
    fn seed_quantized_wide(
        &mut self,
        plane: &[f32],
        stride: usize,
        rect: &super::CodeBlockRect,
        step: f32,
        hist: &mut MagnitudeHistogram,
    ) {
        *hist = MagnitudeHistogram::default();
        let width = (rect.x1 - rect.x0) as usize;
        let height = (rect.y1 - rect.y0) as usize;
        let columns = self.columns.reset_wide(width * height.div_ceil(4));
        let quantize = crate::simd::PRIMITIVES.quant.quantize_f32_rect;
        const CHUNK: usize = 64;
        let mut scratch = [[0i32; CHUNK]; 4];
        for (k, stripe) in columns.chunks_exact_mut(width).enumerate() {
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
                fold_chunk(&mut stripe[x0..x0 + n], rows, &scratch, hist);
            }
        }
    }

    /// Mean of min(|a-b| / 2^bp, 1) over valid horizontal and vertical
    /// neighbors. A gradient contributes its exact magnitude once its bit
    /// length is <= bp. The remaining gradients each contribute one.
    pub(super) fn clipped_gradients(&self) -> [f64; 32] {
        match &self.columns {
            Columns::Wide(cols) => Self::gradient_ratios(self.width, self.height, |x, y| {
                cols[(y / 4) * self.width + x][y % 4].signed()
            }),
            Columns::Compact(cols) => Self::gradient_ratios(self.width, self.height, |x, y| {
                cols[(y / 4) * self.width + x][y % 4].signed()
            }),
        }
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

        // Unused rows of a partial stripe are masked in every pass.
        let columns = self.columns.reset_wide(width * height.div_ceil(4));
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
        let one = 1 << bp;
        match &self.columns {
            Columns::Wide(cols) => scan_words::<u32, M, SP, WIDE>(
                cols,
                self.width,
                self.height,
                self.lut,
                &mut self.flags,
                mq,
                one,
            ),
            Columns::Compact(cols) => scan_words::<u16, M, SP, WIDE>(
                cols,
                self.width,
                self.height,
                self.lut,
                &mut self.flags,
                mq,
                one,
            ),
        }
    }

    pub(super) fn refine<const M: bool>(&mut self, mq: &mut MqCoder, bp: u8) -> f64 {
        if M && bp >= 20 {
            self.refine_impl::<M, true>(mq, bp)
        } else {
            self.refine_impl::<M, false>(mq, bp)
        }
    }

    fn refine_impl<const M: bool, const WIDE: bool>(&mut self, mq: &mut MqCoder, bp: u8) -> f64 {
        let one = 1 << bp;
        match &self.columns {
            Columns::Wide(cols) => {
                refine_words::<u32, M, WIDE>(cols, self.width, &mut self.flags, mq, one)
            }
            Columns::Compact(cols) => {
                refine_words::<u16, M, WIDE>(cols, self.width, &mut self.flags, mq, one)
            }
        }
    }
}

fn scan_words<W: SampleWord, const M: bool, const SP: bool, const WIDE: bool>(
    cols: &[[W; 4]],
    width: usize,
    height: usize,
    lut: &'static [u8; 512],
    flags: &mut StripeFlags,
    mq: &mut MqCoder,
    one: u32,
) -> (usize, f64) {
    let mut pass = Pass {
        mq,
        one,
        lut,
        count: 0,
        mse: Distortion::<WIDE>::default(),
    };
    let stride = flags.stride();
    let words = flags.words_mut();
    for (k, columns) in cols.chunks_exact(width).enumerate() {
        let (north, rest) = words[k * stride..].split_at_mut(stride);
        let (mid, rest) = rest.split_at_mut(stride);
        let mut stripe = Stripe {
            north,
            mid,
            south: &mut rest[..stride],
            rows: (height - 4 * k).min(4),
        };
        if stripe.rows == 4 {
            for (x, col) in columns.iter().enumerate() {
                pass.column::<W, M, SP, true>(&mut stripe, x, col);
            }
        } else {
            for (x, col) in columns.iter().enumerate() {
                pass.column::<W, M, SP, false>(&mut stripe, x, col);
            }
        }
    }
    (pass.count, pass.mse.total())
}

fn refine_words<W: SampleWord, const M: bool, const WIDE: bool>(
    cols: &[[W; 4]],
    width: usize,
    flags: &mut StripeFlags,
    mq: &mut MqCoder,
    one: u32,
) -> f64 {
    let mut mse = Distortion::<WIDE>::default();
    let stride = flags.stride();
    let words = flags.words_mut()[stride..].chunks_exact_mut(stride);
    for (columns, row) in cols.chunks_exact(width).zip(words) {
        for (col, word) in columns.iter().zip(&mut row[1..]) {
            let active = refinement_samples(*word);
            if active == 0 {
                continue;
            }
            refine_row::<W, M, WIDE, 0>(mq, *word, col, active, one, &mut mse);
            refine_row::<W, M, WIDE, 1>(mq, *word, col, active, one, &mut mse);
            refine_row::<W, M, WIDE, 2>(mq, *word, col, active, one, &mut mse);
            refine_row::<W, M, WIDE, 3>(mq, *word, col, active, one, &mut mse);
            *word |= active * T1_MU_0;
        }
    }
    mse.total()
}

#[inline(always)]
fn refine_row<W: SampleWord, const M: bool, const WIDE: bool, const ROW: usize>(
    mq: &mut MqCoder,
    word: u32,
    col: &[W; 4],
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
    encode::<M>(mq, ctx, u8::from(col[ROW].bit_set(one)));
    if M {
        mse.add::<true>(col[ROW].mag(), one);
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
    fn column<W: SampleWord, const M: bool, const SP: bool, const FULL: bool>(
        &mut self,
        s: &mut Stripe<'_>,
        x: usize,
        col: &[W; 4],
    ) {
        let mut word = s.mid[x + 1];
        if SP && significance_candidates(word) == 0 {
            return;
        }
        // D.3.4 aggregation is available only for a full inactive column.
        let mut run = None;
        if !SP && word == 0 && FULL {
            let any = W::any_bit_set(col, self.one);
            encode::<M>(self.mq, T1_CTXNO_AGG, u8::from(any));
            if !any {
                return;
            }
            let first = col.iter().take_while(|v| !v.bit_set(self.one)).count();
            encode::<M>(self.mq, T1_CTXNO_UNI, (first >> 1) as u8);
            encode::<M>(self.mq, T1_CTXNO_UNI, (first & 1) as u8);
            run = Some(first);
        }
        self.row::<W, M, SP, FULL, 0>(s, x, &mut word, col[0], run);
        self.row::<W, M, SP, FULL, 1>(s, x, &mut word, col[1], run);
        self.row::<W, M, SP, FULL, 2>(s, x, &mut word, col[2], run);
        self.row::<W, M, SP, FULL, 3>(s, x, &mut word, col[3], run);
        s.mid[x + 1] = if SP { word } else { word & !T1_PI_ALL };
    }

    #[inline(always)]
    fn row<W: SampleWord, const M: bool, const SP: bool, const FULL: bool, const ROW: usize>(
        &mut self,
        s: &mut Stripe<'_>,
        x: usize,
        word: &mut u32,
        sample: W,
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
            let bit = u8::from(sample.bit_set(self.one));
            encode::<M>(self.mq, self.lut[neighbours as usize], bit);
            if bit == 0 {
                return;
            }
        }
        let sign = sample.sign();
        let index = sign_lut_index_const::<ROW>(*word, s.mid[x], s.mid[x + 2]);
        let entry = LUT_SC_CTX_SPB[index];
        encode::<M>(self.mq, entry >> 1, sign as u8 ^ (entry & 1));
        mark_significant_const::<false, ROW>(s.north, s.mid, s.south, x, word, sign);
        self.count += 1;
        if M {
            self.mse.add::<false>(sample.mag(), self.one);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::BandOrientation;
    use crate::tiling::CodeBlockRect;

    #[test]
    fn compact_u16_matches_wide_u32_across_passes_and_gradients() {
        let width = 7usize;
        let height = 9usize; // exercises partial bottom stripe
        let plane: Vec<f32> = (0..width * height)
            .map(|i| match i {
                0 => 32767.0,
                1 => -32767.0,
                2 => 0.0,
                3 => -1.0,
                4 => 1.0,
                _ => ((i as i32 * 973) % 4000 - 2000) as f32,
            })
            .collect();
        let rect = CodeBlockRect {
            block_id: 0,
            tile_index: 0,
            component: 0,
            resolution: 0,
            band: BandOrientation::Ll,
            precinct_index: 0,
            x0: 0,
            y0: 0,
            x1: width as u32,
            y1: height as u32,
        };

        let mut wide = Packed::new();
        let mut hist_w = MagnitudeHistogram::default();
        wide.seed_quantized_wide(&plane, width, &rect, 1.0, &mut hist_w);
        wide.width = width;
        wide.height = height;
        wide.lut = &LUT_CTXNO_ZC[orientation_index(rect.band)];
        assert!(hist_w.counts[15..32].iter().all(|&c| c == 0));

        let mut compact = Packed::new();
        let mut hist_c = MagnitudeHistogram::default();
        compact.seed_quantized(&plane, width, &rect, 1.0, &mut hist_c);
        assert!(matches!(compact.columns, Columns::Compact(_)));
        assert_eq!(hist_c.counts, hist_w.counts);
        assert_eq!(hist_c.sums, hist_w.sums);

        assert_eq!(compact.clipped_gradients(), wide.clipped_gradients());

        wide.reset_flags();
        compact.reset_flags();
        let mut mq_w = MqCoder::with_capacity(256);
        let mut mq_c = MqCoder::with_capacity(256);
        for bp in (0..15).rev() {
            if bp == 14 {
                assert_eq!(compact.cleanup::<true>(&mut mq_c, bp), wide.cleanup::<true>(&mut mq_w, bp));
            } else {
                assert_eq!(compact.propagate::<true>(&mut mq_c, bp), wide.propagate::<true>(&mut mq_w, bp));
                assert_eq!(compact.refine::<true>(&mut mq_c, bp), wide.refine::<true>(&mut mq_w, bp));
                assert_eq!(compact.cleanup::<true>(&mut mq_c, bp), wide.cleanup::<true>(&mut mq_w, bp));
            }
        }
        assert_eq!(mq_c.flush_and_restart(), mq_w.flush_and_restart());

        // Exercise the overflow fallback when a sample needs >= 16 bits.
        let mut big_plane = plane;
        big_plane[5] = -40000.0;
        let mut promoted = Packed::new();
        let mut hist_p = MagnitudeHistogram::default();
        promoted.seed_quantized(&big_plane, width, &rect, 1.0, &mut hist_p);
        assert!(matches!(promoted.columns, Columns::Wide(_)));
        assert_eq!(hist_p.counts[15], 1);
    }
}
