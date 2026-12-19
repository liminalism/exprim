//! Annex D default MQ passes. The styled encoder retains the general scan.
use super::{
    MqCoder, NativeTier1CodeBlock, T1_CTXNO_AGG, T1_CTXNO_UNI, mr_mse_delta, sig_mse_delta,
};
use crate::tier1::consts::T1_SIGMA_NEIGHBOURS;
use crate::tier1::helpers::{magnitude_context, orientation_index};
use crate::tier1::luts::{LUT_CTXNO_ZC, LUT_SC_CTX_SPB};
use crate::tier1::stripe::{
    StripeFlags, T1_MU_0, T1_PI_0, T1_PI_ALL, T1_SIGMA_THIS, mark_significant_const,
    refinement_samples, sign_lut_index_const, significance_candidates,
};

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

    pub(super) fn reset(&mut self, block: &NativeTier1CodeBlock) {
        let (width, height) = (block.width, block.height);
        self.width = width;
        self.height = height;
        self.lut = &LUT_CTXNO_ZC[orientation_index(block.band)];
        self.flags.reset(width, height);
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
        let mut pass = Pass {
            mq,
            one: 1 << bp,
            lut: self.lut,
            count: 0,
            mse: 0.0,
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
            for (x, col) in columns.iter().enumerate() {
                pass.column::<M, SP>(&mut stripe, x, col);
            }
        }
        (pass.count, pass.mse)
    }

    pub(super) fn refine<const M: bool>(&mut self, mq: &mut MqCoder, bp: u8) -> f64 {
        let mut mse = 0.0;
        let one = 1 << bp;
        let stride = self.flags.stride();
        let words = self.flags.words_mut()[stride..].chunks_exact_mut(stride);
        for (columns, row) in self.columns.chunks_exact(self.width).zip(words) {
            for (col, word) in columns.iter().zip(&mut row[1..]) {
                let active = refinement_samples(*word);
                if active == 0 {
                    continue;
                }
                refine_row::<M, 0>(mq, *word, col, active, one, &mut mse);
                refine_row::<M, 1>(mq, *word, col, active, one, &mut mse);
                refine_row::<M, 2>(mq, *word, col, active, one, &mut mse);
                refine_row::<M, 3>(mq, *word, col, active, one, &mut mse);
                *word |= active * T1_MU_0;
            }
        }
        mse
    }
}

#[inline(always)]
fn refine_row<const M: bool, const ROW: usize>(
    mq: &mut MqCoder,
    word: u32,
    col: &[u32; 4],
    active: u32,
    one: u32,
    mse: &mut f64,
) {
    let shift = 3 * ROW;
    if active & (1 << shift) == 0 {
        return;
    }
    let local = word >> shift;
    let ctx = magnitude_context(local & T1_SIGMA_NEIGHBOURS != 0, local & T1_MU_0 != 0);
    mq.encode_with_ctx(ctx, u8::from(col[ROW] & one != 0));
    if M {
        *mse += mr_mse_delta(col[ROW] & 0x7fff_ffff, one);
    }
}

struct Stripe<'a> {
    north: &'a mut [u32],
    mid: &'a mut [u32],
    south: &'a mut [u32],
    rows: usize,
}

struct Pass<'a> {
    mq: &'a mut MqCoder,
    one: u32,
    lut: &'static [u8; 512],
    count: usize,
    mse: f64,
}

impl Pass<'_> {
    #[inline(always)]
    fn column<const M: bool, const SP: bool>(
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
        if !SP && word == 0 && s.rows == 4 {
            let any = (col[0] | col[1] | col[2] | col[3]) & self.one != 0;
            self.mq.encode_with_ctx(T1_CTXNO_AGG, u8::from(any));
            if !any {
                return;
            }
            let first = col.iter().take_while(|v| **v & self.one == 0).count();
            self.mq.encode_with_ctx(T1_CTXNO_UNI, (first >> 1) as u8);
            self.mq.encode_with_ctx(T1_CTXNO_UNI, (first & 1) as u8);
            run = Some(first);
        }
        self.row::<M, SP, 0>(s, x, &mut word, col[0], run);
        self.row::<M, SP, 1>(s, x, &mut word, col[1], run);
        self.row::<M, SP, 2>(s, x, &mut word, col[2], run);
        self.row::<M, SP, 3>(s, x, &mut word, col[3], run);
        s.mid[x + 1] = if SP { word } else { word & !T1_PI_ALL };
    }

    #[inline(always)]
    fn row<const M: bool, const SP: bool, const ROW: usize>(
        &mut self,
        s: &mut Stripe<'_>,
        x: usize,
        word: &mut u32,
        sample: u32,
        run: Option<usize>,
    ) {
        if ROW >= s.rows || run.is_some_and(|first| ROW < first) {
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
            self.mq.encode_with_ctx(self.lut[neighbours as usize], bit);
            if bit == 0 {
                return;
            }
        }
        let sign = sample >> 31;
        let index = sign_lut_index_const::<ROW>(*word, s.mid[x], s.mid[x + 2]);
        let entry = LUT_SC_CTX_SPB[index];
        self.mq
            .encode_with_ctx(entry >> 1, sign as u8 ^ (entry & 1));
        mark_significant_const::<false, ROW>(s.north, s.mid, s.south, x, word, sign);
        self.count += 1;
        if M {
            self.mse += sig_mse_delta(sample & 0x7fff_ffff, self.one);
        }
    }
}
