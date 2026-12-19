//! Packed stripe-column Tier-1 coding state for encoding and decoding.
//!
//! One `u32` per column of a four-row stripe holds everything the three
//! coding passes ask about that column (the OpenJPEG `opj_flag_t` layout):
//!
//! * bits 0..18 — significance of the 3 × 6 neighbourhood: three columns
//!   (west, this, east) by six rows (the row above the stripe, its four rows,
//!   the row below), bit `3 * row + column`. Shifting the word right by
//!   `3 * ci` lines sample `ci`'s own 3 × 3 neighbourhood up with the
//!   [`T1_SIGMA_NW`](super::consts::T1_SIGMA_NW) … `T1_SIGMA_SE` bits, so the
//!   zero-coding LUT indexes it directly, and `T1_SIGMA_THIS` (bit 4) is the
//!   sample itself.
//! * bits 18, 19 + 3 ci, 31 — `CHI`: the sign of the row above, of sample
//!   `ci`, and of the row below.
//! * bit 20 + 3 ci — `MU`: sample `ci` has been refined before.
//! * bit 21 + 3 ci — `PI`: sample `ci` was coded in this bit-plane's
//!   significance pass.
//!
//! A word of zero means "nothing in this column or next to it has happened",
//! which is exactly the cleanup pass's run-length condition and lets the
//! significance and refinement passes skip the column with one test. The
//! grid has one padding column on each side and one padding stripe above
//! and below, so neighbour updates never leave the grid.

/// The sample itself, for `ci = 0`.
pub(crate) const T1_SIGMA_THIS: u32 = 1 << 4;
/// Row-below neighbours (south-west, south, south-east of `ci = 3`).
pub(crate) const T1_SIGMA_15: u32 = 1 << 15;
pub(crate) const T1_SIGMA_16: u32 = 1 << 16;
pub(crate) const T1_SIGMA_17: u32 = 1 << 17;
/// Sign of the row above the stripe.
pub(crate) const T1_CHI_0_I: u32 = 18;
/// Sign of sample `ci = 0`; sample `ci` is at `T1_CHI_1_I + 3 * ci`.
pub(crate) const T1_CHI_1_I: u32 = 19;
/// Sign of sample `ci = 1` (the south neighbour of `ci = 0`).
pub(crate) const T1_CHI_2_I: u32 = 22;
/// Sign of the row below the stripe.
pub(crate) const T1_CHI_5_I: u32 = 31;
/// Refinement history of sample `ci = 0`.
pub(crate) const T1_MU_0: u32 = 1 << 20;
/// Significance-pass membership of sample `ci = 0`.
pub(crate) const T1_PI_0: u32 = 1 << 21;
/// All four `PI` bits.
pub(crate) const T1_PI_ALL: u32 = T1_PI_0 | (T1_PI_0 << 3) | (T1_PI_0 << 6) | (T1_PI_0 << 9);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StripeFlags {
    stride: usize,
    words: Vec<u32>,
}

impl StripeFlags {
    pub(crate) fn new() -> Self {
        Self {
            stride: 0,
            words: Vec::new(),
        }
    }

    /// Reuse the backing allocation for a `width × height` code block.
    pub(crate) fn reset(&mut self, width: usize, height: usize) {
        self.stride = width + 2;
        let rows = height.div_ceil(4) + 2;
        self.words.resize(self.stride * rows, 0);
        self.words.fill(0);
    }

    #[inline(always)]
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    #[inline(always)]
    pub(crate) fn words_mut(&mut self) -> &mut [u32] {
        &mut self.words
    }

    /// Whether any sample still carries a significance-pass membership bit;
    /// the cleanup pass must clear them all.
    pub(crate) fn has_visited(&self) -> bool {
        self.words.iter().any(|&word| word & T1_PI_ALL != 0)
    }
}

use super::consts::{
    T1_LUT_SGN_E, T1_LUT_SGN_N, T1_LUT_SGN_S, T1_LUT_SGN_W, T1_SIGMA_E, T1_SIGMA_N, T1_SIGMA_NE,
    T1_SIGMA_NW, T1_SIGMA_S, T1_SIGMA_W,
};

pub(crate) const COLUMN_SAMPLES: u32 = 0o1111;

/// The samples of a column the significance propagation pass codes: not yet
/// significant, not already coded in this pass, and with at least one
/// significant neighbour (D.3.1).
#[inline(always)]
pub(crate) fn significance_candidates(word: u32) -> u32 {
    // Bit `3 j` of `any_in_row` says row `j` of the 3 × 6 neighbourhood has
    // a significant sample, and of `beside` that its west or east one is.
    // Sample `ci` sits in row `ci + 1`: its neighbours are all of rows `ci`
    // and `ci + 2` and the two beside it.
    let any_in_row = word | (word >> 1) | (word >> 2);
    let beside = word | (word >> 2);
    let has_neighbour = any_in_row | (any_in_row >> 6) | (beside >> 3);
    has_neighbour & !(word >> 4) & !(word >> 21) & COLUMN_SAMPLES
}

/// Sign-coding LUT index (Table D.3 contribution bits) for the sample at
/// `shift` from its column word and the west and east column words.
#[inline(always)]
pub(crate) fn sign_lut_index_const<const ROW: usize>(word: u32, west: u32, east: u32) -> usize {
    let shift = (ROW as u32) * 3;
    let mut lu = (word >> shift) & (T1_SIGMA_N | T1_SIGMA_W | T1_SIGMA_E | T1_SIGMA_S);
    lu |= (west >> (T1_CHI_1_I + shift)) & T1_LUT_SGN_W;
    lu |= (east >> (T1_CHI_1_I - 2 + shift)) & T1_LUT_SGN_E;
    // The sign above sample 0 is the stripe above's; above the others it is
    // the previous sample's.
    let north = if ROW == 0 {
        T1_CHI_0_I - 4
    } else {
        T1_CHI_1_I - 7 + shift
    };
    lu |= (word >> north) & T1_LUT_SGN_N;
    lu |= (word >> (T1_CHI_2_I - 6 + shift)) & T1_LUT_SGN_S;
    (lu & 0xff) as usize
}

/// Record that the sample at `ROW` of column `x` became significant with
/// sign `sign` (1 = negative). In vertically causal mode the stripe above
/// never learns about row 0 (Annex D.7).
#[inline(always)]
pub(crate) fn mark_significant_const<const VC: bool, const ROW: usize>(
    north: &mut [u32],
    mid: &mut [u32],
    south: &mut [u32],
    x: usize,
    word: &mut u32,
    sign: u32,
) {
    let shift = (ROW as u32) * 3;
    mid[x] |= T1_SIGMA_E << shift;
    *word |= ((sign << T1_CHI_1_I) | T1_SIGMA_THIS) << shift;
    mid[x + 2] |= T1_SIGMA_W << shift;
    if ROW == 0 && !VC {
        north[x + 1] |= (sign << T1_CHI_5_I) | T1_SIGMA_16;
        north[x] |= T1_SIGMA_17;
        north[x + 2] |= T1_SIGMA_15;
    }
    if ROW == 3 {
        south[x + 1] |= (sign << T1_CHI_0_I) | T1_SIGMA_N;
        south[x] |= T1_SIGMA_NE;
        south[x + 2] |= T1_SIGMA_NW;
    }
}

/// The samples of a column the magnitude refinement pass codes: significant
/// before this bit-plane's significance pass (D.3.3).
#[inline(always)]
pub(crate) fn refinement_samples(word: u32) -> u32 {
    (word >> 4) & !(word >> 21) & COLUMN_SAMPLES
}
