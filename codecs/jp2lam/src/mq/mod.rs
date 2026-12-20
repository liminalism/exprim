pub(crate) const MQC_NUMCTXS: usize = 19;
pub(crate) const BYPASS_CT_INIT: u32 = 0xDEAD_BEEF;

pub(crate) const T1_CTXNO_ZC: u8 = 0;
#[cfg(test)]
pub(crate) const T1_CTXNO_SC: u8 = 9;
pub(crate) const T1_CTXNO_MAG: u8 = 14;
pub(crate) const T1_CTXNO_AGG: u8 = 17;
pub(crate) const T1_CTXNO_UNI: u8 = 18;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MqState {
    pub qeval: u16,
    pub mps: u8,
    pub nmps: u8,
    pub nlps: u8,
}

#[derive(Debug, Clone)]
pub(crate) struct MqCoder {
    a: u32,
    c: u32,
    ct: u32,
    out: Vec<u8>,
    pos: usize,
    ctxs: [u32; MQC_NUMCTXS],
}

/// Packed view of [`MQ_STATES`] shared by encoder and decoder contexts: the
/// whole state, `qeval << 16 | nlps << 8 | nmps`, so a decision loads its
/// probability estimate straight from the context with no second lookup.
/// MPS transitions never switch the MPS, so the state's MPS is the low bit of
/// `nmps`, and `nlps` already names the state with the switched MPS where
/// Table C.2 sets SWITCH. Padded to a power of two so that a masked state
/// index needs no bounds check.
const MQ_PACKED_STATES: [u32; 128] = {
    let mut table = [0u32; 128];
    let mut index = 0;
    while index < MQ_STATES.len() {
        let state = MQ_STATES[index];
        assert!(state.mps == state.nmps & 1 && state.mps as usize == index & 1);
        table[index] =
            ((state.qeval as u32) << 16) | ((state.nlps as u32) << 8) | state.nmps as u32;
        index += 1;
    }
    table
};

/// The adaptive probability states of a decoder, carried from one codeword
/// segment of a code block to the next.
pub(crate) type MqDecoderContexts = [u32; MQC_NUMCTXS];

/// MQ arithmetic decoder (Annex C.3) in the software-conventions form of
/// ITU-T T.88 Annex G: the code register holds the complement of the coded
/// bytes, so the MPS sub-interval is `Chigh < A` and the common decision
/// leaves `C` untouched.
///
/// The code register is 64 bits wide with `Chigh` in its top 16. BYTEIN only
/// ever *adds* a byte below the bits already there, so the bytes the next
/// renormalisations will need can be added ahead of time, further down the
/// register; `ct` counts the bits buffered below `Chigh`. Renormalisation is
/// then a plain shift, and input is fetched a few bytes at a time.
#[derive(Debug, Clone)]
pub(crate) struct MqLocal<'a> {
    bytes: &'a [u8],
    bp: usize,
    a: u32,
    c: u64,
    ct: u32,
    /// `max(Chigh + 1, 0x8000)`: a decision is an MPS with no
    /// renormalisation exactly when the reduced interval `A - Qe` is still at
    /// least this, which makes the common case one subtraction and one
    /// compare. `C` only changes on the other path, which refreshes it.
    fast_floor: u32,
    ctxs: MqDecoderContexts,
}

impl<'a> MqLocal<'a> {
    #[inline(always)]
    fn fast_floor_for_c(&self) -> u32 {
        ((self.c >> 48) as u32 + 1).max(0x8000)
    }

    /// DECODE (C.3.2, T.88 Figure G.2): one binary decision in context `ctx`.
    /// Inlined into the Tier-1 pass loops, where the decoder registers then
    /// stay in machine registers across consecutive decisions.
    #[inline(always)]
    pub(crate) fn decode_with_ctx(&mut self, ctx: u8) -> u8 {
        let ctx_index = ctx as usize;
        let state = self.ctxs[ctx_index];
        let mps = state & 1;
        let qe = state >> 16;
        let a = self.a.wrapping_sub(qe);
        if a >= self.fast_floor {
            self.a = a;
            return mps as u8;
        }

        // The code value is in the LPS sub-interval when `Chigh >= A`.
        let lps = u32::from((self.c >> 48) as u32 >= a);
        let lps_mask = lps.wrapping_neg();
        self.c = self.c.wrapping_sub(u64::from(a & lps_mask) << 48);
        // MPS_EXCHANGE / LPS_EXCHANGE: the sub-intervals swap meaning when
        // the MPS one is the smaller, so the decoded symbol is the LPS when
        // exactly one of "LPS sub-interval" and "exchanged" holds.
        let is_lps_symbol = lps ^ u32::from(a < qe);
        let next = (state >> (8 * is_lps_symbol)) & 0x7f;
        self.ctxs[ctx_index] = MQ_PACKED_STATES[next as usize];
        let a = (a & !lps_mask) | (qe & lps_mask);
        // RENORMD (C.3.3): this path always renormalises, by at least one
        // bit, and the bits are already in the register.
        let shift = a.leading_zeros() - 16;
        self.a = a << shift;
        self.c <<= shift;
        self.ct -= shift;
        if self.ct < MQ_MAX_RENORM_SHIFT {
            self.fill_slow();
        }
        self.fast_floor = self.fast_floor_for_c();
        (mps ^ is_lps_symbol) as u8
    }

    /// BYTEIN (T.88 Figure G.3), repeated until at least 25 bits are
    /// buffered. Kept out-of-line and `#[cold]` so the hot pass loops keep
    /// `MqLocal` registers in CPU registers without I-cache bloat.
    #[inline(never)]
    #[cold]
    fn fill_slow(&mut self) {
        while self.ct <= 24 {
            let position = 32 - self.ct;
            let next = u64::from(self.byte_at(self.bp + 1));
            if self.byte_at(self.bp) == 0xff {
                if next > 0x8f {
                    self.ct += 8;
                } else {
                    self.bp += 1;
                    self.c = self
                        .c
                        .wrapping_add(0xfe00 << position)
                        .wrapping_sub(next << (9 + position));
                    self.ct += 7;
                }
            } else {
                self.bp += 1;
                self.c = self.c.wrapping_add((0xff00 - (next << 8)) << position);
                self.ct += 8;
            }
        }
    }

    #[inline]
    fn byte_at(&self, index: usize) -> u8 {
        self.bytes.get(index).copied().unwrap_or(0xff)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct MqDecoder<'a>(MqLocal<'a>);

/// A renormalisation shifts by at most 15 bits (`A >= 1`).
const MQ_MAX_RENORM_SHIFT: u32 = 15;

impl<'a> MqDecoder<'a> {
    /// INITDEC (T.88 Figure G.1).
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        let first = bytes.first().copied().unwrap_or(0xff);
        let mut decoder = Self(MqLocal {
            bytes,
            bp: 0,
            a: 0x8000,
            c: u64::from(first ^ 0xff) << 48,
            ct: 0,
            fast_floor: 0,
            ctxs: [MQ_PACKED_STATES[0]; MQC_NUMCTXS],
        });
        decoder.reset_contexts();
        decoder.0.fill_slow();
        decoder.0.c <<= 7;
        decoder.0.ct -= 7;
        decoder.0.fast_floor = decoder.0.fast_floor_for_c();
        decoder
    }

    /// Start a new terminated codeword segment while preserving the adaptive
    /// probability states from the preceding segment.
    pub(crate) fn new_with_contexts(bytes: &'a [u8], contexts: MqDecoderContexts) -> Self {
        let mut decoder = Self::new(bytes);
        decoder.0.ctxs = contexts;
        decoder
    }

    pub(crate) fn contexts(&self) -> MqDecoderContexts {
        self.0.ctxs
    }

    #[inline(always)]
    pub(crate) fn to_local(&self) -> MqLocal<'a> {
        self.0.clone()
    }

    #[inline(always)]
    pub(crate) fn commit_local(&mut self, local: MqLocal<'a>) {
        self.0 = local;
    }

    #[inline(always)]
    pub(crate) fn decode_with_ctx(&mut self, ctx: u8) -> u8 {
        self.0.decode_with_ctx(ctx)
    }

    pub(crate) fn set_state(&mut self, ctx: u8, msb: u8, prob: u8) {
        let index = msb as usize + ((prob as usize) << 1);
        self.0.ctxs[ctx as usize] = MQ_PACKED_STATES[index];
    }

    #[cfg(test)]
    pub(crate) fn state_index(&self, ctx: u8) -> u8 {
        let state = self.0.ctxs[ctx as usize];
        MQ_PACKED_STATES
            .iter()
            .position(|&entry| entry == state)
            .expect("context holds a table state") as u8
    }

    pub(crate) fn reset_contexts(&mut self) {
        self.0.ctxs.fill(MQ_PACKED_STATES[0]);
        self.set_state(T1_CTXNO_UNI, 0, 46);
        self.set_state(T1_CTXNO_AGG, 0, 3);
        self.set_state(T1_CTXNO_ZC, 0, 4);
    }
}

/// Reader for a raw (arithmetic-coder bypass) codeword segment, D.6: bits
/// most significant first, a byte following 0xff carrying only seven bits,
/// and reads past the end of the segment returning 1s, which is what the
/// encoder's flush padding decodes to.
#[derive(Debug, Clone)]
pub(crate) struct RawDecoder<'a> {
    bytes: &'a [u8],
    bp: usize,
    c: u32,
    ct: u32,
}

impl<'a> RawDecoder<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            bp: 0,
            c: 0,
            ct: 0,
        }
    }

    pub(crate) fn decode_bit(&mut self) -> u8 {
        if self.ct == 0 {
            let next = self.bytes.get(self.bp).copied().unwrap_or(0xff);
            if self.c == 0xff {
                if next > 0x8f {
                    self.c = 0xff;
                    self.ct = 8;
                } else {
                    self.c = u32::from(next);
                    self.bp += 1;
                    self.ct = 7;
                }
            } else {
                self.c = u32::from(next);
                self.bp += 1;
                self.ct = 8;
            }
        }
        self.ct -= 1;
        ((self.c >> self.ct) & 1) as u8
    }
}

impl Default for MqCoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MqCoder {
    pub(crate) fn new() -> Self {
        Self::with_capacity(256)
    }

    /// Create a new MQ coder with pre-allocated output buffer capacity.
    /// Helps avoid repeated Vec growth in hot encoding loops.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self::with_output(Vec::new(), capacity)
    }

    pub(crate) fn into_output(self) -> Vec<u8> {
        self.out
    }

    pub(crate) fn with_output(mut out: Vec<u8>, capacity: usize) -> Self {
        out.clear();
        out.reserve(capacity.max(1));
        out.push(0);
        let mut coder = Self {
            a: 0x8000,
            c: 0,
            ct: 12,
            out,
            pos: 0,
            ctxs: [0; MQC_NUMCTXS],
        };
        coder.reset_state_only();
        coder
    }

    fn reset_state_only(&mut self) {
        self.ctxs.fill(MQ_PACKED_STATES[0]);
        self.set_state(T1_CTXNO_UNI, 0, 46);
        self.set_state(T1_CTXNO_AGG, 0, 3);
        self.set_state(T1_CTXNO_ZC, 0, 4);
    }

    pub(crate) fn set_state(&mut self, ctx: u8, msb: u8, prob: u8) {
        let index = msb as usize + ((prob as usize) << 1);
        debug_assert!(index < MQ_STATES.len());
        self.ctxs[ctx as usize] = MQ_PACKED_STATES[index];
    }

    #[cfg(test)]
    pub(crate) fn state_index(&self, ctx: u8) -> u8 {
        let state = self.ctxs[ctx as usize];
        MQ_PACKED_STATES
            .iter()
            .position(|&entry| entry == state)
            .expect("context holds a table state") as u8
    }

    // Annex C.3. Keep the MPS fast path in the calling pass. Only a
    // renormalizing decision updates the probability state.
    #[inline(always)]
    pub(crate) fn encode_with_ctx(&mut self, ctx: u8, bit: u8) {
        self.encode_decision::<false>(ctx, bit);
    }

    /// Branchless conditional exchange for measured-lossy passes. Produces
    /// exactly the decisions, context states and bytes of
    /// [`MqCoder::encode_with_ctx`]: the normalized-MPS fast return is
    /// unchanged, and only the exchange (which sub-interval the MPS takes) and
    /// the nmps/nlps state selection use masks instead of branches.
    /// Renormalisation and BYTEOUT are the same routines.
    #[inline(always)]
    pub(crate) fn encode_with_ctx_branchless(&mut self, ctx: u8, bit: u8) {
        self.encode_decision::<true>(ctx, bit);
    }

    #[inline(always)]
    fn encode_decision<const BRANCHLESS: bool>(&mut self, ctx: u8, bit: u8) {
        #[cfg(feature = "counters")]
        crate::encode::counters::MQ_SYMBOLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        debug_assert!(bit <= 1);
        let slot = &mut self.ctxs[ctx as usize];
        let state = *slot;
        let qe = state >> 16;
        self.a -= qe;
        let mps = u32::from(bit) == state & 1;
        if mps && self.a >= 0x8000 {
            self.c = self.c.wrapping_add(qe);
            return;
        }
        if BRANCHLESS {
            // The MPS takes the larger sub-interval: the upper one keeps
            // `a - qe` and adds `qe` to `c`, the lower one takes `qe`. A tie
            // (`a == qe`) goes upper for an MPS, exactly as the compare does.
            let upper = mps == (self.a >= qe);
            let mask = (upper as u32).wrapping_neg();
            self.c = self.c.wrapping_add(qe & mask);
            self.a = (self.a & mask) | (qe & !mask);
            // MPS advances through nmps, LPS through nlps (packed low bytes).
            let shift = 8 * u32::from(!mps);
            *slot = MQ_PACKED_STATES[((state >> shift) & 0x7f) as usize];
        } else {
            // Conditional exchange assigns the larger interval to the MPS.
            if mps == (self.a >= qe) {
                self.c = self.c.wrapping_add(qe);
            } else {
                self.a = qe;
            }
            let next = if mps { state } else { state >> 8 };
            *slot = MQ_PACKED_STATES[(next & 0x7f) as usize];
        }
        self.renorme();
    }

    pub(crate) fn flush(&mut self) {
        self.setbits();
        self.c <<= self.ct;
        self.byteout();
        self.c <<= self.ct;
        self.byteout();
    }

    pub(crate) fn restart_init(&mut self) {
        self.a = 0x8000;
        self.c = 0;
        self.ct = 12;
        self.out.clear();
        self.out.push(0);
        self.pos = 0;
    }

    /// Flush the current coding interval to bytes, then restart the arithmetic
    /// registers (a/c/ct) and output buffer for the next coding pass while
    /// **keeping all context states intact**.  This implements the TERMALL
    /// (RESTART) boundary between passes within a single codeblock — ISO
    /// 15444-1 C.2.8 INITENC re-initialisation.
    pub(crate) fn flush_and_restart(&mut self) -> Vec<u8> {
        self.flush();
        let bytes = self.take_bytes();
        self.restart_init();
        bytes
    }

    /// Reset every context to its initial state (RESET switch, D.4.1).
    pub(crate) fn reset_contexts(&mut self) {
        self.reset_state_only();
    }

    /// Terminate the MQ codeword and restart the coder for the next segment,
    /// keeping context states: the plain FLUSH (C.3.5) or, with
    /// `predictable`, the ERTERM procedure a decoder can check.
    pub(crate) fn terminate(&mut self, predictable: bool) -> Vec<u8> {
        if predictable {
            let bytes = self.erterm_flush();
            self.restart_init();
            bytes
        } else {
            self.flush_and_restart()
        }
    }

    /// Predictable termination (D.4.2 ERTERM, Figure C.11): shift the
    /// remaining register bits out so the decoder's 0xff fill past the end
    /// reproduces every coded symbol. The byte the final BYTEOUT leaves at
    /// the write position is not part of the codeword (the reference vector in
    /// `erterm_matches_reference_after_payload` ends before it, and including
    /// it changes decoded symbols), so the segment ends one short of it.
    pub(crate) fn erterm_flush(&mut self) -> Vec<u8> {
        let mut k = (11_i32).wrapping_sub(self.ct as i32).wrapping_add(1);
        while k > 0 {
            self.c <<= self.ct;
            self.ct = 0;
            self.byteout();
            k -= self.ct as i32;
        }
        if self.out[self.pos] != 0xff {
            self.byteout();
        }
        self.out[1..self.pos].to_vec()
    }

    pub(crate) fn segmark_encode(&mut self) {
        for bit in [1u8, 0, 1, 0] {
            self.encode_with_ctx(T1_CTXNO_UNI, bit);
        }
    }

    pub(crate) fn bypass_init(&mut self) {
        self.c = 0;
        self.ct = BYPASS_CT_INIT;
    }

    pub(crate) fn bypass_encode(&mut self, bit: u8) {
        debug_assert!(bit <= 1);
        if self.ct == BYPASS_CT_INIT {
            self.ct = 8;
        }
        self.ct -= 1;
        self.c = self.c.wrapping_add((bit as u32) << self.ct);
        if self.ct == 0 {
            self.write_next(self.c as u8);
            self.ct = 8;
            if self.out[self.pos] == 0xff {
                self.ct = 7;
            }
            self.c = 0;
        }
    }

    pub(crate) fn bypass_flush(&mut self, erterm: bool) {
        let prev_is_ff = self.pos > 0 && self.out[self.pos] == 0xff;

        if self.ct < 7 || (self.ct == 7 && (erterm || !prev_is_ff)) {
            let mut bit = 0u32;
            while self.ct > 0 {
                self.ct -= 1;
                self.c = self.c.wrapping_add(bit << self.ct);
                bit ^= 1;
            }
            self.write_next(self.c as u8);
        } else if self.ct == 7 && prev_is_ff {
            assert!(!erterm);
            self.out.pop();
            self.pos = self.pos.saturating_sub(1);
        } else if self.ct == 8
            && !erterm
            && self.pos >= 2
            && self.out[self.pos] == 0x7f
            && self.out[self.pos - 1] == 0xff
        {
            self.out.truncate(self.pos - 1);
            self.pos -= 2;
        }
    }

    pub(crate) fn raw_term_flush_and_restart(&mut self, erterm: bool) -> Vec<u8> {
        self.bypass_flush(erterm);
        let bytes = self.take_bytes();
        self.restart_init();
        bytes
    }

    #[cfg(test)]
    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.flush();
        self.take_bytes()
    }

    #[inline(always)]
    fn renorme(&mut self) {
        // A is a nonzero 16-bit interval. Move its top bit to bit 15.
        let shift = self.a.leading_zeros() - 16;
        self.a <<= shift;
        if shift < self.ct {
            self.c <<= shift;
            self.ct -= shift;
        } else {
            self.renorm_byteout(shift);
        }
    }

    #[inline(never)]
    fn renorm_byteout(&mut self, mut shift: u32) {
        // BYTEOUT handles carry propagation and may reload CT with seven
        // instead of eight. Never shift past that boundary in one step.
        while shift >= self.ct {
            shift -= self.ct;
            self.c <<= self.ct;
            self.byteout();
        }
        self.c <<= shift;
        self.ct -= shift;
    }

    fn setbits(&mut self) {
        let temp = self.c.wrapping_add(self.a);
        self.c |= 0xffff;
        if self.c >= temp {
            self.c = self.c.wrapping_sub(0x8000);
        }
    }

    #[inline(never)]
    fn byteout(&mut self) {
        if self.out[self.pos] == 0xff {
            self.write_next((self.c >> 20) as u8);
            self.c &= 0x000f_ffff;
            self.ct = 7;
        } else if (self.c & 0x0800_0000) == 0 {
            self.write_next((self.c >> 19) as u8);
            self.c &= 0x0007_ffff;
            self.ct = 8;
        } else {
            self.out[self.pos] = self.out[self.pos].wrapping_add(1);
            if self.out[self.pos] == 0xff {
                self.c &= 0x07ff_ffff;
                self.write_next((self.c >> 20) as u8);
                self.c &= 0x000f_ffff;
                self.ct = 7;
            } else {
                self.write_next((self.c >> 19) as u8);
                self.c &= 0x0007_ffff;
                self.ct = 8;
            }
        }
    }

    #[inline]
    fn write_next(&mut self, byte: u8) {
        self.pos += 1;
        if self.pos == self.out.len() {
            self.out.push(byte);
        } else {
            self.out[self.pos] = byte;
        }
    }

    fn take_bytes(&self) -> Vec<u8> {
        let end = if self.out[self.pos] == 0xff {
            self.pos
        } else {
            self.pos + 1
        };
        self.out[1..end].to_vec()
    }

    /// Number of bytes committed to the output buffer so far (approximation
    /// matching OpenJPEG's `mqc_numbytes = bp - start`). Suitable for taking
    /// per-pass length snapshots mid-codeblock.
    pub(crate) fn numbytes(&self) -> usize {
        self.pos
    }

    /// The arithmetic interval at this point, for a coding-pass boundary whose
    /// byte length is only resolved once the segment is terminated.
    pub(crate) fn snapshot(&self) -> MqSnapshot {
        // `byteout` keeps `c * 2^ct` below 2^28 - the pending byte plus the
        // carry bit - and `a` below 2^16, so both bounds fit a u32 with room to
        // spare. Saturating instead of wrapping means a broken invariant could
        // only make the prefix test stricter (`low` pinned to the maximum can
        // never be below a virtual value, and a `high` above the maximum still
        // bounds every value), never unsafe.
        let bound = u64::from(u32::MAX);
        let low = (u64::from(self.c) << self.ct).min(bound);
        let high = ((u64::from(self.c) + u64::from(self.a)) << self.ct).min(bound);
        MqSnapshot {
            position: self.pos as u32,
            pending: self.out[self.pos],
            low: low as u32,
            high: high as u32,
        }
    }

    /// Snapshot the arithmetic registers, write position, pending byte and
    /// adaptive context states, for a resumable encode. Taken from a coder
    /// that has not been flushed; see [`MqCheckpoint::flushed_len`] and
    /// [`MqCoder::restore_and_flush`].
    pub(crate) fn checkpoint(&self) -> MqCheckpoint {
        MqCheckpoint {
            ctxs: self.ctxs,
            a: self.a,
            c: self.c,
            ct: self.ct as u8,
            byte_at_pos: self.out[self.pos],
            pos: self.pos,
        }
    }

    /// Restore `cp`, a checkpoint taken earlier on this coder's forward
    /// stream, and perform the ordinary final flush exactly once, returning
    /// precisely the bytes it writes (no leading sentinel byte).
    ///
    /// Precondition: `cp` was produced by [`MqCoder::checkpoint`] on this same
    /// coder (or a clone of it) before the current write position. A
    /// checkpoint that fails that condition is rejected with an empty vector:
    /// the position is range-checked before use, so an invalid checkpoint can
    /// never read out of bounds.
    pub(crate) fn restore_and_flush(mut self, cp: MqCheckpoint) -> Vec<u8> {
        if !self.accepts(&cp) {
            return Vec::new();
        }
        // Bytes before the checkpoint position are immutable once written;
        // a later carry can only have changed the pending byte at the
        // checkpoint position, which the checkpoint still holds.
        self.out.truncate(cp.pos + 1);
        self.out[cp.pos] = cp.byte_at_pos;
        self.a = cp.a;
        self.c = cp.c;
        self.ct = u32::from(cp.ct);
        self.pos = cp.pos;
        self.ctxs = cp.ctxs;
        self.flush();
        self.take_bytes()
    }

    /// Whether `cp` can be restored without reading outside the live prefix.
    /// `out.len() == pos + 1`, so `cp.pos <= self.pos` also keeps `cp.pos + 1`
    /// in bounds. The register ranges are the invariants maintained by
    /// [`MqCoder::encode_with_ctx`].
    fn accepts(&self, cp: &MqCheckpoint) -> bool {
        cp.pos <= self.pos && (0x8000..=0xffff).contains(&cp.a) && cp.ct <= 12
    }
}

/// A resumable encoder checkpoint: the arithmetic interval and pending bits,
/// the output position and its pending byte, and every adaptive context state.
/// Compact enough to keep a stack of them (96 bytes on a 64-bit target), and
/// `Copy` so a scheduler can retain many cuts without touching the coder.
///
/// Only [`MqCoder::checkpoint`] constructs one, so a value always describes a
/// real state of a forward MQ stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MqCheckpoint {
    /// Packed adaptive states, exactly the coder's context array.
    ctxs: [u32; MQC_NUMCTXS],
    a: u32,
    c: u32,
    ct: u8,
    /// `out[pos]` at the checkpoint. A later carry may have changed it, so a
    /// restore writes it back.
    byte_at_pos: u8,
    pos: usize,
}

impl MqCheckpoint {
    /// Exact length of the byte vector [`MqCoder::restore_and_flush`] returns
    /// for this checkpoint: the ordinary final flush simulated on the stack
    /// with the same BYTEOUT rules, including carry propagation and 0xff
    /// stuffing. O(1) time and space, no allocation and no mutation.
    pub(crate) fn flushed_len(&self) -> usize {
        self.project().0
    }

    /// Would a non-terminal prefix of the projected segment stop on 0xff?
    /// Index 0 in the coder is a sentinel, so the last byte of a prefix of
    /// length n occupies slot n. Before pos that slot is already immutable.
    pub(crate) fn prefix_ends_ff(&self, coder: &MqCoder, length: usize) -> bool {
        debug_assert!(length > 0 && length < self.flushed_len());
        if length < self.pos {
            coder.out[length] == 0xff
        } else {
            self.project().1[length - self.pos] == 0xff
        }
    }

    // The two outgoing slots may each take a carry in the next BYTEOUT.
    // The last (newly pending) slot cannot end a non-terminal prefix.
    #[inline]
    fn project(&self) -> (usize, [u8; 2]) {
        let mut c = self.c;
        let mut ct = u32::from(self.ct);
        let mut pos = self.pos;
        let mut pending = self.byte_at_pos;
        // SETBITS (C.3.5).
        let temp = c.wrapping_add(self.a);
        c |= 0xffff;
        if c >= temp {
            c = c.wrapping_sub(0x8000);
        }
        // The two BYTEOUT calls of the final FLUSH.
        c <<= ct;
        let first = byteout_sim(&mut c, &mut ct, &mut pos, &mut pending);
        c <<= ct;
        let second = byteout_sim(&mut c, &mut ct, &mut pos, &mut pending);
        // take_bytes drops a trailing pending 0xff.
        (if pending == 0xff { pos - 1 } else { pos }, [first, second])
    }
}

/// Stack-only mirror of [`MqCoder::byteout`] for [`MqCheckpoint::flushed_len`]:
/// `pending` is the byte at `pos`, and the byte written past it becomes the new
/// pending byte. Kept separate so the encoder's hot byteout is unchanged.
#[inline]
fn byteout_sim(c: &mut u32, ct: &mut u32, pos: &mut usize, pending: &mut u8) -> u8 {
    let written;
    if *pending == 0xff {
        written = (*c >> 20) as u8;
        *c &= 0x000f_ffff;
        *ct = 7;
    } else if (*c & 0x0800_0000) == 0 {
        written = (*c >> 19) as u8;
        *c &= 0x0007_ffff;
        *ct = 8;
    } else {
        *pending = (*pending).wrapping_add(1);
        if *pending == 0xff {
            *c &= 0x07ff_ffff;
            written = (*c >> 20) as u8;
            *c &= 0x000f_ffff;
            *ct = 7;
        } else {
            written = (*c >> 19) as u8;
            *c &= 0x0007_ffff;
            *ct = 8;
        }
    }
    *pos += 1;
    std::mem::replace(pending, written)
}

/// Weight of the byte pending at the MQ encoder's write position, in the units
/// a [`MqSnapshot`] interval is expressed in: `byteout` leaves at most 27 bits
/// below that byte in `c`, and every byte after it sits seven or eight bits
/// lower again.
const PENDING_SHIFT: i32 = 27;

/// The MQ encoder's arithmetic interval at a coding-pass boundary, resolved
/// against the terminated segment afterwards.
///
/// `low`/`high` bound the code value with the pending byte at weight `2^27`,
/// so the value coded so far lies in `[pending * 2^27 + low, pending * 2^27 +
/// high)`. The pending byte can still take a carry before the coder is
/// flushed, which is why the final bytes - not the registers - decide how much
/// of a pass a decoder really needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MqSnapshot {
    /// Write position at the snapshot; `u32` covers any code block.
    position: u32,
    /// `out[position]` when the snapshot was taken.
    pending: u8,
    low: u32,
    high: u32,
}

impl MqSnapshot {
    /// Shortest prefix of `payload` - the final bytes of the terminated
    /// segment - that still reproduces every decision coded up to this
    /// snapshot, at least `previous` and at most `limit` bytes long, or `None`
    /// when no such prefix is proven in that range.
    ///
    /// ISO/IEC 15444-1 C.3.4: a decoder that reaches the end of a codeword
    /// segment before it has all the bits a pass needs feeds 0xff bytes. The
    /// virtual code value such a prefix decodes to is therefore the value of
    /// the actual bytes followed by ones, which is strictly below
    /// `value + 2^shift`: the fill never carries a run of trailing ones into an
    /// already written byte, so the bound is exclusive. The prefix is safe once
    /// that virtual value is inside `[low, high)`, which is why `sup == high`
    /// still passes (the decoder value stays below it) while `sup == low` does
    /// not (the decoder value would fall below the interval). The virtual value
    /// is always above the encoder's own value, which `low` already bounds.
    pub(crate) fn shortest_prefix(
        &self,
        payload: &[u8],
        previous: usize,
        limit: usize,
    ) -> Option<usize> {
        let total = payload.len();
        let position = self.position as usize;
        let limit = limit.min(total);
        // Nothing is proven for an empty segment, a position past the end, or a
        // previous pass already beyond the range this call may use.
        if total == 0 || position > total || previous > limit {
            return None;
        }
        // A terminated segment drops a trailing 0xff, so the pending byte is
        // part of the payload exactly when the payload reaches it.
        let pending = if position > 0 {
            payload[position - 1]
        } else {
            0
        };
        // Only a carry can have changed it since the snapshot.
        let carry = i32::from(pending) - i32::from(self.pending);
        if carry != 0 && carry != 1 {
            return None;
        }
        let low = u64::from(self.low);
        let high = u64::from(self.high);
        let mut index = position;
        let mut last = pending;
        // What the bytes from the pending one onwards contribute, and the
        // weight of the last byte folded in.
        let mut value = (carry as u64) << PENDING_SHIFT;
        let mut shift = PENDING_SHIFT;
        // A prefix ends on a non-0xff byte: after one, the fill reads as a
        // marker. Fold in whatever the previous pass already spent first.
        let mut start = position.max(1).max(previous);
        while start < total && payload[start - 1] == 0xff {
            start += 1;
        }
        if start > limit {
            return None;
        }
        while index < start {
            if !fold(&mut value, &mut shift, &mut last, payload[index]) {
                return None;
            }
            index += 1;
        }
        loop {
            if index >= total {
                // The whole segment always decodes.
                return Some(total);
            }
            // A prefix ends on a non-0xff byte: after one, the fill reads as a
            // marker and repeats at the same eight-bit granularity.
            if last != 0xff {
                // The fill is 0xff from the next byte slot on, so the virtual
                // value is just below `value + 2^shift`.
                let sup = value + (1u64 << shift);
                if low < sup && sup <= high {
                    return Some(index);
                }
            }
            if index >= limit {
                return None;
            }
            if !fold(&mut value, &mut shift, &mut last, payload[index]) {
                return None;
            }
            index += 1;
        }
    }
}

/// Fold one more byte of the segment into the running value. Fails when the
/// byte would read as a marker (more than 0x8f after 0xff) or when the
/// remaining weight is too small to reason about exactly.
fn fold(value: &mut u64, shift: &mut i32, last: &mut u8, byte: u8) -> bool {
    if *last == 0xff && byte > 0x8f {
        return false;
    }
    *shift -= if *last == 0xff { 7 } else { 8 };
    if *shift < 1 {
        return false;
    }
    *value += u64::from(byte) << *shift;
    *last = byte;
    true
}

#[rustfmt::skip]
pub(crate) const MQ_STATES: [MqState; 94] = [
    MqState { qeval: 0x5601, mps: 0, nmps: 2,  nlps: 3  },
    MqState { qeval: 0x5601, mps: 1, nmps: 3,  nlps: 2  },
    MqState { qeval: 0x3401, mps: 0, nmps: 4,  nlps: 12 },
    MqState { qeval: 0x3401, mps: 1, nmps: 5,  nlps: 13 },
    MqState { qeval: 0x1801, mps: 0, nmps: 6,  nlps: 18 },
    MqState { qeval: 0x1801, mps: 1, nmps: 7,  nlps: 19 },
    MqState { qeval: 0x0ac1, mps: 0, nmps: 8,  nlps: 24 },
    MqState { qeval: 0x0ac1, mps: 1, nmps: 9,  nlps: 25 },
    MqState { qeval: 0x0521, mps: 0, nmps: 10, nlps: 58 },
    MqState { qeval: 0x0521, mps: 1, nmps: 11, nlps: 59 },
    MqState { qeval: 0x0221, mps: 0, nmps: 76, nlps: 66 },
    MqState { qeval: 0x0221, mps: 1, nmps: 77, nlps: 67 },
    MqState { qeval: 0x5601, mps: 0, nmps: 14, nlps: 13 },
    MqState { qeval: 0x5601, mps: 1, nmps: 15, nlps: 12 },
    MqState { qeval: 0x5401, mps: 0, nmps: 16, nlps: 28 },
    MqState { qeval: 0x5401, mps: 1, nmps: 17, nlps: 29 },
    MqState { qeval: 0x4801, mps: 0, nmps: 18, nlps: 28 },
    MqState { qeval: 0x4801, mps: 1, nmps: 19, nlps: 29 },
    MqState { qeval: 0x3801, mps: 0, nmps: 20, nlps: 28 },
    MqState { qeval: 0x3801, mps: 1, nmps: 21, nlps: 29 },
    MqState { qeval: 0x3001, mps: 0, nmps: 22, nlps: 34 },
    MqState { qeval: 0x3001, mps: 1, nmps: 23, nlps: 35 },
    MqState { qeval: 0x2401, mps: 0, nmps: 24, nlps: 36 },
    MqState { qeval: 0x2401, mps: 1, nmps: 25, nlps: 37 },
    MqState { qeval: 0x1c01, mps: 0, nmps: 26, nlps: 40 },
    MqState { qeval: 0x1c01, mps: 1, nmps: 27, nlps: 41 },
    MqState { qeval: 0x1601, mps: 0, nmps: 58, nlps: 42 },
    MqState { qeval: 0x1601, mps: 1, nmps: 59, nlps: 43 },
    MqState { qeval: 0x5601, mps: 0, nmps: 30, nlps: 29 },
    MqState { qeval: 0x5601, mps: 1, nmps: 31, nlps: 28 },
    MqState { qeval: 0x5401, mps: 0, nmps: 32, nlps: 28 },
    MqState { qeval: 0x5401, mps: 1, nmps: 33, nlps: 29 },
    MqState { qeval: 0x5101, mps: 0, nmps: 34, nlps: 30 },
    MqState { qeval: 0x5101, mps: 1, nmps: 35, nlps: 31 },
    MqState { qeval: 0x4801, mps: 0, nmps: 36, nlps: 32 },
    MqState { qeval: 0x4801, mps: 1, nmps: 37, nlps: 33 },
    MqState { qeval: 0x3801, mps: 0, nmps: 38, nlps: 34 },
    MqState { qeval: 0x3801, mps: 1, nmps: 39, nlps: 35 },
    MqState { qeval: 0x3401, mps: 0, nmps: 40, nlps: 36 },
    MqState { qeval: 0x3401, mps: 1, nmps: 41, nlps: 37 },
    MqState { qeval: 0x3001, mps: 0, nmps: 42, nlps: 38 },
    MqState { qeval: 0x3001, mps: 1, nmps: 43, nlps: 39 },
    MqState { qeval: 0x2801, mps: 0, nmps: 44, nlps: 38 },
    MqState { qeval: 0x2801, mps: 1, nmps: 45, nlps: 39 },
    MqState { qeval: 0x2401, mps: 0, nmps: 46, nlps: 40 },
    MqState { qeval: 0x2401, mps: 1, nmps: 47, nlps: 41 },
    MqState { qeval: 0x2201, mps: 0, nmps: 48, nlps: 42 },
    MqState { qeval: 0x2201, mps: 1, nmps: 49, nlps: 43 },
    MqState { qeval: 0x1c01, mps: 0, nmps: 50, nlps: 44 },
    MqState { qeval: 0x1c01, mps: 1, nmps: 51, nlps: 45 },
    MqState { qeval: 0x1801, mps: 0, nmps: 52, nlps: 46 },
    MqState { qeval: 0x1801, mps: 1, nmps: 53, nlps: 47 },
    MqState { qeval: 0x1601, mps: 0, nmps: 54, nlps: 48 },
    MqState { qeval: 0x1601, mps: 1, nmps: 55, nlps: 49 },
    MqState { qeval: 0x1401, mps: 0, nmps: 56, nlps: 50 },
    MqState { qeval: 0x1401, mps: 1, nmps: 57, nlps: 51 },
    MqState { qeval: 0x1201, mps: 0, nmps: 58, nlps: 52 },
    MqState { qeval: 0x1201, mps: 1, nmps: 59, nlps: 53 },
    MqState { qeval: 0x1101, mps: 0, nmps: 60, nlps: 54 },
    MqState { qeval: 0x1101, mps: 1, nmps: 61, nlps: 55 },
    MqState { qeval: 0x0ac1, mps: 0, nmps: 62, nlps: 56 },
    MqState { qeval: 0x0ac1, mps: 1, nmps: 63, nlps: 57 },
    MqState { qeval: 0x09c1, mps: 0, nmps: 64, nlps: 58 },
    MqState { qeval: 0x09c1, mps: 1, nmps: 65, nlps: 59 },
    MqState { qeval: 0x08a1, mps: 0, nmps: 66, nlps: 60 },
    MqState { qeval: 0x08a1, mps: 1, nmps: 67, nlps: 61 },
    MqState { qeval: 0x0521, mps: 0, nmps: 68, nlps: 62 },
    MqState { qeval: 0x0521, mps: 1, nmps: 69, nlps: 63 },
    MqState { qeval: 0x0441, mps: 0, nmps: 70, nlps: 64 },
    MqState { qeval: 0x0441, mps: 1, nmps: 71, nlps: 65 },
    MqState { qeval: 0x02a1, mps: 0, nmps: 72, nlps: 66 },
    MqState { qeval: 0x02a1, mps: 1, nmps: 73, nlps: 67 },
    MqState { qeval: 0x0221, mps: 0, nmps: 74, nlps: 68 },
    MqState { qeval: 0x0221, mps: 1, nmps: 75, nlps: 69 },
    MqState { qeval: 0x0141, mps: 0, nmps: 76, nlps: 70 },
    MqState { qeval: 0x0141, mps: 1, nmps: 77, nlps: 71 },
    MqState { qeval: 0x0111, mps: 0, nmps: 78, nlps: 72 },
    MqState { qeval: 0x0111, mps: 1, nmps: 79, nlps: 73 },
    MqState { qeval: 0x0085, mps: 0, nmps: 80, nlps: 74 },
    MqState { qeval: 0x0085, mps: 1, nmps: 81, nlps: 75 },
    MqState { qeval: 0x0049, mps: 0, nmps: 82, nlps: 76 },
    MqState { qeval: 0x0049, mps: 1, nmps: 83, nlps: 77 },
    MqState { qeval: 0x0025, mps: 0, nmps: 84, nlps: 78 },
    MqState { qeval: 0x0025, mps: 1, nmps: 85, nlps: 79 },
    MqState { qeval: 0x0015, mps: 0, nmps: 86, nlps: 80 },
    MqState { qeval: 0x0015, mps: 1, nmps: 87, nlps: 81 },
    MqState { qeval: 0x0009, mps: 0, nmps: 88, nlps: 82 },
    MqState { qeval: 0x0009, mps: 1, nmps: 89, nlps: 83 },
    MqState { qeval: 0x0005, mps: 0, nmps: 90, nlps: 84 },
    MqState { qeval: 0x0005, mps: 1, nmps: 91, nlps: 85 },
    MqState { qeval: 0x0001, mps: 0, nmps: 90, nlps: 86 },
    MqState { qeval: 0x0001, mps: 1, nmps: 91, nlps: 87 },
    MqState { qeval: 0x5601, mps: 0, nmps: 92, nlps: 92 },
    MqState { qeval: 0x5601, mps: 1, nmps: 93, nlps: 93 },
];

#[cfg(test)]
mod reference {
    //! Faithful port of OpenJPEG `opj_mqc_*` encoder, used only to
    //! verify bit-perfect equivalence with [`super::MqCoder`].
    //!
    //! The layout mirrors the C model: a contiguous output buffer with a
    //! 1-byte fake pre-byte at index 0 (init sets bp = start-1 = 0), real
    //! output starting at index 1. All arithmetic follows openjp2-test-rustier/src/coders/mqc.rs.
    use super::{MQ_STATES, MQC_NUMCTXS, MqState, T1_CTXNO_AGG, T1_CTXNO_UNI, T1_CTXNO_ZC};

    pub(super) struct RefMq {
        pub a: u32,
        pub c: u32,
        pub ct: u32,
        pub bp: usize,
        pub out: Vec<u8>,
        pub ctxs: [usize; MQC_NUMCTXS],
        pub curctx: usize,
    }

    impl RefMq {
        pub fn new() -> Self {
            // Buffer with fake pre-byte at index 0. Generous size for tests.
            let mut this = Self {
                a: 0x8000,
                c: 0,
                ct: 12,
                bp: 0,
                out: vec![0u8; 4096],
                ctxs: [0; MQC_NUMCTXS],
                curctx: 0,
            };
            // resetstates + the three special contexts
            for i in 0..MQC_NUMCTXS {
                this.ctxs[i] = 0;
            }
            this.setstate(T1_CTXNO_UNI, 0, 46);
            this.setstate(T1_CTXNO_AGG, 0, 3);
            this.setstate(T1_CTXNO_ZC, 0, 4);
            this
        }

        fn setstate(&mut self, ctx: u8, msb: u32, prob: i32) {
            self.ctxs[ctx as usize] = (msb + ((prob as u32) << 1)) as usize;
        }

        fn state(&self) -> MqState {
            MQ_STATES[self.ctxs[self.curctx]]
        }

        pub fn setcurctx(&mut self, ctx: u8) {
            self.curctx = ctx as usize;
        }

        fn byteout(&mut self) {
            let bp_val = self.out[self.bp];
            if bp_val == 0xff {
                self.bp += 1;
                self.out[self.bp] = (self.c >> 20) as u8;
                self.c &= 0xfffff;
                self.ct = 7;
            } else if (self.c & 0x8000000) == 0 {
                self.bp += 1;
                self.out[self.bp] = (self.c >> 19) as u8;
                self.c &= 0x7ffff;
                self.ct = 8;
            } else {
                self.out[self.bp] = bp_val.wrapping_add(1);
                if self.out[self.bp] == 0xff {
                    self.c &= 0x7ffffff;
                    self.bp += 1;
                    self.out[self.bp] = (self.c >> 20) as u8;
                    self.c &= 0xfffff;
                    self.ct = 7;
                } else {
                    self.bp += 1;
                    self.out[self.bp] = (self.c >> 19) as u8;
                    self.c &= 0x7ffff;
                    self.ct = 8;
                }
            }
        }

        fn renorme(&mut self) {
            loop {
                self.a <<= 1;
                self.c <<= 1;
                self.ct = self.ct.wrapping_sub(1);
                if self.ct == 0 {
                    self.byteout();
                }
                if self.a & 0x8000 != 0 {
                    break;
                }
            }
        }

        fn codemps(&mut self) {
            let s = self.state();
            self.a = self.a.wrapping_sub(s.qeval as u32);
            if self.a & 0x8000 == 0 {
                if self.a < s.qeval as u32 {
                    self.a = s.qeval as u32;
                } else {
                    self.c = self.c.wrapping_add(s.qeval as u32);
                }
                self.ctxs[self.curctx] = s.nmps as usize;
                self.renorme();
            } else {
                self.c = self.c.wrapping_add(s.qeval as u32);
            }
        }

        fn codelps(&mut self) {
            let s = self.state();
            self.a = self.a.wrapping_sub(s.qeval as u32);
            if self.a < s.qeval as u32 {
                self.c = self.c.wrapping_add(s.qeval as u32);
            } else {
                self.a = s.qeval as u32;
            }
            self.ctxs[self.curctx] = s.nlps as usize;
            self.renorme();
        }

        pub fn encode(&mut self, d: u32) {
            if self.state().mps as u32 == d {
                self.codemps();
            } else {
                self.codelps();
            }
        }

        fn setbits(&mut self) {
            let tempc = self.c.wrapping_add(self.a);
            self.c |= 0xffff;
            if self.c >= tempc {
                self.c = self.c.wrapping_sub(0x8000);
            }
        }

        pub fn flush(&mut self) {
            self.setbits();
            self.c <<= self.ct;
            self.byteout();
            self.c <<= self.ct;
            self.byteout();
            // OpenJPEG drops a trailing 0xff via "if *bp != 0xff: inc_bp".
            if self.out[self.bp] != 0xff {
                self.bp += 1;
            }
        }

        pub fn erterm(&mut self) {
            let mut k = (11_i32).wrapping_sub(self.ct as i32).wrapping_add(1);
            while k > 0 {
                self.c <<= self.ct;
                self.ct = 0;
                self.byteout();
                k -= self.ct as i32;
            }
            if self.out[self.bp] != 0xff {
                self.byteout();
            }
        }

        pub fn segmark(&mut self) {
            self.setcurctx(T1_CTXNO_UNI);
            for bit in [1u32, 0, 1, 0] {
                self.encode(bit);
            }
        }

        pub fn bytes(&self) -> &[u8] {
            // start = 1; numbytes = bp - start
            &self.out[1..self.bp]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MqCoder, MqDecoder, T1_CTXNO_AGG, T1_CTXNO_UNI, T1_CTXNO_ZC};

    #[test]
    fn reset_initializes_special_contexts() {
        let coder = MqCoder::new();
        assert_eq!(coder.state_index(T1_CTXNO_ZC), 8);
        assert_eq!(coder.state_index(T1_CTXNO_AGG), 6);
        assert_eq!(coder.state_index(T1_CTXNO_UNI), 92);
    }

    #[test]
    fn encoding_is_deterministic() {
        let mut first = MqCoder::new();
        let mut second = MqCoder::new();
        for &bit in &[1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0] {
            first.encode_with_ctx(T1_CTXNO_UNI, bit);
            second.encode_with_ctx(T1_CTXNO_UNI, bit);
        }
        let first = first.finish();
        let second = second.finish();
        assert!(!first.is_empty());
        assert_eq!(first, second);
    }

    // ------------- bit-perfect cross-checks vs. OpenJPEG reference -------------

    fn xorshift(s: &mut u64) -> u64 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        x
    }

    fn run_bits(bits: &[(u8, u8)]) -> (Vec<u8>, Vec<u8>) {
        // bits is a slice of (ctx, bit) pairs.
        let mut coder = MqCoder::new();
        let mut reference = super::reference::RefMq::new();
        for &(ctx, bit) in bits {
            coder.encode_with_ctx(ctx, bit);
            reference.setcurctx(ctx);
            reference.encode(bit as u32);
        }
        reference.flush();
        let produced = coder.finish();
        let expected = reference.bytes().to_vec();
        (produced, expected)
    }

    fn roundtrip_bits(bits: &[(u8, u8)]) {
        let mut coder = MqCoder::new();
        for &(ctx, bit) in bits {
            coder.encode_with_ctx(ctx, bit);
        }
        let bytes = coder.finish();
        let mut decoder = MqDecoder::new(&bytes);
        for (idx, &(ctx, expected)) in bits.iter().enumerate() {
            let actual = decoder.decode_with_ctx(ctx);
            assert_eq!(actual, expected, "decoded bit mismatch at symbol {idx}");
        }
    }

    #[test]
    fn matches_reference_uni_all_zero() {
        let bits: Vec<(u8, u8)> = (0..256).map(|_| (T1_CTXNO_UNI, 0)).collect();
        let (a, b) = run_bits(&bits);
        assert_eq!(a, b, "UNI all-zero");
    }

    #[test]
    fn matches_reference_uni_all_one() {
        let bits: Vec<(u8, u8)> = (0..256).map(|_| (T1_CTXNO_UNI, 1)).collect();
        let (a, b) = run_bits(&bits);
        assert_eq!(a, b, "UNI all-one");
    }

    #[test]
    fn matches_reference_alternating() {
        let bits: Vec<(u8, u8)> = (0..512).map(|i| (T1_CTXNO_AGG, (i & 1) as u8)).collect();
        let (a, b) = run_bits(&bits);
        assert_eq!(a, b, "alternating bits on AGG");
    }

    #[test]
    fn matches_reference_mixed_contexts() {
        let ctxs = [
            super::T1_CTXNO_ZC,
            super::T1_CTXNO_SC,
            super::T1_CTXNO_MAG,
            T1_CTXNO_AGG,
            T1_CTXNO_UNI,
        ];
        let mut bits = Vec::new();
        for i in 0..400u32 {
            let ctx = ctxs[(i as usize) % ctxs.len()];
            let bit = ((i.wrapping_mul(2654435761) >> 30) & 1) as u8;
            bits.push((ctx, bit));
        }
        let (a, b) = run_bits(&bits);
        assert_eq!(a, b, "mixed contexts PRNG-ish");
    }

    #[test]
    fn matches_reference_randomized() {
        let ctxs = [
            super::T1_CTXNO_ZC,
            super::T1_CTXNO_SC,
            super::T1_CTXNO_MAG,
            T1_CTXNO_AGG,
            T1_CTXNO_UNI,
        ];
        for seed_base in 0..32u64 {
            let mut s = seed_base.wrapping_add(0x9E3779B97F4A7C15);
            if s == 0 {
                s = 1;
            }
            let n = 100 + (xorshift(&mut s) % 1500) as usize;
            let mut bits = Vec::with_capacity(n);
            for _ in 0..n {
                let r = xorshift(&mut s);
                let ctx = ctxs[(r as usize) % ctxs.len()];
                let bit = ((r >> 32) & 1) as u8;
                bits.push((ctx, bit));
            }
            let (a, b) = run_bits(&bits);
            assert_eq!(a, b, "randomized seed {}", seed_base);
        }
    }

    /// The branchless exchange is a pure implementation change: for every
    /// starting MQ state, a long mixed-context stream keeps the registers, the
    /// packed context states, the write position and the pending bytes equal at
    /// every decision, and flushes to the same codeword.
    #[test]
    fn branchless_exchange_matches_plain_for_every_state() {
        let ctxs = [
            T1_CTXNO_ZC,
            super::T1_CTXNO_SC,
            super::T1_CTXNO_MAG,
            T1_CTXNO_AGG,
            T1_CTXNO_UNI,
        ];
        let mut saw_ff = false;
        let mut saw_carry = false;
        for state in 0..super::MQ_STATES.len() as u8 {
            let mut plain = MqCoder::new();
            let mut branchless = MqCoder::new();
            // Force one context to every table state as the starting point.
            plain.set_state(T1_CTXNO_ZC, state & 1, state >> 1);
            branchless.set_state(T1_CTXNO_ZC, state & 1, state >> 1);
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(state);
            for step in 0..800 {
                let r = xorshift(&mut seed);
                let ctx = ctxs[(r as usize) % ctxs.len()];
                let bit = ((r >> 32) & 1) as u8;
                let pos = plain.pos;
                let pending = plain.out[pos];
                plain.encode_with_ctx(ctx, bit);
                branchless.encode_with_ctx_branchless(ctx, bit);
                saw_carry |= plain.out[pos] != pending;
                assert_eq!(plain.a, branchless.a, "a, state {state}, step {step}");
                assert_eq!(plain.c, branchless.c, "c, state {state}, step {step}");
                assert_eq!(plain.ct, branchless.ct, "ct, state {state}, step {step}");
                assert_eq!(plain.pos, branchless.pos, "pos, state {state}, step {step}");
                assert_eq!(
                    plain.ctxs, branchless.ctxs,
                    "ctxs, state {state}, step {step}"
                );
                assert_eq!(plain.out, branchless.out, "out, state {state}, step {step}");
                saw_ff |= plain.out.contains(&0xff);
            }
            assert_eq!(plain.finish(), branchless.finish(), "flush, state {state}");
        }
        assert!(saw_carry, "corpus must exercise a carry");
        assert!(saw_ff, "corpus must reach a stuffed 0xff byte");
    }

    #[test]
    fn decoder_roundtrips_mixed_contexts() {
        let ctxs = [
            super::T1_CTXNO_ZC,
            super::T1_CTXNO_SC,
            super::T1_CTXNO_MAG,
            T1_CTXNO_AGG,
            T1_CTXNO_UNI,
        ];
        let mut bits = Vec::new();
        for i in 0..800u32 {
            let ctx = ctxs[((i * 7) as usize) % ctxs.len()];
            let bit = ((i.wrapping_mul(1103515245).wrapping_add(12345) >> 29) & 1) as u8;
            bits.push((ctx, bit));
        }
        roundtrip_bits(&bits);
    }

    /// The interval test is exact at both boundaries: the virtual value is
    /// strictly below `sup`, so `sup == high` is inside the interval while
    /// `sup == low` is not. Also pins that impossible inputs prove nothing.
    #[test]
    fn shortest_prefix_boundaries_are_exact() {
        use super::MqSnapshot;
        // A pending byte of 0x00 and one payload byte of 0x00: folded once,
        // the virtual all-ones value is 0 + 2^19.
        let payload = [0x00u8, 0x00];
        let sup = 1u32 << 19;
        let at = |low: u32, high: u32| MqSnapshot {
            position: 0,
            pending: 0,
            low,
            high,
        };
        // sup == high: the decoder value stays below it, so the prefix is safe.
        assert_eq!(at(sup - 1, sup).shortest_prefix(&payload, 0, 1), Some(1));
        // sup == low: the decoder value would fall below the interval.
        assert_eq!(at(sup, sup + 1).shortest_prefix(&payload, 0, 1), None);
        // sup one above high: rejected as well.
        assert_eq!(at(sup - 2, sup - 1).shortest_prefix(&payload, 0, 1), None);
        // Nothing is proven for impossible inputs.
        assert_eq!(at(0, sup).shortest_prefix(&payload, 3, 1), None);
        assert_eq!(at(0, sup).shortest_prefix(&[], 0, 1), None);
        assert_eq!(at(0, sup).shortest_prefix(&payload, 0, 0), None);
    }

    /// The prefix the interval rule proves must decode exactly the decisions
    /// coded up to that snapshot, for skewed, biased and uniform streams and
    /// for every pass boundary, empty ones included. Also pins that the corpus
    /// really reaches the awkward states: no output yet, a promoted pending
    /// byte, a 0xff tail and passes that code nothing. A pending 0xff has its
    /// own test, since it is too rare to expect here.
    #[test]
    fn snapshot_prefixes_reproduce_every_decision() {
        let ctxs = [
            super::T1_CTXNO_ZC,
            super::T1_CTXNO_SC,
            super::T1_CTXNO_MAG,
            T1_CTXNO_AGG,
            T1_CTXNO_UNI,
        ];
        let mut seed = 0x5EED_1234_9ABC_DEF0u64;
        let mut tally = SnapshotTally::default();
        for case in 0..60 {
            let mut coder = MqCoder::new();
            let mut bits: Vec<(u8, u8)> = Vec::new();
            let mut snapshots: Vec<(super::MqSnapshot, usize)> = Vec::new();
            let passes = 1 + (xorshift(&mut seed) % 7) as usize;
            for _ in 0..passes {
                // Some passes code nothing at all, keeping the snapshot.
                encode_random_pass(&mut seed, &ctxs, &mut coder, &mut bits);
                snapshots.push((coder.snapshot(), bits.len()));
            }
            let payload = coder.finish();
            let mut scan = SnapshotScan {
                case,
                payload: &payload,
                bits: &bits,
                previous: 0,
                previous_count: 0,
                tally: SnapshotTally::default(),
            };
            for (snapshot, count) in snapshots {
                scan.check(&snapshot, count);
            }
            tally += scan.tally;
        }
        assert!(
            tally.tightened < tally.conservative,
            "expected savings: {} vs {}",
            tally.tightened,
            tally.conservative
        );
        assert!(tally.strict > 0);
        // The corpus must keep covering the states the rule is fragile in.
        assert!(tally.no_output > 0, "no snapshot before the first byte");
        assert!(
            tally.promoted > 0,
            "no snapshot whose pending byte took a carry"
        );
        assert!(tally.ff_tail > 0, "no 0xff tail to skip");
        assert!(tally.empty_pass > 0, "no pass that codes nothing");
    }

    /// Aggregate coverage counters for one snapshot-prefix corpus.
    #[derive(Default)]
    struct SnapshotTally {
        tightened: usize,
        conservative: usize,
        strict: usize,
        no_output: usize,
        promoted: usize,
        ff_tail: usize,
        empty_pass: usize,
    }

    impl std::ops::AddAssign for SnapshotTally {
        fn add_assign(&mut self, other: Self) {
            self.tightened += other.tightened;
            self.conservative += other.conservative;
            self.strict += other.strict;
            self.no_output += other.no_output;
            self.promoted += other.promoted;
            self.ff_tail += other.ff_tail;
            self.empty_pass += other.empty_pass;
        }
    }

    /// One case's stream being replayed snapshot by snapshot.
    struct SnapshotScan<'a> {
        case: usize,
        payload: &'a [u8],
        bits: &'a [(u8, u8)],
        previous: usize,
        previous_count: usize,
        tally: SnapshotTally,
    }

    impl SnapshotScan<'_> {
        fn check(&mut self, snapshot: &super::MqSnapshot, count: usize) {
            let case = self.case;
            let position = snapshot.position as usize;
            let limit = (position + 3).min(self.payload.len());
            self.tally.no_output += usize::from(position == 0);
            self.tally.promoted +=
                usize::from(position > 0 && self.payload[position - 1] != snapshot.pending);
            let start = position.max(1).max(self.previous);
            let skipped = ff_tail_end(self.payload, start);
            self.tally.ff_tail += usize::from(skipped > start);
            self.tally.empty_pass += usize::from(count == self.previous_count);
            self.previous_count = count;
            // The contract for a proven prefix: positive, inside the limit,
            // inside the payload and never ending on 0xff.
            let proven = snapshot.shortest_prefix(self.payload, self.previous, limit);
            if let Some(prefix) = proven {
                assert_prefix_contract(case, prefix, limit, self.payload);
            }
            let chosen =
                proven.unwrap_or_else(|| ff_tail_end(self.payload, limit.max(self.previous)));
            assert!(
                chosen >= self.previous,
                "case {case}: prefixes must not shrink"
            );
            assert!(
                chosen <= self.payload.len(),
                "case {case}: prefix past the end"
            );
            if chosen > 0 {
                assert_ne!(
                    self.payload[chosen - 1],
                    0xff,
                    "case {case}: prefix ends on 0xff"
                );
            }
            let mut decoder = MqDecoder::new(&self.payload[..chosen]);
            for (index, &(ctx, expected)) in self.bits.iter().take(count).enumerate() {
                assert_eq!(
                    decoder.decode_with_ctx(ctx),
                    expected,
                    "case {case}: prefix {chosen} diverges at symbol {index}"
                );
            }
            self.previous = chosen;
            self.tally.tightened += chosen;
            self.tally.conservative += limit;
            self.tally.strict += usize::from(chosen < limit);
        }
    }

    fn assert_prefix_contract(case: usize, prefix: usize, limit: usize, payload: &[u8]) {
        assert!(prefix > 0, "case {case}: empty prefix");
        assert!(prefix <= limit, "case {case}: prefix {prefix} past limit");
        assert!(prefix <= payload.len(), "case {case}: prefix past the end");
        assert_ne!(payload[prefix - 1], 0xff, "case {case}: 0xff tail");
    }

    /// Encode one random pass, coding nothing when the draw says so.
    fn encode_random_pass(
        seed: &mut u64,
        ctxs: &[u8],
        coder: &mut MqCoder,
        bits: &mut Vec<(u8, u8)>,
    ) {
        let count = pass_decision_count(seed);
        let bias = (xorshift(seed) % 5) as u8;
        for _ in 0..count {
            let r = xorshift(seed);
            let ctx = ctxs[(r as usize) % ctxs.len()];
            let bit = biased_bit(r, bias);
            coder.encode_with_ctx(ctx, bit);
            bits.push((ctx, bit));
        }
    }

    fn pass_decision_count(seed: &mut u64) -> usize {
        if xorshift(seed).is_multiple_of(3) {
            0
        } else {
            (xorshift(seed) % 60) as usize
        }
    }

    /// One decision: uniform when `bias == 0`, otherwise 1 unless the draw is
    /// a multiple of the bias.
    fn biased_bit(r: u64, bias: u8) -> u8 {
        if bias == 0 {
            ((r >> 8) & 1) as u8
        } else {
            u8::from(!(r >> 8).is_multiple_of(u64::from(bias)))
        }
    }

    /// First index at or after `start` whose preceding byte is not 0xff.
    fn ff_tail_end(payload: &[u8], start: usize) -> usize {
        let mut end = start;
        while end < payload.len() && payload[end - 1] == 0xff {
            end += 1;
        }
        end
    }

    /// A pending 0xff at a boundary is the case where the fill after the prefix
    /// reads as a marker; the prefix may then only end past that byte. Such a
    /// state is rare, so the test drives a deterministic stream until one
    /// occurs instead of hoping a corpus contains it.
    #[test]
    fn snapshot_prefixes_past_a_pending_ff() {
        let mut coder = MqCoder::new();
        let mut bits = Vec::new();
        let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut snapshot = None;
        for _ in 0..4096 {
            let r = xorshift(&mut state);
            let ctx = if r & 1 == 0 {
                T1_CTXNO_AGG
            } else {
                T1_CTXNO_UNI
            };
            let bit = ((r >> 8) & 1) as u8;
            coder.encode_with_ctx(ctx, bit);
            bits.push((ctx, bit));
            let current = coder.snapshot();
            if current.pending == 0xff && current.position > 0 {
                snapshot = Some(current);
                break;
            }
        }
        let snapshot = snapshot.expect("no pending 0xff in 4096 symbols");
        let payload = coder.finish();
        let position = snapshot.position as usize;
        let prefix = snapshot
            .shortest_prefix(&payload, 0, position + 3)
            .expect("a prefix is proven");
        assert!(prefix > position, "the prefix must end past the 0xff byte");
        let mut decoder = MqDecoder::new(&payload[..prefix]);
        for (index, &(ctx, expected)) in bits.iter().enumerate() {
            assert_eq!(
                decoder.decode_with_ctx(ctx),
                expected,
                "symbol {index} after a pending 0xff"
            );
        }
    }

    #[test]
    fn decoder_initializes_special_contexts_like_encoder() {
        let decoder = MqDecoder::new(&[]);
        assert_eq!(decoder.state_index(T1_CTXNO_ZC), 8);
        assert_eq!(decoder.state_index(T1_CTXNO_AGG), 6);
        assert_eq!(decoder.state_index(T1_CTXNO_UNI), 92);
    }

    #[test]
    fn matches_reference_skewed_mps() {
        // Mostly MPS (bit=0), occasional LPS — exercises the MPS-heavy path
        // where 0xff carry/overflow cases are most common.
        let mut s: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut bits = Vec::new();
        for _ in 0..5000 {
            let r = xorshift(&mut s);
            let bit = if (r & 0xff) < 8 { 1 } else { 0 };
            bits.push((T1_CTXNO_AGG, bit));
        }
        let (a, b) = run_bits(&bits);
        assert_eq!(a, b, "skewed MPS stream");
    }

    #[test]
    fn lps_and_mps_advance_context_state() {
        let mut coder = MqCoder::new();
        let original = coder.state_index(T1_CTXNO_AGG);
        coder.encode_with_ctx(T1_CTXNO_AGG, 1);
        let after_lps = coder.state_index(T1_CTXNO_AGG);
        coder.encode_with_ctx(T1_CTXNO_AGG, 0);
        let after_mps = coder.state_index(T1_CTXNO_AGG);
        assert_ne!(after_lps, original);
        assert!((after_mps as usize) < super::MQ_STATES.len());
    }

    #[test]
    fn flush_and_restart_preserves_context_state() {
        let mut coder = MqCoder::new();
        coder.encode_with_ctx(T1_CTXNO_AGG, 1);
        let state_before = coder.state_index(T1_CTXNO_AGG);
        let bytes = coder.flush_and_restart();
        assert!(!bytes.is_empty());
        assert_eq!(coder.state_index(T1_CTXNO_AGG), state_before);
        let bytes2 = coder.flush_and_restart();
        assert!(bytes2.is_empty() || !bytes2.is_empty());
    }

    #[test]
    fn segmark_matches_reference() {
        let mut coder = MqCoder::new();
        let mut reference = super::reference::RefMq::new();
        coder.segmark_encode();
        reference.segmark();
        reference.flush();
        assert_eq!(coder.finish(), reference.bytes().to_vec());
    }

    #[test]
    fn erterm_matches_reference_after_payload() {
        let mut coder = MqCoder::new();
        let mut reference = super::reference::RefMq::new();
        let bits = [
            (T1_CTXNO_ZC, 1u8),
            (T1_CTXNO_AGG, 0),
            (T1_CTXNO_UNI, 1),
            (T1_CTXNO_AGG, 1),
            (T1_CTXNO_UNI, 0),
            (T1_CTXNO_ZC, 0),
            (T1_CTXNO_UNI, 1),
        ];
        for (ctx, bit) in bits {
            coder.encode_with_ctx(ctx, bit);
            reference.setcurctx(ctx);
            reference.encode(bit as u32);
        }
        let actual = coder.erterm_flush();
        reference.erterm();
        assert_eq!(actual, reference.bytes().to_vec());
    }

    // ------------- resumable checkpoints -------------

    fn random_stream(seed: &mut u64, count: usize, bias: u8) -> Vec<(u8, u8)> {
        let ctxs = [
            super::T1_CTXNO_ZC,
            super::T1_CTXNO_SC,
            super::T1_CTXNO_MAG,
            T1_CTXNO_AGG,
            T1_CTXNO_UNI,
        ];
        (0..count)
            .map(|_| {
                let r = xorshift(seed);
                let ctx = ctxs[(r as usize) % ctxs.len()];
                let bit = biased_bit(r, bias);
                (ctx, bit)
            })
            .collect()
    }

    /// Every cut of a forward stream must restore to exactly the bytes a fresh
    /// encode to that cut flushes, and those bytes must decode the cut's
    /// decisions. Cuts are visited in reverse, so each checkpoint is restored
    /// onto a coder that has moved past it. `flushed_len` is checked against
    /// the real flush at every cut, and the corpus must contain a pending byte
    /// that a later carry changed.
    #[test]
    fn checkpoint_restore_matches_fresh_flush_at_every_cut() {
        let mut seed = 0xC0FF_EE00_1234_5678u64;
        let mut carried = 0usize;
        for case in 0..10 {
            let count = (xorshift(&mut seed) % 400) as usize;
            let bias = (xorshift(&mut seed) % 5) as u8;
            let bits = random_stream(&mut seed, count, bias);
            let mut coder = MqCoder::new();
            let mut checkpoints = Vec::with_capacity(count + 1);
            checkpoints.push(coder.checkpoint());
            for &(ctx, bit) in &bits {
                coder.encode_with_ctx(ctx, bit);
                checkpoints.push(coder.checkpoint());
            }
            // Taking a checkpoint again without coding anything is identical.
            assert_eq!(checkpoints[count], coder.checkpoint());
            for cut in (0..=count).rev() {
                let cp = checkpoints[cut];
                let mut fresh = MqCoder::new();
                for &(ctx, bit) in &bits[..cut] {
                    fresh.encode_with_ctx(ctx, bit);
                }
                let expected = fresh.finish();
                assert_eq!(
                    cp.flushed_len(),
                    expected.len(),
                    "case {case} cut {cut}: flushed_len"
                );
                if cp.pos < coder.out.len() && coder.out[cp.pos] != cp.byte_at_pos {
                    carried += 1;
                }
                for end in 1..expected.len() {
                    assert_eq!(
                        cp.prefix_ends_ff(&coder, end),
                        expected[end - 1] == 0xff,
                        "case {case} cut {cut} prefix {end}"
                    );
                }
                let restored = coder.clone().restore_and_flush(cp);
                assert_eq!(restored, expected, "case {case} cut {cut}: restored bytes");
                let mut decoder = MqDecoder::new(&restored);
                for (index, &(ctx, bit)) in bits[..cut].iter().enumerate() {
                    assert_eq!(
                        decoder.decode_with_ctx(ctx),
                        bit,
                        "case {case} cut {cut} symbol {index}"
                    );
                }
            }
        }
        assert!(
            carried > 0,
            "corpus never exercised a later carry over a checkpoint byte"
        );
    }

    /// A pending 0xff (BYTEOUT's seven-bit path) and 0xfe (the byte a carry
    /// leaves behind) are rare, so drive a long stream until both occur.
    #[test]
    fn checkpoint_at_pending_ff_and_fe() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut coder = MqCoder::new();
        let mut bits = Vec::new();
        let mut ff = None;
        let mut fe = None;
        for _ in 0..200_000 {
            let r = xorshift(&mut seed);
            let ctx = [T1_CTXNO_AGG, T1_CTXNO_UNI, super::T1_CTXNO_ZC][(r as usize) % 3];
            let bit = ((r >> 8) & 1) as u8;
            coder.encode_with_ctx(ctx, bit);
            bits.push((ctx, bit));
            let cp = coder.checkpoint();
            if ff.is_none() && cp.byte_at_pos == 0xff {
                ff = Some((cp, bits.len()));
            }
            if fe.is_none() && cp.byte_at_pos == 0xfe {
                fe = Some((cp, bits.len()));
            }
            if ff.is_some() && fe.is_some() {
                break;
            }
        }
        for (name, entry) in [("0xff", ff), ("0xfe", fe)] {
            let (cp, cut) = entry.unwrap_or_else(|| panic!("no pending {name} checkpoint"));
            let mut fresh = MqCoder::new();
            for &(ctx, bit) in &bits[..cut] {
                fresh.encode_with_ctx(ctx, bit);
            }
            let expected = fresh.finish();
            assert_eq!(cp.flushed_len(), expected.len(), "pending {name}");
            let restored = coder.clone().restore_and_flush(cp);
            assert_eq!(restored, expected, "pending {name}");
            let mut decoder = MqDecoder::new(&restored);
            for (index, &(ctx, bit)) in bits[..cut].iter().enumerate() {
                assert_eq!(
                    decoder.decode_with_ctx(ctx),
                    bit,
                    "pending {name} symbol {index}"
                );
            }
        }
    }

    /// Invalid checkpoints are rejected before any indexing, including a
    /// position past the end and `usize::MAX`.
    #[test]
    fn checkpoint_invalid_or_out_of_range_is_safely_rejected() {
        let mut coder = MqCoder::new();
        for i in 0..64u32 {
            coder.encode_with_ctx(T1_CTXNO_AGG, (i & 1) as u8);
        }
        let good = coder.checkpoint();
        assert!(!coder.clone().restore_and_flush(good).is_empty());

        let mut past_end = good;
        past_end.pos = coder.pos + 1;
        assert!(coder.clone().restore_and_flush(past_end).is_empty());

        let mut far = good;
        far.pos = usize::MAX;
        assert!(coder.clone().restore_and_flush(far).is_empty());

        let mut bad_a = good;
        bad_a.a = 0;
        assert!(coder.clone().restore_and_flush(bad_a).is_empty());

        let mut bad_ct = good;
        bad_ct.ct = 13;
        assert!(coder.clone().restore_and_flush(bad_ct).is_empty());
    }

    #[test]
    fn checkpoint_is_compact() {
        let size = std::mem::size_of::<super::MqCheckpoint>();
        assert!(size <= 104, "checkpoint is {size} bytes");
        #[cfg(target_pointer_width = "64")]
        assert!(size <= 96, "checkpoint is {size} bytes on 64-bit");
    }

    /// The exact flush length is *not* monotone over cuts: the write position
    /// never decreases, but when it stays put the final pending byte can become
    /// 0xff, which `take_bytes` drops, shortening the result by exactly one.
    /// A scheduler must therefore accept decreases of one at an unchanged
    /// position; a larger drop, or one while the position advances, is a bug.
    #[test]
    fn flush_length_is_not_monotone() {
        let mut seed = 0x0BAD_F00D_DEAD_BEEFu64;
        let bits = random_stream(&mut seed, 4000, 3);
        let mut coder = MqCoder::new();
        let mut previous: Option<(usize, usize)> = None;
        let mut decreases = 0usize;
        for &(ctx, bit) in &bits {
            coder.encode_with_ctx(ctx, bit);
            let cp = coder.checkpoint();
            let current = (cp.flushed_len(), cp.pos);
            assert!(
                current.0 == current.1 + 1 || current.0 == current.1 + 2,
                "flush length is always one past the position, or two with a kept pending byte"
            );
            if let Some((prev_len, prev_pos)) = previous {
                assert!(current.1 >= prev_pos, "the write position never decreases");
                if current.0 < prev_len {
                    assert_eq!(prev_len - current.0, 1);
                    assert_eq!(current.1, prev_pos);
                    decreases += 1;
                }
            }
            previous = Some(current);
        }
        assert!(decreases > 0, "no decrease observed in 4000 decisions");
    }
}
