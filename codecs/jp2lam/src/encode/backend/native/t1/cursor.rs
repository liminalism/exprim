//! Lazy forward-only Tier-1 cursor.
//!
//! The cursor walks one code block in the Annex D single-segment pass order
//! (cleanup at the most significant plane, then SP/MR/cleanup per plane) and
//! exposes the uncommitted pass endpoints of the current plane.  A scheduler
//! can inspect [`BlockCursor::estimate`] before spending work, commit any
//! prefix of a plane, and only then look at the next plane.
//!
//! State is materialized on the first [`BlockCursor::advance`] call: the block
//! is copied into the packed column representation once, and the MQ coder is
//! created then.  Up to three lookahead endpoints of the current plane are kept
//! inline, plus the last committed endpoint.

use super::packed::Packed;
use crate::mq::{MqCheckpoint, MqCoder};
use crate::tiling::CodeBlockRect;

/// A cumulative pass endpoint.
///
/// `passes` is the absolute number of coding passes encoded up to and
/// including this endpoint.  `bytes` is the exact length of the terminated MQ
/// segment if coding stopped here.  `distortion` is the cumulative sum of
/// `max(0, raw mse_numerator)` in quantized-coefficient units, without any
/// subband or quantizer weight.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct PassPoint {
    pub(crate) passes: u16,
    pub(crate) bytes: usize,
    pub(crate) distortion: f64,
}

/// One sample bin of the leading-magnitude histogram.
#[derive(Copy, Clone, Debug, Default)]
struct MagnitudeBin {
    count: u32,
    sum: u64,
}

/// Lazy forward-only cursor over one code block.
pub(crate) struct BlockCursor<'a> {
    plane: &'a [i32],
    stride: usize,
    rect: CodeBlockRect,
    max_bitplanes: u8,
    width: usize,
    height: usize,
    samples: usize,
    magnitude_bitplanes: u8,
    zero_bitplanes: u8,
    /// Indexed by `bit_length - 1`, i.e. the most significant bit plane.
    bins: [MagnitudeBin; 32],
    unavailable: bool,

    // Materialized lazily on the first advance.
    packed: Option<Packed>,
    coder: Option<MqCoder>,

    /// Last plane that was encoded, if any.
    current_plane: Option<u8>,
    /// Passes encoded so far (including uncommitted endpoints).
    passes: u16,
    /// Distortion at the last encoded endpoint.
    distortion: f64,

    selected: PassPoint,
    selected_checkpoint: Option<MqCheckpoint>,

    pending: [PassPoint; 3],
    pending_len: usize,
    pending_checkpoints: [Option<MqCheckpoint>; 3],
    pending_positions: [usize; 3],
}

impl<'a> BlockCursor<'a> {
    /// Create a cursor over `plane`, which is row-major with `stride`.
    ///
    /// `rect` is in the same local plane coordinates.  Only seed statistics are
    /// computed here; no block state or MQ coder is allocated.
    pub(crate) fn new(
        plane: &'a [i32],
        stride: usize,
        rect: CodeBlockRect,
        max_bitplanes: u8,
    ) -> Self {
        let width = (rect.x1 - rect.x0) as usize;
        let height = (rect.y1 - rect.y0) as usize;
        let samples = width.saturating_mul(height);
        let mut bins = [MagnitudeBin::default(); 32];
        let mut unavailable = false;
        if width > 0
            && height > 0
            && stride >= rect.x1 as usize
            && plane.len() >= stride * rect.y1 as usize
        {
            for y in 0..height {
                let start = (rect.y0 as usize + y) * stride + rect.x0 as usize;
                for &value in &plane[start..start + width] {
                    let magnitude = value.unsigned_abs();
                    if magnitude == 0 {
                        continue;
                    }
                    let bits = (u32::BITS - magnitude.leading_zeros()) as usize;
                    if bits > 32 {
                        unavailable = true;
                    } else if bits == 32 {
                        // |i32::MIN| has no sign bit available to the packed
                        // representation; signal it to the driver instead.
                        unavailable = true;
                    } else {
                        let bin = &mut bins[bits - 1];
                        bin.count += 1;
                        bin.sum += u64::from(magnitude);
                    }
                }
            }
        }
        let highest = bins.iter().rposition(|bin| bin.count != 0);
        let magnitude_bitplanes = if unavailable {
            32
        } else {
            highest.map_or(0, |index| index as u8 + 1)
        };
        let zero_bitplanes = max_bitplanes.saturating_sub(magnitude_bitplanes);

        Self {
            plane,
            stride,
            rect,
            max_bitplanes,
            width,
            height,
            samples,
            magnitude_bitplanes,
            zero_bitplanes,
            bins,
            unavailable,
            packed: None,
            coder: None,
            current_plane: None,
            passes: 0,
            distortion: 0.0,
            selected: PassPoint::default(),
            selected_checkpoint: None,
            pending: [PassPoint::default(); 3],
            pending_len: 0,
            pending_checkpoints: [None, None, None],
            pending_positions: [0; 3],
        }
    }

    /// Number of leading bit planes that are zero.
    pub(crate) fn zero_bitplanes(&self) -> u8 {
        self.zero_bitplanes
    }

    /// Number of significant magnitude bit planes (`32` means unavailable).
    pub(crate) fn magnitude_bitplanes(&self) -> u8 {
        self.magnitude_bitplanes
    }

    /// Number of samples in the code block.
    pub(crate) fn samples(&self) -> usize {
        self.samples
    }

    /// Last committed endpoint.
    pub(crate) fn selected(&self) -> PassPoint {
        self.selected
    }

    /// Uncommitted endpoints of the current plane, in ascending pass order.
    pub(crate) fn pending(&self) -> &[PassPoint] {
        &self.pending[..self.pending_len]
    }

    /// Next plane that may be encoded, or `None` when the cursor is done or
    /// still has uncommitted endpoints.
    pub(crate) fn next_plane(&self) -> Option<u8> {
        if self.pending_len != 0 || self.unavailable || self.magnitude_bitplanes == 0 {
            return None;
        }
        match self.current_plane {
            None => Some(self.magnitude_bitplanes - 1),
            Some(0) => None,
            Some(plane) => Some(plane - 1),
        }
    }

    /// Approximate whole-plane distortion and byte cost at `bp`.
    ///
    /// This is a scheduling hint only, never a bound and never used on the
    /// hot symbol loop.  New significants use the exact Annex-J significance
    /// delta expressed through the bin's count and magnitude sum; already
    /// significant samples use a uniform residual improvement of
    /// `one^2 / 4`.  Bytes use the binary-entropy model
    /// `(prev + n + remaining * H2(n / remaining)) / 8`.
    pub(crate) fn estimate(&self, bp: u8) -> (f64, f64) {
        if self.unavailable || self.magnitude_bitplanes == 0 || bp >= self.magnitude_bitplanes {
            return (0.0, 0.0);
        }
        let bin = self.bins[bp as usize];
        let one = 1u32 << bp;
        let half = f64::from(one) * 0.5;
        let new_count = f64::from(bin.count);
        let new_sum = bin.sum as f64;
        // For a coefficient becoming significant at `bp`, lo = mag - one, so
        // sig_mse_delta is linear in mag:
        //   3*half*(mag + 0.5) - 2.25*half^2.
        let sig = if bin.count == 0 {
            0.0
        } else {
            3.0 * half * (new_sum + 0.5 * new_count) - 2.25 * half * half * new_count
        };
        let previous: u64 = self.bins[bp as usize + 1..]
            .iter()
            .map(|bin| u64::from(bin.count))
            .sum();
        let previous = previous as f64;
        let refinement = 0.25 * f64::from(one) * f64::from(one) * previous;

        let total = self.samples as f64;
        let remaining = (total - previous).max(0.0);
        let bits = if remaining > 0.0 {
            let p = (new_count / remaining).clamp(0.0, 1.0);
            let entropy = if p <= 0.0 || p >= 1.0 {
                0.0
            } else {
                -p * p.log2() - (1.0 - p) * (1.0 - p).log2()
            };
            previous + new_count + remaining * entropy
        } else {
            previous + new_count
        };
        (sig + refinement, bits / 8.0)
    }

    /// Encode exactly one plane.  Does nothing when [`Self::next_plane`] is
    /// `None`, including after the end or while endpoints are pending.
    pub(crate) fn advance(&mut self) {
        let Some(bp) = self.next_plane() else {
            return;
        };
        self.materialize();

        let first = self.current_plane.is_none();
        let base_passes = self.passes;
        let base_distortion = self.distortion;
        let mut endpoints = [PassPoint::default(); 3];
        let mut checkpoints: [Option<MqCheckpoint>; 3] = [None, None, None];
        let mut positions = [0usize; 3];
        let mut endpoint_count = 0usize;
        let mut passes = base_passes;
        let mut distortion = base_distortion;

        {
            let packed = self.packed.as_mut().expect("materialized");
            let coder = self.coder.as_mut().expect("materialized");
            if first {
                packed.reset_flags();
                let (_, mse) = packed.cleanup::<true>(coder, bp);
                record_endpoint(
                    coder,
                    mse,
                    &mut passes,
                    &mut distortion,
                    &mut endpoints,
                    &mut checkpoints,
                    &mut positions,
                    &mut endpoint_count,
                );
            } else {
                let (_, mse) = packed.propagate::<true>(coder, bp);
                record_endpoint(
                    coder,
                    mse,
                    &mut passes,
                    &mut distortion,
                    &mut endpoints,
                    &mut checkpoints,
                    &mut positions,
                    &mut endpoint_count,
                );
                let mse = packed.refine::<true>(coder, bp);
                record_endpoint(
                    coder,
                    mse,
                    &mut passes,
                    &mut distortion,
                    &mut endpoints,
                    &mut checkpoints,
                    &mut positions,
                    &mut endpoint_count,
                );
                let (_, mse) = packed.cleanup::<true>(coder, bp);
                record_endpoint(
                    coder,
                    mse,
                    &mut passes,
                    &mut distortion,
                    &mut endpoints,
                    &mut checkpoints,
                    &mut positions,
                    &mut endpoint_count,
                );
            }
        }

        debug_assert_eq!(self.pending_len, 0);
        for index in 0..endpoint_count {
            self.pending[index] = endpoints[index];
            self.pending_checkpoints[index] = checkpoints[index].take();
            self.pending_positions[index] = positions[index];
        }
        self.pending_len = endpoint_count;
        self.passes = passes;
        self.distortion = distortion;
        self.current_plane = Some(bp);
    }

    /// Commit the endpoint with absolute pass count `passes`.
    ///
    /// Earlier uncommitted endpoints are discarded.  The next plane may be
    /// advanced only once the last endpoint of the current plane is committed.
    pub(crate) fn commit(&mut self, passes: u16) {
        let Some(index) = self.pending[..self.pending_len]
            .iter()
            .position(|point| point.passes == passes)
        else {
            debug_assert!(false, "commit endpoint must be pending");
            return;
        };
        self.selected = self.pending[index];
        self.selected_checkpoint = self.pending_checkpoints[index].take();

        let remaining = self.pending_len - index - 1;
        for offset in 0..remaining {
            self.pending[offset] = self.pending[index + 1 + offset];
            self.pending_checkpoints[offset] = self.pending_checkpoints[index + 1 + offset].take();
            self.pending_positions[offset] = self.pending_positions[index + 1 + offset];
        }
        for slot in remaining..self.pending_len {
            self.pending_checkpoints[slot] = None;
        }
        self.pending_len = remaining;
    }

    /// Terminate at the last committed endpoint.
    pub(crate) fn finish(self) -> Vec<u8> {
        if self.selected.passes == 0 {
            Vec::new()
        } else {
            let checkpoint = self
                .selected_checkpoint
                .expect("selected endpoint has a checkpoint");
            self.coder
                .expect("a selected endpoint implies a materialized coder")
                .restore_and_flush(checkpoint)
        }
    }

    /// Test/diagnostic helper: terminate at the selected endpoint without
    /// consuming the cursor.
    #[cfg(test)]
    fn selected_payload(&self) -> Vec<u8> {
        match (&self.selected_checkpoint, &self.coder) {
            (Some(checkpoint), Some(coder)) => coder.clone().restore_and_flush(*checkpoint),
            _ => Vec::new(),
        }
    }

    /// Audit every pass cut of this block.
    ///
    /// Returns `(cuts compared, sum of conservative min(pos + 3, total),
    /// sum of exact checkpoint flush lengths)`.  For every cut it also checks
    /// that rolling back the saved checkpoint terminates to exactly the bytes
    /// of a fresh encode stopped at that pass, so the length predictions are
    /// verified rather than assumed.
    ///
    /// Cost is quadratic in the number of passes (a fresh encode per cut), so
    /// this is intended for ignored corpus tests, never the normal suite.
    #[cfg(test)]
    pub(crate) fn audit_real_block(&self) -> (usize, usize, usize) {
        let mut probe = BlockCursor::new(self.plane, self.stride, self.rect, self.max_bitplanes);
        let mut positions = Vec::new();
        let mut exact_lengths = Vec::new();

        while probe.next_plane().is_some() {
            probe.advance();
            let pending: Vec<PassPoint> = probe.pending().to_vec();
            let pending_positions = probe.pending_positions;
            for (index, point) in pending.into_iter().enumerate() {
                probe.commit(point.passes);
                let rollback = probe.selected_payload();
                assert_eq!(rollback.len(), point.bytes, "exact length prediction");
                let fresh = fresh_terminated(
                    self.plane,
                    self.stride,
                    self.rect,
                    self.max_bitplanes,
                    point.passes,
                );
                assert_eq!(
                    rollback, fresh,
                    "checkpoint rollback differs from fresh encode at pass {}",
                    point.passes
                );
                positions.push(pending_positions[index]);
                exact_lengths.push(rollback.len());
            }
        }

        let total = probe.selected_payload().len();
        let conservative = positions
            .iter()
            .map(|&position| (position + 3).min(total))
            .sum();
        let exact = exact_lengths.iter().sum();
        (positions.len(), conservative, exact)
    }

    fn materialize(&mut self) {
        if self.packed.is_some() {
            return;
        }
        let mut packed = Packed::new();
        // The cursor's seed histogram already carries max magnitude and
        // non-zero count, so skip the redundant reduction in the gather.
        packed.load_plane::<false>(self.plane, self.stride, &self.rect);
        self.packed = Some(packed);
        self.coder = Some(MqCoder::with_capacity(self.width * self.height / 2 + 64));
    }
}

#[cfg(test)]
fn fresh_terminated(
    plane: &[i32],
    stride: usize,
    rect: CodeBlockRect,
    max_bitplanes: u8,
    passes: u16,
) -> Vec<u8> {
    let mut cursor = BlockCursor::new(plane, stride, rect, max_bitplanes);
    while cursor.selected().passes < passes {
        if cursor.pending_len == 0 {
            cursor.advance();
        }
        let next = cursor.pending[0];
        cursor.commit(next.passes);
    }
    cursor.finish()
}

#[allow(clippy::too_many_arguments)]
fn record_endpoint(
    coder: &MqCoder,
    mse: f64,
    passes: &mut u16,
    distortion: &mut f64,
    endpoints: &mut [PassPoint; 3],
    checkpoints: &mut [Option<MqCheckpoint>; 3],
    positions: &mut [usize; 3],
    count: &mut usize,
) {
    *passes += 1;
    *distortion += mse.max(0.0);
    let checkpoint = coder.checkpoint();
    positions[*count] = coder.numbytes();
    endpoints[*count] = PassPoint {
        passes: *passes,
        bytes: checkpoint.flushed_len(),
        distortion: *distortion,
    };
    checkpoints[*count] = Some(checkpoint);
    *count += 1;
}

#[cfg(test)]
mod tests;
