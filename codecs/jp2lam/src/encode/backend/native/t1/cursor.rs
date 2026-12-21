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

/// Bytes the MQ coder may still owe for a pass at a boundary without
/// termination: the byte at the write position plus the two register bytes.
/// Matches the stored Tier-1 conservative prefix rule.
pub(crate) const MQ_PASS_PENDING_BYTES: usize = 3;

/// A proposed final pass, borrowed until the allocator accepts or rejects it.
/// Earlier layers need a prefix of this same codeword, never a second FLUSH.
pub(crate) struct LayerProjection<'a> {
    coder: &'a MqCoder,
    endpoint: &'a MqCheckpoint,
    total: usize,
    pub(crate) continuation: usize,
}

impl LayerProjection<'_> {
    /// Resolve a prior unstuffed continuation limit against the bytes that
    /// would be emitted at this endpoint. An MQ 0xff always has a stuffed
    /// successor with its high bit clear, so at most one step is necessary.
    pub(crate) fn prefix_end(&self, limit: usize) -> usize {
        if limit == 0 || limit >= self.total {
            limit.min(self.total)
        } else {
            limit + usize::from(self.endpoint.prefix_ends_ff(self.coder, limit))
        }
    }
}

/// A committed pass endpoint captured for layered emission.
///
/// `position` is the MQ write position at the pass boundary (no termination),
/// and `distortion` is the cursor's cumulative raw distortion. Slope presets
/// and geometric splits use this history for progressive output only.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct CapturedPass {
    pub(crate) passes: u16,
    pub(crate) position: u32,
    pub(crate) distortion: f64,
}

impl CapturedPass {
    /// Conservative continuation end for a non-terminal pass.
    ///
    /// Mirrors the legacy Tier-1 rule: the MQ write position plus the bytes the
    /// registers may still hold, clipped to the terminated payload, and nudged
    /// past a trailing `0xff` so the prefix ends on a byte the decoder's fill
    /// can follow. The final pass must use the terminated payload length.
    pub(crate) fn conservative_prefix_end(self, payload: &[u8], previous: usize) -> usize {
        let mut end = (self.position as usize + MQ_PASS_PENDING_BYTES)
            .min(payload.len())
            .max(previous);
        while end < payload.len() && payload[end - 1] == 0xff {
            end += 1;
        }
        end
    }
}

/// One sample bin of the leading-magnitude histogram.
#[derive(Copy, Clone, Debug, Default)]
struct MagnitudeBin {
    count: u32,
    // Reuses the padding before sum. Zero leaves the entropy forecast alone.
    rate_discount: f32,
    sum: u64,
}

impl MagnitudeBin {
    fn byte_scale(self) -> f64 {
        1.0 - f64::from(self.rate_discount)
    }
}

/// For uniform residuals the mean refinement gain is (2^bp / 2)^2,
/// except at bp=0. There the two integer reconstruction errors straddle
/// the quantization midpoint by exactly 1/2 and their squares agree.
fn refinement_gain(one: u32, previous: f64) -> f64 {
    let half = f64::from(one >> 1);
    half * half * previous
}

/// Fold one magnitude into the leading-magnitude histogram.
fn accumulate_magnitude(bins: &mut [MagnitudeBin; 32], magnitude: u32, unavailable: &mut bool) {
    if magnitude == 0 {
        return;
    }
    let bits = (u32::BITS - magnitude.leading_zeros()) as usize;
    if bits == 32 {
        // |i32::MIN| has no sign bit available to the packed representation;
        // signal it to the driver instead.
        *unavailable = true;
        return;
    }
    let bin = &mut bins[bits - 1];
    bin.count += 1;
    bin.sum += u64::from(magnitude);
}

/// Leading magnitude bit planes and the zero planes above them.
fn seed_bitplanes(bins: &[MagnitudeBin; 32], unavailable: bool, max_bitplanes: u8) -> (u8, u8) {
    let highest = bins.iter().rposition(|bin| bin.count != 0);
    let magnitude_bitplanes = if unavailable {
        32
    } else {
        highest.map_or(0, |index| index as u8 + 1)
    };
    (
        magnitude_bitplanes,
        max_bitplanes.saturating_sub(magnitude_bitplanes),
    )
}

/// Where a cursor's coefficients come from.
///
/// The borrowed form keeps the planar quantized component alive and gathers a
/// block only when it first advances. The packed form already owns the block's
/// sign-magnitude columns, so the source plane may be released after seeding.
enum Seed<'a> {
    Plane { plane: &'a [i32], stride: usize },
    Packed(Packed),
}

/// Lazy forward-only cursor over one code block.
pub(crate) struct BlockCursor<'a> {
    seed: Seed<'a>,
    rect: CodeBlockRect,
    width: usize,
    height: usize,
    samples: usize,
    magnitude_bitplanes: u8,
    zero_bitplanes: u8,
    /// Indexed by `bit_length - 1`, i.e. the most significant bit plane.
    bins: [MagnitudeBin; 32],
    unavailable: bool,
    spatial_forecast: bool,

    // Materialized lazily on the first advance.
    packed: Option<Packed>,
    coder: Option<MqCoder>,

    /// Last plane that was encoded, if any.
    current_plane: Option<u8>,
    /// True once the current plane has no remaining MR/CL work.  Initially
    /// true; SP staging clears it until the tail is generated.
    tail_done: bool,
    /// Raw significance-propagation distortion measured when SP was opened.
    sp_distortion: f64,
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

    /// Layered QualityLambda only: every pass included by a commit, in order.
    capture: Option<Vec<CapturedPass>>,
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
        let width_range = rect.x1.checked_sub(rect.x0);
        let height_range = rect.y1.checked_sub(rect.y0);
        let mut invalid = width_range.is_none() || height_range.is_none();
        let width = width_range.unwrap_or(0) as usize;
        let height = height_range.unwrap_or(0) as usize;
        let mut bins = [MagnitudeBin::default(); 32];
        let mut unavailable = false;
        if width > 0 && height > 0 {
            let end = (rect.y1 as usize).checked_mul(stride);
            match end {
                Some(end) if stride >= rect.x1 as usize && plane.len() >= end => {}
                _ => invalid = true,
            }
        }
        if !invalid {
            for y in 0..height {
                let start = (rect.y0 as usize + y) * stride + rect.x0 as usize;
                for &value in &plane[start..start + width] {
                    accumulate_magnitude(&mut bins, value.unsigned_abs(), &mut unavailable);
                }
            }
        }
        Self::from_seed(
            Seed::Plane { plane, stride },
            rect,
            max_bitplanes,
            bins,
            unavailable || invalid,
        )
    }

    /// Seed a cursor directly from a floating-point coefficient plane.
    ///
    /// Every sample of `rect` is quantized with the dispatched kernel at
    /// `step` and packed once into owned columns, folding the same
    /// leading-magnitude histogram as [`Self::new`]. The plane is not
    /// retained, so a caller may drop it as soon as this returns.
    ///
    /// Out-of-bounds geometry behaves like [`Self::new`]: the cursor reports
    /// itself unavailable rather than encoding an empty block.
    pub(crate) fn from_quantized_plane(
        plane: &[f32],
        stride: usize,
        rect: CodeBlockRect,
        max_bitplanes: u8,
        step: f32,
    ) -> Self {
        let width_range = rect.x1.checked_sub(rect.x0);
        let height_range = rect.y1.checked_sub(rect.y0);
        let mut invalid = width_range.is_none() || height_range.is_none();
        let width = width_range.unwrap_or(0) as usize;
        let height = height_range.unwrap_or(0) as usize;
        let mut bins = [MagnitudeBin::default(); 32];
        let mut unavailable = false;
        let mut packed = Packed::new();
        if width > 0 && height > 0 {
            let end = (rect.y1 as usize).checked_mul(stride);
            match end {
                Some(end) if stride >= rect.x1 as usize && plane.len() >= end => {
                    let mut hist = super::packed::MagnitudeHistogram::default();
                    packed.seed_quantized(plane, stride, &rect, step, &mut hist);
                    let mut highest = None;
                    for i in 0..31 {
                        bins[i].count = hist.counts[i];
                        bins[i].sum = hist.sums[i];
                        if hist.counts[i] != 0 {
                            highest = Some(i + 1);
                        }
                    }
                    unavailable = hist.counts[31] != 0;
                    if !unavailable {
                        match highest {
                            None => packed = Packed::new(),
                            Some(bits) if bits <= 15 => packed.compact_to_u16(),
                            Some(_) => {}
                        }
                    }
                }
                _ => invalid = true,
            }
        }
        Self::from_seed(
            Seed::Packed(packed),
            rect,
            max_bitplanes,
            bins,
            unavailable || invalid,
        )
    }

    /// Finish a cursor from its coefficient source and seed histogram.
    fn from_seed(
        seed: Seed<'a>,
        rect: CodeBlockRect,
        max_bitplanes: u8,
        bins: [MagnitudeBin; 32],
        unavailable: bool,
    ) -> Self {
        let width = rect.x1.saturating_sub(rect.x0) as usize;
        let height = rect.y1.saturating_sub(rect.y0) as usize;
        let samples = width.saturating_mul(height);
        let (magnitude_bitplanes, zero_bitplanes) =
            seed_bitplanes(&bins, unavailable, max_bitplanes);
        Self {
            seed,
            rect,
            width,
            height,
            samples,
            magnitude_bitplanes,
            zero_bitplanes,
            bins,
            unavailable,
            spatial_forecast: false,
            packed: None,
            coder: None,
            current_plane: None,
            tail_done: true,
            sp_distortion: 0.0,
            passes: 0,
            distortion: 0.0,
            selected: PassPoint::default(),
            selected_checkpoint: None,
            pending: [PassPoint::default(); 3],
            pending_len: 0,
            pending_checkpoints: [None, None, None],
            pending_positions: [0; 3],
            capture: None,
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

    /// A shallow transform leaves strong spatial correlations in LL.
    /// Marginal entropy alone can price an 18-byte smooth plane at hundreds
    /// of bytes, burying it below less valuable detail. Estimate each plane
    /// once from adjacent differences while the seed is still intact.
    pub(crate) fn calibrate_lowpass(&mut self) {
        if self.rect.band != crate::plan::BandOrientation::Ll
            || self.unavailable
            || self.magnitude_bitplanes == 0
        {
            return;
        }
        debug_assert!(self.packed.is_none());
        let gradients = match &self.seed {
            Seed::Packed(packed) => packed.clipped_gradients(),
            Seed::Plane { plane, stride } => {
                let start = self.rect.y0 as usize * stride + self.rect.x0 as usize;
                Packed::gradient_ratios(self.width, self.height, |x, y| {
                    plane[start + y * stride + x]
                })
            }
        };
        let bins = &mut self.bins[..usize::from(self.magnitude_bitplanes)];
        for (bin, ratio) in bins.iter_mut().zip(gradients) {
            // The lower bound keeps even a flat region schedulable at a
            // finite slope. This discount never enters a packet price.
            let scale = (1.2 * ratio.powf(0.75)).clamp(0.05, 1.0);
            bin.rate_discount = (1.0 - scale) as f32;
        }
        self.spatial_forecast = bins.iter().any(|bin| bin.rate_discount > 0.0);
    }

    pub(crate) fn spatial_forecast(&self) -> bool {
        self.spatial_forecast
    }

    /// Last committed endpoint.
    pub(crate) fn selected(&self) -> PassPoint {
        self.selected
    }

    pub(crate) fn layer_projection(&self, passes: u16) -> Option<LayerProjection<'_>> {
        let slot = self
            .pending()
            .iter()
            .position(|point| point.passes == passes)?;
        Some(LayerProjection {
            coder: self.coder.as_ref()?,
            endpoint: self.pending_checkpoints[slot].as_ref()?,
            total: self.pending[slot].bytes,
            continuation: self.pending_positions[slot] + MQ_PASS_PENDING_BYTES,
        })
    }

    /// Uncommitted endpoints of the current plane, in ascending pass order.
    pub(crate) fn pending(&self) -> &[PassPoint] {
        &self.pending[..self.pending_len]
    }

    /// Start recording committed pass endpoints for layered emission.
    ///
    /// The capacity is the full pass count of this block, so capture never
    /// reallocates. Single-layer callers never call this.
    pub(crate) fn enable_layered_capture(&mut self) {
        let magnitude = u64::from(self.magnitude_bitplanes);
        let full = if magnitude == 0 { 0 } else { 3 * magnitude - 2 };
        self.capture = Some(Vec::with_capacity(full as usize));
    }

    /// Take the captured pass endpoints, leaving the cursor uncaptured.
    pub(crate) fn take_capture(&mut self) -> Vec<CapturedPass> {
        self.capture.take().unwrap_or_default()
    }

    /// Next plane that may be encoded, or `None` when the cursor is done or
    /// still has uncommitted endpoints.
    pub(crate) fn next_plane(&self) -> Option<u8> {
        if self.pending_len != 0
            || !self.tail_done
            || self.unavailable
            || self.magnitude_bitplanes == 0
        {
            return None;
        }
        match self.current_plane {
            None => Some(self.magnitude_bitplanes - 1),
            Some(0) => None,
            Some(plane) => Some(plane - 1),
        }
    }

    /// Number of coefficients already significant before plane `bp`.
    ///
    /// A coefficient is already significant when its leading magnitude bin is
    /// above the bin that becomes significant at `bp`.
    pub(crate) fn significant_before(&self, bp: u8) -> usize {
        if self.unavailable || self.magnitude_bitplanes == 0 || bp >= self.magnitude_bitplanes {
            return 0;
        }
        self.bins[bp as usize + 1..]
            .iter()
            .map(|bin| bin.count as usize)
            .sum()
    }

    /// Shared scheduling-hint arithmetic for the two public estimates.
    ///
    /// Returns `(significance D, refinement D, full-plane bytes,
    /// significance-only bytes)`.  All values are raw quantized units
    /// (`one^2` for distortion).  `None` means the plane has no data.
    fn plane_estimate_terms(&self, bp: u8) -> Option<(f64, f64, f64, f64)> {
        if self.unavailable || self.magnitude_bitplanes == 0 || bp >= self.magnitude_bitplanes {
            return None;
        }
        let bin = self.bins[bp as usize];
        let one = 1u32 << bp;
        let new_count = f64::from(bin.count);
        let new_sum = bin.sum as f64;
        // For a coefficient becoming significant at `bp`, lo = mag - one and
        // the packed integer delta is k*(2*mag + 1 - k) with k = one + one/2.
        let k = f64::from(one) + f64::from(one >> 1);
        let significance = if bin.count == 0 {
            0.0
        } else {
            k * (2.0 * new_sum + new_count * (1.0 - k))
        };

        let previous = self.significant_before(bp) as f64;
        let refinement = refinement_gain(one, previous);

        let total = self.samples as f64;
        let remaining = (total - previous).max(0.0);
        let entropy = if remaining > 0.0 {
            let p = (new_count / remaining).clamp(0.0, 1.0);
            if p <= 0.0 || p >= 1.0 {
                0.0
            } else {
                -p * p.log2() - (1.0 - p) * (1.0 - p).log2()
            }
        } else {
            0.0
        };
        let full_bits = if remaining > 0.0 {
            previous + new_count + remaining * entropy
        } else {
            previous + new_count
        };
        let significance_bits = new_count + remaining * entropy;
        Some((
            significance,
            refinement,
            full_bits / 8.0 * bin.byte_scale(),
            (significance_bits / 8.0).max(0.0) * bin.byte_scale(),
        ))
    }

    /// Approximate whole-plane distortion and byte cost at `bp`.
    ///
    /// Scheduling hint only, never a bound: significance D is exact from the
    /// histogram, while refinement assumes a uniform residual improvement of
    /// `floor(one / 2)^2` per already-significant coefficient. Bytes use
    /// `(prev + n + remaining * H2(n / remaining)) / 8`.
    pub(crate) fn estimate(&self, bp: u8) -> (f64, f64) {
        match self.plane_estimate_terms(bp) {
            Some((significance, refinement, bytes, _)) => (significance + refinement, bytes),
            None => (0.0, 0.0),
        }
    }

    /// Approximate significance-only distortion and byte cost at `bp`.
    ///
    /// Scheduling hint only, never a bound.  D is the exact corrected
    /// significance aggregate from the histogram; refinement of coefficients
    /// already significant before `bp` is excluded.  Bytes use
    /// `max(0, (n + remaining * H2(n / remaining)) / 8)` with the same finite
    /// guards as [`Self::estimate`].
    pub(crate) fn estimate_significance(&self, bp: u8) -> (f64, f64) {
        match self.plane_estimate_terms(bp) {
            Some((significance, _, _, bytes)) => (significance, bytes),
            None => (0.0, 0.0),
        }
    }

    /// Encode exactly one complete plane.  Does nothing when [`Self::next_plane`]
    /// is `None`, including after the end or while endpoints are pending.
    pub(crate) fn advance(&mut self) {
        if self.next_plane().is_none() {
            return;
        }
        self.advance_significance();
        self.advance_tail();
    }

    /// Open the next plane without generating its tail.
    ///
    /// The top plane runs cleanup only and completes immediately; a lower plane
    /// runs SP only and leaves the MR+CL tail for [`Self::advance_tail`].
    /// No-op while endpoints are pending or while a tail is still unfinished.
    pub(crate) fn advance_significance(&mut self) {
        if self.pending_len != 0 || !self.tail_done {
            return;
        }
        let Some(bp) = self.next_plane() else {
            return;
        };
        self.materialize();

        let first = self.current_plane.is_none();
        let mut endpoints = [PassPoint::default(); 3];
        let mut checkpoints: [Option<MqCheckpoint>; 3] = [None, None, None];
        let mut positions = [0usize; 3];
        let mut endpoint_count = 0usize;
        let mut passes = self.passes;
        let mut distortion = self.distortion;
        let mut sp_distortion = 0.0;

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
                sp_distortion = mse.max(0.0);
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
        self.tail_done = first;
        self.sp_distortion = if first { 0.0 } else { sp_distortion };
    }

    /// Append the MR and CL passes of the plane opened by
    /// [`Self::advance_significance`].
    ///
    /// Works whether the SP endpoint is still pending or has been committed.
    /// No-op when no SP tail is outstanding.
    pub(crate) fn advance_tail(&mut self) {
        if self.tail_done {
            return;
        }
        let Some(bp) = self.current_plane else {
            return;
        };
        let base = self.pending_len;
        debug_assert!(base <= 1);
        let mut endpoints = [PassPoint::default(); 3];
        let mut checkpoints: [Option<MqCheckpoint>; 3] = [None, None, None];
        let mut positions = [0usize; 3];
        let mut endpoint_count = 0usize;
        let mut passes = self.passes;
        let mut distortion = self.distortion;

        {
            let packed = self.packed.as_mut().expect("materialized");
            let coder = self.coder.as_mut().expect("materialized");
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

        debug_assert!(base + endpoint_count <= 3);
        for index in 0..endpoint_count {
            self.pending[base + index] = endpoints[index];
            self.pending_checkpoints[base + index] = checkpoints[index].take();
            self.pending_positions[base + index] = positions[index];
        }
        self.pending_len += endpoint_count;
        self.passes = passes;
        self.distortion = distortion;
        self.tail_done = true;
    }

    /// Scheduling hint for the outstanding MR+CL tail, if SP has been opened
    /// but its tail not generated.  Remains valid after the SP endpoint is
    /// committed.
    ///
    /// Approximate, never a bound: cleanup D is the histogram significance
    /// aggregate minus the measured SP delta; cleanup bytes scale the
    /// significance byte hint by that D ratio. MR uses `floor(one / 2)^2` per
    /// already-significant coefficient and `prev / 8` bytes.
    pub(crate) fn tail_estimate(&self) -> Option<(f64, f64)> {
        if self.tail_done {
            return None;
        }
        let bp = self.current_plane?;
        let (significance, significance_bytes) = self.estimate_significance(bp);
        let cleanup = (significance - self.sp_distortion).max(0.0);
        let one = 1u32 << bp;
        let previous = self.significant_before(bp) as f64;
        let refinement = refinement_gain(one, previous);
        let cleanup_bytes = if significance > 0.0 {
            significance_bytes * (cleanup / significance).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Some((
            cleanup + refinement,
            (cleanup_bytes + previous / 8.0 * self.bins[bp as usize].byte_scale()).max(0.0),
        ))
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

        // Layered mode records every pass the commit includes, not just the
        // accepted endpoint: committing the plane tail carries the earlier
        // MR/CL passes too. Positions are the untruncated MQ write positions.
        // A commit consumes the entire pending prefix exactly once.
        if let Some(capture) = self.capture.as_mut() {
            for slot in 0..=index {
                let point = self.pending[slot];
                debug_assert_eq!(capture.len() + 1, usize::from(point.passes));
                // A Part 1 block has at most 4096 samples. Even at 32
                // planes its MQ byte count fits comfortably in 32 bits.
                capture.push(CapturedPass {
                    passes: point.passes,
                    position: self.pending_positions[slot] as u32,
                    distortion: point.distortion,
                });
            }
        }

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

    /// Audit every pass cut of this block against an independent reference.
    ///
    /// `reference` is a block-local row-major plane (`width * height`, stride
    /// `width`) built by the caller from a path that does not depend on this
    /// cursor, so a packed cursor can be audited after its floating source
    /// plane is gone. At every pass cut K the actual committed payload is
    /// compared with a fresh reference encode stopped at K.
    ///
    /// Returns `(cuts compared, sum of conservative min(pos + 3, total),
    /// sum of exact checkpoint flush lengths)`. Cost is quadratic in the number
    /// of passes, so this is intended for ignored corpus tests.
    #[cfg(test)]
    pub(crate) fn audit_real_block(mut self, reference: &[i32]) -> (usize, usize, usize) {
        let max_bitplanes = self.zero_bitplanes.saturating_add(self.magnitude_bitplanes);
        let width = self.width;
        let height = self.height;
        debug_assert_eq!(reference.len(), width * height);
        let rect = CodeBlockRect {
            x0: 0,
            y0: 0,
            x1: width as u32,
            y1: height as u32,
            ..self.rect
        };
        let mut probe = BlockCursor::new(reference, width, rect, max_bitplanes);
        let mut positions = Vec::new();
        let mut exact_lengths = Vec::new();

        while self.next_plane().is_some() {
            self.advance();
            let pending: Vec<PassPoint> = self.pending().to_vec();
            let pending_positions = self.pending_positions;
            for (index, point) in pending.into_iter().enumerate() {
                self.commit(point.passes);
                let actual = self.selected_payload();
                assert_eq!(actual.len(), point.bytes, "exact length prediction");
                advance_to(&mut probe, point.passes);
                assert_eq!(
                    actual,
                    probe.selected_payload(),
                    "packed prefix differs from the reference at pass {}",
                    point.passes
                );
                positions.push(pending_positions[index]);
                exact_lengths.push(actual.len());
            }
        }

        let total = self.selected_payload().len();
        advance_to(&mut probe, self.selected().passes);
        assert_eq!(
            self.selected_payload(),
            probe.selected_payload(),
            "packed block differs from the reference"
        );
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
        let packed = match &mut self.seed {
            Seed::Plane { plane, stride } => {
                let mut packed = Packed::new();
                // The cursor's seed histogram already carries max magnitude and
                // non-zero count, so skip the redundant reduction in the gather.
                packed.load_plane::<false>(plane, *stride, &self.rect);
                packed
            }
            Seed::Packed(packed) => std::mem::replace(packed, Packed::new()),
        };
        self.packed = Some(packed);
        self.coder = Some(MqCoder::with_capacity(self.width * self.height / 2 + 64));
    }
}

/// Drive a cursor forward until it has committed `passes` coding passes.
#[cfg(test)]
fn advance_to(cursor: &mut BlockCursor<'_>, passes: u16) {
    while cursor.selected().passes < passes {
        if cursor.pending_len == 0 {
            cursor.advance();
        }
        let next = cursor.pending[0];
        cursor.commit(next.passes);
    }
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
