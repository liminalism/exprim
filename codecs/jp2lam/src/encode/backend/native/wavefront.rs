//! Wavefront driver for the single-pass rate allocator.
//!
//! The allocator itself lives in [`allocate`].  This module owns the production
//! entry point the native backend calls and the feature-gated accounting that
//! summarises a run.  Each code block is driven forward at most one bit plane
//! at a time and an endpoint is committed only after the exact Tier-2 packet
//! transaction in [`FrontierPackets`] accepted it, so the payload cap is never
//! exceeded.

mod allocate;
mod slope;
#[cfg(test)]
mod tests;
pub(super) mod tiles;
pub(super) use slope::SlopeTarget;

use super::t1::cursor::BlockCursor;
use super::t2::{BlockChoice, FrontierPackets, LayeredPackets, PacketBudget};
use crate::error::{Jp2LamError, Result};

/// Header bytes for the first inclusion of a block, charged once.
const FIRST_INCLUSION_HEADER_BYTES: f64 = 2.0;

/// The significance forecast includes the later cleanup scan. On documents
/// most edges propagate from previously significant neighbors. Charge 70%
/// of that forecast when deciding whether to start propagation alone.
const DOCUMENT_SP_RATE: f64 = 0.70;

/// Allocate pass endpoints for every cursor against the packet frontier.
///
/// `weights` is one strictly positive distortion weight per cursor, in flat
/// id order.  `cap` is the tile-part payload budget (headers and bodies,
/// including empty packets).  The driver performs the final flush and
/// [`BlockCursor::finish`] afterwards.
pub(super) fn allocate(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    packets: &mut FrontierPackets,
    cap: usize,
) -> Result<()> {
    allocate::allocate(cursors, weights, packets, cap)?;
    #[cfg(feature = "counters")]
    record_stats(cursors, false);
    Ok(())
}

/// Continue the same MQ cursors at each increasing target. A pass that was
/// too expensive for one layer is still pending when the next heap is seeded.
/// Empty packets for all future layers are already included in the price.
pub(super) fn allocate_layers(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    packets: &mut LayeredPackets,
    layers: &crate::plan::LayerPlan,
    cap: usize,
    file_target: u64,
) -> Result<()> {
    use crate::plan::LayerPlan;
    let empty = packets.payload_len();
    if empty > cap {
        return Err(Jp2LamError::InvalidInput(format!(
            "target output size {file_target} bytes is smaller than mandatory codestream/container overhead"
        )));
    }
    let fixed = file_target.saturating_sub(cap as u64);
    let last = usize::from(layers.count()) - 1;
    for layer in 0..=last {
        if layer != 0 {
            packets.next_layer();
        }
        let target = match layers {
            LayerPlan::Geometric(_) => {
                let shift = (last - layer) as u32;
                empty + (cap - empty).checked_shr(shift).unwrap_or_default()
            }
            LayerPlan::OutputBytes(targets) if layer < last => {
                targets[layer].saturating_sub(fixed).min(cap as u64) as usize
            }
            _ => cap,
        };
        if target > packets.payload_len() {
            allocate::allocate(cursors, weights, packets, target)?;
        }
    }
    #[cfg(feature = "counters")]
    record_stats(cursors, false);
    Ok(())
}

/// Allocate passes for a quality-lambda encode by pre-MQ slope.
///
/// No byte cap is applied: the block prefixes are chosen from the histogram
/// model, every generated pass is committed, and one unlimited `try_batch`
/// synchronizes the packet choices for [`FrontierPackets::finish`].
/// `component_blocks` gives the flat block count per component so calibration
/// is per component.
pub(super) fn allocate_quality(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    packets: &mut FrontierPackets,
    target: SlopeTarget,
    component_blocks: &[usize],
) -> Result<()> {
    commit_quality(cursors, weights, target, component_blocks, false)?;

    let changes: Vec<(usize, BlockChoice)> = cursors
        .iter()
        .enumerate()
        .filter(|(_, cursor)| cursor.selected().passes > 0)
        .map(|(id, cursor)| {
            (
                id,
                BlockChoice {
                    passes: cursor.selected().passes,
                    bytes: cursor.selected().bytes,
                },
            )
        })
        .collect();
    if !packets.try_batch(&changes, usize::MAX) {
        return Err(Jp2LamError::EncodeFailed(
            "quality wavefront packet batch was rejected".into(),
        ));
    }
    Ok(())
}

/// The final quality endpoint is independent of the number of layers.
/// Capture only when intermediate continuation points will be needed.
pub(super) fn commit_quality(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    target: SlopeTarget,
    component_blocks: &[usize],
    layered: bool,
) -> Result<()> {
    drive_quality(cursors, weights, target, component_blocks, layered);
    verify_no_pending(cursors)?;
    #[cfg(feature = "counters")]
    record_stats(cursors, false);
    Ok(())
}

/// Highest estimated hull slope of one block.
pub(super) fn block_max_hull_slope(cursor: &BlockCursor<'_>, weight: f64) -> f64 {
    slope::max_hull_slope(cursor, weight)
}

/// Drive one block, optionally capturing every committed pass.
pub(super) fn drive_quality_block(
    cursor: &mut BlockCursor<'_>,
    weight: f64,
    tuning: slope::SlopeTuning,
    layered: bool,
) {
    if layered {
        cursor.enable_layered_capture();
    }
    drive_block(cursor, weight, tuning);
}

fn quality_tuning(
    cursors: &[BlockCursor<'_>],
    weights: &[f64],
    target: SlopeTarget,
    luma: &mut Option<f64>,
) -> slope::SlopeTuning {
    let floor = target.calibration_floor();
    let mut max_slope = 0.0f64;
    for (id, cursor) in cursors.iter().enumerate() {
        if max_slope * 1.2 >= floor {
            break;
        }
        max_slope = max_slope.max(slope::max_hull_slope(cursor, weight_of(weights, id)));
    }
    target.component_tuning(max_slope, luma)
}

fn drive_quality(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    target: SlopeTarget,
    component_blocks: &[usize],
    layered: bool,
) {
    let total: usize = component_blocks.iter().sum();
    let mut luma = None;
    if component_blocks.is_empty() || total != cursors.len() || weights.len() != cursors.len() {
        let tuning = quality_tuning(cursors, weights, target, &mut luma);
        drive_slice(cursors, weights, tuning, layered);
        return;
    }
    let mut start = 0usize;
    for &count in component_blocks {
        let end = start + count;
        let tuning = quality_tuning(
            &cursors[start..end],
            &weights[start..end],
            target,
            &mut luma,
        );
        drive_slice(
            &mut cursors[start..end],
            &weights[start..end],
            tuning,
            layered,
        );
        start = end;
    }
    debug_assert_eq!(start, cursors.len());
}

fn drive_slice(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    tuning: slope::SlopeTuning,
    layered: bool,
) {
    use rayon::prelude::*;
    cursors.par_iter_mut().enumerate().for_each(|(id, cursor)| {
        if layered {
            cursor.enable_layered_capture();
        }
        drive_block(cursor, weight_of(weights, id), tuning);
    });
}

fn verify_no_pending(cursors: &[BlockCursor<'_>]) -> Result<()> {
    if cursors.iter().any(|cursor| !cursor.pending().is_empty()) {
        return Err(Jp2LamError::EncodeFailed(
            "quality wavefront left uncommitted pass endpoints".into(),
        ));
    }
    Ok(())
}

fn weight_of(weights: &[f64], id: usize) -> f64 {
    match weights.get(id) {
        Some(&weight) if weight.is_finite() && weight > 0.0 => weight,
        _ => 0.0,
    }
}

/// Drive one block by its own committed progress.
///
/// Every generated pass is committed; the adaptive cost factor is updated only
/// from completed planes. Whole planes are preferred whenever their forecast
/// clears λ, which keeps the pass count monotone as λ decreases.
fn drive_block(cursor: &mut BlockCursor<'_>, weight: f64, tuning: slope::SlopeTuning) {
    if weight <= 0.0 {
        return;
    }
    let mut factor = 1.0;
    while let Some(bitplane) = cursor.next_plane() {
        let header = if cursor.selected().passes == 0 {
            FIRST_INCLUSION_HEADER_BYTES
        } else {
            0.0
        };
        let (whole_d, whole_r) = cursor.estimate(bitplane);
        let whole_d = slope::finite_non_negative(whole_d);
        let whole_r = slope::finite_non_negative(whole_r);
        let before = cursor.selected().bytes;

        // Lambda zero asks for every pass: take whole planes unconditionally.
        if tuning.lambda <= 0.0 {
            cursor.advance();
            commit_last(cursor);
            factor = tuning.cost_factor(cursor.selected().bytes.saturating_sub(before), whole_r);
            continue;
        }

        let top_plane = cursor.selected().passes == 0;
        let whole_slope = slope::slope(weight * whole_d, whole_r * factor + header);
        if top_plane {
            // The top plane is cleanup only and already unlocks the rest.
            let prefix = slope::best_prefix_score(cursor, weight, tuning.lambda, factor, header);
            if whole_slope < tuning.lambda && prefix <= 0.0 {
                break;
            }
            cursor.advance();
            commit_last(cursor);
            factor = tuning.cost_factor(cursor.selected().bytes.saturating_sub(before), whole_r);
            continue;
        }

        let (sig_d, sig_r) = cursor.estimate_significance(bitplane);
        let sig_d = slope::finite_non_negative(sig_d);
        let sig_r = slope::finite_non_negative(sig_r);
        let sp_cost = if tuning.document {
            DOCUMENT_SP_RATE
        } else {
            1.0
        };
        let sig_slope = slope::slope(weight * sig_d, sig_r * factor * sp_cost + header);
        let start_whole = whole_slope >= tuning.lambda
            || slope::best_prefix_score(cursor, weight, tuning.lambda, factor, header) > 0.0;

        // A strong edge can pay for an entire plane while most of the
        // residual document scan has negligible value. Re-price the tail
        // after propagation, even when the whole plane initially qualified.
        if (tuning.document && start_whole)
            || (sig_slope >= tuning.lambda && whole_slope < tuning.lambda)
        {
            // Significance wins: generate SP and commit it unconditionally.
            cursor.advance_significance();
            commit_last(cursor);
            let Some((tail_d, tail_r)) = cursor.tail_estimate() else {
                factor = tuning.cost_factor(cursor.selected().bytes.saturating_sub(before), sig_r);
                continue;
            };
            let tail_d = slope::finite_non_negative(tail_d);
            let tail_r = slope::finite_non_negative(tail_r);
            let tail_slope = slope::slope(weight * tail_d, tail_r * factor);
            // Completing this tail may unlock a profitable lower prefix.
            let mut unlock_d = tail_d;
            let mut unlock_r = tail_r * factor;
            let mut unlock = weight * unlock_d - tuning.lambda * unlock_r;
            for lower in (0..bitplane).rev() {
                let (d, r) = cursor.estimate(lower);
                unlock_d += slope::finite_non_negative(d);
                unlock_r += slope::finite_non_negative(r) * factor;
                unlock = unlock.max(weight * unlock_d - tuning.lambda * unlock_r);
            }
            // A free tail is always committed: it costs nothing and leaves the
            // cursor on a finished plane.
            if tail_r <= 0.0 || tail_slope >= tuning.lambda || unlock > 0.0 {
                cursor.advance_tail();
                commit_last(cursor);
                factor = tuning.cost_factor(
                    cursor.selected().bytes.saturating_sub(before),
                    sig_r + tail_r,
                );
                continue;
            }
            break;
        }

        if start_whole {
            cursor.advance();
            commit_last(cursor);
            factor = tuning.cost_factor(cursor.selected().bytes.saturating_sub(before), whole_r);
            continue;
        }
        break;
    }
}

fn commit_last(cursor: &mut BlockCursor<'_>) {
    if let Some(&last) = cursor.pending().last() {
        cursor.commit(last.passes);
    }
}

#[cfg(feature = "counters")]
pub(super) fn record_stats(cursors: &[BlockCursor<'_>], stored: bool) {
    use crate::encode::counters::WavefrontStats;

    let mut stats = WavefrontStats {
        total_blocks: cursors.len() as u64,
        store_blocks: if stored { cursors.len() as u64 } else { 0 },
        ..WavefrontStats::default()
    };
    let mut empty_blocks = 0u64;
    let mut cleanup_passes = 0u64;
    let mut sp_passes = 0u64;
    let mut mr_passes = 0u64;
    let mut final_bytes = 0u64;
    for cursor in cursors {
        let samples = cursor.samples() as u64;
        let magnitude_bitplanes = u64::from(cursor.magnitude_bitplanes());
        let full_passes = if magnitude_bitplanes == 0 {
            0
        } else {
            3 * magnitude_bitplanes - 2
        };
        let retained = u64::from(cursor.selected().passes);
        let generated = u64::from(
            cursor
                .pending()
                .last()
                .map_or(cursor.selected().passes, |point| point.passes),
        );
        let (cleanup, sp, mr) = pass_kinds(generated);
        empty_blocks += u64::from(magnitude_bitplanes == 0);
        cleanup_passes += cleanup;
        sp_passes += sp;
        mr_passes += mr;
        final_bytes += cursor.selected().bytes as u64;
        stats.active_blocks += u64::from(generated > 0);
        stats.selected_blocks += u64::from(retained > 0);
        stats.full_passes += full_passes;
        stats.generated_passes += generated;
        stats.retained_passes += retained;
        stats.full_scans += full_passes * samples;
        stats.generated_scans += generated * samples;
        stats.retained_scans += retained * samples;
        stats.max_rejected_passes = stats
            .max_rejected_passes
            .max(generated.saturating_sub(retained));
    }
    crate::encode::counters::record_wavefront(stats);
    crate::encode::counters::record_wavefront_tier1(
        cursors.len() as u64,
        empty_blocks,
        cleanup_passes,
        sp_passes,
        mr_passes,
        final_bytes,
    );
}

/// Split a generated pass count into the Annex D pass kinds.
///
/// The schedule is cleanup at the top plane, then `SP, MR, cleanup` for every
/// lower plane, so the counts follow from the index modulo three.
#[cfg(feature = "counters")]
fn pass_kinds(passes: u64) -> (u64, u64, u64) {
    if passes == 0 {
        return (0, 0, 0);
    }
    let rest = passes - 1;
    (1 + rest / 3, (rest + 2) / 3, (rest + 1) / 3)
}
