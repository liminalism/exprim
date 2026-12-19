//! Wavefront driver for the single-pass rate allocator.
//!
//! The allocator itself lives in [`allocate`].  This module owns the production
//! entry point the native backend calls and the feature-gated accounting that
//! summarises a run.  Each code block is driven forward at most one bit plane
//! at a time and an endpoint is committed only after the exact Tier-2 packet
//! transaction in [`FrontierPackets`] accepted it, so the payload cap is never
//! exceeded.

mod allocate;
#[cfg(test)]
mod tests;

use super::t1::cursor::BlockCursor;
use super::t2::FrontierPackets;
use crate::error::Result;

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
    record_stats(cursors);
    Ok(())
}

#[cfg(feature = "counters")]
fn record_stats(cursors: &[BlockCursor<'_>]) {
    use crate::encode::counters::WavefrontStats;

    let mut stats = WavefrontStats {
        requests: 1,
        total_blocks: cursors.len() as u64,
        store_blocks: 0,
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
