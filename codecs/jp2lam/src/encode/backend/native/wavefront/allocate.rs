//! Demand-driven single-pass rate/distortion allocation for the native
//! wavefront encoder.
//!
//! Every [`BlockCursor`] is driven forward at most one bit plane at a time,
//! and an endpoint is committed only after the exact Tier-2 packet
//! transaction in [`FrontierPackets`] accepted it.  The payload cap is
//! therefore never exceeded, no matter how rough the distortion estimates
//! are.
//!
//! A conservative prefix opens the planes whose estimated slope clearly pays
//! for the initial lambda; the independent MQ work of a round is advanced in
//! parallel on the caller's rayon pool, while all decisions, batching and
//! commits stay in flat block-id order so the bytes do not depend on the
//! worker count.  Afterwards a max heap keeps one candidate per block,
//! ordered by measured marginal slope (or the optimistic estimate of the next
//! unopened plane), so the serial tail is `O(log blocks)` per commit and
//! memory stays `O(blocks)`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::super::{
    t1::cursor::{BlockCursor, PassPoint},
    t2::{BlockChoice, FrontierPackets},
};
use crate::error::{Jp2LamError, Result};

/// Header bytes assumed, for ranking only, when a block is first included in
/// a packet.  The exact size is always recomputed by the packet transaction.
const FIRST_INCLUSION_HEADER_BYTES: f64 = 2.0;
/// How far above the initial lambda a plane must rank before the conservative
/// prefix opens it.  The same high threshold prices the prefix's commits.
const PREFIX_SAFETY: f64 = 1.8;
/// Fraction of the remaining payload budget the initial lambda aims at.
const BUDGET_TARGET: f64 = 0.70;
/// Log2 histogram size for the initial lambda (exponents `-48..=47`).
const LAMBDA_BINS: usize = 96;
const LAMBDA_BIAS: i32 = 48;
/// Skeptical bias on the whole-plane optimistic estimate.
///
/// These biases apply only to speculative starting keys; measured endpoint
/// admission never scales distortion or rate.
const WHOLE_BIAS: f64 = 1.50;
/// Smaller bias on the significance-only estimate: it omits refinement work.
const SIGNIFICANCE_BIAS: f64 = 1.15;
/// Stronger whole-plane bias when very few coefficients are significant yet.
const SPARSE_WHOLE_BIAS: f64 = 2.3;
/// Stronger significance bias for the same sparse-prior case.
const SPARSE_SIGNIFICANCE_BIAS: f64 = 1.6;
/// Projected next-plane gain for the measured unlock only.
const TAIL_GAIN_BIAS: f64 = 1.50;
/// Minimum competitive planned batch when real slack remains.
///
/// Batch width trades worker fill against how far speculative work may start
/// below the measured frontier; these values are a balanced operating point,
/// while the exact packet transaction still enforces the payload cap.
const MIN_PLANNED_BATCH: usize = 12;
/// At or below this residual, the speculative rate guard applies from the
/// first candidate after the winner (`4 * MIN_PLANNED_SLACK`).
const TIGHT_PLANNED_SLACK: usize = 256;
/// Target width of the deferred parallel group.
const DEFER_GROUP: usize = 24;
/// Slack multiplier on the gathered group's estimated rate.
const DEFER_SAFETY: f64 = 1.50;
/// Slack floor in bytes kept before spending measured work.
const DEFER_RESERVE: f64 = 1024.0;
/// Maximum extra measured commits per gathered batch.
const DEFER_MEASURED: usize = 48;
/// Fraction of the initial measured frontier still worth spending.
const DEFER_FLOOR: f64 = 0.80;
/// Below this many real payload bytes, only the planned winner is opened.
const MIN_PLANNED_SLACK: usize = 64;
/// Consecutive failed measured entries tolerated near the cap before stopping.
const NEAR_CAP_FAILURES: usize = 12;
/// Exact slack that counts as "near the cap" for the failure guard.
const NEAR_CAP_SLACK: usize = 64;
/// A planned batch member must stay within this fraction of the batch winner.
const PREOPEN_FRACTION: f64 = 0.60;
/// A fallback endpoint must keep this fraction of the next measured candidate.
const COMPETITIVE_FRACTION: f64 = 0.8;

/// Allocate the available payload among `cursors`.
///
/// `weights[id]` is the strictly positive synthesis/component squared weight
/// times `quant_step^2` for block `id` (flat ids are the slice index).  `cap`
/// bounds the tile-part payload only, including empty packet headers.  The
/// driver performs the final flush and [`BlockCursor::finish`].
pub(super) fn allocate(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    packets: &mut FrontierPackets,
    cap: usize,
) -> Result<()> {
    debug_assert_eq!(weights.len(), cursors.len(), "one weight per cursor");
    debug_assert!(
        weights
            .iter()
            .all(|weight| weight.is_finite() && *weight >= 0.0),
        "weights must be finite and non-negative"
    );
    let empty_len = packets.payload_len();
    if empty_len > cap {
        return Err(Jp2LamError::EncodeFailed(format!(
            "frontier allocation cap {cap} cannot hold the {empty_len} bytes of empty packet headers"
        )));
    }

    let lambda = estimate_lambda(cursors, weights, cap - empty_len);
    prefix_phase(cursors, weights, packets, cap, lambda);
    let mut state = SelectionState {
        cap,
        unconstrained: lambda <= 0.0,
        failed_since_commit: 0,
    };

    let block_count = cursors.len();
    let mut planned: BinaryHeap<HeapEntry> = BinaryHeap::new();
    let mut measured: BinaryHeap<HeapEntry> = BinaryHeap::new();
    seed(cursors, weights, &mut planned, &mut measured);

    let mut group: Vec<HeapEntry> = Vec::with_capacity(planned_group_limit(block_count));

    loop {
        // Once the O(1) upper bound suggests a tiny residual, verify with exact
        // prices and stop the whole selection.  Repeated Tier-2 repricing of
        // hundreds of tiny candidates is quadratic, so zero slack must break.
        let tiny = (cap / 4096).min(16);
        if cap.saturating_sub(packets.payload_upper_bound()) <= tiny
            && cap.saturating_sub(packets.payload_len()) <= tiny
        {
            break;
        }

        let measured_top = measured.peek().map(|entry| entry.key);
        let planned_top = planned.peek().map(|entry| entry.key);
        let take_measured = match (measured_top, planned_top) {
            (Some(measured), Some(planned)) => measured >= planned,
            (Some(_), None) => true,
            _ => false,
        };

        if take_measured {
            if select_measured(
                cursors,
                weights,
                packets,
                &mut measured,
                &mut planned,
                &mut state,
            ) == MeasuredStep::Stop
            {
                break;
            }
        } else if !open_planned_batch(
            cursors,
            weights,
            packets,
            &mut planned,
            &mut measured,
            &mut group,
            &mut state,
        ) {
            break;
        }
    }
    Ok(())
}

/// Seed the measured/planned heaps with one priority per block.
fn seed(
    cursors: &[BlockCursor<'_>],
    weights: &[f64],
    planned: &mut BinaryHeap<HeapEntry>,
    measured: &mut BinaryHeap<HeapEntry>,
) {
    for (id, cursor) in cursors.iter().enumerate() {
        let weight = weight_of(weights, id);
        if weight <= 0.0 {
            continue;
        }
        let Some(step) = candidate(cursor, weight) else {
            continue;
        };
        let entry = HeapEntry {
            key: step.key,
            rate: step.rate,
            action: step.action,
            id,
        };
        if step.action.is_some() {
            planned.push(entry);
        } else {
            measured.push(entry);
        }
    }
}

/// Re-rank one block after it changed and put it in the matching heap.
fn refresh(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    planned: &mut BinaryHeap<HeapEntry>,
    measured: &mut BinaryHeap<HeapEntry>,
    id: usize,
) {
    let weight = weight_of(weights, id);
    let Some(next) = candidate(&cursors[id], weight) else {
        return;
    };
    let entry = HeapEntry {
        key: next.key,
        rate: next.rate,
        action: next.action,
        id,
    };
    if next.action.is_some() {
        planned.push(entry);
    } else {
        measured.push(entry);
    }
}

/// Shared selection state: exact cap, depth mode, and near-cap failure count.
struct SelectionState {
    cap: usize,
    /// Zero estimated lambda: every plane is predicted to fit, so the
    /// original complete-depth behavior (including zero-gain closing passes)
    /// is preserved.
    unconstrained: bool,
    /// Failed measured entries since the last successful commit.  Planned
    /// batches open cursors but spend no bytes, so they do not reset this.
    failed_since_commit: usize,
}

/// Outcome of pricing one measured candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MeasuredStep {
    /// The endpoint was committed and the block re-ranked.
    Committed,
    /// Every endpoint of the block failed the exact cap; it was dropped.
    Failed,
    /// The near-cap failure guard says the selection must stop.
    Stop,
}

/// Price and commit the highest measured candidate.
fn select_measured(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    packets: &mut FrontierPackets,
    measured: &mut BinaryHeap<HeapEntry>,
    planned: &mut BinaryHeap<HeapEntry>,
    state: &mut SelectionState,
) -> MeasuredStep {
    let entry = measured.pop().expect("peeked");
    let id = entry.id;
    let weight = weight_of(weights, id);
    let Some(step) = candidate(&cursors[id], weight) else {
        return MeasuredStep::Failed;
    };

    let (ranked, count) = ranked_endpoints(&cursors[id], weight);
    let next_measured = measured.peek().map_or(f64::NEG_INFINITY, |entry| entry.key);
    let mut committed = commit_primary(cursors, packets, id, step, state);
    if !committed {
        committed = try_commit_fallback(
            cursors,
            packets,
            id,
            step,
            &ranked[..count],
            next_measured,
            state,
        );
    }

    if committed {
        state.failed_since_commit = 0;
        refresh(cursors, weights, planned, measured, id);
        return MeasuredStep::Committed;
    }
    // Deliberate drop: every endpoint of this block failed the exact cap.
    // Retrying each failed candidate is quadratic; the only way one could fit
    // later is a single-byte decrease in an exact FLUSH length, which we do
    // not chase.  Near the cap, stop after a bounded run of failures instead.
    state.failed_since_commit += 1;
    if state.failed_since_commit >= NEAR_CAP_FAILURES
        && state.cap.saturating_sub(packets.payload_upper_bound()) <= NEAR_CAP_SLACK
        && state.cap.saturating_sub(packets.payload_len()) <= NEAR_CAP_SLACK
    {
        MeasuredStep::Stop
    } else {
        MeasuredStep::Failed
    }
}

/// Commit the chosen endpoint only when it carries measured value.
///
/// A priced endpoint with zero marginal distortion and no positive composite
/// would spend bytes for nothing.  The composite exception is deliberate: a
/// tail key above the measured SP key represents a priced next-plane unlock,
/// so it is still an activation with measured anchor, never a forecast alone.
fn commit_primary(
    cursors: &mut [BlockCursor<'_>],
    packets: &mut FrontierPackets,
    id: usize,
    step: Candidate,
    state: &SelectionState,
) -> bool {
    let Some(choice) = step.choice else {
        return false;
    };
    let free = choice.bytes <= cursors[id].selected().bytes;
    if !free && step.key <= 0.0 && !state.unconstrained {
        return false;
    }
    if !packets.try_set(id, choice, state.cap) {
        return false;
    }
    cursors[id].commit(choice.passes);
    true
}

/// Try the remaining endpoints of one pending plane, weakest last, keeping a
/// floor against the next measured candidate.
fn try_commit_fallback(
    cursors: &mut [BlockCursor<'_>],
    packets: &mut FrontierPackets,
    id: usize,
    step: Candidate,
    ranked: &[(PassPoint, f64)],
    next_measured: f64,
    state: &SelectionState,
) -> bool {
    let selected = cursors[id].selected();
    for &(point, score) in ranked {
        if step
            .choice
            .is_some_and(|choice| choice.passes == point.passes)
        {
            continue;
        }
        let free = point.bytes <= selected.bytes;
        let unlocks = next_plane_after(&cursors[id], point).is_some();
        let competitive = score >= COMPETITIVE_FRACTION * next_measured;
        if !free && !competitive {
            continue;
        }
        if !free && !unlocks && step.key <= 0.0 {
            continue;
        }
        let choice = BlockChoice {
            passes: point.passes,
            bytes: point.bytes,
        };
        if packets.try_set(id, choice, state.cap) {
            cursors[id].commit(point.passes);
            return true;
        }
    }
    false
}

/// Endpoints of the current plane, ranked by marginal slope with a
/// longer-prefix tie-break.
fn ranked_endpoints(cursor: &BlockCursor<'_>, weight: f64) -> ([(PassPoint, f64); 3], usize) {
    let selected = cursor.selected();
    let mut ranked = [(PassPoint::default(), 0.0f64); 3];
    let mut count = 0;
    for &point in cursor.pending() {
        if count == ranked.len() {
            break;
        }
        ranked[count] = (point, endpoint_score(point, selected, weight));
        count += 1;
    }
    for i in 1..count {
        let mut j = i;
        while j > 0 && score_better(ranked[j].1, ranked[j].0, ranked[j - 1].1, ranked[j - 1].0) {
            ranked.swap(j, j - 1);
            j -= 1;
        }
    }
    (ranked, count)
}

/// Advance a batch of planned entries and re-price them.  Returns `false`
/// when no planned entry remains.
fn open_planned_batch(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    packets: &mut FrontierPackets,
    planned: &mut BinaryHeap<HeapEntry>,
    measured: &mut BinaryHeap<HeapEntry>,
    group: &mut Vec<HeapEntry>,
    state: &mut SelectionState,
) -> bool {
    let Some(top) = planned.pop() else {
        return false;
    };
    let remaining = state.cap.saturating_sub(packets.payload_upper_bound());
    gather_group(
        group,
        planned,
        top,
        remaining,
        planned_group_limit(cursors.len()),
    );
    defer_topup(cursors, weights, packets, planned, measured, group, state);

    // Advance the whole optimistic group in parallel on the current pool.
    // The recursive split carves disjoint mutable borrows without any
    // whole-array scan or per-batch allocation; bytes are independent of
    // the worker count.
    group.sort_unstable_by_key(|entry| entry.id);
    advance_group(cursors, group, 0);

    for entry in group.iter() {
        refresh(cursors, weights, planned, measured, entry.id);
    }
    true
}

/// Fill `group` from the planned frontier, starting with `top`.
fn gather_group(
    group: &mut Vec<HeapEntry>,
    planned: &mut BinaryHeap<HeapEntry>,
    top: HeapEntry,
    remaining: usize,
    group_limit: usize,
) {
    group.clear();
    group.push(top);
    if remaining <= MIN_PLANNED_SLACK {
        return;
    }

    let floor = top.key * PREOPEN_FRACTION;
    // Near the cap, opening the full minimum batch wastes MQ work that the
    // remaining rate cannot pay for.  Apply the rate guard from the first
    // candidate after the winner instead; the winner is always admitted.
    let min_batch = if remaining <= TIGHT_PLANNED_SLACK {
        1
    } else {
        MIN_PLANNED_BATCH
    };
    let mut predicted = top.rate;
    while group.len() < group_limit {
        let Some(next) = planned.peek().copied() else {
            break;
        };
        if key_cmp(next.key, floor) == Ordering::Less {
            break;
        }
        if group.len() >= min_batch && predicted + next.rate > remaining as f64 {
            break;
        }
        predicted += next.rate;
        group.push(planned.pop().expect("peeked"));
    }
}

/// Reserve a small planned batch and keep it fed by spending measured winners
/// until it is wide enough for parallel dispatch.
///
/// Both heaps hold at most one entry per block, and every pop refreshes the
/// touched block exactly once, so a cursor never appears twice or in both.
fn defer_topup(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    packets: &mut FrontierPackets,
    planned: &mut BinaryHeap<HeapEntry>,
    measured: &mut BinaryHeap<HeapEntry>,
    group: &mut Vec<HeapEntry>,
    state: &mut SelectionState,
) {
    let initial = measured.peek().map(|entry| entry.key);
    let floor = initial.map_or(f64::NEG_INFINITY, |key| key * DEFER_FLOOR);
    let mut spent = 0usize;
    while group.len() < DEFER_GROUP {
        // Approximate expected cost of the reserved group against real slack.
        let predicted: f64 = group.iter().map(|entry| entry.rate).sum();
        let slack = state.cap.saturating_sub(packets.payload_upper_bound()) as f64;
        if slack <= DEFER_RESERVE + DEFER_SAFETY * predicted {
            break;
        }
        let planned_top = planned.peek().map(|entry| entry.key);
        let measured_top = measured.peek().map(|entry| entry.key);
        // Mirror the outer loop: measured wins ties.
        let take_planned = match (planned_top, measured_top) {
            (Some(planned), Some(measured)) => planned > measured,
            (Some(_), None) => true,
            _ => false,
        };
        if take_planned {
            group.push(planned.pop().expect("peeked"));
            continue;
        }
        // Quality guard: stop once the measured frontier craters, and cap the
        // extra measured spend per batch.
        let Some(measured_key) = measured_top else {
            break;
        };
        if measured_key < floor || spent >= DEFER_MEASURED {
            break;
        }
        let before = group.len();
        match select_measured(cursors, weights, packets, measured, planned, state) {
            MeasuredStep::Committed => {
                spent += 1;
                // No planned competition surfaced: more measured work cannot
                // widen the group, so do not drain it.
                if group.len() == before && planned.peek().is_none() {
                    break;
                }
            }
            MeasuredStep::Failed => {}
            MeasuredStep::Stop => break,
        }
    }
}

/// What the planned heap should do to a block when its entry is activated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlanAction {
    /// Encode one complete plane.
    Plane,
    /// Encode only the significance pass of a dense plane.
    Significance,
    /// Append MR and cleanup to an unfinished SP tail.
    Tail,
}

/// A ranked next step for one block.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    key: f64,
    /// Body-plus-header bytes backing `key`, used to bound an optimistic batch.
    rate: f64,
    /// The step costs no payload bytes (a zero-length pass or an empty plane),
    /// so it may be taken purely to unlock the next plane.
    free: bool,
    /// `Some` for a measured pending endpoint, `None` for an unopened plane.
    choice: Option<BlockChoice>,
    /// Planned work to perform; `None` means the entry belongs in the
    /// measured heap.
    action: Option<PlanAction>,
}

fn candidate(cursor: &BlockCursor<'_>, weight: f64) -> Option<Candidate> {
    let selected = cursor.selected();
    let pending = cursor.pending();

    // An unfinished SP tail is priced from the measured SP endpoint plus the
    // cursor's own tail estimate.  The next-plane unlock projection below
    // assumes a complete plane and must not run here.
    if let Some((tail_distortion, tail_bytes)) = cursor.tail_estimate() {
        let tail_distortion = finite_non_negative(tail_distortion);
        let tail_bytes = finite_non_negative(tail_bytes);
        if let Some(&sp) = pending.last() {
            let sp_gain = (sp.distortion - selected.distortion).max(0.0) * weight;
            let allowance = if selected.passes == 0 && sp.passes > 0 {
                FIRST_INCLUSION_HEADER_BYTES
            } else {
                0.0
            };
            let sp_rate = sp.bytes.saturating_sub(selected.bytes) as f64 + allowance;
            let sp_key = slope(sp_gain, sp_rate);
            let composite = slope(sp_gain + tail_distortion * weight, sp_rate + tail_bytes);
            if key_cmp(composite, sp_key) == Ordering::Greater {
                return Some(Candidate {
                    key: composite,
                    rate: sp_rate + tail_bytes,
                    free: sp.bytes <= selected.bytes && tail_bytes <= 0.0,
                    choice: Some(BlockChoice {
                        passes: sp.passes,
                        bytes: sp.bytes,
                    }),
                    action: Some(PlanAction::Tail),
                });
            }
            // A steep SP wins outright: price it in the measured heap and do
            // not project the tail into another bitplane yet.
            return Some(Candidate {
                key: sp_key,
                rate: sp_rate,
                free: sp.bytes <= selected.bytes,
                choice: Some(BlockChoice {
                    passes: sp.passes,
                    bytes: sp.bytes,
                }),
                action: None,
            });
        }
        // SP is committed; the remaining MR/CL tail is planned work.
        return Some(Candidate {
            key: slope(tail_distortion * weight, tail_bytes),
            rate: tail_bytes,
            free: tail_bytes <= 0.0,
            choice: None,
            action: Some(PlanAction::Tail),
        });
    }

    if pending.is_empty() {
        let bp = cursor.next_plane()?;
        let (key, rate) = optimistic_plane(cursor, bp, weight);
        let dense = cursor.significant_before(bp).saturating_mul(128) >= cursor.samples();
        return Some(Candidate {
            key,
            rate,
            free: rate <= 0.0,
            choice: None,
            action: Some(if dense {
                PlanAction::Significance
            } else {
                PlanAction::Plane
            }),
        });
    }

    let mut best: Option<Candidate> = None;
    for &point in pending {
        let entry = Candidate {
            key: endpoint_score(point, selected, weight),
            rate: point.bytes.saturating_sub(selected.bytes) as f64,
            free: point.bytes <= selected.bytes,
            choice: Some(BlockChoice {
                passes: point.passes,
                bytes: point.bytes,
            }),
            action: None,
        };
        if best.is_none_or(|current| candidate_better(&entry, &current)) {
            best = Some(entry);
        }
    }

    // Non-convex planes can end on a slim or zero-gain cleanup pass while the
    // next plane is very valuable.  Rank the final pending pass by the slope
    // of the tail plus the next plane, so the tail is committed to unlock it.
    if let Some(&last) = pending.last()
        && let Some(tail) = tail_candidate(cursor, selected, last, weight)
    {
        best = Some(prefer_tail(best, tail));
    }
    best
}

/// Prefer the projected tail on a tie only when it is free; otherwise keep a
/// stronger measured endpoint.
fn prefer_tail(current: Option<Candidate>, tail: Candidate) -> Candidate {
    match current {
        None => tail,
        Some(current) if tail.free => Candidate {
            key: current.key.max(tail.key),
            ..tail
        },
        Some(current) if key_cmp(tail.key, current.key) == Ordering::Greater => tail,
        Some(current) => current,
    }
}

/// The final pending endpoint scored together with the estimated next plane.
fn tail_candidate(
    cursor: &BlockCursor<'_>,
    selected: PassPoint,
    last: PassPoint,
    weight: f64,
) -> Option<Candidate> {
    let next_bp = next_plane_after(cursor, last)?;
    let (next_distortion, next_bytes) = cursor.estimate(next_bp);
    let (next_significance, next_significance_bytes) = cursor.estimate_significance(next_bp);
    let tail_distortion = (last.distortion - selected.distortion).max(0.0);
    let tail_bytes = last.bytes.saturating_sub(selected.bytes) as f64;
    let allowance = if selected.passes == 0 {
        FIRST_INCLUSION_HEADER_BYTES
    } else {
        0.0
    };
    let whole_rate = tail_bytes + finite_non_negative(next_bytes) + allowance;
    let whole = slope(
        (tail_distortion + TAIL_GAIN_BIAS * finite_non_negative(next_distortion)) * weight,
        whole_rate,
    );
    let significance_rate = tail_bytes + finite_non_negative(next_significance_bytes) + allowance;
    let significance = slope(
        (tail_distortion + TAIL_GAIN_BIAS * finite_non_negative(next_significance)) * weight,
        significance_rate,
    );
    let (key, rate) = if key_cmp(significance, whole) == Ordering::Greater {
        (significance, significance_rate)
    } else {
        (whole, whole_rate)
    };
    Some(Candidate {
        key,
        rate,
        free: last.bytes <= selected.bytes,
        choice: Some(BlockChoice {
            passes: last.passes,
            bytes: last.bytes,
        }),
        action: None,
    })
}

/// Plane after the one whose last endpoint is `last`.
///
/// A code block codes one cleanup pass on its most significant plane and
/// three passes (SP, MR, cleanup) on every later plane, so the completed
/// plane count is `ceil((passes - 1) / 3)`.
fn next_plane_after(cursor: &BlockCursor<'_>, last: PassPoint) -> Option<u8> {
    let magnitude = cursor.magnitude_bitplanes();
    if magnitude == 0 || magnitude > 31 || last.passes == 0 {
        return None;
    }
    let completed = (u32::from(last.passes) + 1) / 3; // ceil((passes-1)/3)
    let current = u32::from(magnitude - 1).checked_sub(completed)?;
    u8::try_from(current.checked_sub(1)?).ok()
}

fn candidate_better(a: &Candidate, b: &Candidate) -> bool {
    match key_cmp(a.key, b.key) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match (a.choice, b.choice) {
            (Some(x), Some(y)) => {
                x.passes > y.passes || (x.passes == y.passes && x.bytes < y.bytes)
            }
            // An exactly priced endpoint is preferred over an estimate.
            (Some(_), None) => true,
            (None, _) => false,
        },
    }
}

/// Whether few coefficients are significant before `bp`, so the histogram
/// model is likely to under-predict the next plane.
fn sparse_prior(cursor: &BlockCursor<'_>, bp: u8) -> bool {
    cursor.significant_before(bp).saturating_mul(16) <= cursor.samples()
}

/// Best optimistic slope for an unopened plane: the larger of the whole-plane
/// and significance-only models, biased upward.
///
/// Returns the key together with the body-plus-header rate backing it, so the
/// caller can tell a genuinely free step from a merely cheap one.
fn optimistic_plane(cursor: &BlockCursor<'_>, bp: u8, weight: f64) -> (f64, f64) {
    let header = if cursor.selected().passes == 0 {
        FIRST_INCLUSION_HEADER_BYTES
    } else {
        0.0
    };
    let (whole_distortion, whole_bytes) = cursor.estimate(bp);
    let (significance_distortion, significance_bytes) = cursor.estimate_significance(bp);

    let whole_rate = finite_non_negative(whole_bytes) + header;
    let significance_rate = finite_non_negative(significance_bytes) + header;
    let whole = slope(finite_non_negative(whole_distortion) * weight, whole_rate);
    let significance = slope(
        finite_non_negative(significance_distortion) * weight,
        significance_rate,
    );
    // Sparse texture clusters make the histogram model under-predict badly
    // until more coefficients become significant; only bias the starting key.
    let sparse = sparse_prior(cursor, bp);
    let (whole_bias, significance_bias) = if sparse {
        (SPARSE_WHOLE_BIAS, SPARSE_SIGNIFICANCE_BIAS)
    } else {
        (WHOLE_BIAS, SIGNIFICANCE_BIAS)
    };
    // Skeptical combination: the significance model omits refinement work, so
    // trust it less than the whole-plane model.
    let whole = whole * whole_bias;
    let significance = significance * significance_bias;
    if key_cmp(significance, whole) == Ordering::Greater {
        (significance, significance_rate)
    } else {
        (whole, whole_rate)
    }
}

fn endpoint_score(point: PassPoint, selected: PassPoint, weight: f64) -> f64 {
    let gain = (point.distortion - selected.distortion).max(0.0) * weight;
    let rate = point.bytes.saturating_sub(selected.bytes) as f64
        + if selected.passes == 0 && point.passes > 0 {
            FIRST_INCLUSION_HEADER_BYTES
        } else {
            0.0
        };
    slope(gain, rate)
}

fn score_better(score: f64, point: PassPoint, other: f64, other_point: PassPoint) -> bool {
    match key_cmp(score, other) {
        Ordering::Greater => true,
        Ordering::Less => false,
        // Same marginal value: prefer the longer prefix (it can only lower
        // distortion further).
        Ordering::Equal => point.passes > other_point.passes,
    }
}

/// Advance every cursor named by the ascending `ids` in parallel.
///
/// Same allocation-free recursive split as [`advance_group`], for the prefix
/// where every entry takes one complete plane.
fn advance_plane_group(cursors: &mut [BlockCursor<'_>], ids: &[usize], offset: usize) {
    debug_assert!(
        ids.windows(2).all(|pair| pair[0] < pair[1]),
        "prefix group ids must be sorted and unique"
    );
    debug_assert!(ids.iter().all(|id| *id >= offset));
    match ids {
        [] => {}
        [id] => {
            let index = id - offset;
            if let Some(cursor) = cursors.get_mut(index) {
                cursor.advance();
            }
        }
        _ => {
            let middle = ids.len() / 2;
            let split = ids[middle];
            let (left, right) = cursors.split_at_mut(split - offset);
            let (left_ids, right_ids) = ids.split_at(middle);
            rayon::join(
                || advance_plane_group(left, left_ids, offset),
                || advance_plane_group(right, right_ids, split),
            );
        }
    }
}

/// Conservative payload ceiling for prefix batches: three quarters of `cap`.
fn prefix_cap(cap: usize) -> usize {
    cap - cap / 4
}

/// Adaptive optimistic batch size: larger images keep more workers fed.
fn planned_group_limit(block_count: usize) -> usize {
    (block_count / 16).clamp(40, 512)
}

/// Advance every cursor named by the ascending `entries` in parallel.
///
/// `offset` is the absolute index of `cursors[0]`.  Recursive `split_at_mut`
/// gives disjoint borrows with no whole-array scan and no allocation.
fn advance_group(cursors: &mut [BlockCursor<'_>], entries: &[HeapEntry], offset: usize) {
    debug_assert!(
        entries.windows(2).all(|pair| pair[0].id < pair[1].id),
        "planned group ids must be sorted and unique"
    );
    debug_assert!(entries.iter().all(|entry| entry.id >= offset));
    match entries {
        [] => {}
        [entry] => {
            let index = entry.id - offset;
            if let Some(cursor) = cursors.get_mut(index) {
                match entry.action {
                    Some(PlanAction::Tail) => cursor.advance_tail(),
                    Some(PlanAction::Significance) => cursor.advance_significance(),
                    _ => cursor.advance(),
                }
            }
        }
        _ => {
            let middle = entries.len() / 2;
            let split = entries[middle].id;
            let (left, right) = cursors.split_at_mut(split - offset);
            let (left_entries, right_entries) = entries.split_at(middle);
            rayon::join(
                || advance_group(left, left_entries, offset),
                || advance_group(right, right_entries, split),
            );
        }
    }
}

/// Conservative high-lambda opening of the most promising planes.
///
/// Each round opens one plane per eligible block, advances those planes in
/// parallel (independent cursors, caller's rayon pool), then batches the
/// measured endpoints through the exact packet transaction.  `opened` is
/// always in ascending block-id order, so batching and commits are identical
/// for any worker count.
fn prefix_phase(
    cursors: &mut [BlockCursor<'_>],
    weights: &[f64],
    packets: &mut FrontierPackets,
    cap: usize,
    lambda: f64,
) {
    let threshold = if lambda.is_finite() {
        (lambda * PREFIX_SAFETY).max(0.0)
    } else {
        f64::INFINITY
    };
    // The prefix is deliberately capped below the real payload budget: its
    // estimates are only hints, so leave the remainder to the measured heap.
    let batch_cap = prefix_cap(cap);
    let mut opened: Vec<usize> = Vec::new();
    let mut proposals: Vec<(usize, BlockChoice)> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    let mut next_active: Vec<usize> = Vec::new();

    for (id, cursor) in cursors.iter().enumerate() {
        if cursor.pending().is_empty() && cursor.next_plane().is_some() {
            active.push(id);
        }
    }

    while !active.is_empty() {
        opened.clear();
        // The upper bound is O(1); only synchronize exact prices when it says
        // the conservative cap is already reached.
        let full = packets.payload_upper_bound() >= batch_cap && packets.payload_len() >= batch_cap;
        for &id in &active {
            let cursor = &cursors[id];
            let Some(bp) = cursor.next_plane() else {
                continue;
            };
            let (key, _) = optimistic_plane(cursor, bp, weight_of(weights, id));
            if key > 0.0 && key >= threshold && (!full || key.is_infinite()) {
                opened.push(id);
            }
        }
        if opened.is_empty() {
            break;
        }

        advance_plane_group(cursors, &opened, 0);

        proposals.clear();
        for &id in &opened {
            if let Some(choice) = convex_choice(&cursors[id], weight_of(weights, id), threshold) {
                proposals.push((id, choice));
            }
        }
        if proposals.is_empty() {
            break;
        }
        if !packets.try_batch(&proposals, batch_cap) {
            // Stop at the first rejection: pending endpoints are left exactly
            // where they are and compete later at the full cap.
            return;
        }
        for &(id, choice) in &proposals {
            cursors[id].commit(choice.passes);
        }

        next_active.clear();
        for &id in &opened {
            if cursors[id].pending().is_empty() && cursors[id].next_plane().is_some() {
                next_active.push(id);
            }
        }
        std::mem::swap(&mut active, &mut next_active);
    }
}

/// Convex endpoint score, guarding `0 * infinity` when lambda overflows.
fn convex_score(gain: f64, rate: f64, lambda: f64) -> f64 {
    if rate <= 0.0 {
        gain
    } else {
        gain - lambda * rate
    }
}

/// Best convex endpoint of the current plane: maximize
/// `weight * cumulative gain - lambda * rate increment`.
fn convex_choice(cursor: &BlockCursor<'_>, weight: f64, lambda: f64) -> Option<BlockChoice> {
    let selected = cursor.selected();
    let mut best: Option<(f64, BlockChoice)> = None;
    for &point in cursor.pending() {
        let gain = (point.distortion - selected.distortion).max(0.0) * weight;
        let rate = point.bytes.saturating_sub(selected.bytes) as f64
            + if selected.passes == 0 && point.passes > 0 {
                FIRST_INCLUSION_HEADER_BYTES
            } else {
                0.0
            };
        // Avoid `0 * infinity` when the lambda estimate overflows.
        let score = convex_score(gain, rate, lambda);
        let choice = BlockChoice {
            passes: point.passes,
            bytes: point.bytes,
        };
        let better = match best {
            None => true,
            Some((best_score, best_choice)) => match key_cmp(score, best_score) {
                Ordering::Greater => true,
                Ordering::Equal => choice.passes > best_choice.passes,
                Ordering::Less => false,
            },
        };
        if better {
            best = Some((score, choice));
        }
    }

    best.filter(|&(score, _)| score > 0.0)
        .map(|(_, choice)| choice)
}

/// Coarse log-histogram lambda: the slope at which roughly
/// [`BUDGET_TARGET`] of the predicted payload would be spent.
///
/// Every `(block, plane)` estimate is evaluated exactly once: the histogram
/// only keeps per-octave byte sums, so scratch stays constant regardless of
/// image size.
fn estimate_lambda(cursors: &[BlockCursor<'_>], weights: &[f64], budget: usize) -> f64 {
    if budget == 0 {
        return f64::INFINITY;
    }
    let mut histogram = [0.0f64; LAMBDA_BINS];
    let mut total = 0.0f64;
    for (id, cursor) in cursors.iter().enumerate() {
        let weight = weight_of(weights, id);
        if weight <= 0.0 {
            continue;
        }
        let planes = cursor.magnitude_bitplanes();
        if planes == 0 || planes > 31 {
            continue;
        }
        for bp in 0..planes {
            let (distortion, bytes) = cursor.estimate(bp);
            let gain = finite_non_negative(distortion) * weight;
            let rate = finite_non_negative(bytes);
            if gain <= 0.0 || rate <= 0.0 {
                continue;
            }
            let exponent = (gain / rate).log2().floor();
            let exponent = if exponent.is_finite() {
                (exponent as i32).clamp(-LAMBDA_BIAS, LAMBDA_BINS as i32 - LAMBDA_BIAS - 1)
            } else {
                LAMBDA_BINS as i32 - LAMBDA_BIAS - 1
            };
            histogram[(exponent + LAMBDA_BIAS) as usize] += rate;
            total += rate;
        }
    }

    let target = budget as f64 * BUDGET_TARGET;
    if total <= target {
        return 0.0;
    }
    let mut accumulated = 0.0;
    for index in (0..LAMBDA_BINS).rev() {
        accumulated += histogram[index];
        if accumulated >= target {
            return 2f64.powi(index as i32 - LAMBDA_BIAS);
        }
    }
    0.0
}

fn weight_of(weights: &[f64], id: usize) -> f64 {
    match weights.get(id) {
        Some(&weight) if weight.is_finite() && weight > 0.0 => weight,
        _ => 0.0,
    }
}

fn finite_non_negative(value: f64) -> f64 {
    if value.is_nan() || value <= 0.0 {
        0.0
    } else if value.is_infinite() {
        f64::MAX
    } else {
        value
    }
}

fn slope(gain: f64, rate: f64) -> f64 {
    let gain = finite_non_negative(gain);
    let rate = finite_non_negative(rate);
    if gain <= 0.0 {
        0.0
    } else if rate <= 0.0 {
        f64::INFINITY
    } else {
        gain / rate
    }
}

/// Total order on keys with NaN ranked last, so the heap can never loop on an
/// incomparable value.
fn key_cmp(a: f64, b: f64) -> Ordering {
    let a = if a.is_nan() { f64::NEG_INFINITY } else { a };
    let b = if b.is_nan() { f64::NEG_INFINITY } else { b };
    a.total_cmp(&b)
}

/// Max-heap entry: higher key first, then the lower block id for
/// determinism.
#[derive(Clone, Copy)]
struct HeapEntry {
    key: f64,
    /// Body-plus-header bytes backing `key`; only the planned batch uses it.
    rate: f64,
    /// Planned action; `None` for a measured endpoint.
    action: Option<PlanAction>,
    id: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        key_cmp(self.key, other.key).then_with(|| other.id.cmp(&self.id))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests;
