use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::*;
use crate::encode::backend::native::t2::{FrontierBand, FrontierPackets};
use crate::plan::{BandOrientation, ProgressionOrder};
use crate::tiling::CodeBlockRect;

const WIDTH: usize = 8;
const HEIGHT: usize = 8;
const MAX_BITPLANES: u8 = 8;

fn rect(width: u32, height: u32) -> CodeBlockRect {
    CodeBlockRect {
        block_id: 0,
        tile_index: 0,
        component: 0,
        resolution: 0,
        band: BandOrientation::Ll,
        precinct_index: 0,
        x0: 0,
        y0: 0,
        x1: width,
        y1: height,
    }
}

/// A small deterministic block with a mixture of zeros, small and larger
/// magnitudes, staying below 2^7 so `max_bitplanes = 8` leaves room.
fn block_plane(seed: u64) -> Vec<i32> {
    let mut state = seed.wrapping_mul(2).wrapping_add(1);
    let mut plane = Vec::with_capacity(WIDTH * HEIGHT);
    for index in 0..WIDTH * HEIGHT {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let value = ((state >> 33) as i32 & 0x3f) - 32;
        plane.push(if value == 0 { index as i32 - 20 } else { value });
    }
    plane
}

fn cursors(planes: &[Vec<i32>]) -> Vec<BlockCursor<'_>> {
    cursors_with_max(planes, MAX_BITPLANES)
}

fn cursors_with_max(planes: &[Vec<i32>], max_bitplanes: u8) -> Vec<BlockCursor<'_>> {
    planes
        .iter()
        .map(|plane| {
            BlockCursor::new(
                plane,
                WIDTH,
                rect(WIDTH as u32, HEIGHT as u32),
                max_bitplanes,
            )
        })
        .collect()
}

fn packets(cursors: &[BlockCursor<'_>]) -> FrontierPackets {
    let blocks = cursors
        .iter()
        .map(|cursor| (0, cursor.zero_bitplanes()))
        .collect();
    FrontierPackets::new(
        vec![vec![FrontierBand {
            resolution: 0,
            blocks,
        }]],
        ProgressionOrder::Lrcp,
    )
}

fn run(planes: &[Vec<i32>], weights: &[f64], cap: usize) -> (Vec<BlockChoice>, usize) {
    let mut cursors = cursors(planes);
    let mut packets = packets(&cursors);
    allocate(&mut cursors, weights, &mut packets, cap).expect("allocation");
    (packets.choices().to_vec(), packets.payload_len())
}

fn empty_payload(planes: &[Vec<i32>]) -> usize {
    let cursors = cursors(planes);
    packets(&cursors).payload_len()
}

#[test]
fn all_zero_block_stays_default() {
    let planes = vec![vec![0i32; WIDTH * HEIGHT]];
    let (choices, payload) = run(&planes, &[1.0], 1 << 20);
    assert_eq!(choices, vec![BlockChoice::default()]);
    assert!(payload <= 1 << 20);
}

#[test]
fn unavailable_extreme_block_stays_default() {
    let mut plane = vec![0i32; WIDTH * HEIGHT];
    plane[0] = i32::MIN;
    let (choices, _) = run(&[plane], &[1.0], 1 << 20);
    assert_eq!(choices, vec![BlockChoice::default()]);
}

#[test]
fn zero_weight_block_is_not_coded() {
    let planes = vec![block_plane(9)];
    let (choices, _) = run(&planes, &[0.0], 1 << 20);
    assert_eq!(choices, vec![BlockChoice::default()]);
}

#[test]
fn generous_budget_codes_something() {
    let planes = vec![block_plane(5)];
    let (choices, payload) = run(&planes, &[1.0], 1 << 20);
    assert!(choices[0].passes > 0);
    assert!(payload <= 1 << 20);
}

#[test]
fn sparse_block_is_handled() {
    let mut plane = vec![0i32; WIDTH * HEIGHT];
    plane[0] = 1;
    let (choices, payload) = run(&[plane], &[1.0], 1 << 20);
    assert!(choices[0].passes > 0);
    assert!(payload <= 1 << 20);
}

#[test]
fn allocation_is_deterministic() {
    let planes = vec![block_plane(1), block_plane(2), block_plane(3)];
    let weights = [1.0, 4.0, 0.5];
    assert_eq!(run(&planes, &weights, 96), run(&planes, &weights, 96));
}

#[test]
fn honors_every_budget_boundary() {
    let planes = vec![block_plane(7), block_plane(11)];
    let weights = [1.0, 2.0];
    let empty = empty_payload(&planes);

    let caps = [
        empty.saturating_sub(1),
        empty,
        empty + 1,
        empty + 8,
        empty + 32,
        256,
        4096,
        1 << 20,
    ];
    for cap in caps {
        let mut cursors = cursors(&planes);
        let mut packets = packets(&cursors);
        let result = allocate(&mut cursors, &weights, &mut packets, cap);
        if cap < empty {
            assert!(result.is_err(), "cap {cap} below empty payload {empty}");
        } else {
            result.expect("cap at or above the empty payload");
            assert!(
                packets.payload_len() <= cap,
                "cap {cap}, payload {}",
                packets.payload_len()
            );
        }
    }
}

#[test]
fn never_exceeds_cap_for_any_small_budget() {
    let planes = vec![block_plane(3), block_plane(4), block_plane(5)];
    let weights = [1.0, 2.0, 0.5];
    let empty = empty_payload(&planes);
    for cap in 0..48 {
        let mut cursors = cursors(&planes);
        let mut packets = packets(&cursors);
        match allocate(&mut cursors, &weights, &mut packets, cap) {
            Ok(()) => assert!(packets.payload_len() <= cap),
            Err(_) => assert!(cap < empty, "unexpected error at cap {cap}"),
        }
    }
}

#[test]
fn lambda_estimation_is_bounded() {
    let planes = vec![block_plane(1), block_plane(2)];
    let cursors = cursors(&planes);
    let weights = [1.0, 1.0];
    let tight = estimate_lambda(&cursors, &weights, 8);
    let loose = estimate_lambda(&cursors, &weights, 1 << 20);
    assert!(tight.is_finite());
    assert_eq!(loose, 0.0);
    assert!(tight >= loose);
}

#[test]
fn heap_orders_by_key_then_id() {
    let entry = |key, rate, id| HeapEntry {
        key,
        rate,
        action: None,
        id,
    };
    let mut heap = BinaryHeap::new();
    heap.push(entry(1.0, 0.0, 3));
    heap.push(entry(2.0, 0.0, 1));
    heap.push(entry(2.0, 0.0, 2));
    assert_eq!(
        heap.pop().map(|entry| (entry.id, entry.key)),
        Some((1, 2.0))
    );
    assert_eq!(
        heap.pop().map(|entry| (entry.id, entry.key)),
        Some((2, 2.0))
    );
    assert_eq!(
        heap.pop().map(|entry| (entry.id, entry.key)),
        Some((3, 1.0))
    );
    heap.push(entry(0.5, 0.0, 0));
    heap.push(entry(3.0, 0.0, 3));
    assert_eq!(
        heap.pop().map(|entry| (entry.id, entry.key)),
        Some((3, 3.0))
    );
    assert_eq!(
        heap.pop().map(|entry| (entry.id, entry.key)),
        Some((0, 0.5))
    );
    assert!(heap.pop().is_none());
}

#[test]
fn measured_frontier_keeps_strong_opportunity_first() {
    let entry = |key, rate, id| HeapEntry {
        key,
        rate,
        action: None,
        id,
    };
    let mut heap = BinaryHeap::new();
    heap.push(entry(0.8, 1.0, 0));
    heap.push(entry(79.0, 8.0, 1));
    assert_eq!(heap.pop().map(|entry| entry.id), Some(1));
}

#[test]
fn nan_keys_sort_last() {
    assert_eq!(key_cmp(f64::NAN, 0.0), Ordering::Less);
    assert_eq!(key_cmp(0.0, f64::NAN), Ordering::Greater);
    assert_eq!(key_cmp(f64::NAN, f64::NAN), Ordering::Equal);
    assert_eq!(key_cmp(f64::INFINITY, f64::MAX), Ordering::Greater);
}

#[test]
fn next_plane_after_spans_pass_groups() {
    let plane = block_plane(1);
    let mut cursor = BlockCursor::new(&plane, WIDTH, rect(WIDTH as u32, HEIGHT as u32), 8);
    let magnitude = cursor.magnitude_bitplanes();
    assert!(magnitude >= 3);
    assert!(cursor.next_plane().is_some());

    cursor.advance();
    let last = *cursor.pending().last().expect("first plane endpoint");
    assert_eq!(last.passes, 1);
    assert_eq!(next_plane_after(&cursor, last), Some(magnitude - 2));

    cursor.commit(last.passes);
    cursor.advance();
    let last = *cursor.pending().last().expect("second plane endpoint");
    assert_eq!(last.passes, 4);
    assert_eq!(next_plane_after(&cursor, last), Some(magnitude - 3));
}

fn structured_plane(kind: usize) -> Vec<i32> {
    let mut plane = vec![0i32; WIDTH * HEIGHT];
    for (index, value) in plane.iter_mut().enumerate() {
        let index = index as i32;
        *value = match kind {
            // Constant and alternating DC-heavy blocks.
            0 => 512,
            1 => {
                if index % 2 == 0 {
                    512
                } else {
                    -512
                }
            }
            // Smooth gradient.
            2 => (index - 32) * 16,
            // Sparse energy with many zeros.
            3 => {
                if index % 5 == 0 {
                    256
                } else {
                    0
                }
            }
            // Quantized magnitudes that skip bit planes, so a zero-gain
            // refinement plane sits above a valuable significance plane.
            4 => [8, 2, 1, 0, 8, 4, 2, 1][index as usize % 8],
            // Higher-entropy structured block.
            _ => ((index * 37) % 97) - 48,
        };
    }
    plane
}

#[test]
fn structured_blocks_do_not_starve() {
    let planes: Vec<Vec<i32>> = (0..10).map(|kind| structured_plane(kind % 6)).collect();
    let weights = [1.0, 2.0, 0.5, 1.0, 4.0, 1.0, 2.0, 0.5, 1.0, 3.0];
    let mut cursors = cursors_with_max(&planes, 12);
    let mut packets = packets(&cursors);
    let cap = 1 << 16;
    allocate(&mut cursors, &weights, &mut packets, cap).expect("allocation");

    assert!(packets.payload_len() <= cap);
    for (id, cursor) in cursors.iter().enumerate() {
        assert!(packets.choices()[id].passes > 0, "block {id} starved");
        assert!(
            cursor.pending().len() <= 3,
            "block {id} has more than one plane pending"
        );
    }
}

#[test]
fn commit_primary_requires_value_or_free_rate() {
    let plane = block_plane(1);
    let mut cursor = BlockCursor::new(&plane, WIDTH, rect(WIDTH as u32, HEIGHT as u32), 8);
    cursor.advance();
    let point = cursor.pending()[0];
    let mut cursors = [cursor];
    let mut packets = packets(&cursors);
    let choice = BlockChoice {
        passes: point.passes,
        bytes: point.bytes,
    };
    let zero_value = Candidate {
        key: 0.0,
        rate: point.bytes as f64,
        free: false,
        choice: Some(choice),
        action: None,
    };
    let constrained = SelectionState {
        cap: 1024,
        unconstrained: false,
        failed_since_commit: 0,
    };
    assert!(!commit_primary(
        &mut cursors,
        &mut packets,
        0,
        zero_value,
        &constrained
    ));
    assert_eq!(cursors[0].selected().passes, 0);
    let unconstrained = SelectionState {
        cap: 1024,
        unconstrained: true,
        failed_since_commit: 0,
    };
    assert!(commit_primary(
        &mut cursors,
        &mut packets,
        0,
        zero_value,
        &unconstrained
    ));
    assert!(cursors[0].selected().passes > 0);
}

#[test]
fn gather_group_tightens_rate_guard_near_cap() {
    let entry = |key: f64, rate: f64, id: usize| HeapEntry {
        key,
        rate,
        action: None,
        id,
    };
    let top = entry(10.0, 100.0, 0);

    let mut planned = BinaryHeap::new();
    for id in 1..40 {
        planned.push(entry(9.0, 100.0, id));
    }
    let mut group = Vec::new();
    gather_group(&mut group, &mut planned, top, |n| n <= 10_000.0, 40);
    assert!(group.len() >= MIN_PLANNED_BATCH);

    // Exactly at the tight boundary the rate guard applies immediately after
    // the winner: 100 (winner) + 100 fits 256, a third 100 does not.
    let mut planned = BinaryHeap::new();
    for id in 1..40 {
        planned.push(entry(9.0, 100.0, id));
    }
    let mut group = Vec::new();
    gather_group(
        &mut group,
        &mut planned,
        top,
        |n| n <= TIGHT_PLANNED_SLACK as f64,
        40,
    );
    assert_eq!(group.len(), 2);

    // One byte above the boundary restores the full minimum batch.
    let mut planned = BinaryHeap::new();
    for id in 1..40 {
        planned.push(entry(9.0, 100.0, id));
    }
    let mut group = Vec::new();
    gather_group(
        &mut group,
        &mut planned,
        top,
        |n| n <= (TIGHT_PLANNED_SLACK + 1) as f64,
        40,
    );
    assert_eq!(group.len(), MIN_PLANNED_BATCH);

    // The winner is admitted even with no residual at all.
    let mut planned = BinaryHeap::new();
    planned.push(entry(9.0, 100.0, 1));
    let mut group = Vec::new();
    gather_group(&mut group, &mut planned, top, |n| n <= 0.0, 40);
    assert_eq!(group.len(), 1);
}

#[test]
fn many_plans_batch_deterministically_within_cap() {
    let planes: Vec<Vec<i32>> = (0..48).map(|seed| block_plane(seed + 1)).collect();
    let weights = [1.0; 48];
    let cap = 512;

    let first = run(&planes, &weights, cap);
    let second = run(&planes, &weights, cap);
    assert_eq!(first, second, "batches must be deterministic");
    assert!(first.1 <= cap);

    let mut cursors = cursors(&planes);
    let mut packets = packets(&cursors);
    allocate(&mut cursors, &weights, &mut packets, cap).expect("allocation");
    for (id, cursor) in cursors.iter().enumerate() {
        // One live priority per block: a block is never committed twice.
        assert_eq!(
            packets.choices()[id].passes,
            cursor.selected().passes,
            "block {id} accounted inconsistently"
        );
    }
}

#[test]
fn prefer_tail_keeps_a_stronger_measured_endpoint() {
    let measured = Candidate {
        key: 10.0,
        rate: 5.0,
        free: false,
        choice: Some(BlockChoice {
            passes: 1,
            bytes: 5,
        }),
        action: None,
    };
    let weak_tail = Candidate {
        key: 3.0,
        rate: 2.0,
        free: false,
        choice: Some(BlockChoice {
            passes: 3,
            bytes: 7,
        }),
        action: None,
    };
    assert_eq!(prefer_tail(Some(measured), weak_tail).key, 10.0);

    let free_tail = Candidate {
        key: 0.0,
        free: true,
        ..weak_tail
    };
    let chosen = prefer_tail(Some(measured), free_tail);
    assert!(chosen.free);
    assert_eq!(chosen.key, 10.0);
}

#[test]
fn optimistic_plane_covers_both_models() {
    let plane = block_plane(2);
    let cursor = BlockCursor::new(&plane, WIDTH, rect(WIDTH as u32, HEIGHT as u32), 8);
    let bp = cursor.magnitude_bitplanes() - 1;
    let weight = 2.0;
    let (key, rate) = optimistic_plane(&cursor, bp, weight);
    let (whole_distortion, whole_bytes) = cursor.estimate(bp);
    let whole = slope(
        finite_non_negative(whole_distortion) * weight,
        finite_non_negative(whole_bytes) + FIRST_INCLUSION_HEADER_BYTES,
    );
    assert!(key >= whole * WHOLE_BIAS - 1e-9);
    assert!(rate >= 0.0 && key.is_finite());
}

#[test]
fn sparse_prior_selects_stronger_bias() {
    let mut sparse_plane = vec![0i32; WIDTH * HEIGHT];
    sparse_plane[0] = 512;
    let sparse_cursor =
        BlockCursor::new(&sparse_plane, WIDTH, rect(WIDTH as u32, HEIGHT as u32), 12);
    let top = sparse_cursor.magnitude_bitplanes() - 1;
    assert!(sparse_prior(&sparse_cursor, top));

    let dense_plane = vec![512i32; WIDTH * HEIGHT];
    let dense_cursor = BlockCursor::new(&dense_plane, WIDTH, rect(WIDTH as u32, HEIGHT as u32), 12);
    let lower = dense_cursor.magnitude_bitplanes() - 2;
    assert!(!sparse_prior(&dense_cursor, lower));
}

#[test]
fn planned_group_limit_scales_with_blocks() {
    assert_eq!(planned_group_limit(0), 40);
    assert_eq!(planned_group_limit(16 * 100), 100);
    assert_eq!(planned_group_limit(1 << 20), 512);
}

#[test]
fn advance_plane_group_advances_exactly_the_ids() {
    let planes: Vec<Vec<i32>> = (0..5).map(|seed| block_plane(seed + 1)).collect();
    let mut cursors = cursors(&planes);
    advance_plane_group(&mut cursors, &[0, 2, 4], 0);
    for (id, cursor) in cursors.iter().enumerate() {
        assert_eq!(cursor.selected().passes, 0);
        let generated = cursor.pending().last().map_or(0, |point| point.passes);
        if [0, 2, 4].contains(&id) {
            assert!(generated > 0, "block {id} was not advanced");
        } else {
            assert_eq!(generated, 0, "block {id} advanced unexpectedly");
        }
    }
}

#[test]
fn dense_plane_stages_significance_then_tail() {
    let plane = vec![512i32; WIDTH * HEIGHT];
    let mut cursor = BlockCursor::new(&plane, WIDTH, rect(WIDTH as u32, HEIGHT as u32), 12);

    cursor.advance();
    let first = *cursor.pending().last().expect("top endpoint");
    cursor.commit(first.passes);

    let bp = cursor.next_plane().expect("second plane");
    assert!(cursor.significant_before(bp).saturating_mul(8) >= cursor.samples());
    let step = candidate(&cursor, 1.0).expect("candidate");
    assert_eq!(step.action, Some(PlanAction::Significance));

    cursor.advance_significance();
    assert!(cursor.tail_estimate().is_some());
    assert!(cursor.next_plane().is_none());
    assert_eq!(cursor.pending().len(), 1);

    // Committing SP leaves an unfinished tail: it must stay classifiable as
    // planned work even though next_plane() is None.
    let sp = cursor.pending()[0];
    cursor.commit(sp.passes);
    assert!(cursor.pending().is_empty());
    let step = candidate(&cursor, 1.0).expect("tail candidate");
    assert_eq!(step.action, Some(PlanAction::Tail));

    cursor.advance_tail();
    assert!(cursor.tail_estimate().is_none());
    assert!(cursor.pending().len() <= 3);
}

#[test]
fn advance_tail_before_sp_commit_keeps_three_pending() {
    let plane = vec![512i32; WIDTH * HEIGHT];
    let mut cursor = BlockCursor::new(&plane, WIDTH, rect(WIDTH as u32, HEIGHT as u32), 12);
    cursor.advance();
    let first = *cursor.pending().last().expect("top endpoint");
    cursor.commit(first.passes);

    cursor.advance_significance();
    assert_eq!(cursor.pending().len(), 1);
    cursor.advance_tail();
    assert!(cursor.tail_estimate().is_none());
    assert_eq!(cursor.pending().len(), 3);
}

#[test]
fn prefix_cap_is_three_quarters() {
    assert_eq!(prefix_cap(100), 75);
    assert_eq!(prefix_cap(4), 3);
    assert_eq!(prefix_cap(1), 1);
    assert_eq!(prefix_cap(0), 0);
}

#[test]
fn prefix_respects_the_hard_cap() {
    let planes: Vec<Vec<i32>> = (0..16).map(|kind| structured_plane(kind % 6)).collect();
    let weights = [1.0; 16];
    let mut cursors = cursors_with_max(&planes, 12);
    let mut packets = packets(&cursors);
    let cap: usize = 300;
    let lambda = estimate_lambda(
        &cursors,
        &weights,
        cap.saturating_sub(packets.payload_len()),
    );
    prefix_phase(&mut cursors, &weights, &mut packets, cap, lambda);
    assert!(
        packets.payload_len() <= prefix_cap(cap),
        "prefix payload {} exceeds hard cap {}",
        packets.payload_len(),
        prefix_cap(cap)
    );
}

#[test]
fn prefix_convex_choice_rejects_nonpositive_scores() {
    let plane = block_plane(1);
    let mut cursor = BlockCursor::new(&plane, WIDTH, rect(WIDTH as u32, HEIGHT as u32), 8);
    cursor.advance();
    assert!(convex_choice(&cursor, 1.0, 1e12).is_none());
}

#[test]
fn prefix_only_opens_above_its_threshold() {
    let planes = vec![
        vec![1i32; WIDTH * HEIGHT],
        vec![2i32; WIDTH * HEIGHT],
        vec![4i32; WIDTH * HEIGHT],
        vec![512i32; WIDTH * HEIGHT],
        vec![-256i32; WIDTH * HEIGHT],
    ];
    let weights = [1.0; 5];
    let mut cursors = cursors_with_max(&planes, 12);
    let lambda = estimate_lambda(&cursors, &weights, 16);
    let threshold = (lambda * PREFIX_SAFETY).max(0.0);
    let initial: Vec<f64> = cursors
        .iter()
        .enumerate()
        .map(|(id, cursor)| {
            let bp = cursor.next_plane().expect("nonzero plane");
            optimistic_plane(cursor, bp, weights[id]).0
        })
        .collect();

    let mut packets = packets(&cursors);
    prefix_phase(&mut cursors, &weights, &mut packets, 4096, lambda);

    for (id, cursor) in cursors.iter().enumerate() {
        if initial[id] < threshold {
            assert_eq!(
                cursor.selected().passes,
                0,
                "block {id} opened below the single prefix threshold"
            );
        }
    }
}

fn run_in_pool(
    threads: usize,
    planes: &[Vec<i32>],
    weights: &[f64],
    cap: usize,
) -> (Vec<BlockChoice>, usize) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool");
    pool.install(|| run(planes, weights, cap))
}

#[test]
fn worker_count_does_not_change_bytes() {
    let planes: Vec<Vec<i32>> = (0..10).map(|seed| block_plane(seed + 11)).collect();
    let weights: Vec<f64> = (0..10).map(|index| 0.5 + index as f64 * 0.5).collect();
    for cap in [empty_payload(&planes), 64, 256, 1024] {
        assert_eq!(
            run_in_pool(1, &planes, &weights, cap),
            run_in_pool(4, &planes, &weights, cap),
            "cap {cap}"
        );
    }
}
