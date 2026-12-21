use super::{GeometrySummary, MULTI_TILE_WORKING_SET_CEILING, Preflight, minimum_packet_bytes};

fn summary(width: u32, height: u32) -> GeometrySummary {
    let mut summary = GeometrySummary::default();
    summary.add_block(width, height).expect("block");
    summary
}

#[test]
fn packed_and_flags_match_the_cursor_buffers() {
    // 64x64: 64 columns of [u32; 4] for 16 rows; flags are 66 * 18 u32 words.
    let full = summary(64, 64);
    assert_eq!(full.samples, 64 * 64);
    assert_eq!(full.packed_bytes, 64 * 16 * 16);
    assert_eq!(full.flags_bytes, 66 * 18 * 4);

    // 1024x4: one stripe row; the two-column border dominates the flags.
    let wide = summary(1024, 4);
    assert_eq!(wide.packed_bytes, 1024 * 16);
    assert_eq!(wide.flags_bytes, 1026 * 3 * 4);

    // Tiny width: the borders, not the samples, set the flag size.
    let tiny = summary(1, 1);
    assert_eq!(tiny.packed_bytes, 16);
    assert_eq!(tiny.flags_bytes, 3 * 3 * 4);
}

#[test]
fn partial_stripes_round_up() {
    assert_eq!(summary(1, 5).packed_bytes, 2 * 16);
    assert_eq!(summary(1, 5).flags_bytes, 3 * (2 + 2) * 4);
}

#[test]
fn estimate_grows_with_tiles_and_blocks() {
    let mut large = GeometrySummary::default();
    large.add_block(4, 4).expect("block");
    large.add_block(4, 4).expect("block");
    let small = summary(4, 4);
    assert!(large.estimate(2, 1024).unwrap() > small.estimate(1, 1024).unwrap());
    assert!(small.estimate(2, 1024).unwrap() > small.estimate(1, 1024).unwrap());
    // MQ capacity is charged with its growth factor.
    assert_eq!(
        small.estimate(1, 0).unwrap() + 2 * 1024,
        small.estimate(1, 1024).unwrap()
    );
}

#[test]
fn many_tiny_tiles_exhaust_the_ceiling() {
    let mut preflight = Preflight::new(1);
    preflight.add_subband(1, 1, 64, 64).expect("subband");
    // Marginal cost of one more simultaneous tiny tile; adding tiles past the
    // ceiling's worth of them must be rejected.
    let one = preflight.upper_bound(0).unwrap();
    let mut two = Preflight::new(2);
    two.add_subband(1, 1, 64, 64).expect("subband");
    let per_extra_tile = two.upper_bound(0).unwrap() - one;
    let tiles = MULTI_TILE_WORKING_SET_CEILING / per_extra_tile + 1;
    let mut many = Preflight::new(tiles);
    many.add_subband(1, 1, 64, 64).expect("subband");
    assert!(
        many.upper_bound(0).unwrap() > MULTI_TILE_WORKING_SET_CEILING,
        "the guard must reject an unbounded number of simultaneous tiny tiles"
    );
}

#[test]
fn estimate_rejects_overflow() {
    let max = GeometrySummary {
        blocks: usize::MAX,
        samples: usize::MAX,
        packed_bytes: usize::MAX,
        flags_bytes: usize::MAX,
    };
    assert_eq!(max.estimate(usize::MAX, usize::MAX), None);
    let mut summary = GeometrySummary::default();
    assert_eq!(summary.add_block(u32::MAX, u32::MAX), None);
}

#[test]
fn preflight_bounds_blocks_by_both_dimensions() {
    // A thin 1024x4 subband with 64x64 blocks needs at most 17 columns and 2
    // rows: the old ceil(samples / block_area) bound was one block.
    let mut thin = Preflight::new(1);
    thin.add_subband(1024, 4, 64, 64).expect("subband");
    // 34 blocks * (2 KiB cursor + 4 KiB lookahead + 64 B packet/tag) + 4 KiB.
    assert_eq!(thin.upper_bound(0), Some(34 * 6_208 + 4_096));

    // An empty subband contributes no blocks.
    let mut empty = Preflight::new(1);
    empty.add_subband(0, 5, 64, 64).expect("subband");
    assert_eq!(empty.upper_bound(0), Some(4_096));
}

#[test]
fn preflight_rejects_overflow() {
    let mut preflight = Preflight::new(usize::MAX);
    preflight
        .add_subband(u32::MAX, u32::MAX, 2, 2)
        .expect("subband");
    assert_eq!(preflight.upper_bound(usize::MAX), None);

    let mut blocks = Preflight::new(1);
    assert_eq!(blocks.add_subband(u32::MAX, u32::MAX, 1, 1), None);
}

#[test]
fn minimum_packet_bytes_counts_empty_headers() {
    // One empty header per (tile, component, resolution).
    assert_eq!(minimum_packet_bytes(4, 3, 3), Some(4 * 3 * 4));
    assert_eq!(minimum_packet_bytes(1, 1, 0), Some(1));
    assert_eq!(minimum_packet_bytes(usize::MAX, 2, 0), None);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn tiled_48mp_fits_multi_tile_ceiling() {
    // 8000x6000 RGB in 2048x2048 tiles (12 tiles, ~35,865 64x64 code blocks)
    // at 1 bpp (~6 MiB payload) should stay on the single-pass multi-tile path.
    let mut summary = GeometrySummary::default();
    for _ in 0..35_865 {
        summary.add_block(64, 64).expect("block");
    }
    let estimate = summary.estimate(12, 6 * 1024 * 1024).expect("estimate");
    assert!(
        estimate <= MULTI_TILE_WORKING_SET_CEILING,
        "48 MP tiled estimate {estimate} exceeded ceiling {MULTI_TILE_WORKING_SET_CEILING}"
    );
}
