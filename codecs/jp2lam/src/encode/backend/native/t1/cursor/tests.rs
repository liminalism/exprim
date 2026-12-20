//! Tests for the lazy Tier-1 cursor against the batch single-segment path.

use super::{BlockCursor, PassPoint};
use crate::encode::backend::native::t1::{
    analyze_codeblock_coefficients, encode_codeblock_styled, sig_mse_delta,
};
use crate::j2k::decode_markers::CodeBlockStyle;
use crate::plan::BandOrientation;
use crate::tiling::CodeBlockRect;

fn assert_point_eq(actual: PassPoint, expected: PassPoint) {
    assert_eq!(actual.passes, expected.passes);
    assert_eq!(actual.bytes, expected.bytes);
    assert_eq!(actual.distortion, expected.distortion);
}

fn assert_points_eq(actual: &[PassPoint], expected: &[PassPoint]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_point_eq(*actual, *expected);
    }
}

fn rect(band: BandOrientation, width: usize, height: usize) -> CodeBlockRect {
    CodeBlockRect {
        block_id: 0,
        tile_index: 0,
        component: 0,
        resolution: 0,
        band,
        precinct_index: 0,
        x0: 0,
        y0: 0,
        x1: width as u32,
        y1: height as u32,
    }
}

fn sample_data(width: usize, height: usize, seed: &mut u32, density: u32) -> Vec<i32> {
    (0..width * height)
        .map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if seed.is_multiple_of(density) {
                ((*seed as i32) >> 16) % 1024
            } else {
                0
            }
        })
        .collect()
}

fn sample_floats(seed: &mut u32, width: usize, height: usize) -> Vec<f32> {
    let mut data = Vec::with_capacity(width * height);
    for _ in 0..width * height {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        if seed.is_multiple_of(7) {
            data.push(0.0);
        } else {
            let unit = (*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            data.push(unit * 2048.0);
        }
    }
    data
}

/// Drive a cursor through every plane, committing each endpoint in order.
fn drive_cursor(mut cursor: BlockCursor<'_>) -> (u8, u8, Vec<PassPoint>, Vec<u8>) {
    let magnitude = cursor.magnitude_bitplanes();
    let zero = cursor.zero_bitplanes();
    let mut points = Vec::new();
    while cursor.next_plane().is_some() {
        cursor.advance();
        let pending: Vec<PassPoint> = cursor.pending().to_vec();
        for point in pending {
            cursor.commit(point.passes);
            points.push(point);
        }
    }
    (magnitude, zero, points, cursor.finish())
}

/// Compare the packed f32 seed with the planar i32 seed for one geometry.
fn check_seed_parity(
    data: &[f32],
    stride: usize,
    geometry: CodeBlockRect,
    max_bitplanes: u8,
    step: f32,
) {
    let rows = data.len() / stride;
    let mut quantized = vec![0i32; data.len()];
    (crate::simd::PRIMITIVES.quant.quantize_f32_rect)(
        data,
        &mut quantized,
        stride,
        0,
        0,
        stride,
        rows,
        step,
    );
    let old = BlockCursor::new(&quantized, stride, geometry, max_bitplanes);
    let fused = BlockCursor::from_quantized_plane(data, stride, geometry, max_bitplanes, step);

    let (old_magnitude, old_zero, old_points, old_payload) = drive_cursor(old);
    let (magnitude, zero, points, payload) = drive_cursor(fused);
    assert_eq!(magnitude, old_magnitude, "{geometry:?} step {step}");
    assert_eq!(zero, old_zero, "{geometry:?} step {step}");
    assert_points_eq(&points, &old_points);
    assert_eq!(payload, old_payload, "{geometry:?} step {step}");
}

fn decode(
    width: usize,
    height: usize,
    band: BandOrientation,
    mb: u8,
    zero_bitplanes: u8,
    passes: u16,
    data: &[u8],
) -> Vec<i32> {
    crate::decode::t1::decode_codeblock(
        width,
        height,
        band,
        mb,
        u32::from(zero_bitplanes),
        u32::from(passes),
        false,
        data,
    )
    .expect("decode prefix")
    .coefficients
}

fn assert_stuffed(bytes: &[u8]) {
    assert_ne!(bytes.last(), Some(&0xff), "terminated segment ends on 0xff");
}

fn check_rect(data: &[i32], width: usize, height: usize, band: BandOrientation, mb: u8) {
    let block = analyze_codeblock_coefficients(0, 0, band, mb, 0, 0, width, height, data.to_vec());
    let batch = encode_codeblock_styled(&block, CodeBlockStyle::default(), true);

    let mut cumulative = Vec::with_capacity(batch.passes.len() + 1);
    cumulative.push(0.0f64);
    for pass in &batch.passes {
        let last = *cumulative.last().unwrap();
        cumulative.push(last + pass.mse_numerator.max(0.0));
    }

    let mut cursor = BlockCursor::new(data, width, rect(band, width, height), mb);
    assert_eq!(cursor.samples(), width * height);
    assert_eq!(cursor.magnitude_bitplanes(), batch.magnitude_bitplanes);
    assert_eq!(cursor.zero_bitplanes(), batch.zero_bitplanes);

    let dense_decode = width * height <= 256;
    let mut endpoint_index = 0usize;
    while let Some(_plane) = cursor.next_plane() {
        cursor.advance();
        assert!(
            cursor.next_plane().is_none(),
            "no new lookahead while endpoints are pending"
        );
        let pending: Vec<PassPoint> = cursor.pending().to_vec();
        assert!(!pending.is_empty(), "an advanced plane exposes endpoints");
        for (index, point) in pending.iter().enumerate() {
            let pass_index = usize::from(point.passes);
            assert!(pass_index <= batch.passes.len());
            assert_eq!(
                point.distortion, cumulative[pass_index],
                "cumulative distortion at pass {pass_index}"
            );

            cursor.commit(point.passes);
            assert_point_eq(cursor.selected(), *point);
            let selected = cursor.selected_payload();
            assert_eq!(point.bytes, selected.len(), "exact checkpoint length");
            assert_stuffed(&selected);

            let decode_here = dense_decode
                || endpoint_index.is_multiple_of(16)
                || pass_index == batch.passes.len();
            if decode_here {
                let expected = decode(
                    width,
                    height,
                    band,
                    mb,
                    batch.zero_bitplanes,
                    point.passes,
                    &batch.payload,
                );
                let actual = decode(
                    width,
                    height,
                    band,
                    mb,
                    batch.zero_bitplanes,
                    point.passes,
                    &selected,
                );
                assert_eq!(actual, expected, "prefix coefficients at pass {pass_index}");
            }

            if index + 1 < pending.len() {
                assert!(
                    cursor.next_plane().is_none(),
                    "still no lookahead after a partial commit"
                );
            }
            endpoint_index += 1;
        }
        if cursor.selected().passes < batch.passes.len() as u16 {
            assert!(
                cursor.next_plane().is_some(),
                "next plane after full commit"
            );
        }
    }

    assert_eq!(cursor.selected().passes, batch.passes.len() as u16);
    let full = cursor.finish();
    assert_eq!(full, batch.payload, "final terminated segment is exact");
    assert_eq!(
        decode(
            width,
            height,
            band,
            mb,
            batch.zero_bitplanes,
            batch.passes.len() as u16,
            &full,
        ),
        data,
        "lossless roundtrip"
    );
}

#[test]
fn cursor_matches_batch_across_shapes_and_orientations() {
    let mut seed = 113u32;
    for band in [
        BandOrientation::Ll,
        BandOrientation::Hl,
        BandOrientation::Lh,
        BandOrientation::Hh,
    ] {
        for (width, height) in [
            (1, 1),
            (1, 7),
            (3, 2),
            (7, 3),
            (8, 4),
            (5, 5),
            (13, 15),
            (64, 64),
        ] {
            for density in [1, 5, 23] {
                let data = sample_data(width, height, &mut seed, density);
                check_rect(&data, width, height, band, 18);
            }
        }
    }
}

#[test]
fn projected_layer_prefixes_decode_like_fresh_termination_at_every_cut() {
    let mut seed = 89723;
    let mut stuffed = 0;
    for band in [
        BandOrientation::Ll,
        BandOrientation::Hl,
        BandOrientation::Hh,
    ] {
        for (width, height, density) in [(3, 5, 5), (13, 15, 1), (19, 8, 3), (16, 16, 1)] {
            let data = sample_data(width, height, &mut seed, density);
            stuffed += check_layer_cuts(&data, width, height, band);
        }
    }
    assert!(
        stuffed > 0,
        "exercise at least one 0xff continuation adjustment"
    );
}

fn check_layer_cuts(data: &[i32], width: usize, height: usize, band: BandOrientation) -> usize {
    let mut stuffed = 0;
    let mut cursor = BlockCursor::new(data, width, rect(band, width, height), 18);
    let zero = cursor.zero_bitplanes();
    let mut earlier: Vec<(usize, u16, Vec<i32>)> = Vec::new();
    while cursor.next_plane().is_some() {
        cursor.advance();
        while let Some(point) = cursor.pending().first().copied() {
            let projection = cursor.layer_projection(point.passes).unwrap();
            let continuation = projection.continuation;
            let ends: Vec<_> = earlier
                .iter()
                .map(|(limit, _, _)| projection.prefix_end(*limit))
                .collect();
            cursor.commit(point.passes);
            let bytes = cursor.selected_payload();
            for ((limit, passes, expected), end) in earlier.iter().zip(ends) {
                stuffed += usize::from(end > *limit);
                let prefix = &bytes[..end];
                assert_stuffed(prefix);
                assert_eq!(
                    &decode(width, height, band, 18, zero, *passes, prefix),
                    expected,
                    "earlier cut {passes}, final cut {}",
                    point.passes
                );
            }
            let expected = decode(width, height, band, 18, zero, point.passes, &bytes);
            earlier.push((continuation, point.passes, expected));
        }
    }
    stuffed
}

#[test]
fn cursor_handles_all_zero_and_sparse_blocks() {
    let band = BandOrientation::Hh;
    let zeros = vec![0i32; 7 * 5];
    let cursor = BlockCursor::new(&zeros, 7, rect(band, 7, 5), 16);
    assert_eq!(cursor.magnitude_bitplanes(), 0);
    assert_eq!(cursor.zero_bitplanes(), 16);
    assert_eq!(cursor.samples(), 35);
    assert_point_eq(cursor.selected(), PassPoint::default());
    assert!(cursor.pending().is_empty());
    assert_eq!(cursor.next_plane(), None);
    assert_eq!(cursor.estimate(0), (0.0, 0.0));
    assert!(cursor.selected_payload().is_empty());
    assert!(cursor.finish().is_empty());

    let mut seed = 7u32;
    for (width, height) in [(1, 1), (4, 4), (9, 6), (32, 32)] {
        let data = sample_data(width, height, &mut seed, 31);
        check_rect(&data, width, height, band, 18);
    }
}

#[test]
fn cursor_estimation_is_finite_and_nonnegative() {
    let mut seed = 991u32;
    for (width, height) in [(1, 1), (3, 2), (7, 3), (16, 10), (64, 64)] {
        let data = sample_data(width, height, &mut seed, 3);
        let cursor = BlockCursor::new(&data, width, rect(BandOrientation::Hl, width, height), 18);
        let top = cursor.magnitude_bitplanes();
        assert!(top > 0);
        for bp in 0..top {
            let (distortion, bytes) = cursor.estimate(bp);
            assert!(distortion.is_finite(), "distortion finite at {bp}");
            assert!(bytes.is_finite(), "bytes finite at {bp}");
            assert!(distortion >= 0.0);
            assert!(bytes >= 0.0);
        }
        assert_eq!(cursor.estimate(top), (0.0, 0.0));
        assert_eq!(cursor.estimate(top + 1), (0.0, 0.0));
    }
}

#[test]
fn estimate_significance_matches_direct_sig_mse_delta() {
    for bp in [0u8, 1, 2, 5, 9] {
        let one = 1u32 << bp;
        let magnitudes: Vec<i32> = (one..2 * one).map(|mag| mag as i32).collect();
        let width = magnitudes.len();
        let expected: f64 = (one..2 * one).map(|mag| sig_mse_delta(mag, one)).sum();

        let mut cursor = BlockCursor::new(
            &magnitudes,
            width,
            rect(BandOrientation::Ll, width, 1),
            bp + 1,
        );
        let (estimated, _) = cursor.estimate(bp);
        let (significance, significance_bytes) = cursor.estimate_significance(bp);
        let tolerance = 1e-9 * expected.max(1.0);
        assert!(
            (estimated - expected).abs() <= tolerance,
            "estimate at bp {bp}: {estimated} vs {expected}"
        );
        assert!(
            (significance - expected).abs() <= tolerance,
            "significance estimate at bp {bp}: {significance} vs {expected}"
        );
        assert!(significance_bytes.is_finite());

        // The top plane is cleanup-only, so its packed distortion is the
        // significance aggregate itself.
        cursor.advance();
        let actual = cursor.pending()[0].distortion;
        assert!(
            (actual - expected).abs() <= tolerance,
            "packed delta at bp {bp}: {actual} vs {expected}"
        );
    }
}

#[test]
fn estimate_refinement_is_separate_from_significance() {
    let data = [8i32];
    let cursor = BlockCursor::new(&data, 1, rect(BandOrientation::Ll, 1, 1), 4);
    assert_eq!(cursor.magnitude_bitplanes(), 4);
    assert!(cursor.estimate(3).0 > 0.0);

    let one = 1u32 << 1;
    let expected_refinement = 0.25 * f64::from(one) * f64::from(one);
    assert_eq!(cursor.estimate(1).0, expected_refinement);
    assert_eq!(cursor.estimate_significance(1), (0.0, 0.0));
}

#[test]
fn estimate_significance_decomposes_from_full_estimate() {
    let mut seed = 2025u32;
    for (width, height) in [(1, 1), (3, 2), (8, 4), (16, 10)] {
        let data = sample_data(width, height, &mut seed, 3);
        let cursor = BlockCursor::new(&data, width, rect(BandOrientation::Hl, width, height), 18);
        for bp in 0..cursor.magnitude_bitplanes() {
            let (full_distortion, full_bytes) = cursor.estimate(bp);
            let (significance, significance_bytes) = cursor.estimate_significance(bp);
            let one = 1u32 << bp;
            let previous = cursor.significant_before(bp);
            let expected_previous = data
                .iter()
                .filter(|&&value| {
                    let magnitude = value.unsigned_abs();
                    magnitude != 0 && (u32::BITS - magnitude.leading_zeros()) as u8 > bp + 1
                })
                .count();
            assert_eq!(previous, expected_previous, "previous significance at {bp}");

            let refinement = if bp == 0 {
                0.0
            } else {
                0.25 * f64::from(one) * f64::from(one) * previous as f64
            };
            let tolerance = 1e-9 * full_distortion.max(1.0);
            assert!(
                (full_distortion - (significance + refinement)).abs() <= tolerance,
                "decomposition at bp {bp}"
            );
            assert!(significance <= full_distortion + tolerance);
            assert!(significance_bytes <= full_bytes + tolerance);
            assert!(significance.is_finite() && significance_bytes.is_finite());
            assert!(significance >= 0.0 && significance_bytes >= 0.0);
        }
    }
}

#[test]
fn last_plane_refinement_matches_the_measured_zero_gain() {
    let values: Vec<i32> = (2..=65).collect();
    let mut cursor = BlockCursor::new(&values, 8, rect(BandOrientation::Ll, 8, 8), 8);
    assert_eq!(cursor.estimate(0), (0.0, 8.0));
    while cursor.next_plane() != Some(0) {
        cursor.advance();
        cursor.commit(cursor.pending().last().unwrap().passes);
    }
    cursor.advance_significance();
    assert_eq!(cursor.tail_estimate(), Some((0.0, 8.0)));
    cursor.advance_tail();
    let points = cursor.pending();
    assert_eq!(points[1].distortion, points[0].distortion);
}

#[test]
fn estimate_significance_is_finite_near_largest_magnitude() {
    let data = vec![i32::MAX; 64 * 64];
    let cursor = BlockCursor::new(&data, 64, rect(BandOrientation::Ll, 64, 64), 31);
    assert_eq!(cursor.magnitude_bitplanes(), 31);
    for bp in [0u8, 1, 15, 29, 30] {
        let (distortion, bytes) = cursor.estimate_significance(bp);
        assert!(distortion.is_finite(), "distortion finite at {bp}");
        assert!(bytes.is_finite(), "bytes finite at {bp}");
        assert!(distortion >= 0.0 && bytes >= 0.0);
    }
}

fn assert_split_endpoint(
    cursor: &BlockCursor<'_>,
    expected: usize,
    cumulative: &[f64],
) -> PassPoint {
    let point = cursor.pending()[0];
    assert_eq!(point.passes as usize, expected + 1);
    assert_eq!(point.distortion, cumulative[point.passes as usize]);
    point
}

fn check_tail_hint(cursor: &BlockCursor<'_>, plane: u8, top: u8) {
    let hint = cursor.tail_estimate();
    if plane == top {
        assert!(hint.is_none());
        return;
    }
    let (distortion, bytes) = hint.expect("tail hint after SP");
    assert!(distortion.is_finite() && bytes.is_finite());
    assert!(distortion >= 0.0 && bytes >= 0.0);
}

fn drain_pending(cursor: &mut BlockCursor<'_>, expected: &mut usize, cumulative: &[f64]) {
    let pending = cursor.pending().to_vec();
    for point in pending {
        assert_eq!(point.passes as usize, *expected + 1);
        assert_eq!(point.distortion, cumulative[point.passes as usize]);
        cursor.commit(point.passes);
        assert_eq!(cursor.selected_payload().len(), point.bytes);
        *expected += 1;
    }
    assert_eq!(cursor.pending().len(), 0);
}

fn check_split_plane(
    cursor: &mut BlockCursor<'_>,
    expected: &mut usize,
    cumulative: &[f64],
    top: u8,
    plane: u8,
    commit_sp_first: bool,
) {
    cursor.advance_significance();
    assert_eq!(cursor.pending().len(), 1, "SP/top frontier depth");
    assert!(cursor.next_plane().is_none());
    let sp = assert_split_endpoint(cursor, *expected, cumulative);

    let pending_before = cursor.pending().to_vec();
    cursor.advance_significance();
    assert_points_eq(cursor.pending(), pending_before.as_slice());

    let hint = cursor.tail_estimate();
    check_tail_hint(cursor, plane, top);

    if commit_sp_first {
        cursor.commit(sp.passes);
        *expected += 1;
        assert_eq!(cursor.tail_estimate(), hint, "hint survives commit");
    }
    cursor.advance_tail();
    let after_tail = cursor.pending().to_vec();
    cursor.advance_tail();
    assert_points_eq(cursor.pending(), after_tail.as_slice());
    assert!(cursor.tail_estimate().is_none());

    if plane != top {
        assert_eq!(
            cursor.pending().len(),
            if commit_sp_first { 2 } else { 3 },
            "tail frontier depth"
        );
    }
    drain_pending(cursor, expected, cumulative);
}

fn check_split_block(
    data: &[i32],
    width: usize,
    height: usize,
    band: BandOrientation,
    commit_sp_first: bool,
) {
    let block = analyze_codeblock_coefficients(0, 0, band, 18, 0, 0, width, height, data.to_vec());
    let batch = encode_codeblock_styled(&block, CodeBlockStyle::default(), true);
    let mut cumulative = vec![0.0f64];
    for pass in &batch.passes {
        cumulative.push(cumulative.last().unwrap() + pass.mse_numerator.max(0.0));
    }
    let top = batch.magnitude_bitplanes.saturating_sub(1);

    let mut cursor = BlockCursor::new(data, width, rect(band, width, height), 18);
    let mut expected = 0usize;
    while cursor.next_plane().is_some() {
        let plane = cursor.next_plane().unwrap();
        check_split_plane(
            &mut cursor,
            &mut expected,
            &cumulative,
            top,
            plane,
            commit_sp_first,
        );
    }
    assert_eq!(expected, batch.passes.len());
    assert_eq!(cursor.finish(), batch.payload);
}

#[test]
fn split_advance_matches_ordinary_planes() {
    let mut seed = 31415u32;
    let mut alternate = false;
    for band in [
        BandOrientation::Ll,
        BandOrientation::Hl,
        BandOrientation::Lh,
        BandOrientation::Hh,
    ] {
        for (width, height) in [(1, 1), (3, 2), (7, 3), (5, 5), (13, 15)] {
            for density in [1, 31] {
                let data = sample_data(width, height, &mut seed, density);
                alternate = !alternate;
                check_split_block(&data, width, height, band, alternate);
            }
        }
    }
}

#[test]
fn split_finish_is_valid_from_sp_state() {
    let mut seed = 777u32;
    let data = sample_data(9, 7, &mut seed, 1);
    let width = 9;
    let height = 7;
    let block = analyze_codeblock_coefficients(
        0,
        0,
        BandOrientation::Hh,
        18,
        0,
        0,
        width,
        height,
        data.clone(),
    );
    let batch = encode_codeblock_styled(&block, CodeBlockStyle::default(), true);

    let mut cursor = BlockCursor::new(&data, width, rect(BandOrientation::Hh, width, height), 18);
    cursor.advance_significance(); // top cleanup
    let top = cursor.pending()[0];
    cursor.commit(top.passes);
    cursor.advance_significance(); // SP of the next plane
    let sp = cursor.pending()[0];
    cursor.commit(sp.passes);
    let payload = cursor.finish();
    assert_eq!(
        decode(
            width,
            height,
            BandOrientation::Hh,
            18,
            batch.zero_bitplanes,
            sp.passes,
            &payload
        ),
        decode(
            width,
            height,
            BandOrientation::Hh,
            18,
            batch.zero_bitplanes,
            sp.passes,
            &batch.payload
        )
    );

    let mut uncommitted =
        BlockCursor::new(&data, width, rect(BandOrientation::Hh, width, height), 18);
    uncommitted.advance_significance();
    let top = uncommitted.pending()[0];
    uncommitted.commit(top.passes);
    uncommitted.advance_significance();
    let payload = uncommitted.finish();
    assert_eq!(
        decode(
            width,
            height,
            BandOrientation::Hh,
            18,
            batch.zero_bitplanes,
            top.passes,
            &payload
        ),
        decode(
            width,
            height,
            BandOrientation::Hh,
            18,
            batch.zero_bitplanes,
            top.passes,
            &batch.payload
        )
    );
}

#[test]
fn invalid_geometry_is_unavailable_not_empty() {
    let data = [1i32, 2, 3, 4];
    let cursor = BlockCursor::new(&data, 1, rect(BandOrientation::Ll, 4, 1), 8);
    assert_eq!(cursor.magnitude_bitplanes(), 32);
    assert_eq!(cursor.zero_bitplanes(), 0);
    assert_eq!(cursor.next_plane(), None);
    assert_eq!(cursor.estimate(0), (0.0, 0.0));

    let short = BlockCursor::new(&data[..2], 4, rect(BandOrientation::Ll, 4, 1), 8);
    assert_eq!(short.magnitude_bitplanes(), 32);

    let mut reversed = rect(BandOrientation::Ll, 1, 1);
    reversed.x0 = 4;
    reversed.x1 = 2;
    let reversed = BlockCursor::new(&data, 4, reversed, 8);
    assert_eq!(reversed.magnitude_bitplanes(), 32);
}

#[test]
fn cursor_audit_verifies_checkpoint_predictions() {
    let mut seed = 4242u32;
    for (width, height) in [(1, 1), (3, 2), (5, 5), (8, 4)] {
        let data = sample_data(width, height, &mut seed, 3);
        let block = analyze_codeblock_coefficients(
            0,
            0,
            BandOrientation::Hh,
            18,
            0,
            0,
            width,
            height,
            data.clone(),
        );
        let batch = encode_codeblock_styled(&block, CodeBlockStyle::default(), true);
        let cursor = BlockCursor::new(&data, width, rect(BandOrientation::Hh, width, height), 18);
        let (cuts, conservative, exact) = cursor.audit_real_block(&data);
        assert_eq!(cuts, batch.passes.len(), "every pass cut audited");
        assert!(
            exact <= conservative,
            "exact termination never exceeds min(pos+3,total) sum"
        );
        assert!(exact > 0);
    }

    let zeros = vec![0i32; 6 * 3];
    let cursor = BlockCursor::new(&zeros, 6, rect(BandOrientation::Ll, 6, 3), 12);
    assert_eq!(cursor.audit_real_block(&zeros), (0, 0, 0));
}

#[test]
fn cursor_one_by_one_commits_every_endpoint() {
    let data = vec![3i32, -1, 0, 7];
    let mut cursor = BlockCursor::new(&data, 2, rect(BandOrientation::Ll, 2, 2), 8);
    assert_eq!(cursor.next_plane(), Some(2));
    cursor.advance();
    let first = cursor.pending()[0];
    assert_eq!(first.passes, 1);
    cursor.commit(first.passes);
    assert_point_eq(cursor.selected(), first);
    assert_eq!(cursor.next_plane(), Some(1));
    cursor.advance();
    assert_eq!(cursor.pending().len(), 3);
    let pending: Vec<_> = cursor.pending().to_vec();
    for point in pending {
        cursor.commit(point.passes);
        assert_point_eq(cursor.selected(), point);
    }
    assert_eq!(cursor.next_plane(), Some(0));
    cursor.advance();
    let pending: Vec<_> = cursor.pending().to_vec();
    for point in pending {
        cursor.commit(point.passes);
    }
    assert_eq!(cursor.next_plane(), None);
    assert_eq!(cursor.pending().len(), 0);
    assert!(!cursor.finish().is_empty());
}

#[test]
fn layered_capture_continuation_prefixes_are_monotone_and_cover_the_payload() {
    let mut seed = 0x51_0993u32;
    let plane = sample_data(16, 16, &mut seed, 3);
    let mut cursor = BlockCursor::new(&plane, 16, rect(BandOrientation::Ll, 16, 16), 8);
    cursor.enable_layered_capture();
    while cursor.next_plane().is_some() {
        cursor.advance();
        let pending: Vec<PassPoint> = cursor.pending().to_vec();
        for point in pending {
            cursor.commit(point.passes);
        }
    }
    let captures = cursor.take_capture();
    assert_eq!(captures.len(), usize::from(cursor.selected().passes));
    let payload = cursor.finish();

    let mut previous = 0usize;
    for (index, captured) in captures.iter().enumerate() {
        assert_eq!(usize::from(captured.passes), index + 1);
        let end = if index + 1 == captures.len() {
            payload.len()
        } else {
            captured.conservative_prefix_end(&payload, previous)
        };
        assert!(end >= previous, "continuation end moved backwards");
        assert!(end <= payload.len(), "continuation end exceeded payload");
        if end > 0 && end < payload.len() {
            assert_ne!(
                payload[end - 1],
                0xff,
                "intermediate cut must not end on a stuffed byte"
            );
        }
        previous = end;
    }
    assert_eq!(previous, payload.len(), "final cut covers the payload");
}

#[test]
fn quantized_plane_seed_matches_planar_seed() {
    let mut seed = 0x9e37_79b9u32;
    for (width, height) in [(1, 1), (3, 2), (5, 5), (7, 3), (16, 10), (64, 64), (70, 5)] {
        for step in [1.0f32, 0.25, 3.5, 1.0 / 32.0] {
            let data = sample_floats(&mut seed, width, height);
            let mut quantized = vec![0i32; data.len()];
            (crate::simd::PRIMITIVES.quant.quantize_f32_rect)(
                &data,
                &mut quantized,
                width,
                0,
                0,
                width,
                height,
                step,
            );
            let mut scalar = vec![0i32; data.len()];
            crate::simd::scalar::quantize_f32_rect(
                &data,
                &mut scalar,
                width,
                0,
                0,
                width,
                height,
                step,
            );
            assert_eq!(quantized, scalar, "dispatched quantizer matches scalar");

            let geometry = rect(BandOrientation::Hl, width, height);
            let old = BlockCursor::new(&quantized, width, geometry, 18);
            let fused = BlockCursor::from_quantized_plane(&data, width, geometry, 18, step);

            let (old_magnitude, old_zero, old_points, old_payload) = drive_cursor(old);
            let (magnitude, zero, points, payload) = drive_cursor(fused);
            assert_eq!(magnitude, old_magnitude, "{width}x{height} step {step}");
            assert_eq!(zero, old_zero, "{width}x{height} step {step}");
            assert_points_eq(&points, &old_points);
            assert_eq!(payload, old_payload, "{width}x{height} step {step}");
        }
    }
}

#[test]
fn quantized_plane_seed_matches_strided_planar_seed() {
    let mut seed = 0x2545_f491u32;
    // Nonzero origin, a stride wider than the block and an odd tail height.
    for (width, height, pad, x0, y0) in [(7, 3, 5, 2, 1), (13, 6, 3, 0, 2), (1, 1, 4, 3, 0)] {
        let stride = width + pad;
        let rows = y0 + height + 2;
        let data: Vec<f32> = sample_floats(&mut seed, stride, rows);
        let geometry = CodeBlockRect {
            x0: x0 as u32,
            y0: y0 as u32,
            x1: (x0 + width) as u32,
            y1: (y0 + height) as u32,
            ..rect(BandOrientation::Hh, 0, 0)
        };
        for max_bitplanes in [8u8, 18, 31] {
            for step in [1.0f32, 0.25, 3.5] {
                check_seed_parity(&data, stride, geometry, max_bitplanes, step);
            }
        }
    }
}

#[test]
fn quantized_plane_seed_handles_extremes_and_invalid_rects() {
    // Saturated magnitudes still agree with the planar seed.
    let data = [
        f32::MAX,
        -f32::MAX,
        1.0e30,
        -1.0e30,
        f32::MIN_POSITIVE,
        0.0,
        3.0,
        -7.5,
        123.25,
        -0.5,
        1.0e-30,
        42.0,
    ];
    check_seed_parity(&data, 4, rect(BandOrientation::Ll, 4, 3), 31, 1e-6);

    // Out-of-bounds, reversed and zero-sized geometry stays unavailable
    // instead of panicking.
    let invalid = CodeBlockRect {
        x1: 9,
        y1: 2,
        ..rect(BandOrientation::Hl, 0, 0)
    };
    check_seed_parity(&data, 4, invalid, 18, 1.0);
    let reversed = CodeBlockRect {
        x0: 4,
        x1: 2,
        y1: 2,
        ..rect(BandOrientation::Hl, 0, 0)
    };
    check_seed_parity(&data, 4, reversed, 18, 1.0);
    let empty = CodeBlockRect {
        x0: 2,
        y0: 1,
        x1: 2,
        y1: 3,
        ..rect(BandOrientation::Hl, 0, 0)
    };
    check_seed_parity(&data, 4, empty, 18, 1.0);
}

#[test]
fn lowpass_gradients_exclude_padding_and_cross_stripe_boundaries() {
    let width = 5;
    let height = 7;
    let mut data = vec![10_000.0; 8 * height];
    let mut edges = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let i = y * 8 + x;
            data[i] = ((x * x + y * 3) as i32 - 11) as f32;
            if x != 0 {
                edges.push(f64::from((data[i] - data[i - 1]).abs()));
            }
            if y != 0 {
                edges.push(f64::from((data[i] - data[i - 8]).abs()));
            }
        }
    }
    let geometry = rect(BandOrientation::Ll, width, height);
    let cursor = BlockCursor::from_quantized_plane(&data, 8, geometry, 8, 1.0);
    let super::Seed::Packed(packed) = &cursor.seed else {
        unreachable!()
    };
    for (bp, mean) in packed.clipped_gradients().into_iter().enumerate() {
        let scale = (1u64 << bp) as f64;
        let direct = edges.iter().map(|d| (d / scale).min(1.0)).sum::<f64>() / edges.len() as f64;
        assert_eq!(mean, direct, "plane {bp}");
    }
}

#[test]
fn spatial_lowpass_forecast_only_changes_planned_rate() {
    let data: Vec<f32> = (0..63).map(|x| 47.0 + (x % 3) as f32).collect();
    let make = |band| BlockCursor::from_quantized_plane(&data, 9, rect(band, 9, 7), 8, 1.0);
    for band in [BandOrientation::Ll, BandOrientation::Hh] {
        let control = make(band);
        let mut cursor = make(band);
        cursor.calibrate_lowpass();
        assert_eq!(cursor.spatial_forecast(), band == BandOrientation::Ll);
        let bp = control.next_plane().unwrap();
        let (gain, bytes) = control.estimate(bp);
        let (calibrated_gain, forecast) = cursor.estimate(bp);
        assert_eq!(gain, calibrated_gain);
        if band == BandOrientation::Ll {
            assert!(forecast > 0.0 && forecast < bytes * 0.2);
        } else {
            assert_eq!(forecast, bytes);
        }
        let (_, _, passes, body) = drive_cursor(cursor);
        let (_, _, expected, reference) = drive_cursor(control);
        assert_points_eq(&passes, &expected);
        assert_eq!(body, reference);
    }
}

#[test]
fn packed_cursor_audits_against_planar_reference() {
    let mut seed = 0xabcdef01u32;
    for (width, height) in [(1, 1), (5, 7), (13, 15)] {
        let data = sample_floats(&mut seed, width, height);
        let mut reference = vec![0i32; data.len()];
        (crate::simd::PRIMITIVES.quant.quantize_f32_rect)(
            &data,
            &mut reference,
            width,
            0,
            0,
            width,
            height,
            2.5,
        );
        let geometry = rect(BandOrientation::Hh, width, height);
        let packed = BlockCursor::from_quantized_plane(&data, width, geometry, 18, 2.5);
        let (cuts, conservative, exact) = packed.audit_real_block(&reference);
        assert!(cuts > 0, "{width}x{height} has pass cuts");
        assert!(exact <= conservative, "{width}x{height} exact within bound");
    }
}

#[test]
fn layered_capture_handles_blank_and_tiny_blocks() {
    let blank = vec![0i32; 16];
    let mut cursor = BlockCursor::new(&blank, 4, rect(BandOrientation::Ll, 4, 4), 8);
    cursor.enable_layered_capture();
    while cursor.next_plane().is_some() {
        cursor.advance();
        let pending: Vec<PassPoint> = cursor.pending().to_vec();
        for point in pending {
            cursor.commit(point.passes);
        }
    }
    assert!(cursor.take_capture().is_empty());
    assert!(cursor.finish().is_empty());

    let tiny = [3i32];
    let mut cursor = BlockCursor::new(&tiny, 1, rect(BandOrientation::Ll, 1, 1), 4);
    cursor.enable_layered_capture();
    while cursor.next_plane().is_some() {
        cursor.advance();
        let pending: Vec<PassPoint> = cursor.pending().to_vec();
        for point in pending {
            cursor.commit(point.passes);
        }
    }
    let captures = cursor.take_capture();
    assert_eq!(captures.len(), usize::from(cursor.selected().passes));
    assert!(!cursor.finish().is_empty());
}
