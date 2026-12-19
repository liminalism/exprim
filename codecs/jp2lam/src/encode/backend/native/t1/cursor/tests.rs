//! Tests for the lazy Tier-1 cursor against the batch single-segment path.

use super::{BlockCursor, PassPoint};
use crate::encode::backend::native::t1::{analyze_codeblock_coefficients, encode_codeblock_styled};
use crate::j2k::decode_markers::CodeBlockStyle;
use crate::plan::BandOrientation;
use crate::tiling::CodeBlockRect;

fn assert_point_eq(actual: PassPoint, expected: PassPoint) {
    assert_eq!(actual.passes, expected.passes);
    assert_eq!(actual.bytes, expected.bytes);
    assert_eq!(actual.distortion, expected.distortion);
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

            let decode_here =
                dense_decode || endpoint_index % 16 == 0 || pass_index == batch.passes.len();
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
        let (cuts, conservative, exact) = cursor.audit_real_block();
        assert_eq!(cuts, batch.passes.len(), "every pass cut audited");
        assert!(
            exact <= conservative,
            "exact termination never exceeds min(pos+3,total) sum"
        );
        assert!(exact > 0);
    }

    let zeros = vec![0i32; 6 * 3];
    let cursor = BlockCursor::new(&zeros, 6, rect(BandOrientation::Ll, 6, 3), 12);
    assert_eq!(cursor.audit_real_block(), (0, 0, 0));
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
