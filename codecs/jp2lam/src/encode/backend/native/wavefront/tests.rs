use super::slope::SlopeTuning;
use super::{allocate, drive_block};
use crate::encode::backend::native::NativeBackend;
use crate::encode::backend::native::t1::cursor::BlockCursor;
use crate::encode::backend::native::t2::{FrontierBand, FrontierPackets};
use crate::encode::context::EncodeContext;
use crate::model::{
    CodingOptions, ColorSpace, Component, EncodeOptions, Image, OutputFormat, QualityLayers,
    RateControl, TilePolicy,
};
use crate::plan::ProgressionOrder;
use crate::tiling::CodeBlockRect;

fn rect() -> CodeBlockRect {
    CodeBlockRect {
        block_id: 0,
        tile_index: 0,
        component: 0,
        resolution: 0,
        band: crate::plan::BandOrientation::Ll,
        precinct_index: 0,
        x0: 0,
        y0: 0,
        x1: 4,
        y1: 4,
    }
}

fn plane() -> Vec<i32> {
    vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
}

fn frontier(cursors: &[BlockCursor<'_>]) -> FrontierPackets {
    FrontierPackets::new(
        vec![vec![FrontierBand {
            resolution: 0,
            blocks: cursors
                .iter()
                .map(|cursor| (0, cursor.zero_bitplanes()))
                .collect(),
        }]],
        ProgressionOrder::Lrcp,
    )
}

#[test]
fn driver_wires_the_frontier_allocator() {
    let plane = plane();
    let mut cursors = vec![BlockCursor::new(&plane, 4, rect(), 8)];
    let weights = [1.0];
    let mut packets = frontier(&cursors);
    let cap = 1024;
    allocate(&mut cursors, &weights, &mut packets, cap).expect("allocate");
    assert!(packets.payload_len() <= cap);
    assert!(cursors[0].selected().passes > 0);
}

#[test]
fn driver_is_deterministic() {
    let run = || {
        let plane = plane();
        let mut cursors = vec![BlockCursor::new(&plane, 4, rect(), 8)];
        let weights = [1.0];
        let mut packets = frontier(&cursors);
        allocate(&mut cursors, &weights, &mut packets, 40).expect("allocate");
        (cursors[0].selected().passes, packets.payload_len())
    };
    assert_eq!(run(), run());
}

#[test]
fn driver_rejects_a_cap_below_empty_packet_headers() {
    let plane = plane();
    let mut cursors = vec![BlockCursor::new(&plane, 4, rect(), 8)];
    let weights = [1.0];
    let mut packets = frontier(&cursors);
    assert!(allocate(&mut cursors, &weights, &mut packets, 0).is_err());
}

#[test]
fn multitile_driver_reserves_empty_packet_headers() {
    let plane = plane();
    let mut cursors = vec![
        BlockCursor::new(&plane, 4, rect(), 8),
        BlockCursor::new(&plane, 4, rect(), 8),
    ];
    let weights = [1.0, 1.0];
    let band = |cursor: &BlockCursor<'_>| FrontierBand {
        resolution: 0,
        blocks: vec![(0, cursor.zero_bitplanes())],
    };
    // Two tiles, one component and one band each: two packets, so the empty
    // reserve is two header bytes.
    let tiles = vec![vec![vec![band(&cursors[0])]], vec![vec![band(&cursors[1])]]];
    let mut packets = FrontierPackets::new_multitile(tiles, ProgressionOrder::Lrcp);
    let empty = packets.payload_len();
    assert_eq!(empty, 2, "one empty packet header per packet");

    // Below the mandatory reserve the driver refuses before any MQ work.
    assert!(allocate(&mut cursors, &weights, &mut packets, empty - 1).is_err());
    // At exactly the reserve it may run, and the exact cap still holds.
    assert!(allocate(&mut cursors, &weights, &mut packets, empty).is_ok());
    assert!(packets.payload_len() <= empty);
}

fn quality_image() -> Image {
    let data: Vec<u8> = (0..64 * 64 * 3)
        .map(|index| ((index * 37 + index / 13) % 251) as u8)
        .collect();
    Image::from_rgb_bytes(64, 64, &data).expect("rgb image")
}

fn gray_image(size: u32) -> Image {
    let samples = (size * size) as usize;
    Image {
        width: size,
        height: size,
        components: vec![Component {
            data: (0..samples).map(|index| (index % 251) as i32).collect(),
            width: size,
            height: size,
            precision: 8,
            signed: false,
            dx: 1,
            dy: 1,
        }],
        colorspace: ColorSpace::Gray,
    }
}

#[test]
fn quality_wavefront_route_gates() {
    let image = quality_image();
    let base = EncodeOptions {
        quality: 75,
        format: OutputFormat::Jp2,
        ..Default::default()
    };
    let route = |options: &EncodeOptions| {
        let context = EncodeContext::new(&image, options).expect("context");
        NativeBackend.wavefront_route(&context)
    };

    assert_eq!(route(&base), "quality");

    let mut styled = base.clone();
    styled.coding.code_block_style.bypass = true;
    assert_eq!(route(&styled), "legacy");

    let mut layered = base.clone();
    layered.coding.layers = QualityLayers::Count(2);
    assert_eq!(route(&layered), "quality");
    layered.coding.layers = QualityLayers::Count(9);
    assert_eq!(route(&layered), "quality-bounded");

    let mut bounded = base.clone();
    bounded.resource_limits.max_working_memory = Some(1);
    assert_eq!(route(&bounded), "quality-bounded");

    let mut ample = base.clone();
    ample.resource_limits.max_working_memory = Some(512 * 1024 * 1024);
    assert_eq!(route(&ample), "quality-bounded");

    let exact = EncodeOptions {
        rate_control: Some(RateControl::TargetBytes(2048)),
        format: OutputFormat::Jp2,
        ..Default::default()
    };
    assert_eq!(route(&exact), "exact");

    let perceptual = EncodeOptions {
        rate_control: Some(RateControl::Quality {
            level: 80,
            effort: Default::default(),
        }),
        format: OutputFormat::Jp2,
        ..Default::default()
    };
    assert_eq!(route(&perceptual), "legacy");
}

/// Explicit byte target on a fixed tile grid at the calibrated depth.
fn tiled_options(tile: u32, target: u64) -> EncodeOptions {
    EncodeOptions {
        rate_control: Some(RateControl::TargetBytes(target)),
        format: OutputFormat::Jp2,
        tile_policy: TilePolicy::Fixed {
            width: tile,
            height: tile,
        },
        coding: CodingOptions {
            decomposition_levels: Some(3),
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn multitile_wavefront_route_gates() {
    let image = quality_image();
    let route = |options: &EncodeOptions| {
        let context = EncodeContext::new(&image, options).expect("context");
        NativeBackend.wavefront_route(&context)
    };

    assert_eq!(route(&tiled_options(32, 2048)), "multi");
    // A fixed grid that still fits one tile keeps the original exact path.
    assert_eq!(route(&tiled_options(64, 2048)), "exact");

    let mut bounded = tiled_options(32, 2048);
    bounded.resource_limits.max_working_memory = Some(512 * 1024 * 1024);
    assert_eq!(route(&bounded), "legacy");

    let mut styled = tiled_options(32, 2048);
    styled.coding.code_block_style.bypass = true;
    assert_eq!(route(&styled), "legacy");

    let mut layered = tiled_options(32, 2048);
    layered.coding.layers = QualityLayers::Count(2);
    assert_eq!(route(&layered), "legacy");
}

#[test]
fn tiny_hard_caps_keep_exact_rate_routing_through_the_planner_boundary() {
    for image in [quality_image(), gray_image(64)] {
        for format in [OutputFormat::J2k, OutputFormat::Jp2] {
            for cap in [384, 511, 1024, 2047, 2048] {
                let mut options = tiled_options(64, cap);
                options.format = format;
                let context = EncodeContext::new(&image, &options).unwrap();
                assert_eq!(NativeBackend.wavefront_route(&context), "exact");
                let file = crate::encode::encode(&image, &options).unwrap();
                assert!(file.len() as u64 <= cap);
                crate::decode::decode_jp2(&file).unwrap();
                options.resource_limits.max_threads = Some(1);
                assert_eq!(file, crate::encode::encode(&image, &options).unwrap());
            }
        }
    }
}

#[test]
fn tiled_gray_caps_use_the_joint_frontier_through_four_bpp() {
    let image = gray_image(64);
    for cap in [512, 1024, 1536, 2048, 2049] {
        let options = tiled_options(32, cap);
        let context = EncodeContext::new(&image, &options).unwrap();
        let route = if cap <= 2048 { "multi" } else { "legacy" };
        assert_eq!(NativeBackend.wavefront_route(&context), route);
        let file = crate::encode::encode(&image, &options).unwrap();
        assert!(file.len() as u64 <= cap);
        crate::decode::decode_jp2(&file).unwrap();
    }
}

#[test]
fn tiled_quality_retains_the_same_pixels_across_layers_and_memory_limits() {
    for image in [gray_image(64), quality_image()] {
        let mut options = tiled_options(23, 2048);
        options.rate_control = None;
        options.quality = 77;
        for order in [ProgressionOrder::Lrcp, ProgressionOrder::Cprl] {
            let mut encode = |layers, limit, route| {
                options.coding.layers = layers;
                options.coding.progression_order = order;
                options.resource_limits.max_working_memory = limit;
                let context = EncodeContext::new(&image, &options).unwrap();
                assert_eq!(NativeBackend.wavefront_route(&context), route);
                crate::encode::encode(&image, &options).unwrap()
            };
            let single = encode(QualityLayers::One, None, "quality");
            let bounded = encode(QualityLayers::One, Some(65536), "quality-bounded");
            let layered = encode(QualityLayers::Count(3), None, "quality-bounded");
            let reference = crate::decode::decode_jp2(&single).unwrap();
            for bytes in [bounded, layered] {
                let image = crate::decode::decode_jp2(&bytes).unwrap();
                assert_eq!(image.components.len(), reference.components.len());
                assert!(
                    image
                        .components
                        .iter()
                        .zip(&reference.components)
                        .all(|(actual, expected)| actual.data == expected.data)
                );
            }
        }
    }
}

#[test]
fn multitile_wavefront_requires_calibrated_depth() {
    let image = quality_image();
    for levels in [0u8, 1, 2] {
        let mut options = tiled_options(32, 2048);
        options.coding.decomposition_levels = Some(levels);
        let context = EncodeContext::new(&image, &options).expect("context");
        assert_eq!(
            NativeBackend.wavefront_route(&context),
            "legacy",
            "tiled {levels} levels must keep the stored fallback"
        );
    }
    let context = EncodeContext::new(&image, &tiled_options(32, 2048)).expect("context");
    assert_eq!(NativeBackend.wavefront_route(&context), "multi");
}

#[test]
fn multitile_wavefront_falls_back_when_the_aggregate_is_too_large() {
    let image = gray_image(1024);
    // Thousands of tiny tiles multiply the per-cursor and per-tile charges far
    // past the internal ceiling, so the gate must fall back before seeding.
    let options = tiled_options(8, 2048);
    let context = EncodeContext::new(&image, &options).expect("context");
    assert_eq!(NativeBackend.wavefront_route(&context), "legacy");
}

#[test]
fn multitile_wavefront_encodes_and_decodes_deterministically() {
    let image = quality_image();
    let options = tiled_options(32, 2048);
    let encode = |max_threads: Option<usize>| {
        let mut options = options.clone();
        options.resource_limits.max_threads = max_threads;
        let context = EncodeContext::new(&image, &options).expect("context");
        assert_eq!(NativeBackend.wavefront_route(&context), "multi");
        let (parts, emit) = NativeBackend
            .prepare_codestream_parts_and_plan(&context)
            .expect("multi-tile wavefront encode");
        assert_eq!(parts.tile_parts.len(), 4, "one tile-part per tile");
        assert!(
            parts
                .tile_parts
                .iter()
                .all(|part| part.header.total_parts == 1)
        );
        let bytes = parts.encode(&emit).expect("encode parts");
        assert!(bytes.len() as u64 <= 2048, "byte target holds");
        bytes
    };
    let default = encode(None);
    let single = encode(Some(1));
    assert_eq!(default, single, "worker count must not change bytes");
    crate::decode::decode_jp2(&default).expect("decode multi-tile output");
}

#[test]
fn quality_wavefront_encodes_and_decodes_deterministically() {
    let image = quality_image();
    let options = EncodeOptions {
        quality: 75,
        format: OutputFormat::Jp2,
        ..Default::default()
    };
    let encode = || {
        let context = EncodeContext::new(&image, &options).expect("context");
        assert_eq!(NativeBackend.wavefront_route(&context), "quality");
        let (parts, emit) = NativeBackend
            .prepare_codestream_parts_and_plan(&context)
            .expect("quality wavefront encode");
        parts.encode(&emit).expect("encode parts")
    };
    let first = encode();
    let second = encode();
    assert_eq!(first, second, "deterministic output");
    crate::decode::decode_jp2(&first).expect("decode quality wavefront output");
}

#[test]
fn quality_layered_wavefront_keeps_the_single_layer_picture() {
    let image = quality_image();
    let single_options = EncodeOptions {
        quality: 70,
        format: OutputFormat::Jp2,
        ..Default::default()
    };
    let layered_options = EncodeOptions {
        quality: 70,
        format: OutputFormat::Jp2,
        coding: CodingOptions {
            layers: QualityLayers::Count(2),
            progression_order: ProgressionOrder::Lrcp,
            ..Default::default()
        },
        ..Default::default()
    };
    let encode = |options: &EncodeOptions, route: &str| {
        let context = EncodeContext::new(&image, options).expect("context");
        assert_eq!(NativeBackend.wavefront_route(&context), route);
        let (parts, emit) = NativeBackend
            .prepare_codestream_parts_and_plan(&context)
            .expect("encode");
        parts.encode(&emit).expect("parts")
    };

    let single = encode(&single_options, "quality");
    let layered = encode(&layered_options, "quality");
    let single_image = crate::decode::decode_jp2(&single).expect("decode single");
    let layered_image = crate::decode::decode_jp2(&layered).expect("decode layered");
    for (from_single, from_layers) in single_image
        .components
        .iter()
        .zip(&layered_image.components)
    {
        assert_eq!(
            from_single.data, from_layers.data,
            "layer split changed pixels"
        );
    }
    assert!(
        layered.len() > single.len(),
        "extra layers must add packet headers"
    );
}

#[test]
fn quality_layered_bounded_and_unbounded_outputs_match() {
    let image = quality_image();
    let options = |max_working_memory| EncodeOptions {
        quality: 70,
        format: OutputFormat::Jp2,
        resource_limits: crate::model::ResourceLimits {
            max_working_memory,
            ..Default::default()
        },
        coding: CodingOptions {
            layers: QualityLayers::Count(2),
            progression_order: ProgressionOrder::Lrcp,
            ..Default::default()
        },
        ..Default::default()
    };
    let encode = |max_working_memory| {
        let options = options(max_working_memory);
        let context = EncodeContext::new(&image, &options).expect("context");
        let expected = if max_working_memory.is_some() {
            "quality-bounded"
        } else {
            "quality"
        };
        assert_eq!(NativeBackend.wavefront_route(&context), expected);
        let (parts, emit) = NativeBackend
            .prepare_codestream_parts_and_plan(&context)
            .expect("encode");
        parts.encode(&emit).expect("parts")
    };
    assert_eq!(encode(None), encode(Some(512 * 1024 * 1024)));
    assert_eq!(encode(None), encode(Some(64 * 1024)));
}

#[test]
fn quality_layered_progressions_match_the_stored_splitter() {
    use crate::plan::ProgressionOrder as Order;
    for image in [quality_image(), gray_image(96)] {
        for order in [
            Order::Lrcp,
            Order::Rlcp,
            Order::Rpcl,
            Order::Pcrl,
            Order::Cprl,
        ] {
            for mut options in [
                EncodeOptions {
                    quality: 88,
                    format: OutputFormat::Jp2,
                    ..Default::default()
                },
                EncodeOptions::document(92, OutputFormat::Jp2),
            ] {
                options.coding.layers = QualityLayers::Ratios(vec![48.0, 24.0, 8.0]);
                options.coding.progression_order = order;
                options.tile_policy = TilePolicy::Single;
                let bytes = crate::encode::encode(&image, &options).unwrap();
                options.resource_limits.max_working_memory = Some(65536);
                let stored = crate::encode::encode(&image, &options).unwrap();
                assert_eq!(bytes, stored, "layer split changed at {order:?}");
            }
        }
    }
}

#[test]
fn document_slope_is_fixed_and_an_explicit_target_is_separate() {
    let image = gray_image(96);
    let mut options = EncodeOptions::document(85, OutputFormat::Jp2);
    let context = EncodeContext::new(&image, &options).unwrap();
    let target = super::SlopeTarget::from_plan(&context.plan);
    assert_eq!(NativeBackend.wavefront_route(&context), "quality");
    assert_eq!(target.calibration_floor(), 0.0);
    for max in [0.0, 1.0, 1.0e8] {
        let tuning = target.tuning(max);
        assert!(tuning.document);
        assert_eq!(tuning.lambda, crate::dwt::pcrd::DOCUMENT_TRIM_LAMBDA);
    }
    options.rate_control = Some(RateControl::TargetBytes(1024));
    let context = EncodeContext::new(&image, &options).unwrap();
    assert_eq!(NativeBackend.wavefront_route(&context), "legacy");
    let bytes = crate::encode::encode(&image, &options).unwrap();
    assert!(bytes.len() <= 1024);
    crate::decode::decode_jp2(&bytes).unwrap();
}

#[test]
fn document_trim_keeps_each_generated_pass_and_is_independent_of_layers() {
    let tuning = super::SlopeTarget::Document.tuning(0.0);
    for weight in [1.0, 7.0, 100.0, 2000.0] {
        let data = plane();
        let mut cursor = BlockCursor::new(&data, 4, rect(), 8);
        drive_block(&mut cursor, weight, tuning);
        assert!(cursor.pending().is_empty());
    }
    for image in [quality_image(), gray_image(64)] {
        let mut options = EncodeOptions::document(85, OutputFormat::Jp2);
        options.tile_policy = TilePolicy::Fixed {
            width: 33,
            height: 31,
        };
        options.coding.decomposition_levels = Some(1);
        let single = crate::encode::encode(&image, &options).unwrap();
        options.resource_limits.max_threads = Some(1);
        assert_eq!(single, crate::encode::encode(&image, &options).unwrap());
        options.coding.layers = QualityLayers::Count(3);
        options.resource_limits.max_working_memory = Some(65536);
        let layered = crate::encode::encode(&image, &options).unwrap();
        let decoded = crate::decode::decode_jp2(&single).unwrap();
        let reference = crate::decode::decode_jp2(&layered).unwrap();
        assert_eq!(decoded.components.len(), reference.components.len());
        for (a, b) in decoded.components.iter().zip(&reference.components) {
            assert_eq!(a.data, b.data);
        }
    }
}

#[test]
fn quality_shallow_lowpass_matches_memory_limited_and_progressive_paths() {
    for image in [quality_image(), gray_image(96)] {
        for depth in 0..=3 {
            for quality in [1, 25, 70, 95] {
                let mut options = EncodeOptions {
                    quality,
                    format: OutputFormat::Jp2,
                    tile_policy: TilePolicy::Single,
                    coding: CodingOptions {
                        layers: QualityLayers::Count(3),
                        decomposition_levels: Some(depth),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let direct = crate::encode::encode(&image, &options).unwrap();
                options.resource_limits.max_working_memory = Some(65536);
                let bounded = crate::encode::encode(&image, &options).unwrap();
                assert_eq!(direct, bounded, "depth {depth}, quality {quality}");
            }
        }
    }
}

#[test]
fn quality_component_calibration_can_differ_from_global() {
    let sparse = vec![1i32; 16];
    let dense: Vec<i32> = (0..16).map(|index| 1 << (index % 10)).collect();
    let cursors = vec![
        BlockCursor::new(&sparse, 4, rect(), 8),
        BlockCursor::new(&dense, 4, rect(), 8),
    ];
    let weights = [1.0, 1.0];
    let target = super::SlopeTarget::ApproxQuality {
        quality: 70,
        pixels: 4096,
        depth: 5,
    };
    let global = super::quality_tuning(&cursors, &weights, target, &mut None);
    let sparse_only = super::quality_tuning(&cursors[..1], &weights[..1], target, &mut None);
    assert!(
        sparse_only.lambda < global.lambda,
        "per-component calibration must be able to lower lambda: {} vs {}",
        sparse_only.lambda,
        global.lambda
    );
}

#[test]
fn quality_lambda_zero_keeps_all_passes() {
    let plane = plane();
    let mut cursor = BlockCursor::new(&plane, 4, rect(), 8);
    let magnitude = u16::from(cursor.magnitude_bitplanes());
    let full = if magnitude == 0 { 0 } else { 3 * magnitude - 2 };
    drive_block(
        &mut cursor,
        1.0,
        SlopeTuning {
            lambda: 0.0,
            document: false,
        },
    );
    assert_eq!(cursor.selected().passes, full);
    assert!(cursor.pending().is_empty());
}

#[test]
fn quality_lambda_selection_is_monotone_and_leaves_no_pending() {
    let run = |lambda| {
        let plane = plane();
        let mut cursor = BlockCursor::new(&plane, 4, rect(), 8);
        drive_block(
            &mut cursor,
            1.0,
            SlopeTuning {
                lambda,
                document: false,
            },
        );
        assert!(cursor.pending().is_empty(), "no uncommitted passes");
        // With no pending endpoints the generated count equals the committed one.
        let generated = cursor
            .pending()
            .last()
            .map_or(cursor.selected().passes, |point| point.passes);
        (cursor.selected().passes, generated)
    };
    let high = run(1e12).0;
    let low = run(1e-6).0;
    assert!(low >= high, "lower lambda must not select fewer passes");
    let (selected, generated) = run(0.0);
    assert_eq!(selected, generated);
}

/// Shared RGB8 corpus input for the ignored diagnostics.
///
/// `JP2LAM_AUDIT_RGB` is a packed RGB8 raw file; `JP2LAM_AUDIT_W` and
/// `JP2LAM_AUDIT_H` give its dimensions. Returns `None` when any is unset.
fn audit_input(format: OutputFormat) -> Option<(Image, EncodeOptions)> {
    let path = std::env::var("JP2LAM_AUDIT_RGB").ok()?;
    let width = std::env::var("JP2LAM_AUDIT_W").ok()?;
    let height = std::env::var("JP2LAM_AUDIT_H").ok()?;
    let width: u32 = width.parse().expect("JP2LAM_AUDIT_W");
    let height: u32 = height.parse().expect("JP2LAM_AUDIT_H");
    let raw = std::fs::read(&path).expect("read JP2LAM_AUDIT_RGB");
    let samples = usize::try_from(width).unwrap() * usize::try_from(height).unwrap();
    assert_eq!(raw.len(), samples * 3, "packed RGB8 size");

    let mut components: Vec<Component> = (0..3)
        .map(|_| Component {
            data: Vec::with_capacity(samples),
            width,
            height,
            precision: 8,
            signed: false,
            dx: 1,
            dy: 1,
        })
        .collect();
    for pixel in raw.chunks_exact(3) {
        for (channel, &value) in pixel.iter().enumerate() {
            components[channel].data.push(i32::from(value));
        }
    }

    Some((
        Image {
            width,
            height,
            components,
            colorspace: ColorSpace::Srgb,
        },
        EncodeOptions {
            rate_control: Some(RateControl::TargetBitsPerPixel(1.0)),
            format,
            coding: CodingOptions {
                decomposition_levels: Some(5),
                code_block_size: Some((64, 64)),
                ..Default::default()
            },
            ..Default::default()
        },
    ))
}

#[test]
fn quality_prefix_score_excludes_committed_planes() {
    let plane = plane();
    let mut cursor = BlockCursor::new(&plane, 4, rect(), 8);
    // Commit the top plane so the cursor has history.
    cursor.advance();
    let last = cursor.pending().last().expect("top-plane endpoint").passes;
    cursor.commit(last);

    let top = cursor.next_plane().expect("lower plane remains");
    let weight = 1.0;
    let lambda = 0.5;
    let factor = 1.0;
    let header = 0.0;
    let mut distortion = 0.0;
    let mut rate = 0.0;
    let mut expected = 0.0f64;
    for bitplane in (0..=top).rev() {
        let (d, r) = cursor.estimate(bitplane);
        distortion += d.max(0.0);
        rate += r.max(0.0);
        expected = expected.max(weight * distortion - lambda * rate);
    }
    let actual = super::slope::best_prefix_score(&cursor, weight, lambda, factor, header);
    assert!(
        (actual - expected).abs() < 1e-12,
        "actual {actual}, expected {expected}"
    );
}

/// Corpus checkpoint for the lazy cursor's length predictions.
///
/// Ignored by default because the cursor audit re-encodes every cut.
#[test]
#[ignore = "corpus checkpoint; set JP2LAM_AUDIT_RGB, JP2LAM_AUDIT_W and JP2LAM_AUDIT_H"]
fn kodak_checkpoint_audit() {
    let Some((image, options)) = audit_input(OutputFormat::J2k) else {
        return;
    };
    let context = EncodeContext::new(&image, &options).expect("context");
    let (blocks, cuts, conservative, exact) = NativeBackend
        .audit_wavefront_cursors(&context)
        .expect("audit");
    println!("audit blocks={blocks} cuts={cuts} conservative={conservative} exact={exact}");
}

/// Per-rate allocator-vs-oracle trace over the same RGB8 corpus input.
///
/// Prints CSV rows `RD,bpp,id,component,resolution,orientation,samples,mag,
/// weight,cap,selected_k,generated_k,passes`; `passes` is
/// `cum_bytes:cum_raw_distortion:est_plane_bytes:est_plane_raw_distortion`
/// joined by semicolons for every oracle truncation point.
#[test]
#[ignore = "RD trace; set JP2LAM_AUDIT_RGB, JP2LAM_AUDIT_W and JP2LAM_AUDIT_H"]
fn wavefront_rd_trace() {
    let Some((image, options)) = audit_input(OutputFormat::Jp2) else {
        return;
    };
    let context = EncodeContext::new(&image, &options).expect("context");
    NativeBackend
        .wavefront_rd_trace(&context, &[0.25, 0.5, 1.0, 2.0, 4.0])
        .expect("trace");
}
