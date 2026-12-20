use super::slope::SlopeTuning;
use super::{allocate, drive_block};
use crate::encode::backend::native::NativeBackend;
use crate::encode::backend::native::t1::cursor::BlockCursor;
use crate::encode::backend::native::t2::{FrontierBand, FrontierPackets};
use crate::encode::context::EncodeContext;
use crate::model::{
    CodingOptions, ColorSpace, Component, EncodeOptions, Image, OutputFormat, QualityLayers,
    RateControl,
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

fn quality_image() -> Image {
    let data: Vec<u8> = (0..64 * 64 * 3)
        .map(|index| ((index * 37 + index / 13) % 251) as u8)
        .collect();
    Image::from_rgb_bytes(64, 64, &data).expect("rgb image")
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
    let layered = encode(&layered_options, "quality-bounded");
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
        assert_eq!(NativeBackend.wavefront_route(&context), "quality-bounded");
        let (parts, emit) = NativeBackend
            .prepare_codestream_parts_and_plan(&context)
            .expect("encode");
        parts.encode(&emit).expect("parts")
    };
    assert_eq!(encode(None), encode(Some(512 * 1024 * 1024)));
    assert_eq!(encode(None), encode(Some(64 * 1024)));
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
    let global = super::quality_tuning(&cursors, &weights, 70, 4096);
    let sparse_only = super::quality_tuning(&cursors[..1], &weights[..1], 70, 4096);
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
            adapt: 0.65,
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
                adapt: 0.65,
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
