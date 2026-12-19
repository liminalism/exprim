use super::allocate;
use crate::encode::backend::native::NativeBackend;
use crate::encode::backend::native::t1::cursor::BlockCursor;
use crate::encode::backend::native::t2::{FrontierBand, FrontierPackets};
use crate::encode::context::EncodeContext;
use crate::model::{
    CodingOptions, ColorSpace, Component, EncodeOptions, Image, OutputFormat, RateControl,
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
