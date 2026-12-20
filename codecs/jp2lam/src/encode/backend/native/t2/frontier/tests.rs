use super::super::build_tile_part_payload_for_tile_components_owned;
use super::{BlockChoice, FrontierBand, FrontierPackets, validate_header_stuffing};
use crate::encode::backend::native::NativeComponentCoefficients;
use crate::encode::backend::native::layout::build_component_layout;
use crate::encode::backend::native::t1::{
    NativeEncodedTier1Band, NativeEncodedTier1CodeBlock, NativeEncodedTier1Layout,
    NativeEncodedTier1Pass, NativeTier1PassCodingMode, NativeTier1PassKind,
    NativeTier1PassTermination, NativeTier1SelectionBand, NativeTier1SelectionLayout,
    analyze_component_layout, encode_placeholder_tier1,
};
use crate::plan::{BandOrientation, CodeBlockSize, ProgressionOrder};
use crate::profile::BlockClass;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn pass(index: u16, length: usize, cumulative: usize, terminated: bool) -> NativeEncodedTier1Pass {
    NativeEncodedTier1Pass {
        kind: NativeTier1PassKind::Cleanup,
        bitplane: 0,
        pass_index: index,
        coding_mode: NativeTier1PassCodingMode::Mq,
        termination: NativeTier1PassTermination::TermAll,
        segmark: false,
        is_terminated: terminated,
        newly_significant: 0,
        significant_before: 0,
        length,
        cumulative_length: cumulative,
        distortion_hint: 0,
        mse_numerator: 0.0,
    }
}

fn block(y0: usize, zero_bitplanes: u8, lengths: &[usize]) -> NativeEncodedTier1CodeBlock {
    let mut cumulative = 0usize;
    let last = lengths.len().saturating_sub(1);
    let passes = lengths
        .iter()
        .enumerate()
        .map(|(index, &length)| {
            cumulative += length;
            pass(index as u16, length, cumulative, index == last)
        })
        .collect();
    NativeEncodedTier1CodeBlock {
        tile_index: 0,
        resolution: 0,
        band: BandOrientation::Ll,
        x0: 0,
        y0,
        x1: 1,
        y1: y0 + 1,
        magnitude_bitplanes: 8,
        zero_bitplanes,
        block_class: BlockClass::default(),
        payload: vec![0xa5; cumulative],
        passes,
    }
}

fn band(
    resolution: u8,
    orientation: BandOrientation,
    blocks: Vec<NativeEncodedTier1CodeBlock>,
) -> NativeEncodedTier1Band {
    NativeEncodedTier1Band {
        resolution,
        band: orientation,
        blocks,
    }
}

fn selection(
    layout: &NativeEncodedTier1Layout,
    choose: impl Fn(usize, usize, &NativeEncodedTier1CodeBlock) -> u16,
) -> NativeTier1SelectionLayout {
    NativeTier1SelectionLayout {
        bands: layout
            .bands
            .iter()
            .enumerate()
            .map(|(band_index, band)| NativeTier1SelectionBand {
                resolution: band.resolution,
                band: band.band,
                selected_passes: band
                    .blocks
                    .iter()
                    .enumerate()
                    .map(|(block_index, block)| {
                        choose(band_index, block_index, block)
                            .min(u16::try_from(block.passes.len()).unwrap_or(u16::MAX))
                    })
                    .collect(),
            })
            .collect(),
    }
}

/// Largest prefix no longer than `desired` whose final pass has coded bytes.
fn select_passes(block: &NativeEncodedTier1CodeBlock, desired: usize) -> u16 {
    let mut passes = desired.min(block.passes.len());
    while passes > 0 && block.passes[passes - 1].cumulative_length == 0 {
        passes -= 1;
    }
    passes as u16
}

fn frontier_components(layouts: &[NativeEncodedTier1Layout]) -> Vec<Vec<FrontierBand>> {
    layouts
        .iter()
        .map(|layout| {
            layout
                .bands
                .iter()
                .map(|band| FrontierBand {
                    resolution: band.resolution,
                    blocks: band
                        .blocks
                        .iter()
                        .map(|block| (block.y0, block.zero_bitplanes))
                        .collect(),
                })
                .collect()
        })
        .collect()
}

fn push_choice(
    choices: &mut Vec<BlockChoice>,
    bodies: &mut Vec<Vec<u8>>,
    block: &NativeEncodedTier1CodeBlock,
    passes: u16,
) {
    let passes = usize::from(passes).min(block.passes.len());
    let bytes = if passes == 0 {
        0
    } else {
        block.passes[passes - 1].cumulative_length
    };
    assert!(
        bytes <= block.payload.len(),
        "selected prefix exceeds payload"
    );
    choices.push(BlockChoice {
        passes: passes as u16,
        bytes,
    });
    bodies.push(block.payload[..bytes].to_vec());
}

fn choices_and_bodies(
    layouts: &[NativeEncodedTier1Layout],
    selections: &[NativeTier1SelectionLayout],
) -> (Vec<BlockChoice>, Vec<Vec<u8>>) {
    let mut choices = Vec::new();
    let mut bodies = Vec::new();
    for (layout, selection) in layouts.iter().zip(selections) {
        for (band, selected_band) in layout.bands.iter().zip(&selection.bands) {
            for (block, &passes) in band.blocks.iter().zip(&selected_band.selected_passes) {
                push_choice(&mut choices, &mut bodies, block, passes);
            }
        }
    }
    (choices, bodies)
}

fn real_payload(
    layouts: &[NativeEncodedTier1Layout],
    selections: &[NativeTier1SelectionLayout],
    order: ProgressionOrder,
) -> crate::t2::TilePartPayload {
    build_tile_part_payload_for_tile_components_owned(0, layouts.to_vec(), Some(selections), order)
        .expect("real tile part payload")
}

fn payload_bytes(payload: &crate::t2::TilePartPayload) -> Vec<u8> {
    let mut bytes = Vec::new();
    payload.write_to(&mut bytes).expect("write payload");
    bytes
}

/// Prices every block one at a time, then checks priced length and emitted
/// bytes against the independent native writer.
fn assert_matches_writer(
    layouts: &[NativeEncodedTier1Layout],
    selections: &[NativeTier1SelectionLayout],
    order: ProgressionOrder,
) {
    let (choices, bodies) = choices_and_bodies(layouts, selections);
    let mut frontier = FrontierPackets::new(frontier_components(layouts), order);
    for (id, &choice) in choices.iter().enumerate() {
        assert!(
            frontier.try_set(id, choice, usize::MAX),
            "set block {id} for {order:?}"
        );
    }
    let real = real_payload(layouts, selections, order);
    assert_eq!(frontier.payload_len(), real.byte_len(), "priced {order:?}");
    assert_eq!(frontier.choices(), choices.as_slice());

    let expected = payload_bytes(&real);
    let assembled = frontier.finish(bodies).expect("frontier finish");
    assert_eq!(assembled.byte_len(), real.byte_len());
    assert_eq!(payload_bytes(&assembled), expected, "bytes for {order:?}");
}

fn mixed_layouts() -> Vec<NativeEncodedTier1Layout> {
    let component0 = NativeEncodedTier1Layout {
        bands: vec![
            band(
                0,
                BandOrientation::Ll,
                vec![
                    block(0, 3, &[1, 2, 3]),
                    block(0, 0, &[5]),
                    block(0, 7, &[1, 1, 1, 1, 1, 1]),
                    block(4, 1, &[]),
                    block(4, 2, &[40, 10]),
                    block(4, 0, &[200]),
                ],
            ),
            band(
                1,
                BandOrientation::Hl,
                vec![block(0, 2, &[40]), block(0, 0, &[200, 100])],
            ),
            band(1, BandOrientation::Hh, vec![block(1, 9, &[1])]),
            band(2, BandOrientation::Hh, vec![]),
        ],
    };
    let component1 = NativeEncodedTier1Layout {
        bands: vec![
            band(0, BandOrientation::Ll, vec![block(0, 0, &[1, 2])]),
            band(2, BandOrientation::Hh, vec![block(0, 5, &[7, 7, 7])]),
        ],
    };
    vec![component0, component1]
}

fn mixed_selection(layout: &NativeEncodedTier1Layout) -> NativeTier1SelectionLayout {
    selection(layout, |band_index, block_index, block| {
        let desired = match (band_index + block_index) % 4 {
            0 => 0,
            1 => 1,
            2 => block.passes.len() / 2,
            _ => block.passes.len(),
        };
        select_passes(block, desired)
    })
}

const ALL_ORDERS: [ProgressionOrder; 5] = [
    ProgressionOrder::Lrcp,
    ProgressionOrder::Rlcp,
    ProgressionOrder::Rpcl,
    ProgressionOrder::Pcrl,
    ProgressionOrder::Cprl,
];

// ---------------------------------------------------------------------------
// Differential tests against the native writer
// ---------------------------------------------------------------------------

#[test]
fn differential_mixed_layouts_all_progression_orders() {
    let layouts = mixed_layouts();
    let selections = layouts.iter().map(mixed_selection).collect::<Vec<_>>();
    for order in ALL_ORDERS {
        assert_matches_writer(&layouts, &selections, order);
    }
}

#[test]
fn differential_real_placeholder_layout_all_progression_orders() {
    let (width, height) = (100usize, 70usize);
    let data = (0..width * height)
        .map(|index| ((index * 37) % 255) as i32 - 128)
        .collect();
    let coefficients = NativeComponentCoefficients {
        x0: 0,
        y0: 0,
        width,
        height,
        levels: 2,
        data,
    };
    let layout = build_component_layout(
        &coefficients,
        CodeBlockSize {
            width: 32,
            height: 32,
        },
    )
    .expect("build layout");
    let analyzed = analyze_component_layout(&layout);
    let layouts = vec![encode_placeholder_tier1(&analyzed)];
    let selections = layouts
        .iter()
        .map(|layout| {
            selection(layout, |band_index, block_index, block| {
                let desired = if (band_index + block_index) % 5 == 0 {
                    block.passes.len()
                } else {
                    (block.passes.len() + 1) / 3
                };
                select_passes(block, desired)
            })
        })
        .collect::<Vec<_>>();
    for order in ALL_ORDERS {
        assert_matches_writer(&layouts, &selections, order);
    }
}

#[test]
fn differential_numpasses_boundaries() {
    let counts = [1usize, 2, 3, 5, 6, 36, 37, 164];
    let blocks = counts
        .iter()
        .map(|&count| block(0, 0, &vec![1; count]))
        .collect();
    let layouts = vec![NativeEncodedTier1Layout {
        bands: vec![band(0, BandOrientation::Ll, blocks)],
    }];
    let selections = layouts
        .iter()
        .map(|layout| {
            selection(layout, |_, block_index, block| {
                counts[block_index].min(block.passes.len()) as u16
            })
        })
        .collect::<Vec<_>>();
    for order in ALL_ORDERS {
        assert_matches_writer(&layouts, &selections, order);
    }
}

#[test]
fn differential_lblock_transitions() {
    let lengths = [1usize, 8, 127, 128, 255, 256, 1024, 70_000];
    let blocks = lengths
        .iter()
        .map(|&length| block(0, 0, &[length]))
        .collect();
    let layouts = vec![NativeEncodedTier1Layout {
        bands: vec![band(0, BandOrientation::Ll, blocks)],
    }];
    let selections = layouts
        .iter()
        .map(|layout| selection(layout, |_, _, block| select_passes(block, 1)))
        .collect::<Vec<_>>();
    for order in ALL_ORDERS {
        assert_matches_writer(&layouts, &selections, order);
    }
}

#[test]
fn differential_stuffing_emits_ff_bytes() {
    let blocks = (0..6).map(|_| block(0, 0, &vec![1; 164])).collect();
    let layouts = vec![NativeEncodedTier1Layout {
        bands: vec![band(0, BandOrientation::Ll, blocks)],
    }];
    let selections = layouts
        .iter()
        .map(|layout| {
            selection(layout, |_, _, block| {
                select_passes(block, block.passes.len())
            })
        })
        .collect::<Vec<_>>();
    let expected = payload_bytes(&real_payload(&layouts, &selections, ProgressionOrder::Lrcp));
    assert!(
        expected.contains(&0xff),
        "fixture should exercise 0xff stuffing"
    );
    assert_matches_writer(&layouts, &selections, ProgressionOrder::Lrcp);
}

// ---------------------------------------------------------------------------
// Empty packets and defaults
// ---------------------------------------------------------------------------

#[test]
fn default_choices_price_each_packet_as_an_empty_packet() {
    let layouts = mixed_layouts();
    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);
    // component 0 has resolutions 0, 1 and 2; component 1 has 0 and 2.
    assert_eq!(frontier.payload_len(), 5);
    assert!(
        frontier
            .choices()
            .iter()
            .all(|choice| *choice == BlockChoice::default())
    );

    let bodies = vec![Vec::new(); frontier.choices().len()];
    let payload = frontier.finish(bodies).expect("finish empty frontier");
    assert_eq!(payload_bytes(&payload), vec![0x00; 5]);
}

#[test]
fn all_zero_selection_matches_writer() {
    let layouts = mixed_layouts();
    let selections = layouts
        .iter()
        .map(|layout| selection(layout, |_, _, _| 0))
        .collect::<Vec<_>>();
    for order in ALL_ORDERS {
        assert_matches_writer(&layouts, &selections, order);
    }
}

// ---------------------------------------------------------------------------
// Multiple tiles in one frontier
// ---------------------------------------------------------------------------

/// Two independent tiles with their priced choices and bodies.
fn two_tiles() -> (
    Vec<NativeEncodedTier1Layout>,
    Vec<NativeTier1SelectionLayout>,
    Vec<NativeEncodedTier1Layout>,
    Vec<NativeTier1SelectionLayout>,
) {
    let first = mixed_layouts();
    let second = mixed_layouts();
    let first_selections = first.iter().map(mixed_selection).collect::<Vec<_>>();
    // A different selection on the second tile makes tile grouping observable:
    // a swapped packet range would emit the wrong body bytes.
    let second_selections = second
        .iter()
        .map(|layout| {
            selection(layout, |_, _, block| {
                select_passes(block, block.passes.len())
            })
        })
        .collect::<Vec<_>>();
    (first, first_selections, second, second_selections)
}

#[test]
fn multitile_appends_layouts_in_tile_order() {
    let (first, first_selections, second, second_selections) = two_tiles();
    for order in ALL_ORDERS {
        let (mut choices, mut bodies) = choices_and_bodies(&first, &first_selections);
        let offset = choices.len();
        let (second_choices, second_bodies) = choices_and_bodies(&second, &second_selections);
        choices.extend(second_choices);
        bodies.extend(second_bodies);

        let mut frontier = FrontierPackets::new_multitile(
            vec![frontier_components(&first), frontier_components(&second)],
            order,
        );
        assert_eq!(frontier.choices().len(), choices.len());
        for (id, &choice) in choices.iter().enumerate() {
            assert!(frontier.try_set(id, choice, usize::MAX), "set block {id}");
        }

        let expected_first = real_payload(&first, &first_selections, order);
        let expected_second = real_payload(&second, &second_selections, order);
        assert_eq!(
            frontier.payload_len(),
            expected_first.byte_len() + expected_second.byte_len(),
            "combined price for {order:?}"
        );

        let payloads = frontier.finish_tiles(bodies).expect("finish tiles");
        assert_eq!(payloads.len(), 2, "one payload per tile");
        assert_eq!(payload_bytes(&payloads[0]), payload_bytes(&expected_first));
        assert_eq!(payload_bytes(&payloads[1]), payload_bytes(&expected_second));
        assert!(offset > 0);
    }
}

#[test]
fn multitile_empty_packet_count_matches_progression_layout() {
    // Tiny edge-like bands: every resolution keeps a packet even with no
    // blocks, and each tile keeps its own progression sequence.
    let tile = || {
        vec![
            vec![
                FrontierBand {
                    resolution: 0,
                    blocks: vec![(0, 0)],
                },
                FrontierBand {
                    resolution: 1,
                    blocks: Vec::new(),
                },
                FrontierBand {
                    resolution: 2,
                    blocks: vec![(0, 0)],
                },
            ],
            vec![
                FrontierBand {
                    resolution: 0,
                    blocks: Vec::new(),
                },
                FrontierBand {
                    resolution: 1,
                    blocks: vec![(1, 0)],
                },
                FrontierBand {
                    resolution: 2,
                    blocks: Vec::new(),
                },
            ],
        ]
    };
    for order in ALL_ORDERS {
        let mut frontier = FrontierPackets::new_multitile(vec![tile(), tile()], order);
        // Two tiles x two components x three resolutions, one byte each.
        assert_eq!(frontier.payload_len(), 2 * 2 * 3);
    }
}

#[test]
fn multitile_batch_spans_the_tile_boundary() {
    let (first, first_selections, second, second_selections) = two_tiles();
    let (mut choices, _) = choices_and_bodies(&first, &first_selections);
    let (second_choices, _) = choices_and_bodies(&second, &second_selections);
    choices.extend(second_choices);
    let changes = choices
        .iter()
        .enumerate()
        .map(|(id, &choice)| (id, choice))
        .collect::<Vec<_>>();

    let mut frontier = FrontierPackets::new_multitile(
        vec![frontier_components(&first), frontier_components(&second)],
        ProgressionOrder::Lrcp,
    );
    let empty = frontier.payload_len();
    assert!(frontier.try_batch(&changes, usize::MAX));
    assert!(frontier.payload_len() > empty);

    // An atomic batch that cannot fit leaves every price untouched.
    let before = frontier.payload_len();
    let mut tighter = FrontierPackets::new_multitile(
        vec![frontier_components(&first), frontier_components(&second)],
        ProgressionOrder::Lrcp,
    );
    assert!(!tighter.try_batch(&changes, before - 1));
    assert_eq!(tighter.payload_len(), empty);
}

// ---------------------------------------------------------------------------
// Rollback, batching and validation
// ---------------------------------------------------------------------------

#[test]
fn rejected_proposals_roll_back_choices_and_prices() {
    let layouts = mixed_layouts();
    let selections = layouts.iter().map(mixed_selection).collect::<Vec<_>>();
    let (choices, bodies) = choices_and_bodies(&layouts, &selections);
    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);

    let first = choices.iter().position(|choice| choice.bytes > 0).unwrap();
    assert!(frontier.try_set(first, choices[first], usize::MAX));
    let before_choices = frontier.choices().to_vec();
    let before_len = frontier.payload_len();

    let other = choices
        .iter()
        .enumerate()
        .find(|&(id, choice)| id != first && choice.bytes > 0)
        .map(|(id, _)| id)
        .unwrap();
    assert!(!frontier.try_set(other, choices[other], 0));
    assert_eq!(frontier.choices(), before_choices.as_slice());
    assert_eq!(frontier.payload_len(), before_len);

    assert!(!frontier.try_batch(
        &[(other, choices[other]), (other, choices[other])],
        usize::MAX
    ));
    assert_eq!(frontier.choices(), before_choices.as_slice());
    assert_eq!(frontier.payload_len(), before_len);

    let block_count = frontier.choices().len();
    assert!(!frontier.try_set(block_count, BlockChoice::default(), usize::MAX));
    assert_eq!(frontier.choices().len(), block_count);

    // Commit everything and match the independent writer.
    for (id, &choice) in choices.iter().enumerate() {
        assert!(frontier.try_set(id, choice, usize::MAX));
    }
    let real = real_payload(&layouts, &selections, ProgressionOrder::Lrcp);
    assert_eq!(frontier.payload_len(), real.byte_len());
    let assembled = frontier.finish(bodies).expect("finish after rollback");
    assert_eq!(payload_bytes(&assembled), payload_bytes(&real));
}

#[test]
fn batch_reprices_touched_packets_once_and_matches_writer() {
    let layouts = mixed_layouts();
    let selections = layouts.iter().map(mixed_selection).collect::<Vec<_>>();
    let (choices, bodies) = choices_and_bodies(&layouts, &selections);
    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Rpcl);

    // Ids 0 and 1 share component 0's resolution 0 packet; id 6 is in its
    // resolution 1 packet.
    let changes = vec![(0, choices[0]), (1, choices[1]), (6, choices[6])];
    assert!(frontier.try_batch(&changes, usize::MAX));
    for (id, &choice) in choices.iter().enumerate() {
        if changes.iter().any(|&(changed, _)| changed == id) {
            continue;
        }
        assert!(frontier.try_set(id, choice, usize::MAX));
    }

    let real = real_payload(&layouts, &selections, ProgressionOrder::Rpcl);
    assert_eq!(frontier.payload_len(), real.byte_len());
    let assembled = frontier.finish(bodies).expect("finish batch");
    assert_eq!(payload_bytes(&assembled), payload_bytes(&real));
}

#[test]
fn finish_rejects_body_count_and_length_mismatches() {
    let layouts = mixed_layouts();
    let frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);
    let block_count = frontier.choices().len();
    assert!(frontier.finish(vec![Vec::new(); block_count + 1]).is_err());

    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);
    assert!(frontier.try_set(
        0,
        BlockChoice {
            passes: 1,
            bytes: 4
        },
        usize::MAX
    ));
    let mut bodies = vec![Vec::new(); block_count];
    bodies[0] = vec![0x11];
    assert!(frontier.finish(bodies).is_err());
}

#[test]
fn finish_truncates_full_block_payloads_to_the_priced_prefix() {
    let layouts = mixed_layouts();
    let selections = layouts.iter().map(mixed_selection).collect::<Vec<_>>();
    let (choices, _) = choices_and_bodies(&layouts, &selections);
    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);
    for (id, &choice) in choices.iter().enumerate() {
        assert!(frontier.try_set(id, choice, usize::MAX));
    }
    let full_bodies = layouts
        .iter()
        .flat_map(|layout| layout.bands.iter())
        .flat_map(|band| band.blocks.iter())
        .map(|block| block.payload.clone())
        .collect::<Vec<_>>();
    let real = real_payload(&layouts, &selections, ProgressionOrder::Lrcp);
    let assembled = frontier.finish(full_bodies).expect("finish full payloads");
    assert_eq!(payload_bytes(&assembled), payload_bytes(&real));
}

#[test]
fn header_stuffing_validation_follows_annex_b101() {
    assert!(validate_header_stuffing(&[0x00]).is_ok());
    assert!(validate_header_stuffing(&[0xff, 0x00]).is_ok());
    assert!(validate_header_stuffing(&[0xff, 0x7f]).is_ok());
    assert!(validate_header_stuffing(&[0xff, 0x8f]).is_err());
    assert!(validate_header_stuffing(&[0xff, 0x90]).is_err());
    assert!(validate_header_stuffing(&[0xff]).is_err());
}

// ---------------------------------------------------------------------------
// Reserve-bounded deferred pricing
// ---------------------------------------------------------------------------

fn selection_from_choices(
    layouts: &[NativeEncodedTier1Layout],
    choices: &[BlockChoice],
) -> Vec<NativeTier1SelectionLayout> {
    let mut id = 0usize;
    layouts
        .iter()
        .map(|layout| NativeTier1SelectionLayout {
            bands: layout
                .bands
                .iter()
                .map(|band| NativeTier1SelectionBand {
                    resolution: band.resolution,
                    band: band.band,
                    selected_passes: band
                        .blocks
                        .iter()
                        .map(|_| {
                            let passes = choices[id].passes;
                            id += 1;
                            passes
                        })
                        .collect(),
                })
                .collect(),
        })
        .collect()
}

#[test]
fn payload_upper_bound_covers_wide_sparse_deep_and_large_lengths() {
    let wide = (0..400)
        .map(|index| (index / 20, (index % 256) as u8))
        .collect::<Vec<_>>();
    let deep = (0..32 * 32)
        .map(|index| (index / 32, (index % 17) as u8))
        .collect::<Vec<_>>();
    let components = vec![vec![
        FrontierBand {
            resolution: 0,
            blocks: wide,
        },
        FrontierBand {
            resolution: 1,
            blocks: deep,
        },
        FrontierBand {
            resolution: 2,
            blocks: Vec::new(),
        },
    ]];
    let mut frontier = FrontierPackets::new(components, ProgressionOrder::Lrcp);
    let block_count = frontier.choices().len();
    // All-empty: three packets, each exactly one byte.
    assert_eq!(frontier.payload_upper_bound(), 3);
    assert_eq!(frontier.payload_len(), 3);

    // Small, boundary and very large (but representable) segment lengths.
    let lengths = [0usize, 1, 127, 128, 1024, 1 << 20, 1 << 31];
    for id in 0..block_count {
        let choice = BlockChoice {
            passes: ((id % 164) + 1) as u16,
            bytes: lengths[id % lengths.len()],
        };
        assert!(frontier.try_set(id, choice, usize::MAX), "set block {id}");
    }
    assert!(
        frontier.dirty_count > 0,
        "bulk commits should defer pricing"
    );
    let body = frontier.body_total;
    let upper = frontier.payload_upper_bound();
    let exact = frontier.payload_len(); // synchronizes
    assert!(exact <= upper);
    assert!(exact >= body);
    // The bounded header slack stays tiny next to a multi-gigabyte body.
    assert!(upper - exact <= exact / 8 + 64, "slack {}", upper - exact);
}

#[test]
fn empty_and_typical_masks_have_sharp_bounds() {
    let layouts = mixed_layouts();
    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);
    let packet_count = 5;
    assert_eq!(frontier.payload_upper_bound(), packet_count);
    assert_eq!(frontier.payload_len(), packet_count);

    let selections = layouts.iter().map(mixed_selection).collect::<Vec<_>>();
    let (choices, _) = choices_and_bodies(&layouts, &selections);
    for (id, &choice) in choices.iter().enumerate() {
        assert!(frontier.try_set(id, choice, usize::MAX));
    }
    let upper = frontier.payload_upper_bound();
    let exact = frontier.payload_len();
    assert!(upper >= exact);
    // The tag-tree bound is node-count based, not a per-block constant.
    assert!(upper - exact <= exact.max(64));
}

#[test]
fn pass_count_contract_stops_at_164_without_partial_mutation() {
    let components = vec![vec![FrontierBand {
        resolution: 0,
        blocks: vec![(0, 4), (0, 2)],
    }]];
    let mut frontier = FrontierPackets::new(components, ProgressionOrder::Lrcp);

    assert!(frontier.try_set(
        0,
        BlockChoice {
            passes: 164,
            bytes: 1
        },
        usize::MAX
    ));
    assert_eq!(frontier.choices()[0].passes, 164);

    let rejected = [
        BlockChoice {
            passes: 165,
            bytes: 1,
        },
        BlockChoice {
            passes: 256,
            bytes: 1,
        },
        BlockChoice {
            passes: 0,
            bytes: 1,
        },
    ];
    for bad in rejected {
        assert!(!frontier.try_set(0, bad, usize::MAX), "accepted {bad:?}");
        assert_eq!(frontier.choices()[0].passes, 164);
    }

    let snapshot = frontier.choices().to_vec();
    for bad in rejected {
        assert!(!frontier.try_batch(
            &[
                (
                    0,
                    BlockChoice {
                        passes: 1,
                        bytes: 1
                    }
                ),
                (1, bad),
            ],
            usize::MAX
        ));
        assert_eq!(frontier.choices(), snapshot.as_slice());
    }
}

#[test]
fn random_updates_keep_upper_bound_above_exact() {
    let layouts = mixed_layouts();
    let selections = layouts.iter().map(mixed_selection).collect::<Vec<_>>();
    let (choices, _) = choices_and_bodies(&layouts, &selections);
    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);
    let mut state = 0x1234_5678u32;
    for step in 0..200 {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let id = (state as usize) % choices.len();
        let pick = (state >> 8) as usize % 3;
        let choice = match pick {
            0 => BlockChoice::default(),
            1 => choices[(id + step) % choices.len()],
            _ => BlockChoice {
                passes: ((state >> 16) % 165) as u16,
                bytes: 1usize << ((state >> 20) % 25),
            },
        };
        if !choice.is_valid() {
            continue;
        }
        let _accepted = frontier.try_set(id, choice, usize::MAX);
        let upper = frontier.payload_upper_bound();
        let exact = frontier.payload_len();
        assert!(exact <= upper, "step {step}: {exact} > {upper}");
    }
}

#[test]
fn deferred_commits_synchronize_to_the_writer_exactly() {
    let layouts = mixed_layouts();
    let selections = layouts.iter().map(mixed_selection).collect::<Vec<_>>();
    let (choices, bodies) = choices_and_bodies(&layouts, &selections);
    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);

    for (id, &choice) in choices.iter().enumerate() {
        assert!(frontier.try_set(id, choice, usize::MAX));
    }
    // Repeated dirty mismatches in the same packets must still synchronize.
    for _ in 0..3 {
        assert!(frontier.try_set(0, BlockChoice::default(), usize::MAX));
        assert!(frontier.try_set(0, choices[0], usize::MAX));
    }
    assert!(frontier.dirty_count > 0);

    let real = real_payload(&layouts, &selections, ProgressionOrder::Lrcp);
    assert_eq!(frontier.payload_len(), real.byte_len());
    let assembled = frontier.finish(bodies).expect("finish deferred frontier");
    assert_eq!(payload_bytes(&assembled), payload_bytes(&real));
}

#[test]
fn near_cap_and_batch_rejections_roll_back_while_dirty() {
    let layouts = mixed_layouts();
    let selections = layouts.iter().map(mixed_selection).collect::<Vec<_>>();
    let (choices, _) = choices_and_bodies(&layouts, &selections);
    let mut frontier = FrontierPackets::new(frontier_components(&layouts), ProgressionOrder::Lrcp);

    for (id, &choice) in choices.iter().enumerate().take(4) {
        assert!(frontier.try_set(id, choice, usize::MAX));
    }
    assert!(frontier.dirty_count > 0);
    let before_choices = frontier.choices().to_vec();
    let before_body = frontier.body_total;
    let exact = frontier.payload_len(); // synchronize before the probes
    assert_eq!(frontier.dirty_count, 0);

    let real = real_payload(
        &layouts,
        &selection_from_choices(&layouts, &before_choices),
        ProgressionOrder::Lrcp,
    );
    assert_eq!(exact, real.byte_len());
    let current = before_choices[0];
    assert!(!frontier.try_set(0, current, exact.saturating_sub(1)));
    assert!(frontier.try_set(0, current, exact));

    // A batch is atomic: the same changes are rejected at a low cap, then
    // accepted together at an unbounded cap.
    let batch = vec![(4, choices[4]), (5, choices[5]), (6, choices[6])];
    assert!(!frontier.try_batch(&batch, 0));
    assert_eq!(frontier.choices(), before_choices.as_slice());
    assert_eq!(frontier.body_total, before_body);
    assert!(frontier.try_batch(&batch, usize::MAX));

    for (id, &choice) in choices.iter().enumerate().skip(7) {
        assert!(frontier.try_set(id, choice, usize::MAX));
    }
    let real = real_payload(&layouts, &selections, ProgressionOrder::Lrcp);
    assert_eq!(frontier.payload_len(), real.byte_len());
}

fn frontier_with_blocks(count: usize) -> FrontierPackets {
    let blocks = (0..count)
        .map(|index| (index / 100, (index % 8) as u8))
        .collect();
    FrontierPackets::new(
        vec![vec![FrontierBand {
            resolution: 0,
            blocks,
        }]],
        ProgressionOrder::Lrcp,
    )
}

#[test]
fn ordered_large_batch_is_accepted() {
    let count = 10_000;
    let mut frontier = frontier_with_blocks(count);
    let changes = (0..count)
        .map(|id| {
            (
                id,
                BlockChoice {
                    passes: 1,
                    bytes: 1,
                },
            )
        })
        .collect::<Vec<_>>();
    assert!(frontier.try_batch(&changes, usize::MAX));
    assert!(frontier.choices().iter().all(|choice| choice.passes == 1));
}

#[test]
fn unordered_small_batch_is_accepted() {
    let mut frontier = frontier_with_blocks(64);
    let change = BlockChoice {
        passes: 1,
        bytes: 1,
    };
    let changes = [(5, change), (0, change), (7, change), (2, change)];
    assert!(frontier.try_batch(&changes, usize::MAX));
    for (id, _) in changes {
        assert_eq!(frontier.choices()[id], change);
    }
}

#[test]
fn duplicate_batches_are_rejected_without_mutation() {
    let mut frontier = frontier_with_blocks(64);
    let before = frontier.choices().to_vec();
    let change = BlockChoice {
        passes: 1,
        bytes: 1,
    };
    let duplicate_batches = [
        vec![(3, change), (3, change)],                           // adjacent
        vec![(0, change), (1, change), (0, change)],              // non-adjacent, unsorted
        vec![(4, change), (5, change), (6, change), (4, change)], // sorted run then repeat
    ];
    for batch in duplicate_batches {
        assert!(!frontier.try_batch(&batch, usize::MAX));
        assert_eq!(frontier.choices(), before.as_slice());
    }
}
