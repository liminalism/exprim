pub(crate) mod cursor;
mod packed;

use crate::dwt::norms::reversible_exponent;
#[cfg(feature = "counters")]
use crate::encode::counters;
use crate::encode::profile_enter;
use crate::j2k::decode_markers::CodeBlockStyle;
use crate::mq::{MqCoder, MqSnapshot, T1_CTXNO_AGG, T1_CTXNO_UNI, T1_CTXNO_ZC};
use crate::plan::BandOrientation;
use crate::profile::{BlockClass, classify_from_nonzero_fraction};
use crate::simd::PRIMITIVES;
use crate::tier1::consts::{T1_SIGMA_S, T1_SIGMA_SE, T1_SIGMA_SW};
use crate::tier1::flags::FlagGrid;
use crate::tier1::helpers::{
    magnitude_context, sign_context, sign_prediction_bit, zero_coding_context,
};

use rayon::prelude::*;

/// Maximum bitplane count signalled for a subband in the codestream.
/// Per ISO 15444-1 Annex E: Mb(b) = guard_bits - 1 + expn(b). For reversible
/// 5/3 with precision P, expn(b) = P + band_gain(b).
pub(crate) fn band_max_bitplanes(precision: u32, guard_bits: u8, band: BandOrientation) -> u8 {
    let expn = reversible_exponent(precision, band);
    guard_bits.saturating_sub(1).saturating_add(expn)
}

use super::NativeComponentCoefficients;
#[cfg(test)]
use super::layout::{NativeCodeBlock, NativeComponentLayout};
use crate::plan::CodeBlockSize;
use crate::tiling::{CodeBlockRect, TileComponentRect, codeblock_rects_for_subband, subband_rects};

// ---------------------------------------------------------------------------
// Public data types (unchanged)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeTier1CodeBlock {
    pub tile_index: u16,
    pub resolution: u8,
    pub band: BandOrientation,
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub width: usize,
    pub height: usize,
    pub coefficient_count: usize,
    pub max_magnitude: u32,
    pub magnitude_bitplanes: u8,
    pub zero_bitplanes: u8,
    /// Fraction of quantized coefficients that are non-zero (0.0–1.0).
    pub nonzero_fraction: f32,
    /// Empty when a default-style worker already holds packed columns.
    pub coefficients: Vec<i32>,
}

/// Superseded, along with [`NativeTier1Layout`], by the tile-aware
/// non-grouped encode path (`encode_component_coefficients_for_tile_with_max_bitplanes`).
/// Kept under `#[cfg(test)]`; see `native::layout`'s module doc comment.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeTier1Band {
    pub resolution: u8,
    pub band: BandOrientation,
    pub blocks: Vec<NativeTier1CodeBlock>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeTier1Layout {
    pub bands: Vec<NativeTier1Band>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeEncodedTier1CodeBlock {
    pub tile_index: u16,
    pub resolution: u8,
    pub band: BandOrientation,
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub magnitude_bitplanes: u8,
    pub zero_bitplanes: u8,
    pub block_class: BlockClass,
    pub payload: Vec<u8>,
    pub passes: Vec<NativeEncodedTier1Pass>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeEncodedTier1Band {
    pub resolution: u8,
    pub band: BandOrientation,
    pub blocks: Vec<NativeEncodedTier1CodeBlock>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeEncodedTier1Layout {
    pub bands: Vec<NativeEncodedTier1Band>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeTier1SelectionBand {
    pub resolution: u8,
    pub band: BandOrientation,
    pub selected_passes: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeTier1SelectionLayout {
    pub bands: Vec<NativeTier1SelectionBand>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeTier1PassKind {
    SignificancePropagation,
    MagnitudeRefinement,
    Cleanup,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeTier1PassTermination {
    /// Plain FLUSH termination (C.3.5).
    TermAll,
    /// Predictable termination (D.4.2 ERTERM), selected by
    /// [`CodeBlockStyle::predictable_termination`].
    ErTerm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeTier1PassCodingMode {
    Mq,
    /// Bypass (raw) coding of lower bit-planes (ISO/IEC 15444-1 Annex D.6),
    /// selected by [`CodeBlockStyle::bypass`].
    Raw,
}

/// How the byte length of a coding pass that shares a terminated segment is
/// derived.
///
/// Only the exact byte-target irreversible single-layer encode opts into
/// [`Self::Interval`]: there the pass budget is spent by selecting prefixes, so
/// a pass length that is too long takes bytes from another pass. Lossless and
/// every other lane keep the conservative rule, which costs no snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeTier1LengthPolicy {
    /// Write position plus the bytes the MQ registers may still hold.
    Conservative,
    /// Shortest prefix of the final segment the Annex C decoder still
    /// reproduces the pass from, resolved from the captured interval.
    Interval,
}

impl NativeTier1LengthPolicy {
    fn captures_interval(self) -> bool {
        self == Self::Interval
    }
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct NativeTier1Pass {
    pub kind: NativeTier1PassKind,
    pub bitplane: u8,
    pub pass_index: u16,
    pub coding_mode: NativeTier1PassCodingMode,
    pub termination: NativeTier1PassTermination,
    pub segmark: bool,
    pub significant_before: usize,
    pub newly_significant: usize,
    pub significant_after: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeEncodedTier1Pass {
    pub kind: NativeTier1PassKind,
    pub bitplane: u8,
    pub pass_index: u16,
    pub coding_mode: NativeTier1PassCodingMode,
    pub termination: NativeTier1PassTermination,
    pub segmark: bool,
    /// True when this pass is followed by an MQ termination, starting a new
    /// length-signaling segment in the packet header.
    pub is_terminated: bool,
    pub newly_significant: usize,
    /// Number of already-significant coefficients present when this pass ran.
    /// Non-zero only for MagnitudeRefinement: these are the samples the MR pass
    /// actually refines, giving them non-zero distortion credit in PCRD.
    pub significant_before: usize,
    pub length: usize,
    pub cumulative_length: usize,
    pub distortion_hint: u32,
    /// Annex J ΔMSE numerator in quantized-coefficient units (pre-scaling by
    /// quant_step² × subband_weight). Computed from actual coefficient values;
    /// rate.rs scales this to image-domain MSE for PCRD slope calculation.
    pub mse_numerator: f64,
}

// ---------------------------------------------------------------------------
// Analysis phase (entry point)
// ---------------------------------------------------------------------------

/// Default 8-bit/2-guard-bit analysis preset. Only exercised by tests; the
/// production encode path always calls [`analyze_component_layout_with`] or
/// [`analyze_component_layout_with_max_bitplanes`] with explicit precision.
#[cfg(test)]
pub(crate) fn analyze_component_layout(layout: &NativeComponentLayout) -> NativeTier1Layout {
    analyze_component_layout_with(layout, 8, 2)
}

#[cfg(test)]
pub(crate) fn analyze_component_layout_with_max_bitplanes<F>(
    layout: &NativeComponentLayout,
    mut max_bitplanes_for_subband: F,
) -> NativeTier1Layout
where
    F: FnMut(u8, BandOrientation) -> u8,
{
    let mut bands = Vec::with_capacity(layout.subbands.len());
    let mut jobs = Vec::new();

    for (band_index, subband) in layout.subbands.iter().enumerate() {
        let mb = max_bitplanes_for_subband(subband.resolution, subband.band);
        bands.push(NativeTier1Band {
            resolution: subband.resolution,
            band: subband.band,
            blocks: Vec::with_capacity(subband.codeblocks.len()),
        });
        jobs.extend(
            subband
                .codeblocks
                .iter()
                .map(|block| (band_index, subband.resolution, subband.band, mb, block)),
        );
    }

    let analyzed: Vec<_> = jobs
        .par_iter()
        .map(|&(band_index, resolution, band, mb, block)| {
            (band_index, analyze_codeblock(resolution, band, mb, block))
        })
        .collect();

    for (band_index, block) in analyzed {
        bands[band_index].blocks.push(block);
    }

    NativeTier1Layout { bands }
}

#[cfg(test)]
pub(crate) fn analyze_component_layout_with(
    layout: &NativeComponentLayout,
    precision: u32,
    guard_bits: u8,
) -> NativeTier1Layout {
    analyze_component_layout_with_max_bitplanes(layout, |_, band| {
        band_max_bitplanes(precision, guard_bits, band)
    })
}

#[cfg(test)]
pub(crate) fn encode_component_coefficients_with_max_bitplanes<F>(
    coefficients: &NativeComponentCoefficients,
    component_index: u16,
    code_block_size: CodeBlockSize,
    max_bitplanes_for_subband: F,
) -> NativeEncodedTier1Layout
where
    F: FnMut(u8, BandOrientation) -> u8,
{
    encode_component_coefficients_for_tile_with_max_bitplanes(
        coefficients,
        0,
        component_index,
        code_block_size,
        CodeBlockStyle::default(),
        true,
        NativeTier1LengthPolicy::Conservative,
        max_bitplanes_for_subband,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_component_coefficients_for_tile_with_max_bitplanes<F>(
    coefficients: &NativeComponentCoefficients,
    tile_index: u16,
    component_index: u16,
    code_block_size: CodeBlockSize,
    style: CodeBlockStyle,
    measure_distortion: bool,
    length_policy: NativeTier1LengthPolicy,
    mut max_bitplanes_for_subband: F,
) -> NativeEncodedTier1Layout
where
    F: FnMut(u8, BandOrientation) -> u8,
{
    let _p = profile_enter("t1::encode_component_coefficients_with_max_bitplanes");

    let tc = TileComponentRect {
        tile_index,
        component: component_index,
        x0: coefficients.x0 as u32,
        y0: coefficients.y0 as u32,
        x1: (coefficients.x0 + coefficients.width) as u32,
        y1: (coefficients.y0 + coefficients.height) as u32,
    };
    // `subband_rects` applies the reference-grid phase, then translate its
    // rectangles into the packed tile-local coefficient plane used by Tier-1.
    let mut subbands = subband_rects(&tc, coefficients.levels);
    for subband in &mut subbands {
        subband.x0 -= tc.x0;
        subband.x1 -= tc.x0;
        subband.y0 -= tc.y0;
        subband.y1 -= tc.y0;
    }
    let mut next_block_id = 0usize;

    // One queue per component. Large blocks start first, but the packet
    // writer still receives bands and blocks in their original raster order.
    let mut bands = Vec::with_capacity(subbands.len());
    let mut jobs = Vec::new();
    for subband in subbands {
        let max_planes = max_bitplanes_for_subband(subband.resolution, subband.band);
        let blocks = codeblock_rects_for_subband(&subband, code_block_size, &mut next_block_id);
        let band_index = bands.len();
        bands.push(NativeEncodedTier1Band {
            resolution: subband.resolution,
            band: subband.band,
            blocks: Vec::with_capacity(blocks.len()),
        });
        jobs.extend(
            blocks
                .into_iter()
                .map(|rect| (band_index, max_planes, rect)),
        );
    }
    #[cfg(feature = "counters")]
    counters::TOTAL_BLOCKS.fetch_add(jobs.len() as u64, std::sync::atomic::Ordering::Relaxed);

    jobs.sort_unstable_by_key(|(_, _, rect)| {
        std::cmp::Reverse((rect.x1 - rect.x0) * (rect.y1 - rect.y0))
    });
    let mut encoded: Vec<_> = jobs
        .par_iter()
        .map_init(Worker::default, |worker, &(band, planes, rect)| {
            let block = encode_rect(
                coefficients,
                &rect,
                planes,
                style,
                measure_distortion,
                length_policy,
                worker,
            );
            (rect.block_id, band, block)
        })
        .collect();
    encoded.sort_unstable_by_key(|entry| entry.0);
    for (_, band, block) in encoded {
        bands[band].blocks.push(block);
    }
    NativeEncodedTier1Layout { bands }
}

#[derive(Default)]
struct Worker {
    samples: Vec<i32>,
    packed: Option<packed::Packed>,
    output: Vec<u8>,
}

#[cfg(test)]
pub(crate) fn encode_component_coefficients_with(
    coefficients: &NativeComponentCoefficients,
    component_index: u16,
    code_block_size: CodeBlockSize,
    precision: u32,
    guard_bits: u8,
) -> NativeEncodedTier1Layout {
    encode_component_coefficients_with_max_bitplanes(
        coefficients,
        component_index,
        code_block_size,
        |_, band| band_max_bitplanes(precision, guard_bits, band),
    )
}

fn encode_rect(
    coefficients: &NativeComponentCoefficients,
    rect: &CodeBlockRect,
    planes: u8,
    style: CodeBlockStyle,
    measure: bool,
    length_policy: NativeTier1LengthPolicy,
    worker: &mut Worker,
) -> NativeEncodedTier1CodeBlock {
    if style == CodeBlockStyle::default() {
        let packed = worker.packed.get_or_insert_with(packed::Packed::new);
        let (max, nnz) = packed.load(coefficients, rect);
        // The sign bit is unavailable for the magnitude of i32::MIN.
        if max <= i32::MAX as u32 {
            let block = block_from_stats(
                rect.tile_index,
                rect.resolution,
                rect.band,
                planes,
                rect.x0 as usize,
                rect.y0 as usize,
                rect.x1 as usize,
                rect.y1 as usize,
                Vec::new(),
                max,
                nnz,
            );
            return encode_with_worker(&block, style, measure, length_policy, worker);
        }
    }
    pack_codeblock_coefficients_into(coefficients, rect, &mut worker.samples);
    let analyzed = analyze_codeblock_coefficients(
        rect.tile_index,
        rect.resolution,
        rect.band,
        planes,
        rect.x0 as usize,
        rect.y0 as usize,
        rect.x1 as usize,
        rect.y1 as usize,
        std::mem::take(&mut worker.samples),
    );
    let block = encode_with_worker(&analyzed, style, measure, length_policy, worker);
    worker.samples = analyzed.coefficients;
    block
}

fn pack_codeblock_coefficients_into(
    coefficients: &NativeComponentCoefficients,
    block: &CodeBlockRect,
    scratch: &mut Vec<i32>,
) {
    let x0 = block.x0 as usize;
    let y0 = block.y0 as usize;
    let x1 = block.x1 as usize;
    let y1 = block.y1 as usize;
    scratch.clear();
    scratch.reserve((x1 - x0) * (y1 - y0));
    for y in y0..y1 {
        let row = y * coefficients.width;
        scratch.extend_from_slice(&coefficients.data[row + x0..row + x1]);
    }
}

#[cfg(test)]
fn analyze_codeblock(
    resolution: u8,
    band: BandOrientation,
    mb: u8,
    block: &NativeCodeBlock,
) -> NativeTier1CodeBlock {
    analyze_codeblock_coefficients(
        0,
        resolution,
        band,
        mb,
        block.x0,
        block.y0,
        block.x1,
        block.y1,
        block.coefficients.clone(),
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_codeblock_coefficients(
    tile_index: u16,
    resolution: u8,
    band: BandOrientation,
    mb: u8,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    coefficients: Vec<i32>,
) -> NativeTier1CodeBlock {
    let (max, nnz) = (PRIMITIVES.analyze.i32_max_magnitude_and_nnz)(&coefficients);
    block_from_stats(
        tile_index,
        resolution,
        band,
        mb,
        x0,
        y0,
        x1,
        y1,
        coefficients,
        max,
        nnz,
    )
}

#[allow(clippy::too_many_arguments)]
fn block_from_stats(
    tile_index: u16,
    resolution: u8,
    band: BandOrientation,
    mb: u8,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    coefficients: Vec<i32>,
    max_magnitude: u32,
    nonzero_count: usize,
) -> NativeTier1CodeBlock {
    let width = x1 - x0;
    let height = y1 - y0;
    let coefficient_count = width * height;
    let magnitude_bitplanes = if max_magnitude == 0 {
        0
    } else {
        (u32::BITS - max_magnitude.leading_zeros()) as u8
    };
    let zero_bitplanes = mb.saturating_sub(magnitude_bitplanes);
    let nonzero_fraction = if coefficient_count == 0 {
        0.0f32
    } else {
        nonzero_count as f32 / coefficient_count as f32
    };

    NativeTier1CodeBlock {
        tile_index,
        resolution,
        band,
        x0,
        y0,
        x1,
        y1,
        width,
        height,
        coefficient_count,
        max_magnitude,
        magnitude_bitplanes,
        zero_bitplanes,
        nonzero_fraction,
        coefficients,
    }
}

// ---------------------------------------------------------------------------
// Encoding phase (entry point)
// ---------------------------------------------------------------------------

/// Encodes with the default code-block style. Only exercised by tests; the
/// production encode path always goes through
/// [`encode_component_coefficients_for_tile_with_max_bitplanes`].
#[cfg(test)]
pub(crate) fn encode_placeholder_tier1(layout: &NativeTier1Layout) -> NativeEncodedTier1Layout {
    let _p = profile_enter("t1::encode_placeholder_tier1");

    // Count bands first for statistics
    #[cfg(feature = "counters")]
    {
        let band_count: usize = layout.bands.iter().map(|b| b.blocks.len()).sum();
        counters::TOTAL_BLOCKS.fetch_add(band_count as u64, std::sync::atomic::Ordering::Relaxed);
    }

    let mut bands = Vec::with_capacity(layout.bands.len());
    let mut jobs = Vec::new();

    for (band_index, band) in layout.bands.iter().enumerate() {
        bands.push(NativeEncodedTier1Band {
            resolution: band.resolution,
            band: band.band,
            blocks: Vec::with_capacity(band.blocks.len()),
        });
        jobs.extend(band.blocks.iter().map(|block| (band_index, block)));
    }

    let encoded: Vec<_> = jobs
        .par_iter()
        .map(|&(band_index, block)| {
            (
                band_index,
                encode_codeblock_styled(block, CodeBlockStyle::default(), true),
            )
        })
        .collect();

    for (band_index, block) in encoded {
        bands[band_index].blocks.push(block);
    }

    NativeEncodedTier1Layout { bands }
}

#[cfg(test)]
fn encode_band_styled(band: &NativeTier1Band, style: CodeBlockStyle) -> NativeEncodedTier1Band {
    let blocks = band
        .blocks
        .par_iter()
        .map(|block| encode_codeblock_styled(block, style, true))
        .collect();

    NativeEncodedTier1Band {
        resolution: band.resolution,
        band: band.band,
        blocks,
    }
}

/// Encode one code-block under `style` (the Annex D switches).
///
/// The all-off style takes [`encode_codeblock_single_term`], the tuned
/// single-segment path. Any switch takes the general loop here, which decides
/// per pass whether it is MQ or raw coded and whether the codeword
/// terminates after it (Table D.9), resets contexts, and appends
/// segmentation symbols. Context states persist across segments; only the
/// coder registers and output restart at a termination.
#[cfg(test)]
pub(crate) fn encode_codeblock_styled(
    block: &NativeTier1CodeBlock,
    style: CodeBlockStyle,
    measure_distortion: bool,
) -> NativeEncodedTier1CodeBlock {
    encode_with_worker(
        block,
        style,
        measure_distortion,
        NativeTier1LengthPolicy::Conservative,
        &mut Worker::default(),
    )
}

fn encode_with_worker(
    block: &NativeTier1CodeBlock,
    style: CodeBlockStyle,
    measure_distortion: bool,
    length_policy: NativeTier1LengthPolicy,
    worker: &mut Worker,
) -> NativeEncodedTier1CodeBlock {
    let sample_count = block.width.saturating_mul(block.height);
    let packed = style == CodeBlockStyle::default() && block.magnitude_bitplanes < 32;
    let state_bytes = if packed {
        let stripes = block.height.div_ceil(4);
        let columns = stripes * block.width * std::mem::size_of::<[u32; 4]>();
        columns + (stripes + 2) * (block.width + 2) * std::mem::size_of::<u32>()
    } else {
        sample_count * std::mem::size_of::<u16>()
    };
    // Interval snapshots are only allocated for the tightened policy, and only
    // the packed single-segment path can use them.
    let interval_bytes = if packed && length_policy.captures_interval() {
        coding_pass_count(block.magnitude_bitplanes) * std::mem::size_of::<MqSnapshot>()
    } else {
        0
    };
    crate::encode::counters::record_codeblock_worker(
        sample_count
            .saturating_mul(std::mem::size_of::<i32>())
            .saturating_add(state_bytes)
            .saturating_add(sample_count / 2 + 64)
            .saturating_add(interval_bytes)
            .saturating_add(
                coding_pass_count(block.magnitude_bitplanes)
                    * std::mem::size_of::<NativeEncodedTier1Pass>(),
            ),
    );
    if block.magnitude_bitplanes == 0 {
        #[cfg(feature = "counters")]
        counters::EMPTY_BLOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return NativeEncodedTier1CodeBlock {
            tile_index: block.tile_index,
            resolution: block.resolution,
            band: block.band,
            x0: block.x0,
            y0: block.y0,
            x1: block.x1,
            y1: block.y1,
            magnitude_bitplanes: 0,
            zero_bitplanes: block.zero_bitplanes,
            block_class: BlockClass::Flat,
            payload: Vec::new(),
            passes: Vec::new(),
        };
    }

    // A sign-magnitude column reserves bit 31 for the sign.
    if packed {
        // Specialize once per block so the lossless inner loops have no
        // distortion arithmetic or per-sample policy branch.
        return if measure_distortion {
            encode_codeblock_single_term::<true>(block, length_policy, worker)
        } else {
            encode_codeblock_single_term::<false>(block, length_policy, worker)
        };
    }

    encode_general(block, style)
}

fn encode_general(
    block: &NativeTier1CodeBlock,
    style: CodeBlockStyle,
) -> NativeEncodedTier1CodeBlock {
    let causal = style.vertical_causal;
    let top = block.magnitude_bitplanes - 1;
    let mut schedule = Vec::with_capacity(coding_pass_count(block.magnitude_bitplanes));
    schedule.push((NativeTier1PassKind::Cleanup, top));
    for bitplane in (0..top).rev() {
        schedule.push((NativeTier1PassKind::SignificancePropagation, bitplane));
        schedule.push((NativeTier1PassKind::MagnitudeRefinement, bitplane));
        schedule.push((NativeTier1PassKind::Cleanup, bitplane));
    }

    let estimated_capacity = (block.width * block.height) / 2 + 64;
    let mut coder = MqCoder::with_capacity(estimated_capacity);
    let mut flags = FlagGrid::new(block.width, block.height);
    let mut passes: Vec<NativeEncodedTier1Pass> = Vec::with_capacity(schedule.len());
    let mut payload = Vec::new();
    // Passes of the codeword segment still open: (pass slot, bytes so far).
    let mut open_segment: Vec<(usize, usize)> = Vec::new();
    let mut significant_so_far = 0usize;

    for (pass_index, &(kind, bitplane)) in schedule.iter().enumerate() {
        let index = pass_index as u32;
        let raw = style.pass_is_raw(index);
        let terminated = pass_index + 1 == schedule.len() || style.pass_is_terminated(index);
        let mode = if raw {
            NativeTier1PassCodingMode::Raw
        } else {
            NativeTier1PassCodingMode::Mq
        };
        if raw && open_segment.is_empty() {
            coder.bypass_init();
        }

        let significant_before = significant_so_far;
        let (newly_significant, mse_numerator) = match kind {
            NativeTier1PassKind::SignificancePropagation => {
                sigpass_encode::<true>(&mut coder, block, bitplane, &mut flags, mode, causal)
            }
            NativeTier1PassKind::MagnitudeRefinement => (
                0,
                refpass_encode_mut::<true>(&mut coder, block, bitplane, &mut flags, mode, causal),
            ),
            NativeTier1PassKind::Cleanup => {
                let result =
                    cleanup_encode::<true>(&mut coder, block, bitplane, &mut flags, causal);
                if style.segmentation_symbols {
                    coder.segmark_encode();
                }
                clear_visited_all(&mut flags, block.width, block.height);
                result
            }
        };
        significant_so_far += newly_significant;
        if style.reset_contexts {
            coder.reset_contexts();
        }

        #[cfg(feature = "counters")]
        match kind {
            NativeTier1PassKind::Cleanup => {
                counters::CLEANUP_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            NativeTier1PassKind::SignificancePropagation => {
                counters::SP_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            NativeTier1PassKind::MagnitudeRefinement => {
                counters::MR_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }

        passes.push(NativeEncodedTier1Pass {
            kind,
            bitplane,
            pass_index: index as u16,
            coding_mode: mode,
            termination: if style.predictable_termination {
                NativeTier1PassTermination::ErTerm
            } else {
                NativeTier1PassTermination::TermAll
            },
            segmark: style.segmentation_symbols && kind == NativeTier1PassKind::Cleanup,
            is_terminated: terminated,
            newly_significant,
            significant_before,
            length: 0,
            cumulative_length: 0,
            distortion_hint: distortion_hint(bitplane, newly_significant, block.max_magnitude),
            mse_numerator,
        });
        // At a pass boundary inside an open segment the coder still holds
        // the last symbols in its registers (and the byte at the write
        // position may take a carry), so the bytes a decoder needs to
        // reproduce this pass end up to three bytes past the count; the
        // segment's last pass takes the exact remainder (`close_segment`).
        let pending = if terminated {
            0
        } else {
            match mode {
                NativeTier1PassCodingMode::Mq => MQ_PASS_PENDING_BYTES,
                NativeTier1PassCodingMode::Raw => RAW_PASS_PENDING_BYTES,
            }
        };
        open_segment.push((passes.len() - 1, coder.numbytes() + pending));

        if terminated {
            let bytes = match mode {
                NativeTier1PassCodingMode::Mq => coder.terminate(style.predictable_termination),
                NativeTier1PassCodingMode::Raw => {
                    coder.raw_term_flush_and_restart(style.predictable_termination)
                }
            };
            close_segment(&mut passes, &mut open_segment, bytes.len(), payload.len());
            payload.extend_from_slice(&bytes);
        }
    }
    debug_assert!(open_segment.is_empty());
    #[cfg(feature = "counters")]
    counters::TOTAL_PASS_BYTES
        .fetch_add(payload.len() as u64, std::sync::atomic::Ordering::Relaxed);

    NativeEncodedTier1CodeBlock {
        tile_index: block.tile_index,
        resolution: block.resolution,
        band: block.band,
        x0: block.x0,
        y0: block.y0,
        x1: block.x1,
        y1: block.y1,
        magnitude_bitplanes: block.magnitude_bitplanes,
        zero_bitplanes: block.zero_bitplanes,
        block_class: classify_from_nonzero_fraction(block.nonzero_fraction),
        payload,
        passes,
    }
}

/// Bytes an MQ coder may still owe for the symbols of a pass at a boundary
/// without termination: the byte at the write position plus the two bytes
/// of the code register window (OpenJPEG uses the same correction).
const MQ_PASS_PENDING_BYTES: usize = 3;
/// The raw (bypass) coder holds at most one partial byte, plus a stuffed
/// byte after 0xff.
const RAW_PASS_PENDING_BYTES: usize = 2;

/// Record the arithmetic interval at a pass boundary when the policy asks for
/// tightened lengths; the conservative policy keeps no snapshots at all.
fn capture_interval(coder: &MqCoder, intervals: &mut Option<Vec<MqSnapshot>>) {
    if let Some(intervals) = intervals {
        intervals.push(coder.snapshot());
    }
}

/// Fallback when the interval does not prove a shorter prefix: the historical
/// rule, extended past a trailing 0xff so the prefix ends on a byte the
/// decoder's fill can follow.
fn conservative_prefix(payload: &[u8], position: usize, previous: usize) -> usize {
    let mut end = (position + MQ_PASS_PENDING_BYTES)
        .min(payload.len())
        .max(previous);
    while end < payload.len() && payload[end - 1] == 0xff {
        end += 1;
    }
    end
}

/// Give the passes of a just-terminated codeword segment their byte lengths:
/// the coder's running byte count at each pass, with the final pass absorbing
/// the termination bytes, so the lengths sum to the segment exactly and
/// `cumulative_length` keeps counting across the whole block payload.
fn close_segment(
    passes: &mut [NativeEncodedTier1Pass],
    open_segment: &mut Vec<(usize, usize)>,
    segment_bytes: usize,
    payload_before: usize,
) {
    let last = open_segment.len().saturating_sub(1);
    let mut assigned = 0usize;
    let mut previous = 0usize;
    for (position, &(slot, snapshot)) in open_segment.iter().enumerate() {
        let length = if position == last {
            segment_bytes - assigned
        } else {
            let capped = snapshot.min(segment_bytes);
            let length = capped.saturating_sub(previous);
            previous = capped;
            length
        };
        assigned += length;
        passes[slot].length = length;
        passes[slot].cumulative_length = payload_before + assigned;
    }
    open_segment.clear();
}

/// Default JPEG 2000 Part-1 codeblock coding: a single MQ-terminated segment
/// per codeblock, with per-pass length snapshots recorded mid-stream (no
/// per-pass restart). Matches OpenJPEG's default (non-TERMALL) behavior.
fn encode_codeblock_single_term<const MEASURE: bool>(
    block: &NativeTier1CodeBlock,
    length_policy: NativeTier1LengthPolicy,
    worker: &mut Worker,
) -> NativeEncodedTier1CodeBlock {
    let estimated_capacity = (block.width * block.height) / 2 + 64;
    let mut coder = MqCoder::with_output(std::mem::take(&mut worker.output), estimated_capacity);
    let packed = worker.packed.get_or_insert_with(packed::Packed::new);
    #[cfg(test)]
    if !block.coefficients.is_empty() {
        packed.reset(block);
    }
    packed.reset_flags();
    // (kind, bitplane, newly_significant, snapshot_after, significant_before, mse_numerator)
    let mut metas: Vec<(NativeTier1PassKind, u8, usize, usize, usize, f64)> =
        Vec::with_capacity(coding_pass_count(block.magnitude_bitplanes));
    // Arithmetic interval at each pass boundary, in the same order as `metas`;
    // only the interval policy keeps them, so lossless pays nothing.
    let mut intervals: Option<Vec<MqSnapshot>> = length_policy
        .captures_interval()
        .then(|| Vec::with_capacity(coding_pass_count(block.magnitude_bitplanes)));
    let mut significant_so_far = 0usize;

    let top = block.magnitude_bitplanes - 1;

    // Most-significant bitplane: cleanup only, no SP/MR.
    let (ns, cl_mse) = packed.cleanup::<MEASURE>(&mut coder, top);
    metas.push((
        NativeTier1PassKind::Cleanup,
        top,
        ns,
        coder.numbytes(),
        0,
        cl_mse,
    ));
    capture_interval(&coder, &mut intervals);
    significant_so_far += ns;

    for bitplane in (0..top).rev() {
        let significant_before_sp = significant_so_far;

        let (sp_ns, sp_mse) = packed.propagate::<MEASURE>(&mut coder, bitplane);
        metas.push((
            NativeTier1PassKind::SignificancePropagation,
            bitplane,
            sp_ns,
            coder.numbytes(),
            significant_before_sp,
            sp_mse,
        ));
        capture_interval(&coder, &mut intervals);
        significant_so_far += sp_ns;

        let mr_mse = packed.refine::<MEASURE>(&mut coder, bitplane);
        metas.push((
            NativeTier1PassKind::MagnitudeRefinement,
            bitplane,
            0,
            coder.numbytes(),
            significant_before_sp,
            mr_mse,
        ));
        capture_interval(&coder, &mut intervals);

        let (cl_ns, cl_mse) = packed.cleanup::<MEASURE>(&mut coder, bitplane);
        metas.push((
            NativeTier1PassKind::Cleanup,
            bitplane,
            cl_ns,
            coder.numbytes(),
            significant_so_far,
            cl_mse,
        ));
        capture_interval(&coder, &mut intervals);
        significant_so_far += cl_ns;
    }

    // Single termination at end of codeblock.
    let terminated = coder.flush_and_restart();
    worker.output = coder.into_output();
    let total = terminated.len();

    let mut passes: Vec<NativeEncodedTier1Pass> = Vec::with_capacity(metas.len());
    let mut previous = 0;
    let last_idx = metas.len() - 1;

    for (i, (kind, bitplane, ns, snap, sb, mse)) in metas.iter().copied().enumerate() {
        // As in close_segment, allow for bytes still in the MQ registers.
        // Several passes may share an endpoint after the final flush.
        let cumulative = if i == last_idx {
            total
        } else {
            match intervals.as_ref().and_then(|intervals| intervals.get(i)) {
                // The decoder reproduces this pass from any prefix whose
                // virtual all-ones continuation stays inside the interval
                // captured at the boundary; take the shortest one.
                Some(interval) => interval
                    .shortest_prefix(&terminated, previous, snap + MQ_PASS_PENDING_BYTES)
                    .unwrap_or_else(|| conservative_prefix(&terminated, snap, previous)),
                None => (snap + MQ_PASS_PENDING_BYTES).min(total),
            }
        };
        let length = cumulative - previous;
        previous = cumulative;

        passes.push(NativeEncodedTier1Pass {
            kind,
            bitplane,
            pass_index: i as u16,
            coding_mode: NativeTier1PassCodingMode::Mq,
            termination: NativeTier1PassTermination::TermAll,
            segmark: false,
            is_terminated: i == last_idx,
            newly_significant: ns,
            significant_before: sb,
            length,
            cumulative_length: cumulative,
            distortion_hint: distortion_hint(bitplane, ns, block.max_magnitude),
            mse_numerator: mse,
        });

        #[cfg(feature = "counters")]
        {
            #[allow(unreachable_patterns)]
            match kind {
                NativeTier1PassKind::Cleanup => {
                    counters::CLEANUP_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                NativeTier1PassKind::SignificancePropagation => {
                    counters::SP_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                NativeTier1PassKind::MagnitudeRefinement => {
                    counters::MR_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                _ => {}
            }
            counters::TOTAL_PASS_BYTES
                .fetch_add(length as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }

    NativeEncodedTier1CodeBlock {
        tile_index: block.tile_index,
        resolution: block.resolution,
        band: block.band,
        x0: block.x0,
        y0: block.y0,
        x1: block.x1,
        y1: block.y1,
        magnitude_bitplanes: block.magnitude_bitplanes,
        zero_bitplanes: block.zero_bitplanes,
        block_class: classify_from_nonzero_fraction(block.nonzero_fraction),
        payload: terminated,
        passes,
    }
}

// ---------------------------------------------------------------------------
// Significance Propagation pass
//
// Traversal: column-major within 4-row stripes (x outer, ci=0..4 inner).
// Processes samples that are NOT yet significant AND have at least one
// significant neighbour.  Marks processed samples as visited (PI).
// ---------------------------------------------------------------------------

fn sigpass_encode<const MEASURE: bool>(
    coder: &mut MqCoder,
    block: &NativeTier1CodeBlock,
    bitplane: u8,
    flags: &mut FlagGrid,
    mode: NativeTier1PassCodingMode,
    causal: bool,
) -> (usize, f64) {
    let w = block.width;
    let h = block.height;
    let one = 1u32 << bitplane;
    let mut newly_significant = 0usize;
    let mut mse_num = 0.0f64;

    let full_stripes = h / 4;
    let rem = h % 4;

    for k in (0..full_stripes * 4).step_by(4) {
        for x in 0..w {
            for ci in 0..4usize {
                let y = k + ci;
                sigpass_step::<MEASURE>(
                    coder,
                    block,
                    x,
                    y,
                    w,
                    one,
                    flags,
                    &mut newly_significant,
                    &mut mse_num,
                    mode,
                    causal,
                );
            }
        }
    }
    if rem > 0 {
        let k = full_stripes * 4;
        for x in 0..w {
            for ci in 0..rem {
                let y = k + ci;
                sigpass_step::<MEASURE>(
                    coder,
                    block,
                    x,
                    y,
                    w,
                    one,
                    flags,
                    &mut newly_significant,
                    &mut mse_num,
                    mode,
                    causal,
                );
            }
        }
    }

    (newly_significant, mse_num)
}

#[inline]
fn sigpass_step<const MEASURE: bool>(
    coder: &mut MqCoder,
    block: &NativeTier1CodeBlock,
    x: usize,
    y: usize,
    w: usize,
    one: u32,
    flags: &mut FlagGrid,
    newly_significant: &mut usize,
    mse_num: &mut f64,
    mode: NativeTier1PassCodingMode,
    causal: bool,
) {
    if flags.is_significant(x, y) {
        return;
    }
    let neighbour_mask = neighbours(flags, x, y, causal);
    if neighbour_mask == 0 {
        return;
    }
    // Sample is not significant but has a significant neighbour — encode ZC.
    let ctx = zero_coding_context(block.band, neighbour_mask);
    // SAFETY: x < w and y < height, so y*w+x is always in bounds
    let coeff = unsafe { *block.coefficients.get_unchecked(y * w + x) };
    let mag = coeff.unsigned_abs();
    let plane_bit = ((mag & one) != 0) as u8;
    encode_symbol(coder, mode, ctx, plane_bit);
    flags.mark_visited(x, y);
    if plane_bit == 1 {
        let sign_bit = (coeff < 0) as u8;
        encode_sign(coder, mode, flags, x, y, causal, sign_bit);
        flags.mark_significant(x, y, sign_bit);
        *newly_significant += 1;
        if MEASURE {
            *mse_num += sig_mse_delta(mag, one);
        }
    }
}

// ---------------------------------------------------------------------------
// Magnitude Refinement pass
//
// Processes samples that were ALREADY significant before this bitplane (i.e.,
// significant AND NOT visited by the current SP pass).
// ---------------------------------------------------------------------------

fn refpass_encode_mut<const MEASURE: bool>(
    coder: &mut MqCoder,
    block: &NativeTier1CodeBlock,
    bitplane: u8,
    flags: &mut FlagGrid,
    mode: NativeTier1PassCodingMode,
    causal: bool,
) -> f64 {
    let w = block.width;
    let h = block.height;
    let one = 1u32 << bitplane;
    let mut mse_num = 0.0f64;

    let full_stripes = h / 4;
    let rem = h % 4;

    let mut refine = |coder: &mut MqCoder, flags: &mut FlagGrid, x: usize, y: usize| {
        if !flags.is_significant(x, y) || flags.is_visited(x, y) {
            return;
        }
        let has_sig_neighbor = neighbours(flags, x, y, causal) != 0;
        let ctx = magnitude_context(has_sig_neighbor, flags.has_refinement_history(x, y));
        // SAFETY: x < w and y < height, so y*w+x is always in bounds
        let mag = unsafe { block.coefficients.get_unchecked(y * w + x).unsigned_abs() };
        let plane_bit = ((mag & one) != 0) as u8;
        encode_symbol(coder, mode, ctx, plane_bit);
        flags.mark_refined(x, y);
        if MEASURE {
            mse_num += mr_mse_delta(mag, one);
        }
    };

    for k in (0..full_stripes * 4).step_by(4) {
        for x in 0..w {
            for ci in 0..4usize {
                refine(coder, flags, x, k + ci);
            }
        }
    }
    if rem > 0 {
        let k = full_stripes * 4;
        for x in 0..w {
            for ci in 0..rem {
                refine(coder, flags, x, k + ci);
            }
        }
    }

    mse_num
}

// ---------------------------------------------------------------------------
// Cleanup pass
//
// Traversal: column-major within 4-row stripes.
// Uses AGG run-length coding when an entire column-stripe is "clean" (no
// significant neighbours, not significant, not visited) — equivalent to the
// `*f == 0` fast path in OpenJPEG.
// Clears visited (PI) flags for every sample it visits.
// ---------------------------------------------------------------------------

fn cleanup_encode<const MEASURE: bool>(
    coder: &mut MqCoder,
    block: &NativeTier1CodeBlock,
    bitplane: u8,
    flags: &mut FlagGrid,
    causal: bool,
) -> (usize, f64) {
    let w = block.width;
    let h = block.height;
    let one = 1u32 << bitplane;
    let mut newly_significant = 0usize;
    let mut mse_num = 0.0f64;

    let full_stripes = h / 4;
    let rem = h % 4;

    for k in (0..full_stripes * 4).step_by(4) {
        for x in 0..w {
            cleanup_stripe::<MEASURE>(
                coder,
                block,
                x,
                k,
                4,
                one,
                flags,
                &mut newly_significant,
                &mut mse_num,
                causal,
            );
        }
    }
    if rem > 0 {
        let k = full_stripes * 4;
        for x in 0..w {
            // Partial stripes never use AGG (spec §C.3.2); use regular per-sample coding.
            cleanup_stripe_partial::<MEASURE>(
                coder,
                block,
                x,
                k,
                rem,
                one,
                flags,
                &mut newly_significant,
                &mut mse_num,
                causal,
            );
        }
    }

    (newly_significant, mse_num)
}

/// Full 4-row stripe — may use AGG coding when the stripe is clean.
fn cleanup_stripe<const MEASURE: bool>(
    coder: &mut MqCoder,
    block: &NativeTier1CodeBlock,
    x: usize,
    k: usize,
    lim: usize, // always 4 here
    one: u32,
    flags: &mut FlagGrid,
    newly_significant: &mut usize,
    mse_num: &mut f64,
    causal: bool,
) {
    debug_assert_eq!(lim, 4);
    let w = block.width;

    if flags.stripe_is_clean_with_causal(x, k, lim, causal) {
        // AGG path: encode whether any of the 4 samples becomes significant.
        let runlen = (0..lim).find(|&ci| {
            let y = k + ci;
            // SAFETY: x < w and y < height, so y*w+x is always in bounds
            let mag = unsafe { block.coefficients.get_unchecked(y * w + x).unsigned_abs() };
            (mag & one) != 0
        });

        if let Some(rl) = runlen {
            // At least one sample is significant: encode run-length position.
            coder.encode_with_ctx(T1_CTXNO_AGG, 1);
            coder.encode_with_ctx(T1_CTXNO_UNI, ((rl >> 1) & 1) as u8);
            coder.encode_with_ctx(T1_CTXNO_UNI, (rl & 1) as u8);

            // The sample at `rl` is known significant — encode its sign (partial step).
            let y = k + rl;
            // SAFETY: x < w and y < height, so y*w+x is always in bounds
            let coeff = unsafe { *block.coefficients.get_unchecked(y * w + x) };
            let mag = coeff.unsigned_abs();
            let sign_bit = (coeff < 0) as u8;
            encode_sign(
                coder,
                NativeTier1PassCodingMode::Mq,
                flags,
                x,
                y,
                causal,
                sign_bit,
            );
            flags.mark_significant(x, y, sign_bit);
            *newly_significant += 1;
            flags.clear_visited(x, y);
            if MEASURE {
                *mse_num += sig_mse_delta(mag, one);
            }

            // Regular ZC coding for samples after the run-length position.
            for ci in (rl + 1)..lim {
                let y = k + ci;
                cleanup_sample_regular::<MEASURE>(
                    coder,
                    block,
                    x,
                    y,
                    one,
                    flags,
                    newly_significant,
                    mse_num,
                    w,
                    causal,
                );
            }
        } else {
            // All 4 samples are insignificant at this bitplane: encode runlen=4.
            coder.encode_with_ctx(T1_CTXNO_AGG, 0);
            // Clear visited flags (should already be false in a clean stripe, but
            // clearing unconditionally keeps the invariant correct).
            for ci in 0..lim {
                flags.clear_visited(x, k + ci);
            }
        }
    } else {
        // Regular per-sample coding.
        for ci in 0..lim {
            let y = k + ci;
            cleanup_sample_regular::<MEASURE>(
                coder,
                block,
                x,
                y,
                one,
                flags,
                newly_significant,
                mse_num,
                w,
                causal,
            );
        }
    }
}

/// Partial stripe at the bottom of the codeblock — always uses regular coding.
fn cleanup_stripe_partial<const MEASURE: bool>(
    coder: &mut MqCoder,
    block: &NativeTier1CodeBlock,
    x: usize,
    k: usize,
    lim: usize,
    one: u32,
    flags: &mut FlagGrid,
    newly_significant: &mut usize,
    mse_num: &mut f64,
    causal: bool,
) {
    let w = block.width;
    for ci in 0..lim {
        let y = k + ci;
        cleanup_sample_regular::<MEASURE>(
            coder,
            block,
            x,
            y,
            one,
            flags,
            newly_significant,
            mse_num,
            w,
            causal,
        );
    }
}

/// Regular (non-AGG) cleanup step for a single sample.
/// Skips samples that are already significant OR visited (PI) by the current SP.
/// Always clears the visited flag.
#[inline]
fn cleanup_sample_regular<const MEASURE: bool>(
    coder: &mut MqCoder,
    block: &NativeTier1CodeBlock,
    x: usize,
    y: usize,
    one: u32,
    flags: &mut FlagGrid,
    newly_significant: &mut usize,
    mse_num: &mut f64,
    w: usize,
    causal: bool,
) {
    let visited = flags.is_visited(x, y);
    let significant = flags.is_significant(x, y);

    if significant || visited {
        // Skip — already handled by MR or SP — but always clear PI.
        flags.clear_visited(x, y);
        return;
    }

    let neighbour_mask = neighbours(flags, x, y, causal);
    let ctx = if neighbour_mask != 0 {
        zero_coding_context(block.band, neighbour_mask)
    } else {
        T1_CTXNO_ZC
    };

    // SAFETY: x < w and y < height, so y*w+x is always in bounds
    let coeff = unsafe { *block.coefficients.get_unchecked(y * w + x) };
    let mag = coeff.unsigned_abs();
    let plane_bit = ((mag & one) != 0) as u8;
    coder.encode_with_ctx(ctx, plane_bit);
    flags.clear_visited(x, y);

    if plane_bit == 1 {
        let sign_bit = (coeff < 0) as u8;
        encode_sign(
            coder,
            NativeTier1PassCodingMode::Mq,
            flags,
            x,
            y,
            causal,
            sign_bit,
        );
        flags.mark_significant(x, y, sign_bit);
        *newly_significant += 1;
        if MEASURE {
            *mse_num += sig_mse_delta(mag, one);
        }
    }
}

/// Significant-neighbour mask for context formation; under vertically causal
/// mode (D.7) the bottom row of a stripe does not see the stripe below.
#[inline(always)]
fn neighbours(flags: &FlagGrid, x: usize, y: usize, causal: bool) -> u32 {
    let mask = flags.neighbour_mask(x, y);
    if causal && y % 4 == 3 {
        mask & !(T1_SIGMA_S | T1_SIGMA_SW | T1_SIGMA_SE)
    } else {
        mask
    }
}

/// Code the sign of a newly significant sample: MQ-coded with the sign
/// context and prediction of Table D.3 (south neighbour ignored at a causal
/// stripe boundary), or the raw sign bit itself in a bypass pass (D.6).
#[inline(always)]
fn encode_sign(
    coder: &mut MqCoder,
    mode: NativeTier1PassCodingMode,
    flags: &FlagGrid,
    x: usize,
    y: usize,
    causal: bool,
    sign_bit: u8,
) {
    match mode {
        NativeTier1PassCodingMode::Raw => coder.bypass_encode(sign_bit),
        NativeTier1PassCodingMode::Mq => {
            let (sign_lut_index, _) = if causal && y % 4 == 3 {
                flags.cardinal_sign_context_without_south(x, y)
            } else {
                flags.cardinal_sign_context(x, y)
            };
            let sign_ctx = sign_context(sign_lut_index);
            let prediction = sign_prediction_bit(sign_lut_index);
            coder.encode_with_ctx(sign_ctx, sign_bit ^ prediction);
        }
    }
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

fn clear_visited_all(flags: &mut FlagGrid, _width: usize, _height: usize) {
    flags.clear_visited_all();
}

/// Annex-J ΔMSE (quantized units) for a coefficient turning significant at the
/// plane with weight `one = 2^b`, assuming the decoder reconstructs truncated
/// coefficients at the midpoint of their uncertainty interval (see decode/t1.rs)
/// and that quantization truncates (residual uniform in [0,1)):
///   err_before = mag + 0.5 (reconstructed as 0)
///   err_after  = lo + 0.5 - one/2, lo = mag & (one-1)
#[inline]
fn sig_mse_delta(mag: u32, one: u32) -> f64 {
    let half = (one >> 1) as f64;
    let lo = (mag & (one - 1)) as f64;
    (mag as f64 + 0.5).powi(2) - (lo + 0.5 - half).powi(2)
}

/// Annex-J ΔMSE (quantized units) for a magnitude-refinement bit at plane
/// `one = 2^b` under midpoint reconstruction:
///   err_before = lo_hi + 0.5 - one   (entering offset is 2^b)
///   err_after  = lo_lo + 0.5 - one/2 (offset shrinks to 2^(b-1))
#[inline]
fn mr_mse_delta(mag: u32, one: u32) -> f64 {
    let half = (one >> 1) as f64;
    let lo_lo = (mag & (one - 1)) as f64;
    let lo_hi = (mag & ((one << 1) - 1)) as f64;
    (lo_hi + 0.5 - one as f64).powi(2) - (lo_lo + 0.5 - half).powi(2)
}

#[inline]
fn distortion_hint(bitplane: u8, newly_significant: usize, max_magnitude: u32) -> u32 {
    if newly_significant == 0 {
        return 0;
    }
    let plane_weight = 1u32 << bitplane.min(30);
    plane_weight
        .saturating_mul(newly_significant as u32 + 1)
        .saturating_mul((max_magnitude > 0) as u32 + 1)
}

#[inline]
fn encode_symbol(coder: &mut MqCoder, mode: NativeTier1PassCodingMode, ctx: u8, bit: u8) {
    match mode {
        NativeTier1PassCodingMode::Mq => coder.encode_with_ctx(ctx, bit),
        NativeTier1PassCodingMode::Raw => coder.bypass_encode(bit),
    }
}

/// The top plane has only a cleanup pass. Every lower plane has three
/// passes, independent of which samples turn significant.
fn coding_pass_count(magnitude_bitplanes: u8) -> usize {
    match magnitude_bitplanes {
        0 => 0,
        planes => 1 + 3 * usize::from(planes - 1),
    }
}

/// Marks the coefficients that first become significant at `bitplane` and
/// returns how many there are.
#[cfg(test)]
fn mark_newly_significant(coefficients: &[i32], significant: &mut [bool], bitplane: u8) -> usize {
    // Optimized: direct loop instead of iterator chain
    let mut newly_significant = 0;
    for i in 0..coefficients.len() {
        if significant[i] {
            continue;
        }
        let magnitude = coefficients[i].unsigned_abs();
        if ((magnitude >> bitplane) & 1) != 0 {
            significant[i] = true;
            newly_significant += 1;
        }
    }
    newly_significant
}

#[cfg(test)]
fn plan_coding_passes(coefficients: &[i32], magnitude_bitplanes: u8) -> Vec<NativeTier1Pass> {
    if magnitude_bitplanes == 0 {
        return Vec::new();
    }

    let mut passes = Vec::with_capacity(1 + magnitude_bitplanes.saturating_sub(1) as usize * 3);
    let mut significant = vec![false; coefficients.len()];
    let mut significant_count = 0usize;
    let mut pass_index = 0u16;
    let top = magnitude_bitplanes - 1;

    let top_newly_significant = mark_newly_significant(coefficients, &mut significant, top);

    let significant_before = significant_count;
    significant_count += top_newly_significant;
    let significant_after = significant_count;
    passes.push(NativeTier1Pass {
        kind: NativeTier1PassKind::Cleanup,
        bitplane: top,
        pass_index,
        coding_mode: NativeTier1PassCodingMode::Mq,
        termination: NativeTier1PassTermination::TermAll,
        segmark: false,
        significant_before,
        newly_significant: top_newly_significant,
        significant_after,
    });
    pass_index += 1;

    for bitplane in (0..top).rev() {
        let newly_significant = mark_newly_significant(coefficients, &mut significant, bitplane);

        let significant_before = significant_count;
        significant_count += newly_significant;
        let significant_after = significant_count;
        passes.push(NativeTier1Pass {
            kind: NativeTier1PassKind::SignificancePropagation,
            bitplane,
            pass_index,
            coding_mode: NativeTier1PassCodingMode::Mq,
            termination: NativeTier1PassTermination::TermAll,
            segmark: false,
            significant_before,
            newly_significant,
            significant_after,
        });
        pass_index += 1;

        passes.push(NativeTier1Pass {
            kind: NativeTier1PassKind::MagnitudeRefinement,
            bitplane,
            pass_index,
            coding_mode: NativeTier1PassCodingMode::Mq,
            termination: NativeTier1PassTermination::TermAll,
            segmark: false,
            significant_before: significant_after,
            newly_significant: 0,
            significant_after,
        });
        pass_index += 1;

        passes.push(NativeTier1Pass {
            kind: NativeTier1PassKind::Cleanup,
            bitplane,
            pass_index,
            coding_mode: NativeTier1PassCodingMode::Mq,
            termination: NativeTier1PassTermination::TermAll,
            segmark: false,
            significant_before: significant_after,
            newly_significant: 0,
            significant_after,
        });
        pass_index += 1;
    }

    passes
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::{
        NativeTier1Layout, NativeTier1LengthPolicy, NativeTier1PassCodingMode, NativeTier1PassKind,
        NativeTier1PassTermination, analyze_component_layout, band_max_bitplanes,
        encode_band_styled, encode_component_coefficients_for_tile_with_max_bitplanes,
        encode_component_coefficients_with, encode_placeholder_tier1,
    };
    use crate::encode::backend::native::NativeComponentCoefficients;
    use crate::encode::backend::native::layout::build_component_layout;
    use crate::j2k::decode_markers::CodeBlockStyle;
    use crate::plan::{BandOrientation, CodeBlockSize};

    #[test]
    fn packed_default_matches_general_mq_passes() {
        use crate::plan::BandOrientation::*;
        let mut seed = 113u32;
        for band in [Ll, Hl, Lh, Hh] {
            for (w, h) in [
                (1, 1),
                (3, 2),
                (7, 3),
                (8, 4),
                (5, 5),
                (16, 10),
                (13, 15),
                (64, 64),
            ] {
                for density in [1, 5, 23] {
                    check_packed_block(band, w, h, density, &mut seed);
                }
            }
        }
    }

    fn check_packed_wide_block(band: BandOrientation, w: usize, h: usize) {
        let data: Vec<i32> = (0..w * h)
            .map(|i| match i % 7 {
                0 => (1 << 20) + (i as i32),
                1 => -((1 << 19) + (i as i32)),
                2 => 1 << 20,
                3 => -(1 << 19),
                4 => (1 << 20) - 1,
                5 => (1 << 19) - 1,
                _ => 0,
            })
            .collect();
        let block = super::analyze_codeblock_coefficients(0, 0, band, 21, 0, 0, w, h, data);
        let style = CodeBlockStyle::default();
        let mut expected = super::encode_general(&block, style);
        // The optimized path reports the pre-SP count for refinement.
        let mut before_sp = 0;
        for pass in &mut expected.passes {
            if pass.kind == super::NativeTier1PassKind::SignificancePropagation {
                before_sp = pass.significant_before;
            } else if pass.kind == super::NativeTier1PassKind::MagnitudeRefinement {
                pass.significant_before = before_sp;
            }
        }
        assert_eq!(
            super::encode_codeblock_styled(&block, style, true),
            expected,
            "band {band:?} {w}x{h}"
        );
    }

    #[test]
    fn packed_wide_boundary_and_partial_stripes_match_general() {
        use crate::plan::BandOrientation::*;
        for band in [Ll, Hl, Lh, Hh] {
            for (w, h) in [(5, 3), (7, 2), (4, 1), (9, 5)] {
                check_packed_wide_block(band, w, h);
            }
        }
    }

    fn check_packed_block(band: BandOrientation, w: usize, h: usize, density: u32, seed: &mut u32) {
        let mut data: Vec<_> = (0..w * h)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if seed.is_multiple_of(density) {
                    (*seed as i32) >> 16
                } else {
                    0
                }
            })
            .collect();
        data[0] = if density == 23 { -(1 << 22) } else { -1025 };
        let block = super::analyze_codeblock_coefficients(0, 0, band, 18, 0, 0, w, h, data);
        let style = CodeBlockStyle::default();
        let mut expected = super::encode_general(&block, style);
        // The optimized path reports the pre-SP count for refinement.
        let mut before_sp = 0;
        for pass in &mut expected.passes {
            match pass.kind {
                super::NativeTier1PassKind::SignificancePropagation => {
                    before_sp = pass.significant_before
                }
                super::NativeTier1PassKind::MagnitudeRefinement => {
                    pass.significant_before = before_sp
                }
                _ => {}
            }
        }
        assert_eq!(
            super::encode_codeblock_styled(&block, style, true),
            expected
        );
        let source = super::NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: w,
            height: h,
            levels: 0,
            data: block.coefficients.clone(),
        };
        let rect = super::CodeBlockRect {
            tile_index: 0,
            block_id: 0,
            component: 0,
            resolution: 0,
            band,
            precinct_index: 0,
            x0: 0,
            y0: 0,
            x1: w as u32,
            y1: h as u32,
        };
        let mut worker = super::Worker::default();
        assert_eq!(
            super::encode_rect(
                &source,
                &rect,
                18,
                style,
                true,
                NativeTier1LengthPolicy::Conservative,
                &mut worker
            ),
            expected
        );
        assert_eq!(worker.samples.capacity(), 0);
        for pass in &mut expected.passes {
            pass.mse_numerator = 0.0;
        }
        assert_eq!(
            super::encode_codeblock_styled(&block, style, false),
            expected
        );
    }

    #[test]
    fn pass_count_matches_the_detailed_plan() {
        for planes in 0..=32 {
            let coefficient = if planes == 0 { 0 } else { 1i32 << (planes - 1) };
            let plan = super::plan_coding_passes(&[0, coefficient], planes);
            assert_eq!(
                super::coding_pass_count(planes),
                plan.len(),
                "planes={planes}"
            );
        }
    }

    #[test]
    fn tier1_analysis_computes_bitplane_metadata() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 4,
            levels: 2,
            data: vec![-38, 36, 0, 16, 144, 0, 0, 16, 0, 0, 0, 0, 64, 64, 0, 0],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");

        let analyzed = analyze_component_layout(&layout);
        let ll = analyzed
            .bands
            .iter()
            .find(|band| band.resolution == 0 && band.band == BandOrientation::Ll)
            .expect("ll band");
        assert_eq!(ll.blocks.len(), 1);
        assert_eq!(ll.blocks[0].max_magnitude, 38);
        assert_eq!(ll.blocks[0].magnitude_bitplanes, 6);
        // Mb(LL) = guard_bits - 1 + expn = 2 - 1 + 8 = 9; zero_bitplanes = 9 - 6 = 3.
        assert_eq!(ll.blocks[0].zero_bitplanes, 3);
        let passes =
            super::plan_coding_passes(&ll.blocks[0].coefficients, ll.blocks[0].magnitude_bitplanes);
        assert_eq!(passes.len(), 16);
        assert_eq!(passes[0].kind, NativeTier1PassKind::Cleanup);
        assert_eq!(passes[0].coding_mode, NativeTier1PassCodingMode::Mq);
        assert_eq!(passes[0].termination, NativeTier1PassTermination::TermAll);
        assert!(!passes[0].segmark);
        assert_eq!(passes[0].bitplane, 5);
        assert_eq!(passes[0].newly_significant, 1);

        let hh2 = analyzed
            .bands
            .iter()
            .find(|band| band.resolution == 2 && band.band == BandOrientation::Hh)
            .expect("resolution 2 hh band");
        assert_eq!(hh2.blocks[0].max_magnitude, 0);
        assert_eq!(hh2.blocks[0].magnitude_bitplanes, 0);
        // Empty HH band: Mb(HH) = guard_bits - 1 + expn = 2 - 1 + 10 = 11.
        assert_eq!(hh2.blocks[0].zero_bitplanes, 11);
        assert_eq!(
            super::coding_pass_count(hh2.blocks[0].magnitude_bitplanes),
            0
        );
    }

    #[test]
    fn direct_coefficient_plane_encoding_matches_legacy_layout_path() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 6,
            height: 6,
            levels: 1,
            data: (0..36).map(|v| v - 18).collect(),
        };
        let code_block_size = CodeBlockSize {
            width: 2,
            height: 2,
        };

        let legacy_layout =
            build_component_layout(&coefficients, code_block_size).expect("build layout");
        let legacy_analyzed = analyze_component_layout(&legacy_layout);
        let legacy_encoded = encode_placeholder_tier1(&legacy_analyzed);

        let direct_encoded =
            encode_component_coefficients_with(&coefficients, 0, code_block_size, 8, 2);

        assert_eq!(direct_encoded, legacy_encoded);
    }

    #[test]
    fn direct_coefficient_plane_encoding_preserves_tile_index() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 6,
            height: 6,
            levels: 1,
            data: (0..36).map(|v| v - 18).collect(),
        };
        let code_block_size = CodeBlockSize {
            width: 2,
            height: 2,
        };

        let encoded = encode_component_coefficients_for_tile_with_max_bitplanes(
            &coefficients,
            7,
            2,
            code_block_size,
            CodeBlockStyle::default(),
            true,
            super::NativeTier1LengthPolicy::Conservative,
            |_, band| band_max_bitplanes(8, 2, band),
        );

        assert!(
            encoded
                .bands
                .iter()
                .flat_map(|band| &band.blocks)
                .all(|block| block.tile_index == 7)
        );
    }

    #[test]
    fn tier1_analysis_preserves_band_and_block_counts() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 6,
            height: 6,
            levels: 1,
            data: (0..36).collect(),
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 2,
                height: 2,
            },
        )
        .expect("build layout");

        let analyzed = analyze_component_layout(&layout);
        assert_eq!(
            analyzed,
            NativeTier1Layout {
                bands: analyzed.bands.clone(),
            }
        );
        let hh = analyzed
            .bands
            .iter()
            .find(|band| band.band == BandOrientation::Hh)
            .expect("hh band");
        assert_eq!(hh.blocks.len(), 4);
        assert_eq!(hh.blocks[0].coefficient_count, 4);
        assert_eq!(hh.blocks[0].max_magnitude, 28);
        assert_eq!(hh.blocks[0].magnitude_bitplanes, 5);
        let passes =
            super::plan_coding_passes(&hh.blocks[0].coefficients, hh.blocks[0].magnitude_bitplanes);
        assert_eq!(passes.len(), 13);
        assert_eq!(
            passes
                .iter()
                .filter(|pass| pass.kind == NativeTier1PassKind::SignificancePropagation)
                .count(),
            4
        );
    }

    #[test]
    fn placeholder_tier1_encoding_produces_cumulative_pass_lengths() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 4,
            levels: 2,
            data: vec![-38, 36, 0, 16, 144, 0, 0, 16, 0, 0, 0, 0, 64, 64, 0, 0],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");
        let analyzed = analyze_component_layout(&layout);
        let encoded = encode_placeholder_tier1(&analyzed);

        let ll = encoded
            .bands
            .iter()
            .find(|band| band.resolution == 0 && band.band == BandOrientation::Ll)
            .expect("ll band");
        assert_eq!(ll.blocks[0].passes.len(), 16);
        // In single-termination mode, all bytes live in the code-block payload.
        let total: usize = ll.blocks[0].passes.iter().map(|p| p.length).sum();
        assert!(total > 0);
        assert_eq!(ll.blocks[0].payload.len(), total);
        assert_eq!(
            ll.blocks[0].passes[0].coding_mode,
            NativeTier1PassCodingMode::Mq
        );
        assert_eq!(
            ll.blocks[0].passes[0].termination,
            NativeTier1PassTermination::TermAll
        );
        assert!(!ll.blocks[0].passes[0].segmark);
        assert_eq!(
            ll.blocks[0].passes[0].cumulative_length,
            ll.blocks[0].passes[0].length
        );
        assert_eq!(
            ll.blocks[0].passes[1].cumulative_length,
            ll.blocks[0].passes[0].length + ll.blocks[0].passes[1].length
        );
        assert!(!ll.blocks[0].payload.is_empty());

        let hh2 = encoded
            .bands
            .iter()
            .find(|band| band.resolution == 2 && band.band == BandOrientation::Hh)
            .expect("resolution 2 hh band");
        assert!(hh2.blocks[0].passes.is_empty());
    }

    #[test]
    fn tier1_decoder_roundtrips_native_encoded_codeblock() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 4,
            levels: 2,
            data: vec![-38, 36, 0, 16, 144, 0, 0, 16, 0, 0, 0, 0, 64, 64, 0, 0],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");
        let analyzed = analyze_component_layout(&layout);
        let encoded = encode_placeholder_tier1(&analyzed);

        let analyzed_ll = analyzed
            .bands
            .iter()
            .find(|band| band.resolution == 0 && band.band == BandOrientation::Ll)
            .expect("analyzed ll");
        let encoded_ll = encoded
            .bands
            .iter()
            .find(|band| band.resolution == 0 && band.band == BandOrientation::Ll)
            .expect("encoded ll");
        let source = &analyzed_ll.blocks[0];
        let encoded_block = &encoded_ll.blocks[0];
        let data = encoded_block.payload.as_slice();

        let decoded = crate::decode::t1::decode_codeblock(
            source.width,
            source.height,
            source.band,
            source.zero_bitplanes + source.magnitude_bitplanes,
            source.zero_bitplanes as u32,
            encoded_block.passes.len() as u32,
            false,
            data,
        )
        .expect("decode codeblock");

        assert_eq!(decoded.coefficients, source.coefficients);
    }

    #[test]
    fn encoding_deterministic_across_calls() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 4,
            levels: 1,
            data: vec![7, -3, 0, 5, 2, -8, 1, 0, 4, 0, 6, -2, 0, 1, 0, 3],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");
        let analyzed = analyze_component_layout(&layout);
        let enc1 = encode_placeholder_tier1(&analyzed);
        let enc2 = encode_placeholder_tier1(&analyzed);

        for (b1, b2) in enc1.bands.iter().zip(enc2.bands.iter()) {
            for (p1, p2) in b1.blocks.iter().zip(b2.blocks.iter()) {
                assert_eq!(p1.passes, p2.passes, "encoding must be deterministic");
            }
        }
    }

    /// A 4x8 LL block (zero decomposition levels, so the whole plane is one
    /// band; two stripes, so vertically causal context formation has a
    /// boundary to act on) whose magnitudes reach eight bit-planes, so it has
    /// 22 coding passes and the bypass rule (raw from pass 10) applies.
    fn deep_ll_band() -> super::NativeTier1Band {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 8,
            levels: 0,
            data: vec![
                200, -3, 0, 150, 2, -8, 1, 0, 4, 0, 6, -2, 0, 1, 0, -255, 9, 0, -40, 3, 0, 77, 0,
                -1, 12, 0, 0, 5, -90, 2, 0, 0,
            ],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");
        analyze_component_layout(&layout)
            .bands
            .into_iter()
            .find(|band| band.band == BandOrientation::Ll)
            .expect("ll band")
    }

    fn styled(style: CodeBlockStyle) -> super::NativeEncodedTier1CodeBlock {
        let band = encode_band_styled(&deep_ll_band(), style);
        assert_eq!(band.blocks.len(), 1);
        band.blocks.into_iter().next().expect("one block")
    }

    /// Every styled encode keeps per-pass lengths that sum to the payload
    /// and cumulative lengths that end at it; segments end exactly where
    /// Table D.9 says.
    fn assert_lengths_consistent(
        block: &super::NativeEncodedTier1CodeBlock,
        style: CodeBlockStyle,
    ) {
        let total: usize = block.passes.iter().map(|pass| pass.length).sum();
        assert_eq!(total, block.payload.len());
        let mut running = 0;
        for (index, pass) in block.passes.iter().enumerate() {
            running += pass.length;
            assert_eq!(pass.cumulative_length, running, "pass {index}");
            let expected_terminated =
                index + 1 == block.passes.len() || style.pass_is_terminated(index as u32);
            assert_eq!(
                pass.is_terminated, expected_terminated,
                "pass {index} termination"
            );
            assert_eq!(
                pass.coding_mode == NativeTier1PassCodingMode::Raw,
                style.pass_is_raw(index as u32),
                "pass {index} mode"
            );
        }
    }

    // Annex D.4.1: retaining a prefix of one MQ segment must reproduce
    // the same symbols as terminating after each of those coding passes.
    fn assert_mq_prefixes(block: &super::NativeTier1CodeBlock) {
        use crate::decode::t1::{decode_codeblock, decode_codeblock_segments};
        use crate::decode::t2::DecodedCodewordSegment;

        let termall = CodeBlockStyle {
            terminate_each_pass: true,
            ..CodeBlockStyle::default()
        };
        let single = super::encode_codeblock_styled(block, CodeBlockStyle::default(), true);
        let reference = super::encode_codeblock_styled(block, termall, true);
        assert_lengths_consistent(&single, CodeBlockStyle::default());
        assert_lengths_consistent(&reference, termall);
        assert_eq!(single.passes.len(), reference.passes.len());
        assert!(single.passes[0].cumulative_length > 0);
        let mut segments = Vec::new();
        for (pass, terminated) in single.passes.iter().zip(&reference.passes) {
            let end = terminated.cumulative_length;
            segments.push(DecodedCodewordSegment {
                passes: 1,
                data: std::borrow::Cow::Borrowed(&reference.payload[end - terminated.length..end]),
            });
            let count = segments.len() as u32;
            let expected = decode_codeblock_segments(
                block.width,
                block.height,
                block.band,
                block.magnitude_bitplanes,
                0,
                count,
                termall,
                &segments,
            )
            .expect("terminated prefix");
            let actual = decode_codeblock(
                block.width,
                block.height,
                block.band,
                block.magnitude_bitplanes,
                0,
                count,
                false,
                &single.payload[..pass.cumulative_length],
            )
            .expect("single-segment prefix");
            assert_eq!(actual.coefficients, expected.coefficients, "prefix {count}");
        }
    }

    #[test]
    fn omitting_distortion_preserves_all_pass_metadata_except_mse() {
        let band = deep_ll_band();
        let block = &band.blocks[0];
        let mut measured = super::encode_codeblock_styled(block, CodeBlockStyle::default(), true);
        let unmeasured = super::encode_codeblock_styled(block, CodeBlockStyle::default(), false);
        assert!(measured.passes.iter().any(|pass| pass.mse_numerator > 0.0));
        for pass in &mut measured.passes {
            pass.mse_numerator = 0.0;
        }
        assert_eq!(unmeasured, measured);
    }

    #[test]
    fn d41_single_term_mixed_prefixes() {
        assert_mq_prefixes(&deep_ll_band().blocks[0]);
    }

    #[test]
    fn d41_single_term_sparse_prefixes() {
        // The first cleanup can finish before the coder emits its first byte.
        let mut coefficients = vec![0; 16];
        coefficients[0] = -128;
        let block = super::analyze_codeblock_coefficients(
            0,
            0,
            BandOrientation::Ll,
            8,
            0,
            0,
            4,
            4,
            coefficients,
        );
        assert_mq_prefixes(&block);
    }

    fn interval_encode(block: &super::NativeTier1CodeBlock) -> super::NativeEncodedTier1CodeBlock {
        super::encode_with_worker(
            block,
            CodeBlockStyle::default(),
            false,
            NativeTier1LengthPolicy::Interval,
            &mut super::Worker::default(),
        )
    }

    /// Check one generated block: the interval policy must keep the same
    /// symbols and terminated payload as the conservative rule, never lengthen
    /// a pass, stay monotone and end at the payload, and every selected prefix
    /// must decode exactly the coefficients the full segment decodes for the
    /// same passes. Returns the conservative and tightened byte totals.
    fn check_interval_block(
        w: usize,
        h: usize,
        band: BandOrientation,
        density: u32,
        seed: &mut u32,
    ) -> (usize, usize) {
        let data: Vec<i32> = (0..w * h)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if seed.is_multiple_of(density) {
                    (*seed as i32) >> 16
                } else {
                    0
                }
            })
            .collect();
        let block = super::analyze_codeblock_coefficients(0, 0, band, 18, 0, 0, w, h, data);
        if block.magnitude_bitplanes == 0 {
            return (0, 0);
        }
        let conservative = super::encode_codeblock_styled(&block, CodeBlockStyle::default(), false);
        let tightened = interval_encode(&block);
        let label = format!("{w}x{h} {band:?} density {density}");
        assert_eq!(conservative.payload, tightened.payload, "{label}: payload");
        assert_eq!(conservative.passes.len(), tightened.passes.len(), "{label}");
        assert!(!tightened.payload.is_empty(), "{label}");
        assert_ne!(
            tightened.payload.last(),
            Some(&0xff),
            "{label}: the segment may not end on 0xff"
        );

        let last = tightened.passes.len() - 1;
        let mut running = 0;
        let mut conservative_total = 0;
        let mut tightened_total = 0;
        for (index, (old, new)) in conservative
            .passes
            .iter()
            .zip(&tightened.passes)
            .enumerate()
        {
            assert_eq!(
                (old.kind, old.bitplane, old.newly_significant),
                (new.kind, new.bitplane, new.newly_significant),
                "{label}: pass {index} symbols"
            );
            assert!(
                new.cumulative_length <= old.cumulative_length,
                "{label}: pass {index} lengthened"
            );
            running += new.length;
            assert_eq!(new.cumulative_length, running, "{label}: pass {index}");
            if index < last {
                let before = if index == 0 {
                    0
                } else {
                    tightened.passes[index - 1].cumulative_length
                };
                assert!(
                    new.cumulative_length >= before,
                    "{label}: pass {index} not monotone"
                );
                if new.cumulative_length > 0 {
                    assert_ne!(
                        tightened.payload[new.cumulative_length - 1],
                        0xff,
                        "{label}: pass {index} prefix ends on 0xff"
                    );
                }
                conservative_total += old.cumulative_length;
                tightened_total += new.cumulative_length;
            }
        }
        assert_eq!(
            tightened.passes[last].cumulative_length,
            tightened.payload.len(),
            "{label}: the last pass takes the segment"
        );

        let max_bitplanes = block.zero_bitplanes + block.magnitude_bitplanes;
        for (index, pass) in tightened.passes.iter().enumerate().take(last) {
            let passes = index as u32 + 1;
            let expected = crate::decode::t1::decode_codeblock(
                w,
                h,
                band,
                max_bitplanes,
                block.zero_bitplanes as u32,
                passes,
                false,
                &tightened.payload,
            )
            .expect("full segment decodes");
            let actual = crate::decode::t1::decode_codeblock(
                w,
                h,
                band,
                max_bitplanes,
                block.zero_bitplanes as u32,
                passes,
                false,
                &tightened.payload[..pass.cumulative_length],
            )
            .expect("prefix decodes");
            let prefix = pass.cumulative_length;
            assert_eq!(
                actual.coefficients, expected.coefficients,
                "{label}: pass {index} at prefix {prefix}"
            );
        }
        (conservative_total, tightened_total)
    }

    /// Generated sparse, dense, long and partially filled blocks: every prefix
    /// the interval policy selects must be decision-exact, and the policy must
    /// actually save bytes.
    #[test]
    fn interval_lengths_decode_every_selected_pass() {
        let mut seed = 0x9E37_79B9u32;
        let mut conservative_total = 0usize;
        let mut tightened_total = 0usize;
        for (w, h) in [(1, 1), (3, 2), (4, 4), (8, 8), (13, 7), (16, 16)] {
            for band in [
                BandOrientation::Ll,
                BandOrientation::Hl,
                BandOrientation::Lh,
                BandOrientation::Hh,
            ] {
                for density in [1, 7] {
                    let (conservative, tightened) =
                        check_interval_block(w, h, band, density, &mut seed);
                    conservative_total += conservative;
                    tightened_total += tightened;
                }
            }
        }
        // The tightened rule must actually save, not merely never lengthen.
        assert!(
            tightened_total * 50 <= conservative_total * 49,
            "expected at least 2% savings: {tightened_total} vs {conservative_total}"
        );
        // A full-size code block: long prefix chains and many passes. It must
        // save as well, though the pinned ratio above is over the small matrix.
        for band in [BandOrientation::Ll, BandOrientation::Hh] {
            let (conservative, tightened) = check_interval_block(64, 64, band, 7, &mut seed);
            assert!(
                tightened < conservative,
                "64x64 {band:?}: no savings ({tightened} vs {conservative})"
            );
        }
    }

    #[test]
    fn predictable_termination_changes_terminated_passes() {
        let termall = CodeBlockStyle {
            terminate_each_pass: true,
            ..CodeBlockStyle::default()
        };
        let erterm = CodeBlockStyle {
            predictable_termination: true,
            ..termall
        };
        let plain = styled(termall);
        let predictable = styled(erterm);
        assert_lengths_consistent(&plain, termall);
        assert_lengths_consistent(&predictable, erterm);
        assert_eq!(plain.passes.len(), 22);
        assert!(plain.passes.iter().all(|pass| pass.is_terminated));
        assert!(
            predictable
                .passes
                .iter()
                .all(|pass| pass.termination == NativeTier1PassTermination::ErTerm)
        );
        assert_ne!(
            plain.payload, predictable.payload,
            "ERTERM should change at least one terminated pass"
        );
    }

    #[test]
    fn segmentation_symbols_mark_cleanup_passes() {
        let plain = CodeBlockStyle {
            terminate_each_pass: true,
            ..CodeBlockStyle::default()
        };
        let segsym = CodeBlockStyle {
            segmentation_symbols: true,
            ..plain
        };
        let without = styled(plain);
        let with = styled(segsym);
        assert_lengths_consistent(&with, segsym);
        let cleanups: Vec<_> = with
            .passes
            .iter()
            .filter(|pass| pass.kind == NativeTier1PassKind::Cleanup)
            .collect();
        assert_eq!(cleanups.len(), 8);
        assert!(cleanups.iter().all(|pass| pass.segmark));
        assert!(with.passes.iter().filter(|pass| pass.segmark).count() == 8);
        assert_ne!(with.payload, without.payload);
    }

    #[test]
    fn bypass_codes_lower_significance_and_refinement_passes_raw() {
        let bypass = CodeBlockStyle {
            bypass: true,
            ..CodeBlockStyle::default()
        };
        let block = styled(bypass);
        assert_lengths_consistent(&block, bypass);
        let raw: Vec<_> = block
            .passes
            .iter()
            .filter(|pass| pass.coding_mode == NativeTier1PassCodingMode::Raw)
            .collect();
        // Passes 10..22 minus the four cleanups among them.
        assert_eq!(raw.len(), 8);
        assert!(raw.iter().all(|pass| pass.pass_index >= 10));
        assert!(
            raw.iter()
                .all(|pass| pass.kind != NativeTier1PassKind::Cleanup)
        );
        // Table D.9 segments: passes 0..=9, then (SP, MR) raw and CL alone.
        let terminated: Vec<u16> = block
            .passes
            .iter()
            .filter(|pass| pass.is_terminated)
            .map(|pass| pass.pass_index)
            .collect();
        assert_eq!(terminated, vec![9, 11, 12, 14, 15, 17, 18, 20, 21]);

        let mq = styled(CodeBlockStyle::default());
        assert_ne!(mq.payload, block.payload);
        // The MQ-coded prefix is the same codeword up to the first termination.
        assert!(block.passes[9].cumulative_length > 0);
    }

    #[test]
    fn reset_and_causal_switches_change_the_codeword_but_not_its_shape() {
        for style in [
            CodeBlockStyle {
                reset_contexts: true,
                ..CodeBlockStyle::default()
            },
            CodeBlockStyle {
                vertical_causal: true,
                ..CodeBlockStyle::default()
            },
        ] {
            let block = styled(style);
            assert_lengths_consistent(&block, style);
            assert_eq!(block.passes.len(), 22);
            assert!(
                block
                    .passes
                    .iter()
                    .filter(|pass| pass.is_terminated)
                    .count()
                    == 1
            );
            assert_ne!(
                block.payload,
                styled(CodeBlockStyle::default()).payload,
                "{style:?}"
            );
        }
    }
}
