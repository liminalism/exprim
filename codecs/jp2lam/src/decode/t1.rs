//! Tier-1 code-block decoding for the default Part 1 MQ path.
//!
//! This mirrors the encoder pass scan in `encode/backend/native/t1.rs`:
//! top bit-plane cleanup only, then SP -> MR -> cleanup for lower bit-planes.

use crate::error::{Jp2LamError, Result};
use crate::j2k::decode_markers::{CodeBlockStyle, CodestreamHeader, WaveletTransform};
use crate::mq::{MqDecoder, MqLocal, RawDecoder, T1_CTXNO_AGG, T1_CTXNO_MAG, T1_CTXNO_UNI};
use crate::plan::BandOrientation;
use crate::tier1::consts::{
    T1_LUT_SGN_E, T1_LUT_SGN_N, T1_LUT_SGN_S, T1_LUT_SGN_W, T1_SIGMA_E, T1_SIGMA_N, T1_SIGMA_NE,
    T1_SIGMA_NEIGHBOURS, T1_SIGMA_NW, T1_SIGMA_S, T1_SIGMA_W,
};
use crate::tier1::helpers::orientation_index;
use crate::tier1::luts::{LUT_CTXNO_ZC, LUT_SC_CTX_SPB};
use crate::tier1::stripe::{
    StripeFlags, T1_CHI_0_I, T1_CHI_1_I, T1_CHI_2_I, T1_CHI_5_I, T1_MU_0, T1_PI_0, T1_PI_ALL,
    T1_SIGMA_15, T1_SIGMA_16, T1_SIGMA_17, T1_SIGMA_THIS,
};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use super::stats::StatsSink;
use super::t2::{DecodedCodewordSegment, DecodedTilePackets};

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecodedCodeBlockCoefficients {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) coefficients: Vec<i32>,
}

/// A fully decoded tile-component coefficient plane, already in the exact
/// numeric domain the inverse DWT consumes.
///
/// Reversible 5/3 coding carries no quantization, so Tier-1 writes the raw
/// integer magnitudes the inverse 5/3 lifting steps expect. Irreversible 9/7
/// coding is dequantized as each code block is emitted, so Tier-1 writes the
/// final `f32` subband samples directly and no separate full-image `i32`
/// coefficient plane or dequantization sweep is materialized.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CoefficientPlane {
    Integer(Vec<i32>),
    SplitInteger(crate::dwt::SplitSubbands<i32>),
    WindowedInteger(crate::dwt::WindowedSplitSubbands<i32>),
    Real(Vec<f32>),
    SplitReal(crate::dwt::SplitSubbands<f32>),
    WindowedReal(crate::dwt::WindowedSplitSubbands<f32>),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DecodedTileCoefficients {
    pub(crate) component: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) max_abs: u32,
    pub(crate) plane: CoefficientPlane,
}

fn copy_or_zero_band_rows_i32(
    buf: &crate::dwt::SubbandBuf<i32>,
    out: &mut [i32],
    out_stride: usize,
    out_x0: usize,
    band_w: usize,
    rows: usize,
) {
    if band_w == 0 || rows == 0 {
        return;
    }
    match buf {
        crate::dwt::SubbandBuf::Zero { .. } => {
            for y in 0..rows {
                let start = y * out_stride + out_x0;
                out[start..start + band_w].fill(0);
            }
        }
        crate::dwt::SubbandBuf::Plane(src) => {
            for y in 0..rows {
                let start = y * out_stride + out_x0;
                out[start..start + band_w].copy_from_slice(&src[y * band_w..(y + 1) * band_w]);
            }
        }
    }
}

fn copy_or_zero_band_rows_f32(
    buf: &crate::dwt::SubbandBuf<f32>,
    out: &mut [f32],
    out_stride: usize,
    out_x0: usize,
    band_w: usize,
    rows: usize,
) {
    if band_w == 0 || rows == 0 {
        return;
    }
    match buf {
        crate::dwt::SubbandBuf::Zero { .. } => {
            for y in 0..rows {
                let start = y * out_stride + out_x0;
                out[start..start + band_w].fill(0.0);
            }
        }
        crate::dwt::SubbandBuf::Plane(src) => {
            for y in 0..rows {
                let start = y * out_stride + out_x0;
                out[start..start + band_w].copy_from_slice(&src[y * band_w..(y + 1) * band_w]);
            }
        }
    }
}

fn flatten_split_i32(
    split: crate::dwt::SplitSubbands<i32>,
    pool: &super::Jp2BufferPool,
) -> Vec<i32> {
    let (width, height) = (split.width, split.height);
    let sn = width.div_ceil(2);
    let dn = width - sn;
    let sv = height.div_ceil(2);
    let dv = height - sv;
    let mut out = pool.take_for_overwrite_i32(width * height);
    copy_or_zero_band_rows_i32(&split.coarse, &mut out, width, 0, sn, sv);
    copy_or_zero_band_rows_i32(&split.hl1, &mut out, width, sn, dn, sv);
    if dv > 0 {
        match &split.lh_hh1 {
            crate::dwt::SubbandBuf::Zero { .. } => out[sv * width..].fill(0),
            crate::dwt::SubbandBuf::Plane(src) => out[sv * width..].copy_from_slice(src),
        }
    }
    split.coarse.park(pool);
    split.hl1.park(pool);
    split.lh_hh1.park(pool);
    out
}

fn flatten_split_f32(
    split: crate::dwt::SplitSubbands<f32>,
    pool: &super::Jp2BufferPool,
) -> Vec<f32> {
    let (width, height) = (split.width, split.height);
    let sn = width.div_ceil(2);
    let dn = width - sn;
    let sv = height.div_ceil(2);
    let dv = height - sv;
    let mut out = pool.take_for_overwrite_f32(width * height);
    copy_or_zero_band_rows_f32(&split.coarse, &mut out, width, 0, sn, sv);
    copy_or_zero_band_rows_f32(&split.hl1, &mut out, width, sn, dn, sv);
    if dv > 0 {
        match &split.lh_hh1 {
            crate::dwt::SubbandBuf::Zero { .. } => out[sv * width..].fill(0.0),
            crate::dwt::SubbandBuf::Plane(src) => out[sv * width..].copy_from_slice(src),
        }
    }
    split.coarse.park(pool);
    split.hl1.park(pool);
    split.lh_hh1.park(pool);
    out
}

impl DecodedTileCoefficients {
    /// Take the reversible integer plane, erroring if this tile was decoded as
    /// an irreversible (dequantized `f32`) plane.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn into_integer(self) -> Result<Vec<i32>> {
        self.into_integer_with_pool(&super::Jp2BufferPool::disabled())
    }

    pub(crate) fn into_integer_with_pool(self, pool: &super::Jp2BufferPool) -> Result<Vec<i32>> {
        match self.plane {
            CoefficientPlane::Integer(values) => Ok(values),
            CoefficientPlane::SplitInteger(split) => Ok(flatten_split_i32(split, pool)),
            CoefficientPlane::WindowedInteger(_) => Err(invalid(
                "windowed region coefficient plane cannot be flattened to a full tile",
            )),
            CoefficientPlane::Real(_)
            | CoefficientPlane::SplitReal(_)
            | CoefficientPlane::WindowedReal(_) => Err(invalid(
                "reversible reconstruction requested for an irreversible coefficient plane",
            )),
        }
    }

    /// Take the irreversible, already-dequantized `f32` plane, erroring if this
    /// tile was decoded as a reversible integer plane.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn into_real(self) -> Result<Vec<f32>> {
        self.into_real_with_pool(&super::Jp2BufferPool::disabled())
    }

    pub(crate) fn into_real_with_pool(self, pool: &super::Jp2BufferPool) -> Result<Vec<f32>> {
        match self.plane {
            CoefficientPlane::Real(values) => Ok(values),
            CoefficientPlane::SplitReal(split) => Ok(flatten_split_f32(split, pool)),
            CoefficientPlane::WindowedReal(_) => Err(invalid(
                "windowed region coefficient plane cannot be flattened to a full tile",
            )),
            CoefficientPlane::Integer(_)
            | CoefficientPlane::SplitInteger(_)
            | CoefficientPlane::WindowedInteger(_) => Err(invalid(
                "irreversible reconstruction requested for a reversible coefficient plane",
            )),
        }
    }
}

pub(crate) struct Tier1Scratch {
    width: usize,
    height: usize,
    /// Decoded (signed) coefficients in coding order: the four samples of a
    /// stripe column are adjacent, sample `(x, y)` at
    /// `((y / 4) * width + x) * 4 + y % 4`. The passes walk columns, so each
    /// column's samples share a cache line and need no row arithmetic.
    coefficients: Vec<i32>,
    flags: StripeFlags,
    /// [`Self::coefficients`] output, filled on request.
    row_major: Vec<i32>,
}

impl Tier1Scratch {
    pub(crate) fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            coefficients: Vec::new(),
            flags: StripeFlags::new(),
            row_major: Vec::new(),
        }
    }

    /// The decoded block, row-major `width × height`.
    pub(crate) fn coefficients(&mut self) -> &[i32] {
        let mut row_major = std::mem::take(&mut self.row_major);
        row_major.clear();
        for y in 0..self.height {
            let (columns, ci) = self.row(y);
            row_major.extend(columns.iter().map(|column| column[ci]));
        }
        self.row_major = row_major;
        &self.row_major
    }

    /// Row `y` of the decoded block: the columns of its stripe and the
    /// position of the row within each.
    #[inline(always)]
    pub(crate) fn row(&self, y: usize) -> (&[[i32; 4]], usize) {
        let stripe = 4 * self.width * (y / 4);
        let (columns, _) = self.coefficients[stripe..stripe + 4 * self.width].as_chunks::<4>();
        (columns, y % 4)
    }

    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn height(&self) -> usize {
        self.height
    }

    fn reset(&mut self, width: usize, height: usize) -> Result<()> {
        let coefficient_count = width
            .checked_mul(height.div_ceil(4))
            .and_then(|columns| columns.checked_mul(4))
            .ok_or_else(|| invalid("code-block coefficient count overflow"))?;
        self.width = width;
        self.height = height;
        self.coefficients.clear();
        self.coefficients.resize(coefficient_count, 0);
        self.flags.reset(width, height);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn decode_tile_components(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
) -> Result<Vec<DecodedTileCoefficients>> {
    let mut stats = StatsSink::disabled();
    decode_tile_components_profiled(header, packets, &mut stats)
}

#[cfg(test)]
pub(crate) fn decode_tile_components_profiled(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<DecodedTileCoefficients>> {
    let mut scratch = Tier1Scratch::new();
    decode_tile_components_with_scratch(header, packets, stats, &mut scratch, 1)
}

#[cfg(test)]
pub(crate) fn decode_tile_components_with_scratch(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    stats: &mut StatsSink<'_>,
    scratch: &mut Tier1Scratch,
    worker_count: usize,
) -> Result<Vec<DecodedTileCoefficients>> {
    let mut worker_scratches = Vec::new();
    let disabled = super::Jp2BufferPool::disabled();
    decode_tile_component_range_with_scratch(
        header,
        packets,
        0..header.siz.components.len(),
        false,
        stats,
        scratch,
        &mut worker_scratches,
        worker_count,
        &disabled,
        None,
    )
}

struct SplitMask {
    need_coarse: bool,
    need_hl1: bool,
    need_lh_hh1: bool,
}

fn compute_split_masks(
    packets: &DecodedTilePackets<'_>,
    active_range: std::ops::Range<usize>,
    levels: u8,
) -> Vec<SplitMask> {
    let mut masks: Vec<SplitMask> = (0..active_range.len())
        .map(|_| SplitMask {
            need_coarse: false,
            need_hl1: false,
            need_lh_hh1: false,
        })
        .collect();
    for block in &packets.codeblocks {
        if block.passes == 0 || !active_range.contains(&block.component) {
            continue;
        }
        let mask = &mut masks[block.component - active_range.start];
        if block.resolution < levels || levels == 0 {
            mask.need_coarse = true;
        } else if block.band == BandOrientation::Ll {
            mask.need_coarse = true;
        } else if block.band == BandOrientation::Hl {
            mask.need_hl1 = true;
        } else {
            mask.need_lh_hh1 = true;
        }
    }
    masks
}

fn window_band_flags(
    packets: &DecodedTilePackets<'_>,
    component: usize,
    band_rects: &[(usize, usize, usize, usize)],
) -> Vec<(usize, usize, usize, usize, bool)> {
    let mut flags: Vec<(usize, usize, usize, usize, bool)> = band_rects
        .iter()
        .map(|&(x0, y0, x1, y1)| (x0, y0, x1, y1, false))
        .collect();
    for block in &packets.codeblocks {
        if block.component != component || block.passes == 0 {
            continue;
        }
        let slot = crate::dwt::windowed_band_slot(block.resolution, block.band);
        let Some(entry) = flags.get_mut(slot) else {
            continue;
        };
        let (bx0, by0, bx1, by1) = (
            block.x0 as usize,
            block.y0 as usize,
            block.x1 as usize,
            block.y1 as usize,
        );
        if bx0 < entry.2 && bx1 > entry.0 && by0 < entry.3 && by1 > entry.1 {
            entry.4 = true;
        }
    }
    flags
}

fn alloc_component_plane(
    transform: WaveletTransform,
    cw: usize,
    ch: usize,
    use_split: bool,
    mask: &SplitMask,
    zeroed: bool,
    pool: &super::Jp2BufferPool,
) -> CoefficientPlane {
    match (transform, use_split) {
        (WaveletTransform::Irreversible97, true) => CoefficientPlane::SplitReal(
            crate::dwt::SplitSubbands::<f32>::new_with_pool(
                cw,
                ch,
                mask.need_coarse,
                mask.need_hl1,
                mask.need_lh_hh1,
                zeroed,
                pool,
            ),
        ),
        (WaveletTransform::Irreversible97, false) => {
            CoefficientPlane::Real(pool.take_zeroed_f32(cw * ch))
        }
        (WaveletTransform::Reversible53, true) => CoefficientPlane::SplitInteger(
            crate::dwt::SplitSubbands::<i32>::new_with_pool(
                cw,
                ch,
                mask.need_coarse,
                mask.need_hl1,
                mask.need_lh_hh1,
                zeroed,
                pool,
            ),
        ),
        (WaveletTransform::Reversible53, false) => {
            CoefficientPlane::Integer(pool.take_zeroed_i32(cw * ch))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_tile_component_range_with_scratch(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    component_range: std::ops::Range<usize>,
    allow_split: bool,
    stats: &mut StatsSink<'_>,
    scratch: &mut Tier1Scratch,
    worker_scratches: &mut Vec<Tier1Scratch>,
    worker_count: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Vec<DecodedTileCoefficients>> {
    let component_count = header.siz.components.len();
    let end_comp = component_range.end.min(component_count);
    let start_comp = component_range.start.min(end_comp);
    let active_range = start_comp..end_comp;
    if cancel.is_some_and(|f| f()) {
        return Err(Jp2LamError::Cancelled);
    }
    let levels = header.cod.decomposition_levels;
    let split_ok = allow_split && levels >= 1;
    let masks = compute_split_masks(packets, active_range.clone(), levels);
    let mut components = Vec::with_capacity(active_range.len());
    for component in active_range.clone() {
        let (cw, ch) = header.tile_component_dims(component)?;
        let use_split = split_ok && cw > 0 && ch > 0;
        let mask = &masks[component - start_comp];
        let zeroed = !split_ok;
        let plane = alloc_component_plane(
            header.transform_for(component),
            cw,
            ch,
            use_split,
            mask,
            zeroed,
            pool,
        );
        components.push(DecodedTileCoefficients {
            component,
            width: cw,
            height: ch,
            max_abs: 0,
            plane,
        });
    }
    decode_tile_planes_impl(
        header,
        packets,
        active_range,
        &mut components,
        split_ok,
        stats,
        scratch,
        worker_scratches,
        worker_count,
        cancel,
    )?;
    Ok(components)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_tile_component_range_windowed_with_scratch(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    component_range: std::ops::Range<usize>,
    region_width: usize,
    region_height: usize,
    levels: &[crate::dwt::WindowedLevelGeom],
    band_rects: &[(usize, usize, usize, usize)],
    stats: &mut StatsSink<'_>,
    scratch: &mut Tier1Scratch,
    worker_scratches: &mut Vec<Tier1Scratch>,
    worker_count: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Vec<DecodedTileCoefficients>> {
    let component_count = header.siz.components.len();
    let end_comp = component_range.end.min(component_count);
    let start_comp = component_range.start.min(end_comp);
    let active_range = start_comp..end_comp;
    if cancel.is_some_and(|f| f()) {
        return Err(Jp2LamError::Cancelled);
    }
    let mut components = Vec::with_capacity(active_range.len());
    for component in active_range.clone() {
        let flags = window_band_flags(packets, component, band_rects);
        let plane = match header.transform_for(component) {
            WaveletTransform::Irreversible97 => CoefficientPlane::WindowedReal(
                crate::dwt::WindowedSplitSubbands::<f32>::new_with_pool(
                    region_width,
                    region_height,
                    levels.to_vec(),
                    &flags,
                    true,
                    pool,
                ),
            ),
            WaveletTransform::Reversible53 => CoefficientPlane::WindowedInteger(
                crate::dwt::WindowedSplitSubbands::<i32>::new_with_pool(
                    region_width,
                    region_height,
                    levels.to_vec(),
                    &flags,
                    true,
                    pool,
                ),
            ),
        };
        components.push(DecodedTileCoefficients {
            component,
            width: region_width,
            height: region_height,
            max_abs: 0,
            plane,
        });
    }
    decode_tile_planes_impl(
        header,
        packets,
        active_range,
        &mut components,
        false,
        stats,
        scratch,
        worker_scratches,
        worker_count,
        cancel,
    )?;
    Ok(components)
}

#[allow(clippy::too_many_arguments)]
fn decode_tile_planes_impl(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    active_range: std::ops::Range<usize>,
    components: &mut [DecodedTileCoefficients],
    unscrubbed_split: bool,
    stats: &mut StatsSink<'_>,
    scratch: &mut Tier1Scratch,
    worker_scratches: &mut Vec<Tier1Scratch>,
    worker_count: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    if components.is_empty() {
        return Ok(());
    }
    let start_comp = active_range.start;
    let planes = BlockPlanes::new(components, start_comp);
    let zero_rects = if unscrubbed_split {
        collect_zero_rects(packets, &active_range, &planes)
    } else {
        Vec::new()
    };
    if stats.is_enabled() || worker_count <= 1 {
        decode_tile_planes_serial(
            header,
            packets,
            &active_range,
            &planes,
            &zero_rects,
            unscrubbed_split,
            components,
            scratch,
            stats,
            cancel,
        )?;
        return Ok(());
    }
    decode_codeblocks_parallel(
        header,
        packets,
        active_range,
        &planes,
        &zero_rects,
        unscrubbed_split,
        components,
        worker_scratches,
        worker_count,
        cancel,
    )?;
    Ok(())
}

const MAX_LOCAL_COMPS: usize = 16;

#[repr(align(64))]
struct CacheAligned<T>(T);

#[allow(clippy::too_many_arguments)]
fn decode_tile_planes_serial(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    active_range: &std::ops::Range<usize>,
    planes: &BlockPlanes,
    zero_rects: &[ZeroRect],
    unscrubbed_split: bool,
    components: &mut [DecodedTileCoefficients],
    scratch: &mut Tier1Scratch,
    stats: &mut StatsSink<'_>,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    for rect in zero_rects {
        // SAFETY: zero rects are pairwise disjoint with decoded blocks and each other.
        unsafe { planes.zero_rect(rect)? };
    }
    let mut local_max = [0u32; MAX_LOCAL_COMPS];
    let mut decoded_idx = 0usize;
    for block in &packets.codeblocks {
        if !active_range.contains(&block.component) {
            continue;
        }
        if (decoded_idx & 15) == 0 && cancel.is_some_and(|f| f()) {
            return Err(Jp2LamError::Cancelled);
        }
        decoded_idx += 1;
        let params = block_params(header, block)?;
        let has_nonzero = decode_codeblock_segments_into(
            params.block_width,
            params.block_height,
            block.band,
            params.max_bitplanes,
            block.zero_bitplanes,
            block.passes,
            header.cod.code_block_style,
            packets.block_segments(block),
            scratch,
            stats,
        )?;
        let output_start = stats.start();
        if !has_nonzero {
            if unscrubbed_split {
                // SAFETY: code blocks are pairwise disjoint.
                unsafe { planes.zero_block(block)? };
            }
        } else {
            // SAFETY: nothing else writes the planes while this loop runs.
            let bmax = unsafe { planes.write_block(block, scratch, params.step)? };
            record_block_max(&mut local_max, &planes, block.component - active_range.start, bmax);
        }
        stats.finish(output_start, |stats, elapsed| {
            stats.tier1_block_output_ns = stats.tier1_block_output_ns.saturating_add(elapsed);
        });
    }
    planes.store_max_abs(components, &local_max);
    Ok(())
}

#[inline]
fn record_block_max(local_max: &mut [u32; MAX_LOCAL_COMPS], planes: &BlockPlanes, slot: usize, bmax: u32) {
    if bmax == 0 {
        return;
    }
    if slot < MAX_LOCAL_COMPS {
        local_max[slot] = local_max[slot].max(bmax);
    } else {
        planes.max_abs[slot].fetch_max(bmax, Ordering::Relaxed);
    }
}

struct BlockParams {
    block_width: usize,
    block_height: usize,
    max_bitplanes: u8,
    /// Scalar dequantization step for the irreversible 9/7 path; `None` for the
    /// reversible 5/3 path, which carries no quantization.
    step: Option<f32>,
}

/// Resolve a code block's decode geometry, magnitude bit-plane count, and (for
/// the irreversible path) its fused dequantization step from the codestream
/// headers. Shared by the serial and parallel Tier-1 loops.
fn block_params(
    header: &CodestreamHeader,
    block: &super::t2::DecodedCodeBlock,
) -> Result<BlockParams> {
    // Per-component quantization: a QCC override for this component, else the
    // default QCD (ISO/IEC 15444-1 Annex A.6.5).
    let comp_quant = header.quant_for(block.component);
    let quant = *comp_quant
        .steps
        .get(block.band_index % comp_quant.steps.len())
        .ok_or_else(|| invalid("missing quantization step for decoded subband"))?;
    let precision = header
        .siz
        .components
        .get(block.component)
        .ok_or_else(|| invalid("decoded code-block references invalid component"))?
        .precision;
    if matches!(
        header.transform_for(block.component),
        WaveletTransform::Reversible53
    ) {
        let effective_precision = if header.cod.use_mct && matches!(block.component, 1 | 2) {
            u32::from(precision).saturating_add(1)
        } else {
            u32::from(precision)
        };
        let maximum_exponent =
            crate::dwt::norms::reversible_exponent(effective_precision, block.band);
        if quant.exponent > maximum_exponent {
            return Err(invalid(format!(
                "reversible subband exponent {} exceeds the {effective_precision}-bit component bound {maximum_exponent}",
                quant.exponent
            )));
        }
    }
    let max_bitplanes = comp_quant.guard_bits.saturating_sub(1) + quant.exponent;
    let step = if matches!(
        header.transform_for(block.component),
        WaveletTransform::Irreversible97
    ) {
        Some(super::reconstruct::quant_step(
            u32::from(precision),
            block.band,
            quant,
        ))
    } else {
        None
    };
    Ok(BlockParams {
        block_width: (block.x1 - block.x0) as usize,
        block_height: (block.y1 - block.y0) as usize,
        max_bitplanes,
        step,
    })
}

#[derive(Clone, Copy)]
struct WindowedBandPtr<T> {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    ptr: *mut T,
}

fn subband_buf_mut_ptr<T>(buf: &mut crate::dwt::SubbandBuf<T>) -> *mut T {
    match buf {
        crate::dwt::SubbandBuf::Zero { .. } => std::ptr::null_mut(),
        crate::dwt::SubbandBuf::Plane(vec) => vec.as_mut_ptr(),
    }
}

enum PlanePtr {
    Integer {
        ptr: *mut i32,
        stride: usize,
        len: usize,
    },
    SplitInteger {
        coarse: *mut i32,
        hl1: *mut i32,
        lh_hh1: *mut i32,
        width: usize,
        sn: usize,
        dn: usize,
        sv: usize,
        dv: usize,
    },
    WindowedInteger(Vec<WindowedBandPtr<i32>>),
    Real {
        ptr: *mut f32,
        stride: usize,
        len: usize,
    },
    SplitReal {
        coarse: *mut f32,
        hl1: *mut f32,
        lh_hh1: *mut f32,
        width: usize,
        sn: usize,
        dn: usize,
        sv: usize,
        dv: usize,
    },
    WindowedReal(Vec<WindowedBandPtr<f32>>),
}

enum ResolvedTarget {
    Integer {
        ptr: *mut i32,
        stride: usize,
        len: usize,
        dst_x0: usize,
        dst_y0: usize,
        src_x0: usize,
        src_y0: usize,
        copy_w: usize,
        copy_h: usize,
    },
    Real {
        ptr: *mut f32,
        stride: usize,
        len: usize,
        dst_x0: usize,
        dst_y0: usize,
        src_x0: usize,
        src_y0: usize,
        copy_w: usize,
        copy_h: usize,
    },
}

struct ZeroRect {
    component: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

fn collect_zero_rects(
    packets: &DecodedTilePackets<'_>,
    active_range: &std::ops::Range<usize>,
    planes: &BlockPlanes,
) -> Vec<ZeroRect> {
    let mut rects = Vec::with_capacity(packets.absent_blocks.len());
    for absent in &packets.absent_blocks {
        if !active_range.contains(&absent.component) {
            continue;
        }
        let slot = absent.component - active_range.start;
        if !planes.has_subband_buffer(slot, absent.x0 as usize, absent.y0 as usize) {
            continue;
        }
        rects.push(ZeroRect {
            component: absent.component,
            x0: absent.x0 as usize,
            y0: absent.y0 as usize,
            x1: absent.x1 as usize,
            y1: absent.y1 as usize,
        });
    }
    rects
}

struct BlockPlanes {
    start_component: usize,
    planes: Vec<PlanePtr>,
    max_abs: Vec<AtomicU32>,
}

// SAFETY: `BlockPlanes` only ever hands out `&mut` to pairwise-disjoint plane
// rectangles (one code block or zero rect each). The raw pointers alias the
// `components` planes, which outlive every parallel task, and no task reads
// another task's region, so sharing the base pointers across threads is sound.
unsafe impl Send for BlockPlanes {}
unsafe impl Sync for BlockPlanes {}

fn make_plane_ptr(component: &mut DecodedTileCoefficients) -> PlanePtr {
    let w = component.width;
    let h = component.height;
    match &mut component.plane {
        CoefficientPlane::Integer(values) => PlanePtr::Integer {
            ptr: values.as_mut_ptr(),
            stride: w,
            len: values.len(),
        },
        CoefficientPlane::SplitInteger(split) => {
            let sn = w.div_ceil(2);
            let sv = h.div_ceil(2);
            PlanePtr::SplitInteger {
                coarse: subband_buf_mut_ptr(&mut split.coarse),
                hl1: subband_buf_mut_ptr(&mut split.hl1),
                lh_hh1: subband_buf_mut_ptr(&mut split.lh_hh1),
                width: w,
                sn,
                dn: w - sn,
                sv,
                dv: h - sv,
            }
        }
        CoefficientPlane::WindowedInteger(win) => PlanePtr::WindowedInteger(
            win.bands
                .iter_mut()
                .map(|b| WindowedBandPtr {
                    x0: b.x0,
                    y0: b.y0,
                    x1: b.x0 + b.width(),
                    y1: b.y0 + b.height(),
                    ptr: subband_buf_mut_ptr(&mut b.buf),
                })
                .collect(),
        ),
        CoefficientPlane::Real(values) => PlanePtr::Real {
            ptr: values.as_mut_ptr(),
            stride: w,
            len: values.len(),
        },
        CoefficientPlane::SplitReal(split) => {
            let sn = w.div_ceil(2);
            let sv = h.div_ceil(2);
            PlanePtr::SplitReal {
                coarse: subband_buf_mut_ptr(&mut split.coarse),
                hl1: subband_buf_mut_ptr(&mut split.hl1),
                lh_hh1: subband_buf_mut_ptr(&mut split.lh_hh1),
                width: w,
                sn,
                dn: w - sn,
                sv,
                dv: h - sv,
            }
        }
        CoefficientPlane::WindowedReal(win) => PlanePtr::WindowedReal(
            win.bands
                .iter_mut()
                .map(|b| WindowedBandPtr {
                    x0: b.x0,
                    y0: b.y0,
                    x1: b.x0 + b.width(),
                    y1: b.y0 + b.height(),
                    ptr: subband_buf_mut_ptr(&mut b.buf),
                })
                .collect(),
        ),
    }
}

fn split_subband_offset_i32(
    coarse: *mut i32,
    hl1: *mut i32,
    lh_hh1: *mut i32,
    width: usize,
    sn: usize,
    dn: usize,
    sv: usize,
    dv: usize,
    x0: usize,
    y0: usize,
) -> (*mut i32, usize, usize, usize, usize) {
    if y0 < sv {
        if x0 < sn {
            (coarse, sn, sn * sv, x0, y0)
        } else {
            (hl1, dn, dn * sv, x0 - sn, y0)
        }
    } else {
        (lh_hh1, width, width * dv, x0, y0 - sv)
    }
}

fn split_subband_offset_f32(
    coarse: *mut f32,
    hl1: *mut f32,
    lh_hh1: *mut f32,
    width: usize,
    sn: usize,
    dn: usize,
    sv: usize,
    dv: usize,
    x0: usize,
    y0: usize,
) -> (*mut f32, usize, usize, usize, usize) {
    if y0 < sv {
        if x0 < sn {
            (coarse, sn, sn * sv, x0, y0)
        } else {
            (hl1, dn, dn * sv, x0 - sn, y0)
        }
    } else {
        (lh_hh1, width, width * dv, x0, y0 - sv)
    }
}

impl BlockPlanes {
    fn new(components: &mut [DecodedTileCoefficients], start_component: usize) -> Self {
        let mut max_abs = Vec::with_capacity(components.len());
        let planes = components
            .iter_mut()
            .map(|component| {
                max_abs.push(AtomicU32::new(0));
                make_plane_ptr(component)
            })
            .collect();
        Self {
            start_component,
            planes,
            max_abs,
        }
    }

    fn store_max_abs(&self, components: &mut [DecodedTileCoefficients], local_max: &[u32; MAX_LOCAL_COMPS]) {
        for (slot, comp) in components.iter_mut().enumerate() {
            let atomic_max = self.max_abs[slot].load(Ordering::Relaxed);
            comp.max_abs = if slot < MAX_LOCAL_COMPS {
                atomic_max.max(local_max[slot])
            } else {
                atomic_max
            };
        }
    }

    fn has_subband_buffer(&self, slot: usize, x0: usize, y0: usize) -> bool {
        let Some(plane) = self.planes.get(slot) else {
            return false;
        };
        match *plane {
            PlanePtr::Integer { ptr, .. } => !ptr.is_null(),
            PlanePtr::Real { ptr, .. } => !ptr.is_null(),
            PlanePtr::SplitInteger {
                coarse,
                hl1,
                lh_hh1,
                width,
                sn,
                dn,
                sv,
                dv,
            } => !split_subband_offset_i32(coarse, hl1, lh_hh1, width, sn, dn, sv, dv, x0, y0)
                .0
                .is_null(),
            PlanePtr::SplitReal {
                coarse,
                hl1,
                lh_hh1,
                width,
                sn,
                dn,
                sv,
                dv,
            } => !split_subband_offset_f32(coarse, hl1, lh_hh1, width, sn, dn, sv, dv, x0, y0)
                .0
                .is_null(),
            PlanePtr::WindowedInteger(_) | PlanePtr::WindowedReal(_) => false,
        }
    }

    fn resolve_rect(
        &self,
        slot: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        band_slot: usize,
    ) -> Result<Option<ResolvedTarget>> {
        let plane = self
            .planes
            .get(slot)
            .ok_or_else(|| invalid("decoded code-block references invalid component"))?;
        Ok(match plane {
            PlanePtr::Integer { ptr, stride, len } => Some(ResolvedTarget::Integer {
                ptr: *ptr,
                stride: *stride,
                len: *len,
                dst_x0: x0,
                dst_y0: y0,
                src_x0: 0,
                src_y0: 0,
                copy_w: w,
                copy_h: h,
            }),
            PlanePtr::SplitInteger {
                coarse,
                hl1,
                lh_hh1,
                width,
                sn,
                dn,
                sv,
                dv,
            } => {
                let (ptr, stride, len, dst_x0, dst_y0) = split_subband_offset_i32(
                    *coarse, *hl1, *lh_hh1, *width, *sn, *dn, *sv, *dv, x0, y0,
                );
                if ptr.is_null() {
                    return Ok(None);
                }
                Some(ResolvedTarget::Integer {
                    ptr,
                    stride,
                    len,
                    dst_x0,
                    dst_y0,
                    src_x0: 0,
                    src_y0: 0,
                    copy_w: w,
                    copy_h: h,
                })
            }
            PlanePtr::WindowedInteger(bands) => {
                let wb = bands
                    .get(band_slot)
                    .ok_or_else(|| invalid("windowed band slot out of bounds"))?;
                if wb.ptr.is_null() {
                    return Ok(None);
                }
                let ix0 = x0.max(wb.x0);
                let iy0 = y0.max(wb.y0);
                let ix1 = (x0 + w).min(wb.x1);
                let iy1 = (y0 + h).min(wb.y1);
                if ix0 >= ix1 || iy0 >= iy1 {
                    return Ok(None);
                }
                let stride = wb.x1 - wb.x0;
                let len = stride * (wb.y1 - wb.y0);
                Some(ResolvedTarget::Integer {
                    ptr: wb.ptr,
                    stride,
                    len,
                    dst_x0: ix0 - wb.x0,
                    dst_y0: iy0 - wb.y0,
                    src_x0: ix0 - x0,
                    src_y0: iy0 - y0,
                    copy_w: ix1 - ix0,
                    copy_h: iy1 - iy0,
                })
            }
            PlanePtr::Real { ptr, stride, len } => Some(ResolvedTarget::Real {
                ptr: *ptr,
                stride: *stride,
                len: *len,
                dst_x0: x0,
                dst_y0: y0,
                src_x0: 0,
                src_y0: 0,
                copy_w: w,
                copy_h: h,
            }),
            PlanePtr::SplitReal {
                coarse,
                hl1,
                lh_hh1,
                width,
                sn,
                dn,
                sv,
                dv,
            } => {
                let (ptr, stride, len, dst_x0, dst_y0) = split_subband_offset_f32(
                    *coarse, *hl1, *lh_hh1, *width, *sn, *dn, *sv, *dv, x0, y0,
                );
                if ptr.is_null() {
                    return Ok(None);
                }
                Some(ResolvedTarget::Real {
                    ptr,
                    stride,
                    len,
                    dst_x0,
                    dst_y0,
                    src_x0: 0,
                    src_y0: 0,
                    copy_w: w,
                    copy_h: h,
                })
            }
            PlanePtr::WindowedReal(bands) => {
                let wb = bands
                    .get(band_slot)
                    .ok_or_else(|| invalid("windowed band slot out of bounds"))?;
                if wb.ptr.is_null() {
                    return Ok(None);
                }
                let ix0 = x0.max(wb.x0);
                let iy0 = y0.max(wb.y0);
                let ix1 = (x0 + w).min(wb.x1);
                let iy1 = (y0 + h).min(wb.y1);
                if ix0 >= ix1 || iy0 >= iy1 {
                    return Ok(None);
                }
                let stride = wb.x1 - wb.x0;
                let len = stride * (wb.y1 - wb.y0);
                Some(ResolvedTarget::Real {
                    ptr: wb.ptr,
                    stride,
                    len,
                    dst_x0: ix0 - wb.x0,
                    dst_y0: iy0 - wb.y0,
                    src_x0: ix0 - x0,
                    src_y0: iy0 - y0,
                    copy_w: ix1 - ix0,
                    copy_h: iy1 - iy0,
                })
            }
        })
    }

    /// # Safety
    /// The caller must guarantee that `rect` is disjoint from every other
    /// rectangle written concurrently.
    unsafe fn zero_rect(&self, rect: &ZeroRect) -> Result<()> {
        let w = rect.x1.saturating_sub(rect.x0);
        let h = rect.y1.saturating_sub(rect.y0);
        if w == 0 || h == 0 {
            return Ok(());
        }
        let slot = rect
            .component
            .checked_sub(self.start_component)
            .ok_or_else(|| invalid("zero rect references inactive component"))?;
        let Some(target) = self.resolve_rect(slot, rect.x0, rect.y0, w, h, 0)? else {
            return Ok(());
        };
        match target {
            ResolvedTarget::Integer {
                ptr,
                stride,
                len,
                dst_x0,
                dst_y0,
                copy_w,
                copy_h,
                ..
            } => {
                validate_target_bounds(dst_x0, dst_y0, copy_w, copy_h, stride, len)?;
                for y in 0..copy_h {
                    let start = (dst_y0 + y) * stride + dst_x0;
                    // SAFETY: bounds checked above and disjoint from concurrent writers.
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(start), copy_w) };
                    slice.fill(0);
                }
            }
            ResolvedTarget::Real {
                ptr,
                stride,
                len,
                dst_x0,
                dst_y0,
                copy_w,
                copy_h,
                ..
            } => {
                validate_target_bounds(dst_x0, dst_y0, copy_w, copy_h, stride, len)?;
                for y in 0..copy_h {
                    let start = (dst_y0 + y) * stride + dst_x0;
                    // SAFETY: bounds checked above and disjoint from concurrent writers.
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(start), copy_w) };
                    slice.fill(0.0);
                }
            }
        }
        Ok(())
    }

    /// # Safety
    /// The caller must guarantee that the `(component, rectangle)` zeroed here
    /// does not overlap any other rectangle written concurrently.
    unsafe fn zero_block(&self, block_meta: &super::t2::DecodedCodeBlock) -> Result<()> {
        let w = (block_meta.x1 - block_meta.x0) as usize;
        let h = (block_meta.y1 - block_meta.y0) as usize;
        if w == 0 || h == 0 {
            return Ok(());
        }
        let slot = block_meta
            .component
            .checked_sub(self.start_component)
            .ok_or_else(|| invalid("zero block references inactive component"))?;
        let band_slot = crate::dwt::windowed_band_slot(block_meta.resolution, block_meta.band);
        let Some(target) = self.resolve_rect(
            slot,
            block_meta.x0 as usize,
            block_meta.y0 as usize,
            w,
            h,
            band_slot,
        )?
        else {
            return Ok(());
        };
        match target {
            ResolvedTarget::Integer {
                ptr,
                stride,
                len,
                dst_x0,
                dst_y0,
                copy_w,
                copy_h,
                ..
            } => {
                validate_target_bounds(dst_x0, dst_y0, copy_w, copy_h, stride, len)?;
                for y in 0..copy_h {
                    let start = (dst_y0 + y) * stride + dst_x0;
                    // SAFETY: bounds checked above and disjoint from concurrent writers.
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(start), copy_w) };
                    slice.fill(0);
                }
            }
            ResolvedTarget::Real {
                ptr,
                stride,
                len,
                dst_x0,
                dst_y0,
                copy_w,
                copy_h,
                ..
            } => {
                validate_target_bounds(dst_x0, dst_y0, copy_w, copy_h, stride, len)?;
                for y in 0..copy_h {
                    let start = (dst_y0 + y) * stride + dst_x0;
                    // SAFETY: bounds checked above and disjoint from concurrent writers.
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(start), copy_w) };
                    slice.fill(0.0);
                }
            }
        }
        Ok(())
    }

    /// # Safety
    /// The caller must guarantee that the `(component, rectangle)` written here
    /// does not overlap any other rectangle written concurrently.
    unsafe fn write_block(
        &self,
        block_meta: &super::t2::DecodedCodeBlock,
        block: &Tier1Scratch,
        step: Option<f32>,
    ) -> Result<u32> {
        if block.width == 0 || block.height == 0 {
            return Ok(0);
        }
        let slot = block_meta
            .component
            .checked_sub(self.start_component)
            .ok_or_else(|| invalid("decoded code-block references inactive component"))?;
        let band_slot = crate::dwt::windowed_band_slot(block_meta.resolution, block_meta.band);
        let Some(target) = self.resolve_rect(
            slot,
            block_meta.x0 as usize,
            block_meta.y0 as usize,
            block.width,
            block.height,
            band_slot,
        )?
        else {
            return Ok(0);
        };
        let kernel = crate::simd::PRIMITIVES.kernel;
        let use_avx2 = kernel == crate::simd::Kernel::Avx2;
        let use_neon = kernel == crate::simd::Kernel::Neon;
        match target {
            ResolvedTarget::Integer {
                ptr,
                stride,
                len,
                dst_x0,
                dst_y0,
                src_x0,
                src_y0,
                copy_w,
                copy_h,
            } => {
                validate_target_bounds(dst_x0, dst_y0, copy_w, copy_h, stride, len)?;
                let full = src_x0 == 0 && src_y0 == 0 && copy_w == block.width && copy_h == block.height;
                // SAFETY: bounds checked above and code blocks are pairwise disjoint.
                let block_max = unsafe {
                    if full {
                        write_integer_block(ptr, stride, dst_x0, dst_y0, block, use_avx2, use_neon)
                    } else {
                        write_clipped_integer_block(
                            ptr, stride, dst_x0, dst_y0, src_x0, src_y0, copy_w, copy_h, block,
                        )
                    }
                };
                Ok(block_max)
            }
            ResolvedTarget::Real {
                ptr,
                stride,
                len,
                dst_x0,
                dst_y0,
                src_x0,
                src_y0,
                copy_w,
                copy_h,
            } => {
                let step = step
                    .ok_or_else(|| invalid("irreversible plane write missing quantization step"))?;
                validate_target_bounds(dst_x0, dst_y0, copy_w, copy_h, stride, len)?;
                let full = src_x0 == 0 && src_y0 == 0 && copy_w == block.width && copy_h == block.height;
                // SAFETY: bounds checked above and code blocks are pairwise disjoint.
                unsafe {
                    if full {
                        write_real_block(
                            ptr, stride, dst_x0, dst_y0, block, step, use_avx2, use_neon,
                        );
                    } else {
                        write_clipped_real_block(
                            ptr, stride, dst_x0, dst_y0, src_x0, src_y0, copy_w, copy_h, block,
                            step,
                        );
                    }
                }
                Ok(0)
            }
        }
    }
}

fn validate_target_bounds(
    dst_x0: usize,
    dst_y0: usize,
    copy_w: usize,
    copy_h: usize,
    stride: usize,
    len: usize,
) -> Result<()> {
    if copy_w == 0 || copy_h == 0 {
        return Ok(());
    }
    if dst_x0
        .checked_add(copy_w)
        .is_none_or(|end_x| end_x > stride)
    {
        return Err(invalid("decoded block extends past subband width"));
    }
    let last_row_end = (dst_y0 + copy_h - 1)
        .checked_mul(stride)
        .and_then(|row| row.checked_add(dst_x0))
        .and_then(|start| start.checked_add(copy_w))
        .ok_or_else(|| invalid("block copy offset overflow"))?;
    if last_row_end > len {
        return Err(invalid("decoded block extends past subband"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn write_clipped_integer_block(
    ptr: *mut i32,
    stride: usize,
    dst_x0: usize,
    dst_y0: usize,
    src_x0: usize,
    src_y0: usize,
    copy_w: usize,
    copy_h: usize,
    block: &Tier1Scratch,
) -> u32 {
    let mut max_abs = 0u32;
    for y in 0..copy_h {
        let dst = (dst_y0 + y) * stride + dst_x0;
        let (columns, ci) = block.row(src_y0 + y);
        // SAFETY: caller verified bounds and disjointness.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(dst), copy_w) };
        for (out, column) in dst_slice.iter_mut().zip(&columns[src_x0..src_x0 + copy_w]) {
            let v = column[ci];
            *out = v;
            let u = v.unsigned_abs();
            if u > max_abs {
                max_abs = u;
            }
        }
    }
    max_abs
}

#[allow(clippy::too_many_arguments)]
unsafe fn write_clipped_real_block(
    ptr: *mut f32,
    stride: usize,
    dst_x0: usize,
    dst_y0: usize,
    src_x0: usize,
    src_y0: usize,
    copy_w: usize,
    copy_h: usize,
    block: &Tier1Scratch,
    step: f32,
) {
    for y in 0..copy_h {
        let dst = (dst_y0 + y) * stride + dst_x0;
        let (columns, ci) = block.row(src_y0 + y);
        // SAFETY: caller verified bounds and disjointness.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(dst), copy_w) };
        for (out, column) in dst_slice.iter_mut().zip(&columns[src_x0..src_x0 + copy_w]) {
            *out = crate::simd::scalar::dequantize_i32_to_f32(column[ci], step);
        }
    }
}

/// Write a decoded reversible code-block from stripe-column scratch to row-major
/// destination and return `max(|v|)` across all samples written.
///
/// # Safety
/// `ptr` must be valid for writes over `(y0..y0 + block.height)` at row `stride`
/// starting at `x0` for `block.width` elements, disjoint from concurrent writers.
unsafe fn write_integer_block(
    ptr: *mut i32,
    stride: usize,
    x0: usize,
    y0: usize,
    block: &Tier1Scratch,
    use_avx2: bool,
    use_neon: bool,
) -> u32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        // SAFETY: `use_avx2` is true only when `PRIMITIVES.kernel == Kernel::Avx2`.
        return unsafe { block_out_avx2::write_integer_block(ptr, stride, x0, y0, block) };
    }
    #[cfg(target_arch = "aarch64")]
    if use_neon {
        // SAFETY: `use_neon` is true only on aarch64 with `Kernel::Neon`.
        return unsafe { crate::simd::neon::write_integer_block(ptr, stride, x0, y0, block) };
    }
    let _ = (use_avx2, use_neon);
    let mut max_abs = 0u32;
    for y in 0..block.height {
        let dst = (y0 + y) * stride + x0;
        let (columns, ci) = block.row(y);
        // SAFETY: caller verified bounds and disjointness.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(dst), block.width) };
        for (out, column) in dst_slice.iter_mut().zip(columns) {
            let v = column[ci];
            *out = v;
            let u = v.unsigned_abs();
            if u > max_abs {
                max_abs = u;
            }
        }
    }
    max_abs
}

/// Dequantize and write an irreversible code-block from stripe-column scratch.
///
/// # Safety
/// Same bounds and disjointness requirements as [`write_integer_block`].
unsafe fn write_real_block(
    ptr: *mut f32,
    stride: usize,
    x0: usize,
    y0: usize,
    block: &Tier1Scratch,
    step: f32,
    use_avx2: bool,
    use_neon: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        // SAFETY: `use_avx2` is true only when `PRIMITIVES.kernel == Kernel::Avx2`.
        unsafe { block_out_avx2::write_real_block(ptr, stride, x0, y0, block, step) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if use_neon {
        // SAFETY: `use_neon` is true only on aarch64 with `Kernel::Neon`.
        unsafe { crate::simd::neon::write_real_block(ptr, stride, x0, y0, block, step) };
        return;
    }
    let _ = (use_avx2, use_neon);
    for y in 0..block.height {
        let dst = (y0 + y) * stride + x0;
        let (columns, ci) = block.row(y);
        // SAFETY: caller verified bounds and disjointness.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(dst), block.width) };
        for (out, column) in dst_slice.iter_mut().zip(columns) {
            *out = crate::simd::scalar::dequantize_i32_to_f32(column[ci], step);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod block_out_avx2 {
    use super::Tier1Scratch;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// Load 8 `[i32; 4]` stripe columns starting at `cols_ptr` and transpose
    /// them into four 8-wide row vectors `(r0, r1, r2, r3)`.
    ///
    /// # Safety
    /// `cols_ptr` must point to at least 8 `[i32; 4]` columns (32 `i32`s), and
    /// AVX2 must be enabled.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_8x4(cols_ptr: *const [i32; 4]) -> (__m256i, __m256i, __m256i, __m256i) {
        // SAFETY: caller guarantees 8 `[i32; 4]` columns are readable.
        unsafe {
            let load_pair = |k: usize| {
                let lo = _mm_loadu_si128(cols_ptr.add(k).cast());
                let hi = _mm_loadu_si128(cols_ptr.add(k + 4).cast());
                _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1)
            };
            let a0 = load_pair(0);
            let a1 = load_pair(1);
            let a2 = load_pair(2);
            let a3 = load_pair(3);
            let t0 = _mm256_unpacklo_epi32(a0, a1);
            let t1 = _mm256_unpacklo_epi32(a2, a3);
            let t2 = _mm256_unpackhi_epi32(a0, a1);
            let t3 = _mm256_unpackhi_epi32(a2, a3);
            (
                _mm256_unpacklo_epi64(t0, t1),
                _mm256_unpackhi_epi64(t0, t1),
                _mm256_unpacklo_epi64(t2, t3),
                _mm256_unpackhi_epi64(t2, t3),
            )
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_integer_block(
        ptr: *mut i32,
        stride: usize,
        x0: usize,
        y0: usize,
        block: &Tier1Scratch,
    ) -> u32 {
        let bw = block.width;
        let bh = block.height;
        let full_stripes = bh / 4;
        let mut max_vec = _mm256_setzero_si256();
        let mut scalar_max = 0u32;

        for s in 0..full_stripes {
            let (columns, _) = block.row(4 * s);
            let row0 = (y0 + 4 * s) * stride + x0;
            let mut x = 0usize;
            while x + 8 <= bw {
                // SAFETY: `x + 8 <= bw` and all 4 rows in `4*s .. 4*s + 4` are in bounds.
                unsafe {
                    let (r0, r1, r2, r3) = transpose_8x4(columns.as_ptr().add(x));
                    max_vec = _mm256_max_epu32(max_vec, _mm256_abs_epi32(r0));
                    max_vec = _mm256_max_epu32(max_vec, _mm256_abs_epi32(r1));
                    max_vec = _mm256_max_epu32(max_vec, _mm256_abs_epi32(r2));
                    max_vec = _mm256_max_epu32(max_vec, _mm256_abs_epi32(r3));
                    _mm256_storeu_si256(ptr.add(row0 + x).cast(), r0);
                    _mm256_storeu_si256(ptr.add(row0 + stride + x).cast(), r1);
                    _mm256_storeu_si256(ptr.add(row0 + 2 * stride + x).cast(), r2);
                    _mm256_storeu_si256(ptr.add(row0 + 3 * stride + x).cast(), r3);
                }
                x += 8;
            }
            while x < bw {
                let col = columns[x];
                for (ci, &v) in col.iter().enumerate() {
                    // SAFETY: in bounds.
                    unsafe { *ptr.add(row0 + ci * stride + x) = v };
                    scalar_max = scalar_max.max(v.unsigned_abs());
                }
                x += 1;
            }
        }
        for y in (full_stripes * 4)..bh {
            let dst = (y0 + y) * stride + x0;
            let (columns, ci) = block.row(y);
            for (x, column) in columns.iter().enumerate() {
                let v = column[ci];
                // SAFETY: in bounds.
                unsafe { *ptr.add(dst + x) = v };
                scalar_max = scalar_max.max(v.unsigned_abs());
            }
        }
        let mut lanes = [0u32; 8];
        // SAFETY: `lanes` is 32 bytes.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), max_vec) };
        lanes.into_iter().fold(scalar_max, u32::max)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_real_block(
        ptr: *mut f32,
        stride: usize,
        x0: usize,
        y0: usize,
        block: &Tier1Scratch,
        step: f32,
    ) {
        let bw = block.width;
        let bh = block.height;
        let full_stripes = bh / 4;
        let zero_i32 = _mm256_setzero_si256();
        let half = _mm256_set1_ps(0.5);
        let step_v = _mm256_set1_ps(step);
        let sign_bit = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));

        // Exact IEEE-754 match for `scalar::dequantize_i32_to_f32`:
        // for q == 0 -> +0.0f32; for 0 < |q| <= i32::MAX -> sign * (|q| as f32 + 0.5) * step.
        // Tier-1 guarantees `magnitude_bitplanes <= 31`, so `q != i32::MIN`.
        let dequant = |qv: __m256i| -> __m256 {
            let abs_q = _mm256_abs_epi32(qv);
            let mag = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(abs_q), half), step_v);
            let signed = _mm256_xor_ps(mag, _mm256_and_ps(_mm256_castsi256_ps(qv), sign_bit));
            let is_zero = _mm256_castsi256_ps(_mm256_cmpeq_epi32(qv, zero_i32));
            _mm256_andnot_ps(is_zero, signed)
        };

        for s in 0..full_stripes {
            let (columns, _) = block.row(4 * s);
            let row0 = (y0 + 4 * s) * stride + x0;
            let mut x = 0usize;
            while x + 8 <= bw {
                // SAFETY: `x + 8 <= bw` and all 4 rows in `4*s .. 4*s + 4` are in bounds.
                unsafe {
                    let (r0, r1, r2, r3) = transpose_8x4(columns.as_ptr().add(x));
                    _mm256_storeu_ps(ptr.add(row0 + x), dequant(r0));
                    _mm256_storeu_ps(ptr.add(row0 + stride + x), dequant(r1));
                    _mm256_storeu_ps(ptr.add(row0 + 2 * stride + x), dequant(r2));
                    _mm256_storeu_ps(ptr.add(row0 + 3 * stride + x), dequant(r3));
                }
                x += 8;
            }
            while x < bw {
                let col = columns[x];
                for (ci, &v) in col.iter().enumerate() {
                    // SAFETY: in bounds.
                    unsafe {
                        *ptr.add(row0 + ci * stride + x) =
                            crate::simd::scalar::dequantize_i32_to_f32(v, step);
                    }
                }
                x += 1;
            }
        }
        for y in (full_stripes * 4)..bh {
            let dst = (y0 + y) * stride + x0;
            let (columns, ci) = block.row(y);
            for (x, column) in columns.iter().enumerate() {
                // SAFETY: in bounds.
                unsafe {
                    *ptr.add(dst + x) =
                        crate::simd::scalar::dequantize_i32_to_f32(column[ci], step);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_parallel_codeblock_task(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    block: &super::t2::DecodedCodeBlock,
    style: CodeBlockStyle,
    planes: &BlockPlanes,
    unscrubbed_split: bool,
    start_comp: usize,
    local_max: &mut [u32; MAX_LOCAL_COMPS],
    scratch: &mut Tier1Scratch,
    sink: &mut StatsSink<'_>,
) -> Result<()> {
    let params = block_params(header, block)?;
    let has_nonzero = decode_codeblock_segments_into(
        params.block_width,
        params.block_height,
        block.band,
        params.max_bitplanes,
        block.zero_bitplanes,
        block.passes,
        style,
        packets.block_segments(block),
        scratch,
        sink,
    )?;
    if !has_nonzero {
        if unscrubbed_split {
            // SAFETY: code blocks tile pairwise-disjoint rectangles of each component plane.
            unsafe { planes.zero_block(block)? };
        }
        return Ok(());
    }
    // SAFETY: code blocks tile pairwise-disjoint rectangles of each component plane.
    let bmax = unsafe { planes.write_block(block, scratch, params.step)? };
    if bmax > 0 {
        let slot = block.component - start_comp;
        if slot < MAX_LOCAL_COMPS {
            local_max[slot] = local_max[slot].max(bmax);
        } else {
            planes.max_abs[slot].fetch_max(bmax, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Decode every active code block (and zero any absent gaps in parallel) across
/// the active worker budget, reusing caller-owned [`Tier1Scratch`] instances.
#[allow(clippy::too_many_arguments)]
fn decode_codeblocks_parallel(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    active_range: std::ops::Range<usize>,
    planes: &BlockPlanes,
    zero_rects: &[ZeroRect],
    unscrubbed_split: bool,
    components: &mut [DecodedTileCoefficients],
    worker_scratches: &mut Vec<Tier1Scratch>,
    worker_count: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    let style = header.cod.code_block_style;
    let blocks = &packets.codeblocks;
    let start_comp = active_range.start;

    let mut order: Vec<usize> = (0..blocks.len())
        .filter(|&i| active_range.contains(&blocks[i].component))
        .collect();
    order.sort_unstable_by_key(|&i| {
        let block = &blocks[i];
        let area = u64::from(block.x1.saturating_sub(block.x0))
            * u64::from(block.y1.saturating_sub(block.y0));
        let compressed_bytes: u64 = packets
            .block_segments(block)
            .iter()
            .map(|seg| seg.data.len() as u64)
            .sum();
        core::cmp::Reverse(
            compressed_bytes
                .saturating_mul(16)
                .saturating_add(area.saturating_mul(u64::from(block.passes))),
        )
    });
    let total_tasks = order.len() + zero_rects.len();
    if total_tasks == 0 {
        planes.store_max_abs(components, &[0u32; MAX_LOCAL_COMPS]);
        return Ok(());
    }

    let cursor = CacheAligned(AtomicUsize::new(0));
    let failed = CacheAligned(AtomicBool::new(false));
    let cancelled = CacheAligned(AtomicBool::new(false));

    let task_count = worker_count.min(total_tasks).max(1);
    if worker_scratches.len() < task_count {
        worker_scratches.resize_with(task_count, Tier1Scratch::new);
    }
    let results = worker_scratches[..task_count]
        .par_iter_mut()
        .map(|scratch| -> Result<[u32; MAX_LOCAL_COMPS]> {
            let mut sink = StatsSink::disabled();
            let mut local_max = [0u32; MAX_LOCAL_COMPS];
            loop {
                if failed.0.load(Ordering::Relaxed) {
                    return Ok(local_max);
                }
                let next = cursor.0.fetch_add(1, Ordering::Relaxed);
                if (next & 15) == 0 && cancel.is_some_and(|f| f()) {
                    cancelled.0.store(true, Ordering::Relaxed);
                    failed.0.store(true, Ordering::Relaxed);
                    return Err(Jp2LamError::Cancelled);
                }
                if next >= total_tasks {
                    return Ok(local_max);
                }
                let res = if let Some(&index) = order.get(next) {
                    run_parallel_codeblock_task(
                        header,
                        packets,
                        &blocks[index],
                        style,
                        planes,
                        unscrubbed_split,
                        start_comp,
                        &mut local_max,
                        scratch,
                        &mut sink,
                    )
                } else {
                    let rect = &zero_rects[next - order.len()];
                    // SAFETY: zero rects are disjoint from each other and from coded blocks.
                    unsafe { planes.zero_rect(rect) }
                };
                if let Err(error) = res {
                    failed.0.store(true, Ordering::Relaxed);
                    return Err(error);
                }
            }
        })
        .collect::<Vec<_>>();

    if cancelled.0.load(Ordering::Relaxed) {
        return Err(Jp2LamError::Cancelled);
    }
    let mut combined_max = [0u32; MAX_LOCAL_COMPS];
    for result in results {
        let worker_max = result?;
        for (dst, &src) in combined_max.iter_mut().zip(&worker_max) {
            *dst = (*dst).max(src);
        }
    }
    planes.store_max_abs(components, &combined_max);
    Ok(())
}

struct StripSlicePtr<T> {
    ptr: *mut T,
    len: usize,
    stride: usize,
}

// SAFETY: `StripSlicePtr` points into caller-owned `dst` slice which outlives
// the parallel task loop, and every strip block/rect writes a disjoint rect.
unsafe impl<T> Send for StripSlicePtr<T> {}
unsafe impl<T> Sync for StripSlicePtr<T> {}

fn zero_strip_rect_i32(dst: &mut [i32], stride: usize, rect: (usize, usize, usize, usize)) {
    let (x0, y0, x1, y1) = rect;
    for y in y0..y1 {
        let start = y * stride + x0;
        dst[start..start + (x1 - x0)].fill(0);
    }
}

fn zero_strip_rect_f32(dst: &mut [f32], stride: usize, rect: (usize, usize, usize, usize)) {
    let (x0, y0, x1, y1) = rect;
    for y in y0..y1 {
        let start = y * stride + x0;
        dst[start..start + (x1 - x0)].fill(0.0);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_strip_blocks_i32(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    blocks: &[(super::t2::DecodedCodeBlock, usize, usize)],
    zero_rects: &[(usize, usize, usize, usize)],
    dst: &mut [i32],
    stride: usize,
    max_abs_out: &mut u32,
    scratch: &mut Tier1Scratch,
    worker_scratches: &mut Vec<Tier1Scratch>,
    worker_count: usize,
    stats: &mut StatsSink<'_>,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    for &rect in zero_rects {
        zero_strip_rect_i32(dst, stride, rect);
    }
    let kernel = crate::simd::PRIMITIVES.kernel;
    let use_avx2 = kernel == crate::simd::Kernel::Avx2;
    let use_neon = kernel == crate::simd::Kernel::Neon;
    if stats.is_enabled() || worker_count <= 1 || blocks.len() <= 1 {
        for &(block, lx, ly) in blocks {
            if cancel.is_some_and(|f| f()) {
                return Err(Jp2LamError::Cancelled);
            }
            let params = block_params(header, &block)?;
            let has_nonzero = decode_codeblock_segments_into(
                params.block_width,
                params.block_height,
                block.band,
                params.max_bitplanes,
                block.zero_bitplanes,
                block.passes,
                header.cod.code_block_style,
                packets.block_segments(&block),
                scratch,
                stats,
            )?;
            validate_target_bounds(
                lx,
                ly,
                params.block_width,
                params.block_height,
                stride,
                dst.len(),
            )?;
            if !has_nonzero {
                zero_strip_rect_i32(
                    dst,
                    stride,
                    (lx, ly, lx + params.block_width, ly + params.block_height),
                );
            } else {
                // SAFETY: bounds checked above and strip blocks are pairwise disjoint.
                let bmax = unsafe {
                    write_integer_block(
                        dst.as_mut_ptr(),
                        stride,
                        lx,
                        ly,
                        scratch,
                        use_avx2,
                        use_neon,
                    )
                };
                *max_abs_out = (*max_abs_out).max(bmax);
            }
        }
        return Ok(());
    }
    let slice_ptr = StripSlicePtr {
        ptr: dst.as_mut_ptr(),
        len: dst.len(),
        stride,
    };
    let cursor = CacheAligned(AtomicUsize::new(0));
    let failed = CacheAligned(AtomicBool::new(false));
    let cancelled = CacheAligned(AtomicBool::new(false));
    let task_count = worker_count.min(blocks.len()).max(1);
    if worker_scratches.len() < task_count {
        worker_scratches.resize_with(task_count, Tier1Scratch::new);
    }
    let style = header.cod.code_block_style;
    let results = worker_scratches[..task_count]
        .par_iter_mut()
        .map(|s| -> Result<u32> {
            let mut sink = StatsSink::disabled();
            let mut local_max = 0u32;
            loop {
                if failed.0.load(Ordering::Relaxed) {
                    return Ok(local_max);
                }
                let next = cursor.0.fetch_add(1, Ordering::Relaxed);
                if (next & 7) == 0 && cancel.is_some_and(|f| f()) {
                    cancelled.0.store(true, Ordering::Relaxed);
                    failed.0.store(true, Ordering::Relaxed);
                    return Err(Jp2LamError::Cancelled);
                }
                let Some(&(block, lx, ly)) = blocks.get(next) else {
                    return Ok(local_max);
                };
                let res = strip_worker_i32(
                    header,
                    packets,
                    &block,
                    lx,
                    ly,
                    style,
                    &slice_ptr,
                    use_avx2,
                    use_neon,
                    s,
                    &mut sink,
                );
                match res {
                    Ok(bmax) => local_max = local_max.max(bmax),
                    Err(err) => {
                        failed.0.store(true, Ordering::Relaxed);
                        return Err(err);
                    }
                }
            }
        })
        .collect::<Vec<_>>();
    if cancelled.0.load(Ordering::Relaxed) {
        return Err(Jp2LamError::Cancelled);
    }
    for r in results {
        *max_abs_out = (*max_abs_out).max(r?);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn strip_worker_i32(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    block: &super::t2::DecodedCodeBlock,
    lx: usize,
    ly: usize,
    style: CodeBlockStyle,
    slice_ptr: &StripSlicePtr<i32>,
    use_avx2: bool,
    use_neon: bool,
    scratch: &mut Tier1Scratch,
    sink: &mut StatsSink<'_>,
) -> Result<u32> {
    let params = block_params(header, block)?;
    let has_nonzero = decode_codeblock_segments_into(
        params.block_width,
        params.block_height,
        block.band,
        params.max_bitplanes,
        block.zero_bitplanes,
        block.passes,
        style,
        packets.block_segments(block),
        scratch,
        sink,
    )?;
    validate_target_bounds(
        lx,
        ly,
        params.block_width,
        params.block_height,
        slice_ptr.stride,
        slice_ptr.len,
    )?;
    if !has_nonzero {
        for y in 0..params.block_height {
            let start = (ly + y) * slice_ptr.stride + lx;
            // SAFETY: bounds validated above and strip code-blocks are disjoint.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(slice_ptr.ptr.add(start), params.block_width) };
            slice.fill(0);
        }
        return Ok(0);
    }
    // SAFETY: bounds validated above and strip code-blocks are disjoint.
    let bmax = unsafe {
        write_integer_block(
            slice_ptr.ptr,
            slice_ptr.stride,
            lx,
            ly,
            scratch,
            use_avx2,
            use_neon,
        )
    };
    Ok(bmax)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_strip_blocks_f32(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    blocks: &[(super::t2::DecodedCodeBlock, usize, usize)],
    zero_rects: &[(usize, usize, usize, usize)],
    dst: &mut [f32],
    stride: usize,
    scratch: &mut Tier1Scratch,
    worker_scratches: &mut Vec<Tier1Scratch>,
    worker_count: usize,
    stats: &mut StatsSink<'_>,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    for &rect in zero_rects {
        zero_strip_rect_f32(dst, stride, rect);
    }
    let kernel = crate::simd::PRIMITIVES.kernel;
    let use_avx2 = kernel == crate::simd::Kernel::Avx2;
    let use_neon = kernel == crate::simd::Kernel::Neon;
    if stats.is_enabled() || worker_count <= 1 || blocks.len() <= 1 {
        for &(block, lx, ly) in blocks {
            if cancel.is_some_and(|f| f()) {
                return Err(Jp2LamError::Cancelled);
            }
            let params = block_params(header, &block)?;
            let step = params
                .step
                .ok_or_else(|| invalid("irreversible strip decode missing quantization step"))?;
            let has_nonzero = decode_codeblock_segments_into(
                params.block_width,
                params.block_height,
                block.band,
                params.max_bitplanes,
                block.zero_bitplanes,
                block.passes,
                header.cod.code_block_style,
                packets.block_segments(&block),
                scratch,
                stats,
            )?;
            validate_target_bounds(
                lx,
                ly,
                params.block_width,
                params.block_height,
                stride,
                dst.len(),
            )?;
            if !has_nonzero {
                zero_strip_rect_f32(
                    dst,
                    stride,
                    (lx, ly, lx + params.block_width, ly + params.block_height),
                );
            } else {
                // SAFETY: bounds checked above and strip blocks are pairwise disjoint.
                unsafe {
                    write_real_block(
                        dst.as_mut_ptr(),
                        stride,
                        lx,
                        ly,
                        scratch,
                        step,
                        use_avx2,
                        use_neon,
                    );
                }
            }
        }
        return Ok(());
    }
    let slice_ptr = StripSlicePtr {
        ptr: dst.as_mut_ptr(),
        len: dst.len(),
        stride,
    };
    let cursor = CacheAligned(AtomicUsize::new(0));
    let failed = CacheAligned(AtomicBool::new(false));
    let cancelled = CacheAligned(AtomicBool::new(false));
    let task_count = worker_count.min(blocks.len()).max(1);
    if worker_scratches.len() < task_count {
        worker_scratches.resize_with(task_count, Tier1Scratch::new);
    }
    let style = header.cod.code_block_style;
    let results = worker_scratches[..task_count]
        .par_iter_mut()
        .map(|s| -> Result<()> {
            let mut sink = StatsSink::disabled();
            loop {
                if failed.0.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let next = cursor.0.fetch_add(1, Ordering::Relaxed);
                if (next & 7) == 0 && cancel.is_some_and(|f| f()) {
                    cancelled.0.store(true, Ordering::Relaxed);
                    failed.0.store(true, Ordering::Relaxed);
                    return Err(Jp2LamError::Cancelled);
                }
                let Some(&(block, lx, ly)) = blocks.get(next) else {
                    return Ok(());
                };
                let res = strip_worker_f32(
                    header,
                    packets,
                    &block,
                    lx,
                    ly,
                    style,
                    &slice_ptr,
                    use_avx2,
                    use_neon,
                    s,
                    &mut sink,
                );
                if let Err(err) = res {
                    failed.0.store(true, Ordering::Relaxed);
                    return Err(err);
                }
            }
        })
        .collect::<Vec<_>>();
    if cancelled.0.load(Ordering::Relaxed) {
        return Err(Jp2LamError::Cancelled);
    }
    for r in results {
        r?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn strip_worker_f32(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
    block: &super::t2::DecodedCodeBlock,
    lx: usize,
    ly: usize,
    style: CodeBlockStyle,
    slice_ptr: &StripSlicePtr<f32>,
    use_avx2: bool,
    use_neon: bool,
    scratch: &mut Tier1Scratch,
    sink: &mut StatsSink<'_>,
) -> Result<()> {
    let params = block_params(header, block)?;
    let step = params
        .step
        .ok_or_else(|| invalid("irreversible strip decode missing quantization step"))?;
    let has_nonzero = decode_codeblock_segments_into(
        params.block_width,
        params.block_height,
        block.band,
        params.max_bitplanes,
        block.zero_bitplanes,
        block.passes,
        style,
        packets.block_segments(block),
        scratch,
        sink,
    )?;
    validate_target_bounds(
        lx,
        ly,
        params.block_width,
        params.block_height,
        slice_ptr.stride,
        slice_ptr.len,
    )?;
    if !has_nonzero {
        for y in 0..params.block_height {
            let start = (ly + y) * slice_ptr.stride + lx;
            // SAFETY: bounds validated above and strip code-blocks are disjoint.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(slice_ptr.ptr.add(start), params.block_width) };
            slice.fill(0.0);
        }
        return Ok(());
    }
    // SAFETY: bounds validated above and strip code-blocks are disjoint.
    unsafe {
        write_real_block(
            slice_ptr.ptr,
            slice_ptr.stride,
            lx,
            ly,
            scratch,
            step,
            use_avx2,
            use_neon,
        );
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn decode_tile_coefficients(
    header: &CodestreamHeader,
    packets: &DecodedTilePackets<'_>,
) -> Result<DecodedTileCoefficients> {
    let mut components = decode_tile_components(header, packets)?;
    if components.len() != 1 {
        return Err(invalid(
            "single-component decode requested for multi-component tile",
        ));
    }
    Ok(components.remove(0))
}

/// Consume the segmentation symbol that closes a cleanup pass: four symbols
/// coded with the UNIFORM context spelling `0b1010` (ISO/IEC 15444-1 D.5).
/// A different value means the codeword has desynchronized - unless this is
/// the last pass the stream carries for the block: a rate-truncated codeword
/// ends mid-pass, its final symbols are the decoder's 0xff fill, and the
/// marker after them is the first thing to go. That tail is the truncation
/// the encoder chose, not an error, so only an earlier mismatch is one.
pub(super) fn read_segmentation_symbol(decoder: &mut MqDecoder<'_>, last_pass: bool) -> Result<()> {
    let mut value = 0u8;
    for _ in 0..4 {
        value = (value << 1) | decoder.decode_with_ctx(T1_CTXNO_UNI);
    }
    if value != 0xA && !last_pass {
        return Err(invalid(format!(
            "segmentation symbol mismatch: expected 0xA, found {value:#x}"
        )));
    }
    Ok(())
}

/// Decode a payload prefix of `pass_count` coding passes into `scratch`.
///
/// Used by the perceptual candidate reconstructor so a stored Tier-1
/// truncation can be inverted without serializing a codestream.
pub(crate) fn decode_pass_prefix(
    width: usize,
    height: usize,
    band: BandOrientation,
    max_bitplanes: u8,
    zero_bitplanes: u32,
    pass_count: u32,
    data: &[u8],
    scratch: &mut Tier1Scratch,
) -> Result<()> {
    let segment = DecodedCodewordSegment {
        passes: pass_count,
        data: std::borrow::Cow::Borrowed(data),
    };
    let mut stats = StatsSink::disabled();
    if !decode_codeblock_segments_into(
        width,
        height,
        band,
        max_bitplanes,
        zero_bitplanes,
        pass_count,
        CodeBlockStyle::default(),
        std::slice::from_ref(&segment),
        scratch,
        &mut stats,
    )? {
        scratch.reset(width, height)?;
    }
    Ok(())
}

/// Decode one code-block's coding passes.
///
/// `segmentation_symbols` mirrors the COD code-block style bit (ISO/IEC
/// 15444-1 D.5): when set, each cleanup pass is followed by the four-symbol
/// `0xA` marker coded with the UNIFORM context, which must be consumed to
/// keep the MQ decoder aligned.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_codeblock(
    width: usize,
    height: usize,
    band: BandOrientation,
    max_bitplanes: u8,
    zero_bitplanes: u32,
    pass_count: u32,
    segmentation_symbols: bool,
    data: &[u8],
) -> Result<DecodedCodeBlockCoefficients> {
    let segment = DecodedCodewordSegment {
        passes: pass_count,
        data: std::borrow::Cow::Borrowed(data),
    };
    decode_codeblock_segments(
        width,
        height,
        band,
        max_bitplanes,
        zero_bitplanes,
        pass_count,
        CodeBlockStyle {
            segmentation_symbols,
            ..CodeBlockStyle::default()
        },
        std::slice::from_ref(&segment),
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_codeblock_segments(
    width: usize,
    height: usize,
    band: BandOrientation,
    max_bitplanes: u8,
    zero_bitplanes: u32,
    pass_count: u32,
    style: CodeBlockStyle,
    segments: &[DecodedCodewordSegment<'_>],
) -> Result<DecodedCodeBlockCoefficients> {
    let mut scratch = Tier1Scratch::new();
    let mut stats = StatsSink::disabled();
    if !decode_codeblock_segments_into(
        width,
        height,
        band,
        max_bitplanes,
        zero_bitplanes,
        pass_count,
        style,
        segments,
        &mut scratch,
        &mut stats,
    )? {
        scratch.reset(width, height)?;
    }
    Ok(DecodedCodeBlockCoefficients {
        width,
        height,
        coefficients: scratch.coefficients().to_vec(),
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_codeblock_segments_into(
    width: usize,
    height: usize,
    band: BandOrientation,
    max_bitplanes: u8,
    zero_bitplanes: u32,
    pass_count: u32,
    style: CodeBlockStyle,
    segments: &[DecodedCodewordSegment<'_>],
    scratch: &mut Tier1Scratch,
    stats: &mut StatsSink<'_>,
) -> Result<bool> {
    if pass_count == 0 {
        return Ok(false);
    }
    let segment_passes = segments.iter().try_fold(0u32, |total, segment| {
        total
            .checked_add(segment.passes)
            .ok_or_else(|| invalid("codeword-segment pass count overflow"))
    })?;
    if segment_passes != pass_count {
        return Err(invalid(format!(
            "codeword segments carry {segment_passes} passes, expected {pass_count}"
        )));
    }

    let zero_bitplanes = u8::try_from(zero_bitplanes)
        .map_err(|_| invalid("zero-bitplane count exceeds supported range"))?;
    let magnitude_bitplanes = max_bitplanes
        .checked_sub(zero_bitplanes)
        .ok_or_else(|| invalid("zero-bitplane count exceeds subband bit-plane count"))?;
    // A block may be signalled with more coding passes than its bit-planes
    // can hold (or with passes and no bit-planes at all): some encoders
    // include every block of an empty region with a zero-length pass in each
    // layer. There is nothing those passes could code, so decoding stops at
    // the last bit-plane, as OpenJPEG's does, instead of rejecting the image.
    if magnitude_bitplanes == 0 {
        return Ok(false);
    }
    // Coefficients are represented as signed i32 magnitudes throughout this
    // decoder. A 32nd magnitude bit would make `1i32 << bitplane` negative,
    // and any still-higher bit would overflow the shift entirely. Reject such
    // signaling before entering the coding passes instead of panicking or
    // silently wrapping on malformed QCD/QCC metadata.
    if magnitude_bitplanes > 31 {
        return Err(invalid(format!(
            "code-block magnitude bit-plane count {magnitude_bitplanes} exceeds the i32 decoder limit of 31"
        )));
    }
    scratch.reset(width, height)?;
    let max_passes = 1u32 + 3u32 * u32::from(magnitude_bitplanes.saturating_sub(1));

    let block = CodeBlockPasses {
        width,
        height,
        band,
        style,
        top: magnitude_bitplanes - 1,
        pass_limit: pass_count.min(max_passes),
        pass_count,
    };
    let mut pass_index = 0u32;
    let mut contexts = None;

    for segment in segments {
        if segment.passes == 0 {
            return Err(invalid("codeword segment carries zero coding passes"));
        }
        // D.6: a raw segment holds significance and refinement passes of the
        // fifth and later significant bit-planes; MQ contexts are untouched.
        if style.pass_is_raw(pass_index) {
            if !block.decode_raw_segment(segment, &mut pass_index, scratch, stats)? {
                return Ok(true);
            }
            continue;
        }
        let mut decoder = match contexts {
            Some(saved) if !style.reset_contexts => {
                MqDecoder::new_with_contexts(&segment.data, saved)
            }
            _ => MqDecoder::new(&segment.data),
        };

        for _ in 0..segment.passes {
            if pass_index == block.pass_limit {
                return Ok(true);
            }
            let (pass_kind, bitplane) = pass_kind_and_bitplane(pass_index, block.top)?;
            if style.pass_is_raw(pass_index) {
                return Err(invalid("bypass-coded pass inside an MQ codeword segment"));
            }
            let pass_start = stats.start();
            block.decode_mq_pass(&mut decoder, pass_kind, bitplane, pass_index, scratch)?;
            record_pass_time(stats, pass_start, pass_kind);
            pass_index += 1;
            if style.reset_contexts {
                decoder.reset_contexts();
            }
        }
        contexts = Some(decoder.contexts());
    }
    Ok(true)
}

/// The parameters every coding pass of one code-block shares.
#[derive(Clone, Copy)]
struct CodeBlockPasses {
    width: usize,
    height: usize,
    band: BandOrientation,
    style: CodeBlockStyle,
    /// Bit-plane of the first (cleanup) pass.
    top: u8,
    /// Passes decoded before stopping: the signalled count, capped at what
    /// the block's bit-planes can hold.
    pass_limit: u32,
    /// Passes signalled for the block.
    pass_count: u32,
}

impl CodeBlockPasses {
    /// Decodes the passes of one raw (bypass) codeword segment (D.6),
    /// advancing `pass_index`. Returns `false` once the pass limit is reached.
    #[inline]
    fn decode_raw_segment(
        &self,
        segment: &DecodedCodewordSegment<'_>,
        pass_index: &mut u32,
        scratch: &mut Tier1Scratch,
        stats: &mut StatsSink<'_>,
    ) -> Result<bool> {
        let mut raw = RawDecoder::new(&segment.data);
        for _ in 0..segment.passes {
            if *pass_index == self.pass_limit {
                return Ok(false);
            }
            let (pass_kind, bitplane) = pass_kind_and_bitplane(*pass_index, self.top)?;
            let pass_start = stats.start();
            match pass_kind {
                PassKind::Significance => sigpass_decode_raw(
                    &mut raw,
                    bitplane,
                    &mut scratch.flags,
                    &mut scratch.coefficients,
                    self.width,
                    self.height,
                    self.style.vertical_causal,
                ),
                PassKind::Refinement => refpass_decode_raw(
                    &mut raw,
                    bitplane,
                    &mut scratch.flags,
                    &mut scratch.coefficients,
                    self.width,
                    self.height,
                ),
                PassKind::Cleanup => {
                    return Err(invalid("cleanup pass inside a raw bypass codeword segment"));
                }
            }
            record_pass_time(stats, pass_start, pass_kind);
            *pass_index += 1;
        }
        Ok(true)
    }

    /// Decodes one MQ-coded pass, with the segmentation symbol that follows
    /// a cleanup pass when the style signals it.
    #[inline]
    fn decode_mq_pass(
        &self,
        decoder: &mut MqDecoder<'_>,
        pass_kind: PassKind,
        bitplane: u8,
        pass_index: u32,
        scratch: &mut Tier1Scratch,
    ) -> Result<()> {
        match pass_kind {
            PassKind::Significance => sigpass_decode(
                decoder,
                self.band,
                bitplane,
                &mut scratch.flags,
                &mut scratch.coefficients,
                self.width,
                self.height,
                self.style.vertical_causal,
            ),
            PassKind::Refinement => refpass_decode(
                decoder,
                bitplane,
                &mut scratch.flags,
                &mut scratch.coefficients,
                self.width,
                self.height,
            ),
            PassKind::Cleanup => {
                cleanup_decode(
                    decoder,
                    self.band,
                    bitplane,
                    &mut scratch.flags,
                    &mut scratch.coefficients,
                    self.width,
                    self.height,
                    self.style.vertical_causal,
                );
                if self.style.segmentation_symbols {
                    read_segmentation_symbol(decoder, pass_index + 1 == self.pass_count)?;
                }
                debug_assert!(
                    !scratch.flags.has_visited(),
                    "cleanup pass must clear every visited flag"
                );
            }
        }
        Ok(())
    }
}

/// Adds one coding pass's elapsed time to its kind's Tier-1 counter.
#[inline]
pub(super) fn record_pass_time(
    stats: &mut StatsSink<'_>,
    pass_start: Option<std::time::Instant>,
    pass_kind: PassKind,
) {
    stats.finish(pass_start, |stats, elapsed| match pass_kind {
        PassKind::Significance => {
            stats.tier1_significance_ns = stats.tier1_significance_ns.saturating_add(elapsed);
        }
        PassKind::Refinement => {
            stats.tier1_refinement_ns = stats.tier1_refinement_ns.saturating_add(elapsed);
        }
        PassKind::Cleanup => {
            stats.tier1_cleanup_ns = stats.tier1_cleanup_ns.saturating_add(elapsed);
        }
    });
}

#[derive(Debug, Clone, Copy)]
pub(super) enum PassKind {
    Significance,
    Refinement,
    Cleanup,
}

pub(super) fn pass_kind_and_bitplane(pass_index: u32, top: u8) -> Result<(PassKind, u8)> {
    if pass_index == 0 {
        return Ok((PassKind::Cleanup, top));
    }
    let after_top = pass_index - 1;
    let plane_offset = after_top / 3 + 1;
    let bitplane = u32::from(top)
        .checked_sub(plane_offset)
        .and_then(|value| u8::try_from(value).ok())
        .ok_or_else(|| invalid("coding-pass index exceeds magnitude bit-planes"))?;
    let kind = match after_top % 3 {
        0 => PassKind::Significance,
        1 => PassKind::Refinement,
        _ => PassKind::Cleanup,
    };
    Ok((kind, bitplane))
}

/// The per-pass kernels below walk a code block stripe by stripe (four rows)
/// and column by column, holding the column's packed flag word in a register
/// and writing it back once.
///
/// Every sample is coded in exactly one of a bit-plane's three passes, so a
/// pass that asked each sample in turn whether it belongs to it would spend
/// most of its time on samples it then skips. Instead each kernel derives,
/// from the column's flag word, the set of samples it has to code — one bit
/// per sample at bit `3 * ci`, the same spacing the flag word uses — and
/// visits only those. A column with nothing to code costs one test.
///
/// Decoded values are stored signed: a newly significant sample at bit-plane
/// `b` becomes `±(2^b | 2^(b-1))` (the midpoint of its uncertainty interval)
/// and refinement moves it by `±2^(b-1)`, so the final magnitude is the same
/// as accumulating an unsigned magnitude and applying the sign at the end.
///
/// One bit per sample of a full stripe column, at bit `3 * ci`.
const COLUMN_SAMPLES: u32 = 0o1111;

/// One four-row stripe of a code block: the three flag rows a column walk
/// touches (the stripe above, the stripe itself, the stripe below), each
/// exactly `width + 2` words, and the stripe's samples, one `[i32; 4]` per
/// column, exactly `width` of them. With the lengths visible to the
/// compiler, indexing column `x < width` and its neighbours needs no bounds
/// checks.
struct Stripe<'a> {
    north: &'a mut [u32],
    mid: &'a mut [u32],
    south: &'a mut [u32],
    columns: &'a mut [[i32; 4]],
    /// [`COLUMN_SAMPLES`] restricted to the rows this stripe has: the last
    /// stripe of a block whose height is not a multiple of four is short.
    rows: u32,
}

impl<'a> Stripe<'a> {
    #[inline(always)]
    fn new(
        flags: &'a mut StripeFlags,
        data: &'a mut [i32],
        stripe: usize,
        width: usize,
        height: usize,
    ) -> Self {
        let stride = width + 2;
        debug_assert_eq!(stride, flags.stride());
        let words = flags.words_mut();
        let (_, rest) = words.split_at_mut(stripe * stride);
        let (north, rest) = rest.split_at_mut(stride);
        let (mid, rest) = rest.split_at_mut(stride);
        let south = &mut rest[..stride];
        let (columns, _) = data[4 * stripe * width..].as_chunks_mut::<4>();
        let rows = (height - 4 * stripe).min(4) as u32;
        Self {
            north,
            mid,
            south,
            columns: &mut columns[..width],
            rows: COLUMN_SAMPLES >> (3 * (4 - rows)),
        }
    }

    /// The sample of column `x` whose bit in a sample set is `shift` (`0, 3, 6, 9`).
    #[inline(always)]
    fn sample(&mut self, x: usize, shift: u32) -> &mut i32 {
        debug_assert!(matches!(shift, 0 | 3 | 6 | 9));
        &mut self.columns[x][((shift + 3) >> 2) as usize & 3]
    }
}

/// The samples of a column the significance propagation pass codes: not yet
/// significant, not already coded in this pass, and with at least one
/// significant neighbour (D.3.1).
#[inline(always)]
fn significance_candidates(word: u32) -> u32 {
    // Bit `3 j` of `any_in_row` says row `j` of the 3 × 6 neighbourhood has
    // a significant sample, and of `beside` that its west or east one is.
    // Sample `ci` sits in row `ci + 1`: its neighbours are all of rows `ci`
    // and `ci + 2` and the two beside it.
    let any_in_row = word | (word >> 1) | (word >> 2);
    let beside = word | (word >> 2);
    let has_neighbour = any_in_row | (any_in_row >> 6) | (beside >> 3);
    has_neighbour & !(word >> 4) & !(word >> 21) & COLUMN_SAMPLES
}

/// Sign-coding LUT index (Table D.3 contribution bits) for the sample at
/// `shift` from its column word and the west and east column words.
#[inline(always)]
fn sign_lut_index_const<const ROW: usize>(word: u32, west: u32, east: u32) -> usize {
    let shift = (ROW as u32) * 3;
    let mut lu = (word >> shift) & (T1_SIGMA_N | T1_SIGMA_W | T1_SIGMA_E | T1_SIGMA_S);
    lu |= (west >> (T1_CHI_1_I + shift)) & T1_LUT_SGN_W;
    lu |= (east >> (T1_CHI_1_I - 2 + shift)) & T1_LUT_SGN_E;
    // The sign above sample 0 is the stripe above's; above the others it is
    // the previous sample's.
    let north = if ROW == 0 {
        T1_CHI_0_I - 4
    } else {
        T1_CHI_1_I - 7 + shift
    };
    lu |= (word >> north) & T1_LUT_SGN_N;
    lu |= (word >> (T1_CHI_2_I - 6 + shift)) & T1_LUT_SGN_S;
    (lu & 0xff) as usize
}

/// Sign-coding LUT index for dynamic `shift` (used by short trailing stripes).
#[inline(always)]
fn sign_lut_index(word: u32, west: u32, east: u32, shift: u32) -> usize {
    let mut lu = (word >> shift) & (T1_SIGMA_N | T1_SIGMA_W | T1_SIGMA_E | T1_SIGMA_S);
    lu |= (west >> (T1_CHI_1_I + shift)) & T1_LUT_SGN_W;
    lu |= (east >> (T1_CHI_1_I - 2 + shift)) & T1_LUT_SGN_E;
    let north = if shift == 0 {
        T1_CHI_0_I - 4
    } else {
        T1_CHI_1_I - 7 + shift
    };
    lu |= (word >> north) & T1_LUT_SGN_N;
    lu |= (word >> (T1_CHI_2_I - 6 + shift)) & T1_LUT_SGN_S;
    (lu & 0xff) as usize
}

/// Record that the sample at `ROW` of column `x` became significant with
/// sign `sign` (1 = negative). In vertically causal mode the stripe above
/// never learns about row 0 (Annex D.7).
#[inline(always)]
fn mark_significant_const<const VC: bool, const ROW: usize>(
    s: &mut Stripe<'_>,
    x: usize,
    word: &mut u32,
    sign: u32,
) {
    let shift = (ROW as u32) * 3;
    s.mid[x] |= T1_SIGMA_E << shift;
    *word |= ((sign << T1_CHI_1_I) | T1_SIGMA_THIS) << shift;
    s.mid[x + 2] |= T1_SIGMA_W << shift;
    if ROW == 0 && !VC {
        s.north[x + 1] |= (sign << T1_CHI_5_I) | T1_SIGMA_16;
        s.north[x] |= T1_SIGMA_17;
        s.north[x + 2] |= T1_SIGMA_15;
    }
    if ROW == 3 {
        s.south[x + 1] |= (sign << T1_CHI_0_I) | T1_SIGMA_N;
        s.south[x] |= T1_SIGMA_NE;
        s.south[x + 2] |= T1_SIGMA_NW;
    }
}

/// Record significance for dynamic `shift` (used by short trailing stripes and raw pass).
#[inline(always)]
fn mark_significant(
    s: &mut Stripe<'_>,
    x: usize,
    word: &mut u32,
    shift: u32,
    sign: u32,
    vertical_causal: bool,
) {
    s.mid[x] |= T1_SIGMA_E << shift;
    *word |= ((sign << T1_CHI_1_I) | T1_SIGMA_THIS) << shift;
    s.mid[x + 2] |= T1_SIGMA_W << shift;
    if shift == 0 && !vertical_causal {
        s.north[x + 1] |= (sign << T1_CHI_5_I) | T1_SIGMA_16;
        s.north[x] |= T1_SIGMA_17;
        s.north[x + 2] |= T1_SIGMA_15;
    }
    if shift == 9 {
        s.south[x + 1] |= (sign << T1_CHI_0_I) | T1_SIGMA_N;
        s.south[x] |= T1_SIGMA_NE;
        s.south[x + 2] |= T1_SIGMA_NW;
    }
}

#[inline(always)]
fn decode_new_significant_const<const VC: bool, const ROW: usize>(
    mq: &mut MqLocal<'_>,
    s: &mut Stripe<'_>,
    x: usize,
    word: &mut u32,
    one_plus_half: i32,
) {
    let lu = sign_lut_index_const::<ROW>(*word, s.mid[x], s.mid[x + 2]);
    let entry = LUT_SC_CTX_SPB[lu];
    let sign = u32::from(mq.decode_with_ctx(entry >> 1) ^ (entry & 1));
    s.columns[x][ROW] = if sign != 0 {
        -one_plus_half
    } else {
        one_plus_half
    };
    mark_significant_const::<VC, ROW>(s, x, word, sign);
}

/// Decode the sign of a sample that just became significant and store its
/// midpoint value (dynamic `shift` for short trailing stripes).
#[inline(always)]
fn decode_new_significant(
    mq: &mut MqLocal<'_>,
    s: &mut Stripe<'_>,
    x: usize,
    word: &mut u32,
    shift: u32,
    one_plus_half: i32,
    vertical_causal: bool,
) {
    let lu = sign_lut_index(*word, s.mid[x], s.mid[x + 2], shift);
    let entry = LUT_SC_CTX_SPB[lu];
    let sign = u32::from(mq.decode_with_ctx(entry >> 1) ^ (entry & 1));
    *s.sample(x, shift) = if sign != 0 {
        -one_plus_half
    } else {
        one_plus_half
    };
    mark_significant(s, x, word, shift, sign, vertical_causal);
}

#[inline(always)]
fn sigpass_row<const VC: bool, const ROW: usize>(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    s: &mut Stripe<'_>,
    x: usize,
    word: &mut u32,
    one_plus_half: i32,
) {
    let shift = (ROW as u32) * 3;
    let sig_or_pi = (T1_SIGMA_THIS | T1_PI_0) << shift;
    let neigh = T1_SIGMA_NEIGHBOURS << shift;
    if (*word & sig_or_pi) == 0 && (*word & neigh) != 0 {
        let ctx = lut[((*word >> shift) & T1_SIGMA_NEIGHBOURS) as usize];
        *word |= T1_PI_0 << shift;
        if mq.decode_with_ctx(ctx) != 0 {
            decode_new_significant_const::<VC, ROW>(mq, s, x, word, one_plus_half);
        }
    }
}

fn sigpass_full_stripe<const VC: bool>(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    s: &mut Stripe<'_>,
    width: usize,
    one_plus_half: i32,
) {
    for x in 0..width {
        let mut word = s.mid[x + 1];
        if significance_candidates(word) == 0 {
            continue;
        }
        sigpass_row::<VC, 0>(mq, lut, s, x, &mut word, one_plus_half);
        sigpass_row::<VC, 1>(mq, lut, s, x, &mut word, one_plus_half);
        sigpass_row::<VC, 2>(mq, lut, s, x, &mut word, one_plus_half);
        sigpass_row::<VC, 3>(mq, lut, s, x, &mut word, one_plus_half);
        s.mid[x + 1] = word;
    }
}

fn sigpass_short_stripe(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    s: &mut Stripe<'_>,
    width: usize,
    one_plus_half: i32,
    vertical_causal: bool,
) {
    for x in 0..width {
        let mut word = s.mid[x + 1];
        let mut pending = significance_candidates(word) & s.rows;
        if pending == 0 {
            continue;
        }
        loop {
            let shift = pending.trailing_zeros();
            let ctx = lut[((word >> shift) & T1_SIGMA_NEIGHBOURS) as usize];
            word |= T1_PI_0 << shift;
            if mq.decode_with_ctx(ctx) != 0 {
                decode_new_significant(mq, s, x, &mut word, shift, one_plus_half, vertical_causal);
                pending = significance_candidates(word) & s.rows;
            }
            pending &= !1 << shift;
            if pending == 0 {
                break;
            }
        }
        s.mid[x + 1] = word;
    }
}

fn sigpass_decode_vc<const VC: bool>(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    bitplane: u8,
    flags: &mut StripeFlags,
    data: &mut [i32],
    width: usize,
    height: usize,
) {
    let one = 1i32 << bitplane;
    let one_plus_half = one | (one >> 1);
    let full_stripes = height / 4;
    for stripe in 0..full_stripes {
        let mut s = Stripe::new(flags, data, stripe, width, height);
        sigpass_full_stripe::<VC>(mq, lut, &mut s, width, one_plus_half);
    }
    if !height.is_multiple_of(4) {
        let mut s = Stripe::new(flags, data, full_stripes, width, height);
        sigpass_short_stripe(mq, lut, &mut s, width, one_plus_half, VC);
    }
}

/// Significance propagation pass (D.3.1) over the whole block.
fn sigpass_decode(
    decoder: &mut MqDecoder<'_>,
    band: BandOrientation,
    bitplane: u8,
    flags: &mut StripeFlags,
    data: &mut [i32],
    width: usize,
    height: usize,
    vertical_causal: bool,
) {
    let lut = &LUT_CTXNO_ZC[orientation_index(band)];
    let mut mq = decoder.to_local();
    if vertical_causal {
        sigpass_decode_vc::<true>(&mut mq, lut, bitplane, flags, data, width, height);
    } else {
        sigpass_decode_vc::<false>(&mut mq, lut, bitplane, flags, data, width, height);
    }
    decoder.commit_local(mq);
}

/// Raw significance pass (D.6): the same traversal and membership test as
/// [`sigpass_decode`], with the significance bit and then the sign read as
/// plain bits, no context and no sign prediction.
#[allow(
    clippy::excessive_nesting,
    reason = "raw (bypass) significance pass (ITU-T T.800 D.6, scan of D.3.1): the same stripe, column and pending-sample loops as sigpass_decode, kept in the same shape so the two passes can be checked side by side"
)]
fn sigpass_decode_raw(
    raw: &mut RawDecoder<'_>,
    bitplane: u8,
    flags: &mut StripeFlags,
    data: &mut [i32],
    width: usize,
    height: usize,
    vertical_causal: bool,
) {
    let one = 1i32 << bitplane;
    let one_plus_half = one | (one >> 1);
    for stripe in 0..height.div_ceil(4) {
        let mut s = Stripe::new(flags, data, stripe, width, height);
        for x in 0..width {
            let mut word = s.mid[x + 1];
            let mut pending = significance_candidates(word) & s.rows;
            if pending == 0 {
                continue;
            }
            loop {
                let shift = pending.trailing_zeros();
                word |= T1_PI_0 << shift;
                if raw.decode_bit() != 0 {
                    let sign = u32::from(raw.decode_bit());
                    *s.sample(x, shift) = if sign != 0 {
                        -one_plus_half
                    } else {
                        one_plus_half
                    };
                    mark_significant(&mut s, x, &mut word, shift, sign, vertical_causal);
                    pending = significance_candidates(word) & s.rows;
                }
                pending &= !1 << shift;
                if pending == 0 {
                    break;
                }
            }
            s.mid[x + 1] = word;
        }
    }
}

/// The samples of a column the magnitude refinement pass codes: significant
/// before this bit-plane's significance pass (D.3.3).
#[inline(always)]
fn refinement_samples(word: u32) -> u32 {
    (word >> 4) & !(word >> 21) & COLUMN_SAMPLES
}

/// Midpoint update for a refined sample. Entering MR at plane b the magnitude
/// carries a 2^b offset (midpoint of the previous uncertainty interval
/// [0, 2^(b+1))). Learning bit b halves the interval: offset becomes 2^(b-1).
///   bit=1: known += 2^b            → mag += 2^(b-1)
///   bit=0: known unchanged         → mag -= 2^b - 2^(b-1)
/// At b=0 this reduces to bit=1: exact, bit=0: mag -= 1 (exact).
#[inline(always)]
fn refine_sample(value: &mut i32, bit: u8, one: i32) {
    let half = one >> 1;
    let delta = half - (one & (i32::from(bit) - 1));
    // Apply the sample's sign to `delta` without a branch.
    let sign = *value >> 31;
    *value += (delta ^ sign) - sign;
}

/// Magnitude refinement context (Table D.4) of the sample at `shift`.
#[inline(always)]
fn magnitude_context(word: u32, shift: u32) -> u8 {
    let refined_before = (word >> shift) & T1_MU_0 != 0;
    let has_neighbour = (word >> shift) & T1_SIGMA_NEIGHBOURS != 0;
    T1_CTXNO_MAG + (2 * u8::from(refined_before)).max(u8::from(has_neighbour))
}

#[inline(always)]
fn refpass_row<const ROW: usize>(
    mq: &mut MqLocal<'_>,
    s: &mut Stripe<'_>,
    x: usize,
    word: u32,
    refined: u32,
    one: i32,
) {
    let shift = (ROW as u32) * 3;
    if (refined & (1 << shift)) != 0 {
        let bit = mq.decode_with_ctx(magnitude_context(word, shift));
        refine_sample(&mut s.columns[x][ROW], bit, one);
    }
}

/// Magnitude refinement pass (D.3.3) over the whole block.
fn refpass_decode(
    decoder: &mut MqDecoder<'_>,
    bitplane: u8,
    flags: &mut StripeFlags,
    data: &mut [i32],
    width: usize,
    height: usize,
) {
    let one = 1i32 << bitplane;
    let mut mq = decoder.to_local();
    for stripe in 0..height.div_ceil(4) {
        let mut s = Stripe::new(flags, data, stripe, width, height);
        for x in 0..width {
            let word = s.mid[x + 1];
            let refined = refinement_samples(word);
            if refined == 0 {
                continue;
            }
            refpass_row::<0>(&mut mq, &mut s, x, word, refined, one);
            refpass_row::<1>(&mut mq, &mut s, x, word, refined, one);
            refpass_row::<2>(&mut mq, &mut s, x, word, refined, one);
            refpass_row::<3>(&mut mq, &mut s, x, word, refined, one);
            s.mid[x + 1] = word | (refined * T1_MU_0);
        }
    }
    decoder.commit_local(mq);
}

/// Raw magnitude refinement pass (D.6): [`refpass_decode`] with the
/// refinement bit read as a plain bit.
fn refpass_decode_raw(
    raw: &mut RawDecoder<'_>,
    bitplane: u8,
    flags: &mut StripeFlags,
    data: &mut [i32],
    width: usize,
    height: usize,
) {
    let one = 1i32 << bitplane;
    for stripe in 0..height.div_ceil(4) {
        let mut s = Stripe::new(flags, data, stripe, width, height);
        for x in 0..width {
            let word = s.mid[x + 1];
            let refined = refinement_samples(word);
            let mut pending = refined;
            while pending != 0 {
                let shift = pending.trailing_zeros();
                refine_sample(s.sample(x, shift), raw.decode_bit(), one);
                pending &= pending - 1;
            }
            s.mid[x + 1] = word | (refined * T1_MU_0);
        }
    }
}

#[inline(always)]
fn cleanup_row<const VC: bool, const ROW: usize>(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    s: &mut Stripe<'_>,
    x: usize,
    word: &mut u32,
    one_plus_half: i32,
) {
    let shift = (ROW as u32) * 3;
    if (*word & ((T1_SIGMA_THIS | T1_PI_0) << shift)) == 0 {
        let ctx = lut[((*word >> shift) & T1_SIGMA_NEIGHBOURS) as usize];
        if mq.decode_with_ctx(ctx) != 0 {
            decode_new_significant_const::<VC, ROW>(mq, s, x, word, one_plus_half);
        }
    }
}

#[inline(always)]
fn cleanup_run_length<const VC: bool>(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    s: &mut Stripe<'_>,
    x: usize,
    word: &mut u32,
    one_plus_half: i32,
) -> bool {
    if mq.decode_with_ctx(T1_CTXNO_AGG) == 0 {
        return false;
    }
    let hi = u32::from(mq.decode_with_ctx(T1_CTXNO_UNI));
    let lo = u32::from(mq.decode_with_ctx(T1_CTXNO_UNI));
    match (hi << 1) | lo {
        0 => {
            decode_new_significant_const::<VC, 0>(mq, s, x, word, one_plus_half);
            cleanup_row::<VC, 1>(mq, lut, s, x, word, one_plus_half);
            cleanup_row::<VC, 2>(mq, lut, s, x, word, one_plus_half);
            cleanup_row::<VC, 3>(mq, lut, s, x, word, one_plus_half);
        }
        1 => {
            decode_new_significant_const::<VC, 1>(mq, s, x, word, one_plus_half);
            cleanup_row::<VC, 2>(mq, lut, s, x, word, one_plus_half);
            cleanup_row::<VC, 3>(mq, lut, s, x, word, one_plus_half);
        }
        2 => {
            decode_new_significant_const::<VC, 2>(mq, s, x, word, one_plus_half);
            cleanup_row::<VC, 3>(mq, lut, s, x, word, one_plus_half);
        }
        _ => {
            decode_new_significant_const::<VC, 3>(mq, s, x, word, one_plus_half);
        }
    }
    true
}

fn cleanup_full_stripe<const VC: bool>(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    s: &mut Stripe<'_>,
    width: usize,
    one_plus_half: i32,
) {
    for x in 0..width {
        let mut word = s.mid[x + 1];
        if word == 0 {
            if !cleanup_run_length::<VC>(mq, lut, s, x, &mut word, one_plus_half) {
                continue;
            }
        } else {
            cleanup_row::<VC, 0>(mq, lut, s, x, &mut word, one_plus_half);
            cleanup_row::<VC, 1>(mq, lut, s, x, &mut word, one_plus_half);
            cleanup_row::<VC, 2>(mq, lut, s, x, &mut word, one_plus_half);
            cleanup_row::<VC, 3>(mq, lut, s, x, &mut word, one_plus_half);
        }
        s.mid[x + 1] = word & !T1_PI_ALL;
    }
}

fn cleanup_short_stripe(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    s: &mut Stripe<'_>,
    width: usize,
    one_plus_half: i32,
    vertical_causal: bool,
) {
    for x in 0..width {
        let mut word = s.mid[x + 1];
        let mut pending = !(word >> 4) & !(word >> 21) & s.rows;
        while pending != 0 {
            let shift = pending.trailing_zeros();
            let ctx = lut[((word >> shift) & T1_SIGMA_NEIGHBOURS) as usize];
            if mq.decode_with_ctx(ctx) != 0 {
                decode_new_significant(mq, s, x, &mut word, shift, one_plus_half, vertical_causal);
            }
            pending &= pending - 1;
        }
        s.mid[x + 1] = word & !T1_PI_ALL;
    }
}

fn cleanup_decode_vc<const VC: bool>(
    mq: &mut MqLocal<'_>,
    lut: &[u8; 512],
    bitplane: u8,
    flags: &mut StripeFlags,
    data: &mut [i32],
    width: usize,
    height: usize,
) {
    let one = 1i32 << bitplane;
    let one_plus_half = one | (one >> 1);
    let full_stripes = height / 4;
    for stripe in 0..full_stripes {
        let mut s = Stripe::new(flags, data, stripe, width, height);
        cleanup_full_stripe::<VC>(mq, lut, &mut s, width, one_plus_half);
    }
    if !height.is_multiple_of(4) {
        let mut s = Stripe::new(flags, data, full_stripes, width, height);
        cleanup_short_stripe(mq, lut, &mut s, width, one_plus_half, VC);
    }
}

/// Cleanup pass (D.3.4) over the whole block, with run-length coding of
/// columns whose word is zero in a full stripe.
#[allow(clippy::too_many_arguments)]
fn cleanup_decode(
    decoder: &mut MqDecoder<'_>,
    band: BandOrientation,
    bitplane: u8,
    flags: &mut StripeFlags,
    data: &mut [i32],
    width: usize,
    height: usize,
    vertical_causal: bool,
) {
    let lut = &LUT_CTXNO_ZC[orientation_index(band)];
    let mut mq = decoder.to_local();
    if vertical_causal {
        cleanup_decode_vc::<true>(&mut mq, lut, bitplane, flags, data, width, height);
    } else {
        cleanup_decode_vc::<false>(&mut mq, lut, bitplane, flags, data, width, height);
    }
    decoder.commit_local(mq);
}

pub(super) fn invalid(message: impl Into<String>) -> Jp2LamError {
    Jp2LamError::DecodeFailed(message.into())
}

#[cfg(test)]
mod tests {
    use super::{decode_codeblock, decode_codeblock_segments};
    use crate::decode::t2::DecodedCodewordSegment;
    use crate::j2k::decode_markers::CodeBlockStyle;
    use crate::mq::{MqCoder, T1_CTXNO_MAG, T1_CTXNO_ZC};
    use crate::plan::BandOrientation;
    use crate::tier1::helpers::{sign_context, sign_prediction_bit};
    use std::borrow::Cow;

    #[test]
    fn cleanup_only_single_sample_decodes_positive_one() {
        let mut coder = MqCoder::new();
        coder.encode_with_ctx(T1_CTXNO_ZC, 1);
        let sign_ctx = sign_context(0);
        let prediction = sign_prediction_bit(0);
        coder.encode_with_ctx(sign_ctx, prediction);
        let bytes = coder.finish();

        let decoded =
            decode_codeblock(1, 1, BandOrientation::Ll, 1, 0, 1, false, &bytes).expect("decode");
        assert_eq!(decoded.coefficients, vec![1]);
    }

    #[test]
    fn cleanup_and_refinement_single_sample_decodes_negative_three() {
        let mut coder = MqCoder::new();
        coder.encode_with_ctx(T1_CTXNO_ZC, 1);
        let sign_ctx = sign_context(0);
        let prediction = sign_prediction_bit(0);
        coder.encode_with_ctx(sign_ctx, 1 ^ prediction);
        coder.encode_with_ctx(T1_CTXNO_MAG, 1);
        let bytes = coder.finish();

        let decoded =
            decode_codeblock(1, 1, BandOrientation::Ll, 2, 0, 3, false, &bytes).expect("decode");
        assert_eq!(decoded.coefficients, vec![-3]);
    }

    #[test]
    fn d4_d5_termall_reset_and_segmark_decode_across_pass_segments() {
        let sign_ctx = sign_context(0);
        let prediction = sign_prediction_bit(0);

        let mut cleanup = MqCoder::new();
        cleanup.encode_with_ctx(T1_CTXNO_ZC, 1);
        cleanup.encode_with_ctx(sign_ctx, prediction);
        cleanup.segmark_encode();
        let cleanup = cleanup.finish();

        // The significance pass has no symbols for an already significant
        // one-sample block. A zero-byte terminated segment is valid; Annex
        // D.4.1 supplies synthetic 0xFF bytes if the decoder needs symbols.
        let significance = Vec::new();

        let mut refinement = MqCoder::new();
        refinement.encode_with_ctx(T1_CTXNO_MAG, 1);
        let refinement = refinement.finish();

        let segments = [
            DecodedCodewordSegment {
                passes: 1,
                data: Cow::Borrowed(&cleanup),
            },
            DecodedCodewordSegment {
                passes: 1,
                data: Cow::Borrowed(&significance),
            },
            DecodedCodewordSegment {
                passes: 1,
                data: Cow::Borrowed(&refinement),
            },
        ];
        let decoded = decode_codeblock_segments(
            1,
            1,
            BandOrientation::Ll,
            2,
            0,
            3,
            CodeBlockStyle {
                reset_contexts: true,
                terminate_each_pass: true,
                predictable_termination: true,
                segmentation_symbols: true,
                ..CodeBlockStyle::default()
            },
            &segments,
        )
        .expect("terminated pass segments");
        assert_eq!(decoded.coefficients, vec![3]);
    }

    #[test]
    fn d41_empty_segment_uses_synthesized_end_bytes() {
        let decoded = decode_codeblock(1, 1, BandOrientation::Ll, 1, 0, 1, false, &[])
            .expect("MQ decoder synthesizes end bytes");
        assert_eq!(decoded.coefficients, vec![0]);
    }

    #[test]
    fn passes_beyond_the_last_bit_plane_are_ignored() {
        let mut coder = MqCoder::new();
        coder.encode_with_ctx(T1_CTXNO_ZC, 1);
        let sign_ctx = sign_context(0);
        coder.encode_with_ctx(sign_ctx, sign_prediction_bit(0));
        let bytes = coder.finish();

        // One bit-plane holds one (cleanup) pass; a second signalled pass and
        // passes signalled with no bit-plane at all code nothing.
        let decoded = decode_codeblock(1, 1, BandOrientation::Ll, 1, 0, 2, false, &bytes)
            .expect("extra pass is ignored");
        assert_eq!(decoded.coefficients, vec![1]);
        let decoded = decode_codeblock(1, 1, BandOrientation::Ll, 1, 1, 1, false, &bytes)
            .expect("passes without bit-planes are ignored");
        assert_eq!(decoded.coefficients, vec![0]);
    }

    #[test]
    fn magnitude_bitplanes_that_do_not_fit_i32_fail_fast() {
        let err = decode_codeblock(1, 1, BandOrientation::Ll, 32, 0, 1, false, &[0])
            .expect_err("32 magnitude bits cannot be represented by i32")
            .to_string();

        assert!(err.contains("i32 decoder limit"), "{err}");
    }
}

/// The packed stripe-column decoder must reproduce the previous per-sample
/// decoder bit for bit, for every code-block style switch and for truncated
/// pass counts. Blocks are produced by the in-tree encoder.
#[cfg(test)]
mod stripe_equivalence_tests {
    use super::decode_codeblock_segments;
    use crate::decode::t1_reference::decode_codeblock_segments_reference;
    use crate::decode::t2::DecodedCodewordSegment;
    use crate::encode::backend::native::NativeComponentCoefficients;
    use crate::encode::backend::native::layout::build_component_layout;
    use crate::encode::backend::native::t1::{
        NativeEncodedTier1CodeBlock, NativeTier1CodeBlock, analyze_component_layout,
        encode_codeblock_styled,
    };
    use crate::j2k::decode_markers::CodeBlockStyle;
    use crate::plan::CodeBlockSize;
    use std::borrow::Cow;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }
    }

    /// Coefficient fields with different statistics: sparse (mostly run-length
    /// coded), dense small, dense with a few huge values (many bit-planes).
    fn field(rng: &mut Lcg, len: usize, flavour: u32) -> Vec<i32> {
        (0..len)
            .map(|_| {
                let r = rng.next();
                let sign = if r & 1 == 0 { 1 } else { -1 };
                match flavour {
                    0 => {
                        if r % 11 == 0 {
                            sign * ((r >> 8) % 40) as i32
                        } else {
                            0
                        }
                    }
                    1 => sign * ((r >> 8) % 9) as i32,
                    2 => {
                        if r % 37 == 0 {
                            sign * (1000 + (r >> 8) % 3000) as i32
                        } else {
                            sign * ((r >> 8) % 5) as i32
                        }
                    }
                    _ => {
                        if r % 3 == 0 {
                            sign * ((r >> 8) % 300) as i32
                        } else {
                            0
                        }
                    }
                }
            })
            .collect()
    }

    fn encoded_blocks(
        width: usize,
        height: usize,
        levels: u8,
        coefficients: Vec<i32>,
        style: CodeBlockStyle,
    ) -> Vec<(NativeTier1CodeBlock, NativeEncodedTier1CodeBlock)> {
        let layout = build_component_layout(
            &NativeComponentCoefficients {
                x0: 0,
                y0: 0,
                width,
                height,
                levels,
                data: coefficients,
            },
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("layout");
        analyze_component_layout(&layout)
            .bands
            .into_iter()
            .flat_map(|band| band.blocks)
            .map(|block| {
                let encoded = encode_codeblock_styled(&block, style, true);
                (block, encoded)
            })
            .collect()
    }

    /// Split a styled block's payload into its terminated codeword segments,
    /// keeping only the first `pass_count` passes (a whole number of segments
    /// or a truncated last one, as Tier-2 would deliver them).
    fn segments(
        encoded: &NativeEncodedTier1CodeBlock,
        pass_count: usize,
    ) -> Vec<DecodedCodewordSegment<'static>> {
        let mut out = Vec::new();
        let mut start = 0usize;
        let mut passes = 0u32;
        for (index, pass) in encoded.passes.iter().enumerate().take(pass_count) {
            passes += 1;
            if pass.is_terminated || index + 1 == pass_count {
                out.push(DecodedCodewordSegment {
                    passes,
                    data: Cow::Owned(encoded.payload[start..pass.cumulative_length].to_vec()),
                });
                start = pass.cumulative_length;
                passes = 0;
            }
        }
        out
    }

    fn check(
        style: CodeBlockStyle,
        width: usize,
        height: usize,
        levels: u8,
        flavour: u32,
        seed: u64,
    ) {
        let mut rng = Lcg(seed);
        let coefficients = field(&mut rng, width * height, flavour);
        for (block, encoded) in encoded_blocks(width, height, levels, coefficients, style) {
            if encoded.passes.is_empty() {
                continue;
            }
            let max_bitplanes = block.zero_bitplanes + block.magnitude_bitplanes;
            let total = encoded.passes.len();
            // Every prefix length up to a few, then the whole block.
            let mut counts: Vec<usize> = (1..=total.min(4)).collect();
            counts.push(total);
            if total > 6 {
                counts.push(total - 1);
                counts.push(total / 2);
            }
            for pass_count in counts {
                let segments = segments(&encoded, pass_count);
                let fast = decode_codeblock_segments(
                    block.width,
                    block.height,
                    block.band,
                    max_bitplanes,
                    u32::from(block.zero_bitplanes),
                    pass_count as u32,
                    style,
                    &segments,
                )
                .map(|decoded| decoded.coefficients)
                .map_err(|error| error.to_string());
                let reference = decode_codeblock_segments_reference(
                    block.width,
                    block.height,
                    block.band,
                    max_bitplanes,
                    u32::from(block.zero_bitplanes),
                    pass_count as u32,
                    style,
                    &segments,
                )
                .map_err(|error| error.to_string());
                // A truncated prefix that ends between two cleanup passes can
                // leave a segmentation symbol short of bytes; both decoders
                // must then report the same error.
                assert_eq!(
                    fast, reference,
                    "{style:?} {}x{} {:?} flavour {flavour} passes {pass_count}/{total}",
                    block.width, block.height, block.band
                );
                if pass_count == total {
                    assert_eq!(
                        fast.as_deref().ok(),
                        Some(block.coefficients.as_slice()),
                        "{style:?} {}x{} {:?} flavour {flavour}: full decode is lossless",
                        block.width,
                        block.height,
                        block.band
                    );
                }
            }
        }
    }

    fn styles() -> Vec<CodeBlockStyle> {
        let d = CodeBlockStyle::default();
        vec![
            d,
            CodeBlockStyle {
                vertical_causal: true,
                ..d
            },
            CodeBlockStyle {
                reset_contexts: true,
                ..d
            },
            CodeBlockStyle {
                terminate_each_pass: true,
                ..d
            },
            CodeBlockStyle { bypass: true, ..d },
            CodeBlockStyle {
                segmentation_symbols: true,
                ..d
            },
            CodeBlockStyle {
                bypass: true,
                vertical_causal: true,
                reset_contexts: true,
                terminate_each_pass: true,
                predictable_termination: true,
                segmentation_symbols: true,
            },
            CodeBlockStyle {
                bypass: true,
                vertical_causal: true,
                segmentation_symbols: true,
                ..d
            },
        ]
    }

    #[test]
    fn packed_decoder_matches_reference_on_square_blocks() {
        for (i, style) in styles().into_iter().enumerate() {
            for flavour in 0..4 {
                check(
                    style,
                    64,
                    64,
                    0,
                    flavour,
                    1 + i as u64 * 10 + flavour as u64,
                );
                check(
                    style,
                    128,
                    128,
                    1,
                    flavour,
                    100 + i as u64 * 10 + flavour as u64,
                );
            }
        }
    }

    /// With segmentation symbols every cleanup pass ends in a marker the
    /// decoder verifies, so every pass prefix a layer can end on must decode
    /// without a marker error: the per-pass lengths have to cover the bytes
    /// the MQ coder still holds in its registers at the pass boundary.
    /// Encodes a seeded coefficient field of the given flavour and checks
    /// every pass prefix of each resulting block; returns the prefixes checked.
    fn check_field_prefixes(
        seed: u64,
        (w, h, levels): (usize, usize, u8),
        style: CodeBlockStyle,
        flavour: u32,
    ) -> usize {
        let mut rng = Lcg(seed);
        let coefficients = field(&mut rng, w * h, flavour);
        let mut checked = 0usize;
        for (block, encoded) in encoded_blocks(w, h, levels, coefficients, style) {
            checked += check_every_pass_prefix(&block, &encoded, style, flavour);
        }
        checked
    }

    /// Decodes every pass prefix of one encoded block, checks that the full
    /// prefix reproduces the coefficients, and returns the prefixes checked.
    fn check_every_pass_prefix(
        block: &NativeTier1CodeBlock,
        encoded: &NativeEncodedTier1CodeBlock,
        style: CodeBlockStyle,
        flavour: u32,
    ) -> usize {
        let total = encoded.passes.len();
        let max_bitplanes = block.zero_bitplanes + block.magnitude_bitplanes;
        for pass_count in 1..=total {
            let segments = segments(encoded, pass_count);
            let decoded = decode_codeblock_segments(
                block.width,
                block.height,
                block.band,
                max_bitplanes,
                u32::from(block.zero_bitplanes),
                pass_count as u32,
                style,
                &segments,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "{style:?} {}x{} {:?} flavour {flavour} passes {pass_count}/{total}: {error}",
                    block.width, block.height, block.band
                )
            });
            if pass_count == total {
                assert_eq!(decoded.coefficients, block.coefficients);
            }
        }
        total
    }

    #[test]
    fn segmentation_symbol_prefixes_decode_at_every_pass() {
        let d = CodeBlockStyle::default();
        let styles = [
            CodeBlockStyle {
                segmentation_symbols: true,
                ..d
            },
            CodeBlockStyle {
                segmentation_symbols: true,
                reset_contexts: true,
                ..d
            },
            CodeBlockStyle {
                segmentation_symbols: true,
                vertical_causal: true,
                ..d
            },
            CodeBlockStyle {
                segmentation_symbols: true,
                bypass: true,
                ..d
            },
            CodeBlockStyle {
                segmentation_symbols: true,
                bypass: true,
                vertical_causal: true,
                reset_contexts: true,
                ..d
            },
        ];
        let mut checked = 0usize;
        for (i, style) in styles.into_iter().enumerate() {
            for &(w, h, levels) in &[
                (64usize, 64usize, 0u8),
                (128, 128, 1),
                (61, 59, 1),
                (5, 7, 0),
            ] {
                for flavour in 0..4u32 {
                    let seed = 5000 + i as u64 * 100 + (w * h) as u64 + flavour as u64;
                    checked += check_field_prefixes(seed, (w, h, levels), style, flavour);
                }
            }
        }
        assert!(checked > 1000, "{checked} prefixes checked");
    }

    #[test]
    fn packed_decoder_matches_reference_on_odd_blocks() {
        for (i, style) in styles().into_iter().enumerate() {
            for &(w, h, levels) in &[
                (1usize, 1usize, 0u8),
                (5, 7, 0),
                (17, 33, 0),
                (64, 6, 0),
                (3, 64, 0),
                (9, 10, 1),
                (61, 59, 1),
                (2, 5, 0),
                (64, 63, 0),
                (63, 1, 0),
                (1, 63, 0),
            ] {
                for flavour in [1u32, 3] {
                    check(
                        style,
                        w,
                        h,
                        levels,
                        flavour,
                        1000 + i as u64 * 100 + (w * h) as u64 + flavour as u64,
                    );
                }
            }
        }
    }
}
