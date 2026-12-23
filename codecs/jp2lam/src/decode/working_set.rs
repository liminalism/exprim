//! How much memory one decode request needs, checked before it allocates.
//!
//! The estimate follows the request: only the components, resolution, region
//! and tiles it decodes count, and only the tiles held at the same time. The
//! per-sample costs below are ceilings over measured allocator peaks;
//! `tests/working_set_limit.rs` holds them to that.

use super::{
    ActivePackedTile, CodestreamHeader, DecodeLimits, PackedDirectParameters, ParsedJp2Core,
    RegionSpatial, can_use_windowed_region, reduced_axis_bounds, tile_headers,
};
use crate::error::{Jp2LamError, Result};

/// Coefficient plane plus inverse-DWT scratch, per sample being decoded.
const PACKED_TILE_BYTES_PER_SAMPLE: u64 = 8;
/// As above, plus the finalized `i32` tile image.
const NATIVE_TILE_BYTES_PER_SAMPLE: u64 = 16;
/// Rolling synthesis rows and code-block stripes of a streamed tile.
const STREAMED_TILE_BYTES_PER_SAMPLE: u64 = 4;
/// Bytes of one native output sample.
const NATIVE_SAMPLE_BYTES: u64 = 4;
/// Tier-1 block buffers and row scratch each worker keeps.
const WORKER_SCRATCH_BYTES: u64 = 256 * 1024;
/// Samples a windowed region decode reads beyond the region on each side.
const REGION_PADDING: u64 = 32;

/// Bytes of a `width` by `height` raster.
fn raster_bytes(width: u64, height: u64, bytes_per_pixel: u64) -> u64 {
    width.saturating_mul(height).saturating_mul(bytes_per_pixel)
}

/// Bytes the parsed codestream view and the tile plan keep for every request.
fn structure_bytes(core: &ParsedJp2Core<'_>) -> u64 {
    super::retained_structure_bytes(
        core.parts.structural_bytes,
        core.tile_parts_by_tile.len() as u64,
        core.parts.tile_parts.len(),
    )
}

fn exceeded(needed: u64, structure: u64, limits: &DecodeLimits) -> Jp2LamError {
    Jp2LamError::LimitExceeded(format!(
        "estimated decode working set {needed} bytes (including {structure} bytes of codestream structure) exceeds limit {}",
        limits.max_working_bytes
    ))
}

/// Samples of one component plane: the padded region window when the decode
/// can be windowed, the whole tile-component otherwise.
fn plane_samples(header: &CodestreamHeader, component: usize, window: Option<u64>) -> Result<u64> {
    let (width, height) = header.tile_component_dims(component)?;
    let whole = (width as u64).saturating_mul(height as u64);
    Ok(window.map_or(whole, |window| window.min(whole)))
}

fn padded_window(width: u64, height: u64) -> u64 {
    (width + 2 * REGION_PADDING).saturating_mul(height + 2 * REGION_PADDING)
}

/// Bytes a packed decode of `tile` holds while it runs.
fn packed_tile_bytes(
    core: &ParsedJp2Core<'_>,
    tile: &ActivePackedTile<'_>,
    parameters: &PackedDirectParameters,
    region: Option<RegionSpatial>,
) -> Result<u64> {
    let (_, header) = tile_headers(
        core,
        tile.tile_index,
        tile.part_indices,
        parameters.reduce_levels,
    )?;
    let window = can_use_windowed_region(&header, parameters.active_components, region)
        .then(|| padded_window(tile.write_width as u64, tile.write_height as u64));
    let one_at_a_time = super::decodes_components_in_turn(&header, parameters);
    let mut samples = 0u64;
    for component in 0..parameters.active_components {
        let plane = plane_samples(&header, component, window)?;
        samples = if one_at_a_time {
            samples.max(plane)
        } else {
            samples.saturating_add(plane)
        };
    }
    Ok(samples.saturating_mul(PACKED_TILE_BYTES_PER_SAMPLE))
}

/// Check a packed decode and choose how many tiles it may decode at once.
///
/// Decoding fewer tiles side by side changes no output byte, so a request
/// that fits only with less parallelism runs with less parallelism.
pub(super) fn plan_packed_tiles(
    core: &ParsedJp2Core<'_>,
    tiles: &[ActivePackedTile<'_>],
    parameters: &PackedDirectParameters,
    region: Option<RegionSpatial>,
    (out_width, out_height): (usize, usize),
    workers: usize,
    limits: &DecodeLimits,
) -> Result<usize> {
    let structure = structure_bytes(core);
    let channels = parameters.channels as u64;
    let fixed = structure
        .saturating_add(raster_bytes(out_width as u64, out_height as u64, channels))
        .saturating_add((workers as u64).saturating_mul(WORKER_SCRATCH_BYTES));
    let mut costs = Vec::with_capacity(tiles.len());
    for tile in tiles {
        costs.push((
            packed_tile_bytes(core, tile, parameters, region)?,
            raster_bytes(tile.write_width as u64, tile.write_height as u64, channels),
        ));
    }
    // Any set of tiles in flight costs at most the same number of the
    // costliest ones.
    costs.sort_unstable_by_key(|cost| std::cmp::Reverse(cost.0));
    let limit = limits.max_working_bytes as u64;
    // One tile decodes straight into the output; several each hold a tile
    // raster as well.
    let single = fixed.saturating_add(costs.first().map_or(0, |cost| cost.0));
    if single > limit {
        return Err(exceeded(single, structure, limits));
    }
    let mut needed = fixed;
    let mut in_flight = 0;
    for &(planes, raster) in costs.iter().take(workers) {
        needed = needed.saturating_add(planes).saturating_add(raster);
        if needed > limit {
            break;
        }
        in_flight += 1;
    }
    Ok(in_flight.max(1))
}

/// Samples per component that a native decode of one tile holds: none when
/// the region misses it. Subsampled chroma is upsampled on this path, so
/// every component counts at the tile's own size.
fn native_plane_samples(header: &CodestreamHeader, region: Option<RegionSpatial>) -> u64 {
    let siz = &header.siz;
    let whole = raster_bytes(u64::from(siz.width), u64::from(siz.height), 1);
    let Some(region) = region else {
        return whole;
    };
    let (x1, y1) = (siz.x_origin + siz.width, siz.y_origin + siz.height);
    let width = x1
        .min(region.x1)
        .saturating_sub(siz.x_origin.max(region.x0));
    let height = y1
        .min(region.y1)
        .saturating_sub(siz.y_origin.max(region.y0));
    if width == 0 || height == 0 {
        return 0;
    }
    if can_use_windowed_region(header, siz.components.len(), Some(region)) {
        padded_window(u64::from(width), u64::from(height)).min(whole)
    } else {
        whole
    }
}

/// Check a planar `i32` decode, which decodes its tiles one after another.
pub(super) fn check_native(
    core: &ParsedJp2Core<'_>,
    reduce_levels: u8,
    region: Option<RegionSpatial>,
    palette_columns: usize,
    workers: usize,
    limits: &DecodeLimits,
) -> Result<()> {
    let siz = &core.codestream.siz;
    let components = siz.components.len();
    let (x0, x1) = reduced_axis_bounds(siz.x_origin, siz.x_origin + siz.width, reduce_levels);
    let (y0, y1) = reduced_axis_bounds(siz.y_origin, siz.y_origin + siz.height, reduce_levels);
    let (out_width, out_height) = region.map_or((x1 - x0, y1 - y0), |region| {
        (region.x1 - region.x0, region.y1 - region.y0)
    });
    let mut largest = 0u64;
    for (tile_index, part_indices) in core.tile_parts_by_tile.iter().enumerate() {
        let tile_index = u16::try_from(tile_index)
            .map_err(|_| Jp2LamError::DecodeFailed("tile index exceeds Isot range".into()))?;
        let (_, header) = tile_headers(core, tile_index, part_indices, reduce_levels)?;
        largest = largest.max(native_plane_samples(&header, region));
    }
    let structure = structure_bytes(core);
    // A lone whole tile is the output; anything else is stitched or cropped
    // into a canvas of its own.
    let canvas_components = if core.tile_parts_by_tile.len() > 1 || region.is_some() {
        components
    } else {
        0
    };
    let needed = structure
        .saturating_add((workers as u64).saturating_mul(WORKER_SCRATCH_BYTES))
        .saturating_add(
            largest
                .saturating_mul(components as u64)
                .saturating_mul(NATIVE_TILE_BYTES_PER_SAMPLE),
        )
        .saturating_add(raster_bytes(
            u64::from(out_width),
            u64::from(out_height),
            (canvas_components + palette_columns) as u64 * NATIVE_SAMPLE_BYTES,
        ));
    if needed > limits.max_working_bytes as u64 {
        return Err(exceeded(needed, structure, limits));
    }
    Ok(())
}

/// Bytes a strip decoder holds for one open tile.
pub(super) fn strip_tile_bytes(
    header: &CodestreamHeader,
    active_components: usize,
    streamed: bool,
) -> Result<u64> {
    let mut samples = 0u64;
    for component in 0..active_components {
        samples = samples.saturating_add(plane_samples(header, component, None)?);
    }
    Ok(samples.saturating_mul(if streamed {
        STREAMED_TILE_BYTES_PER_SAMPLE
    } else {
        PACKED_TILE_BYTES_PER_SAMPLE
    }))
}

/// Check a strip decoder, which keeps one row of tiles open and writes into
/// the caller's strip. `widest_row` is the costliest row of tiles; `packets`
/// is the parsed packet state of every tile, held from construction.
pub(super) fn check_strips(
    core: &ParsedJp2Core<'_>,
    widest_row: u64,
    packets: u64,
    workers: usize,
    limits: &DecodeLimits,
) -> Result<()> {
    let structure = structure_bytes(core);
    let needed = structure
        .saturating_add(widest_row)
        .saturating_add(packets)
        .saturating_add((workers as u64).saturating_mul(WORKER_SCRATCH_BYTES));
    if needed > limits.max_working_bytes as u64 {
        return Err(exceeded(needed, structure, limits));
    }
    Ok(())
}
