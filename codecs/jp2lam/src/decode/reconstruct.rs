//! Coefficient reconstruction, inverse DWT, and color transform for the decoder.

use crate::dwt::norms::band_gain;
use crate::error::{Jp2LamError, Result};
use crate::j2k::decode_markers::{
    CodestreamHeader, QuantizationStep, QuantizationStyle, WaveletTransform,
};
use crate::model::{ColorSpace, Component, Image};
use crate::plan::BandOrientation;
use crate::simd::{Kernel, PRIMITIVES};
use rayon::prelude::*;

use super::stats::StatsSink;
use super::t1::{CoefficientPlane, DecodedTileCoefficients};
use crate::dwt::{
    LevelSynth53Scratch, LevelSynthScratch, SynthesisPrefix, SynthesisPrefix53, i32_lifting_is_safe,
};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Parallelize fused pack when the plane has at least this many samples.
const FUSED_PACK_PARALLEL_SAMPLES: usize = 256 * 1024;

#[repr(align(64))]
struct CacheAligned<T>(T);

/// Run `job` over `data` in `chunk_len`-element chunks, in chunk order when
/// serial. `workers` is the request's worker budget (`DecodeScratch::workers`):
/// above one the chunks fan out across the ambient Rayon pool, which
/// `run_with_decode_workers` made the shared decode executor; at one they run
/// on the calling thread and no Rayon job is spawned. That holds even when the
/// caller is a worker of some other multi-thread pool, where
/// `rayon::current_num_threads()` reports that pool's size, not the budget.
/// Every caller's job is a pure per-chunk map, so the bytes do not depend on
/// the budget.
struct DisjointSlice<'a, T>(UnsafeCell<&'a mut [T]>);

// SAFETY: `for_each_chunk_budgeted` hands each slice index to at most one
// worker via an atomic cursor, so no two threads ever access the same cell.
unsafe impl<T: Send> Send for DisjointSlice<'_, T> {}
unsafe impl<T: Send> Sync for DisjointSlice<'_, T> {}

/// Run `job` over `data` in `chunk_len`-element chunks using at most `workers`
/// concurrent Rayon tasks, with one reusable `S` scratch per worker and
/// cooperative cancellation before each chunk.
///
/// Unlike raw `par_chunks_mut`, spawning `0..task_count` workers with an atomic
/// cursor strictly honors `DecodeConcurrency::Budgeted(workers)` even on a
/// larger shared Rayon pool, and avoids allocating per-band scratch buffers for
/// every chunk up front. When `workers <= 1` or there is at most one chunk,
/// runs directly on the calling thread with zero Rayon overhead.
fn for_each_chunk_budgeted<T: Send, S>(
    data: &mut [T],
    chunk_len: usize,
    workers: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    init_scratch: impl Fn() -> S + Send + Sync,
    job: impl Fn(usize, &mut [T], &mut S) + Send + Sync,
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let chunk_len = chunk_len.max(1);
    if workers <= 1 || data.len() <= chunk_len {
        let mut scratch = init_scratch();
        for (index, chunk) in data.chunks_mut(chunk_len).enumerate() {
            if cancel.is_some_and(|f| f()) {
                return Err(Jp2LamError::Cancelled);
            }
            job(index, chunk, &mut scratch);
        }
        return Ok(());
    }

    let chunks: Vec<DisjointSlice<'_, T>> = data
        .chunks_mut(chunk_len)
        .map(|slice| DisjointSlice(UnsafeCell::new(slice)))
        .collect();
    let task_count = workers.min(chunks.len()).max(1);
    let cursor = CacheAligned(AtomicUsize::new(0));
    let cancelled = CacheAligned(AtomicBool::new(false));

    (0..task_count).into_par_iter().for_each(|_| {
        let mut scratch = init_scratch();
        loop {
            if cancelled.0.load(Ordering::Relaxed) {
                return;
            }
            let index = cursor.0.fetch_add(1, Ordering::Relaxed);
            if index >= chunks.len() {
                return;
            }
            if cancel.is_some_and(|f| f()) {
                cancelled.0.store(true, Ordering::Relaxed);
                return;
            }
            // SAFETY: `cursor.0.fetch_add` yields each `index < chunks.len()` at most once.
            let slice: &mut [T] = unsafe { *chunks[index].0.get() };
            job(index, slice, &mut scratch);
        }
    });

    if cancelled.0.load(Ordering::Relaxed) {
        return Err(Jp2LamError::Cancelled);
    }
    Ok(())
}

pub(crate) struct SynthScratches<'a> {
    pub s97: &'a mut Vec<crate::dwt::LevelSynthScratch>,
    pub s53: &'a mut Vec<crate::dwt::LevelSynth53Scratch>,
}

fn for_each_chunk_budgeted_cached<T: Send, S: Send>(
    data: &mut [T],
    chunk_len: usize,
    workers: usize,
    scratches_per_worker: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    cached: &mut Vec<S>,
    init_scratch: impl Fn() -> S + Copy,
    job: impl Fn(usize, &mut [T], &mut [S]) + Send + Sync,
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let per_worker = scratches_per_worker.max(1);
    let chunk_len = chunk_len.max(1);
    if workers <= 1 || data.len() <= chunk_len {
        if cached.len() < per_worker {
            cached.resize_with(per_worker, init_scratch);
        }
        let scratch = &mut cached[..per_worker];
        for (index, chunk) in data.chunks_mut(chunk_len).enumerate() {
            if cancel.is_some_and(|f| f()) {
                return Err(Jp2LamError::Cancelled);
            }
            job(index, chunk, scratch);
        }
        return Ok(());
    }

    let chunks: Vec<DisjointSlice<'_, T>> = data
        .chunks_mut(chunk_len)
        .map(|slice| DisjointSlice(UnsafeCell::new(slice)))
        .collect();
    let task_count = workers.min(chunks.len()).max(1);
    let total_scratches = task_count * per_worker;
    if cached.len() < total_scratches {
        cached.resize_with(total_scratches, init_scratch);
    }
    let cursor = CacheAligned(AtomicUsize::new(0));
    let cancelled = CacheAligned(AtomicBool::new(false));

    cached[..total_scratches]
        .par_chunks_mut(per_worker)
        .for_each(|scratch| {
            loop {
                if cancelled.0.load(Ordering::Relaxed) {
                    return;
                }
                let index = cursor.0.fetch_add(1, Ordering::Relaxed);
                if index >= chunks.len() {
                    return;
                }
                if cancel.is_some_and(|f| f()) {
                    cancelled.0.store(true, Ordering::Relaxed);
                    return;
                }
                // SAFETY: `cursor.0.fetch_add` yields each `index < chunks.len()` at most once.
                let slice: &mut [T] = unsafe { *chunks[index].0.get() };
                job(index, slice, scratch);
            }
        });

    if cancelled.0.load(Ordering::Relaxed) {
        return Err(Jp2LamError::Cancelled);
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn reconstruct_image_profiled(
    header: &CodestreamHeader,
    colorspace: ColorSpace,
    tiles: Vec<DecodedTileCoefficients>,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    reconstruct_image_profiled_with_pool(
        header,
        colorspace,
        tiles,
        &super::Jp2BufferPool::disabled(),
        stats,
    )
}

pub(crate) fn reconstruct_image_profiled_with_pool(
    header: &CodestreamHeader,
    colorspace: ColorSpace,
    tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    match colorspace {
        ColorSpace::Gray => {
            // Gray+alpha carries a second `cdef` opacity plane; the planar
            // output keeps it as a trailing component, exactly like the sRGB
            // RGBA case, and the PDF layer decides whether to apply it.
            if !matches!(tiles.len(), 1 | 2) {
                return Err(invalid(
                    "grayscale JP2 must decode one component (plus an optional alpha)",
                ));
            }
            reconstruct_grayscale_image_with_alpha(header, tiles, pool, stats)
        }
        ColorSpace::Srgb => reconstruct_srgb_image(header, tiles, pool, stats),
        ColorSpace::YCbCr => reconstruct_ycbcr_image(header, tiles, pool, stats),
        ColorSpace::Cmyk => reconstruct_cmyk_image(header, tiles, pool, stats),
        _ => Err(invalid(format!(
            "unsupported JP2 colorspace for reconstruction: {colorspace:?}"
        ))),
    }
}

/// Reconstruct an sYCC image (EnumCS 18): three Y/Cb/Cr planes coded without
/// MCT, converted to sRGB by the inverse sYCC matrix (ITU-R BT.601 full range,
/// the transform OpenJPEG's `sycc_to_rgb` applies). The result is a DeviceRGB
/// image.
fn reconstruct_ycbcr_image(
    header: &CodestreamHeader,
    mut tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    if tiles.len() != 3 || header.siz.components.len() != 3 {
        return Err(invalid("sYCC JP2 must decode exactly three components"));
    }
    tiles.sort_by_key(|tile| tile.component);
    for (idx, tile) in tiles.iter().enumerate() {
        if tile.component != idx {
            return Err(invalid("decoded sYCC components are not contiguous"));
        }
    }
    // `use_mct` is validated false for sYCC, so these are the raw, level-shifted
    // Y/Cb/Cr planes (no colour transform applied). Each plane is reconstructed
    // at its own tile-component resolution, so a 4:2:0 chroma plane comes back
    // half-width and half-height and must be upsampled to full resolution before
    // the colour transform.
    let full_width = tiles.first().map_or(header.siz.width as usize, |t| t.width);
    let full_height = tiles
        .first()
        .map_or(header.siz.height as usize, |t| t.height);
    let is_windowed = tiles.first().is_some_and(|t| {
        matches!(
            t.plane,
            CoefficientPlane::WindowedInteger(_) | CoefficientPlane::WindowedReal(_)
        )
    });
    // Capture per-component sample dims before the tiles are consumed.
    let component_dims = if is_windowed {
        vec![(full_width, full_height); header.siz.components.len()]
    } else {
        (0..header.siz.components.len())
            .map(|c| header.tile_component_dims(c))
            .collect::<Result<Vec<_>>>()?
    };
    let mut planes = reconstruct_color_planes_finalized(header, tiles, pool, stats)?;
    let start = stats.start();
    // Nearest-neighbour (2x2 replication) chroma upsampling, matching OpenJPEG's
    // `sycc420_to_rgb` for images whose origin is (0, 0) (validated). Each chroma
    // sample fills the `dx`x`dy` block of full-resolution pixels anchored at its
    // top-left, exactly the samples OpenJPEG feeds to `sycc_to_rgb` per pixel.
    for c in 1..planes.len() {
        let comp = header.siz.components[c];
        if comp.dx != 1 || comp.dy != 1 {
            let (cw, ch) = component_dims[c];
            planes[c] = upsample_chroma_nearest(
                &planes[c],
                cw,
                ch,
                full_width,
                full_height,
                usize::from(comp.dx.max(1)),
                usize::from(comp.dy.max(1)),
            );
        }
    }
    sycc_to_rgb_in_place(&mut planes, header.siz.components[0].precision);
    record_finalize_time(stats, start);

    let width = full_width as u32;
    let height = full_height as u32;
    stats.update(|stats| {
        stats.output_pixels = stats
            .output_pixels
            .saturating_add(planes.iter().map(|plane| plane.len() as u64).sum::<u64>());
    });
    // After upsampling + colour transform every plane is a full-resolution sRGB
    // channel, so the output components are all 1:1 (like OpenJPEG resetting
    // `comps[1].dx = comps[0].dx` after `sycc420_to_rgb`).
    let precision = u32::from(header.siz.components[0].precision);
    let signed = header.siz.components[0].signed;
    Ok(Image {
        width,
        height,
        colorspace: ColorSpace::Srgb,
        components: planes
            .into_iter()
            .map(|data| Component {
                data,
                width,
                height,
                precision,
                signed,
                dx: 1,
                dy: 1,
            })
            .collect(),
    })
}

/// Upsample a subsampled chroma plane to full resolution by nearest-neighbour
/// (block) replication: the sample at chroma coordinate `(cx, cy)` fills the
/// `dx`×`dy` block of output pixels whose top-left is `(cx*dx, cy*dy)`. For a
/// (0, 0)-origin image this reproduces OpenJPEG's `sycc420_to_rgb` /
/// `sycc422_to_rgb` chroma selection exactly (same replicated Cb/Cr fed to each
/// output pixel), including odd trailing rows/columns, because `cw = ceil(w/dx)`
/// and `ch = ceil(h/dy)` keep every `x/dx < cw` and `y/dy < ch`.
fn upsample_chroma_nearest(
    src: &[i32],
    cw: usize,
    ch: usize,
    full_width: usize,
    full_height: usize,
    dx: usize,
    dy: usize,
) -> Vec<i32> {
    debug_assert_eq!(src.len(), cw * ch);
    let mut out = vec![0i32; full_width * full_height];
    for y in 0..full_height {
        let cy = (y / dy).min(ch.saturating_sub(1));
        let src_row = &src[cy * cw..cy * cw + cw];
        let out_row = &mut out[y * full_width..y * full_width + full_width];
        for (x, dst) in out_row.iter_mut().enumerate() {
            let cx = (x / dx).min(cw.saturating_sub(1));
            *dst = src_row[cx];
        }
    }
    out
}

/// In-place inverse sYCC→sRGB on three level-shifted planes (Y, Cb, Cr →
/// R, G, B), ITU-R BT.601 full range with the chroma centred at `2^(prec-1)`.
fn sycc_to_rgb_in_place(planes: &mut [Vec<i32>], precision: u8) {
    let offset = 1i32 << (precision.saturating_sub(1));
    let max_sample = (1i32 << precision) - 1;
    let [y_plane, cb_plane, cr_plane, ..] = planes else {
        return;
    };
    let n = y_plane.len().min(cb_plane.len()).min(cr_plane.len());
    let mut i = 0usize;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if PRIMITIVES.kernel == Kernel::Avx2 {
        // SAFETY: `Kernel::Avx2` is only selected after runtime AVX2 detection.
        i = unsafe {
            sycc_avx2::sycc_to_rgb_in_place_prefix(
                &mut y_plane[..n],
                &mut cb_plane[..n],
                &mut cr_plane[..n],
                offset,
                max_sample,
            )
        };
    }
    while i < n {
        // Match OpenJPEG's `sycc_to_rgb` bit-for-bit (src/bin/common/color.c):
        // integer luma with the chroma term cast `(int)` (truncation toward
        // zero) using the exact coefficients 1.402 / 0.344 / 0.714 / 1.772, then
        // clamped to [0, 2^prec - 1]. Round-to-nearest or the more precise
        // 0.344136/0.714136 constants would diverge from the reference by 1-2
        // codes at chroma-heavy pixels.
        let y = y_plane[i];
        let cb = cb_plane[i] - offset;
        let cr = cr_plane[i] - offset;
        let r = y + (1.402 * cr as f32) as i32;
        let g = y - (0.344 * cb as f32 + 0.714 * cr as f32) as i32;
        let b = y + (1.772 * cb as f32) as i32;
        y_plane[i] = r.clamp(0, max_sample);
        cb_plane[i] = g.clamp(0, max_sample);
        cr_plane[i] = b.clamp(0, max_sample);
        i += 1;
    }
}

/// Reconstruct a 4-component CMYK image. Each plane is reconstructed like a
/// grayscale component; if the stream signals MCT, the inverse color transform
/// is applied to the first three components (K passes through), matching
/// OpenJPEG. The consumer interleaves the four planes as C/M/Y/K.
/// Reconstruct the MCT colour components (the leading `tiles`, contiguous from
/// component 0) to finalized, precision-clamped `i32` output planes: inverse DWT
/// under the shared COD transform, then the inverse colour transform (RCT/ICT)
/// when signalled. A COC transform override on a colour component is rejected at
/// parse time, so these components always share a transform and a single
/// dispatch is correct.
fn reconstruct_color_planes_finalized(
    header: &CodestreamHeader,
    tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<Vec<i32>>> {
    let apply_mct = header.cod.use_mct && tiles.len() == 3;
    Ok(match header.cod.transform {
        WaveletTransform::Reversible53 => {
            let mut planes = Vec::with_capacity(tiles.len());
            for tile in tiles {
                planes.push(reconstruct_reversible_53_tile_centered(
                    header, tile, pool, stats,
                )?);
            }
            if apply_mct {
                let start = stats.start();
                inverse_rct_centered(&mut planes)?;
                record_mct_time(stats, start);
            }
            let start = stats.start();
            let output = planes
                .into_iter()
                .enumerate()
                .map(|(index, plane)| {
                    finalize_i32_samples(plane, header.siz.components[index].precision)
                })
                .collect();
            record_finalize_time(stats, start);
            output
        }
        WaveletTransform::Irreversible97 => {
            let mut planes = Vec::with_capacity(tiles.len());
            for tile in tiles {
                planes.push(reconstruct_irreversible_97_tile_centered(
                    header, tile, pool, stats,
                )?);
            }
            if apply_mct {
                let start = stats.start();
                inverse_ict_centered(&mut planes)?;
                record_mct_time(stats, start);
            }
            let start = stats.start();
            let output = planes
                .into_iter()
                .enumerate()
                .map(|(index, plane)| {
                    finalize_f32_samples_with_pool(
                        plane,
                        header.siz.components[index].precision,
                        pool,
                    )
                })
                .collect();
            record_finalize_time(stats, start);
            output
        }
    })
}

/// Reconstruct one auxiliary (non-MCT) component to a finalized `i32` output
/// plane under its own, possibly COC-overridden, transform — e.g. a CMYK K
/// channel that a COC codes with 5/3 while the colour components stay 9/7.
fn reconstruct_aux_component_finalized(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<i32>> {
    let component = tile.component;
    let precision = header.siz.components[component].precision;
    Ok(match header.transform_for(component) {
        WaveletTransform::Irreversible97 => {
            let centered = reconstruct_irreversible_97_tile_centered(header, tile, pool, stats)?;
            finalize_f32_samples_with_pool(centered, precision, pool)
        }
        WaveletTransform::Reversible53 => {
            let centered = reconstruct_reversible_53_tile_centered(header, tile, pool, stats)?;
            finalize_i32_samples(centered, precision)
        }
    })
}

fn reconstruct_cmyk_image(
    header: &CodestreamHeader,
    mut tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    if tiles.len() != 4 || header.siz.components.len() != 4 {
        return Err(invalid("CMYK JP2 must decode exactly four components"));
    }
    tiles.sort_by_key(|tile| tile.component);
    for (idx, tile) in tiles.iter().enumerate() {
        if tile.component != idx {
            return Err(invalid("decoded CMYK components are not contiguous"));
        }
    }

    // Reconstruct all four planes in the centered domain first. If the stream
    // signals MCT, the color transform applies to the first three components
    // (K passes through), exactly as for a 3-component image — so it must run
    // before finalize, like `reconstruct_srgb_image`.
    // Components 0-2 are the MCT colour planes (uniform transform); component 3
    // (K) is auxiliary and may carry a COC transform override, so reconstruct it
    // independently. `tiles` is sorted ascending, so the last is component 3.
    let width = tiles
        .first()
        .map_or(header.siz.width, |tile| tile.width as u32);
    let height = tiles
        .first()
        .map_or(header.siz.height, |tile| tile.height as u32);
    let k_tile = tiles
        .pop()
        .ok_or_else(|| invalid("CMYK JP2 must decode exactly four components"))?;
    let mut planes = reconstruct_color_planes_finalized(header, tiles, pool, stats)?;
    planes.push(reconstruct_aux_component_finalized(
        header, k_tile, pool, stats,
    )?);
    stats.update(|stats| {
        stats.output_pixels = stats
            .output_pixels
            .saturating_add(planes.iter().map(|plane| plane.len() as u64).sum::<u64>());
    });
    Ok(Image {
        width,
        height,
        colorspace: ColorSpace::Cmyk,
        components: planes
            .into_iter()
            .enumerate()
            .map(|(idx, data)| {
                let component = header.siz.components[idx];
                Component {
                    data,
                    width,
                    height,
                    precision: u32::from(component.precision),
                    signed: component.signed,
                    dx: u32::from(component.dx),
                    dy: u32::from(component.dy),
                }
            })
            .collect(),
    })
}

/// Reconstruct a grayscale image that may carry a trailing `cdef` opacity
/// plane (Gray+alpha, `ihdr` component count 2).
///
/// The single colour plane takes the normal grayscale path; the alpha plane is
/// reconstructed independently under its own transform (no colour transform)
/// and appended, exactly like a CMYK `K` plane or an sRGB alpha plane.
fn reconstruct_grayscale_image_with_alpha(
    header: &CodestreamHeader,
    mut tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    tiles.sort_by_key(|tile| tile.component);
    for (idx, tile) in tiles.iter().enumerate() {
        if tile.component != idx {
            return Err(invalid("decoded grayscale components are not contiguous"));
        }
    }
    let alpha_tile = if tiles.len() == 2 { tiles.pop() } else { None };
    let gray = tiles
        .pop()
        .ok_or_else(|| invalid("missing decoded grayscale component"))?;
    let mut image = reconstruct_grayscale_image_with_pool(header, gray, pool, stats)?;
    if let Some(alpha) = alpha_tile {
        let plane = reconstruct_aux_component_finalized(header, alpha, pool, stats)?;
        let component = header
            .siz
            .components
            .get(1)
            .ok_or_else(|| invalid("missing alpha component header"))?;
        image.components.push(Component {
            data: plane,
            width: image.width,
            height: image.height,
            precision: u32::from(component.precision),
            signed: component.signed,
            dx: u32::from(component.dx),
            dy: u32::from(component.dy),
        });
    }
    Ok(image)
}

#[allow(dead_code)]
pub(crate) fn reconstruct_grayscale_image(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    reconstruct_grayscale_image_with_pool(header, tile, &super::Jp2BufferPool::disabled(), stats)
}

fn reconstruct_grayscale_image_with_pool(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    let component = header
        .siz
        .components
        .first()
        .ok_or_else(|| invalid("missing decoded component header"))?;
    let is_windowed = matches!(
        tile.plane,
        CoefficientPlane::WindowedInteger(_) | CoefficientPlane::WindowedReal(_)
    );
    let width = if is_windowed {
        tile.width
    } else {
        usize::try_from(header.siz.width).map_err(|_| invalid("decoded width exceeds usize"))?
    };
    let height = if is_windowed {
        tile.height
    } else {
        usize::try_from(header.siz.height).map_err(|_| invalid("decoded height exceeds usize"))?
    };
    if tile.component != 0 || tile.width != width || tile.height != height {
        return Err(invalid(
            "decoded coefficient tile dimensions do not match SIZ",
        ));
    }

    let samples = match header.transform_for(0) {
        WaveletTransform::Reversible53 => {
            let centered = reconstruct_reversible_53_tile_centered(header, tile, pool, stats)?;
            let start = stats.start();
            let output = finalize_i32_samples(centered, component.precision);
            record_finalize_time(stats, start);
            output
        }
        WaveletTransform::Irreversible97 => {
            let centered = reconstruct_irreversible_97_tile_centered(header, tile, pool, stats)?;
            let start = stats.start();
            let output = finalize_f32_samples_with_pool(centered, component.precision, pool);
            record_finalize_time(stats, start);
            output
        }
    };
    stats.update(|stats| {
        stats.output_pixels = stats.output_pixels.saturating_add(samples.len() as u64);
    });

    let out_w = width as u32;
    let out_h = height as u32;
    Ok(Image {
        width: out_w,
        height: out_h,
        colorspace: ColorSpace::Gray,
        components: vec![Component {
            data: samples,
            width: out_w,
            height: out_h,
            precision: u32::from(component.precision),
            signed: component.signed,
            dx: u32::from(component.dx),
            dy: u32::from(component.dy),
        }],
    })
}

/// How reconstructed colour (and optional alpha) planes are interleaved into
/// the packed destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PackedLayout {
    /// Planes in natural order: Gray, RGB, RGBA, CMYK, GrayA.
    Sequential,
    /// R, G, B, constant 255 (opaque pad; no alpha plane required).
    Rgbx,
    /// B, G, R, A — A is the opacity plane when present, otherwise 255.
    Bgra,
}

impl PackedLayout {
    pub(crate) fn from_format(format: super::DecodeOutputFormat) -> Self {
        match format {
            super::DecodeOutputFormat::Rgbx8 => Self::Rgbx,
            super::DecodeOutputFormat::Bgra8 => Self::Bgra,
            _ => Self::Sequential,
        }
    }
}

/// Destination for packed reconstruction: a rectangle inside a strided buffer.
///
/// Pixel `(source_x + x, source_y + y)` of the reconstructed tile is written
/// at canvas pixel `(origin_x + x, origin_y + y)`. A full-tile write uses zero
/// source offsets; ROI decode uses a clipped source rectangle while retaining
/// the full reconstructed planes required by the current whole-tile IDWT.
#[derive(Debug)]
pub(crate) struct PackedWriteTarget<'a> {
    pub data: &'a mut [u8],
    pub stride: usize,
    pub channels: usize,
    pub origin_x: usize,
    pub origin_y: usize,
    pub source_x: usize,
    pub source_y: usize,
    pub width: usize,
    pub height: usize,
    pub layout: PackedLayout,
}

impl PackedWriteTarget<'_> {
    fn validate(&self) -> Result<()> {
        if self.channels == 0 || self.width == 0 || self.height == 0 {
            return Err(invalid("packed write target has zero extent"));
        }
        let origin_bytes = self
            .origin_x
            .checked_mul(self.channels)
            .ok_or_else(|| invalid("packed write origin overflow"))?;
        let row_bytes = self
            .width
            .checked_mul(self.channels)
            .ok_or_else(|| invalid("packed write row overflow"))?;
        let end_bytes = origin_bytes
            .checked_add(row_bytes)
            .ok_or_else(|| invalid("packed write stride overflow"))?;
        if self.stride < end_bytes {
            return Err(invalid(format!(
                "packed write stride {} too small for origin_x={} width={} channels={}",
                self.stride, self.origin_x, self.width, self.channels
            )));
        }
        let last_row = self
            .origin_y
            .checked_add(self.height - 1)
            .ok_or_else(|| invalid("packed write height overflow"))?;
        let need_len = last_row
            .checked_mul(self.stride)
            .and_then(|offset| offset.checked_add(end_bytes))
            .ok_or_else(|| invalid("packed write buffer size overflow"))?;
        if self.data.len() < need_len {
            return Err(invalid(format!(
                "packed write buffer len {} < required {need_len}",
                self.data.len()
            )));
        }
        Ok(())
    }

    #[inline]
    fn pixel_offset(&self, x: usize, y: usize) -> usize {
        (self.origin_y + y) * self.stride + (self.origin_x + x) * self.channels
    }

    #[inline]
    fn source_index(&self, x: usize, y: usize, source_stride: usize) -> usize {
        (self.source_y + y) * source_stride + self.source_x + x
    }
}

/// Reconstruct packed samples into an existing strided buffer rectangle.
///
/// `workers` is the request's worker budget; at one, nothing here spawns Rayon
/// work (see `for_each_chunk_mut`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_packed_u8_into(
    header: &CodestreamHeader,
    colorspace: ColorSpace,
    channels: usize,
    colour_channels: usize,
    layout: PackedLayout,
    tiles: Vec<DecodedTileCoefficients>,
    target: PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    let mut s97 = Vec::new();
    let mut s53 = Vec::new();
    reconstruct_packed_u8_with_scratches_into(
        header,
        colorspace,
        channels,
        colour_channels,
        layout,
        tiles,
        None,
        target,
        workers,
        pool,
        cancel,
        SynthScratches {
            s97: &mut s97,
            s53: &mut s53,
        },
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_packed_u8_with_scratches_into(
    header: &CodestreamHeader,
    colorspace: ColorSpace,
    channels: usize,
    colour_channels: usize,
    layout: PackedLayout,
    tiles: Vec<DecodedTileCoefficients>,
    aux_u8: Option<&[u8]>,
    target: PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    mut scratches: SynthScratches<'_>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    target.validate()?;
    if target.channels != channels || target.layout != layout {
        return Err(invalid("packed write target channels/layout mismatch"));
    }
    let source_width = header.siz.width as usize;
    let source_height = header.siz.height as usize;
    let source_x1 = target
        .source_x
        .checked_add(target.width)
        .ok_or_else(|| invalid("packed write source width overflow"))?;
    let source_y1 = target
        .source_y
        .checked_add(target.height)
        .ok_or_else(|| invalid("packed write source height overflow"))?;
    if source_x1 > source_width || source_y1 > source_height {
        return Err(invalid(
            "packed write source rectangle exceeds reduced tile SIZ",
        ));
    }
    match colorspace {
        ColorSpace::Gray if channels == 1 => reconstruct_grayscale_u8_into(
            header,
            tiles,
            target,
            workers,
            pool,
            cancel,
            scratches,
            stats,
        ),
        ColorSpace::Gray | ColorSpace::Srgb | ColorSpace::Cmyk => reconstruct_interleaved_u8_into(
            header,
            colorspace,
            channels,
            colour_channels,
            layout,
            tiles,
            aux_u8,
            target,
            workers,
            pool,
            cancel,
            scratches,
            stats,
        ),
        ColorSpace::YCbCr => reconstruct_sycc_packed_into(
            header,
            channels,
            layout,
            tiles,
            target,
            workers,
            pool,
            cancel,
            &mut scratches,
            stats,
        ),
        other => Err(invalid(format!(
            "unsupported packed output colorspace: {other:?}"
        ))),
    }
}

/// Reconstruct a single component directly into `dst_channel` of
/// `target` (`0 <= dst_channel < target.channels`), streaming row bands out of
/// the synthesis ring so only one component's subbands reside in memory at once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_component_channel_u8_into(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    dst_channel: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    scratches: SynthScratches<'_>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    target.validate()?;
    let comp_idx = tile.component;
    let component = header
        .siz
        .components
        .get(comp_idx)
        .ok_or_else(|| invalid("missing decoded component header"))?;
    let is_windowed = matches!(
        tile.plane,
        CoefficientPlane::WindowedInteger(_) | CoefficientPlane::WindowedReal(_)
    );
    let width = if is_windowed {
        tile.width
    } else {
        header.siz.width as usize
    };
    let height = if is_windowed {
        tile.height
    } else {
        header.siz.height as usize
    };
    if tile.width != width
        || tile.height != height
        || (is_windowed && (target.width != width || target.height != height))
        || dst_channel >= target.channels
    {
        return Err(invalid("component channel write geometry mismatch"));
    }
    let levels = header.cod.decomposition_levels;
    let common_even = levels >= 1 && use_common_even_dwt(header);
    let channels = target.channels;
    let (w, sx, sy) = (target.width, target.source_x, target.source_y);
    let (x0, stride) = (target.origin_x, target.stride);

    let start = stats.start();
    match header.transform_for(comp_idx) {
        WaveletTransform::Reversible53
            if common_even && i32_lifting_is_safe(tile.max_abs, levels, false) =>
        {
            let kernel = PRIMITIVES.kernel;
            let dwt_start = stats.start();
            let prefix = build_prefix_53_with_workers(tile, levels, kernel, workers, pool, stats)?;
            record_dwt_time(stats, dwt_start);
            stats.update(|s| {
                s.reconstructed_pixels = s
                    .reconstructed_pixels
                    .saturating_add((width * height) as u64);
            });
            let shift = 1i32 << (component.precision - 1);
            let max_sample = ((1i32 << component.precision) - 1) as u32;
            let band_res = for_each_row_band_cancellable_cached(
                target,
                workers,
                1,
                cancel,
                scratches.s53,
                LevelSynth53Scratch::new,
                |first_row, band, scratch| {
                    let mut synth =
                        prefix.final_level_with_scratch(kernel, sy + first_row, &mut scratch[0]);
                    for out in band.chunks_mut(stride) {
                        let row = synth.next_row();
                        scatter_gray_row_i32(
                            &mut out[x0 * channels..(x0 + w) * channels],
                            channels,
                            dst_channel,
                            &row[sx..sx + w],
                            shift,
                            max_sample,
                        );
                    }
                },
            );
            prefix.recycle(pool);
            band_res?;
        }
        WaveletTransform::Reversible53 => {
            let centered = reconstruct_reversible_53_tile_centered(header, tile, pool, stats)?;
            let shift = 1i32 << (component.precision - 1);
            let max_sample = ((1i32 << component.precision) - 1) as u32;
            let band_res = for_each_row_band_cancellable(
                target,
                workers,
                cancel,
                || (),
                |first_row, band, ()| {
                    for (row, out) in band.chunks_mut(stride).enumerate() {
                        let source = (sy + first_row + row) * width + sx;
                        scatter_gray_row_i32(
                            &mut out[x0 * channels..(x0 + w) * channels],
                            channels,
                            dst_channel,
                            &centered[source..source + w],
                            shift,
                            max_sample,
                        );
                    }
                },
            );
            pool.park_i32(centered);
            band_res?;
        }
        WaveletTransform::Irreversible97 if common_even => {
            let kernel = PRIMITIVES.kernel;
            let dwt_start = stats.start();
            let prefix = build_prefix_97_with_workers(tile, levels, kernel, workers, pool, stats)?;
            record_dwt_time(stats, dwt_start);
            stats.update(|s| {
                s.reconstructed_pixels = s
                    .reconstructed_pixels
                    .saturating_add((width * height) as u64);
            });
            let shift = (1u32 << (component.precision - 1)) as f32;
            let max_sample = (1u32 << component.precision) - 1;
            let band_res = for_each_row_band_cancellable_cached(
                target,
                workers,
                1,
                cancel,
                scratches.s97,
                LevelSynthScratch::new,
                |first_row, band, scratch| {
                    let mut synth =
                        prefix.final_level_with_scratch(kernel, sy + first_row, &mut scratch[0]);
                    for out in band.chunks_mut(stride) {
                        let row = synth.next_row();
                        scatter_gray_row_f32(
                            &mut out[x0 * channels..(x0 + w) * channels],
                            channels,
                            dst_channel,
                            &row[sx..sx + w],
                            shift,
                            max_sample,
                        );
                    }
                },
            );
            prefix.recycle(pool);
            band_res?;
        }
        WaveletTransform::Irreversible97 => {
            let centered = reconstruct_irreversible_97_tile_centered(header, tile, pool, stats)?;
            let shift = (1u32 << (component.precision - 1)) as f32;
            let max_sample = (1u32 << component.precision) - 1;
            let band_res = for_each_row_band_cancellable(
                target,
                workers,
                cancel,
                || (),
                |first_row, band, ()| {
                    for (row, out) in band.chunks_mut(stride).enumerate() {
                        let source = (sy + first_row + row) * width + sx;
                        scatter_gray_row_f32(
                            &mut out[x0 * channels..(x0 + w) * channels],
                            channels,
                            dst_channel,
                            &centered[source..source + w],
                            shift,
                            max_sample,
                        );
                    }
                },
            );
            pool.park_f32(centered);
            band_res?;
        }
    }
    record_finalize_time(stats, start);
    Ok(())
}

#[inline]
fn scatter_gray_row_i32(
    out: &mut [u8],
    channels: usize,
    dst_channel: usize,
    row: &[i32],
    shift: i32,
    max_sample: u32,
) {
    if max_sample == 255 {
        for (px, &sample) in out.chunks_exact_mut(channels).zip(row) {
            px[dst_channel] = sample.saturating_add(shift).clamp(0, 255) as u8;
        }
    } else {
        for (px, &sample) in out.chunks_exact_mut(channels).zip(row) {
            let v = sample.saturating_add(shift).clamp(0, max_sample as i32) as u32;
            px[dst_channel] = scale_unsigned_to_u8(v, max_sample);
        }
    }
}

#[inline]
fn scatter_gray_row_f32(
    out: &mut [u8],
    channels: usize,
    dst_channel: usize,
    row: &[f32],
    shift: f32,
    max_sample: u32,
) {
    if max_sample == 255 {
        for (px, &sample) in out.chunks_exact_mut(channels).zip(row) {
            px[dst_channel] = (sample + shift + 0.5).clamp(0.0, 255.0) as u8;
        }
    } else {
        for (px, &sample) in out.chunks_exact_mut(channels).zip(row) {
            let v = (sample + shift + 0.5).clamp(0.0, max_sample as f32) as u32;
            px[dst_channel] = scale_unsigned_to_u8(v, max_sample);
        }
    }
}

fn reconstruct_grayscale_u8_into(
    header: &CodestreamHeader,
    mut tiles: Vec<DecodedTileCoefficients>,
    mut target: PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    scratches: SynthScratches<'_>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    tiles.sort_by_key(|tile| tile.component);
    tiles.truncate(1);
    if tiles.len() != 1 {
        return Err(invalid("Gray8 output requires at least one component"));
    }
    let tile = tiles.remove(0);
    let component = header
        .siz
        .components
        .first()
        .ok_or_else(|| invalid("missing decoded component header"))?;
    let is_windowed = matches!(
        tile.plane,
        CoefficientPlane::WindowedInteger(_) | CoefficientPlane::WindowedReal(_)
    );
    let width = if is_windowed {
        tile.width
    } else {
        header.siz.width as usize
    };
    let height = if is_windowed {
        tile.height
    } else {
        header.siz.height as usize
    };
    if tile.component != 0
        || tile.width != width
        || tile.height != height
        || (is_windowed && (target.width != width || target.height != height))
    {
        return Err(invalid(
            "decoded coefficient tile dimensions do not match reduced SIZ",
        ));
    }
    if target.channels != 1 {
        return Err(invalid("gray packed write target size/channels mismatch"));
    }

    let start = stats.start();
    let levels = header.cod.decomposition_levels;
    match header.transform_for(0) {
        WaveletTransform::Reversible53
            if levels >= 1
                && use_common_even_dwt(header)
                && i32_lifting_is_safe(tile.max_abs, levels, false) =>
        {
            reconstruct_gray_53_fused_plane_into(
                header,
                tile,
                width,
                height,
                component.precision,
                &mut target,
                workers,
                pool,
                cancel,
                scratches.s53,
                stats,
            )?;
        }
        WaveletTransform::Reversible53 => {
            let centered = reconstruct_reversible_53_tile_centered(header, tile, pool, stats)?;
            let shift = 1i32 << (component.precision - 1);
            let max_sample = (1i32 << component.precision) - 1;
            write_gray_plane_i32(
                &centered,
                width,
                shift,
                max_sample as u32,
                &mut target,
                workers,
            );
            pool.park_i32(centered);
        }
        WaveletTransform::Irreversible97 if levels >= 1 && use_common_even_dwt(header) => {
            reconstruct_gray_97_fused_plane_into(
                header,
                tile,
                width,
                height,
                component.precision,
                &mut target,
                workers,
                pool,
                cancel,
                scratches.s97,
                stats,
            )?;
        }
        WaveletTransform::Irreversible97 => {
            let centered = reconstruct_irreversible_97_tile_centered(header, tile, pool, stats)?;
            let shift = (1u32 << (component.precision - 1)) as f32;
            let max_sample = (1u32 << component.precision) - 1;
            write_gray_plane_f32(&centered, width, shift, max_sample, &mut target, workers);
            pool.park_f32(centered);
        }
    }
    record_finalize_time(stats, start);
    stats.update(|stats| {
        stats.output_pixels = stats
            .output_pixels
            .saturating_add((target.width * target.height) as u64);
    });
    Ok(())
}

/// Run `job(first_row, band)` over the rows of the target rectangle, split
/// into bands of whole rows: `band` starts at the target row `first_row` and
/// its rows are `target.stride` bytes apart. With a worker budget above one
/// and an image large enough to pay for it the bands run across the decode
/// executor; otherwise there is one band, on the calling thread. Each row is
/// a pure function of its position, so the bytes do not depend on the split.
fn for_each_row_band_cancellable_cached<S: Send>(
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    scratches_per_worker: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    cached: &mut Vec<S>,
    init_scratch: impl Fn() -> S + Copy,
    job: impl Fn(usize, &mut [u8], &mut [S]) + Send + Sync,
) -> Result<()> {
    let stride = target.stride;
    let rows = target.height;
    let start = target.origin_y * stride;
    let end = (start + rows * stride).min(target.data.len());
    let parallel = workers > 1 && target.width * rows >= FUSED_PACK_PARALLEL_SAMPLES;
    let (rows_per_band, workers) = if parallel {
        (rows.div_ceil(workers * 2).max(16), workers)
    } else {
        (rows, 1)
    };
    for_each_chunk_budgeted_cached(
        &mut target.data[start..end],
        rows_per_band * stride,
        workers,
        scratches_per_worker,
        cancel,
        cached,
        init_scratch,
        |band, chunk, scratch| job(band * rows_per_band, chunk, scratch),
    )
}

fn for_each_row_band_cancellable<S>(
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    init_scratch: impl Fn() -> S + Send + Sync,
    job: impl Fn(usize, &mut [u8], &mut S) + Send + Sync,
) -> Result<()> {
    let stride = target.stride;
    let rows = target.height;
    let start = target.origin_y * stride;
    let end = (start + rows * stride).min(target.data.len());
    let parallel = workers > 1 && target.width * rows >= FUSED_PACK_PARALLEL_SAMPLES;
    let (rows_per_band, workers) = if parallel {
        (rows.div_ceil(workers * 2).max(16), workers)
    } else {
        (rows, 1)
    };
    for_each_chunk_budgeted(
        &mut target.data[start..end],
        rows_per_band * stride,
        workers,
        cancel,
        init_scratch,
        |band, chunk, scratch| job(band * rows_per_band, chunk, scratch),
    )
}

fn for_each_row_band(
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    job: impl Fn(usize, &mut [u8]) + Send + Sync,
) {
    let _ = for_each_row_band_cancellable(
        target,
        workers,
        None,
        || (),
        |first_row, chunk, ()| job(first_row, chunk),
    );
}

/// Builds the colour planes' synthesis prefixes one after another so each
/// is timed into `stats`, checking for cancellation before each one; a
/// cancellation recycles the prefixes already built.
fn build_prefixes_97_timed(
    colour_tiles: Vec<DecodedTileCoefficients>,
    levels: u8,
    kernel: Kernel,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<SynthesisPrefix>> {
    let mut prefixes: Vec<SynthesisPrefix> = Vec::with_capacity(3);
    for tile in colour_tiles {
        if cancel.is_some_and(|f| f()) {
            for p in prefixes {
                p.recycle(pool);
            }
            return Err(Jp2LamError::Cancelled);
        }
        prefixes.push(build_prefix_97(tile, levels, kernel, pool, stats)?);
    }
    Ok(prefixes)
}

fn build_prefix_97(
    tile: DecodedTileCoefficients,
    levels: u8,
    kernel: Kernel,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<SynthesisPrefix> {
    build_prefix_97_with_workers(tile, levels, kernel, 1, pool, stats)
}

fn build_prefix_97_with_workers(
    tile: DecodedTileCoefficients,
    levels: u8,
    kernel: Kernel,
    workers: usize,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<SynthesisPrefix> {
    let (w, h) = (tile.width, tile.height);
    Ok(match tile.plane {
        CoefficientPlane::SplitReal(split) => {
            let timing_enabled = stats.is_enabled();
            let mut timing = timing_enabled.then(crate::dwt::InverseDwtTiming::default);
            let p = if workers <= 1 {
                crate::dwt::inverse_97_2d_even_but_last_split_with_pool(
                    split,
                    levels,
                    kernel,
                    timing.as_mut(),
                    pool,
                )
            } else {
                SynthesisPrefix::from_split_with_pool_workers(
                    split,
                    levels,
                    kernel,
                    timing.as_mut(),
                    pool,
                    workers,
                )
            };
            if let Some(timing) = timing {
                record_dwt_breakdown(stats, timing);
            }
            p
        }
        CoefficientPlane::WindowedReal(win) => {
            if stats.is_enabled() {
                let mut timing = crate::dwt::InverseDwtTiming::default();
                let p = crate::dwt::inverse_97_2d_even_but_last_windowed_with_pool(
                    win,
                    levels,
                    kernel,
                    Some(&mut timing),
                    pool,
                );
                record_dwt_breakdown(stats, timing);
                p
            } else {
                crate::dwt::inverse_97_2d_even_but_last_windowed_with_pool(
                    win, levels, kernel, None, pool,
                )
            }
        }
        CoefficientPlane::Real(data) => {
            if stats.is_enabled() {
                let mut timing = crate::dwt::InverseDwtTiming::default();
                let p = crate::dwt::inverse_97_2d_even_but_last_with_pool(
                    data,
                    w,
                    h,
                    levels,
                    kernel,
                    Some(&mut timing),
                    pool,
                );
                record_dwt_breakdown(stats, timing);
                p
            } else {
                crate::dwt::inverse_97_2d_even_but_last_with_pool(
                    data, w, h, levels, kernel, None, pool,
                )
            }
        }
        CoefficientPlane::Integer(_)
        | CoefficientPlane::SplitInteger(_)
        | CoefficientPlane::WindowedInteger(_) => {
            return Err(invalid(
                "irreversible reconstruction requested for a reversible coefficient plane",
            ));
        }
    })
}

/// Builds the colour planes' synthesis prefixes one after another so each
/// is timed into `stats`, checking for cancellation before each one; a
/// cancellation recycles the prefixes already built.
fn build_prefixes_53_timed(
    colour_tiles: Vec<DecodedTileCoefficients>,
    levels: u8,
    kernel: Kernel,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<SynthesisPrefix53>> {
    let mut prefixes: Vec<SynthesisPrefix53> = Vec::with_capacity(3);
    for tile in colour_tiles {
        if cancel.is_some_and(|f| f()) {
            for p in prefixes {
                p.recycle(pool);
            }
            return Err(Jp2LamError::Cancelled);
        }
        prefixes.push(build_prefix_53(tile, levels, kernel, pool, stats)?);
    }
    Ok(prefixes)
}

fn build_prefix_53(
    tile: DecodedTileCoefficients,
    levels: u8,
    kernel: Kernel,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<SynthesisPrefix53> {
    build_prefix_53_with_workers(tile, levels, kernel, 1, pool, stats)
}

fn build_prefix_53_with_workers(
    tile: DecodedTileCoefficients,
    levels: u8,
    kernel: Kernel,
    workers: usize,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<SynthesisPrefix53> {
    let (w, h) = (tile.width, tile.height);
    Ok(match tile.plane {
        CoefficientPlane::SplitInteger(split) => {
            let timing_enabled = stats.is_enabled();
            let mut timing = timing_enabled.then(crate::dwt::InverseDwtTiming::default);
            let p = if workers <= 1 {
                crate::dwt::inverse_53_2d_even_but_last_split_with_pool(
                    split,
                    levels,
                    kernel,
                    timing.as_mut(),
                    pool,
                )
            } else {
                SynthesisPrefix53::from_split_with_pool_workers(
                    split,
                    levels,
                    kernel,
                    timing.as_mut(),
                    pool,
                    workers,
                )
            };
            if let Some(timing) = timing {
                record_dwt_breakdown(stats, timing);
            }
            p
        }
        CoefficientPlane::WindowedInteger(win) => {
            if stats.is_enabled() {
                let mut timing = crate::dwt::InverseDwtTiming::default();
                let p = crate::dwt::inverse_53_2d_even_but_last_windowed_with_pool(
                    win,
                    levels,
                    kernel,
                    Some(&mut timing),
                    pool,
                );
                record_dwt_breakdown(stats, timing);
                p
            } else {
                crate::dwt::inverse_53_2d_even_but_last_windowed_with_pool(
                    win, levels, kernel, None, pool,
                )
            }
        }
        CoefficientPlane::Integer(data) => {
            if stats.is_enabled() {
                let mut timing = crate::dwt::InverseDwtTiming::default();
                let p = crate::dwt::inverse_53_2d_even_but_last_with_pool(
                    data,
                    w,
                    h,
                    levels,
                    kernel,
                    Some(&mut timing),
                    pool,
                );
                record_dwt_breakdown(stats, timing);
                p
            } else {
                crate::dwt::inverse_53_2d_even_but_last_with_pool(
                    data, w, h, levels, kernel, None, pool,
                )
            }
        }
        CoefficientPlane::Real(_)
        | CoefficientPlane::SplitReal(_)
        | CoefficientPlane::WindowedReal(_) => {
            return Err(invalid(
                "reversible reconstruction requested for an irreversible coefficient plane",
            ));
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_gray_97_fused_plane_into(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    width: usize,
    height: usize,
    precision: u8,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    cached: &mut Vec<LevelSynthScratch>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    let levels = header.cod.decomposition_levels;
    let kernel = PRIMITIVES.kernel;
    let dwt_start = stats.start();
    let prefix = build_prefix_97_with_workers(tile, levels, kernel, workers, pool, stats)?;
    record_dwt_time(stats, dwt_start);
    stats.update(|stats| {
        stats.reconstructed_pixels = stats
            .reconstructed_pixels
            .saturating_add((width * height) as u64);
    });

    let shift = (1u32 << (precision - 1)) as f32;
    let max_sample = (1u32 << precision) - 1;
    let (w, sx, sy) = (target.width, target.source_x, target.source_y);
    let (x0, stride) = (target.origin_x, target.stride);
    let res = for_each_row_band_cancellable_cached(
        target,
        workers,
        1,
        cancel,
        cached,
        LevelSynthScratch::new,
        |first_row, band, scratch| {
            let mut synth = prefix.final_level_with_scratch(kernel, sy + first_row, &mut scratch[0]);
            for out in band.chunks_mut(stride) {
                let row = synth.next_row();
                finalize_gray_row_f32(&mut out[x0..x0 + w], &row[sx..sx + w], shift, max_sample);
            }
        },
    );
    prefix.recycle(pool);
    res
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_gray_53_fused_plane_into(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    width: usize,
    height: usize,
    precision: u8,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    cached: &mut Vec<LevelSynth53Scratch>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    if header.quant_for(tile.component).style != QuantizationStyle::NoQuantization {
        return Err(invalid(
            "reversible 5/3 reconstruction expects no quantization",
        ));
    }
    let levels = header.cod.decomposition_levels;
    let kernel = PRIMITIVES.kernel;
    let dwt_start = stats.start();
    let prefix = build_prefix_53_with_workers(tile, levels, kernel, workers, pool, stats)?;
    record_dwt_time(stats, dwt_start);
    stats.update(|stats| {
        stats.reconstructed_pixels = stats
            .reconstructed_pixels
            .saturating_add((width * height) as u64);
    });

    let shift = 1i32 << (precision - 1);
    let max_sample = ((1i32 << precision) - 1) as u32;
    let (w, sx, sy) = (target.width, target.source_x, target.source_y);
    let (x0, stride) = (target.origin_x, target.stride);
    let res = for_each_row_band_cancellable_cached(
        target,
        workers,
        1,
        cancel,
        cached,
        LevelSynth53Scratch::new,
        |first_row, band, scratch| {
            let mut synth = prefix.final_level_with_scratch(kernel, sy + first_row, &mut scratch[0]);
            for out in band.chunks_mut(stride) {
                let row = synth.next_row();
                finalize_gray_row_i32(&mut out[x0..x0 + w], &row[sx..sx + w], shift, max_sample);
            }
        },
    );
    prefix.recycle(pool);
    res
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_gray_97_fused_into(
    header: &CodestreamHeader,
    data: Vec<f32>,
    width: usize,
    height: usize,
    precision: u8,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    let mut cached = Vec::new();
    reconstruct_gray_97_fused_plane_into(
        header,
        DecodedTileCoefficients {
            component: 0,
            width,
            height,
            max_abs: 0,
            plane: CoefficientPlane::Real(data),
        },
        width,
        height,
        precision,
        target,
        workers,
        &super::Jp2BufferPool::disabled(),
        None,
        &mut cached,
        stats,
    )
}

/// Level-shift, round and clamp one row of centred 9/7 samples to bytes.
/// Eight-bit components, nearly every image, need no rescaling, and that
/// loop is kept free of the general case so the compiler vectorises it.
#[inline]
pub(crate) fn finalize_gray_row_f32(out: &mut [u8], row: &[f32], shift: f32, max_sample: u32) {
    if max_sample == 255 {
        let mut i = 0usize;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if PRIMITIVES.kernel == Kernel::Avx2 {
            // SAFETY: `Kernel::Avx2` is only selected after runtime AVX2 detection.
            i = unsafe { gray_avx2::finalize_gray_row_f32_prefix(out, row, shift) };
        }
        #[cfg(target_arch = "aarch64")]
        if PRIMITIVES.kernel == Kernel::Neon {
            i = crate::simd::neon::finalize_gray_row_f32_prefix(out, row, shift);
        }
        for (dst, &sample) in out[i..].iter_mut().zip(&row[i..]) {
            *dst = (sample + shift + 0.5).clamp(0.0, 255.0) as u8;
        }
    } else {
        for (dst, &sample) in out.iter_mut().zip(row) {
            let value = (sample + shift + 0.5).clamp(0.0, max_sample as f32) as u32;
            *dst = scale_unsigned_to_u8(value, max_sample);
        }
    }
}

/// [`finalize_gray_row_f32`] for centred 5/3 samples.
#[inline]
pub(crate) fn finalize_gray_row_i32(out: &mut [u8], row: &[i32], shift: i32, max_sample: u32) {
    if max_sample == 255 {
        let mut i = 0usize;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if PRIMITIVES.kernel == Kernel::Avx2 {
            // SAFETY: `Kernel::Avx2` is only selected after runtime AVX2 detection.
            i = unsafe { gray_avx2::finalize_gray_row_i32_prefix(out, row, shift) };
        }
        #[cfg(target_arch = "aarch64")]
        if PRIMITIVES.kernel == Kernel::Neon {
            i = crate::simd::neon::finalize_gray_row_i32_prefix(out, row, shift);
        }
        for (dst, &sample) in out[i..].iter_mut().zip(&row[i..]) {
            *dst = sample.saturating_add(shift).clamp(0, 255) as u8;
        }
    } else {
        for (dst, &sample) in out.iter_mut().zip(row) {
            let value = sample.saturating_add(shift).clamp(0, max_sample as i32) as u32;
            *dst = scale_unsigned_to_u8(value, max_sample);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod gray_avx2 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn finalize_gray_row_f32_prefix(
        out: &mut [u8],
        row: &[f32],
        shift: f32,
    ) -> usize {
        let n = out.len().min(row.len());
        let count = n & !31;
        if count == 0 {
            return 0;
        }
        let v_add = _mm256_set1_ps(shift + 0.5);
        let v_zero = _mm256_setzero_ps();
        let v_max = _mm256_set1_ps(255.0);
        let mut i = 0usize;
        while i < count {
            // SAFETY: `i + 32 <= count <= n <= row.len(), out.len()`.
            unsafe {
                let f0 = _mm256_loadu_ps(row.as_ptr().add(i));
                let f1 = _mm256_loadu_ps(row.as_ptr().add(i + 8));
                let f2 = _mm256_loadu_ps(row.as_ptr().add(i + 16));
                let f3 = _mm256_loadu_ps(row.as_ptr().add(i + 24));
                let c0 = _mm256_cvttps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_add_ps(f0, v_add), v_zero),
                    v_max,
                ));
                let c1 = _mm256_cvttps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_add_ps(f1, v_add), v_zero),
                    v_max,
                ));
                let c2 = _mm256_cvttps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_add_ps(f2, v_add), v_zero),
                    v_max,
                ));
                let c3 = _mm256_cvttps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_add_ps(f3, v_add), v_zero),
                    v_max,
                ));
                let p0 = _mm256_permute4x64_epi64(_mm256_packus_epi32(c0, c1), 0xD8);
                let p1 = _mm256_permute4x64_epi64(_mm256_packus_epi32(c2, c3), 0xD8);
                let bytes = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
                _mm256_storeu_si256(out.as_mut_ptr().add(i).cast::<__m256i>(), bytes);
            }
            i += 32;
        }
        count
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn finalize_gray_row_i32_prefix(
        out: &mut [u8],
        row: &[i32],
        shift: i32,
    ) -> usize {
        let n = out.len().min(row.len());
        let count = n & !31;
        if count == 0 {
            return 0;
        }
        let v_min_pre = _mm256_set1_epi32(-shift);
        let v_max_pre = _mm256_set1_epi32(255 - shift);
        let v_shift = _mm256_set1_epi32(shift);
        let clamp_shift = |v: __m256i| -> __m256i {
            _mm256_add_epi32(
                _mm256_max_epi32(_mm256_min_epi32(v, v_max_pre), v_min_pre),
                v_shift,
            )
        };
        let mut i = 0usize;
        while i < count {
            // SAFETY: `i + 32 <= count <= n <= row.len(), out.len()`.
            unsafe {
                let s0 = clamp_shift(_mm256_loadu_si256(row.as_ptr().add(i).cast::<__m256i>()));
                let s1 =
                    clamp_shift(_mm256_loadu_si256(row.as_ptr().add(i + 8).cast::<__m256i>()));
                let s2 =
                    clamp_shift(_mm256_loadu_si256(row.as_ptr().add(i + 16).cast::<__m256i>()));
                let s3 =
                    clamp_shift(_mm256_loadu_si256(row.as_ptr().add(i + 24).cast::<__m256i>()));
                let p0 = _mm256_permute4x64_epi64(_mm256_packus_epi32(s0, s1), 0xD8);
                let p1 = _mm256_permute4x64_epi64(_mm256_packus_epi32(s2, s3), 0xD8);
                let bytes = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
                _mm256_storeu_si256(out.as_mut_ptr().add(i).cast::<__m256i>(), bytes);
            }
            i += 32;
        }
        count
    }
}

fn write_gray_plane_i32(
    samples: &[i32],
    source_width: usize,
    shift: i32,
    max_sample: u32,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
) {
    let (w, sx, sy) = (target.width, target.source_x, target.source_y);
    let (x0, stride) = (target.origin_x, target.stride);
    for_each_row_band(target, workers, |first_row, band| {
        for (row, out) in band.chunks_mut(stride).enumerate() {
            let source = (sy + first_row + row) * source_width + sx;
            finalize_gray_row_i32(
                &mut out[x0..x0 + w],
                &samples[source..source + w],
                shift,
                max_sample,
            );
        }
    });
}

fn write_gray_plane_f32(
    samples: &[f32],
    source_width: usize,
    shift: f32,
    max_sample: u32,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
) {
    let (w, sx, sy) = (target.width, target.source_x, target.source_y);
    let (x0, stride) = (target.origin_x, target.stride);
    for_each_row_band(target, workers, |first_row, band| {
        for (row, out) in band.chunks_mut(stride).enumerate() {
            let source = (sy + first_row + row) * source_width + sx;
            finalize_gray_row_f32(
                &mut out[x0..x0 + w],
                &samples[source..source + w],
                shift,
                max_sample,
            );
        }
    });
}

/// Writes the pixel at `index` of the decoded planes into `data` at `off`
/// in the given packed layout.
#[inline]
fn write_packed_pixel(
    data: &mut [u8],
    off: usize,
    component_u8: &[Vec<u8>],
    index: usize,
    layout: PackedLayout,
) {
    match layout {
        PackedLayout::Sequential => {
            for (ci, plane) in component_u8.iter().enumerate() {
                data[off + ci] = plane[index];
            }
        }
        PackedLayout::Rgbx => {
            data[off] = component_u8[0][index];
            data[off + 1] = component_u8[1][index];
            data[off + 2] = component_u8[2][index];
            data[off + 3] = 255;
        }
        PackedLayout::Bgra => {
            let a = if component_u8.len() > 3 {
                component_u8[3][index]
            } else {
                255
            };
            data[off] = component_u8[2][index];
            data[off + 1] = component_u8[1][index];
            data[off + 2] = component_u8[0][index];
            data[off + 3] = a;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_interleaved_u8_into(
    header: &CodestreamHeader,
    colorspace: ColorSpace,
    channels: usize,
    colour_channels: usize,
    layout: PackedLayout,
    mut tiles: Vec<DecodedTileCoefficients>,
    aux_u8: Option<&[u8]>,
    mut target: PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    scratches: SynthScratches<'_>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    let decoded = header.siz.components.len();
    let keep = match layout {
        PackedLayout::Rgbx => colour_channels,
        PackedLayout::Bgra => decoded.min(colour_channels + 1),
        PackedLayout::Sequential => channels.min(decoded),
    };
    let expected_tiles = if aux_u8.is_some() {
        colour_channels
    } else {
        keep
    };
    if !matches!(channels, 2 | 3 | 4) || tiles.len() < expected_tiles || decoded < colour_channels {
        return Err(invalid(format!(
            "{colorspace:?} packed output needs ≥{colour_channels} colour components of {decoded} decoded (channels={channels})"
        )));
    }
    tiles.sort_by_key(|tile| tile.component);
    tiles.truncate(expected_tiles);
    if tiles
        .iter()
        .enumerate()
        .any(|(index, tile)| tile.component != index)
    {
        return Err(invalid(
            "decoded packed-output components are not contiguous",
        ));
    }
    let source_width = header.siz.width as usize;
    let is_windowed = tiles.first().is_some_and(|t| {
        matches!(
            t.plane,
            CoefficientPlane::WindowedInteger(_) | CoefficientPlane::WindowedReal(_)
        )
    });
    let plane_w = if is_windowed {
        tiles[0].width
    } else {
        source_width
    };
    let plane_h = if is_windowed {
        tiles[0].height
    } else {
        header.siz.height as usize
    };
    let pixel_count = plane_w * plane_h;
    let colour_count = colour_channels.min(tiles.len());

    if can_fuse_packed(header, colour_count, keep, layout, channels) {
        return reconstruct_fused_packed_into(
            header,
            channels,
            colour_count,
            layout,
            tiles,
            aux_u8,
            pixel_count,
            &mut target,
            workers,
            pool,
            cancel,
            scratches,
            stats,
        );
    }

    let mut tiles_iter = tiles.into_iter();
    let colour_tiles: Vec<DecodedTileCoefficients> =
        tiles_iter.by_ref().take(colour_count).collect();
    let mut component_u8 = reconstruct_colour_u8(header, colour_tiles, pool, stats)?;
    if let Some(alpha) = aux_u8 {
        component_u8.push(alpha.to_vec());
    } else {
        for tile in tiles_iter {
            component_u8.push(reconstruct_aux_component_u8(header, tile, pool, stats)?);
        }
    }

    let start = stats.start();
    let w = target.width;
    let h = target.height;
    for y in 0..h {
        for x in 0..w {
            let index = target.source_index(x, y, plane_w);
            let off = target.pixel_offset(x, y);
            write_packed_pixel(target.data, off, &component_u8, index, layout);
        }
    }
    record_finalize_time(stats, start);
    stats.update(|stats| {
        stats.output_pixels = stats
            .output_pixels
            .saturating_add((target.width * target.height) as u64);
    });
    Ok(())
}

/// True when the layout is one of the fused RGB-family packers (including
/// optional single auxiliary plane) with supported component bit depths.
fn can_fuse_packed(
    header: &CodestreamHeader,
    colour_count: usize,
    kept: usize,
    layout: PackedLayout,
    channels: usize,
) -> bool {
    if colour_count != 3 || !matches!(channels, 3 | 4) {
        return false;
    }
    if kept > colour_count + 1 {
        return false;
    }
    match layout {
        PackedLayout::Sequential if channels == 4 && kept < 4 => {
            return false;
        }
        PackedLayout::Sequential | PackedLayout::Rgbx | PackedLayout::Bgra => {}
    }
    header
        .siz
        .components
        .iter()
        .take(kept)
        .all(|c| (1..=31).contains(&c.precision))
}

/// Reconstructs the colour planes of the unfused 9/7 path, checking for
/// cancellation before each one; a cancellation parks the planes already
/// built.
fn reconstruct_97_colour_planes(
    header: &CodestreamHeader,
    colour_tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<Vec<f32>>> {
    let mut planes = Vec::with_capacity(3);
    for tile in colour_tiles {
        if cancel.is_some_and(|f| f()) {
            for plane in planes {
                pool.park_f32(plane);
            }
            return Err(Jp2LamError::Cancelled);
        }
        planes.push(reconstruct_irreversible_97_tile_centered(
            header, tile, pool, stats,
        )?);
    }
    Ok(planes)
}

/// Reconstructs the colour planes of the unfused 5/3 path, checking for
/// cancellation before each one; a cancellation parks the planes already
/// built.
fn reconstruct_53_colour_planes(
    header: &CodestreamHeader,
    colour_tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<Vec<i32>>> {
    let mut planes = Vec::with_capacity(3);
    for tile in colour_tiles {
        if cancel.is_some_and(|f| f()) {
            for plane in planes {
                pool.park_i32(plane);
            }
            return Err(Jp2LamError::Cancelled);
        }
        planes.push(reconstruct_reversible_53_tile_centered(
            header, tile, pool, stats,
        )?);
    }
    Ok(planes)
}

/// Inverse DWT → fused inverse MCT (if any) + level-shift + pack into the
/// destination layout without allocating full per-component u8 planes.
#[allow(clippy::too_many_arguments)]
fn reconstruct_fused_packed_into(
    header: &CodestreamHeader,
    channels: usize,
    colour_count: usize,
    layout: PackedLayout,
    tiles: Vec<DecodedTileCoefficients>,
    predecoded_aux: Option<&[u8]>,
    pixel_count: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    scratches: SynthScratches<'_>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    debug_assert_eq!(colour_count, 3);
    let apply_mct = header.cod.use_mct && colour_count == 3;
    let mut tiles_iter = tiles.into_iter();
    let colour_tiles: Vec<DecodedTileCoefficients> =
        tiles_iter.by_ref().take(colour_count).collect();
    let aux_tile = tiles_iter.next();
    let is_windowed = colour_tiles.first().is_some_and(|t| {
        matches!(
            t.plane,
            CoefficientPlane::WindowedInteger(_) | CoefficientPlane::WindowedReal(_)
        )
    });
    let plane_width = if is_windowed {
        target.width
    } else {
        header.siz.width as usize
    };
    let precisions = [
        header.siz.components[0].precision,
        header.siz.components[1].precision,
        header.siz.components[2].precision,
    ];

    match header.cod.transform {
        WaveletTransform::Irreversible97 => {
            if cancel.is_some_and(|f| f()) {
                return Err(Jp2LamError::Cancelled);
            }
            let owned_aux = match (predecoded_aux, aux_tile) {
                (Some(_), _) => None,
                (None, Some(tile)) => Some(reconstruct_aux_component_u8(header, tile, pool, stats)?),
                (None, None) => None,
            };
            let aux_slice = predecoded_aux.or(owned_aux.as_deref());
            if fused_final_level_applies(header, &colour_tiles, pixel_count, target) {
                return reconstruct_irreversible_97_fused_pack(
                    header,
                    colour_tiles,
                    aux_slice,
                    apply_mct,
                    precisions,
                    layout,
                    channels,
                    target,
                    workers,
                    pool,
                    cancel,
                    scratches.s97,
                    stats,
                );
            }
            let planes = reconstruct_97_colour_planes(header, colour_tiles, pool, cancel, stats)?;
            let start = stats.start();
            let res = fuse_pack_f32_precisions_cancellable(
                &planes[0],
                &planes[1],
                &planes[2],
                aux_slice,
                apply_mct,
                precisions,
                layout,
                channels,
                pixel_count,
                plane_width,
                target,
                workers,
                cancel,
            );
            for plane in planes {
                pool.park_f32(plane);
            }
            res?;
            record_finalize_time(stats, start);
        }
        WaveletTransform::Reversible53 => {
            if cancel.is_some_and(|f| f()) {
                return Err(Jp2LamError::Cancelled);
            }
            let owned_aux = match (predecoded_aux, aux_tile) {
                (Some(_), _) => None,
                (None, Some(tile)) => Some(reconstruct_aux_component_u8(header, tile, pool, stats)?),
                (None, None) => None,
            };
            let aux_slice = predecoded_aux.or(owned_aux.as_deref());
            if fused_final_level_53_applies(header, &colour_tiles, pixel_count, target, apply_mct) {
                return reconstruct_reversible_53_fused_pack(
                    header,
                    colour_tiles,
                    aux_slice,
                    apply_mct,
                    precisions,
                    layout,
                    channels,
                    target,
                    workers,
                    pool,
                    cancel,
                    scratches.s53,
                    stats,
                );
            }
            let planes = reconstruct_53_colour_planes(header, colour_tiles, pool, cancel, stats)?;
            let start = stats.start();
            let res = fuse_pack_i32_precisions_cancellable(
                &planes[0],
                &planes[1],
                &planes[2],
                aux_slice,
                apply_mct,
                precisions,
                layout,
                channels,
                pixel_count,
                plane_width,
                target,
                workers,
                cancel,
            );
            for plane in planes {
                pool.park_i32(plane);
            }
            res?;
            record_finalize_time(stats, start);
        }
    }

    stats.update(|stats| {
        stats.output_pixels = stats
            .output_pixels
            .saturating_add((target.width * target.height) as u64);
    });
    Ok(())
}

/// AVX2 row packer: eight pixels per step through the same operation
/// sequence as [`pack_row_f32`]'s `wide` path (IEEE single multiplies and
/// adds in the same order, no fused multiply-add since only `avx2` is
/// enabled, saturating clamp, truncation), then the RGB(A) bytes are built
/// in 32-bit lanes and stored with a byte shuffle. Bit-identical to the
/// scalar path.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod pack_avx2 {
    use super::{PackRowParams, PackedLayout};
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// Pack as many leading pixels as the layout allows in groups of eight
    /// and return how many were packed; the caller finishes the tail.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn pack_row_prefix(
        y: &[f32],
        cb: &[f32],
        cr: &[f32],
        aux: Option<&[u8]>,
        params: PackRowParams,
        out: &mut [u8],
    ) -> usize {
        let width = y.len();
        let channels = params.channels;
        debug_assert!(cb.len() == width && cr.len() == width && out.len() == width * channels);
        if let Some(aux) = aux {
            debug_assert_eq!(aux.len(), width);
        }
        enum Mode {
            Rgb,
            Rgba,
            Rgbx,
            Bgra,
        }
        // Packed RGB stores 16 bytes per four pixels (twelve used), so the
        // last group needs ten pixels of row left to stay inside `out`.
        let (mode, count) = match (params.layout, channels) {
            (PackedLayout::Sequential, 3) => (
                Mode::Rgb,
                if width >= 10 {
                    ((width - 10) / 8 + 1) * 8
                } else {
                    0
                },
            ),
            (PackedLayout::Sequential, 4) => (Mode::Rgba, width & !7),
            (PackedLayout::Rgbx, 4) => (Mode::Rgbx, width & !7),
            (PackedLayout::Bgra, 4) => (Mode::Bgra, width & !7),
            _ => return 0,
        };
        if count == 0 {
            return 0;
        }
        let c_r = _mm256_set1_ps(1.402f32);
        let c_g1 = _mm256_set1_ps(0.344_13f32);
        let c_g2 = _mm256_set1_ps(0.714_14f32);
        let c_b = _mm256_set1_ps(1.772f32);
        let shift = _mm256_set1_ps(128.0);
        let half = _mm256_set1_ps(0.5);
        let zero = _mm256_setzero_ps();
        let max = _mm256_set1_ps(255.0);
        let opaque = _mm256_set1_epi32(0xff << 24);
        #[rustfmt::skip]
        let rgb_shuffle = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        );
        let finalize = |v: __m256| -> __m256i {
            let v = _mm256_add_ps(_mm256_add_ps(v, shift), half);
            _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(v, zero), max))
        };
        let mut x = 0usize;
        while x < count {
            // SAFETY: `x + 8 <= count <= width` and the slices are `width`
            // long; the stores below stay inside `out` by the `count`
            // derivation above.
            let (yy, cbb, crr) = unsafe {
                (
                    _mm256_loadu_ps(y.as_ptr().add(x)),
                    _mm256_loadu_ps(cb.as_ptr().add(x)),
                    _mm256_loadu_ps(cr.as_ptr().add(x)),
                )
            };
            let (r, g, b) = if params.apply_ict {
                (
                    _mm256_add_ps(yy, _mm256_mul_ps(c_r, crr)),
                    _mm256_sub_ps(
                        _mm256_sub_ps(yy, _mm256_mul_ps(c_g1, cbb)),
                        _mm256_mul_ps(c_g2, crr),
                    ),
                    _mm256_add_ps(yy, _mm256_mul_ps(c_b, cbb)),
                )
            } else {
                (yy, cbb, crr)
            };
            let r = finalize(r);
            let g = finalize(g);
            let b = finalize(b);
            let alpha = || -> __m256i {
                match aux {
                    Some(aux) => {
                        // SAFETY: `x + 8 <= width == aux.len()`.
                        let bytes =
                            unsafe { _mm_loadl_epi64(aux.as_ptr().add(x) as *const __m128i) };
                        _mm256_slli_epi32(_mm256_cvtepu8_epi32(bytes), 24)
                    }
                    None => opaque,
                }
            };
            let g8 = _mm256_slli_epi32(g, 8);
            match mode {
                Mode::Rgb => {
                    let px = _mm256_or_si256(_mm256_or_si256(r, g8), _mm256_slli_epi32(b, 16));
                    let packed = _mm256_shuffle_epi8(px, rgb_shuffle);
                    // SAFETY: `3 * x + 28 <= 3 * width` by the `count` bound.
                    unsafe {
                        let dst = out.as_mut_ptr().add(3 * x);
                        _mm_storeu_si128(dst as *mut __m128i, _mm256_castsi256_si128(packed));
                        _mm_storeu_si128(
                            dst.add(12) as *mut __m128i,
                            _mm256_extracti128_si256(packed, 1),
                        );
                    }
                }
                Mode::Rgba => {
                    let px = _mm256_or_si256(
                        _mm256_or_si256(r, g8),
                        _mm256_or_si256(_mm256_slli_epi32(b, 16), alpha()),
                    );
                    // SAFETY: `4 * x + 32 <= 4 * width`.
                    unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x) as *mut __m256i, px) };
                }
                Mode::Rgbx => {
                    let px = _mm256_or_si256(
                        _mm256_or_si256(r, g8),
                        _mm256_or_si256(_mm256_slli_epi32(b, 16), opaque),
                    );
                    // SAFETY: `4 * x + 32 <= 4 * width`.
                    unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x) as *mut __m256i, px) };
                }
                Mode::Bgra => {
                    let px = _mm256_or_si256(
                        _mm256_or_si256(b, g8),
                        _mm256_or_si256(_mm256_slli_epi32(r, 16), alpha()),
                    );
                    // SAFETY: `4 * x + 32 <= 4 * width`.
                    unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x) as *mut __m256i, px) };
                }
            }
            x += 8;
        }
        count
    }
}

#[inline]
fn finalize_centered_f32_u8(sample: f32) -> u8 {
    // Matches `centered_f32_to_u8` for precision 8: floor(x + 0.5) via +0.5 then trunc.
    (sample + 128.0 + 0.5).clamp(0.0, 255.0) as u32 as u8
}

#[inline]
fn finalize_centered_i32_u8(sample: i32) -> u8 {
    sample.saturating_add(128).clamp(0, 255) as u8
}

#[inline]
pub(crate) fn store_rgb_layout(
    out: &mut [u8],
    layout: PackedLayout,
    channels: usize,
    r: u8,
    g: u8,
    b: u8,
    a: u8,
) {
    match layout {
        PackedLayout::Sequential if channels == 3 => {
            out[0] = r;
            out[1] = g;
            out[2] = b;
        }
        PackedLayout::Sequential if channels == 4 => {
            out[0] = r;
            out[1] = g;
            out[2] = b;
            out[3] = a;
        }
        PackedLayout::Rgbx => {
            out[0] = r;
            out[1] = g;
            out[2] = b;
            out[3] = 255;
        }
        PackedLayout::Bgra => {
            out[0] = b;
            out[1] = g;
            out[2] = r;
            out[3] = a;
        }
        _ => {
            // Defensive: write as many leading RGB bytes as the channel count allows.
            if !out.is_empty() {
                out[0] = r;
            }
            if out.len() > 1 {
                out[1] = g;
            }
            if out.len() > 2 {
                out[2] = b;
            }
            if out.len() > 3 {
                out[3] = a;
            }
        }
    }
}

fn ict_rgb_f32(y: f32, cb: f32, cr: f32) -> (u8, u8, u8) {
    let rf = y + 1.402f32 * cr;
    let gf = y - 0.344_13f32 * cb - 0.714_14f32 * cr;
    let bf = y + 1.772f32 * cb;
    (
        finalize_centered_f32_u8(rf),
        finalize_centered_f32_u8(gf),
        finalize_centered_f32_u8(bf),
    )
}

fn rct_rgb_i32(y: i32, db: i32, dr: i32) -> (u8, u8, u8) {
    let g = y - ((db + dr) >> 2);
    let r = dr + g;
    let b = db + g;
    (
        finalize_centered_i32_u8(r),
        finalize_centered_i32_u8(g),
        finalize_centered_i32_u8(b),
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn fuse_pack_f32_into(
    y: &[f32],
    cb: &[f32],
    cr: &[f32],
    aux: Option<&[u8]>,
    apply_ict: bool,
    layout: PackedLayout,
    channels: usize,
    pixel_count: usize,
    plane_width: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
) -> Result<()> {
    fuse_pack_f32_into_cancellable(
        y,
        cb,
        cr,
        aux,
        apply_ict,
        layout,
        channels,
        pixel_count,
        plane_width,
        target,
        workers,
        None,
    )
}

pub(crate) fn pack_row_f32_scaled(
    y: &[f32],
    cb: &[f32],
    cr: &[f32],
    aux: Option<&[u8]>,
    apply_ict: bool,
    precisions: [u8; 3],
    layout: PackedLayout,
    channels: usize,
    out: &mut [u8],
) {
    let shift0 = (1u32 << (precisions[0] - 1)) as f32;
    let max0 = (1u32 << precisions[0]) - 1;
    let shift1 = (1u32 << (precisions[1] - 1)) as f32;
    let max1 = (1u32 << precisions[1]) - 1;
    let shift2 = (1u32 << (precisions[2] - 1)) as f32;
    let max2 = (1u32 << precisions[2]) - 1;
    for x in 0..y.len() {
        let (rf, gf, bf) = if apply_ict {
            (
                y[x] + 1.402f32 * cr[x],
                y[x] - 0.344_13f32 * cb[x] - 0.714_14f32 * cr[x],
                y[x] + 1.772f32 * cb[x],
            )
        } else {
            (y[x], cb[x], cr[x])
        };
        let r = scale_unsigned_to_u8(
            (rf + shift0 + 0.5).clamp(0.0, max0 as f32) as u32,
            max0,
        );
        let g = scale_unsigned_to_u8(
            (gf + shift1 + 0.5).clamp(0.0, max1 as f32) as u32,
            max1,
        );
        let b = scale_unsigned_to_u8(
            (bf + shift2 + 0.5).clamp(0.0, max2 as f32) as u32,
            max2,
        );
        let a = aux.map_or(255, |p| p[x]);
        store_rgb_layout(
            &mut out[x * channels..(x + 1) * channels],
            layout,
            channels,
            r,
            g,
            b,
            a,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn fuse_pack_f32_precisions_cancellable(
    y: &[f32],
    cb: &[f32],
    cr: &[f32],
    aux: Option<&[u8]>,
    apply_ict: bool,
    precisions: [u8; 3],
    layout: PackedLayout,
    channels: usize,
    pixel_count: usize,
    plane_width: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    if precisions == [8, 8, 8] {
        return fuse_pack_f32_into_cancellable(
            y,
            cb,
            cr,
            aux,
            apply_ict,
            layout,
            channels,
            pixel_count,
            plane_width,
            target,
            workers,
            cancel,
        );
    }
    let w = target.width;
    let h = target.height;
    for py in 0..h {
        if (py & 63) == 0 && cancel.is_some_and(|f| f()) {
            return Err(Jp2LamError::Cancelled);
        }
        let i0 = target.source_index(0, py, plane_width);
        let off = target.pixel_offset(0, py);
        pack_row_f32_scaled(
            &y[i0..i0 + w],
            &cb[i0..i0 + w],
            &cr[i0..i0 + w],
            aux.map(|p| &p[i0..i0 + w]),
            apply_ict,
            precisions,
            layout,
            channels,
            &mut target.data[off..off + w * channels],
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fuse_pack_f32_into_cancellable(
    y: &[f32],
    cb: &[f32],
    cr: &[f32],
    aux: Option<&[u8]>,
    apply_ict: bool,
    layout: PackedLayout,
    channels: usize,
    pixel_count: usize,
    plane_width: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    if y.len() != pixel_count || cb.len() != pixel_count || cr.len() != pixel_count {
        return Err(invalid("fused pack plane length mismatch"));
    }
    if let Some(a) = aux {
        if a.len() != pixel_count {
            return Err(invalid("fused pack alpha length mismatch"));
        }
    }
    let w = target.width;
    let h = target.height;
    let x0 = target.origin_x;
    let sx = target.source_x;
    let sy = target.source_y;
    let stride = target.stride;
    let row = PackRowParams {
        apply_ict,
        layout,
        channels,
        kernel: PRIMITIVES.kernel,
    };

    if w > 0 && h > 0 {
        for_each_row_band_cancellable(target, workers, cancel, || (), |first_row, band, ()| {
            for (k, out_row) in band.chunks_mut(stride).enumerate() {
                let i0 = (sy + first_row + k) * plane_width + sx;
                pack_row_f32(
                    &y[i0..i0 + w],
                    &cb[i0..i0 + w],
                    &cr[i0..i0 + w],
                    aux.map(|p| &p[i0..i0 + w]),
                    row,
                    &mut out_row[x0 * channels..(x0 + w) * channels],
                );
            }
        })?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct PackRowParams {
    pub(crate) apply_ict: bool,
    pub(crate) layout: PackedLayout,
    pub(crate) channels: usize,
    pub(crate) kernel: Kernel,
}

/// Byte interleave of [`pack_row_f32`]'s `wide` path: stores eight finished
/// pixels (`rgb` lanes, alpha from `aux` at columns `x..x + 8`) into `dst` in
/// the packed layout.
#[cfg(feature = "simd")]
#[inline(always)]
fn interleave_eight(
    dst: &mut [u8],
    [r, g, b]: [[i32; 8]; 3],
    aux: Option<&[u8]>,
    x: usize,
    layout: PackedLayout,
    channels: usize,
) {
    match (layout, channels) {
        (PackedLayout::Sequential, 3) => {
            for k in 0..8 {
                dst[3 * k] = r[k] as u8;
                dst[3 * k + 1] = g[k] as u8;
                dst[3 * k + 2] = b[k] as u8;
            }
        }
        (PackedLayout::Sequential, 4) => {
            for k in 0..8 {
                dst[4 * k] = r[k] as u8;
                dst[4 * k + 1] = g[k] as u8;
                dst[4 * k + 2] = b[k] as u8;
                dst[4 * k + 3] = aux.map_or(255, |p| p[x + k]);
            }
        }
        (PackedLayout::Rgbx, _) => {
            for k in 0..8 {
                dst[4 * k] = r[k] as u8;
                dst[4 * k + 1] = g[k] as u8;
                dst[4 * k + 2] = b[k] as u8;
                dst[4 * k + 3] = 255;
            }
        }
        (PackedLayout::Bgra, _) => {
            for k in 0..8 {
                dst[4 * k] = b[k] as u8;
                dst[4 * k + 1] = g[k] as u8;
                dst[4 * k + 2] = r[k] as u8;
                dst[4 * k + 3] = aux.map_or(255, |p| p[x + k]);
            }
        }
        _ => {
            for k in 0..8 {
                store_rgb_layout(
                    &mut dst[k * channels..(k + 1) * channels],
                    layout,
                    channels,
                    r[k] as u8,
                    g[k] as u8,
                    b[k] as u8,
                    aux.map_or(255, |p| p[x + k]),
                );
            }
        }
    }
}

/// Pack one row of centered `f32` colour samples (optionally through the
/// inverse ICT) into `out`, which holds exactly `width * channels` bytes.
///
/// The arithmetic is the scalar [`ict_rgb_f32`] / [`finalize_centered_f32_u8`]
/// sequence, evaluated eight pixels at a time with plain IEEE single
/// multiplies and adds in the same order, so the bytes are identical to the
/// scalar path. Only the final RGB(A) byte interleave is scalar.
pub(crate) fn pack_row_f32(
    y: &[f32],
    cb: &[f32],
    cr: &[f32],
    aux: Option<&[u8]>,
    params: PackRowParams,
    out: &mut [u8],
) {
    let channels = params.channels;
    let width = y.len();
    debug_assert_eq!(out.len(), width * channels);
    let mut x = 0usize;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if params.kernel == Kernel::Avx2 {
        // SAFETY: `Kernel::Avx2` is only selected after runtime detection of
        // AVX2 (`simd::x86`).
        x = unsafe { pack_avx2::pack_row_prefix(y, cb, cr, aux, params, out) };
    }
    #[cfg(target_arch = "aarch64")]
    if params.kernel == Kernel::Neon {
        x = crate::simd::neon::pack_row_f32_prefix(y, cb, cr, aux, params, out);
    }
    #[cfg(feature = "simd")]
    if params.kernel == Kernel::Wide {
        use wide::f32x8;
        let lanes = |s: &[f32]| f32x8::new(s.try_into().expect("8 lanes"));
        let c_r = f32x8::splat(1.402f32);
        let c_g1 = f32x8::splat(0.344_13f32);
        let c_g2 = f32x8::splat(0.714_14f32);
        let c_b = f32x8::splat(1.772f32);
        let shift = f32x8::splat(128.0);
        let half = f32x8::splat(0.5);
        let zero = f32x8::splat(0.0);
        let max = f32x8::splat(255.0);
        // `fast_max`/`fast_min` hand back the second operand on NaN, which is
        // what `f32::clamp` followed by `as u32` yields too (zero).
        let finalize = |v: f32x8| -> [i32; 8] {
            ((v + shift + half).fast_max(zero).fast_min(max))
                .fast_trunc_int()
                .to_array()
        };
        while x + 8 <= width {
            let yy = lanes(&y[x..x + 8]);
            let cbb = lanes(&cb[x..x + 8]);
            let crr = lanes(&cr[x..x + 8]);
            let (r, g, b) = if params.apply_ict {
                (
                    yy + c_r * crr,
                    (yy - c_g1 * cbb) - c_g2 * crr,
                    yy + c_b * cbb,
                )
            } else {
                (yy, cbb, crr)
            };
            let r = finalize(r);
            let g = finalize(g);
            let b = finalize(b);
            let dst = &mut out[x * channels..(x + 8) * channels];
            interleave_eight(dst, [r, g, b], aux, x, params.layout, channels);
            x += 8;
        }
    }
    while x < width {
        let (r, g, b) = if params.apply_ict {
            ict_rgb_f32(y[x], cb[x], cr[x])
        } else {
            (
                finalize_centered_f32_u8(y[x]),
                finalize_centered_f32_u8(cb[x]),
                finalize_centered_f32_u8(cr[x]),
            )
        };
        let a = aux.map_or(255, |p| p[x]);
        store_rgb_layout(
            &mut out[x * channels..(x + 1) * channels],
            params.layout,
            channels,
            r,
            g,
            b,
            a,
        );
        x += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod pack_i32_avx2 {
    use super::{PackRowI32Params, PackedLayout};
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// Pack leading pixels in groups of eight using AVX2 integer RCT + clamp +
    /// byte shuffle, matching [`super::rct_rgb_i32`] and
    /// [`super::finalize_centered_i32_u8`] bit-for-bit.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn pack_row_prefix(
        y: &[i32],
        db: &[i32],
        dr: &[i32],
        aux: Option<&[u8]>,
        params: PackRowI32Params,
        out: &mut [u8],
    ) -> usize {
        let width = y.len();
        let channels = params.channels;
        debug_assert!(db.len() == width && dr.len() == width && out.len() == width * channels);
        if let Some(aux) = aux {
            debug_assert_eq!(aux.len(), width);
        }
        enum Mode {
            Rgb,
            Rgba,
            Rgbx,
            Bgra,
        }
        let (mode, count) = match (params.layout, channels) {
            (PackedLayout::Sequential, 3) => (
                Mode::Rgb,
                if width >= 10 {
                    ((width - 10) / 8 + 1) * 8
                } else {
                    0
                },
            ),
            (PackedLayout::Sequential, 4) => (Mode::Rgba, width & !7),
            (PackedLayout::Rgbx, 4) => (Mode::Rgbx, width & !7),
            (PackedLayout::Bgra, 4) => (Mode::Bgra, width & !7),
            _ => return 0,
        };
        if count == 0 {
            return 0;
        }
        let min_c = _mm256_set1_epi32(-128);
        let max_c = _mm256_set1_epi32(127);
        let shift = _mm256_set1_epi32(128);
        let opaque = _mm256_set1_epi32(0xff << 24);
        #[rustfmt::skip]
        let rgb_shuffle = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        );
        // `v.clamp(-128, 127) + 128 == v.saturating_add(128).clamp(0, 255)` for all `i32`.
        let finalize = |v: __m256i| -> __m256i {
            _mm256_add_epi32(_mm256_min_epi32(_mm256_max_epi32(v, min_c), max_c), shift)
        };
        let mut x = 0usize;
        while x < count {
            // SAFETY: `x + 8 <= count <= width`.
            let (yy, dbv, drv) = unsafe {
                (
                    _mm256_loadu_si256(y.as_ptr().add(x).cast()),
                    _mm256_loadu_si256(db.as_ptr().add(x).cast()),
                    _mm256_loadu_si256(dr.as_ptr().add(x).cast()),
                )
            };
            let (r, g, b) = if params.apply_rct {
                let g = _mm256_sub_epi32(yy, _mm256_srai_epi32(_mm256_add_epi32(dbv, drv), 2));
                (_mm256_add_epi32(drv, g), g, _mm256_add_epi32(dbv, g))
            } else {
                (yy, dbv, drv)
            };
            let r = finalize(r);
            let g = finalize(g);
            let b = finalize(b);
            let alpha = || -> __m256i {
                match aux {
                    Some(aux) => {
                        // SAFETY: `x + 8 <= width == aux.len()`.
                        let bytes = unsafe { _mm_loadl_epi64(aux.as_ptr().add(x).cast()) };
                        _mm256_slli_epi32(_mm256_cvtepu8_epi32(bytes), 24)
                    }
                    None => opaque,
                }
            };
            let g8 = _mm256_slli_epi32(g, 8);
            match mode {
                Mode::Rgb => {
                    let px = _mm256_or_si256(_mm256_or_si256(r, g8), _mm256_slli_epi32(b, 16));
                    let packed = _mm256_shuffle_epi8(px, rgb_shuffle);
                    // SAFETY: `3 * x + 28 <= 3 * width` by `count`.
                    unsafe {
                        let dst = out.as_mut_ptr().add(3 * x);
                        _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(packed));
                        _mm_storeu_si128(dst.add(12).cast(), _mm256_extracti128_si256(packed, 1));
                    }
                }
                Mode::Rgba => {
                    let px = _mm256_or_si256(
                        _mm256_or_si256(r, g8),
                        _mm256_or_si256(_mm256_slli_epi32(b, 16), alpha()),
                    );
                    // SAFETY: `4 * x + 32 <= 4 * width`.
                    unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x).cast(), px) };
                }
                Mode::Rgbx => {
                    let px = _mm256_or_si256(
                        _mm256_or_si256(r, g8),
                        _mm256_or_si256(_mm256_slli_epi32(b, 16), opaque),
                    );
                    // SAFETY: `4 * x + 32 <= 4 * width`.
                    unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x).cast(), px) };
                }
                Mode::Bgra => {
                    let px = _mm256_or_si256(
                        _mm256_or_si256(b, g8),
                        _mm256_or_si256(_mm256_slli_epi32(r, 16), alpha()),
                    );
                    // SAFETY: `4 * x + 32 <= 4 * width`.
                    unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x).cast(), px) };
                }
            }
            x += 8;
        }
        count
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PackRowI32Params {
    pub(crate) apply_rct: bool,
    pub(crate) layout: PackedLayout,
    pub(crate) channels: usize,
    pub(crate) kernel: Kernel,
}

pub(crate) fn pack_row_i32(
    y: &[i32],
    db: &[i32],
    dr: &[i32],
    aux: Option<&[u8]>,
    params: PackRowI32Params,
    out: &mut [u8],
) {
    let channels = params.channels;
    let width = y.len();
    debug_assert_eq!(out.len(), width * channels);
    let mut x = 0usize;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if params.kernel == Kernel::Avx2 {
        // SAFETY: `Kernel::Avx2` is only selected after runtime AVX2 detection.
        x = unsafe { pack_i32_avx2::pack_row_prefix(y, db, dr, aux, params, out) };
    }
    #[cfg(target_arch = "aarch64")]
    if params.kernel == Kernel::Neon {
        x = crate::simd::neon::pack_row_i32_prefix(y, db, dr, aux, params, out);
    }
    while x < width {
        let (r, g, b) = if params.apply_rct {
            rct_rgb_i32(y[x], db[x], dr[x])
        } else {
            (
                finalize_centered_i32_u8(y[x]),
                finalize_centered_i32_u8(db[x]),
                finalize_centered_i32_u8(dr[x]),
            )
        };
        let a = aux.map_or(255, |p| p[x]);
        store_rgb_layout(
            &mut out[x * channels..(x + 1) * channels],
            params.layout,
            channels,
            r,
            g,
            b,
            a,
        );
        x += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn fuse_pack_i32_into(
    y: &[i32],
    db: &[i32],
    dr: &[i32],
    aux: Option<&[u8]>,
    apply_rct: bool,
    layout: PackedLayout,
    channels: usize,
    pixel_count: usize,
    plane_width: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
) -> Result<()> {
    fuse_pack_i32_into_cancellable(
        y,
        db,
        dr,
        aux,
        apply_rct,
        layout,
        channels,
        pixel_count,
        plane_width,
        target,
        workers,
        None,
    )
}

pub(crate) fn pack_row_i32_scaled(
    y: &[i32],
    db: &[i32],
    dr: &[i32],
    aux: Option<&[u8]>,
    apply_rct: bool,
    precisions: [u8; 3],
    layout: PackedLayout,
    channels: usize,
    out: &mut [u8],
) {
    let shift0 = 1i32 << (precisions[0] - 1);
    let max0 = (1i32 << precisions[0]) - 1;
    let shift1 = 1i32 << (precisions[1] - 1);
    let max1 = (1i32 << precisions[1]) - 1;
    let shift2 = 1i32 << (precisions[2] - 1);
    let max2 = (1i32 << precisions[2]) - 1;
    for x in 0..y.len() {
        let (rc, gc, bc) = if apply_rct {
            let g = y[x] - ((db[x] + dr[x]) >> 2);
            (dr[x] + g, g, db[x] + g)
        } else {
            (y[x], db[x], dr[x])
        };
        let r = scale_unsigned_to_u8(rc.saturating_add(shift0).clamp(0, max0) as u32, max0 as u32);
        let g = scale_unsigned_to_u8(gc.saturating_add(shift1).clamp(0, max1) as u32, max1 as u32);
        let b = scale_unsigned_to_u8(bc.saturating_add(shift2).clamp(0, max2) as u32, max2 as u32);
        let a = aux.map_or(255, |p| p[x]);
        store_rgb_layout(
            &mut out[x * channels..(x + 1) * channels],
            layout,
            channels,
            r,
            g,
            b,
            a,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn fuse_pack_i32_precisions_cancellable(
    y: &[i32],
    db: &[i32],
    dr: &[i32],
    aux: Option<&[u8]>,
    apply_rct: bool,
    precisions: [u8; 3],
    layout: PackedLayout,
    channels: usize,
    pixel_count: usize,
    plane_width: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    if precisions == [8, 8, 8] {
        return fuse_pack_i32_into_cancellable(
            y,
            db,
            dr,
            aux,
            apply_rct,
            layout,
            channels,
            pixel_count,
            plane_width,
            target,
            workers,
            cancel,
        );
    }
    let w = target.width;
    let h = target.height;
    for py in 0..h {
        if (py & 63) == 0 && cancel.is_some_and(|f| f()) {
            return Err(Jp2LamError::Cancelled);
        }
        let i0 = target.source_index(0, py, plane_width);
        let off = target.pixel_offset(0, py);
        pack_row_i32_scaled(
            &y[i0..i0 + w],
            &db[i0..i0 + w],
            &dr[i0..i0 + w],
            aux.map(|p| &p[i0..i0 + w]),
            apply_rct,
            precisions,
            layout,
            channels,
            &mut target.data[off..off + w * channels],
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fuse_pack_i32_into_cancellable(
    y: &[i32],
    db: &[i32],
    dr: &[i32],
    aux: Option<&[u8]>,
    apply_rct: bool,
    layout: PackedLayout,
    channels: usize,
    pixel_count: usize,
    plane_width: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<()> {
    if y.len() != pixel_count || db.len() != pixel_count || dr.len() != pixel_count {
        return Err(invalid("fused pack plane length mismatch"));
    }
    if let Some(a) = aux {
        if a.len() != pixel_count {
            return Err(invalid("fused pack alpha length mismatch"));
        }
    }
    let w = target.width;
    let h = target.height;
    let x0 = target.origin_x;
    let sx = target.source_x;
    let sy = target.source_y;
    let stride = target.stride;
    let row = PackRowI32Params {
        apply_rct,
        layout,
        channels,
        kernel: PRIMITIVES.kernel,
    };

    if w > 0 && h > 0 {
        for_each_row_band_cancellable(target, workers, cancel, || (), |first_row, band, ()| {
            for (k, out_row) in band.chunks_mut(stride).enumerate() {
                let i0 = (sy + first_row + k) * plane_width + sx;
                pack_row_i32(
                    &y[i0..i0 + w],
                    &db[i0..i0 + w],
                    &dr[i0..i0 + w],
                    aux.map(|p| &p[i0..i0 + w]),
                    row,
                    &mut out_row[x0 * channels..(x0 + w) * channels],
                );
            }
        })?;
    }
    Ok(())
}

/// 4:2:0 sYCC → packed sRGB without expanding chroma to full resolution.
///
/// Planes are finalized (level-shifted) at native component resolution; chroma
/// is nearest-neighbour sampled at `(x/dx, y/dy)` while applying OpenJPEG's
/// `sycc_to_rgb` integer formula.
enum ChannelRowSource {
    Prefix97 {
        prefix: SynthesisPrefix,
        precision: u8,
        width: usize,
        height: usize,
    },
    Prefix53 {
        prefix: SynthesisPrefix53,
        precision: u8,
        width: usize,
        height: usize,
    },
    FlatF32 {
        data: Vec<f32>,
        precision: u8,
        width: usize,
        height: usize,
    },
    FlatI32 {
        data: Vec<i32>,
        precision: u8,
        width: usize,
        height: usize,
    },
}

impl ChannelRowSource {
    fn from_tile(
        header: &CodestreamHeader,
        tile: DecodedTileCoefficients,
        kernel: Kernel,
        pool: &super::Jp2BufferPool,
        stats: &mut StatsSink<'_>,
    ) -> Result<Self> {
        let comp = tile.component;
        let precision = header.siz.components[comp].precision;
        let levels = header.cod.decomposition_levels;
        let common_even = levels >= 1 && use_common_even_dwt(header);
        match header.transform_for(comp) {
            WaveletTransform::Reversible53
                if common_even && i32_lifting_is_safe(tile.max_abs, levels, false) =>
            {
                let dwt_start = stats.start();
                let prefix = build_prefix_53(tile, levels, kernel, pool, stats)?;
                record_dwt_time(stats, dwt_start);
                let (width, height) = (prefix.width(), prefix.height());
                Ok(Self::Prefix53 {
                    prefix,
                    precision,
                    width,
                    height,
                })
            }
            WaveletTransform::Reversible53 => {
                let (width, height) = (tile.width, tile.height);
                let data = reconstruct_reversible_53_tile_centered(header, tile, pool, stats)?;
                Ok(Self::FlatI32 {
                    data,
                    precision,
                    width,
                    height,
                })
            }
            WaveletTransform::Irreversible97 if common_even => {
                let dwt_start = stats.start();
                let prefix = build_prefix_97(tile, levels, kernel, pool, stats)?;
                record_dwt_time(stats, dwt_start);
                let (width, height) = (prefix.width(), prefix.height());
                Ok(Self::Prefix97 {
                    prefix,
                    precision,
                    width,
                    height,
                })
            }
            WaveletTransform::Irreversible97 => {
                let (width, height) = (tile.width, tile.height);
                let data = reconstruct_irreversible_97_tile_centered(header, tile, pool, stats)?;
                Ok(Self::FlatF32 {
                    data,
                    precision,
                    width,
                    height,
                })
            }
        }
    }

    fn dims(&self) -> (usize, usize) {
        match *self {
            Self::Prefix97 { width, height, .. }
            | Self::Prefix53 { width, height, .. }
            | Self::FlatF32 { width, height, .. }
            | Self::FlatI32 { width, height, .. } => (width, height),
        }
    }

    fn recycle(self, pool: &super::Jp2BufferPool) {
        match self {
            Self::Prefix97 { prefix, .. } => prefix.recycle(pool),
            Self::Prefix53 { prefix, .. } => prefix.recycle(pool),
            Self::FlatF32 { data, .. } => pool.park_f32(data),
            Self::FlatI32 { data, .. } => pool.park_i32(data),
        }
    }
}

enum ChannelRowPull<'a> {
    Synth97 {
        synth: crate::dwt::LevelSynthBorrowed<'a>,
        precision: u8,
    },
    Synth53 {
        synth: crate::dwt::LevelSynth53Borrowed<'a>,
        precision: u8,
    },
    FlatF32 {
        data: &'a [f32],
        precision: u8,
        width: usize,
        row: usize,
    },
    FlatI32 {
        data: &'a [i32],
        precision: u8,
        width: usize,
        row: usize,
    },
}

pub(crate) fn finalize_row_i32_into(src: &[i32], precision: u8, dst: &mut [i32]) {
    let shift = 1i32 << (precision - 1);
    let max_sample = (1i32 << precision) - 1;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s.saturating_add(shift).clamp(0, max_sample);
    }
}

pub(crate) fn finalize_row_f32_into(src: &[f32], precision: u8, dst: &mut [i32]) {
    let shift = (1u32 << (precision - 1)) as f32;
    let max_sample = ((1u32 << precision) - 1) as f32;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (s + shift + 0.5).clamp(0.0, max_sample) as i32;
    }
}

impl<'a> ChannelRowPull<'a> {
    fn new(
        source: &'a ChannelRowSource,
        kernel: Kernel,
        first_row: usize,
        s97: &'a mut crate::dwt::LevelSynthScratch,
        s53: &'a mut crate::dwt::LevelSynth53Scratch,
    ) -> Self {
        match source {
            ChannelRowSource::Prefix97 {
                prefix, precision, ..
            } => Self::Synth97 {
                synth: prefix.final_level_with_scratch(kernel, first_row, s97),
                precision: *precision,
            },
            ChannelRowSource::Prefix53 {
                prefix, precision, ..
            } => Self::Synth53 {
                synth: prefix.final_level_with_scratch(kernel, first_row, s53),
                precision: *precision,
            },
            ChannelRowSource::FlatF32 {
                data,
                precision,
                width,
                ..
            } => Self::FlatF32 {
                data,
                precision: *precision,
                width: *width,
                row: first_row,
            },
            ChannelRowSource::FlatI32 {
                data,
                precision,
                width,
                ..
            } => Self::FlatI32 {
                data,
                precision: *precision,
                width: *width,
                row: first_row,
            },
        }
    }

    fn pull_next_row_into(&mut self, out: &mut [i32]) {
        match self {
            Self::Synth97 { synth, precision } => {
                let row = synth.next_row();
                finalize_row_f32_into(row, *precision, out);
            }
            Self::Synth53 { synth, precision } => {
                let row = synth.next_row();
                finalize_row_i32_into(row, *precision, out);
            }
            Self::FlatF32 {
                data,
                precision,
                width,
                row,
            } => {
                let off = (*row) * (*width);
                *row += 1;
                finalize_row_f32_into(&data[off..off + *width], *precision, out);
            }
            Self::FlatI32 {
                data,
                precision,
                width,
                row,
            } => {
                let off = (*row) * (*width);
                *row += 1;
                finalize_row_i32_into(&data[off..off + *width], *precision, out);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_sycc_row(
    y_row: &[i32],
    cb_row: &[i32],
    cr_row: &[i32],
    source_x: usize,
    dx1: usize,
    cbw: usize,
    offset: i32,
    max_sample: i32,
    channels: usize,
    layout: PackedLayout,
    out: &mut [u8],
) {
    let max_u = max_sample as u32;
    let w = out.len() / channels;
    let mut x = 0usize;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if PRIMITIVES.kernel == Kernel::Avx2 && max_sample == 255 {
        // SAFETY: `Kernel::Avx2` is only selected after runtime AVX2 detection.
        x = unsafe {
            sycc_avx2::write_sycc_row_prefix(
                y_row, cb_row, cr_row, source_x, dx1, cbw, offset, channels, layout, out,
            )
        };
    }
    while x < w {
        let sx = source_x + x;
        let cx = (sx / dx1).min(cbw.saturating_sub(1));
        let yy = y_row[sx];
        let cb = cb_row[cx] - offset;
        let cr = cr_row[cx] - offset;
        let r_i = (yy + (1.402 * cr as f32) as i32).clamp(0, max_sample) as u32;
        let g_i = (yy - (0.344 * cb as f32 + 0.714 * cr as f32) as i32).clamp(0, max_sample) as u32;
        let b_i = (yy + (1.772 * cb as f32) as i32).clamp(0, max_sample) as u32;
        store_rgb_layout(
            &mut out[x * channels..(x + 1) * channels],
            layout,
            channels,
            scale_unsigned_to_u8(r_i, max_u),
            scale_unsigned_to_u8(g_i, max_u),
            scale_unsigned_to_u8(b_i, max_u),
            255,
        );
        x += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sycc_avx2 {
    use super::PackedLayout;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sycc_to_rgb_in_place_prefix(
        y_plane: &mut [i32],
        cb_plane: &mut [i32],
        cr_plane: &mut [i32],
        offset: i32,
        max_sample: i32,
    ) -> usize {
        let n = y_plane.len().min(cb_plane.len()).min(cr_plane.len());
        let count = n & !7;
        if count == 0 {
            return 0;
        }
        let v_off = _mm256_set1_epi32(offset);
        let v_zero = _mm256_setzero_si256();
        let v_max = _mm256_set1_epi32(max_sample);
        let c1402 = _mm256_set1_ps(1.402f32);
        let c0344 = _mm256_set1_ps(0.344f32);
        let c0714 = _mm256_set1_ps(0.714f32);
        let c1772 = _mm256_set1_ps(1.772f32);
        let mut i = 0usize;
        while i < count {
            // SAFETY: `i + 8 <= count <= n` for all three planes.
            unsafe {
                let y = _mm256_loadu_si256(y_plane.as_ptr().add(i).cast::<__m256i>());
                let cb = _mm256_sub_epi32(
                    _mm256_loadu_si256(cb_plane.as_ptr().add(i).cast::<__m256i>()),
                    v_off,
                );
                let cr = _mm256_sub_epi32(
                    _mm256_loadu_si256(cr_plane.as_ptr().add(i).cast::<__m256i>()),
                    v_off,
                );
                let cb_f = _mm256_cvtepi32_ps(cb);
                let cr_f = _mm256_cvtepi32_ps(cr);
                let r_raw = _mm256_add_epi32(y, _mm256_cvttps_epi32(_mm256_mul_ps(c1402, cr_f)));
                let g_sum =
                    _mm256_add_ps(_mm256_mul_ps(c0344, cb_f), _mm256_mul_ps(c0714, cr_f));
                let g_raw = _mm256_sub_epi32(y, _mm256_cvttps_epi32(g_sum));
                let b_raw = _mm256_add_epi32(y, _mm256_cvttps_epi32(_mm256_mul_ps(c1772, cb_f)));
                let r = _mm256_min_epi32(_mm256_max_epi32(r_raw, v_zero), v_max);
                let g = _mm256_min_epi32(_mm256_max_epi32(g_raw, v_zero), v_max);
                let b = _mm256_min_epi32(_mm256_max_epi32(b_raw, v_zero), v_max);
                _mm256_storeu_si256(y_plane.as_mut_ptr().add(i).cast::<__m256i>(), r);
                _mm256_storeu_si256(cb_plane.as_mut_ptr().add(i).cast::<__m256i>(), g);
                _mm256_storeu_si256(cr_plane.as_mut_ptr().add(i).cast::<__m256i>(), b);
            }
            i += 8;
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_sycc_row_prefix(
        y_row: &[i32],
        cb_row: &[i32],
        cr_row: &[i32],
        source_x: usize,
        dx1: usize,
        cbw: usize,
        offset: i32,
        channels: usize,
        layout: PackedLayout,
        out: &mut [u8],
    ) -> usize {
        if cbw == 0 || !matches!(dx1, 1 | 2) || (dx1 == 2 && !source_x.is_multiple_of(2)) {
            return 0;
        }
        let bgra = match (layout, channels) {
            (PackedLayout::Sequential, 3) => false,
            (PackedLayout::Sequential | PackedLayout::Rgbx, 4) => false,
            (PackedLayout::Bgra, 4) => true,
            _ => return 0,
        };
        let w = out.len() / channels;
        let max_y = y_row.len().saturating_sub(source_x);
        let max_c = if dx1 == 1 {
            cbw.min(cb_row.len()).min(cr_row.len()).saturating_sub(source_x)
        } else {
            cbw.min(cb_row.len()).min(cr_row.len()).saturating_sub(source_x / 2) * 2
        };
        let limit = w.min(max_y).min(max_c);
        let count = if channels == 3 {
            if limit >= 10 { ((limit - 10) / 8 + 1) * 8 } else { 0 }
        } else {
            limit & !7
        };
        if count == 0 {
            return 0;
        }
        let v_off = _mm256_set1_epi32(offset);
        let v_zero = _mm256_setzero_si256();
        let v_255 = _mm256_set1_epi32(255);
        let opaque = _mm256_set1_epi32(0xff << 24);
        let c1402 = _mm256_set1_ps(1.402f32);
        let c0344 = _mm256_set1_ps(0.344f32);
        let c0714 = _mm256_set1_ps(0.714f32);
        let c1772 = _mm256_set1_ps(1.772f32);
        #[rustfmt::skip]
        let rgb_shuffle = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        );
        let mut x = 0usize;
        while x < count {
            let sx = source_x + x;
            // SAFETY: `count <= limit <= w, max_y, max_c` and `channels == 3` keeps 28B in bounds.
            unsafe {
                let y = _mm256_loadu_si256(y_row.as_ptr().add(sx).cast::<__m256i>());
                let (cb_raw, cr_raw) = if dx1 == 1 {
                    (
                        _mm256_loadu_si256(cb_row.as_ptr().add(sx).cast::<__m256i>()),
                        _mm256_loadu_si256(cr_row.as_ptr().add(sx).cast::<__m256i>()),
                    )
                } else {
                    let cx = sx / 2;
                    let cb4 = _mm_loadu_si128(cb_row.as_ptr().add(cx).cast::<__m128i>());
                    let cr4 = _mm_loadu_si128(cr_row.as_ptr().add(cx).cast::<__m128i>());
                    (
                        _mm256_set_m128i(_mm_unpackhi_epi32(cb4, cb4), _mm_unpacklo_epi32(cb4, cb4)),
                        _mm256_set_m128i(_mm_unpackhi_epi32(cr4, cr4), _mm_unpacklo_epi32(cr4, cr4)),
                    )
                };
                let cb_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(cb_raw, v_off));
                let cr_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(cr_raw, v_off));
                let r = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_add_epi32(y, _mm256_cvttps_epi32(_mm256_mul_ps(c1402, cr_f))),
                        v_zero,
                    ),
                    v_255,
                );
                let g_sum =
                    _mm256_add_ps(_mm256_mul_ps(c0344, cb_f), _mm256_mul_ps(c0714, cr_f));
                let g = _mm256_min_epi32(
                    _mm256_max_epi32(_mm256_sub_epi32(y, _mm256_cvttps_epi32(g_sum)), v_zero),
                    v_255,
                );
                let b = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_add_epi32(y, _mm256_cvttps_epi32(_mm256_mul_ps(c1772, cb_f))),
                        v_zero,
                    ),
                    v_255,
                );
                let g8 = _mm256_slli_epi32(g, 8);
                if channels == 3 {
                    let px = _mm256_or_si256(_mm256_or_si256(r, g8), _mm256_slli_epi32(b, 16));
                    let packed = _mm256_shuffle_epi8(px, rgb_shuffle);
                    let dst = out.as_mut_ptr().add(3 * x);
                    _mm_storeu_si128(dst.cast::<__m128i>(), _mm256_castsi256_si128(packed));
                    _mm_storeu_si128(
                        dst.add(12).cast::<__m128i>(),
                        _mm256_extracti128_si256(packed, 1),
                    );
                } else {
                    let (c0, c2) = if bgra { (b, r) } else { (r, b) };
                    let px = _mm256_or_si256(
                        _mm256_or_si256(c0, g8),
                        _mm256_or_si256(_mm256_slli_epi32(c2, 16), opaque),
                    );
                    _mm256_storeu_si256(out.as_mut_ptr().add(4 * x).cast::<__m256i>(), px);
                }
            }
            x += 8;
        }
        count
    }
}

/// Streaming sYCC → packed sRGB without full-frame `Vec<i32>` planes or full-res
/// chroma expansion; supports both 8-bit and >8-bit streams and 4:2:0/4:2:2/4:4:4.
#[allow(clippy::too_many_arguments)]
fn reconstruct_sycc_packed_into(
    header: &CodestreamHeader,
    channels: usize,
    layout: PackedLayout,
    mut tiles: Vec<DecodedTileCoefficients>,
    target: PackedWriteTarget<'_>,
    _workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    scratches: &mut SynthScratches<'_>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    if tiles.len() != 3 || header.siz.components.len() != 3 {
        return Err(invalid("sYCC packed output requires three components"));
    }
    if !matches!(channels, 3 | 4) {
        return Err(invalid("sYCC packed output requires RGB-family channels"));
    }
    tiles.sort_by_key(|tile| tile.component);
    for (idx, tile) in tiles.iter().enumerate() {
        if tile.component != idx {
            return Err(invalid("decoded sYCC components are not contiguous"));
        }
    }
    let precision = header.siz.components[0].precision;
    if !(1..=31).contains(&precision) {
        return Err(invalid("sYCC precision out of supported range"));
    }
    let dx1 = usize::from(header.siz.components[1].dx.max(1));
    let dy1 = usize::from(header.siz.components[1].dy.max(1));
    let dx2 = usize::from(header.siz.components[2].dx.max(1));
    let dy2 = usize::from(header.siz.components[2].dy.max(1));
    if dx1 != dx2 || dy1 != dy2 {
        return Err(invalid("sYCC chroma sample factors differ"));
    }
    let full_w = header.siz.width as usize;
    let full_h = header.siz.height as usize;
    let kernel = PRIMITIVES.kernel;
    let [y_tile, cb_tile, cr_tile]: [DecodedTileCoefficients; 3] = tiles
        .try_into()
        .map_err(|_| invalid("sYCC reconstruction expects three colour tiles"))?;
    let is_windowed = matches!(
        y_tile.plane,
        CoefficientPlane::WindowedReal(_) | CoefficientPlane::WindowedInteger(_)
    );
    let expected_w = if is_windowed { target.width } else { full_w };
    let expected_h = if is_windowed { target.height } else { full_h };
    let y_src = ChannelRowSource::from_tile(header, y_tile, kernel, pool, stats)?;
    let cb_src = ChannelRowSource::from_tile(header, cb_tile, kernel, pool, stats)?;
    let cr_src = ChannelRowSource::from_tile(header, cr_tile, kernel, pool, stats)?;
    let (yw, yh) = y_src.dims();
    let (cbw, cbh) = cb_src.dims();
    let (crw, crh) = cr_src.dims();
    if yw != expected_w
        || yh != expected_h
        || target.source_x.saturating_add(target.width) > yw
        || target.source_y.saturating_add(target.height) > yh
        || cbw == 0
        || cbh == 0
        || cbw != crw
        || cbh != crh
    {
        y_src.recycle(pool);
        cb_src.recycle(pool);
        cr_src.recycle(pool);
        return Err(invalid("sYCC native plane dimensions invalid"));
    }

    let start = stats.start();
    if scratches.s97.len() < 3 {
        scratches.s97.resize_with(3, crate::dwt::LevelSynthScratch::new);
    }
    if scratches.s53.len() < 3 {
        scratches
            .s53
            .resize_with(3, crate::dwt::LevelSynth53Scratch::new);
    }
    let [s97_y, s97_cb, s97_cr] = &mut scratches.s97[..3] else {
        unreachable!()
    };
    let [s53_y, s53_cb, s53_cr] = &mut scratches.s53[..3] else {
        unreachable!()
    };
    let first_cy = (target.source_y / dy1).min(cbh.saturating_sub(1));
    let mut y_buf = vec![0i32; yw];
    let mut cb_buf = vec![0i32; cbw];
    let mut cr_buf = vec![0i32; crw];
    let res = {
        let mut pull_y = ChannelRowPull::new(&y_src, kernel, target.source_y, s97_y, s53_y);
        let mut pull_cb = ChannelRowPull::new(&cb_src, kernel, first_cy, s97_cb, s53_cb);
        let mut pull_cr = ChannelRowPull::new(&cr_src, kernel, first_cy, s97_cr, s53_cr);
        let mut loaded_cy: Option<usize> = None;
        let offset = 1i32 << (precision.saturating_sub(1));
        let max_sample = (1i32 << precision) - 1;
        let w = target.width;
        let mut status = Ok(());
        for y in 0..target.height {
            if (y & 63) == 0 && cancel.is_some_and(|f| f()) {
                status = Err(Jp2LamError::Cancelled);
                break;
            }
            let sy = target.source_y + y;
            let cy = (sy / dy1).min(cbh.saturating_sub(1));
            if loaded_cy != Some(cy) {
                pull_cb.pull_next_row_into(&mut cb_buf);
                pull_cr.pull_next_row_into(&mut cr_buf);
                loaded_cy = Some(cy);
            }
            pull_y.pull_next_row_into(&mut y_buf);
            let off = target.pixel_offset(0, y);
            write_sycc_row(
                &y_buf,
                &cb_buf,
                &cr_buf,
                target.source_x,
                dx1,
                cbw,
                offset,
                max_sample,
                channels,
                layout,
                &mut target.data[off..off + w * channels],
            );
        }
        status
    };
    y_src.recycle(pool);
    cb_src.recycle(pool);
    cr_src.recycle(pool);
    res?;
    record_finalize_time(stats, start);
    stats.update(|stats| {
        stats.output_pixels = stats
            .output_pixels
            .saturating_add((target.width * target.height) as u64);
    });
    Ok(())
}

pub(crate) fn build_packed_palette_lut(
    palette: &super::jp2_parse::Palette,
    channels: usize,
    layout: PackedLayout,
) -> Result<(Vec<u8>, usize)> {
    let cols = &palette.output_columns;
    let valid = match layout {
        PackedLayout::Rgbx | PackedLayout::Bgra => cols.len() >= 3 && channels == 4,
        PackedLayout::Sequential => cols.len() >= channels,
    };
    if !valid || cols.is_empty() {
        return Err(invalid(format!(
            "palette has {} columns, incompatible with packed {layout:?} ({channels} channels)",
            cols.len()
        )));
    }
    let num_entries = cols[0].values.len();
    if num_entries == 0 {
        return Err(invalid("palette has empty output column"));
    }
    let col_byte = |col_idx: usize, entry: usize| -> u8 {
        let col = &cols[col_idx];
        let val = col.values.get(entry).copied().unwrap_or(0);
        let sample = val.max(0) as u64;
        let max_sample = (1u64 << col.precision.min(31)) - 1;
        scale_unsigned_to_u8(sample.min(u64::from(u32::MAX)) as u32, max_sample as u32)
    };
    let mut lut = vec![0u8; num_entries * channels];
    for entry in 0..num_entries {
        let dst = &mut lut[entry * channels..(entry + 1) * channels];
        match layout {
            PackedLayout::Bgra => {
                dst[0] = col_byte(2, entry);
                dst[1] = col_byte(1, entry);
                dst[2] = col_byte(0, entry);
                dst[3] = if cols.len() > 3 { col_byte(3, entry) } else { 255 };
            }
            PackedLayout::Rgbx => {
                dst[0] = col_byte(0, entry);
                dst[1] = col_byte(1, entry);
                dst[2] = col_byte(2, entry);
                dst[3] = 255;
            }
            PackedLayout::Sequential => {
                for c in 0..channels {
                    dst[c] = col_byte(c, entry);
                }
            }
        }
    }
    Ok((lut, num_entries))
}

pub(crate) fn map_palette_row_i32(
    out: &mut [u8],
    row: &[i32],
    shift: i32,
    max_sample: i32,
    lut: &[u8],
    max_idx: i32,
    channels: usize,
) {
    for (dst, &sample) in out.chunks_exact_mut(channels).zip(row) {
        let finalized = sample.saturating_add(shift).clamp(0, max_sample);
        let idx = finalized.clamp(0, max_idx) as usize;
        dst.copy_from_slice(&lut[idx * channels..(idx + 1) * channels]);
    }
}

pub(crate) fn map_palette_row_f32(
    out: &mut [u8],
    row: &[f32],
    shift: f32,
    max_sample: f32,
    lut: &[u8],
    max_idx: i32,
    channels: usize,
) {
    for (dst, &sample) in out.chunks_exact_mut(channels).zip(row) {
        let finalized = (sample + shift + 0.5).clamp(0.0, max_sample) as i32;
        let idx = finalized.clamp(0, max_idx) as usize;
        dst.copy_from_slice(&lut[idx * channels..(idx + 1) * channels]);
    }
}

/// Stream a `pclr`+`cmap` single-component index plane directly into `target`
/// via a compact precomputed packed LUT without allocating intermediate planar
/// buffers or expanding full-resolution RGBA planes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_palette_packed_u8_into(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    palette: &super::jp2_parse::Palette,
    channels: usize,
    layout: PackedLayout,
    mut target: PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    scratches: SynthScratches<'_>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    target.validate()?;
    if tile.component != 0 {
        return Err(invalid("palette packed decode requires component 0"));
    }
    let component = header
        .siz
        .components
        .first()
        .ok_or_else(|| invalid("missing index component header"))?;
    let is_windowed = matches!(
        tile.plane,
        CoefficientPlane::WindowedInteger(_) | CoefficientPlane::WindowedReal(_)
    );
    let width = if is_windowed {
        tile.width
    } else {
        header.siz.width as usize
    };
    let height = if is_windowed {
        tile.height
    } else {
        header.siz.height as usize
    };
    if tile.width != width
        || tile.height != height
        || (is_windowed && (target.width != width || target.height != height))
    {
        return Err(invalid("palette index plane dimensions mismatch"));
    }
    let (lut, num_entries) = build_packed_palette_lut(palette, channels, layout)?;
    let max_idx = (num_entries.saturating_sub(1)) as i32;
    let levels = header.cod.decomposition_levels;
    let common_even = levels >= 1 && use_common_even_dwt(header);
    let kernel = PRIMITIVES.kernel;
    let (w, sx, sy) = (target.width, target.source_x, target.source_y);
    let (x0, stride) = (target.origin_x, target.stride);

    let start = stats.start();
    match header.transform_for(0) {
        WaveletTransform::Reversible53
            if common_even && i32_lifting_is_safe(tile.max_abs, levels, false) =>
        {
            let dwt_start = stats.start();
            let prefix = build_prefix_53_with_workers(tile, levels, kernel, workers, pool, stats)?;
            record_dwt_time(stats, dwt_start);
            let shift = 1i32 << (component.precision - 1);
            let max_sample = (1i32 << component.precision) - 1;
            let res = for_each_row_band_cancellable_cached(
                &mut target,
                workers,
                1,
                cancel,
                scratches.s53,
                LevelSynth53Scratch::new,
                |first_row, band, scratch| {
                    let mut synth =
                        prefix.final_level_with_scratch(kernel, sy + first_row, &mut scratch[0]);
                    for out in band.chunks_mut(stride) {
                        let row = synth.next_row();
                        map_palette_row_i32(
                            &mut out[x0 * channels..(x0 + w) * channels],
                            &row[sx..sx + w],
                            shift,
                            max_sample,
                            &lut,
                            max_idx,
                            channels,
                        );
                    }
                },
            );
            prefix.recycle(pool);
            res?;
        }
        WaveletTransform::Reversible53 => {
            let centered = reconstruct_reversible_53_tile_centered(header, tile, pool, stats)?;
            let shift = 1i32 << (component.precision - 1);
            let max_sample = (1i32 << component.precision) - 1;
            let res = for_each_row_band_cancellable(
                &mut target,
                workers,
                cancel,
                || (),
                |first_row, band, ()| {
                    for (row, out) in band.chunks_mut(stride).enumerate() {
                        let src = (sy + first_row + row) * width + sx;
                        map_palette_row_i32(
                            &mut out[x0 * channels..(x0 + w) * channels],
                            &centered[src..src + w],
                            shift,
                            max_sample,
                            &lut,
                            max_idx,
                            channels,
                        );
                    }
                },
            );
            pool.park_i32(centered);
            res?;
        }
        WaveletTransform::Irreversible97 if common_even => {
            let dwt_start = stats.start();
            let prefix = build_prefix_97_with_workers(tile, levels, kernel, workers, pool, stats)?;
            record_dwt_time(stats, dwt_start);
            let shift = (1u32 << (component.precision - 1)) as f32;
            let max_sample = ((1u32 << component.precision) - 1) as f32;
            let res = for_each_row_band_cancellable_cached(
                &mut target,
                workers,
                1,
                cancel,
                scratches.s97,
                LevelSynthScratch::new,
                |first_row, band, scratch| {
                    let mut synth =
                        prefix.final_level_with_scratch(kernel, sy + first_row, &mut scratch[0]);
                    for out in band.chunks_mut(stride) {
                        let row = synth.next_row();
                        map_palette_row_f32(
                            &mut out[x0 * channels..(x0 + w) * channels],
                            &row[sx..sx + w],
                            shift,
                            max_sample,
                            &lut,
                            max_idx,
                            channels,
                        );
                    }
                },
            );
            prefix.recycle(pool);
            res?;
        }
        WaveletTransform::Irreversible97 => {
            let centered = reconstruct_irreversible_97_tile_centered(header, tile, pool, stats)?;
            let shift = (1u32 << (component.precision - 1)) as f32;
            let max_sample = ((1u32 << component.precision) - 1) as f32;
            let res = for_each_row_band_cancellable(
                &mut target,
                workers,
                cancel,
                || (),
                |first_row, band, ()| {
                    for (row, out) in band.chunks_mut(stride).enumerate() {
                        let src = (sy + first_row + row) * width + sx;
                        map_palette_row_f32(
                            &mut out[x0 * channels..(x0 + w) * channels],
                            &centered[src..src + w],
                            shift,
                            max_sample,
                            &lut,
                            max_idx,
                            channels,
                        );
                    }
                },
            );
            pool.park_f32(centered);
            res?;
        }
    }
    record_finalize_time(stats, start);
    stats.update(|stats| {
        stats.output_pixels = stats.output_pixels.saturating_add((w * target.height) as u64);
    });
    Ok(())
}

/// Scale one centered `i32` (reversible 5/3) component to unsigned u8 samples.
fn centered_i32_to_u8(centered: Vec<i32>, precision: u8, pool: &super::Jp2BufferPool) -> Vec<u8> {
    let shift = 1i32 << (precision - 1);
    let max_sample = (1i32 << precision) - 1;
    let out: Vec<u8> = centered
        .iter()
        .map(|&sample| {
            scale_unsigned_to_u8(
                sample.saturating_add(shift).clamp(0, max_sample) as u32,
                max_sample as u32,
            )
        })
        .collect();
    pool.park_i32(centered);
    out
}

/// Scale one centered `f32` (irreversible 9/7) component to unsigned u8 samples.
fn centered_f32_to_u8(centered: Vec<f32>, precision: u8, pool: &super::Jp2BufferPool) -> Vec<u8> {
    let shift = (1u32 << (precision - 1)) as f32;
    let max_sample = (1u32 << precision) - 1;
    let out: Vec<u8> = centered
        .iter()
        .map(|&sample| {
            let value = (sample + shift + 0.5).clamp(0.0, max_sample as f32) as u32;
            scale_unsigned_to_u8(value, max_sample)
        })
        .collect();
    pool.park_f32(centered);
    out
}

/// Reconstruct the MCT colour components to per-component u8 planes: inverse DWT
/// under the shared COD transform, inverse colour transform when signalled (only
/// for a full three-component set), then per-component scaling.
fn reconstruct_colour_u8(
    header: &CodestreamHeader,
    tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<Vec<u8>>> {
    let apply_mct = header.cod.use_mct && tiles.len() == 3;
    Ok(match header.cod.transform {
        WaveletTransform::Reversible53 => {
            let mut planes = Vec::with_capacity(tiles.len());
            for tile in tiles {
                planes.push(reconstruct_reversible_53_tile_centered(
                    header, tile, pool, stats,
                )?);
            }
            if apply_mct {
                let start = stats.start();
                inverse_rct_centered(&mut planes)?;
                record_mct_time(stats, start);
            }
            planes
                .into_iter()
                .enumerate()
                .map(|(index, plane)| {
                    centered_i32_to_u8(plane, header.siz.components[index].precision, pool)
                })
                .collect()
        }
        WaveletTransform::Irreversible97 => {
            let mut planes = Vec::with_capacity(tiles.len());
            for tile in tiles {
                planes.push(reconstruct_irreversible_97_tile_centered(
                    header, tile, pool, stats,
                )?);
            }
            if apply_mct {
                let start = stats.start();
                inverse_ict_centered(&mut planes)?;
                record_mct_time(stats, start);
            }
            planes
                .into_iter()
                .enumerate()
                .map(|(index, plane)| {
                    centered_f32_to_u8(plane, header.siz.components[index].precision, pool)
                })
                .collect()
        }
    })
}

/// Reconstruct one auxiliary (non-MCT) component to u8 under its own transform.
pub(crate) fn reconstruct_aux_component_u8(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<u8>> {
    let component = tile.component;
    let precision = header.siz.components[component].precision;
    Ok(match header.transform_for(component) {
        WaveletTransform::Irreversible97 => {
            let centered = reconstruct_irreversible_97_tile_centered(header, tile, pool, stats)?;
            centered_f32_to_u8(centered, precision, pool)
        }
        WaveletTransform::Reversible53 => {
            let centered = reconstruct_reversible_53_tile_centered(header, tile, pool, stats)?;
            centered_i32_to_u8(centered, precision, pool)
        }
    })
}

pub(crate) fn scale_unsigned_to_u8(sample: u32, max_sample: u32) -> u8 {
    if max_sample == 255 {
        sample.min(255) as u8
    } else {
        ((u64::from(sample) * 255 + u64::from(max_sample) / 2) / u64::from(max_sample.max(1)))
            .min(255) as u8
    }
}

fn reconstruct_srgb_image(
    header: &CodestreamHeader,
    mut tiles: Vec<DecodedTileCoefficients>,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Image> {
    // An sRGB stream may carry a 4th `cdef` opacity plane (an RGBA image): the
    // three colour planes take the inverse ICT/RCT, and the alpha plane is
    // reconstructed independently (no colour transform) and appended, exactly
    // like a CMYK K plane.
    let ncomp = header.siz.components.len();
    if !matches!(ncomp, 3 | 4) || tiles.len() != ncomp {
        return Err(invalid(
            "sRGB JP2 must decode three colour components (plus an optional alpha)",
        ));
    }
    tiles.sort_by_key(|tile| tile.component);
    for (idx, tile) in tiles.iter().enumerate() {
        if tile.component != idx {
            return Err(invalid("decoded sRGB components are not contiguous"));
        }
    }

    let width = tiles
        .first()
        .map_or(header.siz.width, |tile| tile.width as u32);
    let height = tiles
        .first()
        .map_or(header.siz.height, |tile| tile.height as u32);
    let alpha_tile = if ncomp == 4 { tiles.pop() } else { None };
    let mut planes = reconstruct_color_planes_finalized(header, tiles, pool, stats)?;
    if let Some(alpha) = alpha_tile {
        planes.push(reconstruct_aux_component_finalized(
            header, alpha, pool, stats,
        )?);
    }

    stats.update(|stats| {
        stats.output_pixels = stats
            .output_pixels
            .saturating_add(planes.iter().map(|plane| plane.len() as u64).sum::<u64>());
    });
    Ok(Image {
        width,
        height,
        colorspace: ColorSpace::Srgb,
        components: planes
            .into_iter()
            .enumerate()
            .map(|(idx, data)| {
                let component = header.siz.components[idx];
                Component {
                    data,
                    width,
                    height,
                    precision: u32::from(component.precision),
                    signed: component.signed,
                    dx: u32::from(component.dx),
                    dy: u32::from(component.dy),
                }
            })
            .collect(),
    })
}

fn reconstruct_reversible_53_tile_centered(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<i32>> {
    let component = tile.component;
    let (width, height, max_abs) = (tile.width, tile.height, tile.max_abs);
    if header.quant_for(component).style != QuantizationStyle::NoQuantization {
        return Err(invalid(
            "reversible 5/3 reconstruction expects no quantization",
        ));
    }
    let levels = header.cod.decomposition_levels;
    if use_common_even_dwt(header) && i32_lifting_is_safe(max_abs, levels, false) {
        let dwt_start = stats.start();
        let kernel = PRIMITIVES.kernel;
        let out = match tile.plane {
            CoefficientPlane::SplitInteger(split) => {
                if stats.is_enabled() {
                    let mut timing = crate::dwt::InverseDwtTiming::default();
                    let out = crate::dwt::inverse_53_2d_even_split_with_pool(
                        split,
                        levels,
                        kernel,
                        Some(&mut timing),
                        pool,
                    );
                    record_dwt_breakdown(stats, timing);
                    out
                } else {
                    crate::dwt::inverse_53_2d_even_split_with_pool(
                        split, levels, kernel, None, pool,
                    )
                }
            }
            CoefficientPlane::WindowedInteger(win) => {
                if stats.is_enabled() {
                    let mut timing = crate::dwt::InverseDwtTiming::default();
                    let out = crate::dwt::inverse_53_2d_even_windowed_with_pool(
                        win,
                        levels,
                        kernel,
                        Some(&mut timing),
                        pool,
                    );
                    record_dwt_breakdown(stats, timing);
                    out
                } else {
                    crate::dwt::inverse_53_2d_even_windowed_with_pool(
                        win, levels, kernel, None, pool,
                    )
                }
            }
            CoefficientPlane::Integer(data) => {
                if stats.is_enabled() {
                    let mut timing = crate::dwt::InverseDwtTiming::default();
                    let out = crate::dwt::inverse_53_2d_even_with_pool(
                        data,
                        width,
                        height,
                        levels,
                        kernel,
                        Some(&mut timing),
                        pool,
                    );
                    record_dwt_breakdown(stats, timing);
                    out
                } else {
                    crate::dwt::inverse_53_2d_even_with_pool(
                        data, width, height, levels, kernel, None, pool,
                    )
                }
            }
            CoefficientPlane::Real(_)
            | CoefficientPlane::SplitReal(_)
            | CoefficientPlane::WindowedReal(_) => {
                return Err(invalid(
                    "reversible reconstruction requested for an irreversible coefficient plane",
                ));
            }
        };
        record_dwt_time(stats, dwt_start);
        stats.update(|stats| {
            stats.reconstructed_pixels =
                stats.reconstructed_pixels.saturating_add(out.len() as u64);
        });
        return Ok(out);
    }
    reconstruct_reversible_53_centered(
        header,
        tile.into_integer_with_pool(pool)?,
        component,
        width,
        height,
        stats,
    )
}

fn reconstruct_irreversible_97_tile_centered(
    header: &CodestreamHeader,
    tile: DecodedTileCoefficients,
    pool: &super::Jp2BufferPool,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<f32>> {
    let (width, height) = (tile.width, tile.height);
    let levels = header.cod.decomposition_levels;
    if use_common_even_dwt(header) {
        let dwt_start = stats.start();
        let kernel = PRIMITIVES.kernel;
        let out = match tile.plane {
            CoefficientPlane::SplitReal(split) => {
                if stats.is_enabled() {
                    let mut timing = crate::dwt::InverseDwtTiming::default();
                    let out = crate::dwt::inverse_97_2d_even_split_with_pool(
                        split,
                        levels,
                        kernel,
                        Some(&mut timing),
                        pool,
                    );
                    record_dwt_breakdown(stats, timing);
                    out
                } else {
                    crate::dwt::inverse_97_2d_even_split_with_pool(
                        split, levels, kernel, None, pool,
                    )
                }
            }
            CoefficientPlane::WindowedReal(win) => {
                if stats.is_enabled() {
                    let mut timing = crate::dwt::InverseDwtTiming::default();
                    let out = crate::dwt::inverse_97_2d_even_windowed_with_pool(
                        win,
                        levels,
                        kernel,
                        Some(&mut timing),
                        pool,
                    );
                    record_dwt_breakdown(stats, timing);
                    out
                } else {
                    crate::dwt::inverse_97_2d_even_windowed_with_pool(
                        win, levels, kernel, None, pool,
                    )
                }
            }
            CoefficientPlane::Real(data) => {
                if stats.is_enabled() {
                    let mut timing = crate::dwt::InverseDwtTiming::default();
                    let out = crate::dwt::inverse_97_2d_even_with_pool(
                        data,
                        width,
                        height,
                        levels,
                        kernel,
                        Some(&mut timing),
                        pool,
                    );
                    record_dwt_breakdown(stats, timing);
                    out
                } else {
                    crate::dwt::inverse_97_2d_even_with_pool(
                        data, width, height, levels, kernel, None, pool,
                    )
                }
            }
            CoefficientPlane::Integer(_)
            | CoefficientPlane::SplitInteger(_)
            | CoefficientPlane::WindowedInteger(_) => {
                return Err(invalid(
                    "irreversible reconstruction requested for a reversible coefficient plane",
                ));
            }
        };
        record_dwt_time(stats, dwt_start);
        stats.update(|stats| {
            stats.reconstructed_pixels =
                stats.reconstructed_pixels.saturating_add(out.len() as u64);
        });
        return Ok(out);
    }
    reconstruct_irreversible_97_centered(
        header,
        tile.into_real_with_pool(pool)?,
        width,
        height,
        stats,
    )
}
/// True when the tile-component origin is aligned to the full decomposition
/// lattice (`2^levels`). Every synthesis step then has even phase, so the
/// origin-zero optimized inverse DWT is bit-identical to the phase-aware path
/// and is preferred for multi-tile streams with regular tile grids.
pub(crate) fn lattice_aligned_origin(x0: usize, y0: usize, levels: u8) -> bool {
    let Some(alignment) = 1usize.checked_shl(u32::from(levels)) else {
        return false;
    };
    x0.is_multiple_of(alignment) && y0.is_multiple_of(alignment)
}

pub(crate) fn use_common_even_dwt(header: &CodestreamHeader) -> bool {
    lattice_aligned_origin(
        header.siz.x_origin as usize,
        header.siz.y_origin as usize,
        header.cod.decomposition_levels,
    )
}

fn reconstruct_reversible_53_centered(
    header: &CodestreamHeader,
    mut coefficients: Vec<i32>,
    component: usize,
    width: usize,
    height: usize,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<i32>> {
    if header.quant_for(component).style != QuantizationStyle::NoQuantization {
        return Err(invalid(
            "reversible 5/3 reconstruction expects no quantization",
        ));
    }
    let dwt_start = stats.start();
    if use_common_even_dwt(header) {
        if stats.is_enabled() {
            let timing = crate::dwt::inverse_53_2d_in_place_profiled(
                &mut coefficients,
                width,
                height,
                header.cod.decomposition_levels,
                PRIMITIVES.backend != "scalar",
            )?;
            record_dwt_breakdown(stats, timing);
        } else {
            (PRIMITIVES.dwt.inverse_53_2d)(
                &mut coefficients,
                width,
                height,
                header.cod.decomposition_levels,
            )?;
        }
    } else {
        crate::dwt::inverse_53_2d_in_place_at(
            &mut coefficients,
            width,
            height,
            header.cod.decomposition_levels,
            header.siz.x_origin as usize,
            header.siz.y_origin as usize,
        )?;
    }
    record_dwt_time(stats, dwt_start);
    stats.update(|stats| {
        stats.reconstructed_pixels = stats
            .reconstructed_pixels
            .saturating_add(coefficients.len() as u64);
    });
    Ok(coefficients)
}

fn inverse_ict_centered(planes: &mut [Vec<f32>]) -> Result<()> {
    let [y, cb, cr] = planes else {
        return Err(invalid("ICT requires exactly three components"));
    };
    if y.len() != cb.len() || y.len() != cr.len() {
        return Err(invalid("ICT component lengths differ"));
    }
    (PRIMITIVES.color.inverse_ict)(y, cb, cr);
    Ok(())
}

fn inverse_rct_centered(planes: &mut [Vec<i32>]) -> Result<()> {
    let [y, db, dr] = planes else {
        return Err(invalid("RCT requires exactly three components"));
    };
    if y.len() != db.len() || y.len() != dr.len() {
        return Err(invalid("RCT component lengths differ"));
    }
    (PRIMITIVES.color.inverse_rct)(y, db, dr);
    Ok(())
}

/// Whether the three colour planes can take the fused finest-level path:
/// lattice-aligned origin, at least one level, and every plane matches either
/// the full-tile or windowed-ROI geometry, so a row of each plane maps to one
/// row of the target.
fn fused_final_level_applies(
    header: &CodestreamHeader,
    colour_tiles: &[DecodedTileCoefficients],
    pixel_count: usize,
    target: &PackedWriteTarget<'_>,
) -> bool {
    let plane_width = header.siz.width as usize;
    header.cod.decomposition_levels >= 1
        && use_common_even_dwt(header)
        && colour_tiles.len() == 3
        && colour_tiles.iter().all(|tile| {
            let valid_dims = match tile.plane {
                CoefficientPlane::WindowedReal(_) => {
                    target.source_x == 0
                        && target.source_y == 0
                        && tile.width == target.width
                        && tile.height == target.height
                }
                CoefficientPlane::Real(_) | CoefficientPlane::SplitReal(_) => {
                    tile.width == plane_width && tile.width * tile.height == pixel_count
                }
                _ => false,
            };
            valid_dims
                && tile.width > 0
                && tile.height > 0
                && target.source_x + target.width <= tile.width
                && target.source_y + target.height <= tile.height
        })
}

fn fused_final_level_53_applies(
    header: &CodestreamHeader,
    colour_tiles: &[DecodedTileCoefficients],
    pixel_count: usize,
    target: &PackedWriteTarget<'_>,
    apply_rct: bool,
) -> bool {
    let levels = header.cod.decomposition_levels;
    let plane_width = header.siz.width as usize;
    levels >= 1
        && use_common_even_dwt(header)
        && colour_tiles.len() == 3
        && colour_tiles.iter().all(|tile| {
            let valid_dims = match tile.plane {
                CoefficientPlane::WindowedInteger(_) => {
                    target.source_x == 0
                        && target.source_y == 0
                        && tile.width == target.width
                        && tile.height == target.height
                }
                CoefficientPlane::Integer(_) | CoefficientPlane::SplitInteger(_) => {
                    tile.width == plane_width && tile.width * tile.height == pixel_count
                }
                _ => false,
            };
            valid_dims
                && tile.width > 0
                && tile.height > 0
                && target.source_x + target.width <= tile.width
                && target.source_y + target.height <= tile.height
                && header.quant_for(tile.component).style == QuantizationStyle::NoQuantization
                && i32_lifting_is_safe(tile.max_abs, levels, apply_rct)
        })
}

#[allow(clippy::too_many_arguments)]
fn pack_row_f32_dispatch(
    y_row: &[f32],
    cb_row: &[f32],
    cr_row: &[f32],
    a_row: Option<&[u8]>,
    all_u8: bool,
    params: PackRowParams,
    precisions: [u8; 3],
    out_row: &mut [u8],
) {
    if all_u8 {
        pack_row_f32(y_row, cb_row, cr_row, a_row, params, out_row);
    } else {
        pack_row_f32_scaled(
            y_row,
            cb_row,
            cr_row,
            a_row,
            params.apply_ict,
            precisions,
            params.layout,
            params.channels,
            out_row,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_irreversible_97_fused_pack(
    header: &CodestreamHeader,
    colour_tiles: Vec<DecodedTileCoefficients>,
    aux: Option<&[u8]>,
    apply_ict: bool,
    precisions: [u8; 3],
    layout: PackedLayout,
    channels: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    cached: &mut Vec<LevelSynthScratch>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    let levels = header.cod.decomposition_levels;
    let kernel = PRIMITIVES.kernel;
    let is_windowed = colour_tiles
        .first()
        .is_some_and(|t| matches!(t.plane, CoefficientPlane::WindowedReal(_)));
    let aux_stride = if is_windowed {
        target.width
    } else {
        header.siz.width as usize
    };
    let dwt_start = stats.start();
    let prefixes: Vec<SynthesisPrefix> = if stats.is_enabled() {
        build_prefixes_97_timed(colour_tiles, levels, kernel, pool, cancel, stats)?
    } else {
        let synthesize = |tile: DecodedTileCoefficients| -> Result<SynthesisPrefix> {
            if cancel.is_some_and(|f| f()) {
                return Err(Jp2LamError::Cancelled);
            }
            let mut disabled = StatsSink::disabled();
            build_prefix_97(tile, levels, kernel, pool, &mut disabled)
        };
        if workers > 1 {
            colour_tiles
                .into_par_iter()
                .map(synthesize)
                .collect::<Result<Vec<_>>>()?
        } else {
            colour_tiles
                .into_iter()
                .map(synthesize)
                .collect::<Result<Vec<_>>>()?
        }
    };
    record_dwt_time(stats, dwt_start);
    let [py, pcb, pcr] = <[SynthesisPrefix; 3]>::try_from(prefixes)
        .map_err(|_| invalid("fused reconstruction expects three colour planes"))?;
    let pixel_count = py.width() * py.height();
    stats.update(|stats| {
        stats.reconstructed_pixels = stats
            .reconstructed_pixels
            .saturating_add(3 * pixel_count as u64);
    });

    let start = stats.start();
    let w = target.width;
    let h = target.height;
    let x0 = target.origin_x;
    let stride = target.stride;
    let sx = target.source_x;
    let sy = target.source_y;
    let all_u8 = precisions == [8, 8, 8];
    let params = PackRowParams {
        apply_ict,
        layout,
        channels,
        kernel: PRIMITIVES.kernel,
    };
    let aux_row = |py_: usize| {
        aux.map(|p| &p[(sy + py_) * aux_stride + sx..(sy + py_) * aux_stride + sx + w])
    };
    let pack_res = if w == 0 || h == 0 {
        Ok(())
    } else {
        for_each_row_band_cancellable_cached(
            target,
            workers,
            3,
            cancel,
            cached,
            LevelSynthScratch::new,
            |first_row, band, scratches| {
                let [sy_s, scb_s, scr_s] = scratches else {
                    unreachable!()
                };
                let first = sy + first_row;
                let mut sy_ = py.final_level_with_scratch(kernel, first, sy_s);
                let mut scb = pcb.final_level_with_scratch(kernel, first, scb_s);
                let mut scr = pcr.final_level_with_scratch(kernel, first, scr_s);
                for (k, out_row) in band.chunks_mut(stride).enumerate() {
                    let y_row = sy_.next_row();
                    let cb_row = scb.next_row();
                    let cr_row = scr.next_row();
                    let a_row = aux_row(first_row + k);
                    pack_row_f32_dispatch(
                        &y_row[sx..sx + w],
                        &cb_row[sx..sx + w],
                        &cr_row[sx..sx + w],
                        a_row,
                        all_u8,
                        params,
                        precisions,
                        &mut out_row[x0 * channels..(x0 + w) * channels],
                    );
                }
            },
        )
    };
    py.recycle(pool);
    pcb.recycle(pool);
    pcr.recycle(pool);
    pack_res?;
    record_finalize_time(stats, start);
    stats.update(|stats| {
        stats.output_pixels = stats.output_pixels.saturating_add((w * h) as u64);
    });
    Ok(())
}

/// Reversible 5/3 to packed bytes without materialising full-resolution colour
/// `Vec<i32>` planes: coarse levels synthesize into `1/4`-size `LL1` planes (in
/// parallel across the three colour components when `workers > 1`), then the
/// finest level of all three components streams row-by-row through inverse RCT
/// and AVX2 byte packing directly into `target`.
#[allow(clippy::too_many_arguments)]
fn pack_row_i32_dispatch(
    y_row: &[i32],
    db_row: &[i32],
    dr_row: &[i32],
    a_row: Option<&[u8]>,
    all_u8: bool,
    params: PackRowI32Params,
    precisions: [u8; 3],
    out_row: &mut [u8],
) {
    if all_u8 {
        pack_row_i32(y_row, db_row, dr_row, a_row, params, out_row);
    } else {
        pack_row_i32_scaled(
            y_row,
            db_row,
            dr_row,
            a_row,
            params.apply_rct,
            precisions,
            params.layout,
            params.channels,
            out_row,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_reversible_53_fused_pack(
    header: &CodestreamHeader,
    colour_tiles: Vec<DecodedTileCoefficients>,
    aux: Option<&[u8]>,
    apply_rct: bool,
    precisions: [u8; 3],
    layout: PackedLayout,
    channels: usize,
    target: &mut PackedWriteTarget<'_>,
    workers: usize,
    pool: &super::Jp2BufferPool,
    cancel: Option<&(dyn Fn() -> bool + Sync)>,
    cached: &mut Vec<LevelSynth53Scratch>,
    stats: &mut StatsSink<'_>,
) -> Result<()> {
    let levels = header.cod.decomposition_levels;
    let kernel = PRIMITIVES.kernel;
    let is_windowed = colour_tiles
        .first()
        .is_some_and(|t| matches!(t.plane, CoefficientPlane::WindowedInteger(_)));
    let aux_stride = if is_windowed {
        target.width
    } else {
        header.siz.width as usize
    };
    let dwt_start = stats.start();
    let prefixes: Vec<SynthesisPrefix53> = if stats.is_enabled() {
        build_prefixes_53_timed(colour_tiles, levels, kernel, pool, cancel, stats)?
    } else {
        let synthesize = |tile: DecodedTileCoefficients| -> Result<SynthesisPrefix53> {
            if cancel.is_some_and(|f| f()) {
                return Err(Jp2LamError::Cancelled);
            }
            let mut disabled = StatsSink::disabled();
            build_prefix_53(tile, levels, kernel, pool, &mut disabled)
        };
        if workers > 1 {
            colour_tiles
                .into_par_iter()
                .map(synthesize)
                .collect::<Result<Vec<_>>>()?
        } else {
            colour_tiles
                .into_iter()
                .map(synthesize)
                .collect::<Result<Vec<_>>>()?
        }
    };
    record_dwt_time(stats, dwt_start);
    let [py, pdb, pdr] = <[SynthesisPrefix53; 3]>::try_from(prefixes)
        .map_err(|_| invalid("fused reconstruction expects three colour planes"))?;
    let pixel_count = py.width() * py.height();
    stats.update(|stats| {
        stats.reconstructed_pixels = stats
            .reconstructed_pixels
            .saturating_add(3 * pixel_count as u64);
    });

    let start = stats.start();
    let w = target.width;
    let h = target.height;
    let x0 = target.origin_x;
    let stride = target.stride;
    let sx = target.source_x;
    let sy = target.source_y;
    let all_u8 = precisions == [8, 8, 8];
    let params = PackRowI32Params {
        apply_rct,
        layout,
        channels,
        kernel: PRIMITIVES.kernel,
    };
    let aux_row = |py_: usize| {
        aux.map(|p| &p[(sy + py_) * aux_stride + sx..(sy + py_) * aux_stride + sx + w])
    };
    let pack_res = if w == 0 || h == 0 {
        Ok(())
    } else {
        for_each_row_band_cancellable_cached(
            target,
            workers,
            3,
            cancel,
            cached,
            LevelSynth53Scratch::new,
            |first_row, band, scratches| {
                let [sy_s, sdb_s, sdr_s] = scratches else {
                    unreachable!()
                };
                let first = sy + first_row;
                let mut sy_ = py.final_level_with_scratch(kernel, first, sy_s);
                let mut sdb = pdb.final_level_with_scratch(kernel, first, sdb_s);
                let mut sdr = pdr.final_level_with_scratch(kernel, first, sdr_s);
                for (k, out_row) in band.chunks_mut(stride).enumerate() {
                    let y_row = sy_.next_row();
                    let db_row = sdb.next_row();
                    let dr_row = sdr.next_row();
                    let a_row = aux_row(first_row + k);
                    pack_row_i32_dispatch(
                        &y_row[sx..sx + w],
                        &db_row[sx..sx + w],
                        &dr_row[sx..sx + w],
                        a_row,
                        all_u8,
                        params,
                        precisions,
                        &mut out_row[x0 * channels..(x0 + w) * channels],
                    );
                }
            },
        )
    };
    py.recycle(pool);
    pdb.recycle(pool);
    pdr.recycle(pool);
    pack_res?;
    record_finalize_time(stats, start);
    stats.update(|stats| {
        stats.output_pixels = stats.output_pixels.saturating_add((w * h) as u64);
    });
    Ok(())
}

fn reconstruct_irreversible_97_centered(
    header: &CodestreamHeader,
    mut data: Vec<f32>,
    width: usize,
    height: usize,
    stats: &mut StatsSink<'_>,
) -> Result<Vec<f32>> {
    // Dequantization is fused into Tier-1 code-block output (see
    // `t1::dequantize_block_to_tile`): `data` already holds the dequantized
    // `f32` subband samples, so reconstruction goes straight to the inverse DWT
    // with no separate full-image coefficient plane or dequant sweep.
    let dwt_start = stats.start();
    if use_common_even_dwt(header) {
        if stats.is_enabled() {
            let mut timing = crate::dwt::InverseDwtTiming::default();
            data = crate::dwt::inverse_97_2d_even(
                data,
                width,
                height,
                header.cod.decomposition_levels,
                PRIMITIVES.kernel,
                Some(&mut timing),
            );
            record_dwt_breakdown(stats, timing);
        } else {
            data = (PRIMITIVES.dwt.inverse_97_2d_owned)(
                data,
                width,
                height,
                header.cod.decomposition_levels,
            )?;
        }
    } else {
        crate::dwt::inverse_97_2d_in_place_at(
            &mut data,
            width,
            height,
            header.cod.decomposition_levels,
            header.siz.x_origin as usize,
            header.siz.y_origin as usize,
        )?;
    }
    record_dwt_time(stats, dwt_start);
    stats.update(|stats| {
        stats.reconstructed_pixels = stats.reconstructed_pixels.saturating_add(data.len() as u64);
    });

    Ok(data)
}

fn finalize_i32_samples(samples: Vec<i32>, precision: u8) -> Vec<i32> {
    let shift = 1i32 << (precision - 1);
    let max_sample = (1i32 << precision) - 1;
    samples
        .into_iter()
        .map(|sample| sample.saturating_add(shift).clamp(0, max_sample))
        .collect()
}

#[cfg(test)]
fn finalize_f32_samples(samples: Vec<f32>, precision: u8) -> Vec<i32> {
    finalize_f32_samples_with_pool(samples, precision, &super::Jp2BufferPool::disabled())
}

fn finalize_f32_samples_with_pool(
    samples: Vec<f32>,
    precision: u8,
    pool: &super::Jp2BufferPool,
) -> Vec<i32> {
    let shift = (1u32 << (precision - 1)) as f32;
    let max_sample = ((1u32 << precision) - 1) as f32;
    let out: Vec<i32> = samples
        .iter()
        // The level shift and clamp make the converted domain non-negative,
        // so round-to-nearest is exactly truncation after adding 0.5. This
        // avoids a scalar libm `roundf` call for every reconstructed sample.
        .map(|&sample| (sample + shift + 0.5).clamp(0.0, max_sample) as i32)
        .collect();
    pool.park_f32(samples);
    out
}

pub(crate) fn quant_step(precision: u32, band: BandOrientation, quant: QuantizationStep) -> f32 {
    let numbps = (precision + u32::from(band_gain(band))) as i32;
    let exponent = i32::from(quant.exponent);
    let base = 1.0 + f32::from(quant.mantissa) / 2048.0;
    (base * 2f32.powi(numbps - exponent)).max(1e-6)
}

fn record_dwt_time(stats: &mut StatsSink<'_>, start: Option<std::time::Instant>) {
    stats.finish(start, |stats, elapsed| {
        stats.dwt_total_ns = stats.dwt_total_ns.saturating_add(elapsed);
    });
}

fn record_dwt_breakdown(stats: &mut StatsSink<'_>, timing: crate::dwt::InverseDwtTiming) {
    stats.update(|stats| {
        stats.dwt_horizontal_ns = stats.dwt_horizontal_ns.saturating_add(timing.horizontal_ns);
        stats.dwt_vertical_ns = stats.dwt_vertical_ns.saturating_add(timing.vertical_ns);
        if stats.dwt_level_ns.len() < timing.level_ns.len() {
            stats.dwt_level_ns.resize(timing.level_ns.len(), 0);
        }
        for (total, elapsed) in stats.dwt_level_ns.iter_mut().zip(timing.level_ns) {
            *total = total.saturating_add(elapsed);
        }
    });
}

fn record_mct_time(stats: &mut StatsSink<'_>, start: Option<std::time::Instant>) {
    stats.finish(start, |stats, elapsed| {
        stats.inverse_mct_ns = stats.inverse_mct_ns.saturating_add(elapsed);
    });
}

fn record_finalize_time(stats: &mut StatsSink<'_>, start: Option<std::time::Instant>) {
    stats.finish(start, |stats, elapsed| {
        stats.finalize_ns = stats.finalize_ns.saturating_add(elapsed);
    });
}

fn invalid(message: impl Into<String>) -> Jp2LamError {
    Jp2LamError::DecodeFailed(message.into())
}

#[cfg(test)]
mod pack_kernel_tests {
    use super::{PackRowParams, PackedLayout, pack_row_f32};
    use crate::simd::Kernel;

    fn samples(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(99);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                // Centered samples well past the clamp range on both sides.
                (state % 4001) as f32 / 10.0 - 200.0
            })
            .collect()
    }

    /// The (apply colour transform, with alpha) combinations, colour
    /// transform outer.
    const TRANSFORM_AUX: [(bool, bool); 4] =
        [(false, false), (false, true), (true, false), (true, true)];

    const LAYOUTS: [(PackedLayout, usize); 4] = [
        (PackedLayout::Sequential, 3),
        (PackedLayout::Sequential, 4),
        (PackedLayout::Rgbx, 4),
        (PackedLayout::Bgra, 4),
    ];

    /// Packs one `f32` row with the scalar kernel and with every available
    /// kernel and asserts the bytes are identical.
    fn assert_f32_kernels_agree(
        kernels: &[Kernel],
        (layout, channels): (PackedLayout, usize),
        width: usize,
        (apply_ict, with_aux): (bool, bool),
    ) {
        let y = samples(width, width as u32 * 3 + 1);
        let cb = samples(width, width as u32 * 3 + 2);
        let cr = samples(width, width as u32 * 3 + 3);
        let aux: Vec<u8> = (0..width).map(|i| (i * 37 % 256) as u8).collect();
        let aux = with_aux.then_some(aux.as_slice());
        let mut reference = vec![0u8; width * channels];
        pack_row_f32(
            &y,
            &cb,
            &cr,
            aux,
            PackRowParams {
                apply_ict,
                layout,
                channels,
                kernel: Kernel::Scalar,
            },
            &mut reference,
        );
        for &kernel in kernels {
            let mut out = vec![0xaau8; width * channels];
            pack_row_f32(
                &y,
                &cb,
                &cr,
                aux,
                PackRowParams {
                    apply_ict,
                    layout,
                    channels,
                    kernel,
                },
                &mut out,
            );
            assert_eq!(
                out, reference,
                "{kernel:?} {layout:?} channels {channels} width {width} ict {apply_ict} aux {with_aux}"
            );
        }
    }

    #[test]
    fn every_kernel_packs_identical_bytes() {
        let kernels = Kernel::available();
        for layout in LAYOUTS {
            for width in (1..=40).chain([300, 1001]) {
                for transform_aux in TRANSFORM_AUX {
                    assert_f32_kernels_agree(&kernels, layout, width, transform_aux);
                }
            }
        }
    }

    fn samples_i32(len: usize, seed: u32) -> Vec<i32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(77);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state % 1001) as i32 - 500
            })
            .collect()
    }

    /// Packs one `i32` row with the scalar kernel and with every available
    /// kernel and asserts the bytes are identical.
    fn assert_i32_kernels_agree(
        kernels: &[Kernel],
        (layout, channels): (PackedLayout, usize),
        width: usize,
        (apply_rct, with_aux): (bool, bool),
    ) {
        use super::{PackRowI32Params, pack_row_i32};
        let y = samples_i32(width, width as u32 * 3 + 1);
        let db = samples_i32(width, width as u32 * 3 + 2);
        let dr = samples_i32(width, width as u32 * 3 + 3);
        let aux: Vec<u8> = (0..width).map(|i| (i * 41 % 256) as u8).collect();
        let aux = with_aux.then_some(aux.as_slice());
        let mut reference = vec![0u8; width * channels];
        pack_row_i32(
            &y,
            &db,
            &dr,
            aux,
            PackRowI32Params {
                apply_rct,
                layout,
                channels,
                kernel: Kernel::Scalar,
            },
            &mut reference,
        );
        for &kernel in kernels {
            let mut out = vec![0xaau8; width * channels];
            pack_row_i32(
                &y,
                &db,
                &dr,
                aux,
                PackRowI32Params {
                    apply_rct,
                    layout,
                    channels,
                    kernel,
                },
                &mut out,
            );
            assert_eq!(
                out, reference,
                "{kernel:?} {layout:?} channels {channels} width {width} rct {apply_rct} aux {with_aux}"
            );
        }
    }

    #[test]
    fn every_i32_kernel_packs_identical_bytes() {
        let kernels = Kernel::available();
        for layout in LAYOUTS {
            for width in (1..=40).chain([300, 1001]) {
                for transform_aux in TRANSFORM_AUX {
                    assert_i32_kernels_agree(&kernels, layout, width, transform_aux);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::j2k::decode_markers::{
        CodSegment, CodeBlockStyle, ComponentSiz, ProgressionOrder, QcdSegment, SizSegment,
    };

    fn gray_97_header(width: usize, height: usize, levels: u8) -> CodestreamHeader {
        CodestreamHeader {
            siz: SizSegment {
                rsiz: 0,
                width: width as u32,
                height: height as u32,
                x_origin: 0,
                y_origin: 0,
                tile_width: width as u32,
                tile_height: height as u32,
                tile_x_origin: 0,
                tile_y_origin: 0,
                components: vec![ComponentSiz {
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                }],
            },
            cod: CodSegment {
                progression_order: ProgressionOrder::Lrcp,
                layers: 1,
                use_mct: false,
                decomposition_levels: levels,
                code_block_width: 64,
                code_block_height: 64,
                code_block_style: CodeBlockStyle::default(),
                transform: WaveletTransform::Irreversible97,
                uses_precincts: false,
                sop_markers: false,
                eph_markers: false,
                precinct_sizes: Vec::new(),
            },
            qcd: QcdSegment {
                style: QuantizationStyle::ScalarExpounded,
                guard_bits: 1,
                steps: vec![QuantizationStep {
                    exponent: 8,
                    mantissa: 0,
                }],
            },
            qcc: Vec::new(),
            coc: Vec::new(),
            comment_count: 0,
        }
    }

    /// Deterministic dequantised subband plane with plenty of values past the
    /// byte range, so clamping is exercised as well as rounding.
    fn gray_plane(width: usize, height: usize) -> Vec<f32> {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        (0..width * height)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / 65536.0 - 0.5) * 400.0
            })
            .collect()
    }

    fn gray_target<'a>(
        data: &'a mut [u8],
        stride: usize,
        origin: (usize, usize),
        source: (usize, usize),
        size: (usize, usize),
    ) -> PackedWriteTarget<'a> {
        PackedWriteTarget {
            data,
            stride,
            channels: 1,
            origin_x: origin.0,
            origin_y: origin.1,
            source_x: source.0,
            source_y: source.1,
            width: size.0,
            height: size.1,
            layout: PackedLayout::Sequential,
        }
    }

    #[test]
    fn fused_gray_97_matches_the_planar_path() {
        // Odd plane sizes and a strided sub-rectangle target: the fused final
        // level must produce exactly the planar bytes in both shapes.
        for &(width, height, levels) in &[(37usize, 23usize, 1u8), (64, 48, 3), (5, 9, 2)] {
            let header = gray_97_header(width, height, levels);
            let plane = gray_plane(width, height);

            let mut stats = StatsSink::disabled();
            let planar = reconstruct_irreversible_97_centered(
                &header,
                plane.clone(),
                width,
                height,
                &mut stats,
            )
            .expect("planar");

            // Whole plane.
            let mut want = vec![0u8; width * height];
            write_gray_plane_f32(
                &planar,
                width,
                128.0,
                255,
                &mut gray_target(&mut want, width, (0, 0), (0, 0), (width, height)),
                1,
            );
            let mut got = vec![0u8; width * height];
            reconstruct_gray_97_fused_into(
                &header,
                plane.clone(),
                width,
                height,
                8,
                &mut gray_target(&mut got, width, (0, 0), (0, 0), (width, height)),
                1,
                &mut stats,
            )
            .expect("fused");
            assert_eq!(got, want, "{width}x{height} levels {levels}");

            // Sub-rectangle into a wider, offset buffer.
            if width > 6 && height > 6 {
                let (sx, sy, w, h) = (2usize, 3usize, width - 4, height - 5);
                let (ox, oy, stride) = (3usize, 1usize, width + 5);
                let rows = oy + h;
                let mut want = vec![0xAAu8; stride * rows];
                write_gray_plane_f32(
                    &planar,
                    width,
                    128.0,
                    255,
                    &mut gray_target(&mut want, stride, (ox, oy), (sx, sy), (w, h)),
                    1,
                );
                let mut got = vec![0xAAu8; stride * rows];
                reconstruct_gray_97_fused_into(
                    &header,
                    plane.clone(),
                    width,
                    height,
                    8,
                    &mut gray_target(&mut got, stride, (ox, oy), (sx, sy), (w, h)),
                    1,
                    &mut stats,
                )
                .expect("fused window");
                assert_eq!(got, want, "window of {width}x{height} levels {levels}");
            }
        }
    }

    /// The banded gray writers produce the bytes of the single-band run: a
    /// band boundary restarts the 9/7 synthesis ring mid-image, and each row
    /// must still come out the same.
    #[test]
    fn banded_gray_output_matches_one_band() {
        let (width, height, levels) = (640usize, 451usize, 4u8);
        let header = gray_97_header(width, height, levels);
        let plane = gray_plane(width, height);
        let mut stats = StatsSink::disabled();
        // A sub-rectangle into a wider, offset buffer, so band and row
        // offsets all matter.
        let (sx, sy, w, h) = (2usize, 3usize, width - 4, height - 5);
        let (ox, oy, stride) = (3usize, 1usize, width + 5);
        let decode = |workers: usize, stats: &mut StatsSink<'_>| {
            let mut out = vec![0xAAu8; stride * (oy + h)];
            reconstruct_gray_97_fused_into(
                &header,
                plane.clone(),
                width,
                height,
                8,
                &mut gray_target(&mut out, stride, (ox, oy), (sx, sy), (w, h)),
                workers,
                stats,
            )
            .expect("fused");
            out
        };
        let one_band = decode(1, &mut stats);
        assert_eq!(decode(3, &mut stats), one_band);

        let integers: Vec<i32> = plane.iter().map(|&sample| sample as i32).collect();
        let write = |workers: usize| {
            let mut out = vec![0xAAu8; stride * (oy + h)];
            write_gray_plane_i32(
                &integers,
                width,
                128,
                255,
                &mut gray_target(&mut out, stride, (ox, oy), (sx, sy), (w, h)),
                workers,
            );
            out
        };
        assert_eq!(write(3), write(1));
    }
    #[test]
    fn fused_ict_pack_matches_staged_ict_then_finalize() {
        // Byte-identical to inverse_ict + centered_f32_to_u8 + sequential RGB interleave.
        let n = 64usize;
        let y: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 20.0).collect();
        let cb: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 5.0).collect();
        let cr: Vec<f32> = (0..n).map(|i| 10.0 - (i as f32) * 0.3).collect();

        let mut y_s = y.clone();
        let mut cb_s = cb.clone();
        let mut cr_s = cr.clone();
        crate::simd::scalar::inverse_ict(&mut y_s, &mut cb_s, &mut cr_s);
        let mut staged = Vec::with_capacity(n * 3);
        for i in 0..n {
            staged.push(finalize_centered_f32_u8(y_s[i]));
            staged.push(finalize_centered_f32_u8(cb_s[i]));
            staged.push(finalize_centered_f32_u8(cr_s[i]));
        }

        let mut fused = vec![0u8; n * 3];
        let w = n; // 1-row plane for simplicity
        fuse_pack_f32_into(
            &y,
            &cb,
            &cr,
            None,
            true,
            PackedLayout::Sequential,
            3,
            n,
            w,
            &mut PackedWriteTarget {
                data: &mut fused,
                stride: w * 3,
                channels: 3,
                origin_x: 0,
                origin_y: 0,
                source_x: 0,
                source_y: 0,
                width: w,
                height: 1,
                layout: PackedLayout::Sequential,
            },
            1,
        )
        .expect("fuse");
        assert_eq!(fused, staged);
    }

    #[test]
    fn fused_rct_pack_matches_staged_rct_then_finalize() {
        let n = 48usize;
        let y: Vec<i32> = (0..n).map(|i| (i as i32) - 24).collect();
        let db: Vec<i32> = (0..n).map(|i| (i as i32) % 17 - 8).collect();
        let dr: Vec<i32> = (0..n).map(|i| 9 - (i as i32) % 19).collect();

        let mut y_s = y.clone();
        let mut db_s = db.clone();
        let mut dr_s = dr.clone();
        crate::simd::scalar::inverse_rct(&mut y_s, &mut db_s, &mut dr_s);
        let mut staged = Vec::with_capacity(n * 3);
        for i in 0..n {
            staged.push(finalize_centered_i32_u8(y_s[i]));
            staged.push(finalize_centered_i32_u8(db_s[i]));
            staged.push(finalize_centered_i32_u8(dr_s[i]));
        }

        let mut fused = vec![0u8; n * 3];
        fuse_pack_i32_into(
            &y,
            &db,
            &dr,
            None,
            true,
            PackedLayout::Sequential,
            3,
            n,
            n,
            &mut PackedWriteTarget {
                data: &mut fused,
                stride: n * 3,
                channels: 3,
                origin_x: 0,
                origin_y: 0,
                source_x: 0,
                source_y: 0,
                width: n,
                height: 1,
                layout: PackedLayout::Sequential,
            },
            1,
        )
        .expect("fuse");
        assert_eq!(fused, staged);
    }

    #[test]
    fn sycc420_packed_matches_upsample_then_sycc_oracle() {
        // 4x4 luma, 2x2 chroma; nearest upsample + sycc_to_rgb vs fused kernel.
        let yw = 4usize;
        let yh = 4usize;
        let y: Vec<i32> = (0..16).map(|i| 16 + i * 8).collect();
        let cb: Vec<i32> = vec![100, 120, 140, 160];
        let cr: Vec<i32> = vec![90, 110, 130, 150];
        let mut expanded = vec![
            y.clone(),
            upsample_chroma_nearest(&cb, 2, 2, yw, yh, 2, 2),
            upsample_chroma_nearest(&cr, 2, 2, yw, yh, 2, 2),
        ];
        sycc_to_rgb_in_place(&mut expanded, 8);
        let mut oracle = Vec::with_capacity(yw * yh * 3);
        for i in 0..yw * yh {
            oracle.push(expanded[0][i] as u8);
            oracle.push(expanded[1][i] as u8);
            oracle.push(expanded[2][i] as u8);
        }

        // Replay fused sampling formula on the same finalized planes.
        let mut fused = vec![0u8; yw * yh * 3];
        let offset = 128i32;
        let max_sample = 255i32;
        for yy in 0..yh {
            let cy = (yy / 2).min(1);
            for xx in 0..yw {
                let cx = (xx / 2).min(1);
                let yv = y[yy * yw + xx];
                let cbv = cb[cy * 2 + cx] - offset;
                let crv = cr[cy * 2 + cx] - offset;
                let r = (yv + (1.402 * crv as f32) as i32).clamp(0, max_sample) as u8;
                let g = (yv - (0.344 * cbv as f32 + 0.714 * crv as f32) as i32).clamp(0, max_sample)
                    as u8;
                let b = (yv + (1.772 * cbv as f32) as i32).clamp(0, max_sample) as u8;
                let o = (yy * yw + xx) * 3;
                fused[o] = r;
                fused[o + 1] = g;
                fused[o + 2] = b;
            }
        }
        assert_eq!(fused, oracle);
    }

    #[test]
    fn lattice_aligned_origin_accepts_zero_and_power_of_two_grids() {
        assert!(lattice_aligned_origin(0, 0, 0));
        assert!(lattice_aligned_origin(0, 0, 5));
        assert!(lattice_aligned_origin(32, 64, 5)); // 2^5 = 32
        assert!(lattice_aligned_origin(128, 256, 6));
        assert!(!lattice_aligned_origin(1, 0, 1));
        assert!(!lattice_aligned_origin(0, 16, 5)); // 16 not multiple of 32
        assert!(!lattice_aligned_origin(48, 0, 5));
    }

    #[test]
    fn lattice_aligned_97_inverse_matches_origin_zero_optimized_path() {
        // A nonzero origin that is still lattice-aligned must produce the same
        // reconstruction as the origin-zero optimized backend on the same local
        // coefficient buffer (every synthesis phase is even).
        let width = 17usize;
        let height = 13usize;
        let levels = 3u8;
        let origin = 1usize << levels; // 8
        let mut coeffs: Vec<f32> = (0..width * height)
            .map(|i| (i as f32 * 0.37) - 40.0)
            .collect();
        let mut optimized = coeffs.clone();
        let mut phase_aware = coeffs.clone();
        crate::dwt::inverse_97_2d_in_place(&mut optimized, width, height, levels);
        crate::dwt::inverse_97_2d_in_place_at(
            &mut phase_aware,
            width,
            height,
            levels,
            origin,
            origin,
        )
        .expect("phase-aware inverse");
        for (a, b) in optimized.iter().zip(&phase_aware) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        // Sanity: the lattice helper routes this origin to the common path.
        assert!(lattice_aligned_origin(origin, origin, levels));
        let _ = &mut coeffs;
    }

    #[test]
    fn sycc_to_rgb_matches_openjpeg_reference() {
        // These are the exact codes OpenJPEG's `sycc_to_rgb`
        // (src/bin/common/color.c) produces: integer luma plus the `(int)`
        // (truncate-toward-zero) chroma term with coefficients
        // 1.402 / 0.344 / 0.714 / 1.772, clamped to [0, 255]. Neutral chroma
        // (Cb=Cr=128) is a grayscale ramp; the BT.601 primaries saturate one
        // channel. Hand-computed against the reference formula, not round-to-
        // nearest, so the decoder stays bit-exact with `opj_decompress`.
        let mut planes = vec![
            vec![0, 128, 255, 76, 150, 29],    // Y
            vec![128, 128, 128, 85, 44, 255],  // Cb
            vec![128, 128, 128, 255, 21, 107], // Cr
        ];
        sycc_to_rgb_in_place(&mut planes, 8);
        let px = |i: usize| (planes[0][i], planes[1][i], planes[2][i]);
        assert_eq!(px(0), (0, 0, 0));
        assert_eq!(px(1), (128, 128, 128));
        assert_eq!(px(2), (255, 255, 255));
        assert_eq!(px(3), (254, 1, 0), "red primary");
        assert_eq!(px(4), (0, 255, 2), "green primary");
        assert_eq!(px(5), (0, 1, 254), "blue primary");
    }

    #[test]
    fn upsample_chroma_nearest_replicates_2x2_blocks() {
        // A 2x2 chroma plane upsampled to a full 4:2:0 (dx=dy=2) 4x4 image:
        // every chroma sample fills the 2x2 block anchored at its top-left,
        // matching OpenJPEG's `sycc420_to_rgb` replication for a (0,0)-origin
        // image.
        let src = vec![10, 20, 30, 40];
        let out = upsample_chroma_nearest(&src, 2, 2, 4, 4, 2, 2);
        assert_eq!(
            out,
            vec![
                10, 10, 20, 20, //
                10, 10, 20, 20, //
                30, 30, 40, 40, //
                30, 30, 40, 40, //
            ]
        );
    }

    #[test]
    fn upsample_chroma_nearest_handles_odd_full_dimensions() {
        // Odd full width/height (5x3): the last column/row reuse the final
        // chroma column/row, exactly as OpenJPEG's odd-dimension tail does with
        // `cw = ceil(5/2) = 3`, `ch = ceil(3/2) = 2`.
        let src = vec![
            1, 2, 3, //
            4, 5, 6, //
        ];
        let out = upsample_chroma_nearest(&src, 3, 2, 5, 3, 2, 2);
        assert_eq!(
            out,
            vec![
                1, 1, 2, 2, 3, //
                1, 1, 2, 2, 3, //
                4, 4, 5, 5, 6, //
            ]
        );
    }

    #[test]
    fn inverse_ict_uses_centered_unclipped_chroma() {
        let mut planes = vec![vec![0.0], vec![80.25], vec![-30.5]];

        inverse_ict_centered(&mut planes).expect("inverse ict");

        assert_eq!(finalize_f32_samples(planes.remove(0), 8), vec![85]);
        assert_eq!(finalize_f32_samples(planes.remove(0), 8), vec![122]);
        assert_eq!(
            finalize_f32_samples(planes.remove(0), 8),
            vec![270_i32.clamp(0, 255)]
        );
    }

    #[test]
    fn inverse_rct_uses_centered_unclipped_differences() {
        let mut planes = vec![vec![10], vec![80], vec![-30]];

        inverse_rct_centered(&mut planes).expect("inverse rct");

        assert_eq!(finalize_i32_samples(planes.remove(0), 8), vec![96]);
        assert_eq!(finalize_i32_samples(planes.remove(0), 8), vec![126]);
        assert_eq!(finalize_i32_samples(planes.remove(0), 8), vec![206]);
    }

    #[test]
    fn irreversible_finalization_rounds_and_clamps_without_libm() {
        assert_eq!(
            finalize_f32_samples(vec![-129.0, -128.5, -127.5, 0.49, 0.5, 127.6, 200.0], 8),
            vec![0, 0, 1, 128, 129, 255, 255]
        );
    }

    #[test]
    fn avx2_gray_and_sycc_parity() {
        for len in (0..=67).chain(300..=305) {
            let f_row: Vec<f32> = (0..len)
                .map(|i| match i % 11 {
                    0 => f32::NAN,
                    1 => -200.0,
                    2 => 200.0,
                    _ => ((i * 19 % 256) as f32) - 128.25,
                })
                .collect();
            let mut got_f = vec![0x55u8; len];
            finalize_gray_row_f32(&mut got_f, &f_row, 128.0, 255);
            let exp_f: Vec<u8> = f_row
                .iter()
                .map(|&s| (s + 128.0 + 0.5).clamp(0.0, 255.0) as u8)
                .collect();
            assert_eq!(got_f, exp_f, "finalize_gray_row_f32 len={len}");

            let i_row: Vec<i32> = (0..len)
                .map(|i| match i % 13 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => -129,
                    3 => 128,
                    _ => ((i * 23 % 320) as i32) - 160,
                })
                .collect();
            let mut got_i = vec![0x55u8; len];
            finalize_gray_row_i32(&mut got_i, &i_row, 128, 255);
            let exp_i: Vec<u8> = i_row
                .iter()
                .map(|&s| s.saturating_add(128).clamp(0, 255) as u8)
                .collect();
            assert_eq!(got_i, exp_i, "finalize_gray_row_i32 len={len}");

            let y_in: Vec<i32> = (0..len).map(|i| (i * 17 % 280) as i32 - 10).collect();
            let cb_in: Vec<i32> = (0..len).map(|i| (i * 31 % 280) as i32 - 10).collect();
            let cr_in: Vec<i32> = (0..len).map(|i| (i * 43 % 280) as i32 - 10).collect();
            let mut got_planes = vec![y_in.clone(), cb_in.clone(), cr_in.clone()];
            sycc_to_rgb_in_place(&mut got_planes, 8);
            for k in 0..len {
                let y = y_in[k];
                let cb = cb_in[k] - 128;
                let cr = cr_in[k] - 128;
                assert_eq!(got_planes[0][k], (y + (1.402 * cr as f32) as i32).clamp(0, 255));
                assert_eq!(
                    got_planes[1][k],
                    (y - (0.344 * cb as f32 + 0.714 * cr as f32) as i32).clamp(0, 255)
                );
                assert_eq!(got_planes[2][k], (y + (1.772 * cb as f32) as i32).clamp(0, 255));
            }

            if len > 0 {
                assert_write_sycc_row_len(len, &y_in, &cb_in, &cr_in);
            }
        }
    }

    fn assert_write_sycc_row_len(len: usize, y_in: &[i32], cb_in: &[i32], cr_in: &[i32]) {
        for &dx1 in &[1usize, 2usize] {
            for &(layout, channels) in &[
                (PackedLayout::Sequential, 3usize),
                (PackedLayout::Sequential, 4),
                (PackedLayout::Rgbx, 4),
                (PackedLayout::Bgra, 4),
            ] {
                let cbw = len.div_ceil(dx1);
                let mut got = vec![0u8; len * channels];
                write_sycc_row(
                    y_in,
                    &cb_in[..cbw],
                    &cr_in[..cbw],
                    0,
                    dx1,
                    cbw,
                    128,
                    255,
                    channels,
                    layout,
                    &mut got,
                );
                let mut exp = vec![0u8; len * channels];
                for x in 0..len {
                    let cx = (x / dx1).min(cbw - 1);
                    let y = y_in[x];
                    let cb = cb_in[cx] - 128;
                    let cr = cr_in[cx] - 128;
                    let r = (y + (1.402 * cr as f32) as i32).clamp(0, 255) as u8;
                    let g = (y - (0.344 * cb as f32 + 0.714 * cr as f32) as i32)
                        .clamp(0, 255) as u8;
                    let b = (y + (1.772 * cb as f32) as i32).clamp(0, 255) as u8;
                    store_rgb_layout(
                        &mut exp[x * channels..(x + 1) * channels],
                        layout,
                        channels,
                        r,
                        g,
                        b,
                        255,
                    );
                }
                assert_eq!(got, exp, "write_sycc_row len={len} dx1={dx1} {layout:?}");
            }
        }
    }
}
