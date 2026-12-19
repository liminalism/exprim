//! Fused, streaming inverse 9/7 synthesis for lattice-aligned tiles.
//!
//! The classic in-place inverse runs two sweeps per resolution level — every
//! row through the horizontal lifting, then every column band through the
//! vertical lifting — so a plane that does not fit in cache is read and
//! written twice per level. This module instead walks each level once: every
//! input row is interleaved and lifted horizontally as it enters an eight-row
//! ring, the four vertical lifting steps run pipelined behind it (a step for
//! row `y` as soon as its neighbours have reached the previous step), and each
//! finished row leaves the ring once. Output goes to a separate buffer, so the
//! subband rows still waiting to be read are never overwritten; levels
//! ping-pong between two buffers.
//!
//! [`LevelSynth`] exposes one level as a row producer. A consumer can take the
//! finest level's rows straight out of the ring — the packed-RGB path pairs
//! three components' producers with the colour transform and byte packing, so
//! the full-resolution planes are never materialised. A producer can also
//! start part-way down (`first_row`): output row `y` depends on input rows
//! `y - 4 ..= y + 4` only, so a pipeline primed four rows early yields the
//! same values as one run from the top, which makes row bands independent.
//!
//! The arithmetic is exactly the sequence of `irrev97`'s in-place path —
//! scale, then `x += c * (left + right)` per lifting step, each in IEEE
//! single precision with no fused multiply-add — so the reconstructed samples
//! are bit-identical to it. `tests` checks that for both the scalar and the
//! `wide` kernels across sizes, levels, degenerate axes and band starts.

use super::InverseDwtTiming;
use super::irrev97::{ALPHA, BETA, DELTA, GAMMA, INV_K, K};
use super::{SplitSubbands, SubbandBuf, WindowedLevelGeom, WindowedSplitSubbands};
use crate::simd::Kernel;
#[cfg(feature = "simd")]
use wide::f32x8;

/// Output row `y` is final once input row `y + LAG` has entered the ring.
const LAG: usize = 4;
/// Ring slots. Rows referenced at step `r` lie in `[r - 5, r]` (the mirrored
/// bottom neighbour reaches back furthest), so eight slots never alias.
const RING: usize = 8;
/// L1D strip width for tiled horizontal+vertical 2-D synthesis.
/// A `264 * 8 * 4 B = 8.45 KB` ring fits cleanly inside a 32 KB L1D cache.
const STRIP_W: usize = 256;
/// Horizontal filter overlap on each side of a 9/7 strip.
const STRIP_OVERLAP: usize = 4;
/// Number of rows synthesized per strip-blocked batch in `LevelSynth`/`LevelSynthBorrowed`.
const STRIP_BATCH_ROWS: usize = 32;

/// Sizes of the resolutions `0 ..= levels` (coarse to fine): `sizes[k]` is the
/// output of synthesis level `k`, `sizes[0]` the LL band.
fn resolution_sizes(width: usize, height: usize, levels: usize) -> Vec<(usize, usize)> {
    let mut sizes = Vec::with_capacity(levels + 1);
    let (mut w, mut h) = (width, height);
    sizes.push((w, h));
    for _ in 0..levels {
        w = w.div_ceil(2);
        h = h.div_ceil(2);
        sizes.push((w, h));
    }
    sizes.reverse();
    sizes
}

/// Inverse 9/7 synthesis of `data` (standard nested subband layout, origin on
/// the decomposition lattice) through `levels` levels. Returns the
/// reconstructed plane; `data` is consumed and may be returned as-is when
/// there is nothing to do.
#[allow(dead_code)]
pub(crate) fn inverse_97_2d_even(
    data: Vec<f32>,
    width: usize,
    height: usize,
    levels: u8,
    kernel: Kernel,
    timing: Option<&mut InverseDwtTiming>,
) -> Vec<f32> {
    inverse_97_2d_even_with_pool(
        data,
        width,
        height,
        levels,
        kernel,
        timing,
        &crate::decode::Jp2BufferPool::disabled(),
    )
}

pub(crate) fn inverse_97_2d_even_with_pool(
    data: Vec<f32>,
    width: usize,
    height: usize,
    levels: u8,
    kernel: Kernel,
    timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
) -> Vec<f32> {
    inverse_97_2d_even_with_pool_workers(data, width, height, levels, kernel, timing, pool, 1)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inverse_97_2d_even_with_pool_workers(
    data: Vec<f32>,
    width: usize,
    height: usize,
    levels: u8,
    kernel: Kernel,
    mut timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
    workers: usize,
) -> Vec<f32> {
    debug_assert_eq!(data.len(), width * height);
    if width == 0 || height == 0 || levels == 0 {
        return data;
    }
    let prefix = inverse_97_2d_even_but_last_with_pool(
        data,
        width,
        height,
        levels,
        kernel,
        timing.as_deref_mut(),
        pool,
    );
    let level_start = timing.as_ref().map(|_| std::time::Instant::now());
    let mut out = pool.take_for_overwrite_f32(width * height);
    let horizontal_ns = prefix.synthesize_final_to_plane(
        kernel,
        &mut out,
        width,
        workers,
        timing.is_some(),
    );
    prefix.recycle(pool);
    if let (Some(timing), Some(start)) = (timing, level_start) {
        record_level(timing, start, horizontal_ns);
    }
    out
}

/// Inverse 9/7 synthesis from [`SplitSubbands<f32>`] to a full plane.
#[allow(dead_code)]
pub(crate) fn inverse_97_2d_even_split(
    split: SplitSubbands<f32>,
    levels: u8,
    kernel: Kernel,
    timing: Option<&mut InverseDwtTiming>,
) -> Vec<f32> {
    inverse_97_2d_even_split_with_pool(
        split,
        levels,
        kernel,
        timing,
        &crate::decode::Jp2BufferPool::disabled(),
    )
}

pub(crate) fn inverse_97_2d_even_split_with_pool(
    split: SplitSubbands<f32>,
    levels: u8,
    kernel: Kernel,
    mut timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
) -> Vec<f32> {
    let (width, height) = (split.width, split.height);
    if width == 0 || height == 0 || levels == 0 {
        split.hl1.park(pool);
        split.lh_hh1.park(pool);
        return split.coarse.into_vec_with_pool(pool);
    }
    let prefix = inverse_97_2d_even_but_last_split_with_pool_workers(
        split,
        levels,
        kernel,
        timing.as_deref_mut(),
        pool,
        1,
    );
    let level_start = timing.as_ref().map(|_| std::time::Instant::now());
    let mut out = pool.take_for_overwrite_f32(width * height);
    let horizontal_ns = prefix.synthesize_final_to_plane(
        kernel,
        &mut out,
        width,
        1,
        timing.is_some(),
    );
    prefix.recycle(pool);
    if let (Some(timing), Some(start)) = (timing, level_start) {
        record_level(timing, start, horizontal_ns);
    }
    out
}

pub(crate) fn inverse_97_2d_even_windowed_with_pool(
    mut windowed: WindowedSplitSubbands<f32>,
    levels: u8,
    kernel: Kernel,
    mut timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
) -> Vec<f32> {
    let (width, height) = (windowed.region_width, windowed.region_height);
    if width == 0 || height == 0 {
        return Vec::new();
    }
    if levels == 0 {
        let ll0 = std::mem::replace(&mut windowed.bands[0].buf, SubbandBuf::Zero { len: 0 });
        return ll0.into_vec_with_pool(pool);
    }
    let prefix = inverse_97_2d_even_but_last_windowed_with_pool(
        windowed,
        levels,
        kernel,
        timing.as_deref_mut(),
        pool,
    );
    let level_start = timing.as_ref().map(|_| std::time::Instant::now());
    let mut out = pool.take_for_overwrite_f32(width * height);
    let mut scratch = LevelSynthScratch::new();
    let horizontal_ns = {
        let mut synth = prefix.final_level_with_scratch(kernel, 0, &mut scratch);
        for y in 0..height {
            out[y * width..(y + 1) * width].copy_from_slice(synth.next_row());
        }
        synth.horizontal_ns
    };
    prefix.recycle(pool);
    if let (Some(timing), Some(start)) = (timing, level_start) {
        record_level(timing, start, horizontal_ns);
    }
    out
}

fn record_level(timing: &mut InverseDwtTiming, start: std::time::Instant, horizontal_ns: u64) {
    let total = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let horizontal = horizontal_ns.min(total);
    timing.horizontal_ns = timing.horizontal_ns.saturating_add(horizontal);
    timing.vertical_ns = timing.vertical_ns.saturating_add(total - horizontal);
    timing.level_ns.push(total);
}

enum PrefixBands {
    Monolithic {
        data: Vec<f32>,
        ll: Option<Vec<f32>>,
        ll_width: usize,
    },
    Split {
        ll1: SubbandBuf<f32>,
        hl1: SubbandBuf<f32>,
        lh_hh1: SubbandBuf<f32>,
    },
    Windowed {
        ll: SubbandBuf<f32>,
        hl: SubbandBuf<f32>,
        lh: SubbandBuf<f32>,
        hh: SubbandBuf<f32>,
        geom: WindowedLevelGeom,
    },
}

/// A plane with every synthesis level but the finest applied: the finest
/// level's LL input is `ll` (or the LL corner of `data` when there was only
/// one level) and its HL/LH/HH bands are still in `data` or in split subbands.
pub(crate) struct SynthesisPrefix {
    bands: PrefixBands,
    width: usize,
    height: usize,
}

/// Run all levels but the last. `levels` must be at least 1 and the plane
/// non-empty.
#[allow(dead_code)]
pub(crate) fn inverse_97_2d_even_but_last(
    data: Vec<f32>,
    width: usize,
    height: usize,
    levels: u8,
    kernel: Kernel,
    timing: Option<&mut InverseDwtTiming>,
) -> SynthesisPrefix {
    inverse_97_2d_even_but_last_with_pool(
        data,
        width,
        height,
        levels,
        kernel,
        timing,
        &crate::decode::Jp2BufferPool::disabled(),
    )
}

pub(crate) fn inverse_97_2d_even_but_last_with_pool(
    data: Vec<f32>,
    width: usize,
    height: usize,
    levels: u8,
    kernel: Kernel,
    mut timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
) -> SynthesisPrefix {
    debug_assert!(levels >= 1 && width > 0 && height > 0);
    debug_assert_eq!(data.len(), width * height);
    let levels = usize::from(levels);
    let sizes = resolution_sizes(width, height, levels);
    let mut prev: Option<Vec<f32>> = None;
    let mut spare: Vec<f32> = Vec::new();
    for level in 1..levels {
        let (rw, rh) = sizes[level];
        let need = rw * rh;
        let mut out = std::mem::take(&mut spare);
        if out.capacity() < need {
            pool.park_f32(out);
            out = pool.take_for_overwrite_f32(need);
        } else if out.len() < need {
            out.resize(need, 0.0);
        } else {
            out.truncate(need);
        }
        let source = match &prev {
            None => LlSource::Slice {
                rows: &data,
                stride: width,
            },
            Some(prev) => LlSource::Slice {
                rows: prev,
                stride: sizes[level - 1].0,
            },
        };
        let (hl, lh, hh) = monolithic_detail_sources(&data, width, rw, rh);
        let mut scratch = LevelSynthScratch::new();
        let level_start = timing.as_ref().map(|_| std::time::Instant::now());
        let mut horizontal_ns = 0u64;
        synthesize_window_strips_97(
            source,
            hl,
            lh,
            hh,
            rw,
            rh,
            kernel,
            0,
            rw,
            0,
            rh,
            &mut out,
            rw,
            &mut scratch,
            timing.is_some(),
            &mut horizontal_ns,
        );
        if let (Some(timing), Some(start)) = (timing.as_deref_mut(), level_start) {
            record_level(timing, start, horizontal_ns);
        }
        spare = prev.replace(out).unwrap_or_default();
    }
    pool.park_f32(spare);
    let ll_width = sizes[levels - 1].0;
    SynthesisPrefix {
        bands: PrefixBands::Monolithic {
            data,
            ll: prev,
            ll_width,
        },
        width,
        height,
    }
}

/// Run all levels but the last on [`SplitSubbands<f32>`], consuming and
/// freeing `split.coarse` so retained prefix storage stays `width * height`
/// (`4 B/px`) instead of `5/4 * width * height` (`5 B/px`).
#[allow(dead_code)]
pub(crate) fn inverse_97_2d_even_but_last_split(
    split: SplitSubbands<f32>,
    levels: u8,
    kernel: Kernel,
    timing: Option<&mut InverseDwtTiming>,
) -> SynthesisPrefix {
    inverse_97_2d_even_but_last_split_with_pool(
        split,
        levels,
        kernel,
        timing,
        &crate::decode::Jp2BufferPool::disabled(),
    )
}

pub(crate) fn inverse_97_2d_even_but_last_split_with_pool(
    split: SplitSubbands<f32>,
    levels: u8,
    kernel: Kernel,
    timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
) -> SynthesisPrefix {
    inverse_97_2d_even_but_last_split_with_pool_workers(split, levels, kernel, timing, pool, 1)
}

pub(crate) fn inverse_97_2d_even_but_last_split_with_pool_workers(
    split: SplitSubbands<f32>,
    levels: u8,
    kernel: Kernel,
    timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
    workers: usize,
) -> SynthesisPrefix {
    debug_assert!(levels >= 1 && split.width > 0 && split.height > 0);
    let sn = split.width.div_ceil(2);
    let sv = split.height.div_ceil(2);
    let ll1 = match split.coarse {
        SubbandBuf::Zero { len } => SubbandBuf::Zero { len },
        SubbandBuf::Plane(coarse) => {
            let ll1 = if levels > 1 {
                inverse_97_2d_even_with_pool_workers(
                    coarse,
                    sn,
                    sv,
                    levels - 1,
                    kernel,
                    timing,
                    pool,
                    workers,
                )
            } else {
                coarse
            };
            SubbandBuf::Plane(ll1)
        }
    };
    SynthesisPrefix {
        width: split.width,
        height: split.height,
        bands: PrefixBands::Split {
            ll1,
            hl1: split.hl1,
            lh_hh1: split.lh_hh1,
        },
    }
}

pub(crate) fn inverse_97_2d_even_but_last_windowed_with_pool(
    mut windowed: WindowedSplitSubbands<f32>,
    levels: u8,
    kernel: Kernel,
    mut timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
) -> SynthesisPrefix {
    debug_assert!(levels >= 1 && windowed.region_width > 0 && windowed.region_height > 0);
    let levels_usize = usize::from(levels);
    debug_assert_eq!(windowed.levels.len(), levels_usize);
    let mut ll = std::mem::replace(&mut windowed.bands[0].buf, SubbandBuf::Zero { len: 0 });
    for level_idx in 0..levels_usize - 1 {
        let geom = windowed.levels[level_idx];
        let base = 1 + level_idx * 3;
        let hl = std::mem::replace(&mut windowed.bands[base].buf, SubbandBuf::Zero { len: 0 });
        let lh = std::mem::replace(&mut windowed.bands[base + 1].buf, SubbandBuf::Zero { len: 0 });
        let hh = std::mem::replace(&mut windowed.bands[base + 2].buf, SubbandBuf::Zero { len: 0 });
        ll = synthesize_windowed_level_97(
            ll,
            hl,
            lh,
            hh,
            geom,
            kernel,
            timing.as_deref_mut(),
            pool,
        );
    }
    let last_idx = levels_usize - 1;
    let geom = windowed.levels[last_idx];
    let base = 1 + last_idx * 3;
    let hl = std::mem::replace(&mut windowed.bands[base].buf, SubbandBuf::Zero { len: 0 });
    let lh = std::mem::replace(&mut windowed.bands[base + 1].buf, SubbandBuf::Zero { len: 0 });
    let hh = std::mem::replace(&mut windowed.bands[base + 2].buf, SubbandBuf::Zero { len: 0 });
    SynthesisPrefix {
        width: windowed.region_width,
        height: windowed.region_height,
        bands: PrefixBands::Windowed {
            ll,
            hl,
            lh,
            hh,
            geom,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_windowed_level_97(
    ll: SubbandBuf<f32>,
    hl: SubbandBuf<f32>,
    lh: SubbandBuf<f32>,
    hh: SubbandBuf<f32>,
    geom: WindowedLevelGeom,
    kernel: Kernel,
    timing: Option<&mut InverseDwtTiming>,
    pool: &crate::decode::Jp2BufferPool,
) -> SubbandBuf<f32> {
    let out_w = geom.out_x1 - geom.out_x0;
    let out_h = geom.out_y1 - geom.out_y0;
    if ll.is_zero() && hl.is_zero() && lh.is_zero() && hh.is_zero() {
        return SubbandBuf::Zero { len: out_w * out_h };
    }
    let local_w = geom.low_w + geom.hi_w;
    let local_h = geom.low_h + geom.hi_h;
    let local_ox0 = geom.out_x0 - 2 * geom.wx0;
    let local_oy0 = geom.out_y0 - 2 * geom.wy0;
    let level_start = timing.as_ref().map(|_| std::time::Instant::now());
    let mut out = pool.take_for_overwrite_f32(out_w * out_h);
    let mut scratch = LevelSynthScratch::new();
    let mut horizontal_ns = 0u64;
    synthesize_window_strips_97(
        LlSource::from_buf(&ll, geom.low_w),
        LlSource::from_buf(&hl, geom.hi_w),
        LlSource::from_buf(&lh, geom.low_w),
        LlSource::from_buf(&hh, geom.hi_w),
        local_w,
        local_h,
        kernel,
        local_ox0,
        out_w,
        local_oy0,
        out_h,
        &mut out,
        out_w,
        &mut scratch,
        timing.is_some(),
        &mut horizontal_ns,
    );
    ll.park(pool);
    hl.park(pool);
    lh.park(pool);
    hh.park(pool);
    if let (Some(timing), Some(start)) = (timing, level_start) {
        record_level(timing, start, horizontal_ns);
    }
    SubbandBuf::Plane(out)
}

impl SynthesisPrefix {
    /// Build a synthesis prefix from split subbands, parallelizing coarse
    /// synthesis levels across up to `workers` threads when `workers > 1`.
    pub(crate) fn from_split_with_pool_workers(
        split: SplitSubbands<f32>,
        levels: u8,
        kernel: Kernel,
        timing: Option<&mut InverseDwtTiming>,
        pool: &crate::decode::Jp2BufferPool,
        workers: usize,
    ) -> Self {
        inverse_97_2d_even_but_last_split_with_pool_workers(
            split, levels, kernel, timing, pool, workers,
        )
    }

    /// Return all owned subband planes to `pool` once synthesis has finished.
    pub(crate) fn recycle(self, pool: &crate::decode::Jp2BufferPool) {
        match self.bands {
            PrefixBands::Monolithic { data, ll, .. } => {
                if let Some(ll) = ll {
                    pool.park_f32(ll);
                }
                pool.park_f32(data);
            }
            PrefixBands::Split { ll1, hl1, lh_hh1 } => {
                ll1.park(pool);
                hl1.park(pool);
                lh_hh1.park(pool);
            }
            PrefixBands::Windowed {
                ll, hl, lh, hh, ..
            } => {
                ll.park(pool);
                hl.park(pool);
                lh.park(pool);
                hh.park(pool);
            }
        }
    }

    /// A producer for the finest level's rows, starting at output row
    /// `first_row`.
    pub(crate) fn final_level(&self, kernel: Kernel, first_row: usize) -> LevelSynth<'_> {
        let slices = self.final_slices();
        LevelSynth::new_with_crop(
            slices.ll,
            slices.hl,
            slices.lh,
            slices.hh,
            slices.rw,
            slices.rh,
            kernel,
            slices.out_y0 + first_row,
            slices.out_x0,
            slices.out_w,
            false,
        )
    }

    /// Reuse an existing [`LevelSynthScratch`] across row bands so worker
    /// threads do not reallocate ring buffers per band.
    pub(crate) fn final_level_with_scratch<'a>(
        &'a self,
        kernel: Kernel,
        first_row: usize,
        scratch: &'a mut LevelSynthScratch,
    ) -> LevelSynthBorrowed<'a> {
        let slices = self.final_slices();
        LevelSynthBorrowed::new(
            slices.ll,
            slices.hl,
            slices.lh,
            slices.hh,
            slices.rw,
            slices.rh,
            kernel,
            slices.out_y0 + first_row,
            slices.out_x0,
            slices.out_w,
            scratch,
        )
    }

    fn synthesize_final_to_plane(
        &self,
        kernel: Kernel,
        out: &mut [f32],
        out_stride: usize,
        workers: usize,
        timed: bool,
    ) -> u64 {
        use rayon::prelude::*;
        let slices = self.final_slices();
        if workers > 1 && self.width * self.height >= 256 * 1024 && !timed {
            let rows_per_band = self.height.div_ceil(workers * 2).max(16);
            out.par_chunks_mut(rows_per_band * out_stride)
                .enumerate()
                .for_each(|(band, chunk)| {
                    let y_start = band * rows_per_band;
                    let band_rows = chunk.len() / out_stride;
                    let mut scratch = LevelSynthScratch::new();
                    let mut hns = 0u64;
                    synthesize_window_strips_97(
                        slices.ll,
                        slices.hl,
                        slices.lh,
                        slices.hh,
                        slices.rw,
                        slices.rh,
                        kernel,
                        slices.out_x0,
                        slices.out_w,
                        slices.out_y0 + y_start,
                        band_rows,
                        chunk,
                        out_stride,
                        &mut scratch,
                        false,
                        &mut hns,
                    );
                });
            return 0;
        }
        let mut scratch = LevelSynthScratch::new();
        let mut hns = 0u64;
        synthesize_window_strips_97(
            slices.ll,
            slices.hl,
            slices.lh,
            slices.hh,
            slices.rw,
            slices.rh,
            kernel,
            slices.out_x0,
            slices.out_w,
            slices.out_y0,
            self.height,
            out,
            out_stride,
            &mut scratch,
            timed,
            &mut hns,
        );
        hns
    }

    fn final_slices(&self) -> FinalSlices97<'_> {
        let sn = self.width.div_ceil(2);
        let dn = self.width - sn;
        let sv = self.height.div_ceil(2);
        match &self.bands {
            PrefixBands::Monolithic { data, ll, ll_width } => {
                let source = match ll {
                    None => LlSource::Slice {
                        rows: data,
                        stride: self.width,
                    },
                    Some(ll) => LlSource::Slice {
                        rows: ll,
                        stride: *ll_width,
                    },
                };
                let hl = if dn > 0 {
                    LlSource::Slice {
                        rows: &data[sn..],
                        stride: self.width,
                    }
                } else {
                    LlSource::Zero
                };
                let lh = if sv < self.height {
                    LlSource::Slice {
                        rows: &data[sv * self.width..],
                        stride: self.width,
                    }
                } else {
                    LlSource::Zero
                };
                let hh = if sv < self.height && dn > 0 {
                    LlSource::Slice {
                        rows: &data[sv * self.width + sn..],
                        stride: self.width,
                    }
                } else {
                    LlSource::Zero
                };
                FinalSlices97 {
                    ll: source,
                    hl,
                    lh,
                    hh,
                    rw: self.width,
                    rh: self.height,
                    out_x0: 0,
                    out_y0: 0,
                    out_w: self.width,
                }
            }
            PrefixBands::Split { ll1, hl1, lh_hh1 } => {
                let (lh, hh) = match lh_hh1 {
                    SubbandBuf::Zero { .. } => (LlSource::Zero, LlSource::Zero),
                    SubbandBuf::Plane(buf) if buf.is_empty() => (LlSource::Zero, LlSource::Zero),
                    SubbandBuf::Plane(buf) => (
                        LlSource::Slice {
                            rows: buf,
                            stride: self.width,
                        },
                        if dn > 0 {
                            LlSource::Slice {
                                rows: &buf[sn..],
                                stride: self.width,
                            }
                        } else {
                            LlSource::Zero
                        },
                    ),
                };
                FinalSlices97 {
                    ll: LlSource::from_buf(ll1, sn),
                    hl: LlSource::from_buf(hl1, dn),
                    lh,
                    hh,
                    rw: self.width,
                    rh: self.height,
                    out_x0: 0,
                    out_y0: 0,
                    out_w: self.width,
                }
            }
            PrefixBands::Windowed {
                ll,
                hl,
                lh,
                hh,
                geom,
            } => FinalSlices97 {
                ll: LlSource::from_buf(ll, geom.low_w),
                hl: LlSource::from_buf(hl, geom.hi_w),
                lh: LlSource::from_buf(lh, geom.low_w),
                hh: LlSource::from_buf(hh, geom.hi_w),
                rw: geom.low_w + geom.hi_w,
                rh: geom.low_h + geom.hi_h,
                out_x0: geom.out_x0 - 2 * geom.wx0,
                out_y0: geom.out_y0 - 2 * geom.wy0,
                out_w: self.width,
            },
        }
    }

    /// Width of the finest level.
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Height of the finest level.
    pub(crate) fn height(&self) -> usize {
        self.height
    }
}

struct FinalSlices97<'a> {
    ll: LlSource<'a>,
    hl: LlSource<'a>,
    lh: LlSource<'a>,
    hh: LlSource<'a>,
    rw: usize,
    rh: usize,
    out_x0: usize,
    out_y0: usize,
    out_w: usize,
}

/// Where a level's subband rows come from.
#[derive(Clone, Copy)]
enum LlSource<'a> {
    Zero,
    Slice { rows: &'a [f32], stride: usize },
}

impl<'a> LlSource<'a> {
    fn from_buf(buf: &'a SubbandBuf<f32>, stride: usize) -> Self {
        match buf {
            SubbandBuf::Zero { .. } => Self::Zero,
            SubbandBuf::Plane(rows) if stride == 0 || rows.is_empty() => Self::Zero,
            SubbandBuf::Plane(rows) => Self::Slice { rows, stride },
        }
    }

    #[inline]
    fn row(self, index: usize, len: usize, zero_row: &'a [f32]) -> (&'a [f32], bool) {
        match self {
            Self::Zero => (&zero_row[..len], true),
            Self::Slice { rows, stride } => (&rows[index * stride..index * stride + len], false),
        }
    }
}

/// Reusable scratch buffers for [`LevelSynthBorrowed`].
#[derive(Default)]
pub(crate) struct LevelSynthScratch {
    lo: Vec<f32>,
    hi: Vec<f32>,
    ring: Vec<f32>,
    zero_row: Vec<f32>,
    batch_out: Vec<f32>,
}

impl LevelSynthScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn prepare(&mut self, rw: usize) {
        let sn = rw.div_ceil(2);
        let dn = rw - sn;
        if self.lo.len() < sn + 2 {
            self.lo.resize(sn + 2, 0.0);
        }
        if self.hi.len() < dn + 2 {
            self.hi.resize(dn + 2, 0.0);
        }
        if self.ring.len() < rw * RING {
            self.ring.resize(rw * RING, 0.0);
        }
        if self.zero_row.len() < rw {
            self.zero_row.resize(rw, 0.0);
        }
    }

    fn prepare_batch(&mut self, out_w: usize, rows: usize) {
        let need = out_w * rows;
        if self.batch_out.len() < need {
            self.batch_out.resize(need, 0.0);
        }
    }
}

fn monolithic_detail_sources<'a>(
    bands: &'a [f32],
    band_stride: usize,
    rw: usize,
    rh: usize,
) -> (LlSource<'a>, LlSource<'a>, LlSource<'a>) {
    let sn = rw.div_ceil(2);
    let dn = rw - sn;
    let sv = rh.div_ceil(2);
    let hl = if dn > 0 {
        LlSource::Slice {
            rows: &bands[sn..],
            stride: band_stride,
        }
    } else {
        LlSource::Zero
    };
    let lh = if sv < rh {
        LlSource::Slice {
            rows: &bands[sv * band_stride..],
            stride: band_stride,
        }
    } else {
        LlSource::Zero
    };
    let hh = if sv < rh && dn > 0 {
        LlSource::Slice {
            rows: &bands[sv * band_stride + sn..],
            stride: band_stride,
        }
    } else {
        LlSource::Zero
    };
    (hl, lh, hh)
}

#[allow(clippy::too_many_arguments)]
fn synthesize_window_strips_97(
    source: LlSource<'_>,
    hl: LlSource<'_>,
    lh: LlSource<'_>,
    hh: LlSource<'_>,
    rw: usize,
    rh: usize,
    kernel: Kernel,
    out_x0: usize,
    out_w: usize,
    y_start: usize,
    y_count: usize,
    out: &mut [f32],
    out_stride: usize,
    scratch: &mut LevelSynthScratch,
    timed: bool,
    horizontal_ns: &mut u64,
) {
    if out_w == 0 || y_count == 0 {
        return;
    }
    let sn = rw.div_ceil(2);
    let dn = rw - sn;
    let max_strip_rw = (STRIP_W + 2 * STRIP_OVERLAP + 2).min(rw);
    scratch.prepare(max_strip_rw);
    if scratch.zero_row.len() < rw {
        scratch.zero_row.resize(rw, 0.0);
    }

    let mut col_start = out_x0;
    let col_limit = out_x0 + out_w;
    while col_start < col_limit {
        let col_end = (col_start + STRIP_W).min(col_limit);
        let col_w = col_end - col_start;
        let pad_x0 = col_start.saturating_sub(STRIP_OVERLAP) & !1;
        let pad_x1 = if col_end + STRIP_OVERLAP >= rw {
            rw
        } else {
            ((col_end + STRIP_OVERLAP + 1) & !1).min(rw)
        };
        let local_rw = pad_x1 - pad_x0;
        let lo_start = pad_x0 / 2;
        let local_sn = pad_x1.div_ceil(2) - lo_start;
        let local_dn = (pad_x1 / 2).min(dn) - lo_start;
        let copy_x0 = col_start - pad_x0;
        let dst_x0 = col_start - out_x0;
        synthesize_single_strip_97(
            source,
            hl,
            lh,
            hh,
            sn,
            dn,
            rh,
            lo_start,
            local_sn,
            local_dn,
            local_rw,
            copy_x0,
            col_w,
            dst_x0,
            y_start,
            y_count,
            out,
            out_stride,
            kernel,
            scratch,
            timed,
            horizontal_ns,
        );
        col_start = col_end;
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_single_strip_97(
    source: LlSource<'_>,
    hl: LlSource<'_>,
    lh: LlSource<'_>,
    hh: LlSource<'_>,
    sn: usize,
    dn: usize,
    rh: usize,
    lo_start: usize,
    local_sn: usize,
    local_dn: usize,
    local_rw: usize,
    copy_x0: usize,
    col_w: usize,
    dst_x0: usize,
    y_start: usize,
    y_count: usize,
    out: &mut [f32],
    out_stride: usize,
    kernel: Kernel,
    scratch: &mut LevelSynthScratch,
    timed: bool,
    horizontal_ns: &mut u64,
) {
    if rh < 2 {
        let (lo_row, hi_row, all_zero) =
            input_row_slices_97(source, hl, lh, hh, sn + dn, sn, 0, &scratch.zero_row);
        let row_start = timed.then(std::time::Instant::now);
        if all_zero {
            out[dst_x0..dst_x0 + col_w].fill(0.0);
        } else {
            let lo_s = &lo_row[lo_start..lo_start + local_sn];
            let hi_s = &hi_row[lo_start..lo_start + local_dn];
            synth_row(
                lo_s,
                hi_s,
                &mut scratch.ring[..local_rw],
                1.0,
                &mut scratch.lo,
                &mut scratch.hi,
                kernel,
            );
            out[dst_x0..dst_x0 + col_w]
                .copy_from_slice(&scratch.ring[copy_x0..copy_x0 + col_w]);
        }
        if let Some(start) = row_start {
            *horizontal_ns = horizontal_ns
                .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        return;
    }

    let mut step = y_start.saturating_sub(LAG);
    for row_idx in 0..y_count {
        let y = y_start + row_idx;
        while step <= y + LAG {
            let r = step;
            step += 1;
            advance_strip_step_97(
                source,
                hl,
                lh,
                hh,
                sn,
                dn,
                rh,
                lo_start,
                local_sn,
                local_dn,
                local_rw,
                r,
                kernel,
                scratch,
                timed,
                horizontal_ns,
            );
        }
        let slot = (y % RING) * local_rw;
        let dst_off = row_idx * out_stride + dst_x0;
        out[dst_off..dst_off + col_w]
            .copy_from_slice(&scratch.ring[slot + copy_x0..slot + copy_x0 + col_w]);
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_strip_step_97(
    source: LlSource<'_>,
    hl: LlSource<'_>,
    lh: LlSource<'_>,
    hh: LlSource<'_>,
    sn: usize,
    dn: usize,
    rh: usize,
    lo_start: usize,
    local_sn: usize,
    local_dn: usize,
    local_rw: usize,
    r: usize,
    kernel: Kernel,
    scratch: &mut LevelSynthScratch,
    timed: bool,
    horizontal_ns: &mut u64,
) {
    if r < rh {
        let (lo_row, hi_row, all_zero) =
            input_row_slices_97(source, hl, lh, hh, sn + dn, sn, r, &scratch.zero_row);
        let row_scale = if r.is_multiple_of(2) { K } else { INV_K };
        let row_start = timed.then(std::time::Instant::now);
        let slot = (r % RING) * local_rw;
        if all_zero {
            scratch.ring[slot..slot + local_rw].fill(0.0);
        } else {
            let lo_s = &lo_row[lo_start..lo_start + local_sn];
            let hi_s = &hi_row[lo_start..lo_start + local_dn];
            synth_row(
                lo_s,
                hi_s,
                &mut scratch.ring[slot..slot + local_rw],
                row_scale,
                &mut scratch.lo,
                &mut scratch.hi,
                kernel,
            );
        }
        if let Some(start) = row_start {
            *horizontal_ns = horizontal_ns
                .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
    }
    lift_vertical_97(&mut scratch.ring, local_rw, rh, r, kernel);
}

/// One synthesis level as a row producer: `next_row` returns the output rows
/// in order from `first_row`.
pub(crate) struct LevelSynth<'a> {
    source: LlSource<'a>,
    hl: LlSource<'a>,
    lh: LlSource<'a>,
    hh: LlSource<'a>,
    rw: usize,
    rh: usize,
    /// Low-pass sample count horizontally.
    sn: usize,
    out_x0: usize,
    out_w: usize,
    kernel: Kernel,
    scratch: LevelSynthScratch,
    /// Next pipeline step (the input row it loads).
    step: usize,
    /// Next output row `next_row` returns.
    next: usize,
    /// Batch row cursor when strip-blocked (`rw > STRIP_W`).
    batch_pos: usize,
    batch_len: usize,
    /// Time spent in the horizontal synthesis, when timing was requested.
    timed: bool,
    horizontal_ns: u64,
}

impl<'a> LevelSynth<'a> {
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn new_split_4(
        source: LlSource<'a>,
        hl: LlSource<'a>,
        lh: LlSource<'a>,
        hh: LlSource<'a>,
        rw: usize,
        rh: usize,
        kernel: Kernel,
        first_row: usize,
        timed: bool,
    ) -> Self {
        Self::new_with_crop(
            source, hl, lh, hh, rw, rh, kernel, first_row, 0, rw, timed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_crop(
        source: LlSource<'a>,
        hl: LlSource<'a>,
        lh: LlSource<'a>,
        hh: LlSource<'a>,
        rw: usize,
        rh: usize,
        kernel: Kernel,
        first_row: usize,
        out_x0: usize,
        out_w: usize,
        timed: bool,
    ) -> Self {
        debug_assert!(rw > 0 && rh > 0 && first_row < rh);
        let sn = rw.div_ceil(2);
        let mut scratch = LevelSynthScratch::new();
        if rw <= STRIP_W {
            scratch.prepare(rw);
        } else {
            scratch.prepare_batch(out_w, STRIP_BATCH_ROWS);
        }
        Self {
            source,
            hl,
            lh,
            hh,
            rw,
            rh,
            sn,
            out_x0,
            out_w,
            kernel,
            scratch,
            step: first_row.saturating_sub(LAG),
            next: first_row,
            batch_pos: 0,
            batch_len: 0,
            timed,
            horizontal_ns: 0,
        }
    }

    /// The next output row, as a slice into the ring or batch buffer (valid until the next call).
    pub(crate) fn next_row(&mut self) -> &[f32] {
        if self.rw <= STRIP_W {
            let row = step_next_row_97(
                self.source,
                self.hl,
                self.lh,
                self.hh,
                self.rw,
                self.rh,
                self.sn,
                self.kernel,
                &mut self.scratch,
                &mut self.step,
                &mut self.next,
                self.timed,
                &mut self.horizontal_ns,
            );
            return &row[self.out_x0..self.out_x0 + self.out_w];
        }
        if self.batch_pos == self.batch_len {
            let rows = STRIP_BATCH_ROWS.min(self.rh - self.next);
            self.scratch.prepare_batch(self.out_w, rows);
            let mut out = std::mem::take(&mut self.scratch.batch_out);
            synthesize_window_strips_97(
                self.source,
                self.hl,
                self.lh,
                self.hh,
                self.rw,
                self.rh,
                self.kernel,
                self.out_x0,
                self.out_w,
                self.next,
                rows,
                &mut out,
                self.out_w,
                &mut self.scratch,
                self.timed,
                &mut self.horizontal_ns,
            );
            self.scratch.batch_out = out;
            self.next += rows;
            self.batch_pos = 0;
            self.batch_len = rows;
        }
        let off = self.batch_pos * self.out_w;
        self.batch_pos += 1;
        &self.scratch.batch_out[off..off + self.out_w]
    }
}

/// Borrowed-scratch synthesis producer for multi-band workers.
pub(crate) struct LevelSynthBorrowed<'a> {
    source: LlSource<'a>,
    hl: LlSource<'a>,
    lh: LlSource<'a>,
    hh: LlSource<'a>,
    rw: usize,
    rh: usize,
    sn: usize,
    out_x0: usize,
    out_w: usize,
    kernel: Kernel,
    scratch: &'a mut LevelSynthScratch,
    step: usize,
    next: usize,
    batch_pos: usize,
    batch_len: usize,
    horizontal_ns: u64,
}

impl<'a> LevelSynthBorrowed<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        source: LlSource<'a>,
        hl: LlSource<'a>,
        lh: LlSource<'a>,
        hh: LlSource<'a>,
        rw: usize,
        rh: usize,
        kernel: Kernel,
        first_row: usize,
        out_x0: usize,
        out_w: usize,
        scratch: &'a mut LevelSynthScratch,
    ) -> Self {
        debug_assert!(rw > 0 && rh > 0 && first_row < rh);
        if rw <= STRIP_W {
            scratch.prepare(rw);
        } else {
            scratch.prepare_batch(out_w, STRIP_BATCH_ROWS);
        }
        Self {
            source,
            hl,
            lh,
            hh,
            rw,
            rh,
            sn: rw.div_ceil(2),
            out_x0,
            out_w,
            kernel,
            scratch,
            step: first_row.saturating_sub(LAG),
            next: first_row,
            batch_pos: 0,
            batch_len: 0,
            horizontal_ns: 0,
        }
    }

    pub(crate) fn next_row(&mut self) -> &[f32] {
        if self.rw <= STRIP_W {
            let row = step_next_row_97(
                self.source,
                self.hl,
                self.lh,
                self.hh,
                self.rw,
                self.rh,
                self.sn,
                self.kernel,
                self.scratch,
                &mut self.step,
                &mut self.next,
                false,
                &mut self.horizontal_ns,
            );
            return &row[self.out_x0..self.out_x0 + self.out_w];
        }
        if self.batch_pos == self.batch_len {
            let rows = STRIP_BATCH_ROWS.min(self.rh - self.next);
            self.scratch.prepare_batch(self.out_w, rows);
            let mut out = std::mem::take(&mut self.scratch.batch_out);
            synthesize_window_strips_97(
                self.source,
                self.hl,
                self.lh,
                self.hh,
                self.rw,
                self.rh,
                self.kernel,
                self.out_x0,
                self.out_w,
                self.next,
                rows,
                &mut out,
                self.out_w,
                self.scratch,
                false,
                &mut self.horizontal_ns,
            );
            self.scratch.batch_out = out;
            self.next += rows;
            self.batch_pos = 0;
            self.batch_len = rows;
        }
        let off = self.batch_pos * self.out_w;
        self.batch_pos += 1;
        &self.scratch.batch_out[off..off + self.out_w]
    }
}

/// Pull-driven single-level 9/7 synthesis ring for [`crate::decode::Jp2StripDecoder`].
pub(crate) struct RollingSynth97 {
    rw: usize,
    rh: usize,
    kernel: Kernel,
    scratch: LevelSynthScratch,
    step: usize,
    next: usize,
}

impl RollingSynth97 {
    pub(crate) fn new(rw: usize, rh: usize, kernel: Kernel) -> Self {
        let mut scratch = LevelSynthScratch::new();
        scratch.prepare(rw);
        Self {
            rw,
            rh,
            kernel,
            scratch,
            step: 0,
            next: 0,
        }
    }

    #[inline]
    pub(crate) fn next_needed_input_row(&self) -> Option<usize> {
        if self.rh < 2 {
            return (self.step == 0).then_some(0);
        }
        if self.step <= self.next + LAG {
            Some(self.step)
        } else {
            None
        }
    }

    pub(crate) fn push_step(&mut self, lo_hi: Option<(&[f32], &[f32])>) {
        if self.rh < 2 {
            if let Some((lo_row, hi_row)) = lo_hi {
                synth_row(
                    lo_row,
                    hi_row,
                    &mut self.scratch.ring[..self.rw],
                    1.0,
                    &mut self.scratch.lo,
                    &mut self.scratch.hi,
                    self.kernel,
                );
            }
            self.step += 1;
            return;
        }
        let r = self.step;
        self.step += 1;
        if let Some((lo_row, hi_row)) = lo_hi {
            debug_assert!(r < self.rh);
            let row_scale = if r.is_multiple_of(2) { K } else { INV_K };
            let slot = (r % RING) * self.rw;
            synth_row(
                lo_row,
                hi_row,
                &mut self.scratch.ring[slot..slot + self.rw],
                row_scale,
                &mut self.scratch.lo,
                &mut self.scratch.hi,
                self.kernel,
            );
        }
        lift_vertical_97(&mut self.scratch.ring, self.rw, self.rh, r, self.kernel);
    }

    #[inline]
    pub(crate) fn take_row(&mut self) -> &[f32] {
        debug_assert!(self.next < self.rh);
        let y = self.next;
        self.next += 1;
        if self.rh < 2 {
            &self.scratch.ring[..self.rw]
        } else {
            let slot = (y % RING) * self.rw;
            &self.scratch.ring[slot..slot + self.rw]
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_next_row_97<'s>(
    source: LlSource<'_>,
    hl: LlSource<'_>,
    lh: LlSource<'_>,
    hh: LlSource<'_>,
    rw: usize,
    rh: usize,
    sn: usize,
    kernel: Kernel,
    scratch: &'s mut LevelSynthScratch,
    step: &mut usize,
    next: &mut usize,
    timed: bool,
    horizontal_ns: &mut u64,
) -> &'s [f32] {
    debug_assert!(*next < rh);
    let y = *next;
    *next += 1;
    if rh < 2 {
        // A one-row resolution is an identity vertically (no scaling
        // either, see `irrev97::inverse_97_vertical_in_place`).
        let (lo_row, hi_row, all_zero) =
            input_row_slices_97(source, hl, lh, hh, rw, sn, 0, &scratch.zero_row);
        let row_start = timed.then(std::time::Instant::now);
        if all_zero {
            scratch.ring[..rw].fill(0.0);
        } else {
            synth_row(
                lo_row,
                hi_row,
                &mut scratch.ring[..rw],
                1.0,
                &mut scratch.lo,
                &mut scratch.hi,
                kernel,
            );
        }
        if let Some(start) = row_start {
            *horizontal_ns = horizontal_ns
                .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        return &scratch.ring[..rw];
    }
    // Row `y` is final once step `y + LAG` has run.
    while *step <= y + LAG {
        advance_step_97(
            source,
            hl,
            lh,
            hh,
            rw,
            rh,
            sn,
            kernel,
            scratch,
            step,
            timed,
            horizontal_ns,
        );
    }
    let slot = (y % RING) * rw;
    &scratch.ring[slot..slot + rw]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn input_row_slices_97<'a>(
    source: LlSource<'a>,
    hl: LlSource<'a>,
    lh: LlSource<'a>,
    hh: LlSource<'a>,
    rw: usize,
    sn: usize,
    r: usize,
    zero_row: &'a [f32],
) -> (&'a [f32], &'a [f32], bool) {
    let dn = rw - sn;
    if r.is_multiple_of(2) {
        let i = r / 2;
        let (lo, lo_z) = source.row(i, sn, zero_row);
        let (hi, hi_z) = if dn > 0 {
            hl.row(i, dn, zero_row)
        } else {
            (&[] as &[f32], true)
        };
        (lo, hi, lo_z && hi_z)
    } else {
        let j = (r - 1) / 2;
        let (lo, lo_z) = lh.row(j, sn, zero_row);
        let (hi, hi_z) = if dn > 0 {
            hh.row(j, dn, zero_row)
        } else {
            (&[] as &[f32], true)
        };
        (lo, hi, lo_z && hi_z)
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_step_97(
    source: LlSource<'_>,
    hl: LlSource<'_>,
    lh: LlSource<'_>,
    hh: LlSource<'_>,
    rw: usize,
    rh: usize,
    sn: usize,
    kernel: Kernel,
    scratch: &mut LevelSynthScratch,
    step: &mut usize,
    timed: bool,
    horizontal_ns: &mut u64,
) {
    let r = *step;
    *step += 1;
    if r < rh {
        let (lo_row, hi_row, all_zero) =
            input_row_slices_97(source, hl, lh, hh, rw, sn, r, &scratch.zero_row);
        let row_scale = if r.is_multiple_of(2) { K } else { INV_K };
        let row_start = timed.then(std::time::Instant::now);
        let slot = (r % RING) * rw;
        if all_zero {
            scratch.ring[slot..slot + rw].fill(0.0);
        } else {
            synth_row(
                lo_row,
                hi_row,
                &mut scratch.ring[slot..slot + rw],
                row_scale,
                &mut scratch.lo,
                &mut scratch.hi,
                kernel,
            );
        }
        if let Some(start) = row_start {
            *horizontal_ns = horizontal_ns
                .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
    }
    lift_vertical_97(&mut scratch.ring, rw, rh, r, kernel);
}

#[inline]
fn lift_vertical_97(ring: &mut [f32], rw: usize, rh: usize, r: usize, kernel: Kernel) {
    let mirror = |x: isize| -> usize {
        if x < 0 {
            (-x) as usize
        } else if x as usize >= rh {
            2 * (rh - 1) - x as usize
        } else {
            x as usize
        }
    };
    let r = r as isize;
    for (back, parity, coeff) in [
        (1isize, 0usize, -DELTA),
        (2, 1, -GAMMA),
        (3, 0, -BETA),
        (4, 1, -ALPHA),
    ] {
        let x = r - back;
        if x < 0 || x as usize >= rh || (x as usize) % 2 != parity {
            continue;
        }
        let target = (x as usize % RING) * rw;
        let above = (mirror(x - 1) % RING) * rw;
        let below = (mirror(x + 1) % RING) * rw;
        lift_ring_row(ring, rw, target, above, below, coeff, kernel);
    }
}

/// `ring[target] += coeff * (ring[above] + ring[below])` over `rw` samples.
/// The target row always has the opposite parity of its neighbours, so the
/// three slots are distinct unless `above == below` (a mirrored boundary).
fn lift_ring_row(
    ring: &mut [f32],
    rw: usize,
    target: usize,
    above: usize,
    below: usize,
    coeff: f32,
    kernel: Kernel,
) {
    debug_assert_ne!(target, above);
    debug_assert_ne!(target, below);
    if above == below {
        let [t, n] = ring
            .get_disjoint_mut([target..target + rw, above..above + rw])
            .expect("target and mirrored neighbour rows are disjoint ring slots");
        lift_row(t, n, n, coeff, kernel);
    } else {
        let [t, a, b] = ring
            .get_disjoint_mut([target..target + rw, above..above + rw, below..below + rw])
            .expect("target and neighbour rows are disjoint ring slots");
        lift_row(t, a, b, coeff, kernel);
    }
}

/// Horizontal 1-D synthesis of one even-origin row from its deinterleaved
/// low-pass (`lo_in`, `ceil(n/2)` samples) and high-pass (`hi_in`) halves,
/// interleaved into `out` and multiplied by `row_scale` (the vertical scaling
/// step, applied here so the row is written once).
///
/// Lifting runs on the two halves while they are still separate, in padded
/// scratch rows whose guard samples carry the whole-sample symmetric
/// extension (`X[-1] = X[1]`, `X[n] = X[n-2]`), then the halves are
/// interleaved. Per sample this is the same `*= K` / `*= 1/K`, then
/// `x += c * (left + right)` four times, as `irrev97`'s in-place row path.
fn synth_row(
    lo_in: &[f32],
    hi_in: &[f32],
    out: &mut [f32],
    row_scale: f32,
    lo: &mut [f32],
    hi: &mut [f32],
    kernel: Kernel,
) {
    let sn = lo_in.len();
    let dn = hi_in.len();
    let n = sn + dn;
    debug_assert_eq!(out.len(), n);
    if n < 2 {
        // Even-origin length-one signal: the horizontal synthesis is an identity.
        if n == 1 {
            out[0] = lo_in[0] * row_scale;
        }
        return;
    }
    debug_assert!(lo.len() >= sn + 2 && hi.len() >= dn + 2);
    let lo = &mut lo[..sn + 2];
    let hi = &mut hi[..dn + 2];
    scale_into(&mut lo[1..sn + 1], lo_in, K, kernel);
    scale_into(&mut hi[1..dn + 1], hi_in, INV_K, kernel);

    // Even samples: X[2i] += c * (X[2i-1] + X[2i+1]) = c * (H[i-1] + H[i]),
    // with H[-1] = H[0] and, for odd n, H[sn-1] = H[dn-1].
    // Odd samples: X[2i+1] += c * (L[i] + L[i+1]), with L[sn] = L[sn-1] for
    // even n.
    hi[0] = hi[1];
    hi[dn + 1] = hi[dn];
    lift_row(
        &mut lo[1..sn + 1],
        &hi[0..sn],
        &hi[1..sn + 1],
        -DELTA,
        kernel,
    );
    lo[sn + 1] = lo[sn];
    lift_row(
        &mut hi[1..dn + 1],
        &lo[1..dn + 1],
        &lo[2..dn + 2],
        -GAMMA,
        kernel,
    );
    hi[0] = hi[1];
    hi[dn + 1] = hi[dn];
    lift_row(
        &mut lo[1..sn + 1],
        &hi[0..sn],
        &hi[1..sn + 1],
        -BETA,
        kernel,
    );
    lo[sn + 1] = lo[sn];
    lift_row(
        &mut hi[1..dn + 1],
        &lo[1..dn + 1],
        &lo[2..dn + 2],
        -ALPHA,
        kernel,
    );

    interleave_scaled(&lo[1..sn + 1], &hi[1..dn + 1], out, row_scale, kernel);
}

/// `target[i] += coeff * (left[i] + right[i])`.
#[inline]
pub(super) fn lift_row(target: &mut [f32], left: &[f32], right: &[f32], coeff: f32, kernel: Kernel) {
    match kernel {
        Kernel::Scalar => super::irrev97::lift_row(target, left, right, coeff, false),
        Kernel::Wide => super::irrev97::lift_row(target, left, right, coeff, true),
        Kernel::Avx2 => avx2::lift_row(target, left, right, coeff),
        Kernel::Neon => neon::lift_row(target, left, right, coeff),
    }
}

/// `out[i] = input[i] * scale`.
fn scale_into(out: &mut [f32], input: &[f32], scale: f32, kernel: Kernel) {
    debug_assert_eq!(out.len(), input.len());
    if kernel == Kernel::Avx2 {
        avx2::scale_into(out, input, scale);
        return;
    }
    if kernel == Kernel::Neon {
        neon::scale_into(out, input, scale);
        return;
    }
    let mut i = 0usize;
    #[cfg(feature = "simd")]
    if kernel == Kernel::Wide {
        let scale_v = f32x8::splat(scale);
        while i + 8 <= out.len() {
            let v = f32x8::new(input[i..i + 8].try_into().expect("8 lanes")) * scale_v;
            out[i..i + 8].copy_from_slice(&v.to_array());
            i += 8;
        }
    }
    let _ = kernel;
    while i < out.len() {
        out[i] = input[i] * scale;
        i += 1;
    }
}

/// `out[2i] = lo[i] * scale`, `out[2i+1] = hi[i] * scale`, with the odd
/// trailing low-pass sample when `out` has odd length.
fn interleave_scaled(lo: &[f32], hi: &[f32], out: &mut [f32], scale: f32, kernel: Kernel) {
    let dn = hi.len();
    debug_assert_eq!(out.len(), lo.len() + dn);
    if kernel == Kernel::Avx2 {
        avx2::interleave_scaled(lo, hi, out, scale);
        return;
    }
    if kernel == Kernel::Neon {
        neon::interleave_scaled(lo, hi, out, scale);
        return;
    }
    let mut i = 0usize;
    #[cfg(feature = "simd")]
    if kernel == Kernel::Wide {
        let scale_v = f32x8::splat(scale);
        while i + 8 <= dn {
            let l = (f32x8::new(lo[i..i + 8].try_into().expect("8 lanes")) * scale_v).to_array();
            let h = (f32x8::new(hi[i..i + 8].try_into().expect("8 lanes")) * scale_v).to_array();
            let dst = &mut out[2 * i..2 * i + 16];
            for k in 0..8 {
                dst[2 * k] = l[k];
                dst[2 * k + 1] = h[k];
            }
            i += 8;
        }
    }
    let _ = kernel;
    while i < dn {
        out[2 * i] = lo[i] * scale;
        out[2 * i + 1] = hi[i] * scale;
        i += 1;
    }
    if lo.len() > dn {
        out[2 * dn] = lo[dn] * scale;
    }
}

/// Explicit non-FMA AVX2 row kernels (`_mm256_mul_ps` + `_mm256_add_ps`, no
/// `fma` target feature) so results are bit-identical to scalar and `wide`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    unsafe fn lift_row_impl(target: &mut [f32], left: &[f32], right: &[f32], coeff: f32) {
        let n = target.len().min(left.len()).min(right.len());
        let coeff_v = _mm256_set1_ps(coeff);
        let mut x = 0usize;
        while x + 8 <= n {
            // SAFETY: `x + 8 <= n` for all three slices.
            unsafe {
                let t = _mm256_loadu_ps(target.as_ptr().add(x));
                let l = _mm256_loadu_ps(left.as_ptr().add(x));
                let r = _mm256_loadu_ps(right.as_ptr().add(x));
                let res = _mm256_add_ps(t, _mm256_mul_ps(coeff_v, _mm256_add_ps(l, r)));
                _mm256_storeu_ps(target.as_mut_ptr().add(x), res);
            }
            x += 8;
        }
        while x < n {
            target[x] += coeff * (left[x] + right[x]);
            x += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn scale_into_impl(out: &mut [f32], input: &[f32], scale: f32) {
        let n = out.len().min(input.len());
        let scale_v = _mm256_set1_ps(scale);
        let mut x = 0usize;
        while x + 8 <= n {
            // SAFETY: `x + 8 <= n` for both slices.
            unsafe {
                let v = _mm256_loadu_ps(input.as_ptr().add(x));
                _mm256_storeu_ps(out.as_mut_ptr().add(x), _mm256_mul_ps(v, scale_v));
            }
            x += 8;
        }
        while x < n {
            out[x] = input[x] * scale;
            x += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn interleave_scaled_impl(lo: &[f32], hi: &[f32], out: &mut [f32], scale: f32) {
        let dn = hi.len().min(lo.len());
        let scale_v = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= dn && 2 * i + 16 <= out.len() {
            // SAFETY: `i + 8 <= dn` and `2 * i + 16 <= out.len()`.
            unsafe {
                let l = _mm256_mul_ps(_mm256_loadu_ps(lo.as_ptr().add(i)), scale_v);
                let h = _mm256_mul_ps(_mm256_loadu_ps(hi.as_ptr().add(i)), scale_v);
                let u0 = _mm256_unpacklo_ps(l, h);
                let u1 = _mm256_unpackhi_ps(l, h);
                let out0 = _mm256_permute2f128_ps(u0, u1, 0x20);
                let out1 = _mm256_permute2f128_ps(u0, u1, 0x31);
                let dst = out.as_mut_ptr().add(2 * i);
                _mm256_storeu_ps(dst, out0);
                _mm256_storeu_ps(dst.add(8), out1);
            }
            i += 8;
        }
        while i < dn && 2 * i + 1 < out.len() {
            out[2 * i] = lo[i] * scale;
            out[2 * i + 1] = hi[i] * scale;
            i += 1;
        }
        if lo.len() > dn && 2 * dn < out.len() {
            out[2 * dn] = lo[dn] * scale;
        }
    }

    // SAFETY (all three): `Kernel::Avx2` is only selected after runtime
    // detection of AVX2 (`simd::x86`).
    #[inline]
    pub(super) fn lift_row(target: &mut [f32], left: &[f32], right: &[f32], coeff: f32) {
        unsafe { lift_row_impl(target, left, right, coeff) }
    }

    #[inline]
    pub(super) fn scale_into(out: &mut [f32], input: &[f32], scale: f32) {
        unsafe { scale_into_impl(out, input, scale) }
    }

    #[inline]
    pub(super) fn interleave_scaled(lo: &[f32], hi: &[f32], out: &mut [f32], scale: f32) {
        unsafe { interleave_scaled_impl(lo, hi, out, scale) }
    }
}

/// Without x86 the AVX2 flavour is never selected; route to scalar so the
/// match arms stay total.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod avx2 {
    pub(super) fn lift_row(target: &mut [f32], left: &[f32], right: &[f32], coeff: f32) {
        super::super::irrev97::lift_row(target, left, right, coeff, false)
    }

    pub(super) fn scale_into(out: &mut [f32], input: &[f32], scale: f32) {
        super::scale_into(out, input, scale, crate::simd::Kernel::Scalar)
    }

    pub(super) fn interleave_scaled(lo: &[f32], hi: &[f32], out: &mut [f32], scale: f32) {
        super::interleave_scaled(lo, hi, out, scale, crate::simd::Kernel::Scalar)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    #[inline]
    pub(super) fn lift_row(target: &mut [f32], left: &[f32], right: &[f32], coeff: f32) {
        crate::simd::neon::dwt97_lift_row(target, left, right, coeff)
    }

    #[inline]
    pub(super) fn scale_into(out: &mut [f32], input: &[f32], scale: f32) {
        crate::simd::neon::dwt97_scale_into(out, input, scale)
    }

    #[inline]
    pub(super) fn interleave_scaled(lo: &[f32], hi: &[f32], out: &mut [f32], scale: f32) {
        crate::simd::neon::dwt97_interleave_scaled(lo, hi, out, scale)
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod neon {
    pub(super) fn lift_row(target: &mut [f32], left: &[f32], right: &[f32], coeff: f32) {
        super::super::irrev97::lift_row(target, left, right, coeff, false)
    }

    pub(super) fn scale_into(out: &mut [f32], input: &[f32], scale: f32) {
        super::scale_into(out, input, scale, crate::simd::Kernel::Scalar)
    }

    pub(super) fn interleave_scaled(lo: &[f32], hi: &[f32], out: &mut [f32], scale: f32) {
        super::interleave_scaled(lo, hi, out, scale, crate::simd::Kernel::Scalar)
    }
}

#[cfg(test)]
mod tests {
    use super::{inverse_97_2d_even, inverse_97_2d_even_but_last};
    use crate::simd::Kernel;

    fn pattern(width: usize, height: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(12345);
        (0..width * height)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let noise = (state % 2001) as f32 / 8.0 - 125.0;
                let smooth = ((i % width) as f32 * 0.31).sin() * 60.0
                    + ((i / width) as f32 * 0.17).cos() * 40.0;
                smooth + noise
            })
            .collect()
    }

    fn reference(width: usize, height: usize, levels: u8, seed: u32) -> (Vec<f32>, Vec<f32>) {
        let original = pattern(width, height, seed);
        let mut reference = original.clone();
        super::super::irrev97::inverse_97_2d_in_place_reference(
            &mut reference,
            width,
            height,
            levels,
            false,
        );
        (original, reference)
    }

    fn assert_bits(streamed: &[f32], reference: &[f32], width: usize, what: &str) {
        assert_eq!(streamed.len(), reference.len());
        for (i, (a, b)) in streamed.iter().zip(reference).enumerate() {
            assert!(
                a.to_bits() == b.to_bits(),
                "{what}: sample {i} ({}, {}) {a} != {b}",
                i % width,
                i / width
            );
        }
    }

    fn check(width: usize, height: usize, levels: u8, kernel: Kernel) {
        let seed = (width * 131 + height * 7) as u32 + levels as u32;
        let (original, reference) = reference(width, height, levels, seed);
        let streamed = inverse_97_2d_even(original.clone(), width, height, levels, kernel, None);
        assert_bits(
            &streamed,
            &reference,
            width,
            &format!("{width}x{height} levels={levels} {kernel:?}"),
        );
        if levels >= 1 {
            let sn = width.div_ceil(2);
            let dn = width - sn;
            let sv = height.div_ceil(2);
            let dv = height - sv;
            let mut coarse = vec![0.0f32; sn * sv];
            let mut hl1 = vec![0.0f32; dn * sv];
            let mut lh_hh1 = vec![0.0f32; width * dv];
            for y in 0..sv {
                coarse[y * sn..(y + 1) * sn].copy_from_slice(&original[y * width..y * width + sn]);
                if dn > 0 {
                    hl1[y * dn..(y + 1) * dn]
                        .copy_from_slice(&original[y * width + sn..(y + 1) * width]);
                }
            }
            if dv > 0 {
                lh_hh1.copy_from_slice(&original[sv * width..]);
            }
            let split = crate::dwt::SplitSubbands {
                width,
                height,
                coarse: crate::dwt::SubbandBuf::Plane(coarse),
                hl1: crate::dwt::SubbandBuf::Plane(hl1),
                lh_hh1: crate::dwt::SubbandBuf::Plane(lh_hh1),
            };
            let split_out = super::inverse_97_2d_even_split(split, levels, kernel, None);
            assert_bits(
                &split_out,
                &reference,
                width,
                &format!("split {width}x{height} levels={levels} {kernel:?}"),
            );
        }
    }

    /// Row bands started part-way down must reproduce the full run exactly.
    fn check_banded(width: usize, height: usize, levels: u8, kernel: Kernel, first_row: usize) {
        let seed = (width * 17 + height * 3) as u32 + levels as u32 + first_row as u32;
        let (original, reference) = reference(width, height, levels, seed);
        let prefix = inverse_97_2d_even_but_last(original, width, height, levels, kernel, None);
        let mut synth = prefix.final_level(kernel, first_row);
        for y in first_row..height {
            let row = synth.next_row();
            assert_bits(
                row,
                &reference[y * width..(y + 1) * width],
                width,
                &format!(
                    "{width}x{height} levels={levels} {kernel:?} band from {first_row}, row {y}"
                ),
            );
        }
    }

    /// Runs [`check`] for one size and level count with every kernel.
    fn check_every_kernel(width: usize, height: usize, levels: u8, kernels: &[Kernel]) {
        for &kernel in kernels {
            check(width, height, levels, kernel);
        }
    }

    #[test]
    fn streaming_matches_in_place_reference_small_sizes() {
        let kernels = Kernel::available();
        for height in 1..=19usize {
            for width in 1..=19usize {
                for levels in 0..=4u8 {
                    check_every_kernel(width, height, levels, &kernels);
                }
            }
        }
    }

    #[test]
    fn streaming_matches_in_place_reference_larger_sizes() {
        let kernels = Kernel::available();
        for &(width, height, levels) in &[
            (97usize, 61usize, 5u8),
            (128, 128, 5),
            (257, 33, 3),
            (33, 257, 3),
            (300, 211, 5),
            (1, 300, 5),
            (300, 1, 5),
            (2, 2, 1),
        ] {
            for &kernel in &kernels {
                check(width, height, levels, kernel);
            }
        }
    }

    #[test]
    fn banded_final_level_matches_full_run() {
        let kernels = Kernel::available();
        for &(width, height, levels) in
            &[(37usize, 29usize, 1u8), (64, 50, 3), (13, 2, 2), (5, 9, 1)]
        {
            for first_row in 0..height {
                for &kernel in &kernels {
                    check_banded(width, height, levels, kernel, first_row);
                }
            }
        }
    }

    #[test]
    fn profiled_timing_reports_every_level() {
        let data = pattern(64, 48, 9);
        let mut timing = super::InverseDwtTiming::default();
        let out = inverse_97_2d_even(data, 64, 48, 3, Kernel::Scalar, Some(&mut timing));
        assert_eq!(out.len(), 64 * 48);
        assert_eq!(timing.level_ns.len(), 3);
    }

    #[test]
    fn strip_blocked_97_bit_identical_around_strip_w_boundaries() {
        let kernels = Kernel::available();
        let widths = [
            255usize, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 511, 512, 513, 514, 515,
            600, 1025,
        ];
        for &width in &widths {
            for &(height, levels) in &[(1usize, 1u8), (2, 1), (13, 3), (37, 5)] {
                let seed = (width * 97 + height * 13 + usize::from(levels)) as u32;
                let (original, reference) = reference(width, height, levels, seed);
                for &kernel in &kernels {
                    check_strip_97_kernel(&original, &reference, width, height, levels, kernel);
                }
            }
        }
    }

    fn check_strip_97_kernel(
        original: &[f32],
        reference: &[f32],
        width: usize,
        height: usize,
        levels: u8,
        kernel: Kernel,
    ) {
        let mono = inverse_97_2d_even(original.to_vec(), width, height, levels, kernel, None);
        assert_eq!(mono, reference, "strip mono {width}x{height} L={levels} {kernel:?}");
        let sn = width.div_ceil(2);
        let dn = width - sn;
        let sv = height.div_ceil(2);
        let dv = height - sv;
        let mut coarse = vec![0.0f32; sn * sv];
        let mut hl1 = vec![0.0f32; dn * sv];
        let mut lh_hh1 = vec![0.0f32; width * dv];
        for y in 0..sv {
            coarse[y * sn..(y + 1) * sn].copy_from_slice(&original[y * width..y * width + sn]);
            if dn > 0 {
                hl1[y * dn..(y + 1) * dn]
                    .copy_from_slice(&original[y * width + sn..(y + 1) * width]);
            }
        }
        if dv > 0 {
            lh_hh1.copy_from_slice(&original[sv * width..]);
        }
        let split = crate::dwt::SplitSubbands {
            width,
            height,
            coarse: crate::dwt::SubbandBuf::Plane(coarse),
            hl1: crate::dwt::SubbandBuf::Plane(hl1),
            lh_hh1: crate::dwt::SubbandBuf::Plane(lh_hh1),
        };
        let split_out = super::inverse_97_2d_even_split(split, levels, kernel, None);
        assert_eq!(split_out, reference, "strip split {width}x{height} L={levels} {kernel:?}");
        if height >= 10 {
            let first_row = height / 3;
            let prefix =
                super::inverse_97_2d_even_but_last(original.to_vec(), width, height, levels, kernel, None);
            let mut scratch = super::LevelSynthScratch::new();
            let mut synth = prefix.final_level_with_scratch(kernel, first_row, &mut scratch);
            for y in first_row..height {
                assert_eq!(
                    synth.next_row(),
                    &reference[y * width..(y + 1) * width],
                    "strip band {width}x{height} row={y} {kernel:?}"
                );
            }
        }
    }
}
