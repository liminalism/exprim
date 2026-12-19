mod forward;
mod irrev97;
pub(crate) mod norms;
pub(crate) mod pcrd;
mod rev53;
mod stream53;
mod stream97;

/// A subband coefficient buffer that avoids allocating memory when every
/// code-block in the subband has zero coding passes (or zero magnitude bit-planes).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SubbandBuf<T> {
    Zero { len: usize },
    Plane(Vec<T>),
}

impl<T> SubbandBuf<T> {
    #[inline]
    pub(crate) fn is_zero(&self) -> bool {
        matches!(self, Self::Zero { .. })
    }
}

impl SubbandBuf<f32> {
    pub(crate) fn into_vec_with_pool(self, pool: &crate::decode::Jp2BufferPool) -> Vec<f32> {
        match self {
            Self::Zero { len } => pool.take_zeroed_f32(len),
            Self::Plane(buf) => buf,
        }
    }

    pub(crate) fn park(self, pool: &crate::decode::Jp2BufferPool) {
        if let Self::Plane(buf) = self {
            pool.park_f32(buf);
        }
    }
}

impl SubbandBuf<i32> {
    pub(crate) fn into_vec_with_pool(self, pool: &crate::decode::Jp2BufferPool) -> Vec<i32> {
        match self {
            Self::Zero { len } => pool.take_zeroed_i32(len),
            Self::Plane(buf) => buf,
        }
    }

    pub(crate) fn park(self, pool: &crate::decode::Jp2BufferPool) {
        if let Self::Plane(buf) = self {
            pool.park_i32(buf);
        }
    }
}

/// Subband storage that separates the coarse `LL1` quadrant (`0..sn` x `0..sv`)
/// from the finest detail bands (`HL1` and `LH1/HH1`).
///
/// Synthesizing `LL1` from `coarse` consumes and drops `coarse` before the
/// finest synthesis level begins, avoiding the extra quarter-plane (`+1 B/px`
/// per component, `+3 B/px` for RGB) that monolithic nested-subband storage
/// retains alongside `data`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SplitSubbands<T> {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) coarse: SubbandBuf<T>,
    pub(crate) hl1: SubbandBuf<T>,
    pub(crate) lh_hh1: SubbandBuf<T>,
}

impl<T: Default + Clone> SplitSubbands<T> {
    #[allow(dead_code)]
    pub(crate) fn new_zeroed(width: usize, height: usize) -> Self {
        let sn = width.div_ceil(2);
        let dn = width - sn;
        let sv = height.div_ceil(2);
        let dv = height - sv;
        Self {
            width,
            height,
            coarse: SubbandBuf::Plane(vec![T::default(); sn * sv]),
            hl1: SubbandBuf::Plane(vec![T::default(); dn * sv]),
            lh_hh1: SubbandBuf::Plane(vec![T::default(); width * dv]),
        }
    }
}

impl SplitSubbands<f32> {
    #[allow(dead_code)]
    pub(crate) fn new_zeroed_with_pool(
        width: usize,
        height: usize,
        pool: &crate::decode::Jp2BufferPool,
    ) -> Self {
        Self::new_with_pool(width, height, true, true, true, true, pool)
    }

    pub(crate) fn new_with_pool(
        width: usize,
        height: usize,
        need_coarse: bool,
        need_hl1: bool,
        need_lh_hh1: bool,
        zeroed: bool,
        pool: &crate::decode::Jp2BufferPool,
    ) -> Self {
        let sn = width.div_ceil(2);
        let dn = width - sn;
        let sv = height.div_ceil(2);
        let dv = height - sv;
        let alloc = |need: bool, len: usize| -> SubbandBuf<f32> {
            if !need || len == 0 {
                SubbandBuf::Zero { len }
            } else if zeroed {
                SubbandBuf::Plane(pool.take_zeroed_f32(len))
            } else {
                SubbandBuf::Plane(pool.take_unscrubbed_f32(len))
            }
        };
        Self {
            width,
            height,
            coarse: alloc(need_coarse, sn * sv),
            hl1: alloc(need_hl1, dn * sv),
            lh_hh1: alloc(need_lh_hh1, width * dv),
        }
    }
}

impl SplitSubbands<i32> {
    #[allow(dead_code)]
    pub(crate) fn new_zeroed_with_pool(
        width: usize,
        height: usize,
        pool: &crate::decode::Jp2BufferPool,
    ) -> Self {
        Self::new_with_pool(width, height, true, true, true, true, pool)
    }

    pub(crate) fn new_with_pool(
        width: usize,
        height: usize,
        need_coarse: bool,
        need_hl1: bool,
        need_lh_hh1: bool,
        zeroed: bool,
        pool: &crate::decode::Jp2BufferPool,
    ) -> Self {
        let sn = width.div_ceil(2);
        let dn = width - sn;
        let sv = height.div_ceil(2);
        let dv = height - sv;
        let alloc = |need: bool, len: usize| -> SubbandBuf<i32> {
            if !need || len == 0 {
                SubbandBuf::Zero { len }
            } else if zeroed {
                SubbandBuf::Plane(pool.take_zeroed_i32(len))
            } else {
                SubbandBuf::Plane(pool.take_unscrubbed_i32(len))
            }
        };
        Self {
            width,
            height,
            coarse: alloc(need_coarse, sn * sv),
            hl1: alloc(need_hl1, dn * sv),
            lh_hh1: alloc(need_lh_hh1, width * dv),
        }
    }
}

/// Geometry of a single synthesis level within a windowed ROI decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowedLevelGeom {
    /// Window origin in resolution `level - 1` (low-pass / detail) coordinates.
    pub(crate) wx0: usize,
    pub(crate) wy0: usize,
    /// Clamped low-pass input extent (`low_wx1 - wx0`, `low_wy1 - wy0`).
    pub(crate) low_w: usize,
    pub(crate) low_h: usize,
    /// Clamped high-pass input extent (`hi_wx1 - wx0`, `hi_wy1 - wy0`).
    pub(crate) hi_w: usize,
    pub(crate) hi_h: usize,
    /// Output window at resolution `level`, in resolution `level` coordinates.
    pub(crate) out_x0: usize,
    pub(crate) out_y0: usize,
    pub(crate) out_x1: usize,
    pub(crate) out_y1: usize,
}

/// One subband's windowed buffer, keyed in packed tile coordinates `(x0..x1, y0..y1)`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WindowedBand<T> {
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) x1: usize,
    pub(crate) y1: usize,
    pub(crate) buf: SubbandBuf<T>,
}

impl<T> WindowedBand<T> {
    #[inline]
    pub(crate) fn width(&self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub(crate) fn height(&self) -> usize {
        self.y1.saturating_sub(self.y0)
    }
}

/// Per-subband windowed storage for a `DecodeRegion` request, sizing each
/// subband to its clamped `RegionBandWindow` instead of allocating a full-tile plane.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WindowedSplitSubbands<T> {
    pub(crate) region_width: usize,
    pub(crate) region_height: usize,
    pub(crate) levels: Vec<WindowedLevelGeom>,
    /// Index 0 is `LL0`; level `r` (`1..=levels.len()`) occupies `1 + 3*(r-1) .. 1 + 3*r`
    /// in `(HL, LH, HH)` order.
    pub(crate) bands: Vec<WindowedBand<T>>,
}

#[inline]
pub(crate) fn windowed_band_slot(resolution: u8, band: crate::plan::BandOrientation) -> usize {
    if resolution == 0 {
        return 0;
    }
    let offset = match band {
        crate::plan::BandOrientation::Hl | crate::plan::BandOrientation::Ll => 0,
        crate::plan::BandOrientation::Lh => 1,
        crate::plan::BandOrientation::Hh => 2,
    };
    1 + usize::from(resolution - 1) * 3 + offset
}

impl WindowedSplitSubbands<f32> {
    pub(crate) fn new_with_pool(
        region_width: usize,
        region_height: usize,
        levels: Vec<WindowedLevelGeom>,
        band_rects: &[(usize, usize, usize, usize, bool)],
        zeroed: bool,
        pool: &crate::decode::Jp2BufferPool,
    ) -> Self {
        let bands = band_rects
            .iter()
            .map(|&(x0, y0, x1, y1, need)| {
                let len = x1.saturating_sub(x0) * y1.saturating_sub(y0);
                let buf = if !need || len == 0 {
                    SubbandBuf::Zero { len }
                } else if zeroed {
                    SubbandBuf::Plane(pool.take_zeroed_f32(len))
                } else {
                    SubbandBuf::Plane(pool.take_unscrubbed_f32(len))
                };
                WindowedBand { x0, y0, x1, y1, buf }
            })
            .collect();
        Self {
            region_width,
            region_height,
            levels,
            bands,
        }
    }
}

impl WindowedSplitSubbands<i32> {
    pub(crate) fn new_with_pool(
        region_width: usize,
        region_height: usize,
        levels: Vec<WindowedLevelGeom>,
        band_rects: &[(usize, usize, usize, usize, bool)],
        zeroed: bool,
        pool: &crate::decode::Jp2BufferPool,
    ) -> Self {
        let bands = band_rects
            .iter()
            .map(|&(x0, y0, x1, y1, need)| {
                let len = x1.saturating_sub(x0) * y1.saturating_sub(y0);
                let buf = if !need || len == 0 {
                    SubbandBuf::Zero { len }
                } else if zeroed {
                    SubbandBuf::Plane(pool.take_zeroed_i32(len))
                } else {
                    SubbandBuf::Plane(pool.take_unscrubbed_i32(len))
                };
                WindowedBand { x0, y0, x1, y1, buf }
            })
            .collect();
        Self {
            region_width,
            region_height,
            levels,
            bands,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct InverseDwtTiming {
    pub(crate) horizontal_ns: u64,
    pub(crate) vertical_ns: u64,
    pub(crate) level_ns: Vec<u64>,
}

impl InverseDwtTiming {
    pub(crate) fn record_level(
        &mut self,
        horizontal: std::time::Duration,
        vertical: std::time::Duration,
    ) {
        let horizontal = u64::try_from(horizontal.as_nanos()).unwrap_or(u64::MAX);
        let vertical = u64::try_from(vertical.as_nanos()).unwrap_or(u64::MAX);
        self.horizontal_ns = self.horizontal_ns.saturating_add(horizontal);
        self.vertical_ns = self.vertical_ns.saturating_add(vertical);
        self.level_ns.push(horizontal.saturating_add(vertical));
    }
}

// `forward_*_2d_in_place`/`forward_*_2d_in_place_wide` are only reached by
// `simd::scalar`/`simd::wide`'s `#[cfg(test)]` cross-check functions
// (production always goes through the tile-origin `_at` variants below) — see
// `simd::scalar::forward_97_2d`'s doc comment. `inverse_*_2d_in_place[_wide]`
// stay unconditional: they back the live `PRIMITIVES.dwt.inverse_*` dispatch
// entries used by decode.
#[cfg(all(test, feature = "simd"))]
pub(crate) use irrev97::forward_97_2d_in_place;
pub(crate) use irrev97::forward_97_2d_in_place_at;
#[cfg(all(test, feature = "simd"))]
pub(crate) use irrev97::forward_97_2d_in_place_wide;
pub(crate) use irrev97::inverse_97_2d_in_place;
pub(crate) use irrev97::inverse_97_2d_in_place_at;
#[cfg(feature = "simd")]
pub(crate) use irrev97::inverse_97_2d_in_place_wide;
#[cfg(all(test, feature = "simd"))]
pub(crate) use rev53::forward_53_2d_in_place;
pub(crate) use rev53::forward_53_2d_in_place_at;
#[cfg(all(test, feature = "simd"))]
pub(crate) use rev53::forward_53_2d_in_place_wide;
pub(crate) use rev53::inverse_53_2d_in_place;
pub(crate) use rev53::inverse_53_2d_in_place_at;
pub(crate) use rev53::inverse_53_2d_in_place_profiled;
#[cfg(feature = "simd")]
pub(crate) use rev53::inverse_53_2d_in_place_wide;
pub(crate) use stream53::{
    LevelSynth53Borrowed, LevelSynth53Scratch, RollingSynth53, SynthesisPrefix53,
    i32_lifting_is_safe, inverse_53_2d_even, inverse_53_2d_even_but_last_split_with_pool,
    inverse_53_2d_even_but_last_windowed_with_pool, inverse_53_2d_even_but_last_with_pool,
    inverse_53_2d_even_split_with_pool, inverse_53_2d_even_windowed_with_pool,
    inverse_53_2d_even_with_pool,
};
pub(crate) use stream97::{
    LevelSynthBorrowed, LevelSynthScratch, RollingSynth97, SynthesisPrefix, inverse_97_2d_even,
    inverse_97_2d_even_but_last_split_with_pool, inverse_97_2d_even_but_last_windowed_with_pool,
    inverse_97_2d_even_but_last_with_pool, inverse_97_2d_even_split_with_pool,
    inverse_97_2d_even_windowed_with_pool, inverse_97_2d_even_with_pool,
};
