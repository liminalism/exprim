//! Analytic scanline coverage — exact-area anti-aliasing (performance advice
//! §3, §4). This is the AGG/font-rs family of algorithm: device-space edges
//! accumulate signed area, and a prefix-sum sweep turns that into per-pixel
//! coverage (exact in both x and y, no supersampling). The sweep hands the
//! executor a `u8` coverage row, from which it classifies contiguous spans and
//! dispatches a kernel once per span.
//!
//! Fast path (the realized font-rs kernel): each edge is walked **once**,
//! depositing signed area only into the pixels it actually crosses, into a
//! path-bbox-local 2D accumulation buffer; a per-row prefix-sum then converts
//! to coverage. This replaces the historical O(edges × rows) rescan (every edge
//! tested against every scanline of the band). The two structures produce
//! **byte-identical** coverage — the reorganization preserves, for every
//! accumulation cell, both the operands and their order (edge-index order), so
//! the float sums are bit-for-bit the same. `fill_scanline_ref` is the original
//! per-scanline implementation, retained (test-only) purely as the byte-identity
//! oracle; the production oversized/sparse-window fallback is
//! `fill_scanline_aet`.
//!
//! Vertical edges (A2) take a dedicated deposit that skips the x-walk. AVX2
//! (A3) accelerates only the per-element coverage *conversion* (abs/clamp/scale/
//! truncate/pack); the running prefix-sum stays scalar, so the AVX2 path is
//! bit-for-bit identical to the scalar path (verified by
//! `tests::avx2_convert_matches_scalar_bit_exact`). All scratch lives on the
//! kernel and is reused across fills; only touched cells are reset (advice §13).

#[cfg(feature = "profiling")]
pub(crate) use prof::{RasterClass, RasterProf};

/// Feature-gated per-fill attribution for the kernel: plain integer fields
/// updated in place, keyed by the caller's fill class, and drained into a
/// `ProfileReport` once per page (never a map update per fill).
#[cfg(feature = "profiling")]
mod prof {
    use crate::profiling::ProfileReport;
    use std::time::Duration;

    /// Who asked for the fill; set by the caller before filling.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub(crate) enum RasterClass {
        /// A page draw command (`paint_command`).
        #[default]
        Path,
        /// A clip-mask build.
        Clip,
        /// A glyph-cache miss bitmap.
        Glyph,
        /// Tiling fill masks and other callers.
        Other,
    }

    macro_rules! raster_class_prof {
        ($($field:ident),* $(,)?) => {
            /// Counters (`u64` events/work) and `ns_*` durations for one class.
            #[derive(Debug, Default, Clone, Copy)]
            pub(crate) struct RasterClassProf {
                $(pub(crate) $field: u64,)*
            }

            impl RasterClassProf {
                fn merge(&mut self, other: &Self) {
                    $(self.$field += other.$field;)*
                }

                fn drain_into(&self, class: RasterClass, out: &mut ProfileReport) {
                    $(
                        if self.$field != 0 {
                            let name: &'static str = match class {
                                RasterClass::Path => concat!("raster.path.", stringify!($field)),
                                RasterClass::Clip => concat!("raster.clip.", stringify!($field)),
                                RasterClass::Glyph => concat!("raster.glyph.", stringify!($field)),
                                RasterClass::Other => concat!("raster.other.", stringify!($field)),
                            };
                            if stringify!($field).starts_with("ns_") {
                                out.add_duration(name, Duration::from_nanos(self.$field));
                            } else {
                                out.increment(name, self.$field);
                            }
                        }
                    )*
                }
            }
        };
    }

    raster_class_prof!(
        // Volume.
        fills,
        fills_no_edges,
        fills_no_rows,
        subpaths,
        edges,
        edge_rows,
        // Routing.
        route_accum,
        route_aet_sparse,
        route_aet_oversize,
        accum_window_cells,
        aet_window_cells,
        // Rows and cells.
        rows_window,
        rows_emitted,
        covered_span_px,
        accum_cells_swept,
        aet_rows_dense_many,
        aet_rows_dense_short,
        aet_rows_sparse,
        aet_rows_repeated,
        aet_dense_cells_swept,
        aet_active_visits,
        // Fill-size buckets (window rows), to expose fixed per-fill cost.
        fills_rows_le4,
        fills_rows_le32,
        fills_rows_gt32,
        ns_rows_le4,
        ns_rows_le32,
        ns_rows_gt32,
        // Phases. `ns_total` includes the row callback (span dispatch and
        // compositing); `ns_callback` is only measured with `time_rows`.
        ns_total,
        ns_edge_build,
        ns_accum_deposit,
        ns_accum_sweep,
        ns_aet_setup,
        ns_aet_sweep,
        ns_callback,
        clock_reads,
    );

    #[derive(Debug, Default, Clone)]
    pub(crate) struct RasterProf {
        /// Class charged for the next fills.
        pub(crate) class: RasterClass,
        /// Time each fill's phases (about six clock reads per fill).
        pub(crate) time_fills: bool,
        /// Time every row callback (two clock reads per emitted row).
        pub(crate) time_rows: bool,
        /// Window rows of the fill in progress (0 until known).
        pub(crate) fill_rows: u64,
        by_class: [RasterClassProf; 4],
    }

    impl RasterProf {
        #[inline]
        pub(crate) fn cur(&mut self) -> &mut RasterClassProf {
            &mut self.by_class[self.class as usize]
        }

        pub(crate) fn merge(&mut self, other: &Self) {
            for (mine, theirs) in self.by_class.iter_mut().zip(&other.by_class) {
                mine.merge(theirs);
            }
        }

        /// Move the accumulated counters into `out` and reset them.
        pub(crate) fn drain_into(&mut self, out: &mut ProfileReport) {
            const CLASSES: [RasterClass; 4] = [
                RasterClass::Path,
                RasterClass::Clip,
                RasterClass::Glyph,
                RasterClass::Other,
            ];
            for (class, counters) in CLASSES.iter().zip(&mut self.by_class) {
                counters.drain_into(*class, out);
                *counters = RasterClassProf::default();
            }
        }
    }
}

/// Fill rule for coverage accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRule {
    NonZero,
    EvenOdd,
}

/// A monotonic-in-y edge in device space.
#[derive(Debug, Clone, Copy)]
struct Edge {
    y_top: f32,
    y_bot: f32,
    x_at_top: f32,
    dxdy: f32,
    dir: f32,
}

/// Largest bbox-local accumulation window (in f32 cells) the fast path will
/// allocate. Beyond this, a fill defers to `fill_scanline_aet`, which needs only
/// an O(device-width) scanline buffer. 1 Mi cells = 4 MiB; glyphs and ordinary
/// vector fills sit far below it, so this only guards a pathologically large
/// single path against a device-area allocation.
const MAX_WINDOW_CELLS: usize = 1 << 20;

/// A large-but-sparse local window (`> CACHE_WINDOW_CELLS` cells with fewer than
/// `cells / 8` edges) is routed to the scanline path: there the fast path's
/// 2D accumulation buffer loses cache locality to the reference's single reused
/// O(device-width) row, and few edges mean little rescan waste to eliminate.
/// Both paths are byte-identical, so this only trades speed, never correctness,
/// and can never regress below the pre-rewrite baseline (measured: a spread-out
/// multi-glyph CJK run, few edges over a wide bbox, is faster on the reference).
/// Compact fills (glyph runs, ordinary vector paths) stay on the fast path.
const CACHE_WINDOW_CELLS: usize = 1 << 13; // 8 Ki cells (32 KiB f32) ≈ L1

/// Minimum covered-span width (pixels) before the AVX2 coverage conversion is
/// engaged. It is bit-for-bit identical to the scalar path (A3, verified by
/// `tests::avx2_convert_matches_scalar_bit_exact`) but **disabled by default**
/// (`usize::MAX`): measurement — both the page A/B and the kernel micro-bench —
/// showed it net-negative for glyph/vector fills. The kernel is deposit- and
/// (sequential) prefix-sum-bound, not convert-bound; SIMD-converting requires a
/// separate prefix-sum write-back pass whose cost exceeds the convert saving.
/// Retained, dispatched, and tested so a future convert-bound workload can lower
/// this constant; the sequential prefix-sum precludes a bit-exact SIMD sum.
const AVX2_MIN_SPAN: usize = usize::MAX;

/// Shortest run of untouched accumulation cells that the compact window hands
/// over as one constant run (run-aware mode) instead of as coverage bytes.
/// Below it a constant run costs the consumer more than the bytes it saves.
const COMPACT_RUN_MIN: usize = 16;

/// Rows narrower than this take the plain per-cell sweep: there is no room
/// for a gap worth finding, and small curved fills (the common case) should
/// not pay a zero test per cell.
const COMPACT_GAP_MIN_SPAN: usize = 32;

/// How many consecutive untouched cells start a gap. Fewer are converted like
/// any other cell (adding their zeros changes nothing), which keeps
/// edge-dense rows on the straight path.
const COMPACT_GAP_PROBE: usize = 4;

/// One run of an emitted coverage row, over device columns `[x0, x1)`, for
/// the run-aware fill entry [`RasterKernel::fill_runs_cancellable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CovRun {
    pub x0: u32,
    pub x1: u32,
    /// `None`: the row buffer holds this run's coverage bytes. `Some(b)`: every
    /// column of the run has coverage `b`, and the row buffer was **not**
    /// written there (it still holds `0`) — a constant gap between edge
    /// crossings, such as the interior of a page-sized rectangle.
    pub fill: Option<u8>,
}

/// One 16-bit run of an emitted coverage row, over device columns `[x0, x1)`,
/// for [`RasterKernel::fill_runs_u16_cancellable_in`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CovRunU16 {
    pub x0: u32,
    pub x1: u32,
    /// `None`: the `u16` row buffer holds this run's coverage samples.
    /// `Some(v)`: every column in `[x0, x1)` has constant coverage `v` and the
    /// row buffer was not written there.
    pub fill: Option<u16>,
}

#[derive(Debug, Default)]
pub struct RasterKernel {
    edges: Vec<Edge>,
    /// Bbox-local 2D signed-area accumulation, row-major with per-fill `stride`.
    /// Kept zeroed between fills by resetting only touched cells.
    acc: Vec<f32>,
    /// Per-local-row touched column range (local column indices). `col_min > col_max`
    /// marks an untouched row.
    row_min: Vec<u32>,
    row_max: Vec<u32>,
    /// Per-scanline coverage bytes, indexed by absolute device column, length
    /// `width`. Only the emitted span is written and then re-zeroed.
    cov: Vec<u8>,
    /// Per-scanline 16-bit coverage buffer for the print coverage emitter.
    /// Allocated lazily only when [`Self::fill_runs_u16_cancellable_in`] runs.
    cov_u16: Vec<u16>,
    /// Scanline accumulation buffer for the reference/fallback path, length
    /// `width + 1`.
    acc_row: Vec<f32>,
    // --- Active-edge-table (AET) scratch for `fill_scanline_aet`. All sized by
    // `edges.len()` / band height and reused across fills (advice §13). ---
    /// Contributing edge indices grouped by activation local-row via a CSR
    /// counting sort; scattered in edge-index order so each bucket is
    /// index-sorted.
    aet_order: Vec<u32>,
    /// CSR bucket offsets, length `bh + 1`: local row `lr`'s activating edges
    /// are `aet_order[aet_bucket_start[lr]..aet_bucket_start[lr + 1]]`.
    aet_bucket_start: Vec<u32>,
    /// Per-edge retirement row `er_end` (the `ceil(y_bot)`-derived exclusive
    /// end), only meaningful for edges that reach the active list.
    aet_erend: Vec<u32>,
    /// The active edge indices at the current row, kept index-sorted.
    aet_active: Vec<u32>,
    /// Double-buffer for the per-row merge of `aet_active` with a new bucket.
    aet_active_next: Vec<u32>,
    /// Per-row cell intervals `[start, end)` of `acc_row` written by this row's
    /// deposits, one per contributing edge (see `convert_row_sparse`).
    aet_touched: Vec<(u32, u32)>,
    /// The current row's runs in run-aware mode (see [`CovRun`]).
    row_runs: Vec<CovRun>,
    /// The current row's 16-bit runs for [`Self::fill_runs_u16_cancellable_in`].
    row_runs_u16: Vec<CovRunU16>,
    /// Set for the duration of a fill. Still set at the next fill's start,
    /// it means the previous fill unwound (a panic in a row callback or in
    /// the kernel) with deposits possibly left in the scratch, which is then
    /// cleared before use. A worker context that outlives a caught panic
    /// (the read seam keeps one per thread) cannot leak coverage into the
    /// next render.
    dirty: bool,
    pub last_edges: u64,
    pub last_rows: u64,
    pub last_covered: u64,
    /// Per-fill phase attribution (see [`prof`]).
    #[cfg(feature = "profiling")]
    pub(crate) prof: RasterProf,
}

impl RasterKernel {
    /// Rasterize `subpaths` (device-space polylines as index ranges into
    /// `points`) and invoke `row(y, x0, x1, cov)` once per covered row, where
    /// `cov[x0..=x1]` is `u8` coverage (255 = full) and all else is zero.
    pub fn fill(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        row: impl FnMut(usize, usize, usize, &mut [u8]),
    ) {
        let _ = self.fill_cancellable(points, subpaths, width, height, rule, None, row);
    }

    /// [`Self::fill`] with a cooperative cancellation probe. Returns `false`
    /// when cancellation interrupted the fill; scratch buffers are reset so
    /// the worker can be reused safely for a later request.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_cancellable(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        row: impl FnMut(usize, usize, usize, &mut [u8]),
    ) -> bool {
        self.fill_cancellable_in(
            points,
            subpaths,
            width,
            height,
            rule,
            0..usize::MAX,
            should_cancel,
            row,
        )
    }

    /// [`Self::fill_cancellable`] restricted to device rows `rows`: only rows
    /// inside the range are rasterized and handed to `row`.
    ///
    /// The emitted rows are byte-identical to the same rows of an unrestricted
    /// fill. A row's coverage is the prefix sum of the signed areas deposited
    /// into that row alone, by the edges crossing it, in edge order; no other
    /// row contributes. Skipping the rest therefore changes nothing in the
    /// rows that are kept, and a caller that would have discarded them (a clip
    /// mask's envelope, a draw's clipped bounds) saves their whole cost.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_cancellable_in(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        rows: std::ops::Range<usize>,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        mut row: impl FnMut(usize, usize, usize, &mut [u8]),
    ) -> bool {
        self.fill_impl(
            points,
            subpaths,
            width,
            height,
            rule,
            rows,
            should_cancel,
            false,
            |y, x0, x1, cov, _| {
                row(y, x0, x1, cov);
                true
            },
        )
    }

    /// [`Self::fill_cancellable`] with the row handed over as runs: `row(y,
    /// first, last, cov, runs)` receives, besides the coverage buffer, the
    /// row's [`CovRun`]s in increasing column order. Columns in no run have
    /// zero coverage; a `fill: Some(b)` run was **not** written into `cov`, so
    /// a consumer that only needs spans (a solid Normal fill) can paint a
    /// page-wide interior without the buffer being filled, scanned and reset.
    /// A consumer that wants the plain buffer writes the constant runs into
    /// `cov` itself (within `first..=last`) and returns `true`, so the
    /// buffer is reset over the whole span; returning `false` promises `cov`
    /// was not written outside the `None` runs. The coverage is byte-identical
    /// to [`Self::fill_cancellable`]'s; only the hand-over differs.
    // Production draws always pass their row bounds through the `_in` form;
    // this unrestricted entry remains for the kernel's own tests.
    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_runs_cancellable(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        row: impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) -> bool {
        self.fill_runs_cancellable_in(
            points,
            subpaths,
            width,
            height,
            rule,
            0..usize::MAX,
            should_cancel,
            row,
        )
    }

    /// [`Self::fill_runs_cancellable`] restricted to device rows `rows` (see
    /// [`Self::fill_cancellable_in`] for why the kept rows are unchanged).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_runs_cancellable_in(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        rows: std::ops::Range<usize>,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        row: impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) -> bool {
        self.fill_impl(
            points,
            subpaths,
            width,
            height,
            rule,
            rows,
            should_cancel,
            true,
            row,
        )
    }

    /// Analytic 16-bit coverage fill restricted to device rows `rows`, handing
    /// each covered row over as [`CovRunU16`] runs backed by a `u16` scanline
    /// buffer (`0..=65535`). Uses the exact same edge-build, deposit, and AET
    /// geometry passes as the `u8` display path without touching `cov` or the
    /// `u8` quantization code.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_runs_u16_cancellable_in(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        rows: std::ops::Range<usize>,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        row: impl FnMut(usize, usize, usize, &mut [u16], &[CovRunU16]) -> bool,
    ) -> bool {
        if self.dirty {
            self.reset_cancelled_fill();
        }
        self.dirty = true;
        let finished = self.fill_inner_u16(
            points,
            subpaths,
            width,
            height,
            rule,
            rows,
            should_cancel,
            row,
        );
        self.dirty = false;
        finished
    }

    /// The fill driver behind both entries; `runs_mode` selects the
    /// run-aware hand-over of the scanline (AET) path. Clears scratch a
    /// previous, unwound fill may have left dirty (see `dirty`).
    #[allow(clippy::too_many_arguments)]
    fn fill_impl(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        rows: std::ops::Range<usize>,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        runs_mode: bool,
        row: impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) -> bool {
        if self.dirty {
            self.reset_cancelled_fill();
        }
        self.dirty = true;
        #[cfg(feature = "profiling")]
        let prof_start = self.prof.time_fills.then(std::time::Instant::now);
        #[cfg(feature = "profiling")]
        let time_rows = self.prof.time_rows;
        #[cfg(feature = "profiling")]
        let (mut callback_ns, mut callback_rows) = (0u64, 0u64);
        #[cfg(feature = "profiling")]
        let mut row = row;
        #[cfg(feature = "profiling")]
        let row = |y: usize, x0: usize, x1: usize, cov: &mut [u8], runs: &[CovRun]| -> bool {
            callback_rows += 1;
            if time_rows {
                let start = std::time::Instant::now();
                let dirty = row(y, x0, x1, cov, runs);
                callback_ns += start.elapsed().as_nanos() as u64;
                dirty
            } else {
                row(y, x0, x1, cov, runs)
            }
        };
        #[cfg(feature = "profiling")]
        {
            self.prof.fill_rows = 0;
        }
        let finished = self.fill_inner(
            points,
            subpaths,
            width,
            height,
            rule,
            rows,
            should_cancel,
            runs_mode,
            row,
        );
        #[cfg(feature = "profiling")]
        {
            let total = prof_start.map_or(0, |start| start.elapsed().as_nanos() as u64);
            let rows = self.prof.fill_rows;
            let covered = if rows > 0 { self.last_covered } else { 0 };
            let c = self.prof.cur();
            c.ns_total += total;
            c.ns_callback += callback_ns;
            c.rows_emitted += callback_rows;
            c.covered_span_px += covered;
            c.clock_reads += if prof_start.is_some() { 2 } else { 0 }
                + if time_rows { 2 * callback_rows } else { 0 };
            if rows > 32 {
                c.fills_rows_gt32 += 1;
                c.ns_rows_gt32 += total;
            } else if rows > 4 {
                c.fills_rows_le32 += 1;
                c.ns_rows_le32 += total;
            } else if rows > 0 {
                c.fills_rows_le4 += 1;
                c.ns_rows_le4 += total;
            }
        }
        self.dirty = false;
        finished
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_inner(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        rows: std::ops::Range<usize>,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        runs_mode: bool,
        row: impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) -> bool {
        if width == 0 || height == 0 {
            return true;
        }
        if should_cancel.is_some_and(|cancel| cancel()) {
            return false;
        }
        if self.cov.len() < width {
            self.cov.resize(width, 0);
        }
        #[cfg(feature = "profiling")]
        let mut lap = self.prof.time_fills.then(crate::profiling::Lap::start);
        #[cfg(feature = "profiling")]
        let prof_timed = u64::from(self.prof.time_fills);

        // Build monotonic-in-y edges and the path's device-space bounds.
        let Some([x_min, y_min, x_max, y_max]) = self.build_edges(points, subpaths, should_cancel)
        else {
            self.reset_cancelled_fill();
            return false;
        };
        #[cfg(feature = "profiling")]
        {
            let edge_build = crate::profiling::lap_opt(&mut lap);
            let edges = self.edges.len() as u64;
            let c = self.prof.cur();
            c.ns_edge_build += edge_build;
            c.clock_reads += 2 * prof_timed;
            c.fills += 1;
            c.subpaths += subpaths.len() as u64;
            c.edges += edges;
            if edges == 0 {
                c.fills_no_edges += 1;
            }
        }
        if self.edges.is_empty() {
            return true;
        }
        self.last_edges = self.edges.len() as u64;

        let row_start = y_min.floor().max(0.0) as usize;
        let row_end = (y_max.ceil().min(height as f32)) as usize;
        self.last_rows = row_end.saturating_sub(row_start) as u64;
        self.last_covered = 0;
        if row_end <= row_start {
            #[cfg(feature = "profiling")]
            {
                self.prof.cur().fills_no_rows += 1;
            }
            return true;
        }

        // The rows the caller accepts, within the path's own rows. Everything
        // below sizes and routes by the path's full window exactly as an
        // unrestricted fill does (so the same kernel runs); only the rows
        // deposited, converted and emitted are restricted.
        let emit_start = row_start.max(rows.start);
        let emit_end = row_end.min(rows.end);
        if emit_end <= emit_start {
            self.last_rows = 0;
            return true;
        }
        self.last_rows = (emit_end - emit_start) as u64;
        let rows = FillRows {
            row_start,
            row_end,
            emit_start,
            emit_end,
        };

        // Device-clamped x-window for the local accumulation buffer.
        let fwidth = width as f32;
        let bx = (x_min.floor().clamp(0.0, (width - 1) as f32)) as usize;
        let right = (x_max.ceil().clamp(0.0, fwidth)) as usize;
        let bw = right.saturating_sub(bx).max(1);
        let bh = row_end - row_start;
        let stride = bw + 2; // + carry cell (+1) + rounding slack (+1)
        let cells = stride.saturating_mul(bh);

        // Route to the scanline reference for a pathologically large single-path
        // window (device-area allocation guard) or a large-but-sparse window
        // (cache locality — see `CACHE_WINDOW_CELLS`). Both are byte-identical to
        // the fast path, so this only trades speed and never regresses output.
        let sparse = cells > CACHE_WINDOW_CELLS && self.edges.len().saturating_mul(8) < cells;
        #[cfg(feature = "profiling")]
        {
            self.prof.fill_rows = bh as u64;
            let c = self.prof.cur();
            c.rows_window += bh as u64;
            if cells > MAX_WINDOW_CELLS {
                c.route_aet_oversize += 1;
                c.aet_window_cells += cells as u64;
            } else if sparse {
                c.route_aet_sparse += 1;
                c.aet_window_cells += cells as u64;
            } else {
                c.route_accum += 1;
                c.accum_window_cells += cells as u64;
            }
        }
        if cells > MAX_WINDOW_CELLS || sparse {
            // The active-edge-table fallback: byte-identical to the naive
            // `fill_scanline_ref` (asserted by `aet_matches_reference_bit_exact`)
            // but O(edges + Σ active) instead of O(edges × rows), which is the
            // whole win on edge-dense sparse-window pages (map contours, etc.).
            let completed = self.fill_scanline_aet(
                width,
                height,
                rule,
                row_start,
                row_end,
                emit_start,
                emit_end,
                should_cancel,
                runs_mode,
                row,
            );
            if !completed {
                self.reset_cancelled_fill();
            }
            return completed;
        }

        if self.acc.len() < cells {
            self.acc.resize(cells, 0.0);
        }
        if self.row_min.len() < bh {
            self.row_min.resize(bh, 0);
            self.row_max.resize(bh, 0);
        }
        for lr in 0..bh {
            self.row_min[lr] = u32::MAX;
            self.row_max[lr] = 0;
        }
        let window = AccumWindow {
            rows,
            bx,
            stride,
            width,
            fwidth,
        };

        if !self.deposit_edges(window, should_cancel) {
            self.reset_cancelled_fill();
            return false;
        }

        #[cfg(feature = "profiling")]
        {
            let deposit = crate::profiling::lap_opt(&mut lap);
            let c = self.prof.cur();
            c.ns_accum_deposit += deposit;
            c.clock_reads += 1 * prof_timed;
        }

        let mut row = row;
        if !self.sweep_rows(window, rule, runs_mode, should_cancel, &mut row) {
            self.reset_cancelled_fill();
            return false;
        }
        #[cfg(feature = "profiling")]
        {
            let sweep = crate::profiling::lap_opt(&mut lap);
            let c = self.prof.cur();
            c.ns_accum_sweep += sweep;
            c.clock_reads += 1 * prof_timed;
        }
        true
    }

    /// Build the monotonic-in-y edges of `subpaths` into `self.edges` and
    /// return their device-space bounds `[x_min, y_min, x_max, y_max]`.
    /// `None` when cancelled.
    #[inline(always)]
    fn build_edges(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
    ) -> Option<[f32; 4]> {
        self.edges.clear();
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        for (subpath_index, &(start, end)) in subpaths.iter().enumerate() {
            if subpath_index & 0x3f == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return None;
            }
            let n = end - start;
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let a = points[start + i];
                let b = points[start + (i + 1) % n];
                if a[1] == b[1] {
                    continue;
                }
                let (y_top, y_bot, x_at_top, dir) = if a[1] < b[1] {
                    (a[1], b[1], a[0], 1.0)
                } else {
                    (b[1], a[1], b[0], -1.0)
                };
                let dxdy = (b[0] - a[0]) / (b[1] - a[1]);
                self.edges.push(Edge {
                    y_top,
                    y_bot,
                    x_at_top,
                    dxdy,
                    dir,
                });
                y_min = y_min.min(y_top);
                y_max = y_max.max(y_bot);
                // x-extent of this edge's endpoints (device space).
                let x_at_bot = x_at_top + dxdy * (y_bot - y_top);
                x_min = x_min.min(x_at_top.min(x_at_bot));
                x_max = x_max.max(x_at_top.max(x_at_bot));
            }
        }
        Some([x_min, y_min, x_max, y_max])
    }

    /// Pass 1 of the accumulation path: deposit each edge once, into only the
    /// emitted rows it crosses. `false` when cancelled.
    #[inline(always)]
    fn deposit_edges(
        &mut self,
        window: AccumWindow,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
    ) -> bool {
        let rows = window.rows;
        for edge_index in 0..self.edges.len() {
            if edge_index & 0x3f == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let e = self.edges[edge_index];
            let er_start = ((e.y_top.floor() as isize).max(rows.row_start as isize) as usize)
                .max(rows.emit_start);
            let er_end = ((e.y_bot.ceil() as isize).min(rows.row_end as isize).max(0) as usize)
                .min(rows.emit_end);
            #[cfg(feature = "profiling")]
            {
                self.prof.cur().edge_rows += er_end.saturating_sub(er_start) as u64;
            }
            let completed = if e.dxdy == 0.0 {
                self.deposit_vertical_edge(e, er_start..er_end, window, should_cancel)
            } else {
                self.deposit_sloped_edge(e, er_start..er_end, window, should_cancel)
            };
            if !completed {
                return false;
            }
        }
        true
    }

    /// Deposit a vertical edge into device rows `ys` of the accumulation
    /// window. `false` when cancelled.
    #[inline(always)]
    fn deposit_vertical_edge(
        &mut self,
        e: Edge,
        ys: std::ops::Range<usize>,
        window: AccumWindow,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
    ) -> bool {
        let fwidth = window.fwidth;
        let stride = window.stride;
        // A2: vertical fast path. x is constant; precompute column split.
        let xc = e.x_at_top.clamp(0.0, fwidth);
        let c = (xc.floor().clamp(0.0, fwidth - 1.0)) as usize;
        let lc = c.saturating_sub(window.bx).min(stride - 2);
        let frac = (c as f32 + 1.0) - xc; // == (c+1) - xmid, with xmid == xc
        for y in ys {
            if y & 0xff == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let yf = y as f32;
            let ya = e.y_top.max(yf);
            let yb = e.y_bot.min(yf + 1.0);
            if yb <= ya {
                continue;
            }
            let cover = (yb - ya) * e.dir;
            let this_px = cover * frac;
            let lr = y - window.rows.row_start;
            let base = lr * stride;
            self.acc[base + lc] += this_px;
            self.acc[base + lc + 1] += cover - this_px;
            if (lc as u32) < self.row_min[lr] {
                self.row_min[lr] = lc as u32;
            }
            if (lc as u32) > self.row_max[lr] {
                self.row_max[lr] = lc as u32;
            }
        }
        true
    }

    /// Deposit a sloped edge into device rows `ys` of the accumulation window.
    /// `false` when cancelled.
    #[inline(always)]
    fn deposit_sloped_edge(
        &mut self,
        e: Edge,
        ys: std::ops::Range<usize>,
        window: AccumWindow,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
    ) -> bool {
        for y in ys {
            if y & 0xff == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let yf = y as f32;
            let ya = e.y_top.max(yf);
            let yb = e.y_bot.min(yf + 1.0);
            if yb <= ya {
                continue;
            }
            let xa = e.x_at_top + (ya - e.y_top) * e.dxdy;
            let xb = e.x_at_top + (yb - e.y_top) * e.dxdy;
            let lr = y - window.rows.row_start;
            let base = lr * window.stride;
            deposit_edge_row(
                &mut self.acc,
                base,
                xa,
                ya,
                xb,
                yb,
                e.dir,
                window.fwidth,
                window.bx,
                window.stride,
                &mut self.row_min[lr],
                &mut self.row_max[lr],
            );
        }
        true
    }

    /// Pass 2 of the accumulation path: per emitted row, prefix-sum the
    /// deposits into coverage, hand the covered span to `row` and reset the
    /// row's cells. `false` when cancelled.
    ///
    /// The scalar branch is a single fused pass (prefix-sum, convert, emit,
    /// reset) — byte-identical to the reference inner loop and with no
    /// per-row overhead. Wide rows take the AVX2 conversion, which requires a
    /// separate prefix-sum write-back (the SIMD convert cannot fuse with the
    /// sequential sum); it is bit-for-bit identical to the scalar branch.
    #[inline(always)]
    fn sweep_rows(
        &mut self,
        window: AccumWindow,
        rule: FillRule,
        runs_mode: bool,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        row: &mut impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) -> bool {
        let use_avx2 = coverage_use_avx2();
        let row_start = window.rows.row_start;
        for lr in (window.rows.emit_start - row_start)..(window.rows.emit_end - row_start) {
            if lr & 0x1f == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let cmin = self.row_min[lr];
            let cmax = self.row_max[lr];
            if cmin > cmax {
                continue;
            }
            let (cmin, cmax) = (cmin as usize, cmax as usize);
            #[cfg(feature = "profiling")]
            {
                self.prof.cur().accum_cells_swept += (cmax - cmin + 1) as u64;
            }
            let base = lr * window.stride;
            // Wide rows look for untouched gaps and, in run-aware mode, hand
            // the row over as runs; narrow rows (small curved fills, steep
            // hairlines) keep the plain per-cell sweep and a single run, with
            // no per-row bookkeeping.
            let find_gaps = cmax - cmin + 1 >= COMPACT_GAP_MIN_SPAN;
            let mut emit_runs = false;

            // `AVX2_MIN_SPAN == usize::MAX` is the documented "disabled"
            // sentinel (see its doc comment), making this deliberately
            // always-false until a workload lowers the constant.
            #[allow(clippy::absurd_extreme_comparisons)]
            let (first, last) = if use_avx2 && cmax - cmin + 1 >= AVX2_MIN_SPAN {
                self.sweep_row_avx2(base, window, cmin, cmax, rule)
            } else if !find_gaps {
                self.sweep_row_cells(base, window, cmin, cmax, rule)
            } else {
                emit_runs = runs_mode;
                self.sweep_row_gaps(base, window, cmin, cmax, rule, runs_mode)
            };

            if first <= last {
                self.emit_accum_row(row_start + lr, first, last, emit_runs, row);
            }
        }
        true
    }

    /// Accumulation-path row with the AVX2 conversion: prefix-sum the cells
    /// `cmin..=cmax` of the row at `base` in place, convert them, then reset
    /// them. Returns the first and last covered column (`first > last` when
    /// none).
    #[inline(always)]
    fn sweep_row_avx2(
        &mut self,
        base: usize,
        window: AccumWindow,
        cmin: usize,
        cmax: usize,
        rule: FillRule,
    ) -> (usize, usize) {
        let bx = window.bx;
        let mut first = window.width;
        let mut last = 0usize;
        let acc = &mut self.acc[base..base + window.stride];
        let mut running = 0.0f32;
        for c in cmin..=cmax {
            running += acc[c];
            acc[c] = running;
        }
        convert_coverage(&acc[cmin..=cmax], &mut self.cov, bx + cmin, rule);
        for c in cmin..=cmax {
            let x = bx + c;
            if self.cov[x] != 0 {
                first = first.min(x);
                last = x;
            }
            acc[c] = 0.0;
        }
        acc[cmax + 1] = 0.0;
        (first, last)
    }

    /// Accumulation-path row, plain per-cell sweep: prefix-sum, convert and
    /// reset the cells `cmin..=cmax` of the row at `base` in one pass.
    /// Returns the first and last covered column (`first > last` when none).
    #[inline(always)]
    fn sweep_row_cells(
        &mut self,
        base: usize,
        window: AccumWindow,
        cmin: usize,
        cmax: usize,
        rule: FillRule,
    ) -> (usize, usize) {
        let bx = window.bx;
        let mut first = window.width;
        let mut last = 0usize;
        let acc = &mut self.acc[base..base + window.stride];
        let mut running = 0.0f32;
        for c in cmin..=cmax {
            running += acc[c];
            acc[c] = 0.0;
            let byte = coverage_byte(running, rule);
            let x = bx + c;
            self.cov[x] = byte;
            if byte != 0 {
                first = first.min(x);
                last = x;
            }
        }
        acc[cmax + 1] = 0.0;
        (first, last)
    }

    /// Accumulation-path row that skips untouched gaps: like
    /// [`Self::sweep_row_cells`], but a stretch of untouched cells is written
    /// with one `fill` or, in run-aware mode, recorded in `row_runs` as a
    /// constant run. Returns the first and last covered column.
    ///
    /// A cell no edge touched holds zero, and adding zero leaves the
    /// running sum (up to the sign of a zero, which `coverage_byte`
    /// does not see) and so the coverage byte unchanged. A stretch
    /// of such cells is therefore one constant: its byte is
    /// computed once and written with a `fill`, or, in run-aware
    /// mode when long enough and fully covered, handed over as a
    /// constant run without touching the buffer at all. The bytes, `first` and
    /// `last` are exactly those of converting every cell; a
    /// rectangle's row costs its two edge cells instead of its
    /// width.
    #[inline(always)]
    fn sweep_row_gaps(
        &mut self,
        base: usize,
        window: AccumWindow,
        cmin: usize,
        cmax: usize,
        rule: FillRule,
        runs_mode: bool,
    ) -> (usize, usize) {
        let bx = window.bx;
        let mut first = window.width;
        let mut last = 0usize;
        let acc = &mut self.acc[base..base + window.stride];
        let mut running = 0.0f32;
        self.row_runs.clear();
        // Local column where the pending run of written cells starts.
        let mut cells_from = cmin;
        let mut c = cmin;
        while c <= cmax {
            let v = acc[c];
            if v == 0.0
                && c + COMPACT_GAP_PROBE <= cmax + 1
                && acc[c + 1..c + COMPACT_GAP_PROBE]
                    .iter()
                    .all(|&cell| cell == 0.0)
            {
                let gap = acc[c..=cmax]
                    .iter()
                    .position(|&cell| cell != 0.0)
                    .unwrap_or(cmax + 1 - c);
                let end = c + gap;
                let byte = coverage_byte(running, rule);
                // Only empty and fully covered gaps become runs: a
                // constant *partial* run would take the consumer's
                // scalar constant blend, slower than the vectorized
                // mask blend its bytes get.
                if runs_mode && gap >= COMPACT_RUN_MIN && (byte == 0 || byte == 255) {
                    push_gap_runs(&mut self.row_runs, bx, cells_from, c, end, byte);
                    cells_from = end;
                } else if byte != 0 {
                    self.cov[bx + c..bx + end].fill(byte);
                }
                if byte != 0 {
                    first = first.min(bx + c);
                    last = bx + end - 1;
                }
                c = end;
                continue;
            }
            running += v;
            acc[c] = 0.0;
            let byte = coverage_byte(running, rule);
            let x = bx + c;
            self.cov[x] = byte;
            if byte != 0 {
                first = first.min(x);
                last = x;
            }
            c += 1;
        }
        acc[cmax + 1] = 0.0;
        if cells_from <= cmax {
            self.row_runs.push(CovRun {
                x0: (bx + cells_from) as u32,
                x1: (bx + cmax + 1) as u32,
                fill: None,
            });
        }
        (first, last)
    }

    /// Hand an accumulation-path row's covered span `first..=last` to `row`
    /// (as `row_runs` when `emit_runs`, else as one run) and reset the
    /// coverage it left in the buffer.
    #[inline(always)]
    fn emit_accum_row(
        &mut self,
        y: usize,
        first: usize,
        last: usize,
        emit_runs: bool,
        row: &mut impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) {
        self.last_covered += (last - first + 1) as u64;
        if !emit_runs {
            let whole = [CovRun {
                x0: first as u32,
                x1: last as u32 + 1,
                fill: None,
            }];
            row(y, first, last, &mut self.cov, &whole);
            self.cov[first..=last].fill(0);
            return;
        }
        // Constant runs were not written into the buffer; a
        // consumer that wrote them itself reports the row dirty.
        if row(y, first, last, &mut self.cov, &self.row_runs) {
            self.cov[first..=last].fill(0);
        } else {
            clear_cell_runs(&mut self.cov, &self.row_runs);
        }
    }

    /// Cancellation (or an unwound fill) may leave signed-area deposits in
    /// reusable scratch. Clear them on the exceptional path so the next
    /// render cannot inherit coverage.
    fn reset_cancelled_fill(&mut self) {
        self.acc.fill(0.0);
        self.acc_row.fill(0.0);
        self.cov.fill(0);
        self.cov_u16.fill(0);
        self.aet_active.clear();
        self.aet_active_next.clear();
        self.aet_touched.clear();
        self.row_runs.clear();
        self.row_runs_u16.clear();
    }

    /// Original per-scanline implementation: for each row, every edge is clipped
    /// to `[y, y+1)` and accumulated into an O(width) buffer, then prefix-summed.
    ///
    /// Test-only. Production routes oversized/sparse windows through
    /// [`Self::fill_scanline_aet`]; this naive version is kept solely as the
    /// byte-identity oracle that pins it (`aet_matches_reference_bit_exact`),
    /// so it is compiled out of shipping builds. Edges and bounds are already
    /// built by `fill`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn fill_scanline_ref(
        &mut self,
        width: usize,
        _height: usize,
        rule: FillRule,
        row_start: usize,
        row_end: usize,
        mut row: impl FnMut(usize, usize, usize, &mut [u8]),
    ) {
        if self.acc_row.len() < width + 1 {
            self.acc_row.resize(width + 1, 0.0);
        }
        let fwidth = width as f32;
        for y in row_start..row_end {
            let yf = y as f32;
            let mut col_min = width;
            let mut col_max = 0usize;
            for e in &self.edges {
                let ya = e.y_top.max(yf);
                let yb = e.y_bot.min(yf + 1.0);
                if yb <= ya {
                    continue;
                }
                let xa = e.x_at_top + (ya - e.y_top) * e.dxdy;
                let xb = e.x_at_top + (yb - e.y_top) * e.dxdy;
                accumulate(
                    &mut self.acc_row,
                    xa,
                    ya,
                    xb,
                    yb,
                    e.dir,
                    fwidth,
                    &mut col_min,
                    &mut col_max,
                );
            }
            if col_min > col_max {
                continue;
            }
            let mut running = 0.0f32;
            let mut first = width;
            let mut last = 0usize;
            for x in col_min..=col_max {
                running += self.acc_row[x];
                self.acc_row[x] = 0.0;
                let byte = coverage_byte(running, rule);
                self.cov[x] = byte;
                if byte != 0 {
                    first = first.min(x);
                    last = x;
                }
            }
            self.acc_row[col_max + 1] = 0.0;
            if first <= last {
                self.last_covered += (last - first + 1) as u64;
                row(y, first, last, &mut self.cov);
                for c in &mut self.cov[first..=last] {
                    *c = 0;
                }
            }
        }
    }

    /// Active-edge-table variant of [`Self::fill_scanline_ref`]: same O(width)
    /// scanline buffer, but instead of rescanning every edge per row it keeps
    /// only the edges overlapping the current row, so cost is O(edges + Σ active)
    /// rather than O(edges × rows). This is the production oversized/sparse-window
    /// fallback; `fill_scanline_ref` is retained naive as the byte-identity
    /// oracle. Bit-exactness holds because, per row, the *contributing* edges
    /// (those passing the `yb <= ya` clip) are accumulated in the identical
    /// original-edge-index order — only non-contributing float no-ops are skipped.
    #[allow(clippy::too_many_arguments)]
    fn fill_scanline_aet(
        &mut self,
        width: usize,
        _height: usize,
        rule: FillRule,
        row_start: usize,
        row_end: usize,
        emit_start: usize,
        emit_end: usize,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        runs_mode: bool,
        mut row: impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) -> bool {
        if self.acc_row.len() < width + 1 {
            self.acc_row.resize(width + 1, 0.0);
        }
        #[cfg(feature = "profiling")]
        let mut lap = self.prof.time_fills.then(crate::profiling::Lap::start);
        #[cfg(feature = "profiling")]
        let prof_timed = u64::from(self.prof.time_fills);

        let rows = FillRows {
            row_start,
            row_end,
            emit_start,
            emit_end,
        };
        #[cfg(feature = "profiling")]
        let mut prof_edge_rows = 0u64;
        if !self.bucket_aet_edges(
            rows,
            should_cancel,
            #[cfg(feature = "profiling")]
            &mut prof_edge_rows,
        ) {
            return false;
        }

        // --- Sweep rows, maintaining the index-sorted active list. ---
        //
        // Row repetition (run-aware mode only): when every active edge of a
        // row is vertical and spans the whole row, each deposit is
        // `accumulate(x, yf, x, yf + 1, dir)` — the same columns, the same
        // `cover = ((yf + 1) - yf) * dir = dir` (exact for `y < 2^24`) and the
        // same `x = x_at_top + (yf - y_top) * 0.0` (a zero of fixed sign, or
        // NaN in every row alike) — so the next row with the same active set,
        // still spanning it, accumulates bit-identical values in the same
        // order and converts to the same cells, runs and span. Its cells are
        // then kept in `cov` (`held`) and re-emitted instead of re-deposited
        // and re-converted: the interior rows of a page-sized rectangle or of
        // a stroked frame. Any change (an edge activating or retiring, an
        // edge ending inside the row, a consumer that wrote the buffer)
        // releases the held cells and computes the row normally.
        let mut held: Option<(usize, usize)> = None;
        self.aet_active.clear();
        #[cfg(feature = "profiling")]
        {
            let setup = crate::profiling::lap_opt(&mut lap);
            let c = self.prof.cur();
            c.ns_aet_setup += setup;
            c.edge_rows += prof_edge_rows;
            c.clock_reads += 2 * prof_timed;
        }
        for lr in (emit_start - row_start)..(emit_end - row_start) {
            if lr & 0x0f == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let y = row_start + lr;
            let prev_active = self.aet_active.len();

            let b0 = self.aet_bucket_start[lr] as usize;
            let b1 = self.aet_bucket_start[lr + 1] as usize;
            self.merge_activating_edges(b0, b1, y as u32);

            // No activation and no retirement leaves the (index-sorted)
            // active set unchanged.
            let unchanged = b0 == b1 && self.aet_active.len() == prev_active;
            if self.repeat_held_row(&mut held, unchanged, y, &mut row) {
                continue;
            }

            let Some((col_min, col_max, all_vertical_full)) =
                self.accumulate_active_edges(y, width, runs_mode, should_cancel)
            else {
                return false;
            };

            #[cfg(feature = "profiling")]
            {
                self.prof.cur().aet_active_visits += self.aet_active.len() as u64;
            }
            if col_min > col_max {
                continue;
            }
            #[cfg(feature = "profiling")]
            {
                let span = (col_max - col_min + 1) as u64;
                let intervals = self.aet_touched.len();
                let c = self.prof.cur();
                if intervals > SPARSE_MAX_INTERVALS {
                    c.aet_rows_dense_many += 1;
                    c.aet_dense_cells_swept += span;
                } else if (span as usize) < SPARSE_MIN_SPAN {
                    c.aet_rows_dense_short += 1;
                    c.aet_dense_cells_swept += span;
                } else {
                    c.aet_rows_sparse += 1;
                }
            }
            self.row_runs.clear();
            let (first, last) = convert_row_sparse(
                &mut self.acc_row,
                &mut self.cov,
                &mut self.aet_touched,
                col_min,
                col_max,
                rule,
                runs_mode.then_some(&mut self.row_runs),
            );
            if first <= last {
                held = self.emit_aet_row(y, first, last, runs_mode, all_vertical_full, &mut row);
            }
        }
        if held.is_some() {
            clear_cell_runs(&mut self.cov, &self.row_runs);
        }
        #[cfg(feature = "profiling")]
        {
            let sweep = crate::profiling::lap_opt(&mut lap);
            let c = self.prof.cur();
            c.ns_aet_sweep += sweep;
            c.clock_reads += 1 * prof_timed;
        }
        true
    }

    /// CSR counting sort for the AET sweep: bucket the contributing edges by
    /// activation row into `aet_order` / `aet_bucket_start`, and record each
    /// one's retirement row in `aet_erend`. `false` when cancelled.
    ///
    /// An edge's row span is exactly the fast path's (raster.rs deposit loop):
    /// the saturating `as` casts also fix NaN (→0) and out-of-range coords, so
    /// the AET must reproduce them verbatim rather than "improve" on them.
    ///
    /// With a row window (`emit_start..emit_end`), an edge that starts above
    /// it is bucketed at the window's first row instead, and one that lies
    /// wholly outside is dropped. Buckets are still filled in edge-index
    /// order, so every row inside the window sees the same contributing
    /// edges in the same order as the unrestricted sweep.
    #[inline(always)]
    fn bucket_aet_edges(
        &mut self,
        rows: FillRows,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        #[cfg(feature = "profiling")] prof_edge_rows: &mut u64,
    ) -> bool {
        let row_start = rows.row_start;
        let bh = rows.row_end - row_start;
        self.aet_bucket_start.clear();
        self.aet_bucket_start.resize(bh + 1, 0);
        if self.aet_erend.len() < self.edges.len() {
            self.aet_erend.resize(self.edges.len(), 0);
        }
        let mut contributing = 0usize;
        for (edge_index, e) in self.edges.iter().enumerate() {
            if edge_index & 0xff == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let (er_start, er_end) = aet_edge_rows(e, rows);
            if er_start >= er_end {
                continue; // touches no row — a pure no-op in the reference too
            }
            let lr = er_start as usize - row_start;
            self.aet_bucket_start[lr + 1] += 1; // count into [lr+1] for the scan
            contributing += 1;
            #[cfg(feature = "profiling")]
            {
                *prof_edge_rows += (er_end - er_start) as u64;
            }
        }
        for lr in 0..bh {
            self.aet_bucket_start[lr + 1] += self.aet_bucket_start[lr];
        }
        // Scatter edge indices in edge-index order → every bucket is index-sorted
        // for free. `aet_active_next` doubles as the per-row write cursor here.
        self.aet_order.clear();
        self.aet_order.resize(contributing, 0);
        self.aet_active_next.clear();
        self.aet_active_next
            .extend_from_slice(&self.aet_bucket_start[..bh]);
        for (i, e) in self.edges.iter().enumerate() {
            if i & 0xff == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let (er_start, er_end) = aet_edge_rows(e, rows);
            if er_start >= er_end {
                continue;
            }
            let lr = er_start as usize - row_start;
            let pos = self.aet_active_next[lr] as usize;
            self.aet_order[pos] = i as u32;
            self.aet_active_next[lr] += 1;
            self.aet_erend[i] = er_end as u32;
        }
        true
    }

    /// Merge the edges activating at this row (`aet_order[b0..b1]`) into the
    /// active list, dropping retired ones (`er_end <= yu`), all
    /// order-preserving. Bucket edges have er_start == y so they never retire
    /// this row; active and bucket index-sets are disjoint, so no equal-key
    /// case arises.
    #[inline(always)]
    fn merge_activating_edges(&mut self, b0: usize, b1: usize, yu: u32) {
        self.aet_active_next.clear();
        let mut i = 0usize;
        let mut j = b0;
        while i < self.aet_active.len() && j < b1 {
            let a = self.aet_active[i];
            if self.aet_erend[a as usize] <= yu {
                i += 1;
                continue;
            }
            let bk = self.aet_order[j];
            if a < bk {
                self.aet_active_next.push(a);
                i += 1;
            } else {
                self.aet_active_next.push(bk);
                j += 1;
            }
        }
        while i < self.aet_active.len() {
            let a = self.aet_active[i];
            if self.aet_erend[a as usize] > yu {
                self.aet_active_next.push(a);
            }
            i += 1;
        }
        while j < b1 {
            self.aet_active_next.push(self.aet_order[j]);
            j += 1;
        }
        std::mem::swap(&mut self.aet_active, &mut self.aet_active_next);
    }

    /// Re-emit the held row for row `y` when the active set is `unchanged`
    /// and every edge still spans the row (see the row-repetition note in
    /// [`Self::fill_scanline_aet`]); otherwise release the held cells.
    /// Returns whether row `y` was emitted.
    #[inline(always)]
    fn repeat_held_row(
        &mut self,
        held: &mut Option<(usize, usize)>,
        unchanged: bool,
        y: usize,
        row: &mut impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) -> bool {
        let Some((first, last)) = *held else {
            return false;
        };
        let yf = y as f32;
        let repeat = unchanged
            && self
                .aet_active
                .iter()
                .all(|&ei| self.edges[ei as usize].y_bot >= yf + 1.0);
        if !repeat {
            clear_cell_runs(&mut self.cov, &self.row_runs);
            *held = None;
            return false;
        }
        #[cfg(feature = "profiling")]
        {
            self.prof.cur().aet_rows_repeated += 1;
        }
        self.last_covered += (last - first + 1) as u64;
        if row(y, first, last, &mut self.cov, &self.row_runs) {
            for c in &mut self.cov[first..=last] {
                *c = 0;
            }
            *held = None;
        }
        true
    }

    /// Accumulate the active edges into `acc_row` for row `y`, in edge-index
    /// order — identical operands and order to the reference's
    /// `for e in &self.edges` filtered loop — recording each deposit's touched
    /// cells in `aet_touched`. Returns the touched column range and whether
    /// the row may be held for repetition; `None` when cancelled.
    #[inline(always)]
    fn accumulate_active_edges(
        &mut self,
        y: usize,
        width: usize,
        runs_mode: bool,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
    ) -> Option<(usize, usize, bool)> {
        let fwidth = width as f32;
        let yf = y as f32;
        let active = std::mem::take(&mut self.aet_active);
        let mut col_min = width;
        let mut col_max = 0usize;
        // Whether this row may be held for repetition (see above).
        let mut all_vertical_full = runs_mode && y < (1 << 24);
        self.aet_touched.clear();
        for (active_index, &ei) in active.iter().enumerate() {
            if active_index & 0xfff == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                self.aet_active = active;
                return None;
            }
            let e = self.edges[ei as usize];
            let ya = e.y_top.max(yf);
            let yb = e.y_bot.min(yf + 1.0);
            all_vertical_full &= e.dxdy == 0.0 && ya == yf && yb == yf + 1.0;
            if yb <= ya {
                continue;
            }
            let xa = e.x_at_top + (ya - e.y_top) * e.dxdy;
            let xb = e.x_at_top + (yb - e.y_top) * e.dxdy;
            // Per-edge touched range: `deposit_partial` writes cells
            // `c` and `c + 1` for every column `c` it reports.
            let mut edge_min = width;
            let mut edge_max = 0usize;
            accumulate(
                &mut self.acc_row,
                xa,
                ya,
                xb,
                yb,
                e.dir,
                fwidth,
                &mut edge_min,
                &mut edge_max,
            );
            if edge_min <= edge_max {
                col_min = col_min.min(edge_min);
                col_max = col_max.max(edge_max);
                self.aet_touched
                    .push((edge_min as u32, edge_max as u32 + 2));
            }
        }
        self.aet_active = active;
        Some((col_min, col_max, all_vertical_full))
    }

    /// Hand an AET row's covered span `first..=last` to `row` and reset what
    /// it left in the buffer, or keep it there for repetition. Returns the
    /// span when the row is held.
    #[inline(always)]
    fn emit_aet_row(
        &mut self,
        y: usize,
        first: usize,
        last: usize,
        runs_mode: bool,
        all_vertical_full: bool,
        row: &mut impl FnMut(usize, usize, usize, &mut [u8], &[CovRun]) -> bool,
    ) -> Option<(usize, usize)> {
        self.last_covered += (last - first + 1) as u64;
        let dirty = row(y, first, last, &mut self.cov, &self.row_runs);
        if !runs_mode || dirty {
            for c in &mut self.cov[first..=last] {
                *c = 0;
            }
            return None;
        }
        if all_vertical_full {
            return Some((first, last));
        }
        // Only the cell runs were written (and may hold coverage).
        clear_cell_runs(&mut self.cov, &self.row_runs);
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_inner_u16(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        rows: std::ops::Range<usize>,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        row: impl FnMut(usize, usize, usize, &mut [u16], &[CovRunU16]) -> bool,
    ) -> bool {
        if width == 0 || height == 0 {
            return true;
        }
        if should_cancel.is_some_and(|cancel| cancel()) {
            return false;
        }
        if self.cov_u16.len() < width {
            self.cov_u16.resize(width, 0);
        }
        let Some([x_min, y_min, x_max, y_max]) = self.build_edges(points, subpaths, should_cancel)
        else {
            self.reset_cancelled_fill();
            return false;
        };
        if self.edges.is_empty() {
            return true;
        }
        self.last_edges = self.edges.len() as u64;

        let row_start = y_min.floor().max(0.0) as usize;
        let row_end = (y_max.ceil().min(height as f32)) as usize;
        self.last_covered = 0;
        let emit_start = row_start.max(rows.start);
        let emit_end = row_end.min(rows.end);
        if row_end <= row_start || emit_end <= emit_start {
            self.last_rows = 0;
            return true;
        }
        self.last_rows = (emit_end - emit_start) as u64;
        let fill_rows = FillRows {
            row_start,
            row_end,
            emit_start,
            emit_end,
        };

        let fwidth = width as f32;
        let bx = (x_min.floor().clamp(0.0, (width - 1) as f32)) as usize;
        let right = (x_max.ceil().clamp(0.0, fwidth)) as usize;
        let bw = right.saturating_sub(bx).max(1);
        let bh = row_end - row_start;
        let stride = bw + 2;
        let cells = stride.saturating_mul(bh);
        let sparse = cells > CACHE_WINDOW_CELLS && self.edges.len().saturating_mul(8) < cells;
        if cells > MAX_WINDOW_CELLS || sparse {
            let completed = self.fill_scanline_aet_u16(width, rule, fill_rows, should_cancel, row);
            if !completed {
                self.reset_cancelled_fill();
            }
            return completed;
        }

        if self.acc.len() < cells {
            self.acc.resize(cells, 0.0);
        }
        if self.row_min.len() < bh {
            self.row_min.resize(bh, 0);
            self.row_max.resize(bh, 0);
        }
        for lr in 0..bh {
            self.row_min[lr] = u32::MAX;
            self.row_max[lr] = 0;
        }
        let window = AccumWindow {
            rows: fill_rows,
            bx,
            stride,
            width,
            fwidth,
        };
        if !self.deposit_edges(window, should_cancel) {
            self.reset_cancelled_fill();
            return false;
        }
        let mut row = row;
        if !self.sweep_rows_u16(window, rule, should_cancel, &mut row) {
            self.reset_cancelled_fill();
            return false;
        }
        true
    }

    fn sweep_rows_u16(
        &mut self,
        window: AccumWindow,
        rule: FillRule,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        row: &mut impl FnMut(usize, usize, usize, &mut [u16], &[CovRunU16]) -> bool,
    ) -> bool {
        let row_start = window.rows.row_start;
        for lr in (window.rows.emit_start - row_start)..(window.rows.emit_end - row_start) {
            if lr & 0x1f == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let cmin = self.row_min[lr];
            let cmax = self.row_max[lr];
            if cmin > cmax {
                continue;
            }
            let (cmin, cmax) = (cmin as usize, cmax as usize);
            let base = lr * window.stride;
            let find_gaps = cmax - cmin + 1 >= COMPACT_GAP_MIN_SPAN;
            let (first, last) = if find_gaps {
                self.sweep_row_gaps_u16(base, window, cmin, cmax, rule)
            } else {
                self.sweep_row_cells_u16(base, window, cmin, cmax, rule)
            };
            if first <= last {
                self.emit_accum_row_u16(row_start + lr, first, last, find_gaps, row);
            }
        }
        true
    }

    fn sweep_row_cells_u16(
        &mut self,
        base: usize,
        window: AccumWindow,
        cmin: usize,
        cmax: usize,
        rule: FillRule,
    ) -> (usize, usize) {
        let bx = window.bx;
        let mut first = window.width;
        let mut last = 0usize;
        let acc = &mut self.acc[base..base + window.stride];
        let mut running = 0.0f32;
        for (offset, cell) in acc[cmin..=cmax].iter_mut().enumerate() {
            let c = cmin + offset;
            running += *cell;
            *cell = 0.0;
            let val = coverage_u16(running, rule);
            let x = bx + c;
            self.cov_u16[x] = val;
            if val != 0 {
                first = first.min(x);
                last = x;
            }
        }
        acc[cmax + 1] = 0.0;
        (first, last)
    }

    fn sweep_row_gaps_u16(
        &mut self,
        base: usize,
        window: AccumWindow,
        cmin: usize,
        cmax: usize,
        rule: FillRule,
    ) -> (usize, usize) {
        let bx = window.bx;
        let mut first = window.width;
        let mut last = 0usize;
        let acc = &mut self.acc[base..base + window.stride];
        let mut running = 0.0f32;
        self.row_runs_u16.clear();
        let mut cells_from = cmin;
        let mut c = cmin;
        while c <= cmax {
            let v = acc[c];
            let has_gap = v == 0.0
                && c + COMPACT_GAP_PROBE <= cmax + 1
                && acc[c + 1..c + COMPACT_GAP_PROBE]
                    .iter()
                    .all(|&cell| cell == 0.0);
            if has_gap {
                let gap = acc[c..=cmax]
                    .iter()
                    .position(|&cell| cell != 0.0)
                    .unwrap_or(cmax + 1 - c);
                let end = c + gap;
                let val = coverage_u16(running, rule);
                if gap >= COMPACT_RUN_MIN {
                    push_gap_runs_u16(&mut self.row_runs_u16, bx, cells_from, c, end, val);
                    cells_from = end;
                } else if val != 0 {
                    self.cov_u16[bx + c..bx + end].fill(val);
                }
                if val != 0 {
                    first = first.min(bx + c);
                    last = bx + end - 1;
                }
                c = end;
                continue;
            }
            running += v;
            acc[c] = 0.0;
            let val = coverage_u16(running, rule);
            let x = bx + c;
            self.cov_u16[x] = val;
            if val != 0 {
                first = first.min(x);
                last = x;
            }
            c += 1;
        }
        acc[cmax + 1] = 0.0;
        if cells_from <= cmax {
            self.row_runs_u16.push(CovRunU16 {
                x0: (bx + cells_from) as u32,
                x1: (bx + cmax + 1) as u32,
                fill: None,
            });
        }
        (first, last)
    }

    fn emit_accum_row_u16(
        &mut self,
        y: usize,
        first: usize,
        last: usize,
        emit_runs: bool,
        row: &mut impl FnMut(usize, usize, usize, &mut [u16], &[CovRunU16]) -> bool,
    ) {
        self.last_covered += (last - first + 1) as u64;
        if !emit_runs {
            let whole = [CovRunU16 {
                x0: first as u32,
                x1: last as u32 + 1,
                fill: None,
            }];
            row(y, first, last, &mut self.cov_u16, &whole);
            self.cov_u16[first..=last].fill(0);
            return;
        }
        if row(y, first, last, &mut self.cov_u16, &self.row_runs_u16) {
            self.cov_u16[first..=last].fill(0);
        } else {
            clear_cell_runs_u16(&mut self.cov_u16, &self.row_runs_u16);
        }
    }

    fn fill_scanline_aet_u16(
        &mut self,
        width: usize,
        rule: FillRule,
        rows: FillRows,
        should_cancel: Option<&(dyn Fn() -> bool + Send + Sync)>,
        mut row: impl FnMut(usize, usize, usize, &mut [u16], &[CovRunU16]) -> bool,
    ) -> bool {
        if self.acc_row.len() < width + 1 {
            self.acc_row.resize(width + 1, 0.0);
        }
        #[cfg(feature = "profiling")]
        let mut prof_edge_rows = 0u64;
        if !self.bucket_aet_edges(
            rows,
            should_cancel,
            #[cfg(feature = "profiling")]
            &mut prof_edge_rows,
        ) {
            return false;
        }
        self.aet_active.clear();
        for lr in (rows.emit_start - rows.row_start)..(rows.emit_end - rows.row_start) {
            if lr & 0x0f == 0 && should_cancel.is_some_and(|cancel| cancel()) {
                return false;
            }
            let y = rows.row_start + lr;
            let b0 = self.aet_bucket_start[lr] as usize;
            let b1 = self.aet_bucket_start[lr + 1] as usize;
            self.merge_activating_edges(b0, b1, y as u32);
            let Some((col_min, col_max, _)) =
                self.accumulate_active_edges(y, width, true, should_cancel)
            else {
                return false;
            };
            if col_min > col_max {
                continue;
            }
            self.row_runs_u16.clear();
            let (first, last) = convert_row_sparse_u16(
                &mut self.acc_row,
                &mut self.cov_u16,
                &mut self.aet_touched,
                col_min,
                col_max,
                rule,
                &mut self.row_runs_u16,
            );
            if first <= last {
                self.emit_aet_row_u16(y, first, last, &mut row);
            }
        }
        true
    }

    fn emit_aet_row_u16(
        &mut self,
        y: usize,
        first: usize,
        last: usize,
        row: &mut impl FnMut(usize, usize, usize, &mut [u16], &[CovRunU16]) -> bool,
    ) {
        self.last_covered += (last - first + 1) as u64;
        if row(y, first, last, &mut self.cov_u16, &self.row_runs_u16) {
            self.cov_u16[first..=last].fill(0);
        } else {
            clear_cell_runs_u16(&mut self.cov_u16, &self.row_runs_u16);
        }
    }
}

/// A fill's rows: the path's own `[row_start, row_end)` and, within them,
/// the emitted `[emit_start, emit_end)`.
#[derive(Debug, Clone, Copy)]
struct FillRows {
    row_start: usize,
    row_end: usize,
    emit_start: usize,
    emit_end: usize,
}

/// The bbox-local accumulation window of a fill, shared by its deposit and
/// sweep passes.
#[derive(Debug, Clone, Copy)]
struct AccumWindow {
    rows: FillRows,
    /// Device column of the window's first cell.
    bx: usize,
    /// Cells per local row: window width + carry cell + rounding slack.
    stride: usize,
    /// Device width, and as `f32`.
    width: usize,
    fwidth: f32,
}

/// An edge's AET row span `[er_start, er_end)` within the emitted rows,
/// computed exactly as the accumulation path's deposit loop does.
#[inline(always)]
fn aet_edge_rows(e: &Edge, rows: FillRows) -> (isize, isize) {
    let er_start = (e.y_top.floor() as isize)
        .max(rows.row_start as isize)
        .max(rows.emit_start as isize);
    let er_end = (e.y_bot.ceil() as isize)
        .min(rows.row_end as isize)
        .max(0)
        .min(rows.emit_end as isize);
    (er_start, er_end)
}

/// Zero the coverage bytes of the written-cell (`fill: None`) runs in `runs`;
/// constant runs were never written into `cov`.
#[inline(always)]
fn clear_cell_runs(cov: &mut [u8], runs: &[CovRun]) {
    for run in runs {
        if run.fill.is_none() {
            cov[run.x0 as usize..run.x1 as usize].fill(0);
        }
    }
}

/// Run-aware gap over local cells `[c, end)` with coverage `byte` (0 or
/// 255): close the pending written-cells run that started at `cells_from`,
/// then record a covered gap as a constant run (an empty one is omitted).
#[inline(always)]
fn push_gap_runs(
    runs: &mut Vec<CovRun>,
    bx: usize,
    cells_from: usize,
    c: usize,
    end: usize,
    byte: u8,
) {
    if cells_from < c {
        runs.push(CovRun {
            x0: (bx + cells_from) as u32,
            x1: (bx + c) as u32,
            fill: None,
        });
    }
    if byte != 0 {
        runs.push(CovRun {
            x0: (bx + c) as u32,
            x1: (bx + end) as u32,
            fill: Some(byte),
        });
    }
}

/// Convert a run of prefix-summed signed-area values (`running[i]`) into coverage
/// bytes written at `cov[dst_start + i]`. Runtime-dispatched to AVX2 when
/// available; the scalar reference and the AVX2 path are bit-for-bit identical.
/// Above this many contributing edges on one row the touched intervals are
/// dense enough that sorting them costs more than the cells they would skip;
/// the row takes the plain dense sweep instead.
const SPARSE_MAX_INTERVALS: usize = 48;
/// Below this row span the dense sweep is already a handful of cells.
const SPARSE_MIN_SPAN: usize = 64;

/// Pass 2 for one scanline of the scanline (AET) path: prefix-sum the signed
/// areas in `acc[col_min..=col_max]` into coverage bytes in `cov`, reset the
/// touched cells, and return the first and last column with non-zero coverage
/// (`first > last` when none).
///
/// `touched` lists the `[start, end)` cell ranges the row's deposits wrote,
/// one per contributing edge. Cells outside every range still hold `0.0`, so
/// adding them leaves the running sum unchanged (up to the sign of zero, which
/// `coverage_byte` does not see): the running coverage is constant across each
/// gap and is written with one `fill` instead of a per-cell sum, convert, and
/// reset. This is what makes a page-sized rectangle, or the stroked border of
/// one, cost a few cells per row instead of a full-width float walk; the
/// output is byte-identical to the dense sweep (`aet_sparse_rows_match_dense`).
/// A row with many edges or a short span runs the dense sweep unchanged.
///
/// With `runs` (run-aware mode) the constant non-zero gaps are recorded as
/// `fill: Some(byte)` runs instead of being written into `cov`, and the
/// converted cells as `fill: None` runs; zero gaps are omitted. `first` /
/// `last` and every written cell are the same in both modes.
fn convert_row_sparse(
    acc: &mut [f32],
    cov: &mut [u8],
    touched: &mut [(u32, u32)],
    col_min: usize,
    col_max: usize,
    rule: FillRule,
    mut runs: Option<&mut Vec<CovRun>>,
) -> (usize, usize) {
    let width = cov.len();
    let mut running = 0.0f32;
    let mut first = width;
    let mut last = 0usize;

    // Append a written-cells run, merging with an adjacent one.
    fn push_cells(runs: &mut Option<&mut Vec<CovRun>>, x0: usize, x1: usize) {
        if let Some(runs) = runs.as_deref_mut()
            && x0 < x1
        {
            match runs.last_mut() {
                Some(prev) if prev.fill.is_none() && prev.x1 as usize == x0 => prev.x1 = x1 as u32,
                _ => runs.push(CovRun {
                    x0: x0 as u32,
                    x1: x1 as u32,
                    fill: None,
                }),
            }
        }
    }

    if touched.len() > SPARSE_MAX_INTERVALS || col_max - col_min + 1 < SPARSE_MIN_SPAN {
        push_cells(&mut runs, col_min, col_max + 1);
        for x in col_min..=col_max {
            running += acc[x];
            acc[x] = 0.0;
            let byte = coverage_byte(running, rule);
            cov[x] = byte;
            if byte != 0 {
                first = first.min(x);
                last = x;
            }
        }
        acc[col_max + 1] = 0.0;
        return (first, last);
    }

    touched.sort_unstable_by_key(|range| range.0);
    // Cells are converted through `col_max` (as the dense sweep does); the
    // carry cell `col_max + 1` is only reset.
    let convert_end = col_max + 1;
    let mut x = col_min;
    let mut i = 0;
    while i < touched.len() {
        let (start, mut end) = touched[i];
        i += 1;
        while i < touched.len() && touched[i].0 <= end {
            end = end.max(touched[i].1);
            i += 1;
        }
        let start = (start as usize).max(x);
        let end = end as usize;
        // Gap before this interval: untouched cells, constant coverage.
        if start > x {
            let byte = coverage_byte(running, rule);
            if byte != 0 {
                match runs.as_deref_mut() {
                    Some(runs) => runs.push(CovRun {
                        x0: x as u32,
                        x1: start as u32,
                        fill: Some(byte),
                    }),
                    None => cov[x..start].fill(byte),
                }
                first = first.min(x);
                last = start - 1;
            }
            x = start;
        }
        let stop = end.min(convert_end);
        push_cells(&mut runs, x, stop);
        while x < stop {
            running += acc[x];
            acc[x] = 0.0;
            let byte = coverage_byte(running, rule);
            cov[x] = byte;
            if byte != 0 {
                first = first.min(x);
                last = x;
            }
            x += 1;
        }
        for cell in &mut acc[stop..end] {
            *cell = 0.0;
        }
    }
    if x < convert_end {
        let byte = coverage_byte(running, rule);
        if byte != 0 {
            match runs {
                Some(runs) => runs.push(CovRun {
                    x0: x as u32,
                    x1: convert_end as u32,
                    fill: Some(byte),
                }),
                None => cov[x..convert_end].fill(byte),
            }
            first = first.min(x);
            last = col_max;
        }
    }
    acc[col_max + 1] = 0.0;
    (first, last)
}

/// Whether the AVX2 coverage-conversion path is available. The feature probe is
/// cached by the intrinsic, so this is a cheap load.
#[inline]
fn coverage_use_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
#[allow(
    unsafe_code,
    reason = "dispatches the AVX2 coverage kernel behind a runtime probe; see SAFETY comment"
)]
fn convert_coverage(running: &[f32], cov: &mut [u8], dst_start: usize, rule: FillRule) {
    // Slice the destination once, here, so the AVX2 kernel's length
    // precondition is a slice invariant rather than a caller promise: a wrong
    // `dst_start` panics on this index in *both* paths instead of becoming an
    // out-of-bounds write in the vector one.
    let dst = &mut cov[dst_start..dst_start + running.len()];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present (runtime probe above) and
            // `dst.len() == running.len()` by construction of the slice.
            unsafe {
                convert_coverage_avx2(running, dst, rule);
            }
            return;
        }
    }
    convert_coverage_scalar(running, dst, rule);
}

/// Scalar reference for [`convert_coverage`]. `cov` is the already-offset
/// destination, so it and the AVX2 kernel take the same shape of argument.
#[inline]
fn convert_coverage_scalar(running: &[f32], cov: &mut [u8], rule: FillRule) {
    for (i, &r) in running.iter().enumerate() {
        cov[i] = coverage_byte(r, rule);
    }
}

/// The single source of truth for signed-area → coverage byte. Scalar; the AVX2
/// path replicates this op sequence per lane.
#[inline(always)]
fn coverage_byte(running: f32, rule: FillRule) -> u8 {
    let c = match rule {
        FillRule::NonZero => running.abs().min(1.0),
        FillRule::EvenOdd => {
            let m = running - 2.0 * (running * 0.5).floor();
            if m > 1.0 { 2.0 - m } else { m }
        }
    };
    (c * 255.0 + 0.5) as u8
}

/// Signed-area → 16-bit analytic coverage (`0..=65535`), round-half-up.
#[inline(always)]
fn coverage_u16(running: f32, rule: FillRule) -> u16 {
    let c = match rule {
        FillRule::NonZero => running.abs().min(1.0),
        FillRule::EvenOdd => {
            let m = running - 2.0 * (running * 0.5).floor();
            if m > 1.0 { 2.0 - m } else { m }
        }
    };
    if !c.is_finite() {
        return 0;
    }
    (f64::from(c.clamp(0.0, 1.0)) * 65_535.0 + 0.5) as u16
}

#[inline(always)]
fn clear_cell_runs_u16(cov: &mut [u16], runs: &[CovRunU16]) {
    for run in runs {
        if run.fill.is_none() {
            cov[run.x0 as usize..run.x1 as usize].fill(0);
        }
    }
}

#[inline(always)]
fn push_gap_runs_u16(
    runs: &mut Vec<CovRunU16>,
    bx: usize,
    cells_from: usize,
    c: usize,
    end: usize,
    val: u16,
) {
    if cells_from < c {
        runs.push(CovRunU16 {
            x0: (bx + cells_from) as u32,
            x1: (bx + c) as u32,
            fill: None,
        });
    }
    if val != 0 {
        runs.push(CovRunU16 {
            x0: (bx + c) as u32,
            x1: (bx + end) as u32,
            fill: Some(val),
        });
    }
}

#[inline(always)]
fn push_cells_u16(runs: &mut Vec<CovRunU16>, x0: usize, x1: usize) {
    if x0 >= x1 {
        return;
    }
    match runs.last_mut() {
        Some(prev) if prev.fill.is_none() && prev.x1 as usize == x0 => prev.x1 = x1 as u32,
        _ => runs.push(CovRunU16 {
            x0: x0 as u32,
            x1: x1 as u32,
            fill: None,
        }),
    }
}

fn convert_row_dense_u16(
    acc: &mut [f32],
    cov: &mut [u16],
    col_min: usize,
    col_max: usize,
    rule: FillRule,
    runs: &mut Vec<CovRunU16>,
) -> (usize, usize) {
    let mut running = 0.0f32;
    let mut first = cov.len();
    let mut last = 0usize;
    push_cells_u16(runs, col_min, col_max + 1);
    for x in col_min..=col_max {
        running += acc[x];
        acc[x] = 0.0;
        let val = coverage_u16(running, rule);
        cov[x] = val;
        if val != 0 {
            first = first.min(x);
            last = x;
        }
    }
    acc[col_max + 1] = 0.0;
    (first, last)
}

fn convert_row_sparse_u16(
    acc: &mut [f32],
    cov: &mut [u16],
    touched: &mut [(u32, u32)],
    col_min: usize,
    col_max: usize,
    rule: FillRule,
    runs: &mut Vec<CovRunU16>,
) -> (usize, usize) {
    if touched.len() > SPARSE_MAX_INTERVALS || col_max - col_min + 1 < SPARSE_MIN_SPAN {
        return convert_row_dense_u16(acc, cov, col_min, col_max, rule, runs);
    }
    touched.sort_unstable_by_key(|range| range.0);
    let convert_end = col_max + 1;
    let mut running = 0.0f32;
    let mut first = cov.len();
    let mut last = 0usize;
    let mut x = col_min;
    let mut i = 0;
    while i < touched.len() {
        let (start, mut end) = touched[i];
        i += 1;
        while i < touched.len() && touched[i].0 <= end {
            end = end.max(touched[i].1);
            i += 1;
        }
        let start = (start as usize).max(x);
        let end = end as usize;
        if start > x {
            let val = coverage_u16(running, rule);
            if val != 0 {
                runs.push(CovRunU16 {
                    x0: x as u32,
                    x1: start as u32,
                    fill: Some(val),
                });
                first = first.min(x);
                last = start - 1;
            }
            x = start;
        }
        let stop = end.min(convert_end);
        push_cells_u16(runs, x, stop);
        while x < stop {
            running += acc[x];
            acc[x] = 0.0;
            let val = coverage_u16(running, rule);
            cov[x] = val;
            if val != 0 {
                first = first.min(x);
                last = x;
            }
            x += 1;
        }
        acc[stop..end].fill(0.0);
    }
    if x < convert_end {
        let val = coverage_u16(running, rule);
        if val != 0 {
            runs.push(CovRunU16 {
                x0: x as u32,
                x1: convert_end as u32,
                fill: Some(val),
            });
            first = first.min(x);
            last = col_max;
        }
    }
    acc[col_max + 1] = 0.0;
    (first, last)
}

/// AVX2 coverage conversion. Each lane runs the exact scalar `coverage_byte` op
/// sequence — abs via andnot, `min`/`floor`/compare via their intrinsics, the
/// `* 255.0` and `+ 0.5` as separate rounded ops (no FMA), and a truncating
/// f32→i32 cast (`cvtt`) matching `as u8` — so the result is bit-for-bit
/// identical to the scalar path. Verified by
/// `tests::avx2_convert_matches_scalar_bit_exact`.
///
/// # Safety
/// * The CPU must support AVX2 (the caller's runtime probe establishes this).
/// * `cov.len() >= running.len()` — the kernel writes `running.len()` bytes at
///   `cov[0..]` through unchecked stores. [`convert_coverage`] guarantees this
///   by slicing the destination to exactly `running.len()` before the call.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn convert_coverage_avx2(running: &[f32], cov: &mut [u8], rule: FillRule) {
    use core::arch::x86_64::*;

    let n = running.len();
    debug_assert!(
        cov.len() >= n,
        "convert_coverage_avx2: destination {} shorter than {n} coverage values",
        cov.len()
    );
    let sign = _mm256_set1_ps(-0.0);
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let half = _mm256_set1_ps(0.5);
    let s255 = _mm256_set1_ps(255.0);

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n == running.len()`.
        let r = unsafe { _mm256_loadu_ps(running.as_ptr().add(i)) };
        let c = match rule {
            FillRule::NonZero => {
                // abs(r) then min(_, 1.0)
                let a = _mm256_andnot_ps(sign, r);
                _mm256_min_ps(a, one)
            }
            FillRule::EvenOdd => {
                // m = r - 2*floor(r*0.5); c = if m > 1 { 2 - m } else { m }
                let h = _mm256_mul_ps(r, half);
                let fh = _mm256_floor_ps(h);
                let m = _mm256_sub_ps(r, _mm256_mul_ps(two, fh));
                let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(m, one);
                _mm256_blendv_ps(m, _mm256_sub_ps(two, m), gt)
            }
        };
        // (c * 255.0 + 0.5), separate mul/add to match scalar rounding.
        let scaled = _mm256_add_ps(_mm256_mul_ps(c, s255), half);
        // Truncating cast (matches `as u8`); values sit in [0.5, 255.5].
        let ints = _mm256_cvttps_epi32(scaled);
        // Pack 8×i32 → 8×u8: lane 0-3 and 4-7 packed to u16, then to u8.
        let lo = _mm256_castsi256_si128(ints);
        let hi = _mm256_extracti128_si256::<1>(ints);
        let p16 = _mm_packus_epi32(lo, hi); // 8×u16, in order 0..7
        let p8 = _mm_packus_epi16(p16, p16); // low 8 bytes = elems 0..7
        let bytes = _mm_cvtsi128_si64(p8) as u64;
        // SAFETY: `i + 8 <= n <= cov.len()` (the function's safety contract),
        // so the eight bytes written are inside `cov`.
        unsafe {
            let dst = cov.as_mut_ptr().add(i);
            core::ptr::copy_nonoverlapping(&bytes as *const u64 as *const u8, dst, 8);
        }
        i += 8;
    }
    // Scalar tail.
    while i < n {
        // SAFETY: `i < n <= cov.len()` (the function's safety contract).
        unsafe {
            *cov.get_unchecked_mut(i) = coverage_byte(*running.get_unchecked(i), rule);
        }
        i += 1;
    }
}

/// Deposit one edge segment (from `(xa, ya)` to `(xb, yb)`, `ya < yb`, both
/// within one scanline row) into a single local row of the 2D accumulation
/// buffer. `row_acc` is that row's slice (length `stride`); `bx` maps absolute
/// device columns to local indices. Byte-identical to `accumulate` — same area
/// math, only the storage index is local.
#[allow(clippy::too_many_arguments)]
#[inline]
fn deposit_edge_row(
    acc: &mut [f32],
    base: usize,
    xa: f32,
    ya: f32,
    xb: f32,
    yb: f32,
    dir: f32,
    width: f32,
    bx: usize,
    stride: usize,
    col_min: &mut u32,
    col_max: &mut u32,
) {
    let xa = xa.clamp(0.0, width);
    let xb = xb.clamp(0.0, width);
    let cover_total = (yb - ya) * dir;
    let (x0, x1) = if xa <= xb { (xa, xb) } else { (xb, xa) };
    let span = x1 - x0;

    if span < 1e-9 {
        deposit_local(
            acc,
            base,
            x0.floor(),
            cover_total,
            x0,
            width,
            bx,
            stride,
            col_min,
            col_max,
        );
        return;
    }

    let cover_per_x = cover_total / span;
    let mut c = x0.floor();
    while c < x1 - 1e-9 {
        let lo = c.max(x0);
        let hi = (c + 1.0).min(x1);
        if hi > lo {
            let cover_sub = cover_per_x * (hi - lo);
            let xmid = 0.5 * (lo + hi);
            deposit_local(
                acc, base, c, cover_sub, xmid, width, bx, stride, col_min, col_max,
            );
        }
        c += 1.0;
    }
}

/// Single-column deposit into local row `base` of `acc` (analog of
/// `deposit_partial`). `col` and `xmid` are absolute device coordinates (so the
/// area math matches the reference exactly); the write lands at `base + (col - bx)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn deposit_local(
    acc: &mut [f32],
    base: usize,
    col: f32,
    cover: f32,
    xmid: f32,
    width: f32,
    bx: usize,
    stride: usize,
    col_min: &mut u32,
    col_max: &mut u32,
) {
    let c = col.clamp(0.0, width - 1.0) as usize;
    let this_px = cover * ((c as f32 + 1.0) - xmid);
    let lc = c.saturating_sub(bx).min(stride - 2);
    acc[base + lc] += this_px;
    acc[base + lc + 1] += cover - this_px;
    if (lc as u32) < *col_min {
        *col_min = lc as u32;
    }
    if (lc as u32) > *col_max {
        *col_max = lc as u32;
    }
}

/// Reference per-scanline accumulate (unchanged original). Distributes the total
/// vertical crossing across the columns the segment spans.
#[allow(clippy::too_many_arguments)]
#[inline]
fn accumulate(
    acc: &mut [f32],
    xa: f32,
    ya: f32,
    xb: f32,
    yb: f32,
    dir: f32,
    width: f32,
    col_min: &mut usize,
    col_max: &mut usize,
) {
    let xa = xa.clamp(0.0, width);
    let xb = xb.clamp(0.0, width);
    let cover_total = (yb - ya) * dir;
    let (x0, x1) = if xa <= xb { (xa, xb) } else { (xb, xa) };
    let span = x1 - x0;

    if span < 1e-9 {
        deposit_partial(acc, x0.floor(), cover_total, x0, width, col_min, col_max);
        return;
    }

    let cover_per_x = cover_total / span;
    let mut c = x0.floor();
    while c < x1 - 1e-9 {
        let lo = c.max(x0);
        let hi = (c + 1.0).min(x1);
        if hi > lo {
            let cover_sub = cover_per_x * (hi - lo);
            let xmid = 0.5 * (lo + hi);
            deposit_partial(acc, c, cover_sub, xmid, width, col_min, col_max);
        }
        c += 1.0;
    }
}

#[inline]
fn deposit_partial(
    acc: &mut [f32],
    col: f32,
    cover: f32,
    xmid: f32,
    width: f32,
    col_min: &mut usize,
    col_max: &mut usize,
) {
    let c = col.clamp(0.0, width - 1.0) as usize;
    let this_px = cover * ((c as f32 + 1.0) - xmid);
    acc[c] += this_px;
    acc[c + 1] += cover - this_px;
    *col_min = (*col_min).min(c);
    *col_max = (*col_max).max(c);
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    fn coverage_grid(
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        w: usize,
        h: usize,
        rule: FillRule,
    ) -> Vec<u8> {
        let mut grid = vec![0u8; w * h];
        let mut k = RasterKernel::default();
        k.fill(points, subpaths, w, h, rule, |y, x0, x1, cov: &mut [u8]| {
            grid[y * w + x0..y * w + x1 + 1].copy_from_slice(&cov[x0..=x1]);
        });
        grid
    }

    /// Drive the reference per-scanline path directly (independent of the
    /// fast-path window cap) for byte-for-byte comparison.
    fn coverage_grid_ref(
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        w: usize,
        h: usize,
        rule: FillRule,
    ) -> Vec<u8> {
        let mut grid = vec![0u8; w * h];
        let mut k = RasterKernel::default();
        k.run_reference(points, subpaths, w, h, rule, |y, x0, x1, cov: &mut [u8]| {
            grid[y * w + x0..y * w + x1 + 1].copy_from_slice(&cov[x0..=x1]);
        });
        grid
    }

    /// Drive the production AET fallback directly (independent of the window
    /// cap) for byte-for-byte comparison against the naive reference.
    fn coverage_grid_aet(
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        w: usize,
        h: usize,
        rule: FillRule,
    ) -> Vec<u8> {
        let mut grid = vec![0u8; w * h];
        let mut k = RasterKernel::default();
        k.run_aet(points, subpaths, w, h, rule, |y, x0, x1, cov: &mut [u8]| {
            grid[y * w + x0..y * w + x1 + 1].copy_from_slice(&cov[x0..=x1]);
        });
        grid
    }

    /// Flattened device-space geometry: points plus `(start, end)` subpaths.
    type Geometry = (Vec<[f32; 2]>, Vec<(usize, usize)>);

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Geometry {
        (vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]], vec![(0, 4)])
    }

    #[test]
    fn integer_rect_is_exact() {
        let (p, s) = rect(1.0, 1.0, 3.0, 3.0);
        let g = coverage_grid(&p, &s, 4, 4, FillRule::NonZero);
        for y in 0..4 {
            for x in 0..4 {
                let expected = if (1..3).contains(&x) && (1..3).contains(&y) {
                    255
                } else {
                    0
                };
                assert_eq!(g[y * 4 + x], expected, "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn cancellable_fill_stops_inside_one_path_and_resets_worker_scratch() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (points, subpaths) = rect(0.0, 0.0, 128.0, 4096.0);
        let checks = AtomicUsize::new(0);
        let cancel = || checks.fetch_add(1, Ordering::Relaxed) >= 2;
        let mut rows = 0usize;
        let mut kernel = RasterKernel::default();
        let completed = kernel.fill_cancellable(
            &points,
            &subpaths,
            128,
            4096,
            FillRule::NonZero,
            Some(&cancel),
            |_, _, _, _| rows += 1,
        );
        assert!(!completed, "the single long fill must observe cancellation");
        assert!(rows < 4096, "cancellation must stop before page completion");

        // A cancelled deposit pass must not leak signed-area scratch into the
        // next request handled by this worker.
        let mut recovered = vec![0u8; 4];
        let (small_points, small_subpaths) = rect(0.0, 0.0, 2.0, 2.0);
        kernel.fill(
            &small_points,
            &small_subpaths,
            2,
            2,
            FillRule::NonZero,
            |y, x0, x1, cov| {
                recovered[y * 2 + x0..=y * 2 + x1].copy_from_slice(&cov[x0..=x1]);
            },
        );
        assert_eq!(recovered, vec![255; 4]);
    }

    /// A fill that unwinds out of its row callback leaves its deposits in the
    /// kernel's scratch. A worker that catches the panic and keeps the kernel
    /// must still fill the next path exactly as a fresh kernel does, on both
    /// the compact (2D accumulator) and the wide (AET) path.
    #[test]
    fn a_fill_after_an_unwound_fill_matches_a_fresh_kernel() {
        let grid = |kernel: &mut RasterKernel, g: &Geometry, w: usize, h: usize| {
            let mut out = vec![0u8; w * h];
            kernel.fill(&g.0, &g.1, w, h, FillRule::NonZero, |y, x0, x1, cov| {
                out[y * w + x0..=y * w + x1].copy_from_slice(&cov[x0..=x1]);
            });
            out
        };
        // (width, height, the fill that panics, the fill after it)
        let cases: [(usize, usize, Geometry, Geometry); 2] = [
            (
                48,
                48,
                (vec![[1.3, 0.7], [46.2, 3.1], [20.5, 47.4]], vec![(0, 3)]),
                rect(4.25, 4.75, 40.5, 41.0),
            ),
            (
                1193,
                24,
                (vec![[0.4, 0.2], [1192.7, 11.3], [3.1, 23.9]], vec![(0, 3)]),
                rect(2.0, 5.5, 1150.0, 6.0),
            ),
        ];
        for (w, h, first, second) in cases {
            let want = grid(&mut RasterKernel::default(), &second, w, h);
            let mut kernel = RasterKernel::default();
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fill_panicking_at_third_row(&mut kernel, &first, w, h);
            }));
            assert!(unwound.is_err());
            let got = grid(&mut kernel, &second, w, h);
            assert!(
                got == want,
                "{w}x{h}: the fill after an unwound fill differs from a fresh kernel's"
            );
        }
    }

    /// Fill `g` on `kernel` with a row callback that panics on the third row.
    fn fill_panicking_at_third_row(kernel: &mut RasterKernel, g: &Geometry, w: usize, h: usize) {
        let mut rows = 0;
        kernel.fill(&g.0, &g.1, w, h, FillRule::NonZero, |_, _, _, _| {
            rows += 1;
            if rows == 3 {
                panic!("synthetic panic inside a fill");
            }
        });
    }

    #[test]
    fn half_pixel_horizontal_is_exact() {
        let (p, s) = rect(0.0, 0.0, 0.5, 2.0);
        let g = coverage_grid(&p, &s, 2, 2, FillRule::NonZero);
        for y in 0..2 {
            assert!(
                (g[y * 2] as i32 - 128).abs() <= 1,
                "left col row {y} = {}",
                g[y * 2]
            );
            assert_eq!(g[y * 2 + 1], 0);
        }
    }

    #[test]
    fn half_pixel_vertical_is_exact() {
        let (p, s) = rect(0.0, 0.0, 2.0, 0.5);
        let g = coverage_grid(&p, &s, 2, 2, FillRule::NonZero);
        assert!((g[0] as i32 - 128).abs() <= 1, "row0 = {}", g[0]);
        assert_eq!(g[2], 0, "row1 uncovered");
    }

    #[test]
    fn even_odd_hole() {
        let mut p = vec![[0.0, 0.0], [6.0, 0.0], [6.0, 6.0], [0.0, 6.0]];
        p.extend_from_slice(&[[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0]]);
        let s = vec![(0, 4), (4, 8)];
        let g = coverage_grid(&p, &s, 6, 6, FillRule::EvenOdd);
        assert_eq!(g[3 * 6 + 3], 0, "hole center");
        assert_eq!(g[3 * 6 + 1], 255, "ring pixel");
    }

    #[test]
    fn nonzero_overlap_saturates() {
        let mut p = vec![[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]];
        p.extend_from_slice(&[[1.0, 0.0], [4.0, 0.0], [4.0, 3.0], [1.0, 3.0]]);
        let s = vec![(0, 4), (4, 8)];
        let g = coverage_grid(&p, &s, 4, 3, FillRule::NonZero);
        assert_eq!(g[2], 255, "overlap column stays 255");
    }

    #[test]
    fn triangle_area_matches() {
        let p = vec![[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]];
        let s = vec![(0, 3)];
        let g = coverage_grid(&p, &s, 4, 4, FillRule::NonZero);
        let total: f32 = g.iter().map(|&b| b as f32 / 255.0).sum();
        assert!((total - 8.0).abs() < 0.1, "area ~= {total}");
    }

    // Deterministic PRNG for fuzzing edge geometry.
    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (self.next_u32() as f32 / u32::MAX as f32) * (hi - lo)
        }
    }

    fn random_path(rng: &mut Lcg, w: f32, h: f32) -> (Vec<[f32; 2]>, Vec<(usize, usize)>) {
        let mut pts = Vec::new();
        let mut subs = Vec::new();
        let nsub = 1 + (rng.next_u32() % 3) as usize;
        for _ in 0..nsub {
            let start = pts.len();
            let nv = 3 + (rng.next_u32() % 6) as usize;
            for _ in 0..nv {
                pts.push([rng.f(-2.0, w + 2.0), rng.f(-2.0, h + 2.0)]);
            }
            subs.push((start, pts.len()));
        }
        (pts, subs)
    }

    /// The fast path must be byte-for-byte identical to the reference
    /// per-scanline path across a large corpus of random geometry, for both
    /// fill rules. This is the determinism gate: if it holds, page hashes are
    /// unchanged from the pre-rewrite kernel.
    #[test]
    fn fast_path_matches_reference_bit_exact() {
        let mut rng = Lcg(0xC0FFEE_1234_5678);
        for (w, h, rule) in random_sweep_cases() {
            for _ in 0..40 {
                let (p, s) = random_path(&mut rng, w as f32, h as f32);
                let fast = coverage_grid(&p, &s, w, h, rule);
                let refr = coverage_grid_ref(&p, &s, w, h, rule);
                assert_eq!(
                    fast, refr,
                    "fast vs reference mismatch at {w}x{h} rule {rule:?}"
                );
            }
        }
    }

    /// The (width, height, rule) cases of the random-geometry sweeps, in the
    /// order they draw from the generator.
    fn random_sweep_cases() -> Vec<(usize, usize, FillRule)> {
        let mut cases = Vec::new();
        for w in [1usize, 3, 8, 17, 40, 128] {
            for h in [1usize, 3, 8, 17, 40, 96] {
                for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                    cases.push((w, h, rule));
                }
            }
        }
        cases
    }

    /// The AET fallback must be byte-for-byte identical to the naive reference
    /// per-scanline path — the same determinism gate, applied to the path
    /// production actually routes edge-dense/sparse-window fills through.
    #[test]
    fn aet_matches_reference_bit_exact() {
        let mut rng = Lcg(0x5EED_A57_9911_2244);
        for (w, h, rule) in random_sweep_cases() {
            for _ in 0..40 {
                let (p, s) = random_path(&mut rng, w as f32, h as f32);
                let aet = coverage_grid_aet(&p, &s, w, h, rule);
                let refr = coverage_grid_ref(&p, &s, w, h, rule);
                assert_eq!(
                    aet, refr,
                    "aet vs reference mismatch at {w}x{h} rule {rule:?}"
                );
            }
        }
    }

    /// The sparse row conversion (gaps between touched cells written as a
    /// constant run) must be byte-identical to the dense sweep on the wide
    /// rows it exists for: page-sized rectangles, a stroked border ring,
    /// diagonals, and random geometry over a wide device.
    #[test]
    fn aet_sparse_rows_match_dense() {
        let w = 1193usize;
        let h = 24usize;
        let mut cases: Vec<Geometry> = vec![
            rect(0.0, 0.0, w as f32, h as f32),
            rect(0.37, 0.61, 1190.91, 23.4),
            rect(-5.0, -3.0, 1300.0, 40.0),
            rect(3.0, 2.0, 1100.0, 20.0),
            rect(3.5, 2.0, 4.2, 20.0), // sub-pixel wide
            // Stroked-border ring: outer rect plus reversed inner rect.
            (
                vec![
                    [1.3, 1.2],
                    [1191.7, 1.2],
                    [1191.7, 22.8],
                    [1.3, 22.8],
                    [3.3, 3.2],
                    [3.3, 20.8],
                    [1189.7, 20.8],
                    [1189.7, 3.2],
                ],
                vec![(0, 4), (4, 8)],
            ),
            // Two separate rects on one row, then a long diagonal.
            (
                vec![
                    [10.0, 2.5],
                    [300.5, 2.5],
                    [300.5, 21.5],
                    [10.0, 21.5],
                    [700.25, 4.0],
                    [1180.0, 4.0],
                    [1180.0, 19.0],
                    [700.25, 19.0],
                ],
                vec![(0, 4), (4, 8)],
            ),
            (vec![[0.0, 0.0], [1193.0, 24.0], [0.0, 24.0]], vec![(0, 3)]),
        ];
        let mut rng = Lcg(0x5A5A_1234_8765_4321);
        for _ in 0..60 {
            cases.push(random_path(&mut rng, w as f32, h as f32));
        }
        for (p, s) in &cases {
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let aet = coverage_grid_aet(p, s, w, h, rule);
                let refr = coverage_grid_ref(p, s, w, h, rule);
                assert_eq!(aet, refr, "sparse AET vs reference mismatch, rule {rule:?}");
                // The production entry point routes these wide sparse windows
                // through the AET too.
                let prod = coverage_grid(p, s, w, h, rule);
                assert_eq!(prod, refr, "fill vs reference mismatch, rule {rule:?}");
            }
        }
    }

    /// The run-aware hand-over (`fill_runs_cancellable`) must describe exactly
    /// the coverage `fill` produces: cell runs read from the buffer plus
    /// constant runs, every other column zero, runs ordered and disjoint, and
    /// constant runs never written into the buffer. Both consumer contracts
    /// are exercised (`false`: buffer untouched outside cell runs; `true`:
    /// constant runs materialized into the buffer), each over a sequence of
    /// fills on one kernel so a missed reset shows up in the next fill.
    #[test]
    fn fill_runs_match_fill() {
        let w = 1193usize;
        let h = 24usize;
        let mut cases: Vec<Geometry> = vec![
            rect(0.0, 0.0, w as f32, h as f32),
            rect(0.37, 0.61, 1190.91, 23.4),
            rect(-5.0, -3.0, 1300.0, 40.0),
            rect(3.5, 2.0, 4.2, 20.0),
            (
                vec![
                    [1.3, 1.2],
                    [1191.7, 1.2],
                    [1191.7, 22.8],
                    [1.3, 22.8],
                    [3.3, 3.2],
                    [3.3, 20.8],
                    [1189.7, 20.8],
                    [1189.7, 3.2],
                ],
                vec![(0, 4), (4, 8)],
            ),
            // Overlapping rects: a constant run of partial (non-0/255) coverage
            // under even-odd, and of 255 under nonzero.
            (
                vec![
                    [10.0, 2.5],
                    [900.5, 2.5],
                    [900.5, 21.5],
                    [10.0, 21.5],
                    [300.25, 4.0],
                    [1180.0, 4.0],
                    [1180.0, 19.0],
                    [300.25, 19.0],
                ],
                vec![(0, 4), (4, 8)],
            ),
            // A half-covered wide band: constant 128-ish coverage across a row.
            rect(2.0, 5.5, 1150.0, 6.0),
            (vec![[0.0, 0.0], [1193.0, 24.0], [0.0, 24.0]], vec![(0, 3)]),
            // Compact window (fast path): one cell run per row.
            rect(3.25, 2.5, 40.75, 9.5),
            // Row repetition: nested rects activating and retiring inside the
            // band (integral and fractional), and a diagonal that interrupts
            // the vertical-only rows for a while.
            (
                vec![
                    [0.5, 0.0],
                    [1192.5, 0.0],
                    [1192.5, 24.0],
                    [0.5, 24.0],
                    [100.0, 5.0],
                    [600.0, 5.0],
                    [600.0, 12.3],
                    [100.0, 12.3],
                    [700.7, 9.0],
                    [701.2, 9.0],
                    [701.2, 17.0],
                    [700.7, 17.0],
                ],
                vec![(0, 4), (4, 8), (8, 12)],
            ),
            (
                vec![
                    [2.0, 1.0],
                    [1100.0, 1.0],
                    [1100.0, 23.0],
                    [2.0, 23.0],
                    [300.0, 6.0],
                    [340.0, 14.0],
                    [320.0, 14.0],
                ],
                vec![(0, 4), (4, 7)],
            ),
        ];
        let mut rng = Lcg(0x0BAD_C0DE_1357_9BDF);
        for _ in 0..40 {
            cases.push(random_path(&mut rng, w as f32, h as f32));
        }
        for materialize in [false, true] {
            let mut k = RasterKernel::default();
            for (p, s) in &cases {
                for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                    check_runs_match_fill(&mut k, p, s, w, h, rule, materialize);
                }
            }
        }
    }

    /// One case of [`fill_runs_match_fill`] on the shared kernel `k`.
    fn check_runs_match_fill(
        k: &mut RasterKernel,
        p: &[[f32; 2]],
        s: &[(usize, usize)],
        w: usize,
        h: usize,
        rule: FillRule,
        materialize: bool,
    ) {
        let expect = coverage_grid(p, s, w, h, rule);
        let mut grid = vec![0u8; w * h];
        let mut spans = Vec::new();
        k.fill_runs_cancellable(p, s, w, h, rule, None, |y, x0, x1, cov, runs| {
            spans.push((y, x0, x1));
            copy_runs(&mut grid[y * w..(y + 1) * w], cov, runs);
            if materialize {
                materialize_constant_runs(cov, runs);
            }
            materialize
        });
        assert_eq!(
            grid, expect,
            "runs vs fill, rule {rule:?} materialize {materialize}"
        );
        // The row bounds handed over match `fill`'s.
        let mut plain = Vec::new();
        RasterKernel::default().fill(p, s, w, h, rule, |y, x0, x1, _| plain.push((y, x0, x1)));
        assert_eq!(spans, plain, "row spans, rule {rule:?}");
    }

    /// Write a handed-over row's runs into `row`, checking they are ordered
    /// and disjoint and that constant runs were not written into `cov`.
    fn copy_runs(row: &mut [u8], cov: &[u8], runs: &[CovRun]) {
        let mut prev_end = 0u32;
        for r in runs {
            assert!(r.x0 < r.x1 && r.x0 >= prev_end, "runs ordered: {runs:?}");
            prev_end = r.x1;
            match r.fill {
                None => row[r.x0 as usize..r.x1 as usize]
                    .copy_from_slice(&cov[r.x0 as usize..r.x1 as usize]),
                Some(c) => {
                    assert!(
                        cov[r.x0 as usize..r.x1 as usize].iter().all(|&b| b == 0),
                        "constant run written into the buffer"
                    );
                    row[r.x0 as usize..r.x1 as usize].fill(c);
                }
            }
        }
    }

    /// Write the constant runs into `cov`, as a consumer that wants the plain
    /// buffer does.
    fn materialize_constant_runs(cov: &mut [u8], runs: &[CovRun]) {
        for r in runs {
            if let Some(c) = r.fill {
                cov[r.x0 as usize..r.x1 as usize].fill(c);
            }
        }
    }

    /// AET bit-exactness on the boundary geometry the activation/retirement
    /// bookkeeping is most likely to get wrong.
    #[test]
    fn aet_matches_reference_on_edge_cases() {
        let cases: Vec<Geometry> = vec![
            rect(1.0, 2.0, 5.0, 6.0),   // integral y_top/y_bot
            rect(0.5, 2.3, 4.5, 5.7),   // fractional band
            rect(-3.0, -2.0, 4.0, 5.0), // negative y, row_start clamp
            rect(2.0, 0.0, 3.0, 8.0),   // spans the whole band
            (vec![[1.0, 1.5], [7.0, 1.5], [4.0, 6.5]], vec![(0, 3)]), // triangle, shared birth row
        ];
        // Plus many thin edges all activating on the same row (stress the merge).
        let mut many = Vec::new();
        let mut subs = Vec::new();
        for k in 0..500u32 {
            let x = 0.1 + (k as f32) * 0.01;
            let base = many.len();
            many.extend_from_slice(&[[x, 0.2], [x + 0.005, 0.2], [x + 0.005, 7.8], [x, 7.8]]);
            subs.push((base, base + 4));
        }
        let mut all = cases;
        all.push((many, subs));
        for (p, s) in &all {
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let aet = coverage_grid_aet(p, s, 8, 8, rule);
                let refr = coverage_grid_ref(p, s, 8, 8, rule);
                assert_eq!(
                    aet, refr,
                    "aet vs reference edge-case mismatch, rule {rule:?}"
                );
            }
        }
    }

    /// AVX2 coverage conversion must be bit-for-bit identical to the scalar
    /// reference over a wide range of signed-area values and both rules.
    #[test]
    #[allow(
        unsafe_code,
        reason = "bit-compares the AVX2 kernel against the scalar reference; see SAFETY comment"
    )]
    fn avx2_convert_matches_scalar_bit_exact() {
        let mut rng = Lcg(0xA5A5_0F0F_1111_2222);
        let n = 8 * 200 + 5; // exercise the SIMD body and the scalar tail
        let mut running = Vec::with_capacity(n);
        for _ in 0..n {
            // Include out-of-[0,1] and negative values (nonzero winding, even-odd
            // multi-wrap) so clamping/triangle-wave/truncation are all exercised.
            running.push(rng.f(-8.0, 8.0));
        }
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let mut a = vec![0u8; n];
            let mut b = vec![0u8; n];
            convert_coverage_scalar(&running, &mut a, rule);
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 is present (runtime probe above) and
                    // `b.len() == running.len()` by construction.
                    unsafe { convert_coverage_avx2(&running, &mut b, rule) };
                } else {
                    convert_coverage_scalar(&running, &mut b, rule);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            convert_coverage_scalar(&running, &mut b, rule);
            assert_eq!(a, b, "avx2 vs scalar coverage mismatch, rule {rule:?}");
        }
    }
}

#[cfg(test)]
impl RasterKernel {
    /// Test-only: build edges/bounds (as `fill` does) then rasterize via a
    /// scanline fallback — the naive reference (`aet == false`) or the AET
    /// (`aet == true`) — so tests can drive either independent of the window cap.
    #[allow(clippy::too_many_arguments)]
    fn run_fallback(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        row: impl FnMut(usize, usize, usize, &mut [u8]),
        aet: bool,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        if self.cov.len() < width {
            self.cov.resize(width, 0);
        }
        self.edges.clear();
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        for &(start, end) in subpaths {
            let n = end - start;
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let a = points[start + i];
                let b = points[start + (i + 1) % n];
                if a[1] == b[1] {
                    continue;
                }
                let (y_top, y_bot, x_at_top, dir) = if a[1] < b[1] {
                    (a[1], b[1], a[0], 1.0)
                } else {
                    (b[1], a[1], b[0], -1.0)
                };
                let dxdy = (b[0] - a[0]) / (b[1] - a[1]);
                self.edges.push(Edge {
                    y_top,
                    y_bot,
                    x_at_top,
                    dxdy,
                    dir,
                });
                y_min = y_min.min(y_top);
                y_max = y_max.max(y_bot);
            }
        }
        if self.edges.is_empty() {
            return;
        }
        self.last_edges = self.edges.len() as u64;
        let row_start = y_min.floor().max(0.0) as usize;
        let row_end = (y_max.ceil().min(height as f32)) as usize;
        self.last_rows = row_end.saturating_sub(row_start) as u64;
        self.last_covered = 0;
        if row_end <= row_start {
            return;
        }
        if aet {
            let mut row = row;
            let _ = self.fill_scanline_aet(
                width,
                height,
                rule,
                row_start,
                row_end,
                row_start,
                row_end,
                None,
                false,
                |y, x0, x1, cov, _| {
                    row(y, x0, x1, cov);
                    true
                },
            );
        } else {
            self.fill_scanline_ref(width, height, rule, row_start, row_end, row);
        }
    }

    fn run_reference(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        row: impl FnMut(usize, usize, usize, &mut [u8]),
    ) {
        self.run_fallback(points, subpaths, width, height, rule, row, false);
    }

    fn run_aet(
        &mut self,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        row: impl FnMut(usize, usize, usize, &mut [u8]),
    ) {
        self.run_fallback(points, subpaths, width, height, rule, row, true);
    }
}

#[cfg(test)]
mod row_window_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    //! A row-restricted fill must emit exactly the rows an unrestricted fill
    //! emits inside the window, byte for byte, on every kernel route and in
    //! both hand-over modes.

    use super::{CovRun, FillRule, RasterKernel};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
        }
        fn pick(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// One emitted row with every run materialized to bytes.
    type Row = (usize, usize, usize, Vec<u8>);

    fn materialize(first: usize, last: usize, cov: &[u8], runs: &[CovRun]) -> Vec<u8> {
        let mut bytes = vec![0u8; last - first + 1];
        for run in runs {
            // A cell run may extend past the covered span (trailing zeros).
            let (x0, x1) = (
                (run.x0 as usize).max(first),
                (run.x1 as usize).min(last + 1),
            );
            if x0 >= x1 {
                continue;
            }
            match run.fill {
                Some(value) => bytes[x0 - first..x1 - first].fill(value),
                None => bytes[x0 - first..x1 - first].copy_from_slice(&cov[x0..x1]),
            }
        }
        bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn collect(
        kernel: &mut RasterKernel,
        points: &[[f32; 2]],
        subpaths: &[(usize, usize)],
        width: usize,
        height: usize,
        rule: FillRule,
        rows: std::ops::Range<usize>,
        runs_mode: bool,
    ) -> Vec<Row> {
        let mut out: Vec<Row> = Vec::new();
        if runs_mode {
            assert!(kernel.fill_runs_cancellable_in(
                points,
                subpaths,
                width,
                height,
                rule,
                rows,
                None,
                |y, first, last, cov, runs| {
                    out.push((y, first, last, materialize(first, last, cov, runs)));
                    false
                },
            ));
        } else {
            assert!(kernel.fill_cancellable_in(
                points,
                subpaths,
                width,
                height,
                rule,
                rows,
                None,
                |y, first, last, cov| out.push((y, first, last, cov[first..=last].to_vec())),
            ));
        }
        out
    }

    /// Random geometry aimed at each route: `0` a small compact polygon, `1`
    /// a few edges over a huge window (sparse AET), `2` many small polygons
    /// spread over the surface (dense AET rows, like a stroke outline), `3`
    /// axis-aligned frames (vertical-only rows, row repetition), `4` thin
    /// rules and small boxes that stay in the compact window with long
    /// untouched interiors (constant runs), some overlapping.
    fn geometry(rng: &mut Rng, kind: u64, w: f32, h: f32) -> (Vec<[f32; 2]>, Vec<(usize, usize)>) {
        let mut points = Vec::new();
        let mut subpaths = Vec::new();
        let mut polygon = |points: &mut Vec<[f32; 2]>, vertices: &[[f32; 2]]| {
            let start = points.len();
            points.extend_from_slice(vertices);
            subpaths.push((start, points.len()));
        };
        match kind {
            0 => {
                let (cx, cy) = (rng.range(0.0, w), rng.range(0.0, h));
                let n = 3 + rng.pick(6) as usize;
                let vertices: Vec<[f32; 2]> = (0..n)
                    .map(|_| [cx + rng.range(-25.0, 25.0), cy + rng.range(-25.0, 25.0)])
                    .collect();
                polygon(&mut points, &vertices);
            }
            1 => {
                let n = 3 + rng.pick(3) as usize;
                let vertices: Vec<[f32; 2]> = (0..n)
                    .map(|_| [rng.range(-40.0, w + 40.0), rng.range(-40.0, h + 40.0)])
                    .collect();
                polygon(&mut points, &vertices);
            }
            2 => {
                for _ in 0..(60 + rng.pick(200)) {
                    let (cx, cy) = (rng.range(-5.0, w + 5.0), rng.range(-5.0, h + 5.0));
                    let r = rng.range(0.3, 6.0);
                    let vertices: Vec<[f32; 2]> = (0..8)
                        .map(|i| {
                            let t = i as f32 / 8.0 * std::f32::consts::TAU;
                            [cx + r * t.cos(), cy + r * t.sin()]
                        })
                        .collect();
                    polygon(&mut points, &vertices);
                }
            }
            4 => {
                for _ in 0..(1 + rng.pick(3)) {
                    let wide = rng.pick(2) == 0;
                    let (rw, rh) = if wide {
                        (rng.range(20.0, w * 0.95), rng.range(0.2, 9.0))
                    } else {
                        (rng.range(0.2, 9.0), rng.range(20.0, h * 0.95))
                    };
                    let (x0, y0) = (rng.range(-5.0, w - rw), rng.range(-5.0, h - rh));
                    let snap = |v: f32, on: bool| if on { v.round() } else { v };
                    let on = rng.pick(3) == 0;
                    let (x0, y0, x1, y1) = (
                        snap(x0, on),
                        snap(y0, on),
                        snap(x0 + rw, on),
                        snap(y0 + rh, on),
                    );
                    polygon(&mut points, &[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
                    if rng.pick(4) == 0 {
                        // A slanted sliver across the rule: partial coverage
                        // inside an otherwise constant row.
                        polygon(
                            &mut points,
                            &[
                                [x0 + 3.3, y0 - 1.0],
                                [x0 + 9.1, y0 - 1.0],
                                [x0 + 30.7, y1 + 1.0],
                            ],
                        );
                    }
                }
            }
            _ => {
                for _ in 0..(1 + rng.pick(4)) {
                    let (x0, y0) = (rng.range(-10.0, w * 0.6), rng.range(-10.0, h * 0.6));
                    let (x1, y1) = (x0 + rng.range(1.0, w * 0.6), y0 + rng.range(1.0, h * 0.6));
                    // Half the frames are integer-aligned.
                    let snap = |v: f32, on: bool| if on { v.round() } else { v };
                    let on = rng.pick(2) == 0;
                    let (x0, y0, x1, y1) = (snap(x0, on), snap(y0, on), snap(x1, on), snap(y1, on));
                    polygon(&mut points, &[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
                }
            }
        }
        (points, subpaths)
    }

    #[test]
    fn windowed_fill_equals_the_same_rows_of_a_full_fill() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let (width, height) = (700usize, 420usize);
        let mut kernel = RasterKernel::default();
        let mut reference_kernel = RasterKernel::default();
        let mut nonempty = 0;
        for case in 0..500 {
            let kind = case % 5;
            let (points, subpaths) = geometry(&mut rng, kind, width as f32, height as f32);
            let rule = if rng.pick(2) == 0 {
                FillRule::NonZero
            } else {
                FillRule::EvenOdd
            };
            let runs_mode = rng.pick(2) == 0;
            let full = collect(
                &mut reference_kernel,
                &points,
                &subpaths,
                width,
                height,
                rule,
                0..usize::MAX,
                runs_mode,
            );
            // The two hand-over modes describe the same rows.
            let other_mode = collect(
                &mut reference_kernel,
                &points,
                &subpaths,
                width,
                height,
                rule,
                0..usize::MAX,
                !runs_mode,
            );
            assert!(
                full == other_mode,
                "case {case} kind {kind}: runs and bytes disagree"
            );
            // Windows inside, straddling, covering and outside the path's rows.
            let a = rng.pick(height as u64 + 40) as usize;
            let b = a + rng.pick(height as u64 / 2 + 2) as usize;
            for rows in [a..b, 0..a, a..usize::MAX, b..b, 0..usize::MAX] {
                let expected: Vec<Row> = full
                    .iter()
                    .filter(|row| rows.contains(&row.0))
                    .cloned()
                    .collect();
                let got = collect(
                    &mut kernel,
                    &points,
                    &subpaths,
                    width,
                    height,
                    rule,
                    rows.clone(),
                    runs_mode,
                );
                assert!(
                    got == expected,
                    "case {case} kind {kind} rows {rows:?} runs_mode {runs_mode}: {} rows vs {}",
                    got.len(),
                    expected.len()
                );
                if !got.is_empty() && got.len() < full.len() {
                    nonempty += 1;
                }
            }
        }
        assert!(
            nonempty > 400,
            "only {nonempty} windows actually restricted a fill"
        );
    }
}
