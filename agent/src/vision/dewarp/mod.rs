//! The Lege-Dewarp flattener: a photographed, curved book page (or a
//! two-page spread) in, one flat image per page out; a page that is already
//! flat is detected and left untouched.
//!
//! Copied from Lege (`lege-process/dewarp/mod.rs`, a port of the model's
//! standalone tester, whose constants in [`Settings`] were tuned with these
//! exact functions; change them only against the tester). What differs here:
//! the model is loaded from files at run time (never embedded), errors are
//! returned to the caller instead of logged, the survey also reports the
//! model's own `bend` and `spread` scores, photos have no EXIF focal length
//! (a PDF page carries none), and [`Unwarp`] maps a box on the flattened
//! image back onto the photo.

// Index loops over the model's grids are kept as Lege's tested port has
// them, so the two can be compared line by line.
#![allow(
    clippy::needless_range_loop,
    reason = "numeric code kept as in Lege's tested port of the dewarp tester"
)]

pub mod geom;
pub mod imgops;

use std::path::Path;

use anyhow::{Context, Result};
use image::RgbImage;
use lege_gpu::vision::{DewarpNet, DewarpOutput};

use geom::{Grid, P2};
use imgops::RgbRef;

const MARGIN: f64 = 0.05;
const REFINE_LONG_SIDE: f64 = 1100.0;
const GUTTER_PEAK: f64 = 0.15;
// Beyond this median drift a spread's page pass has wandered onto the facing page; the cut grid is kept.
const PAGE_PASS_DRIFT: f64 = 0.06;
// Folded map: pass the photo through. 252 good pages of the test sets peak at 0.003.
const MAX_FOLDED_CELLS: f64 = 0.05;

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub gate_share: f64,
    pub flat_share: f64,
    pub fill_bend: f64,
    pub fill_turn: f64,
    pub refine: usize,
    pub refine_limit: f64,
    pub smooth: Option<(usize, usize)>,
    pub force_pages: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gate_share: 0.004,
            flat_share: 0.03,
            fill_bend: 0.012,
            fill_turn: 2.0,
            refine: 3,
            refine_limit: 0.30,
            smooth: Some((5, 3)),
            force_pages: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub enum PhotoPlan {
    Untouched,
    Pages(Vec<Grid>),
}

/// What the flattener decided about one photo.
#[derive(Clone, Debug)]
pub struct Survey {
    pub plan: PhotoPlan,
    /// The model's score that the page is not flat, 0 to 1, from the whole
    /// photo.
    pub bend: f32,
    /// The model's score that the photo holds two pages, 0 to 1.
    pub spread: f32,
}

struct Prediction {
    rows: usize,
    cols: usize,
    q: Vec<P2>,
    gutter_on_page: Vec<f32>,
    bend: f32,
    spread: f32,
}

type View = [f64; 4];

pub struct Flattener {
    net: DewarpNet,
}

impl std::fmt::Debug for Flattener {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Flattener").finish_non_exhaustive()
    }
}

impl Flattener {
    /// Load both input shapes of the model and compile them on the GPU.
    /// Fails without a hardware GPU adapter: the model has no practical CPU
    /// path.
    pub fn from_paths(portrait: &Path, landscape: &Path) -> Result<Self> {
        Ok(Self {
            net: DewarpNet::from_model_paths(portrait, landscape)?,
        })
    }

    fn predict(&self, photo: RgbRef<'_>, view: View) -> Result<Prediction> {
        let (vw, vh) = (view[2] - view[0], view[3] - view[1]);
        let wide = vw > vh;
        let (height, width) = DewarpNet::input_size(wide);
        let whole = view[0] == 0.0
            && view[1] == 0.0
            && view[2] as usize == photo.width
            && view[3] as usize == photo.height;
        let input = if whole {
            imgops::resize_antialias_chw(photo, height, width)
        } else {
            let crop = photo
                .crop(
                    view[0] as usize,
                    view[1] as usize,
                    view[2] as usize,
                    view[3] as usize,
                )
                .context("the dewarp view does not fit the photo")?;
            imgops::resize_antialias_chw(RgbRef::of(&crop), height, width)
        };
        let DewarpOutput {
            rows,
            cols,
            flow,
            maps,
            scores,
        } = self.net.run(wide, input)?;
        let plane = rows * cols;
        let (pw, ph) = (photo.width as f64, photo.height as f64);
        let mut q = Vec::with_capacity(plane);
        let mut gutter_on_page = Vec::with_capacity(plane);
        for i in 0..rows {
            for j in 0..cols {
                let k = i * cols + j;
                let vx = geom::center_position(j, cols) + flow[k] as f64;
                let vy = geom::center_position(i, rows) + flow[plane + k] as f64;
                q.push([
                    (view[0] + (vx + 1.0) / 2.0 * vw) / pw * 2.0 - 1.0,
                    (view[1] + (vy + 1.0) / 2.0 * vh) / ph * 2.0 - 1.0,
                ]);
                gutter_on_page.push(sample_map(&maps[plane..], rows, cols, vx, vy));
            }
        }
        Ok(Prediction {
            rows,
            cols,
            q,
            gutter_on_page,
            bend: scores[0],
            spread: scores[1],
        })
    }

    /// Decide whether `photo` needs flattening and, if so, the grid of each
    /// page in it. An error means the photo should pass through unchanged.
    pub fn survey(&self, photo: &RgbImage, settings: &Settings) -> Result<Survey> {
        if photo.width() < 16 || photo.height() < 16 {
            return Ok(Survey {
                plan: PhotoPlan::Untouched,
                bend: 0.0,
                spread: 0.0,
            });
        }
        self.scan(RgbRef::of(photo), settings)
    }

    fn scan(&self, photo: RgbRef<'_>, settings: &Settings) -> Result<Survey> {
        let size = (photo.height, photo.width);
        let whole: View = [0.0, 0.0, photo.width as f64, photo.height as f64];
        let first = self.predict(photo, whole)?;
        let (bend, first_spread) = (first.bend, first.spread);
        let grid0 = centred_to_grid(&first);
        let moved = geom::grid_displacement(&grid0, size);
        let diagonal = (photo.width as f64).hypot(photo.height as f64);
        let limit = if first.bend < 0.1 {
            settings.flat_share.max(settings.gate_share)
        } else {
            settings.gate_share
        } * diagonal;
        // Independent of the bend score: a page already filling the frame with small bend is a scan.
        let fills_frame = moved.bend_max_px < settings.fill_bend * diagonal
            && (moved.zoom - 1.0).abs() < 0.08
            && moved.rotation_deg.abs() < settings.fill_turn;
        let untouched = settings.force_pages == 0
            && ((first.bend < 0.5 && moved.p99_px < limit) || fills_frame);
        if untouched {
            return Ok(Survey {
                plan: PhotoPlan::Untouched,
                bend,
                spread: first_spread,
            });
        }

        let view1 = view_of(&grid0, size, MARGIN);
        let second = self.predict(photo, view1)?;
        let grid1 = centred_to_grid(&second);
        let spread = match settings.force_pages {
            1 => false,
            2 => true,
            _ => second.spread >= 0.5,
        };
        let mut grids = if spread {
            self.split_spread(photo, &second, &grid1, size)?
        } else {
            vec![grid1]
        };

        for _ in 0..settings.refine {
            for grid in grids.iter_mut() {
                self.refine(photo, grid, size, settings)?;
            }
        }
        if let Some((across, down)) = settings.smooth
            && (spread || settings.force_pages == 1 || first_spread < 0.5)
        {
            for grid in grids.iter_mut() {
                *grid = smooth_grid(grid, across, down);
            }
        }
        for grid in &grids {
            anyhow::ensure!(grid.is_finite(), "the page grid is not finite");
            geom::plan_output(grid, size, None).context("the page grid has no extent")?;
            let folded = geom::folded_cell_fraction(grid);
            anyhow::ensure!(
                folded <= MAX_FOLDED_CELLS,
                "the page map is folded ({:.1} % of its cells)",
                folded * 100.0
            );
        }
        Ok(Survey {
            plan: PhotoPlan::Pages(grids),
            bend,
            spread: second.spread,
        })
    }

    /// Cut a spread at its gutter and give each page a pass of its own.
    fn split_spread(
        &self,
        photo: RgbRef<'_>,
        second: &Prediction,
        grid1: &Grid,
        size: (usize, usize),
    ) -> Result<Vec<Grid>> {
        let (column, peak) = gutter_column(second);
        let cut = if peak >= GUTTER_PEAK {
            (column + 0.5) / second.cols as f64 * 2.0 - 1.0
        } else {
            0.0
        };
        let mut grids = Vec::with_capacity(2);
        for (low, high) in [(-1.0, cut), (cut, 1.0)] {
            let half = geom::split_grid(grid1, low, high);
            let view = view_of(&half, size, MARGIN);
            let page = self.predict(photo, view)?;
            let refined = centred_to_grid(&page);
            let drift = geom::median_drift(&resample(&half, &refined), &refined, size);
            let keep = drift <= PAGE_PASS_DRIFT && refined.is_finite();
            grids.push(if keep { refined } else { half });
        }
        Ok(grids)
    }

    /// One refinement round: flatten with the current grid, ask the model
    /// what is still bent, and fold its correction into the grid.
    fn refine(
        &self,
        photo: RgbRef<'_>,
        grid: &mut Grid,
        size: (usize, usize),
        settings: &Settings,
    ) -> Result<()> {
        let plan = geom::plan_output(grid, size, None).context("the page grid has no extent")?;
        let scale = (REFINE_LONG_SIDE / plan.height.max(plan.width) as f64).min(1.0);
        let (h, w) = (
            ((plan.height as f64 * scale) as usize).max(16),
            ((plan.width as f64 * scale) as usize).max(16),
        );
        let map = geom::dense_map(grid, h, w);
        let flat = imgops::render(photo, &map, h, w, [255, 255, 255])
            .context("the refinement render does not fit its size")?;
        let again = self.predict(RgbRef::of(&flat), [0.0, 0.0, w as f64, h as f64])?;
        let correction = centred_to_grid(&again);
        let share =
            geom::grid_displacement(&correction, (h, w)).p99_px / (h as f64).hypot(w as f64);
        if !(correction.is_finite() && share < settings.refine_limit) {
            return Ok(());
        }
        let nodes = correction
            .nodes
            .iter()
            .map(|node| sample_grid(grid, node[0], node[1]))
            .collect();
        *grid = Grid {
            rows: correction.rows,
            cols: correction.cols,
            nodes,
        };
        Ok(())
    }
}

/// Render one flattened page of `photo` through its grid, at the size the
/// grid's arc lengths give it.
pub fn render_page(photo: &RgbImage, grid: &Grid) -> Option<RgbImage> {
    let size = (photo.height() as usize, photo.width() as usize);
    let plan = geom::plan_output(grid, size, None)?;
    let map = geom::dense_map(grid, plan.height, plan.width);
    imgops::render(
        RgbRef::of(photo),
        &map,
        plan.height,
        plan.width,
        [255, 255, 255],
    )
}

/// Maps positions on a flattened image back onto the photo it came from.
///
/// The flattened image may hold several pages stacked top to bottom (a
/// spread is flattened into two), each `gap` pixels below the one before.
#[derive(Clone, Debug)]
pub struct Unwarp {
    photo: (usize, usize),
    parts: Vec<UnwarpPart>,
}

#[derive(Clone, Debug)]
struct UnwarpPart {
    grid: Grid,
    top: u32,
    height: u32,
    width: u32,
}

impl Unwarp {
    /// `photo` is the (height, width) of the photo the grids index into.
    pub fn new(photo: (usize, usize)) -> Self {
        Self {
            photo,
            parts: Vec::new(),
        }
    }

    /// Record one flattened page drawn `top` pixels down the stacked image.
    pub fn push(&mut self, grid: Grid, top: u32, width: u32, height: u32) {
        self.parts.push(UnwarpPart {
            grid,
            top,
            height,
            width,
        });
    }

    /// The box on the photo, in pixels, that covers `bbox` (pixels of the
    /// stacked flattened image). Approximate: the box's outline is sampled
    /// at its corners and edge midpoints and the samples' bounds are taken.
    pub fn source_box(&self, bbox: [u32; 4]) -> [u32; 4] {
        let centre_y = (bbox[1] + bbox[3]) / 2;
        let Some(part) = self
            .parts
            .iter()
            .find(|part| centre_y < part.top + part.height)
            .or(self.parts.last())
        else {
            return bbox;
        };
        let (h, w) = (f64::from(part.height), f64::from(part.width));
        let top = f64::from(part.top);
        let (x0, x1) = (f64::from(bbox[0]), f64::from(bbox[2]));
        let (y0, y1) = (f64::from(bbox[1]) - top, f64::from(bbox[3]) - top);
        let (xm, ym) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        let mut low = [f64::INFINITY; 2];
        let mut high = [f64::NEG_INFINITY; 2];
        for (x, y) in [
            (x0, y0),
            (xm, y0),
            (x1, y0),
            (x0, ym),
            (x1, ym),
            (x0, y1),
            (xm, y1),
            (x1, y1),
        ] {
            // Pixel edges of the flattened page in [-1, 1], then the photo
            // position the grid puts there.
            let at = sample_grid(&part.grid, x / w * 2.0 - 1.0, y / h * 2.0 - 1.0);
            let px = (at[0] + 1.0) / 2.0 * self.photo.1 as f64;
            let py = (at[1] + 1.0) / 2.0 * self.photo.0 as f64;
            low = [low[0].min(px), low[1].min(py)];
            high = [high[0].max(px), high[1].max(py)];
        }
        let clamp_x = |v: f64| v.clamp(0.0, self.photo.1 as f64) as u32;
        let clamp_y = |v: f64| v.clamp(0.0, self.photo.0 as f64) as u32;
        [
            clamp_x(low[0].floor()),
            clamp_y(low[1].floor()),
            clamp_x(high[0].ceil()),
            clamp_y(high[1].ceil()),
        ]
    }
}

fn sample_map(map: &[f32], rows: usize, cols: usize, x: f64, y: f64) -> f32 {
    let fx = (x + 1.0) / 2.0 * cols as f64 - 0.5;
    let fy = (y + 1.0) / 2.0 * rows as f64 - 0.5;
    // Negated so NaN is rejected too.
    if !(fx >= -0.5 && fy >= -0.5 && fx <= cols as f64 - 0.5 && fy <= rows as f64 - 0.5) {
        return 0.0;
    }
    let (x0, y0) = (
        fx.floor().clamp(0.0, (cols - 1) as f64),
        fy.floor().clamp(0.0, (rows - 1) as f64),
    );
    let (x1, y1) = (
        (x0 + 1.0).min((cols - 1) as f64),
        (y0 + 1.0).min((rows - 1) as f64),
    );
    let (wx, wy) = (
        (fx - x0).clamp(0.0, 1.0) as f32,
        (fy - y0).clamp(0.0, 1.0) as f32,
    );
    let at = |yy: f64, xx: f64| map[yy as usize * cols + xx as usize];
    (at(y0, x0) * (1.0 - wx) + at(y0, x1) * wx) * (1.0 - wy)
        + (at(y1, x0) * (1.0 - wx) + at(y1, x1) * wx) * wy
}

fn bilinear(a: P2, b: P2, c: P2, d: P2, wx: f64, wy: f64) -> P2 {
    let mut node = [0.0; 2];
    for axis in 0..2 {
        node[axis] = (a[axis] * (1.0 - wx) + b[axis] * wx) * (1.0 - wy)
            + (c[axis] * (1.0 - wx) + d[axis] * wx) * wy;
    }
    node
}

fn centred_to_grid(prediction: &Prediction) -> Grid {
    let (rows, cols) = (prediction.rows, prediction.cols);
    let taps = |node: usize, n: usize| -> (usize, f64) {
        let position = node as f64 - 0.5;
        let left = (position.floor().max(0.0) as usize).min(n - 2);
        (left, position - left as f64)
    };
    let at = |r: usize, c: usize| prediction.q[r * cols + c];
    let mut nodes = Vec::with_capacity((rows + 1) * (cols + 1));
    for i in 0..=rows {
        let (top, wy) = taps(i, rows);
        for j in 0..=cols {
            let (left, wx) = taps(j, cols);
            nodes.push(bilinear(
                at(top, left),
                at(top, left + 1),
                at(top + 1, left),
                at(top + 1, left + 1),
                wx,
                wy,
            ));
        }
    }
    Grid {
        rows: rows + 1,
        cols: cols + 1,
        nodes,
    }
}

/// Fit a smooth polynomial surface through a page grid, by iteratively
/// reweighted least squares on a Chebyshev basis.
fn smooth_grid(grid: &Grid, across: usize, down: usize) -> Grid {
    let (rows, cols) = (grid.rows, grid.cols);
    let (nx, ny) = (across + 1, down + 1);
    let n = nx * ny;
    let basis = |t: f64, count: usize| -> Vec<f64> {
        let mut values = vec![1.0; count];
        if count > 1 {
            values[1] = t;
        }
        for k in 2..count {
            values[k] = 2.0 * t * values[k - 1] - values[k - 2];
        }
        values
    };
    let bx: Vec<Vec<f64>> = (0..cols)
        .map(|j| basis(j as f64 / (cols - 1) as f64 * 2.0 - 1.0, nx))
        .collect();
    let by: Vec<Vec<f64>> = (0..rows)
        .map(|i| basis(i as f64 / (rows - 1) as f64 * 2.0 - 1.0, ny))
        .collect();
    let row_of = |i: usize, j: usize| -> Vec<f64> {
        let mut row = Vec::with_capacity(n);
        for a in 0..ny {
            for b in 0..nx {
                row.push(by[i][a] * bx[j][b]);
            }
        }
        row
    };
    let mut weights = vec![1.0f64; rows * cols];
    let mut fitted = grid.nodes.clone();
    for _ in 0..3 {
        let mut normal = vec![0.0f64; n * n];
        let mut right = vec![[0.0f64; 2]; n];
        for i in 0..rows {
            for j in 0..cols {
                let (w, row, node) = (weights[i * cols + j], row_of(i, j), grid.at(i, j));
                add_normal_row(&mut normal, &mut right, w, &row, node);
            }
        }
        let Some(solution) = solve_normal_equations(&mut normal, &mut right) else {
            return grid.clone();
        };
        let mut residuals = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                let node = evaluate_basis(&row_of(i, j), &solution);
                let actual = grid.at(i, j);
                residuals.push((node[0] - actual[0]).hypot(node[1] - actual[1]));
                fitted[i * cols + j] = node;
            }
        }
        let mut sorted = residuals.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let scale = (1.5 * sorted[sorted.len() / 2]).max(1e-6);
        for (weight, residual) in weights.iter_mut().zip(&residuals) {
            *weight = if *residual <= scale {
                1.0
            } else {
                scale / residual
            };
        }
    }
    Grid {
        rows,
        cols,
        nodes: fitted,
    }
}

fn add_normal_row(normal: &mut [f64], right: &mut [[f64; 2]], w: f64, row: &[f64], node: P2) {
    let n = row.len();
    for a in 0..n {
        for b in 0..n {
            normal[a * n + b] += w * row[a] * row[b];
        }
        right[a][0] += w * row[a] * node[0];
        right[a][1] += w * row[a] * node[1];
    }
}

/// Gaussian elimination with partial pivoting on the normal equations.
fn solve_normal_equations(normal: &mut [f64], right: &mut [[f64; 2]]) -> Option<Vec<[f64; 2]>> {
    let n = right.len();
    for k in 0..n {
        let pivot =
            (k..n).max_by(|&a, &b| normal[a * n + k].abs().total_cmp(&normal[b * n + k].abs()))?;
        if normal[pivot * n + k].abs() < 1e-12 {
            return None;
        }
        if pivot != k {
            for c in 0..n {
                normal.swap(k * n + c, pivot * n + c);
            }
            right.swap(k, pivot);
        }
        for r in k + 1..n {
            let factor = normal[r * n + k] / normal[k * n + k];
            if factor == 0.0 {
                continue;
            }
            for c in k..n {
                normal[r * n + c] -= factor * normal[k * n + c];
            }
            right[r][0] -= factor * right[k][0];
            right[r][1] -= factor * right[k][1];
        }
    }
    let mut solution = vec![[0.0f64; 2]; n];
    for k in (0..n).rev() {
        for axis in 0..2 {
            let mut value = right[k][axis];
            for c in k + 1..n {
                value -= normal[k * n + c] * solution[c][axis];
            }
            solution[k][axis] = value / normal[k * n + k];
        }
    }
    Some(solution)
}

fn evaluate_basis(row: &[f64], solution: &[[f64; 2]]) -> P2 {
    let mut node = [0.0; 2];
    for a in 0..row.len() {
        node[0] += row[a] * solution[a][0];
        node[1] += row[a] * solution[a][1];
    }
    node
}

fn sample_grid(grid: &Grid, x: f64, y: f64) -> P2 {
    let fx = (x + 1.0) / 2.0 * (grid.cols - 1) as f64;
    let fy = (y + 1.0) / 2.0 * (grid.rows - 1) as f64;
    let left = (fx.floor().max(0.0) as usize).min(grid.cols - 2);
    let top = (fy.floor().max(0.0) as usize).min(grid.rows - 2);
    bilinear(
        grid.at(top, left),
        grid.at(top, left + 1),
        grid.at(top + 1, left),
        grid.at(top + 1, left + 1),
        fx - left as f64,
        fy - top as f64,
    )
}

fn resample(grid: &Grid, like: &Grid) -> Grid {
    if grid.rows == like.rows && grid.cols == like.cols {
        return grid.clone();
    }
    let mut nodes = Vec::with_capacity(like.rows * like.cols);
    for i in 0..like.rows {
        let fy = i as f64 * (grid.rows - 1) as f64 / (like.rows - 1) as f64;
        let top = (fy.floor() as usize).min(grid.rows - 2);
        let wy = fy - top as f64;
        for j in 0..like.cols {
            let fx = j as f64 * (grid.cols - 1) as f64 / (like.cols - 1) as f64;
            let left = (fx.floor() as usize).min(grid.cols - 2);
            nodes.push(bilinear(
                grid.at(top, left),
                grid.at(top, left + 1),
                grid.at(top + 1, left),
                grid.at(top + 1, left + 1),
                fx - left as f64,
                wy,
            ));
        }
    }
    Grid {
        rows: like.rows,
        cols: like.cols,
        nodes,
    }
}

fn view_of(grid: &Grid, size: (usize, usize), margin: f64) -> View {
    let (low, high) = geom::bounds_of(&geom::outline_points(grid, size));
    let (w, h) = (high[0] - low[0], high[1] - low[1]);
    let left = (low[0] - margin * w)
        .floor()
        .clamp(0.0, size.1 as f64 - 2.0);
    let top = (low[1] - margin * h)
        .floor()
        .clamp(0.0, size.0 as f64 - 2.0);
    let right = (high[0] + margin * w)
        .ceil()
        .clamp(left + 2.0, size.1 as f64);
    let bottom = (high[1] + margin * h)
        .ceil()
        .clamp(top + 2.0, size.0 as f64);
    [left, top, right, bottom]
}

fn gutter_column(prediction: &Prediction) -> (f64, f64) {
    let (rows, cols) = (prediction.rows, prediction.cols);
    let mut profile = vec![0f64; cols];
    for i in 0..rows {
        for j in 0..cols {
            profile[j] += prediction.gutter_on_page[i * cols + j] as f64 / rows as f64;
        }
    }
    let (low, high) = ((0.3 * cols as f64) as usize, (0.7 * cols as f64) as usize);
    let mut best = low;
    for j in low..high {
        if profile[j] > profile[best] {
            best = j;
        }
    }
    let (a, b, c) = (
        profile[best.saturating_sub(1)],
        profile[best],
        profile[(best + 1).min(cols - 1)],
    );
    let offset = if (a - 2.0 * b + c).abs() > 1e-9 {
        0.5 * (a - c) / (a - 2.0 * b + c)
    } else {
        0.0
    };
    (best as f64 + offset.clamp(-0.5, 0.5), profile[best])
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::unwrap_used)]

    use super::*;

    fn identity_prediction(rows: usize, cols: usize) -> Prediction {
        let mut q = Vec::new();
        for i in 0..rows {
            for j in 0..cols {
                q.push([
                    geom::center_position(j, cols),
                    geom::center_position(i, rows),
                ]);
            }
        }
        Prediction {
            rows,
            cols,
            q,
            gutter_on_page: vec![0.0; rows * cols],
            bend: 0.0,
            spread: 0.0,
        }
    }

    #[test]
    fn a_zero_correction_is_the_identity_grid() {
        let grid = centred_to_grid(&identity_prediction(72, 48));
        assert_eq!((grid.rows, grid.cols), (73, 49));
        for (node, corner) in [
            (grid.at(0, 0), [-1.0, -1.0]),
            (grid.at(0, 48), [1.0, -1.0]),
            (grid.at(72, 0), [-1.0, 1.0]),
            (grid.at(72, 48), [1.0, 1.0]),
        ] {
            assert!((node[0] - corner[0]).abs() < 1e-9 && (node[1] - corner[1]).abs() < 1e-9);
        }
        let moved = geom::grid_displacement(&grid, (3200, 2000));
        assert!(moved.p99_px < 1e-6 && moved.bend_max_px < 1e-6);
        assert!((moved.zoom - 1.0).abs() < 1e-9 && moved.rotation_deg.abs() < 1e-9);
        let plan = geom::plan_output(&grid, (3200, 2000), None).unwrap();
        assert_eq!((plan.height, plan.width), (3200, 2000));
        assert_eq!(geom::folded_cell_fraction(&grid), 0.0);
    }

    #[test]
    fn the_identity_grid_renders_the_photo_unchanged() {
        let photo = RgbImage::from_fn(60, 96, |x, y| {
            image::Rgb([(x * 3) as u8, (y * 2) as u8, ((x + y) % 256) as u8])
        });
        let grid = centred_to_grid(&identity_prediction(12, 8));
        let page = render_page(&photo, &grid).unwrap();
        assert_eq!(page.dimensions(), photo.dimensions());
        assert_eq!(page.as_raw(), photo.as_raw());
    }

    #[test]
    fn a_spread_splits_at_the_cut_and_smoothing_keeps_a_smooth_grid() {
        let grid = centred_to_grid(&identity_prediction(48, 72));
        let (left, right) = (
            geom::split_grid(&grid, -1.0, 0.0),
            geom::split_grid(&grid, 0.0, 1.0),
        );
        assert!((left.at(10, left.cols - 1)[0] - 0.0).abs() < 1e-9);
        assert!((right.at(10, 0)[0] - 0.0).abs() < 1e-9);
        assert!((right.at(10, right.cols - 1)[0] - 1.0).abs() < 1e-9);
        let smoothed = smooth_grid(&left, 5, 3);
        let (mean, worst) = geom::node_distance_px(&left, &smoothed, (2000, 3000));
        assert!(mean < 1e-6 && worst < 1e-5, "{mean} {worst}");
    }

    #[test]
    fn unwarp_maps_a_box_back_through_the_identity_and_a_split() {
        let photo = (1000, 800);
        let grid = centred_to_grid(&identity_prediction(12, 8));
        let mut unwarp = Unwarp::new(photo);
        unwarp.push(grid.clone(), 0, 800, 1000);
        assert_eq!(
            unwarp.source_box([100, 200, 300, 260]),
            [100, 200, 300, 260]
        );

        // A spread flattened into a left page on top of a right page, 40 px
        // apart: a box on the lower page lands on the photo's right half.
        let mut spread = Unwarp::new(photo);
        spread.push(geom::split_grid(&grid, -1.0, 0.0), 0, 400, 1000);
        spread.push(geom::split_grid(&grid, 0.0, 1.0), 1040, 400, 1000);
        let [x0, y0, x1, y1] = spread.source_box([0, 1040, 400, 1140]);
        assert_eq!((x0, y0, x1, y1), (400, 0, 800, 100));
    }
}
