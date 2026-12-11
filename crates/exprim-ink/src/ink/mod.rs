use exprim_color::cie::{IccD50, Lab, metrics::delta_e_2000};

mod artifact;
mod devicelink;

pub use artifact::InkArtifactError;
pub use devicelink::{DeviceLinkFormat, DeviceLinkOptions};

const MAX_CHANNEL: u32 = 65_535;
const MIN_LIMIT: u32 = 65_535;
const MAX_LIMIT: u32 = 262_140;
const LOCAL_STEPS: [u16; 5] = [16_384, 4_096, 1_024, 256, 64];
const SMOOTH_STEPS: [u16; 4] = [4_096, 1_024, 256, 64];
const MAX_GCR_STEP_REPEATS: usize = 4;
const FILL_ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InkError {
    InvalidLimit,
    InvalidLevels,
    InvalidOptions,
    Readback,
}

impl core::fmt::Display for InkError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidLimit => f.write_str("ink limit outside 65535..=262140"),
            Self::InvalidLevels => f.write_str("ink table levels outside 2..=17"),
            Self::InvalidOptions => f.write_str("invalid ink table build or export options"),
            Self::Readback => f.write_str("ink readback failed"),
        }
    }
}

impl std::error::Error for InkError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkLimit(u32);

impl InkLimit {
    pub fn new(total_u16: u32) -> Result<Self, InkError> {
        if (MIN_LIMIT..=MAX_LIMIT).contains(&total_u16) {
            Ok(Self(total_u16))
        } else {
            Err(InkError::InvalidLimit)
        }
    }

    pub fn total_u16(self) -> u32 {
        self.0
    }

    pub(crate) fn total(self) -> u32 {
        self.0
    }
}

/// Configuration for deterministic 4D Laplacian neighbor smoothness regularization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothnessConfig {
    /// Weight lambda >= 0.0 on mean squared normalized channel difference to 4D face neighbors.
    /// `0.0` disables regularization (reproducing the exact unregularized baseline).
    pub weight: f32,
    /// Number of deterministic Gauss-Seidel relaxation sweeps (`0..=8`; default 2 when weight > 0).
    pub passes: u8,
}

impl Default for SmoothnessConfig {
    fn default() -> Self {
        Self {
            weight: 0.0,
            passes: 0,
        }
    }
}

impl SmoothnessConfig {
    /// Maximum supported Gauss-Seidel relaxation sweep count.
    pub const MAX_PASSES: u8 = 8;

    /// Construct a validated smoothness configuration.
    pub fn new(weight: f32, passes: u8) -> Result<Self, InkError> {
        let cfg = Self { weight, passes };
        cfg.validate()?;
        Ok(cfg.normalized())
    }

    /// Recommended smoothness preset (`weight = 16.0`, `passes = 3`).
    pub fn recommended() -> Self {
        Self {
            weight: 16.0,
            passes: 3,
        }
    }

    pub(crate) fn validate(self) -> Result<(), InkError> {
        if !self.weight.is_finite() || self.weight < 0.0 || self.passes > Self::MAX_PASSES {
            return Err(InkError::InvalidOptions);
        }
        Ok(())
    }

    pub(crate) fn normalized(self) -> Self {
        Self {
            weight: if self.weight == 0.0 { 0.0 } else { self.weight },
            passes: self.passes,
        }
    }

    pub(crate) fn is_active(self) -> bool {
        self.weight > 0.0 && self.passes > 0
    }

    pub(crate) fn is_default_zero(self) -> bool {
        self.weight == 0.0 && self.passes == 0
    }
}

/// Black-channel handling policy for TAC-violating inputs.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum BlackPolicy {
    /// Strict v1 policy: output K == input K for every node and every evaluated sample.
    #[default]
    FixedK,
    /// Preserves pure-K black (`C == M == Y == 0` -> exact identity) and all feasible
    /// recipes (`total <= cap` -> exact identity), while allowing K substitution on
    /// TAC-violating mixed-ink inputs to dramatically reduce colorimetric error.
    PureKAnchorGcr {
        /// Maximum permitted output K channel code (must be in `1..=65_535`, typically `65_535`
        /// or press K_max such as 95% = `62_258`).
        max_k: u16,
        /// When true (recommended default), output K is never reduced below source K.
        monotonic_k: bool,
        /// Optional preference weight in `[0.0, 1.0]` favoring higher K substitution among
        /// near-metameric candidates (`0.0` = pure minimum ΔE00, `> 0.0` = stronger GCR).
        gcr_strength: f32,
    },
}

impl BlackPolicy {
    /// Recommended pure-K-anchor-preserving GCR default (`max_k = 65_535`, `monotonic_k = true`,
    /// `gcr_strength = 0.0`).
    pub fn pure_k_gcr_default() -> Self {
        Self::PureKAnchorGcr {
            max_k: 65_535,
            monotonic_k: true,
            gcr_strength: 0.0,
        }
    }

    pub(crate) fn validate(self) -> Result<(), InkError> {
        match self {
            Self::FixedK => Ok(()),
            Self::PureKAnchorGcr {
                max_k,
                gcr_strength,
                ..
            } => {
                if max_k == 0 || !gcr_strength.is_finite() || !(0.0..=1.0).contains(&gcr_strength) {
                    return Err(InkError::InvalidOptions);
                }
                Ok(())
            }
        }
    }

    pub(crate) fn normalized(self) -> Self {
        match self {
            Self::FixedK => Self::FixedK,
            Self::PureKAnchorGcr {
                max_k,
                monotonic_k,
                gcr_strength,
            } => Self::PureKAnchorGcr {
                max_k,
                monotonic_k,
                gcr_strength: if gcr_strength == 0.0 {
                    0.0
                } else {
                    gcr_strength
                },
            },
        }
    }

    pub(crate) fn k_bounds_for_source(self, source_k: u16) -> (u16, u16) {
        match self {
            Self::FixedK => (source_k, source_k),
            Self::PureKAnchorGcr {
                max_k, monotonic_k, ..
            } => {
                if monotonic_k {
                    (source_k, max_k.max(source_k))
                } else {
                    (0, max_k)
                }
            }
        }
    }

    pub(crate) fn gcr_strength(self) -> f32 {
        match self {
            Self::FixedK => 0.0,
            Self::PureKAnchorGcr { gcr_strength, .. } => gcr_strength,
        }
    }
}

/// Build-time policy and smoothness regularization options for [`InkTable::build_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct InkBuildOptions {
    pub policy: BlackPolicy,
    pub smoothness: SmoothnessConfig,
}

impl InkBuildOptions {
    pub(crate) fn validate(self) -> Result<(), InkError> {
        self.policy.validate()?;
        self.smoothness.validate()?;
        Ok(())
    }

    pub(crate) fn normalized(self) -> Self {
        Self {
            policy: self.policy.normalized(),
            smoothness: self.smoothness.normalized(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct InkTable {
    levels: u8,
    limit: InkLimit,
    policy: BlackPolicy,
    smoothness: SmoothnessConfig,
    nodes: Vec<[u16; 4]>,
}

impl InkTable {
    pub fn build(
        limit: InkLimit,
        levels: u8,
        readback: impl FnMut([u16; 4]) -> Result<Lab<IccD50>, InkError>,
    ) -> Result<Self, InkError> {
        Self::build_with_options(limit, levels, InkBuildOptions::default(), readback)
    }

    pub fn build_with_options(
        limit: InkLimit,
        levels: u8,
        options: InkBuildOptions,
        mut readback: impl FnMut([u16; 4]) -> Result<Lab<IccD50>, InkError>,
    ) -> Result<Self, InkError> {
        if !(2..=17).contains(&levels) {
            return Err(InkError::InvalidLevels);
        }
        options.validate()?;
        let options = options.normalized();
        let span = usize::from(levels);
        let count = span.pow(4);
        let cap = limit.total();
        let mut nodes = Vec::with_capacity(count);
        let mut targets: Vec<Option<Lab<IccD50>>> = if options.smoothness.is_active() {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };

        for idx in 0..count {
            let (c, m, y, k) = coords_for_index(idx, span);
            let source = [
                axis_value(c, levels),
                axis_value(m, levels),
                axis_value(y, levels),
                axis_value(k, levels),
            ];
            if is_pure_k(source) || total(source) <= cap {
                nodes.push(source);
                if options.smoothness.is_active() {
                    targets.push(None);
                }
            } else {
                let (node, target) = match options.policy {
                    BlackPolicy::FixedK => optimize_node_fixed_k(source, cap, &mut readback)?,
                    BlackPolicy::PureKAnchorGcr { .. } => {
                        optimize_node_gcr(source, cap, options.policy, &mut readback)?
                    }
                };
                nodes.push(node);
                if options.smoothness.is_active() {
                    targets.push(Some(target));
                }
            }
        }

        if options.smoothness.is_active() {
            relax_laplacian(
                &mut nodes,
                &targets,
                levels,
                cap,
                options.policy,
                options.smoothness,
                &mut readback,
            )?;
        }

        Ok(Self {
            levels,
            limit,
            policy: options.policy,
            smoothness: options.smoothness,
            nodes,
        })
    }

    pub fn policy(&self) -> BlackPolicy {
        self.policy
    }

    pub fn levels(&self) -> u8 {
        self.levels
    }

    pub fn limit(&self) -> InkLimit {
        self.limit
    }

    pub fn smoothness(&self) -> SmoothnessConfig {
        self.smoothness
    }

    /// Raw 4D lattice nodes in C-M-Y-K traversal order (K varying fastest).
    pub fn nodes(&self) -> &[[u16; 4]] {
        &self.nodes
    }

    /// Maximum single-channel jump across all face-adjacent 4D lattice edges.
    pub fn max_neighbor_jump(&self) -> u16 {
        let span = usize::from(self.levels);
        let mut worst = 0_u16;
        for (idx, &a) in self.nodes.iter().enumerate() {
            let (c, m, y, k) = coords_for_index(idx, span);
            let forward = [
                (c + 1 < span).then(|| self.index(c + 1, m, y, k)),
                (m + 1 < span).then(|| self.index(c, m + 1, y, k)),
                (y + 1 < span).then(|| self.index(c, m, y + 1, k)),
                (k + 1 < span).then(|| self.index(c, m, y, k + 1)),
            ];
            for neighbor in forward.into_iter().flatten() {
                let b = self.nodes[neighbor];
                for ch in 0..4 {
                    worst = worst.max(a[ch].abs_diff(b[ch]));
                }
            }
        }
        worst
    }

    pub fn evaluate(&self, cmyk: [u16; 4]) -> [u16; 4] {
        let cap = self.limit.total();
        let source_total = total(cmyk);
        if is_pure_k(cmyk) || source_total <= cap {
            return cmyk;
        }
        const RAMP: u64 = 2048;
        let excess = u64::from(source_total - cap);
        match self.policy {
            BlackPolicy::FixedK => {
                let optimized = project_cap(self.interpolate_cmy(cmyk), cap);
                if excess >= RAMP {
                    return optimized;
                }
                let projected = project_cap(cmyk, cap);
                let mut blended = cmyk;
                for ((channel, &base), &target) in blended[..3]
                    .iter_mut()
                    .zip(&projected[..3])
                    .zip(&optimized[..3])
                {
                    let value =
                        (u64::from(base) * (RAMP - excess) + u64::from(target) * excess + RAMP / 2)
                            / RAMP;
                    *channel = value as u16;
                }
                project_cap(blended, cap)
            }
            BlackPolicy::PureKAnchorGcr { .. } => {
                let (k_min, k_max) = self.policy.k_bounds_for_source(cmyk[3]);
                let mut interpolated = self.interpolate_4d(cmyk);
                interpolated[3] = interpolated[3].clamp(k_min, k_max);
                let optimized = project_cap(interpolated, cap);
                if excess >= RAMP {
                    return optimized;
                }
                let projected = project_cap(cmyk, cap);
                let mut blended = [0_u16; 4];
                for ((channel, &base), &target) in
                    blended.iter_mut().zip(&projected).zip(&optimized)
                {
                    let value =
                        (u64::from(base) * (RAMP - excess) + u64::from(target) * excess + RAMP / 2)
                            / RAMP;
                    *channel = value as u16;
                }
                project_cap(blended, cap)
            }
        }
    }

    fn interpolate_cmy(&self, cmyk: [u16; 4]) -> [u16; 4] {
        let levels = usize::from(self.levels);
        let axes = [
            AxisSample::new(cmyk[0], levels),
            AxisSample::new(cmyk[1], levels),
            AxisSample::new(cmyk[2], levels),
            AxisSample::new(cmyk[3], levels),
        ];
        let mut sum = [0_u128; 3];
        let mut weight_sum = 0_u128;
        for corner in 0..16usize {
            let c = (corner >> 3) & 1;
            let m = (corner >> 2) & 1;
            let y = (corner >> 1) & 1;
            let k = corner & 1;
            let weight = u128::from(axes[0].weight(c))
                * u128::from(axes[1].weight(m))
                * u128::from(axes[2].weight(y))
                * u128::from(axes[3].weight(k));
            let index = self.index(
                axes[0].index(c),
                axes[1].index(m),
                axes[2].index(y),
                axes[3].index(k),
            );
            for (accumulated, &node) in sum.iter_mut().zip(&self.nodes[index][..3]) {
                *accumulated += weight * u128::from(node);
            }
            weight_sum += weight;
        }
        [
            round_channel(sum[0], weight_sum),
            round_channel(sum[1], weight_sum),
            round_channel(sum[2], weight_sum),
            cmyk[3],
        ]
    }

    fn interpolate_4d(&self, cmyk: [u16; 4]) -> [u16; 4] {
        let levels = usize::from(self.levels);
        let axes = [
            AxisSample::new(cmyk[0], levels),
            AxisSample::new(cmyk[1], levels),
            AxisSample::new(cmyk[2], levels),
            AxisSample::new(cmyk[3], levels),
        ];
        let mut sum = [0_u128; 4];
        let mut weight_sum = 0_u128;
        for corner in 0..16usize {
            let c = (corner >> 3) & 1;
            let m = (corner >> 2) & 1;
            let y = (corner >> 1) & 1;
            let k = corner & 1;
            let weight = u128::from(axes[0].weight(c))
                * u128::from(axes[1].weight(m))
                * u128::from(axes[2].weight(y))
                * u128::from(axes[3].weight(k));
            let index = self.index(
                axes[0].index(c),
                axes[1].index(m),
                axes[2].index(y),
                axes[3].index(k),
            );
            for (accumulated, &node) in sum.iter_mut().zip(&self.nodes[index]) {
                *accumulated += weight * u128::from(node);
            }
            weight_sum += weight;
        }
        [
            round_channel(sum[0], weight_sum),
            round_channel(sum[1], weight_sum),
            round_channel(sum[2], weight_sum),
            round_channel(sum[3], weight_sum),
        ]
    }

    fn index(&self, c: usize, m: usize, y: usize, k: usize) -> usize {
        lattice_index(usize::from(self.levels), c, m, y, k)
    }
}

fn lattice_index(span: usize, c: usize, m: usize, y: usize, k: usize) -> usize {
    ((c * span + m) * span + y) * span + k
}

fn coords_for_index(index: usize, span: usize) -> (usize, usize, usize, usize) {
    let k = index % span;
    let rest = index / span;
    let y = rest % span;
    let rest = rest / span;
    let m = rest % span;
    let c = rest / span;
    (c, m, y, k)
}

#[derive(Debug, Clone, Copy)]
struct AxisSample {
    low: usize,
    high: usize,
    weights: [u64; 2],
}

impl AxisSample {
    fn new(value: u16, levels: usize) -> Self {
        let span = levels - 1;
        let position = u32::from(value) * span as u32;
        let low = (position / MAX_CHANNEL) as usize;
        let remainder = position % MAX_CHANNEL;
        let high = (low + 1).min(span);
        Self {
            low,
            high,
            weights: [u64::from(MAX_CHANNEL - remainder), u64::from(remainder)],
        }
    }

    fn index(self, side: usize) -> usize {
        if side == 0 { self.low } else { self.high }
    }

    fn weight(self, side: usize) -> u64 {
        self.weights[side]
    }
}

#[derive(Debug, Clone, Copy)]
struct Scored {
    cmyk: [u16; 4],
    objective: f64,
}

impl Scored {
    fn is_better_than(self, other: Self) -> bool {
        self.objective
            .total_cmp(&other.objective)
            .then_with(|| self.cmyk.cmp(&other.cmyk))
            .is_lt()
    }
}

fn optimize_node_fixed_k(
    source: [u16; 4],
    cap: u32,
    readback: &mut impl FnMut([u16; 4]) -> Result<Lab<IccD50>, InkError>,
) -> Result<([u16; 4], Lab<IccD50>), InkError> {
    let target = read_lab(source, readback)?;
    let k = source[3];
    let remaining = cap - u32::from(k);
    let seed = project_cap(source, cap);
    let mut best = score_candidate(seed, target, &[], 0.0, 0.0, readback)?;
    for vertex in simplex_vertices(remaining) {
        let candidate = [vertex[0], vertex[1], vertex[2], k];
        consider(
            &mut best,
            score_candidate(candidate, target, &[], 0.0, 0.0, readback)?,
        );
    }
    for step in LOCAL_STEPS {
        let base = best.cmyk;
        for candidate in local_moves(base, step, cap) {
            consider(
                &mut best,
                score_candidate(candidate, target, &[], 0.0, 0.0, readback)?,
            );
        }
    }
    Ok((best.cmyk, target))
}

fn optimize_node_gcr(
    source: [u16; 4],
    cap: u32,
    policy: BlackPolicy,
    readback: &mut impl FnMut([u16; 4]) -> Result<Lab<IccD50>, InkError>,
) -> Result<([u16; 4], Lab<IccD50>), InkError> {
    let target = read_lab(source, readback)?;
    let (k_min, k_max) = policy.k_bounds_for_source(source[3]);
    let gcr_strength = policy.gcr_strength();

    let mut seeds = Vec::with_capacity(28);
    let k_src = source[3].clamp(k_min, k_max);
    seeds.push(project_cap([source[0], source[1], source[2], k_src], cap));

    let u = source[0].min(source[1]).min(source[2]);
    for frac in 1_u32..=4 {
        let d = ((u32::from(u) * frac) / 4) as u16;
        let c = source[0] - d;
        let m = source[1] - d;
        let y = source[2] - d;
        let k_full =
            (u32::from(source[3]) + u32::from(d)).clamp(u32::from(k_min), u32::from(k_max)) as u16;
        seeds.push(project_cap([c, m, y, k_full], cap));
        let k_scaled = (u32::from(source[3]) + (u32::from(d) * 3) / 4)
            .clamp(u32::from(k_min), u32::from(k_max)) as u16;
        seeds.push(project_cap([c, m, y, k_scaled], cap));
    }

    let k_mid = ((u32::from(k_min) + u32::from(k_max)) / 2) as u16;
    seeds.push(project_cap([source[0], source[1], source[2], k_mid], cap));
    seeds.push(project_cap([source[0], source[1], source[2], k_max], cap));

    for k_level in [k_src, k_max] {
        let remaining = cap - u32::from(k_level);
        for vertex in simplex_vertices(remaining) {
            seeds.push([vertex[0], vertex[1], vertex[2], k_level]);
        }
    }

    seeds.sort_unstable();
    seeds.dedup();

    let mut iter = seeds.into_iter();
    let first = iter
        .next()
        .unwrap_or_else(|| project_cap([source[0], source[1], source[2], k_src], cap));
    let mut best = score_candidate(first, target, &[], 0.0, gcr_strength, readback)?;
    for candidate in iter {
        consider(
            &mut best,
            score_candidate(candidate, target, &[], 0.0, gcr_strength, readback)?,
        );
    }

    for step in LOCAL_STEPS {
        for _ in 0..MAX_GCR_STEP_REPEATS {
            let base = best.cmyk;
            for candidate in local_moves_4d(base, step, cap, k_min, k_max) {
                consider(
                    &mut best,
                    score_candidate(candidate, target, &[], 0.0, gcr_strength, readback)?,
                );
            }
            if best.cmyk == base {
                break;
            }
        }
    }

    Ok((best.cmyk, target))
}

struct RelaxContext {
    cap: u32,
    policy: BlackPolicy,
    weight: f32,
    gcr_strength: f32,
}

fn relax_laplacian(
    nodes: &mut [[u16; 4]],
    targets: &[Option<Lab<IccD50>>],
    levels: u8,
    cap: u32,
    policy: BlackPolicy,
    smoothness: SmoothnessConfig,
    readback: &mut impl FnMut([u16; 4]) -> Result<Lab<IccD50>, InkError>,
) -> Result<(), InkError> {
    let span = usize::from(levels);
    let ctx = RelaxContext {
        cap,
        policy,
        weight: smoothness.weight,
        gcr_strength: policy.gcr_strength(),
    };

    for _ in 0..smoothness.passes {
        for (idx, &maybe_target) in targets.iter().enumerate() {
            let Some(target) = maybe_target else {
                continue;
            };
            let (c, m, y, k) = coords_for_index(idx, span);
            let source_k = axis_value(k, levels);
            let k_bounds = policy.k_bounds_for_source(source_k);
            let (neighbors, nb_len) = collect_face_neighbors(nodes, span, c, m, y, k);
            nodes[idx] = relax_node(
                nodes[idx],
                target,
                &neighbors[..nb_len],
                k_bounds,
                &ctx,
                readback,
            )?;
        }
    }
    Ok(())
}

fn relax_node(
    current: [u16; 4],
    target: Lab<IccD50>,
    nb_slice: &[[u16; 4]],
    (k_min, k_max): (u16, u16),
    ctx: &RelaxContext,
    readback: &mut impl FnMut([u16; 4]) -> Result<Lab<IccD50>, InkError>,
) -> Result<[u16; 4], InkError> {
    let centroid = neighbor_centroid(nb_slice);
    let proj_centroid = project_policy(centroid, ctx.cap, k_min, k_max);
    let mut best = score_candidate(
        current,
        target,
        nb_slice,
        ctx.weight,
        ctx.gcr_strength,
        readback,
    )?;

    let mut seed_candidates = [proj_centroid; 4];
    let mut seed_count = 0usize;
    for num in [1_u32, 2, 3, 4] {
        let mut blended = [0_u16; 4];
        for ch in 0..4 {
            let v =
                (u32::from(current[ch]) * (4 - num) + u32::from(proj_centroid[ch]) * num + 2) / 4;
            blended[ch] = v as u16;
        }
        let projected = project_policy(blended, ctx.cap, k_min, k_max);
        if projected != current && !seed_candidates[..seed_count].contains(&projected) {
            seed_candidates[seed_count] = projected;
            seed_count += 1;
        }
    }
    for &candidate in &seed_candidates[..seed_count] {
        consider(
            &mut best,
            score_candidate(
                candidate,
                target,
                nb_slice,
                ctx.weight,
                ctx.gcr_strength,
                readback,
            )?,
        );
    }

    for step in SMOOTH_STEPS {
        let base = best.cmyk;
        let moves = match ctx.policy {
            BlackPolicy::FixedK => local_moves(base, step, ctx.cap),
            BlackPolicy::PureKAnchorGcr { .. } => local_moves_4d(base, step, ctx.cap, k_min, k_max),
        };
        for candidate in moves {
            consider(
                &mut best,
                score_candidate(
                    candidate,
                    target,
                    nb_slice,
                    ctx.weight,
                    ctx.gcr_strength,
                    readback,
                )?,
            );
        }
    }

    Ok(best.cmyk)
}

fn collect_face_neighbors(
    nodes: &[[u16; 4]],
    span: usize,
    c: usize,
    m: usize,
    y: usize,
    k: usize,
) -> ([[u16; 4]; 8], usize) {
    let mut out = [[0_u16; 4]; 8];
    let mut count = 0usize;
    let mut push = |idx: usize| {
        out[count] = nodes[idx];
        count += 1;
    };
    if c > 0 {
        push(lattice_index(span, c - 1, m, y, k));
    }
    if c + 1 < span {
        push(lattice_index(span, c + 1, m, y, k));
    }
    if m > 0 {
        push(lattice_index(span, c, m - 1, y, k));
    }
    if m + 1 < span {
        push(lattice_index(span, c, m + 1, y, k));
    }
    if y > 0 {
        push(lattice_index(span, c, m, y - 1, k));
    }
    if y + 1 < span {
        push(lattice_index(span, c, m, y + 1, k));
    }
    if k > 0 {
        push(lattice_index(span, c, m, y, k - 1));
    }
    if k + 1 < span {
        push(lattice_index(span, c, m, y, k + 1));
    }
    (out, count)
}

fn neighbor_centroid(neighbors: &[[u16; 4]]) -> [u16; 4] {
    if neighbors.is_empty() {
        return [0; 4];
    }
    let mut sums = [0_u64; 4];
    for &nb in neighbors {
        for ch in 0..4 {
            sums[ch] += u64::from(nb[ch]);
        }
    }
    let n = neighbors.len() as u64;
    [
        ((sums[0] + n / 2) / n) as u16,
        ((sums[1] + n / 2) / n) as u16,
        ((sums[2] + n / 2) / n) as u16,
        ((sums[3] + n / 2) / n) as u16,
    ]
}

fn project_policy(mut cmyk: [u16; 4], cap: u32, k_min: u16, k_max: u16) -> [u16; 4] {
    cmyk[3] = cmyk[3].clamp(k_min, k_max);
    project_cap(cmyk, cap)
}

fn consider(best: &mut Scored, candidate: Scored) {
    if candidate.is_better_than(*best) {
        *best = candidate;
    }
}

fn score_candidate(
    cmyk: [u16; 4],
    target: Lab<IccD50>,
    neighbors: &[[u16; 4]],
    smoothness_weight: f32,
    gcr_strength: f32,
    readback: &mut impl FnMut([u16; 4]) -> Result<Lab<IccD50>, InkError>,
) -> Result<Scored, InkError> {
    let lab = read_lab(cmyk, readback)?;
    let delta = delta_e_2000(target, lab, [1.; 3]).map_err(|_| InkError::Readback)?;
    let smooth = laplacian_penalty(cmyk, neighbors, smoothness_weight);
    let bias = gcr_bias(cmyk, gcr_strength);
    Ok(Scored {
        cmyk,
        objective: delta + smooth - bias,
    })
}

fn laplacian_penalty(cmyk: [u16; 4], neighbors: &[[u16; 4]], weight: f32) -> f64 {
    if neighbors.is_empty() || weight == 0.0 {
        return 0.0;
    }
    let inv = 1.0 / f64::from(MAX_CHANNEL);
    let mut sum_sq = 0.0_f64;
    for &nb in neighbors {
        for ch in 0..4 {
            let diff = (f64::from(cmyk[ch]) - f64::from(nb[ch])) * inv;
            sum_sq += diff * diff;
        }
    }
    f64::from(weight) * (sum_sq / neighbors.len() as f64)
}

fn gcr_bias(cmyk: [u16; 4], gcr_strength: f32) -> f64 {
    if gcr_strength == 0.0 {
        0.0
    } else {
        0.05 * f64::from(gcr_strength) * (f64::from(cmyk[3]) / f64::from(MAX_CHANNEL))
    }
}

fn read_lab(
    cmyk: [u16; 4],
    readback: &mut impl FnMut([u16; 4]) -> Result<Lab<IccD50>, InkError>,
) -> Result<Lab<IccD50>, InkError> {
    readback(cmyk).map_err(|_| InkError::Readback)
}

fn simplex_vertices(remaining: u32) -> Vec<[u16; 3]> {
    let mut vertices = Vec::with_capacity(FILL_ORDERS.len() + 1);
    vertices.push([0, 0, 0]);
    for order in FILL_ORDERS {
        let mut left = remaining;
        let mut vertex = [0_u16; 3];
        for channel in order {
            let take = left.min(MAX_CHANNEL);
            vertex[channel] = take as u16;
            left -= take;
        }
        vertices.push(vertex);
    }
    vertices.sort_unstable();
    vertices.dedup();
    vertices
}

fn local_moves(base: [u16; 4], step: u16, cap: u32) -> Vec<[u16; 4]> {
    let mut moves = Vec::with_capacity(12);
    let remaining = cap - u32::from(base[3]);
    let cmy_sum = u32::from(base[0]) + u32::from(base[1]) + u32::from(base[2]);
    for channel in 0..3 {
        let value = u32::from(base[channel]);
        if value > 0 {
            let mut candidate = base;
            candidate[channel] = value.saturating_sub(u32::from(step)) as u16;
            moves.push(candidate);
        }
        let increased = (value + u32::from(step)).min(MAX_CHANNEL);
        if increased > value && cmy_sum - value + increased <= remaining {
            let mut candidate = base;
            candidate[channel] = increased as u16;
            moves.push(candidate);
        }
    }
    for from in 0..3 {
        for to in 0..3 {
            if from == to {
                continue;
            }
            let available = u32::from(base[from]);
            let requested = available.min(u32::from(step));
            if requested == 0 {
                continue;
            }
            let target = u32::from(base[to]);
            let transferred = requested.min(MAX_CHANNEL - target);
            if transferred == 0 {
                continue;
            }
            let mut candidate = base;
            candidate[from] -= transferred as u16;
            candidate[to] += transferred as u16;
            moves.push(candidate);
        }
    }
    moves
}

fn local_moves_4d(base: [u16; 4], step: u16, cap: u32, k_min: u16, k_max: u16) -> Vec<[u16; 4]> {
    let mut moves = Vec::with_capacity(25);
    let step_u32 = u32::from(step);
    let half = (step_u32 / 2).max(1);
    let base_sum = total(base);

    // Single-channel +-step moves across all 4 channels.
    for channel in 0..4 {
        let min_v = if channel == 3 { u32::from(k_min) } else { 0 };
        let max_v = if channel == 3 {
            u32::from(k_max)
        } else {
            MAX_CHANNEL
        };
        let value = u32::from(base[channel]);
        if value > min_v {
            let decreased = value.saturating_sub(step_u32).max(min_v);
            if decreased < value {
                let mut candidate = base;
                candidate[channel] = decreased as u16;
                moves.push(candidate);
            }
        }
        let increased = (value + step_u32).min(max_v);
        if increased > value && base_sum - value + increased <= cap {
            let mut candidate = base;
            candidate[channel] = increased as u16;
            moves.push(candidate);
        }
    }

    // Pairwise channel transfers across all 4 channels.
    for from in 0..4 {
        let from_min = if from == 3 { u32::from(k_min) } else { 0 };
        let available = u32::from(base[from]).saturating_sub(from_min);
        let requested = available.min(step_u32);
        if requested == 0 {
            continue;
        }
        for to in 0..4 {
            if from == to {
                continue;
            }
            let to_max = if to == 3 {
                u32::from(k_max)
            } else {
                MAX_CHANNEL
            };
            let target = u32::from(base[to]);
            let transferred = requested.min(to_max.saturating_sub(target));
            if transferred == 0 {
                continue;
            }
            let mut candidate = base;
            candidate[from] -= transferred as u16;
            candidate[to] += transferred as u16;
            moves.push(candidate);
        }
    }

    // Coupled CMY <-> K GCR moves.
    let k_val = u32::from(base[3]);
    let k_room = u32::from(k_max).saturating_sub(k_val);
    if k_room > 0 {
        for (cmy_drop, k_gain) in [(step_u32, step_u32), (step_u32, half), (half, step_u32)] {
            let add_k = k_gain.min(k_room);
            let candidate = [
                u32::from(base[0]).saturating_sub(cmy_drop) as u16,
                u32::from(base[1]).saturating_sub(cmy_drop) as u16,
                u32::from(base[2]).saturating_sub(cmy_drop) as u16,
                (k_val + add_k) as u16,
            ];
            if candidate != base && total(candidate) <= cap {
                moves.push(candidate);
            }
        }
    }

    let k_excess = k_val.saturating_sub(u32::from(k_min));
    if k_excess > 0 {
        let drop_k = step_u32.min(k_excess);
        for cmy_gain in [half, step_u32] {
            let candidate = [
                (u32::from(base[0]) + cmy_gain).min(MAX_CHANNEL) as u16,
                (u32::from(base[1]) + cmy_gain).min(MAX_CHANNEL) as u16,
                (u32::from(base[2]) + cmy_gain).min(MAX_CHANNEL) as u16,
                (k_val - drop_k) as u16,
            ];
            if candidate != base && total(candidate) <= cap {
                moves.push(candidate);
            }
        }
    }

    moves
}

fn project_cap(mut cmyk: [u16; 4], cap: u32) -> [u16; 4] {
    let k = u64::from(cmyk[3]);
    let cmy = u64::from(cmyk[0]) + u64::from(cmyk[1]) + u64::from(cmyk[2]);
    let total = cmy + k;
    let cap = u64::from(cap);
    if total <= cap {
        return cmyk;
    }
    let excess = total - cap;
    if excess >= cmy {
        cmyk[0] = 0;
        cmyk[1] = 0;
        cmyk[2] = 0;
        return cmyk;
    }
    let mut remaining = excess;
    for channel in &mut cmyk[..3] {
        let value = u64::from(*channel);
        let share = value * excess / cmy;
        let take = share.min(remaining).min(value);
        *channel -= take as u16;
        remaining -= take;
    }
    for channel in &mut cmyk[..3] {
        if remaining == 0 {
            break;
        }
        let value = u64::from(*channel);
        let take = value.min(remaining);
        *channel -= take as u16;
        remaining -= take;
    }
    cmyk
}

fn round_channel(sum: u128, weight: u128) -> u16 {
    ((sum + weight / 2) / weight) as u16
}

pub(crate) fn is_pure_k(cmyk: [u16; 4]) -> bool {
    cmyk[0] == 0 && cmyk[1] == 0 && cmyk[2] == 0
}

pub(crate) fn axis_value(index: usize, levels: u8) -> u16 {
    let span = u32::from(levels) - 1;
    (index as u32 * MAX_CHANNEL / span) as u16
}

pub(crate) fn total(cmyk: [u16; 4]) -> u32 {
    cmyk.into_iter().map(u32::from).sum()
}
