//! Multi-tile budgeting for the single-pass wavefront.
//!
//! The exact-rate wavefront keeps one cursor per code block and one priced
//! packet per code-block group alive for the whole allocation. Extending it
//! from one tile to a whole image multiplies that working set by the tile
//! count, so this module documents and enforces a conservative aggregate
//! ceiling instead of silently turning a tiled image into a whole-image
//! working set.
//!
//! The estimate covers *retained* state: packed seed columns, stripe flag
//! grids, fixed per-cursor state and per-tile packet bookkeeping, plus the MQ
//! output bounded by the payload target. Transient DWT source planes are live
//! for one tile at a time exactly as in the single-tile path, so they do not
//! scale with the tile count and are deliberately outside this ceiling. The
//! ceiling is a guard for retained cursor storage, not process RSS.

#[cfg(test)]
mod tests;

/// Conservative ceiling on the aggregate working set of one multi-tile
/// wavefront allocation.
///
/// 2 GiB on 64-bit hosts keeps 48–96 MP tiled RGB images (whose conservative
/// `[u32; 4]` estimate reaches ~0.95–1.9 GiB even though compact `u16` columns
/// halve live storage) on the single-pass wavefront instead of falling back to
/// the much slower stored allocator, while still rejecting pathological
/// tiny-tile explosions and gigapixel frames. 32-bit targets stay at 512 MiB.
/// Callers needing a strict bound pass `ResourceLimits::max_working_memory`.
/// It is an internal guard, not a public knob.
#[cfg(target_pointer_width = "64")]
pub(crate) const MULTI_TILE_WORKING_SET_CEILING: usize = 2 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
pub(crate) const MULTI_TILE_WORKING_SET_CEILING: usize = 512 * 1024 * 1024;

/// Fixed per-cursor state.
///
/// Covers the `BlockCursor` struct, magnitude bins, pending pass points,
/// up to three 96-byte MQ checkpoints, the selected checkpoint and vector
/// headers. Packed columns, stripe flags and MQ output are charged separately.
const CURSOR_FIXED_BYTES: usize = 2 * 1024;

/// MQ output retained by one uncommitted lookahead plane.
///
/// A cursor may have generated up to one plane (three passes) past its
/// selected cut; charging a fixed allowance per cursor keeps that slack out of
/// the payload cap accounting.
const CURSOR_LOOKAHEAD_BYTES: usize = 4 * 1024;

/// MQ output byte vectors grow geometrically, so capacity can approach twice
/// the bytes they hold.
const MQ_CAPACITY_FACTOR: usize = 2;

/// Fixed charge per tile for packet state: tag trees, packet band ids, the
/// per-tile payload builder and SOT/SOD bookkeeping.
const TILE_FIXED_BYTES: usize = 4 * 1024;

/// Modest per-code-block allowance for packet tag-tree nodes and band id
/// vectors. A block contributes at most a few tag-tree leaves per packet, but
/// the exact tree is sized by the packet's block grid, so this is a guard term
/// rather than a measurement.
const PACKET_TAG_BYTES: usize = 64;

/// Smallest possible packet payload: one empty header byte per (tile,
/// component, resolution). Returns `None` on overflow.
pub(crate) fn minimum_packet_bytes(tiles: usize, components: usize, levels: u8) -> Option<usize> {
    let resolutions = usize::from(levels).checked_add(1)?;
    tiles.checked_mul(components)?.checked_mul(resolutions)
}

/// Aggregate geometry of every code block that will be seeded at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GeometrySummary {
    blocks: usize,
    samples: usize,
    packed_bytes: usize,
    flags_bytes: usize,
}

impl GeometrySummary {
    /// Fold one `width × height` code block. Returns `None` on overflow.
    pub(crate) fn add_block(&mut self, width: u32, height: u32) -> Option<()> {
        let width = usize::try_from(width).ok()?;
        let height = usize::try_from(height).ok()?;
        let samples = width.checked_mul(height)?;
        // `Packed` keeps one `[u32; 4]` per column and per four rows.
        let packed = width
            .checked_mul(height.div_ceil(4))?
            .checked_mul(std::mem::size_of::<[u32; 4]>())?;
        // `StripeFlags::reset` allocates (width + 2) * (ceil(height / 4) + 2)
        // u32 words: a two-column border and two extra stripe rows.
        let flags = width
            .checked_add(2)?
            .checked_mul(height.div_ceil(4).checked_add(2)?)?
            .checked_mul(std::mem::size_of::<u32>())?;
        self.blocks = self.blocks.checked_add(1)?;
        self.samples = self.samples.checked_add(samples)?;
        self.packed_bytes = self.packed_bytes.checked_add(packed)?;
        self.flags_bytes = self.flags_bytes.checked_add(flags)?;
        Some(())
    }

    /// Conservative aggregate working set in bytes for `tiles` tiles whose MQ
    /// output is bounded by `mq_output_bytes`.
    pub(crate) fn estimate(&self, tiles: usize, mq_output_bytes: usize) -> Option<usize> {
        let cursors = self
            .blocks
            .checked_mul(CURSOR_FIXED_BYTES.checked_add(CURSOR_LOOKAHEAD_BYTES)?)?;
        let tags = self.blocks.checked_mul(PACKET_TAG_BYTES)?;
        let mq = mq_output_bytes.checked_mul(MQ_CAPACITY_FACTOR)?;
        let packets = tiles.checked_mul(TILE_FIXED_BYTES)?;
        self.packed_bytes
            .checked_add(self.flags_bytes)?
            .checked_add(cursors)?
            .checked_add(tags)?
            .checked_add(packets)?
            .checked_add(mq)
    }
}

/// Cheap projected guard on the multi-tile working set, folded from tile and
/// component dimensions before any code-block rectangle is materialized.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Preflight {
    tiles: usize,
    blocks_upper_bound: usize,
}

impl Preflight {
    pub(crate) fn new(tiles: usize) -> Self {
        Self {
            tiles,
            ..Self::default()
        }
    }

    /// Fold one subband of `width × height` coded with code blocks of
    /// `block_width × block_height`.
    ///
    /// Annex B.7 anchors the partition at the subband grid origin, so a
    /// subband needs at most `ceil(width / block_width) + 1` columns and
    /// `ceil(height / block_height) + 1` rows: at most one extra row or column
    /// for the clipped first block. Their product is a cheap checked upper
    /// bound on the rectangles `codeblock_rects_for_subband` would build.
    /// Empty subbands contribute nothing.
    pub(crate) fn add_subband(
        &mut self,
        width: u32,
        height: u32,
        block_width: u32,
        block_height: u32,
    ) -> Option<()> {
        if width == 0 || height == 0 {
            return Some(());
        }
        let width = usize::try_from(width).ok()?;
        let height = usize::try_from(height).ok()?;
        let block_width = usize::try_from(block_width).ok()?;
        let block_height = usize::try_from(block_height).ok()?;
        if block_width == 0 || block_height == 0 {
            return None;
        }
        let columns = width.div_ceil(block_width).checked_add(1)?;
        let rows = height.div_ceil(block_height).checked_add(1)?;
        let blocks = columns.checked_mul(rows)?;
        self.blocks_upper_bound = self.blocks_upper_bound.checked_add(blocks)?;
        Some(())
    }

    /// Checked projected retained bytes.
    ///
    /// Uses the upper-bounded block count with the same per-cursor, per-block
    /// packet/tag-tree and per-tile terms as [`GeometrySummary::estimate`] plus
    /// the MQ output bound. Because the block count is an upper bound this can
    /// only over-reject, which routes the image to the stored fallback.
    pub(crate) fn upper_bound(&self, mq_output_bytes: usize) -> Option<usize> {
        let per_block = CURSOR_FIXED_BYTES
            .checked_add(CURSOR_LOOKAHEAD_BYTES)?
            .checked_add(PACKET_TAG_BYTES)?;
        let cursors = self.blocks_upper_bound.checked_mul(per_block)?;
        let packets = self.tiles.checked_mul(TILE_FIXED_BYTES)?;
        cursors.checked_add(packets)?.checked_add(mq_output_bytes)
    }
}
