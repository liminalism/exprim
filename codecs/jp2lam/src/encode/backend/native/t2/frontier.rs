//! Exact incremental packet pricing and single-pass final assembly.
//!
//! This models the shape the native encoder writes: one quality layer, one
//! precinct per subband, and the default single MQ segment per code-block.
//! Pricing runs the header coder in count-only mode and final assembly runs the
//! same [`encode_packet`] into real bytes, so the probe used by rate allocation
//! cannot drift from what `finish` emits.
//!
//! ISO/IEC 15444-1 Annex B.9 walks a tile's packets in progression order and
//! Annex B.10 codes each packet header: B.10.2 tag trees, B.10.4 inclusion,
//! B.10.5 zero bit-planes, B.10.6 pass counts and B.10.7 segment lengths.

#![allow(dead_code)] // consumed by the wavefront rate allocator and by tests

use crate::error::{Jp2LamError, Result};
use crate::plan::ProgressionOrder;
use crate::t2::{PacketSequenceBuilder, TilePartPayload};

use super::{
    PacketBio, TagTree, block_grid_dims, floor_log2, numpasses_codeword, packet_order,
    put_commacode, put_numpasses,
};

mod layers;
pub(crate) use layers::LayeredPackets;

/// How many passes of one code-block a layer carries, and their coded bytes.
///
/// `Default` (no passes, no bytes) is the all-zero block: it is omitted from
/// the packet header entirely (Annex B.10.4).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct BlockChoice {
    pub passes: u16,
    pub bytes: usize,
}

impl BlockChoice {
    /// Bytes this choice contributes to the packet body, or `None` when the
    /// block is not included. A pass prefix with no coded bytes is omitted,
    /// matching the stored-payload materializer.
    fn contribution(self) -> Option<usize> {
        (self.passes > 0 && self.bytes > 0).then_some(self.bytes)
    }

    fn is_valid(self) -> bool {
        // Annex B.10.6 Table B-4 tops out at 164 passes; a longer prefix has no
        // codeword, and `numpasses_codeword` would silently clamp it.
        self.passes <= 164 && (self.passes > 0 || self.bytes == 0)
    }
}

/// One subband's blocks in raster order: `(y0, zero bit-planes)`.
///
/// Only the first coordinate is needed for the tag-tree dimensions (Annex
/// B.7 clips the first row and column, but every row has the same block count),
/// and the second feeds the zero bit-plane tag tree (B.10.5).
pub(crate) struct FrontierBand {
    pub resolution: u8,
    pub blocks: Vec<(usize, u8)>,
}

struct FrontierPacketBand {
    /// Flat block ids, component -> band -> block, in raster order.
    ids: Vec<usize>,
    inclusion: TagTree,
    zero_bitplanes: TagTree,
}

struct FrontierPacket {
    bands: Vec<FrontierPacketBand>,
    price: usize,
}

/// Dynamic values after one hypothetical choice replacement.
struct Projection {
    body: usize,
    zero: usize,
    length: usize,
    active_tag: usize,
    active_packets: usize,
    packet_included: usize,
    bound: usize,
}

/// Incrementally priced single-layer packet payload.
///
/// Block ids are flat in component -> band -> block order, matching the
/// `bodies` argument of [`FrontierPackets::finish`].
pub(crate) struct FrontierPackets {
    choices: Vec<BlockChoice>,
    block_packet: Vec<usize>,
    /// Zero bit-planes of each flat block id.
    block_zero: Vec<u8>,
    packets: Vec<FrontierPacket>,
    /// Twice the tag-tree node count of each packet (inclusion + zero trees).
    packet_nodes: Vec<usize>,
    /// How many included blocks each packet holds.
    packet_included: Vec<usize>,
    /// Exact payload price while every packet is synchronized; a conservative
    /// upper bound while any packet is dirty.
    total: usize,
    /// Exact sum of the included body bytes of `choices`.
    body_total: usize,
    /// Tag-tree nodes charged for packets that currently have an included block.
    active_tag_bits: usize,
    /// Packets that currently have an included block.
    active_packets: usize,
    /// Sum of zero bit-planes over included blocks.
    zero_included: usize,
    /// Exact unstuffed bits for pass counts, Lblock increments and lengths.
    length_bits: usize,
    /// Packets whose cached price is stale after a deferred commit.
    dirty: Vec<bool>,
    dirty_count: usize,
    packet_dirty: Vec<bool>,
    batch_old_choices: Vec<BlockChoice>,
    batch_old_prices: Vec<(usize, usize)>,
    /// Packet range of every appended tile, in tile-index order.
    tile_packets: Vec<std::ops::Range<usize>>,
}

impl FrontierPackets {
    pub(crate) fn new(components: Vec<Vec<FrontierBand>>, order: ProgressionOrder) -> Self {
        let mut packets = Self::empty();
        packets.append_tile(components, order);
        packets
    }

    /// One global frontier over every tile, appended in the given (tile-index)
    /// order.
    ///
    /// Each tile keeps its own packet sequence in progression order while
    /// block ids are offset into one flat space, so `try_set` and `try_batch`
    /// address the whole image exactly as they address a single tile.
    pub(crate) fn new_multitile(
        tiles: Vec<Vec<Vec<FrontierBand>>>,
        order: ProgressionOrder,
    ) -> Self {
        let mut packets = Self::empty();
        for components in tiles {
            packets.append_tile(components, order);
        }
        packets
    }

    fn empty() -> Self {
        Self {
            choices: Vec::new(),
            block_packet: Vec::new(),
            block_zero: Vec::new(),
            packets: Vec::new(),
            packet_nodes: Vec::new(),
            packet_included: Vec::new(),
            total: 0,
            body_total: 0,
            active_tag_bits: 0,
            active_packets: 0,
            zero_included: 0,
            length_bits: 0,
            dirty: Vec::new(),
            dirty_count: 0,
            packet_dirty: Vec::new(),
            batch_old_choices: Vec::new(),
            batch_old_prices: Vec::new(),
            tile_packets: Vec::new(),
        }
    }

    /// Append one tile's layout after every earlier tile.
    ///
    /// Block ids are shifted by the current block count and this tile's
    /// packets are appended after the previous tile's. The packet range is
    /// recorded so [`Self::finish_tiles`] can cut the emitted sequence back
    /// into one tile-part per tile.
    pub(crate) fn append_tile(
        &mut self,
        components: Vec<Vec<FrontierBand>>,
        order: ProgressionOrder,
    ) {
        struct BandMeta {
            resolution: u8,
            blocks: Vec<(usize, u8)>,
            ids: Vec<usize>,
        }

        let packet_start = self.packets.len();
        let mut meta: Vec<BandMeta> = Vec::new();
        let mut component_bands: Vec<Vec<usize>> = Vec::with_capacity(components.len());
        for bands in components {
            let mut indices = Vec::with_capacity(bands.len());
            for band in bands {
                let mut ids = Vec::with_capacity(band.blocks.len());
                for &(_, zero) in &band.blocks {
                    ids.push(self.choices.len());
                    self.choices.push(BlockChoice::default());
                    self.block_zero.push(zero);
                }
                indices.push(meta.len());
                meta.push(BandMeta {
                    resolution: band.resolution,
                    blocks: band.blocks,
                    ids,
                });
            }
            component_bands.push(indices);
        }

        // Every appended block belongs to a packet of this tile; the mapping
        // is filled below as packets are built.
        self.block_packet.resize(self.choices.len(), 0);

        let max_resolution = meta.iter().map(|band| band.resolution).max().unwrap_or(0);

        // One packet per (component, resolution) that has at least one band,
        // in progression order (Annex B.12). Groups are consumed as visited so
        // every band lands in exactly one packet.
        let mut groups: Vec<Vec<(u8, Vec<usize>)>> = component_bands
            .iter()
            .map(|indices| {
                let mut groups: Vec<(u8, Vec<usize>)> = Vec::new();
                for &index in indices {
                    let resolution = meta[index].resolution;
                    match groups.iter_mut().find(|(value, _)| *value == resolution) {
                        Some((_, group)) => group.push(index),
                        None => groups.push((resolution, vec![index])),
                    }
                }
                groups
            })
            .collect();

        for (_, resolution, component) in
            packet_order(order, max_resolution, component_bands.len(), 1)
        {
            let Some(groups) = groups.get_mut(component) else {
                continue;
            };
            let Some(position) = groups.iter().position(|(value, _)| *value == resolution) else {
                continue;
            };
            let (_, band_indices) = groups.remove(position);
            let packet_index = self.packets.len();
            let mut packet_bands = Vec::with_capacity(band_indices.len());
            let mut packet_tag_nodes = 0usize;
            for band_index in band_indices {
                let band = &mut meta[band_index];
                let (columns, rows) = block_grid_dims(&band.blocks, |block| block.0);
                // Annex B.10.2 node count, doubled for the inclusion and the
                // zero bit-plane trees. In one packet encode an inclusion node
                // writes at most one bit (threshold 1), a zero node at most one
                // terminating 1; its unary zeros telescope along each leaf path
                // to that leaf's zero value (charged separately).
                packet_tag_nodes = packet_tag_nodes
                    .saturating_add(tag_tree_nodes(columns.max(1), rows.max(1)).saturating_mul(2));
                let mut inclusion = TagTree::new(columns.max(1), rows.max(1));
                let mut zero_bitplanes = TagTree::new(columns.max(1), rows.max(1));
                inclusion.reset();
                zero_bitplanes.reset();
                // Zero bit-plane values are fixed for the life of the packet;
                // only their coding state (`low`/`known`) is reset per probe.
                for (index, &(_, zero)) in band.blocks.iter().enumerate() {
                    zero_bitplanes.set_value(index, i32::from(zero));
                }
                for &id in &band.ids {
                    self.block_packet[id] = packet_index;
                }
                packet_bands.push(FrontierPacketBand {
                    ids: std::mem::take(&mut band.ids),
                    inclusion,
                    zero_bitplanes,
                });
            }
            self.packet_nodes.push(packet_tag_nodes);
            self.packets.push(FrontierPacket {
                bands: packet_bands,
                price: 1,
            });
        }

        // New packets start empty and synchronized; every empty packet costs
        // exactly one header byte.
        let new_packets = self.packets.len() - packet_start;
        self.packet_included.resize(self.packets.len(), 0);
        self.dirty.resize(self.packets.len(), false);
        self.packet_dirty.resize(self.packets.len(), false);
        self.total = self.total.saturating_add(new_packets);
        self.tile_packets.push(packet_start..self.packets.len());
    }

    /// Exact priced payload bytes (every packet header plus every included
    /// body). Synchronizes any packets left dirty by a deferred commit first.
    pub(crate) fn payload_len(&mut self) -> usize {
        self.synchronize();
        self.total
    }

    /// Conservative upper bound on the payload without synchronizing dirty
    /// packets; equal to [`Self::payload_len`] once synchronized. Callers that
    /// only compare against a cap can use this to keep the bulk phase O(1).
    pub(crate) fn payload_upper_bound(&self) -> usize {
        self.total
    }

    /// Current per-block choices, flat component -> band -> block.
    pub(crate) fn choices(&self) -> &[BlockChoice] {
        &self.choices
    }

    /// Proposes one block choice.
    ///
    /// While the dynamic header bound proves the choice fits under `cap`, it is
    /// committed without walking the packet header and the packet is marked
    /// dirty. Near the cap (or when the bound cannot prove it) dirty packets
    /// are synchronized exactly and the ordinary exact transaction runs.
    pub(crate) fn try_set(&mut self, id: usize, choice: BlockChoice, cap: usize) -> bool {
        if id >= self.choices.len() || !choice.is_valid() {
            return false;
        }
        let old = self.choices[id];
        if old == choice {
            if self.total <= cap {
                return true;
            }
            self.synchronize();
            return self.total <= cap;
        }
        if choice_representable(choice)
            && let Some(projection) = self.project(id, old, choice)
            && projection.bound <= cap
        {
            self.choices[id] = choice;
            self.body_total = projection.body;
            self.zero_included = projection.zero;
            self.length_bits = projection.length;
            self.active_tag_bits = projection.active_tag;
            self.active_packets = projection.active_packets;
            self.packet_included[self.block_packet[id]] = projection.packet_included;
            let packet_index = self.block_packet[id];
            if !self.dirty[packet_index] {
                self.dirty[packet_index] = true;
                self.dirty_count += 1;
            }
            // Conservative while dirty; `payload_len` synchronizes on demand.
            self.total = projection.bound;
            return true;
        }
        self.synchronize();
        self.apply_batch(&[(id, choice)], cap)
    }

    /// O(1) view of the dynamic bound after replacing one block choice.
    fn project(&self, id: usize, old: BlockChoice, new: BlockChoice) -> Option<Projection> {
        let old_included = old.contribution().is_some();
        let new_included = new.contribution().is_some();
        let packet = self.block_packet[id];
        let before = self.packet_included[packet];
        let after = before
            .checked_add(usize::from(new_included))?
            .checked_sub(usize::from(old_included))?;
        let mut active_tag = self.active_tag_bits;
        let mut active_packets = self.active_packets;
        match (before == 0, after == 0) {
            (true, false) => {
                active_tag = active_tag.checked_add(self.packet_nodes[packet])?;
                active_packets = active_packets.checked_add(1)?;
            }
            (false, true) => {
                active_tag = active_tag.checked_sub(self.packet_nodes[packet])?;
                active_packets = active_packets.checked_sub(1)?;
            }
            _ => {}
        }
        let old_bytes = old.contribution().unwrap_or(0);
        let new_bytes = new.contribution().unwrap_or(0);
        let body = self
            .body_total
            .checked_sub(old_bytes)?
            .checked_add(new_bytes)?;
        let zero = match (old_included, new_included) {
            (true, true) | (false, false) => self.zero_included,
            (false, true) => self
                .zero_included
                .checked_add(usize::from(self.block_zero[id]))?,
            (true, false) => self
                .zero_included
                .checked_sub(usize::from(self.block_zero[id]))?,
        };
        let length = self
            .length_bits
            .checked_sub(choice_length_bits(old))?
            .checked_add(choice_length_bits(new))?;
        let bound = payload_bound(
            body,
            active_tag,
            zero,
            length,
            active_packets,
            self.packets.len(),
        )?;
        Some(Projection {
            body,
            zero,
            length,
            active_tag,
            active_packets,
            packet_included: after,
            bound,
        })
    }

    /// Applies a committed choice to the dynamic caches.
    fn account(&mut self, id: usize, old: BlockChoice, new: BlockChoice) {
        let old_included = old.contribution().is_some();
        let new_included = new.contribution().is_some();
        let packet = self.block_packet[id];
        let before = self.packet_included[packet];
        let after = before
            .saturating_add(usize::from(new_included))
            .saturating_sub(usize::from(old_included));
        self.packet_included[packet] = after;
        match (before == 0, after == 0) {
            (true, false) => {
                self.active_tag_bits = self
                    .active_tag_bits
                    .saturating_add(self.packet_nodes[packet]);
                self.active_packets = self.active_packets.saturating_add(1);
            }
            (false, true) => {
                self.active_tag_bits = self
                    .active_tag_bits
                    .saturating_sub(self.packet_nodes[packet]);
                self.active_packets = self.active_packets.saturating_sub(1);
            }
            _ => {}
        }
        if old_included {
            self.zero_included = self
                .zero_included
                .saturating_sub(usize::from(self.block_zero[id]));
            self.length_bits = self.length_bits.saturating_sub(choice_length_bits(old));
        }
        if new_included {
            self.zero_included = self
                .zero_included
                .saturating_add(usize::from(self.block_zero[id]));
            self.length_bits = self.length_bits.saturating_add(choice_length_bits(new));
        }
        self.body_total = self
            .body_total
            .saturating_sub(old.contribution().unwrap_or(0))
            .saturating_add(new.contribution().unwrap_or(0));
    }

    /// Proposes a batch of unique block ids. Dirty packets are synchronized
    /// first, then each touched packet is repriced once and the whole batch
    /// commits atomically iff it fits `cap`.
    pub(crate) fn try_batch(&mut self, changes: &[(usize, BlockChoice)], cap: usize) -> bool {
        self.synchronize();
        self.apply_batch(changes, cap)
    }

    /// Reprices every dirty packet exactly and restores an exact total.
    fn synchronize(&mut self) {
        if self.dirty_count == 0 {
            return;
        }
        let Self {
            packets,
            choices,
            dirty,
            dirty_count,
            total,
            ..
        } = self;
        let mut sum = 0usize;
        let mut failed = false;
        for (index, packet) in packets.iter_mut().enumerate() {
            if std::mem::take(&mut dirty[index]) {
                match price_packet(packet, choices) {
                    Some(price) => packet.price = price,
                    None => failed = true,
                }
            }
            sum = sum.saturating_add(packet.price);
        }
        *dirty_count = 0;
        *total = if failed { usize::MAX } else { sum };
    }

    /// Rejects out-of-range ids, unrepresentable choices and duplicate ids.
    ///
    /// The tile-wide allocator feeds strictly increasing ids, so that order is
    /// checked in one pass with no allocation. Unordered groups (the capped
    /// path's small batches) retain the pairwise check.
    fn validate_batch(&self, changes: &[(usize, BlockChoice)]) -> bool {
        let mut previous = None;
        let mut sorted = true;
        for &(id, choice) in changes {
            if id >= self.choices.len() || !choice.is_valid() {
                return false;
            }
            if let Some(previous) = previous {
                if id == previous {
                    return false;
                }
                sorted &= id > previous;
            }
            previous = Some(id);
        }
        if sorted {
            return true;
        }
        changes
            .iter()
            .enumerate()
            .all(|(position, &(id, _))| changes[..position].iter().all(|&(other, _)| other != id))
    }

    fn apply_batch(&mut self, changes: &[(usize, BlockChoice)], cap: usize) -> bool {
        if !self.validate_batch(changes) {
            return false;
        }
        if changes.is_empty() {
            return self.total <= cap;
        }

        // Apply tentatively; every change is unique, so the saved list lines up
        // with `changes` for an exact rollback.
        self.batch_old_choices.clear();
        for &(id, choice) in changes {
            let old = self.choices[id];
            self.batch_old_choices.push(old);
            self.choices[id] = choice;
        }

        self.batch_old_prices.clear();
        let mut old_sum = 0usize;
        let mut new_sum = 0usize;
        let mut failed = false;
        for &(id, _) in changes {
            let packet_index = self.block_packet[id];
            if self.packet_dirty[packet_index] {
                continue;
            }
            self.packet_dirty[packet_index] = true;
            let old_price = self.packets[packet_index].price;
            match price_packet(&mut self.packets[packet_index], &self.choices) {
                Some(new_price) => {
                    let Some(next_old) = old_sum.checked_add(old_price) else {
                        failed = true;
                        break;
                    };
                    let Some(next_new) = new_sum.checked_add(new_price) else {
                        failed = true;
                        break;
                    };
                    old_sum = next_old;
                    new_sum = next_new;
                    self.batch_old_prices.push((packet_index, old_price));
                    self.packets[packet_index].price = new_price;
                }
                None => {
                    failed = true;
                    break;
                }
            }
        }
        for &(id, _) in changes {
            let packet_index = self.block_packet[id];
            self.packet_dirty[packet_index] = false;
        }

        let committed = if failed {
            None
        } else {
            self.total
                .checked_sub(old_sum)
                .and_then(|remaining| remaining.checked_add(new_sum))
                .filter(|&new_total| new_total <= cap)
        };
        if let Some(new_total) = committed {
            self.total = new_total;
            // Keep the dynamic caches in step with the committed choices.
            for (index, &(id, choice)) in changes.iter().enumerate() {
                let old = self.batch_old_choices[index];
                self.account(id, old, choice);
            }
            self.batch_old_choices.clear();
            self.batch_old_prices.clear();
            return true;
        }

        for (&(id, _), &old) in changes.iter().zip(&self.batch_old_choices) {
            self.choices[id] = old;
        }
        for &(packet_index, old_price) in &self.batch_old_prices {
            self.packets[packet_index].price = old_price;
        }
        self.batch_old_choices.clear();
        self.batch_old_prices.clear();
        false
    }

    /// Emits the final headers and moves one owned body per included block.
    ///
    /// `bodies` is indexed by flat block id. Each entry must hold at least
    /// `choices()[id].bytes` bytes for an included block; longer entries (a
    /// whole code-block payload) are truncated to the priced prefix.
    pub(crate) fn finish(self, bodies: Vec<Vec<u8>>) -> Result<TilePartPayload> {
        let mut payloads = self.finish_tiles(bodies)?;
        if payloads.len() != 1 {
            return Err(Jp2LamError::EncodeFailed(format!(
                "frontier finish expected one tile, got {}",
                payloads.len()
            )));
        }
        payloads
            .pop()
            .ok_or_else(|| Jp2LamError::EncodeFailed("frontier finish produced no tile".into()))
    }

    /// Emits one tile-part payload per appended tile, in tile-index order.
    ///
    /// Header coding is shared with [`Self::finish`]; only the grouping
    /// boundary differs. Every packet belongs to exactly one tile range and a
    /// block body is moved once, at its packet.
    pub(crate) fn finish_tiles(mut self, mut bodies: Vec<Vec<u8>>) -> Result<Vec<TilePartPayload>> {
        self.synchronize();
        if bodies.len() != self.choices.len() {
            return Err(Jp2LamError::EncodeFailed(format!(
                "frontier body count {} does not match block count {}",
                bodies.len(),
                self.choices.len()
            )));
        }

        let mut payloads = Vec::with_capacity(self.tile_packets.len());
        let mut payload = 0usize;
        let ranges = std::mem::take(&mut self.tile_packets);
        for range in ranges {
            let mut builder = PacketSequenceBuilder::new();
            for index in range {
                let packet = &mut self.packets[index];
                let (header, segments, moved) = emit_packet(packet, &self.choices, &mut bodies)?;
                payload = payload
                    .checked_add(header.len())
                    .and_then(|value| value.checked_add(moved))
                    .ok_or_else(|| {
                        Jp2LamError::EncodeFailed("frontier payload length overflow".into())
                    })?;
                builder = builder.push_header_body_segments(header, segments);
            }
            payloads.push(builder.finish_payload());
        }

        debug_assert_eq!(
            payload, self.total,
            "frontier payload drifted from its price"
        );
        if payload != self.total {
            return Err(Jp2LamError::EncodeFailed(format!(
                "frontier assembled payload {payload} does not match priced {}",
                self.total
            )));
        }
        Ok(payloads)
    }
}

/// Emits one packet's header and moves its priced body segments.
///
/// The only place packet headers are written for final output, shared by the
/// single-tile and per-tile finishes.
fn emit_packet(
    packet: &mut FrontierPacket,
    choices: &[BlockChoice],
    bodies: &mut [Vec<u8>],
) -> Result<(Vec<u8>, Vec<Vec<u8>>, usize)> {
    let mut bio = PacketBio::new();
    let body_len = encode_packet(&mut bio, packet, choices).ok_or_else(|| {
        Jp2LamError::EncodeFailed("frontier packet header cannot be represented".into())
    })?;
    let header = bio.flush();
    validate_header_stuffing(&header)?;

    let (segments, moved) = take_packet_segments(packet, choices, bodies)?;
    if moved != body_len {
        return Err(Jp2LamError::EncodeFailed(format!(
            "frontier packet body {moved} does not match priced {body_len}"
        )));
    }
    Ok((header, segments, moved))
}

/// Takes the priced body prefix of every included block of one packet, in
/// packet order, moving each owned `Vec` once.
fn take_packet_segments(
    packet: &FrontierPacket,
    choices: &[BlockChoice],
    bodies: &mut [Vec<u8>],
) -> Result<(Vec<Vec<u8>>, usize)> {
    let mut segments = Vec::new();
    let mut moved = 0usize;
    for band in &packet.bands {
        for &id in &band.ids {
            let expected = choices[id].contribution().unwrap_or(0);
            let body = &mut bodies[id];
            if body.len() < expected {
                return Err(Jp2LamError::EncodeFailed(format!(
                    "frontier block {id} body length {} is shorter than priced {expected}",
                    body.len()
                )));
            }
            if expected == 0 {
                continue;
            }
            // A caller may hand over the whole code-block payload; keep only
            // the priced prefix and move the Vec once.
            body.truncate(expected);
            moved = moved.checked_add(expected).ok_or_else(|| {
                Jp2LamError::EncodeFailed("frontier payload length overflow".into())
            })?;
            segments.push(std::mem::take(body));
        }
    }
    Ok((segments, moved))
}

/// Prices one packet: exact header bytes (count-only) plus included body bytes.
fn price_packet(packet: &mut FrontierPacket, choices: &[BlockChoice]) -> Option<usize> {
    let mut bio = PacketBio::new();
    bio.count_only = true;
    let body = encode_packet(&mut bio, packet, choices)?;
    bio.finish();
    bio.bytes.checked_add(body)
}

/// The shared header emission: the only place packet-header bits are written,
/// for both count-only pricing and final output.
fn encode_packet(
    bio: &mut PacketBio,
    packet: &mut FrontierPacket,
    choices: &[BlockChoice],
) -> Option<usize> {
    let mut has_data = false;
    for band in &mut packet.bands {
        band.inclusion.reset();
        for (index, &id) in band.ids.iter().enumerate() {
            if choices[id].contribution().is_some() {
                band.inclusion.set_value(index, 0);
                has_data = true;
            }
        }
    }
    if !has_data {
        // Annex B.10.4: an empty packet is a single zero bit.
        bio.putbit(0);
        return Some(0);
    }

    bio.putbit(1);
    let mut body = 0usize;
    for band in &mut packet.bands {
        if band.ids.is_empty() {
            continue;
        }
        for node in &mut band.zero_bitplanes.nodes {
            node.low = 0;
            node.known = 0;
        }
        for (index, &id) in band.ids.iter().enumerate() {
            band.inclusion.encode(bio, index, 1);
            let choice = choices[id];
            let Some(bytes) = choice.contribution() else {
                continue;
            };
            body = body.checked_add(bytes)?;
            band.zero_bitplanes.encode(bio, index, 999);

            let passes = u32::from(choice.passes);
            put_numpasses(bio, passes);
            // One MQ segment: Annex B.10.7 sizes a single Lblock increment
            // from the segment length and the pass count it covers.
            let needed = usize::BITS - bytes.leading_zeros();
            let have = 3 + floor_log2(passes);
            let increment = needed.saturating_sub(have);
            put_commacode(bio, increment);
            let bits = 3 + increment + floor_log2(passes);
            if bits > 32 {
                return None;
            }
            bio.write_bits(u32::try_from(bytes).ok()?, bits);
        }
    }
    Some(body)
}

/// Whether [`encode_packet`] can represent this choice: one MQ segment whose
/// length fits the 32-bit bit writer.
fn choice_representable(choice: BlockChoice) -> bool {
    let Some(bytes) = choice.contribution() else {
        return true;
    };
    let passes = u32::from(choice.passes);
    let needed = usize::BITS - bytes.leading_zeros();
    let have = 3 + floor_log2(passes);
    let increment = needed.saturating_sub(have);
    let bits = 3 + increment + floor_log2(passes);
    bits <= 32 && u32::try_from(bytes).is_ok()
}

/// Number of nodes `TagTree::new` builds for this block grid.
fn tag_tree_nodes(columns: usize, rows: usize) -> usize {
    let mut horizontal = columns.max(1);
    let mut vertical = rows.max(1);
    let mut nodes = 0usize;
    loop {
        let level = horizontal.saturating_mul(vertical);
        nodes = nodes.saturating_add(level);
        horizontal = horizontal.saturating_add(1) / 2;
        vertical = vertical.saturating_add(1) / 2;
        if level <= 1 {
            break;
        }
    }
    nodes
}

/// Unstuffed header bits one included block spends on its pass count, Lblock
/// increment and segment length (single MQ segment).
fn choice_length_bits(choice: BlockChoice) -> usize {
    let Some(bytes) = choice.contribution() else {
        return 0;
    };
    let passes = u32::from(choice.passes);
    let (_, numpasses_width) = numpasses_codeword(passes);
    let needed = usize::BITS - bytes.leading_zeros();
    let have = 3 + floor_log2(passes);
    let increment = needed.saturating_sub(have);
    let length = 3 + increment + floor_log2(passes);
    (numpasses_width as usize)
        .saturating_add(increment as usize)
        .saturating_add(1)
        .saturating_add(length as usize)
}

/// Conservative payload bound: exact bodies plus stuffed header bytes.
///
/// Unstuffed header bits are bounded by the active tag-tree nodes, the
/// included zero bit-plane sum, the exact length bits and one present bit per
/// active packet. A byte can hold as few as 7 payload bits after stuffing, and
/// every active packet may need one terminal byte; empty packets are exactly
/// one byte each.
fn payload_bound(
    body_total: usize,
    active_tag: usize,
    zero: usize,
    length: usize,
    active_packets: usize,
    packet_count: usize,
) -> Option<usize> {
    let empty = packet_count.checked_sub(active_packets)?;
    if active_packets == 0 {
        return body_total.checked_add(empty);
    }
    let active_bits = active_tag
        .checked_add(zero)?
        .checked_add(length)?
        .checked_add(active_packets)?;
    let stuffed = active_bits
        .checked_add(active_packets.checked_mul(6)?)?
        .checked_div(7)?;
    let header = empty.checked_add(stuffed)?.checked_add(active_packets)?;
    body_total.checked_add(header)
}

/// Annex B.10.1: after a 0xFF byte the next byte carries only seven bits, and a
/// header never ends on 0xFF (the terminal fill supplies a stuff byte).
fn validate_header_stuffing(header: &[u8]) -> Result<()> {
    let mut previous_was_ff = false;
    for &byte in header {
        if previous_was_ff && byte & 0x80 != 0 {
            return Err(Jp2LamError::EncodeFailed(format!(
                "packet header byte 0x{byte:02x} after 0xFF is not bit-stuffed"
            )));
        }
        previous_was_ff = byte == 0xff;
    }
    if previous_was_ff {
        return Err(Jp2LamError::EncodeFailed(
            "packet header ends on 0xFF without a stuff byte".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
