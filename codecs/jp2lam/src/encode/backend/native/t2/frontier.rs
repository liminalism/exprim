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
    PacketBio, TagTree, block_grid_dims, floor_log2, packet_order, put_commacode, put_numpasses,
};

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
        self.passes > 0 || self.bytes == 0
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

/// Incrementally priced single-layer packet payload.
///
/// Block ids are flat in component -> band -> block order, matching the
/// `bodies` argument of [`FrontierPackets::finish`].
pub(crate) struct FrontierPackets {
    choices: Vec<BlockChoice>,
    block_packet: Vec<usize>,
    packets: Vec<FrontierPacket>,
    total: usize,
    packet_dirty: Vec<bool>,
    batch_old_choices: Vec<BlockChoice>,
    batch_old_prices: Vec<(usize, usize)>,
}

impl FrontierPackets {
    pub(crate) fn new(components: Vec<Vec<FrontierBand>>, order: ProgressionOrder) -> Self {
        struct BandMeta {
            resolution: u8,
            blocks: Vec<(usize, u8)>,
            ids: Vec<usize>,
        }

        let mut choices = Vec::new();
        let mut meta: Vec<BandMeta> = Vec::new();
        let mut component_bands: Vec<Vec<usize>> = Vec::with_capacity(components.len());
        for bands in components {
            let mut indices = Vec::with_capacity(bands.len());
            for band in bands {
                let mut ids = Vec::with_capacity(band.blocks.len());
                for _ in 0..band.blocks.len() {
                    ids.push(choices.len());
                    choices.push(BlockChoice::default());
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

        let max_resolution = meta.iter().map(|band| band.resolution).max().unwrap_or(0);
        let mut block_packet = vec![0usize; choices.len()];
        let mut packets = Vec::new();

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
            let packet_index = packets.len();
            let mut packet_bands = Vec::with_capacity(band_indices.len());
            for band_index in band_indices {
                let band = &mut meta[band_index];
                let (columns, rows) = block_grid_dims(&band.blocks, |block| block.0);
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
                    block_packet[id] = packet_index;
                }
                packet_bands.push(FrontierPacketBand {
                    ids: std::mem::take(&mut band.ids),
                    inclusion,
                    zero_bitplanes,
                });
            }
            packets.push(FrontierPacket {
                bands: packet_bands,
                price: 1,
            });
        }

        let total = packets.len();
        let packet_dirty = vec![false; packets.len()];
        Self {
            choices,
            block_packet,
            packets,
            total,
            packet_dirty,
            batch_old_choices: Vec::new(),
            batch_old_prices: Vec::new(),
        }
    }

    /// Priced payload bytes (every packet header plus every included body).
    pub(crate) fn payload_len(&self) -> usize {
        self.total
    }

    /// Current per-block choices, flat component -> band -> block.
    pub(crate) fn choices(&self) -> &[BlockChoice] {
        &self.choices
    }

    /// Proposes one block choice. Reprices only that block's packet and
    /// commits iff the resulting total is at most `cap`.
    pub(crate) fn try_set(&mut self, id: usize, choice: BlockChoice, cap: usize) -> bool {
        self.apply_batch(&[(id, choice)], cap)
    }

    /// Proposes a batch of unique block ids. Each touched packet is repriced
    /// once, then the whole batch commits atomically iff it fits `cap`.
    pub(crate) fn try_batch(&mut self, changes: &[(usize, BlockChoice)], cap: usize) -> bool {
        self.apply_batch(changes, cap)
    }

    fn apply_batch(&mut self, changes: &[(usize, BlockChoice)], cap: usize) -> bool {
        for (position, &(id, choice)) in changes.iter().enumerate() {
            if id >= self.choices.len() || !choice.is_valid() {
                return false;
            }
            if changes[..position].iter().any(|&(other, _)| other == id) {
                return false;
            }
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
    pub(crate) fn finish(mut self, mut bodies: Vec<Vec<u8>>) -> Result<TilePartPayload> {
        if bodies.len() != self.choices.len() {
            return Err(Jp2LamError::EncodeFailed(format!(
                "frontier body count {} does not match block count {}",
                bodies.len(),
                self.choices.len()
            )));
        }

        let mut builder = PacketSequenceBuilder::new();
        let mut payload = 0usize;
        for packet in &mut self.packets {
            let mut bio = PacketBio::new();
            let body_len = encode_packet(&mut bio, packet, &self.choices).ok_or_else(|| {
                Jp2LamError::EncodeFailed("frontier packet header cannot be represented".into())
            })?;
            let header = bio.flush();
            validate_header_stuffing(&header)?;

            let mut segments = Vec::new();
            let mut moved = 0usize;
            for band in &packet.bands {
                for &id in &band.ids {
                    let expected = self.choices[id].contribution().unwrap_or(0);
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
                    // A caller may hand over the whole code-block payload; keep
                    // only the priced prefix and move the Vec once.
                    body.truncate(expected);
                    moved = moved.checked_add(expected).ok_or_else(|| {
                        Jp2LamError::EncodeFailed("frontier payload length overflow".into())
                    })?;
                    segments.push(std::mem::take(body));
                }
            }
            if moved != body_len {
                return Err(Jp2LamError::EncodeFailed(format!(
                    "frontier packet body {moved} does not match priced {body_len}"
                )));
            }
            payload = payload
                .checked_add(header.len())
                .and_then(|value| value.checked_add(moved))
                .ok_or_else(|| {
                    Jp2LamError::EncodeFailed("frontier payload length overflow".into())
                })?;
            builder = builder.push_header_body_segments(header, segments);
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
        Ok(builder.finish_payload())
    }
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
