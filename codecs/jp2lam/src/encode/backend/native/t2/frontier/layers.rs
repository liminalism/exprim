//! Progressive exact-rate selection. A layer records pass counts, never
//! independently terminated codewords. Each later choice resolves the earlier
//! continuation lengths against its own MQ bytes before pricing the headers.

use super::super::super::t1::cursor::{BlockCursor, CapturedPass, MQ_PASS_PENDING_BYTES};
use super::super::{
    BandHeaderState, BlockHeaderState, PacketBio, PacketBudget, PacketHeaderState, packet_order,
    write_layer_fields,
};
use super::{BlockChoice, FrontierBand, FrontierPacket, FrontierPackets, validate_header_stuffing};
use crate::error::{Jp2LamError, Result};
use crate::plan::ProgressionOrder;
use crate::t2::{PacketSequenceBuilder, TilePartPayload};

/// A cumulative endpoint. The original continuation limit stays fixed even
/// when the current final FLUSH clips it or changes its last byte.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Cut {
    bytes: usize,
    continuation: u32,
    passes: u16,
}

struct Packet {
    ids: Vec<Vec<usize>>,
    state: PacketHeaderState,
    header_bytes: usize,
    proposed: usize,
    dirty: bool,
}

impl Packet {
    fn new(packet: FrontierPacket, layers: usize) -> Self {
        let mut ids = Vec::with_capacity(packet.bands.len());
        let mut bands = Vec::with_capacity(packet.bands.len());
        for band in packet.bands {
            bands.push(BandHeaderState {
                blocks: vec![BlockHeaderState::INITIAL; band.ids.len()],
                inclusion: band.inclusion,
                zero_bitplanes: band.zero_bitplanes,
            });
            ids.push(band.ids);
        }
        Self {
            ids,
            state: PacketHeaderState {
                bands,
                segments: Vec::with_capacity(1),
            },
            header_bytes: layers,
            proposed: 0,
            dirty: false,
        }
    }

    fn reset(&mut self) {
        for band in &mut self.state.bands {
            band.reset();
        }
    }

    fn header(&mut self, layer: usize, cuts: &[Vec<Cut>], count_only: bool) -> PacketBio {
        let before = &cuts[layer];
        let after = &cuts[layer + 1];
        let mut bio = PacketBio::new();
        bio.count_only = count_only;
        let ids = &self.ids;
        if !ids
            .iter()
            .flatten()
            .any(|&id| after[id].passes > before[id].passes)
        {
            bio.putbit(0);
            return bio;
        }
        write_layer_fields(
            &mut bio,
            layer as u16,
            &mut self.state,
            |b, i| {
                let id = ids[b][i];
                (
                    usize::from(before[id].passes),
                    usize::from(after[id].passes),
                )
            },
            |b, i, start, end, segments| {
                let id = ids[b][i];
                // One default-style MQ segment, continued across all layers.
                let bytes = after[id].bytes - before[id].bytes;
                segments.push((bytes as u32, (end - start) as u32));
            },
        );
        bio
    }

    fn segments(&self, layer: usize, cuts: &[Vec<Cut>], bodies: &mut [Vec<u8>]) -> Vec<Vec<u8>> {
        let mut segments = Vec::new();
        for &id in self.ids.iter().flatten() {
            let start = cuts[layer][id].bytes;
            let end = cuts[layer + 1][id].bytes;
            if start == end {
                continue;
            }
            let body = &mut bodies[id];
            if start == 0 && end == body.len() {
                segments.push(std::mem::take(body));
            } else {
                segments.push(body[start..end].to_vec());
            }
        }
        segments
    }

    fn price(&mut self, cuts: &[Vec<Cut>]) -> usize {
        self.reset();
        let mut count = 0;
        for layer in 0..cuts.len() - 1 {
            let mut bio = self.header(layer, cuts, true);
            bio.finish();
            count += bio.bytes;
        }
        count
    }
}

#[derive(Default, Clone, Copy)]
struct Price {
    body: usize,
    /// Segment syntax and the unary zero bit-plane values of included blocks.
    bits: usize,
}

/// Per-resolution/component tag trees and layer cuts in flat cursor order.
/// Row zero of cuts is the implicit empty prefix. The last row is live.
pub(crate) struct LayeredPackets {
    layers: usize,
    cuts: Vec<Vec<Cut>>,
    packets: Vec<Packet>,
    block_packet: Vec<usize>,
    order: Vec<(usize, usize)>,
    price: Price,
    headers: usize,
    tree_nodes: usize,
    zero: Vec<u8>,
    changed: Vec<usize>,
    undo: Vec<(usize, usize, Cut)>,
}

impl LayeredPackets {
    pub(crate) fn new(
        components: Vec<Vec<FrontierBand>>,
        order: ProgressionOrder,
        count: u16,
    ) -> Self {
        let layers = usize::from(count);
        let channels = components.len();
        // Use the single-layer constructor for block ids, packet grouping and
        // tag-tree geometry. Its LRCP order sorts the distinct (r, c) pairs.
        let mut keys: Vec<_> = components
            .iter()
            .enumerate()
            .flat_map(|(c, bands)| bands.iter().map(move |band| (band.resolution, c)))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let maximum = keys.last().map_or(0, |k| k.0);
        let order = packet_order(order, maximum, channels, count)
            .into_iter()
            .filter_map(|(l, r, c)| {
                keys.binary_search(&(r, c))
                    .ok()
                    .map(|i| (usize::from(l), i))
            })
            .collect();
        let base = FrontierPackets::new(components, ProgressionOrder::Lrcp);
        debug_assert_eq!(keys.len(), base.packets.len());
        let empty = vec![Cut::default(); base.choices.len()];
        let mut cuts = Vec::with_capacity(layers + 1);
        cuts.push(empty.clone());
        cuts.push(empty);
        Self {
            layers,
            cuts,
            price: Price::default(),
            headers: base.packets.len() * layers,
            tree_nodes: base.packet_nodes.iter().sum::<usize>() / 2,
            zero: base.block_zero,
            packets: base
                .packets
                .into_iter()
                .map(|p| Packet::new(p, layers))
                .collect(),
            block_packet: base.block_packet,
            order,
            changed: Vec::new(),
            undo: Vec::new(),
        }
    }

    /// Freeze a pass boundary. The next layer initially contributes no passes
    /// and its empty header has already been charged.
    pub(crate) fn next_layer(&mut self) {
        debug_assert!(self.cuts.len() <= self.layers);
        let index = self.cuts.len() - 1;
        self.cuts.push(self.cuts[index].clone());
    }

    fn field_bits(&self, id: usize) -> usize {
        let mut bits = 0;
        let mut lblock = 3;
        let mut prev = Cut::default();
        for row in &self.cuts[1..] {
            let next = row[id];
            if next.passes == prev.passes {
                continue;
            }
            let passes = u32::from(next.passes - prev.passes);
            let width = super::floor_log2(passes);
            let needed = usize::BITS - (next.bytes - prev.bytes).leading_zeros();
            let increment = needed.saturating_sub(lblock + width);
            lblock += increment;
            bits += super::numpasses_codeword(passes).1 + 1 + increment + lblock + width;
            prev = next;
        }
        if prev.passes == 0 {
            0
        } else {
            bits as usize + usize::from(self.zero[id])
        }
    }

    // At most one bit per inclusion node per layer in aggregate. Each 0
    // raises the node's lower bound, and an included leaf uses a single flag
    // for later layers. Each zero-plane node terminates at most once.
    fn bound(&self, price: Price) -> usize {
        let active = self.cuts.len() - 1;
        super::payload_bound(
            price.body,
            self.tree_nodes.saturating_mul(active + 1),
            0,
            price.bits,
            active * self.packets.len(),
            self.headers_count(),
        )
        .unwrap_or(usize::MAX)
    }

    fn headers_count(&self) -> usize {
        self.layers * self.packets.len()
    }

    fn propose(
        &mut self,
        changes: &[(usize, BlockChoice)],
        cursors: &[BlockCursor<'_>],
    ) -> Option<Price> {
        let active = self.cuts.len() - 1;
        let mut price = self.price;
        for &(id, choice) in changes {
            let previous = self.cuts[active][id];
            if choice.passes <= previous.passes
                || !choice.is_valid()
                || choice.bytes > u32::MAX as usize
            {
                return None;
            }
            let projection = cursors[id].layer_projection(choice.passes)?;
            let continuation = u32::try_from(projection.continuation).ok()?;
            price.body = price
                .body
                .checked_sub(previous.bytes)?
                .checked_add(choice.bytes)?;
            price.bits = price.bits.checked_sub(self.field_bits(id))?;
            for layer in 1..active {
                let old = self.cuts[layer][id];
                let bytes = projection.prefix_end(old.continuation as usize);
                if bytes != old.bytes {
                    self.undo.push((layer, id, old));
                    self.cuts[layer][id].bytes = bytes;
                }
            }
            self.undo.push((active, id, previous));
            self.cuts[active][id] = Cut {
                bytes: choice.bytes,
                passes: choice.passes,
                continuation,
            };
            let index = self.block_packet[id];
            price.bits = price.bits.checked_add(self.field_bits(id))?;
            if !self.packets[index].dirty {
                self.packets[index].dirty = true;
                self.changed.push(index);
            }
        }
        Some(price)
    }

    fn price_headers(&mut self) -> usize {
        let future = self.layers + 1 - self.cuts.len();
        let mut total = self.headers;
        for &i in &self.changed {
            let packet = &mut self.packets[i];
            packet.proposed = packet.price(&self.cuts) + future;
            total = total - packet.header_bytes + packet.proposed;
        }
        total
    }

    fn commit_headers(&mut self, headers: usize) {
        for index in self.changed.drain(..) {
            let packet = &mut self.packets[index];
            packet.dirty = false;
            packet.header_bytes = packet.proposed;
        }
        self.headers = headers;
    }

    fn fits(&mut self, price: Price, cap: usize) -> bool {
        #[cfg(test)]
        assert!(
            price.body + self.price_headers() <= self.bound(price),
            "progressive header reserve must dominate every offer"
        );
        if self.bound(price) <= cap {
            return true;
        }
        if price.body.saturating_add(self.headers_count()) > cap {
            return false;
        }
        let headers = self.price_headers();
        if headers > cap - price.body {
            return false;
        }
        self.commit_headers(headers);
        true
    }

    /// The stored selector interprets ratio targets after subtracting the
    /// header cost of the final selection as a single layer. Count those
    /// fields directly, without assembling a temporary tile-part.
    pub(crate) fn single_header_bytes(&mut self, counts: &[u16], bodies: &[Vec<u8>]) -> usize {
        debug_assert_eq!(self.cuts.len(), 2);
        for (id, cut) in self.cuts[1].iter_mut().enumerate() {
            cut.passes = counts[id];
            cut.bytes = bodies[id].len();
        }
        self.packets.iter_mut().map(|p| p.price(&self.cuts)).sum()
    }

    /// Geometric layers aim at fractions of the actual body. Scheduling
    /// against the requested cap can miss the halfway point by more than
    /// 1/16 of the body once the unused budget exceeds 1/8 of that body.
    pub(crate) fn needs_body_split(&mut self, cap: usize) -> bool {
        self.price.body != 0 && cap.saturating_sub(self.payload_len()) > self.price.body / 8
    }

    /// Split the retained codewords at nested pass counts. When the
    /// selection has a hard cap, keep the original cuts until the new
    /// headers are priced. Neither alternative changes the final bodies.
    pub(crate) fn finish_captured(
        mut self,
        counts: &[Vec<u16>],
        captures: &[Vec<CapturedPass>],
        bodies: Vec<Vec<u8>>,
        cap: Option<usize>,
    ) -> Result<TilePartPayload> {
        let original = cap.map(|limit| (limit, self.payload_len(), std::mem::take(&mut self.cuts)));
        self.cuts
            .resize_with(self.layers + 1, || vec![Cut::default(); bodies.len()]);
        for (layer, selected) in counts.iter().enumerate() {
            for (id, &passes) in selected.iter().enumerate() {
                let cut = if passes == 0 {
                    Cut::default()
                } else {
                    let pass = captures[id][usize::from(passes) - 1];
                    let previous = self.cuts[layer][id].bytes;
                    Cut {
                        passes,
                        bytes: pass.conservative_prefix_end(&bodies[id], previous),
                        continuation: pass.position + MQ_PASS_PENDING_BYTES as u32,
                    }
                };
                self.cuts[layer + 1][id] = cut;
            }
        }
        let price = original.map(|(limit, previous, cuts)| {
            let headers: usize = self.packets.iter_mut().map(|p| p.price(&self.cuts)).sum();
            let total = headers + self.price.body;
            if total <= limit {
                total
            } else {
                self.cuts = cuts;
                previous
            }
        });
        self.emit(bodies, price)
    }

    pub(crate) fn finish(mut self, bodies: Vec<Vec<u8>>) -> Result<TilePartPayload> {
        let price = self.payload_len();
        self.emit(bodies, Some(price))
    }

    /// Serialize in progression order once, using the same layer fields as
    /// the count-only writer. A codeword shared by two layers is split only
    /// here. Unsliced codewords move directly into the output.
    fn emit(mut self, mut bodies: Vec<Vec<u8>>, price: Option<usize>) -> Result<TilePartPayload> {
        if self.cuts.len() != self.layers + 1 || bodies.len() != self.block_packet.len() {
            return Err(Jp2LamError::EncodeFailed(
                "incomplete progressive allocation".into(),
            ));
        }
        for (id, body) in bodies.iter().enumerate() {
            if body.len() != self.cuts[self.layers][id].bytes {
                return Err(Jp2LamError::EncodeFailed(
                    "progressive codeword length mismatch".into(),
                ));
            }
            for row in &self.cuts[1..self.layers] {
                let cut = row[id];
                let mut end = body.len().min(cut.continuation as usize);
                if end != 0 && end < body.len() && body[end - 1] == 0xff {
                    end += 1;
                }
                if cut.bytes != end {
                    return Err(Jp2LamError::EncodeFailed(
                        "progressive continuation length mismatch".into(),
                    ));
                }
            }
        }
        for packet in &mut self.packets {
            packet.reset();
        }
        let mut builder = PacketSequenceBuilder::new();
        for (layer, index) in self.order {
            let packet = &mut self.packets[index];
            let header = packet.header(layer, &self.cuts, false).flush();
            validate_header_stuffing(&header)?;
            let segments = packet.segments(layer, &self.cuts, &mut bodies);
            builder = builder.push_header_body_segments(header, segments);
        }
        let payload = builder.finish_payload();
        if let Some(total) = price
            && payload.byte_len() != total
        {
            return Err(Jp2LamError::EncodeFailed(format!(
                "progressive payload {} differs from price {}",
                payload.byte_len(),
                total
            )));
        }
        Ok(payload)
    }
}

impl PacketBudget for LayeredPackets {
    fn room_for(&mut self, cap: usize, predicted: f64) -> bool {
        // The bound spans several layers, and can be loose near a layer
        // boundary. Only recount if a planned group depends on that slack.
        cap.saturating_sub(self.payload_upper_bound()) as f64 >= predicted
            || cap.saturating_sub(self.payload_len()) as f64 >= predicted
    }

    fn payload_len(&mut self) -> usize {
        if !self.changed.is_empty() {
            let headers = self.price_headers();
            self.commit_headers(headers);
        }
        let exact = self.headers + self.price.body;
        debug_assert!(exact <= self.bound(self.price));
        exact
    }

    fn payload_upper_bound(&self) -> usize {
        if self.changed.is_empty() {
            self.headers + self.price.body
        } else {
            self.bound(self.price)
        }
    }

    fn accept(
        &mut self,
        changes: &[(usize, BlockChoice)],
        cursors: &[BlockCursor<'_>],
        cap: usize,
    ) -> bool {
        if let Some(price) = self
            .propose(changes, cursors)
            .filter(|&p| self.fits(p, cap))
        {
            self.price = price;
            self.undo.clear();
            true
        } else {
            for (layer, id, old) in self.undo.drain(..).rev() {
                self.cuts[layer][id] = old;
            }
            false
        }
    }
}
