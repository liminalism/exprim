use crate::encode::block_store::{
    SharedEncodedBlockStore, StoredBand, StoredCodeBlock, StoredTier1Layout,
};
use crate::encode::profile_enter;
use crate::error::{Jp2LamError, Result};
use crate::plan::ProgressionOrder;
use crate::t2::{PacketSequenceBuilder, StoredPacket, StoredPayloadRange, TilePartPayload};

use super::t1::{NativeEncodedTier1Band, NativeEncodedTier1Layout, NativeTier1SelectionLayout};

pub(super) mod frontier;
pub(super) use frontier::LayeredPackets;
#[allow(unused_imports)]
pub(super) use frontier::{BlockChoice, FrontierBand, FrontierPackets};

/// A selection is committed to the cursors only when every affected packet
/// fits. Progressive packets also need the cursor's continuation bytes.
pub(super) trait PacketBudget {
    fn payload_len(&mut self) -> usize;
    fn payload_upper_bound(&self) -> usize;
    /// Is there room to open a speculative group? Single-layer scheduling
    /// has always used the conservative reserve for this heuristic.
    fn room_for(&mut self, cap: usize, predicted: f64) -> bool {
        cap.saturating_sub(self.payload_upper_bound()) as f64 >= predicted
    }

    fn accept(
        &mut self,
        changes: &[(usize, BlockChoice)],
        cursors: &[super::t1::cursor::BlockCursor<'_>],
        cap: usize,
    ) -> bool;
}

impl PacketBudget for FrontierPackets {
    fn payload_len(&mut self) -> usize {
        self.payload_len()
    }

    fn payload_upper_bound(&self) -> usize {
        self.payload_upper_bound()
    }

    fn accept(
        &mut self,
        changes: &[(usize, BlockChoice)],
        _cursors: &[super::t1::cursor::BlockCursor<'_>],
        cap: usize,
    ) -> bool {
        match changes {
            &[(id, choice)] => self.try_set(id, choice, cap),
            _ => self.try_batch(changes, cap),
        }
    }
}

/// Part of the legacy pipeline superseded by `TilePartPayload`-direct
/// building; kept under `#[cfg(test)]` — see `native::layout`'s module doc
/// comment.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativePacket {
    pub resolution: u8,
    pub codeblock_count: usize,
    pub pass_count: usize,
    pub header: Vec<u8>,
    pub body: Vec<u8>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativePacketSequence {
    pub packets: Vec<NativePacket>,
}

// ---------------------------------------------------------------------------
// BIO — big-endian bit writer for packet headers (ISO 15444-1 §B.2)
// ---------------------------------------------------------------------------

struct PacketBio {
    count_only: bool,
    bytes: usize,
    buf: Vec<u8>,
    reg: u32,
    ct: u32,
}

impl PacketBio {
    fn new() -> Self {
        Self {
            count_only: false,
            bytes: 0,
            buf: Vec::new(),
            reg: 0,
            ct: 8,
        }
    }

    fn byteout(&mut self) {
        self.reg = (self.reg << 8) & 0xffff;
        self.ct = if self.reg == 0xff00 { 7 } else { 8 };
        self.bytes += 1;
        if !self.count_only {
            self.buf.push((self.reg >> 8) as u8);
        }
    }

    fn putbit(&mut self, b: u32) {
        if self.ct == 0 {
            self.byteout();
        }
        self.ct -= 1;
        self.reg |= b << self.ct;
    }

    fn write_bits(&mut self, v: u32, n: u32) {
        for i in (0..n as i32).rev() {
            self.putbit((v >> i) & 1);
        }
    }

    fn finish(&mut self) {
        self.byteout();
        if self.ct == 7 {
            self.byteout();
        }
    }

    fn flush(mut self) -> Vec<u8> {
        self.finish();
        self.buf
    }
}

// ---------------------------------------------------------------------------
// Tag tree — hierarchical min-value coder (ISO 15444-1 §B.10.2)
// ---------------------------------------------------------------------------

const TGT_NO_PARENT: u32 = u32::MAX;

#[derive(Clone)]
struct TgtNode {
    parent: u32,
    value: i32,
    low: i32,
    known: u8,
}

struct TagTree {
    nodes: Vec<TgtNode>,
}

impl TagTree {
    fn new(numleafsh: usize, numleafsv: usize) -> Self {
        let mut nplh = [0i32; 32];
        let mut nplv = [0i32; 32];
        let mut numlvls = 0usize;
        let mut numnodes = 0usize;
        nplh[0] = numleafsh as i32;
        nplv[0] = numleafsv as i32;
        loop {
            let n = (nplh[numlvls] * nplv[numlvls]) as usize;
            nplh[numlvls + 1] = (nplh[numlvls] + 1) / 2;
            nplv[numlvls + 1] = (nplv[numlvls] + 1) / 2;
            numnodes += n;
            numlvls += 1;
            if n <= 1 {
                break;
            }
        }
        let default_node = TgtNode {
            parent: TGT_NO_PARENT,
            value: 999,
            low: 0,
            known: 0,
        };
        let mut nodes = vec![default_node; numnodes];
        Self::link_parents(&mut nodes, numleafsh, numleafsv, numlvls, &nplh, &nplv);
        Self { nodes }
    }

    fn link_parents(
        nodes: &mut [TgtNode],
        numleafsh: usize,
        numleafsv: usize,
        numlvls: usize,
        nplh: &[i32; 32],
        nplv: &[i32; 32],
    ) {
        let mut node_idx = 0usize;
        let mut l_parent_idx = numleafsh * numleafsv;
        let mut l_parent_idx0 = l_parent_idx;
        for i in 0..numlvls.saturating_sub(1) {
            let mut j = 0i32;
            while j < nplv[i] {
                Self::link_row(nodes, &mut node_idx, &mut l_parent_idx, nplh[i]);
                if j & 1 != 0 || j == nplv[i] - 1 {
                    l_parent_idx0 = l_parent_idx;
                } else {
                    l_parent_idx = l_parent_idx0;
                    l_parent_idx0 = l_parent_idx0 + nplh[i] as usize;
                }
                j += 1;
            }
        }
        if node_idx < nodes.len() {
            nodes[node_idx].parent = TGT_NO_PARENT;
        }
    }

    /// Points one row of `width` nodes, starting at `*node_idx`, at their
    /// parents: each run of two horizontal siblings shares one parent,
    /// starting at `*l_parent_idx`.
    fn link_row(nodes: &mut [TgtNode], node_idx: &mut usize, l_parent_idx: &mut usize, width: i32) {
        let mut k = width;
        loop {
            k -= 1;
            if k < 0 {
                break;
            }
            nodes[*node_idx].parent = *l_parent_idx as u32;
            *node_idx += 1;
            k -= 1;
            if k >= 0 {
                nodes[*node_idx].parent = *l_parent_idx as u32;
                *node_idx += 1;
            }
            *l_parent_idx += 1;
        }
    }

    fn reset(&mut self) {
        for node in &mut self.nodes {
            node.value = 999;
            node.low = 0;
            node.known = 0;
        }
    }

    fn set_value(&mut self, leafno: usize, value: i32) {
        let mut idx = leafno;
        loop {
            let node = &mut self.nodes[idx];
            if node.value <= value {
                break;
            }
            node.value = value;
            if node.parent == TGT_NO_PARENT {
                break;
            }
            idx = node.parent as usize;
        }
    }

    fn encode(&mut self, bio: &mut PacketBio, leafno: usize, threshold: i32) {
        let mut stk = [0usize; 32];
        let mut depth = 0usize;
        let mut node_idx = leafno;
        while self.nodes[node_idx].parent != TGT_NO_PARENT {
            stk[depth] = node_idx;
            depth += 1;
            node_idx = self.nodes[node_idx].parent as usize;
        }
        let mut low = 0i32;
        loop {
            low = Self::encode_node(&mut self.nodes[node_idx], bio, low, threshold);
            if depth == 0 {
                break;
            }
            depth -= 1;
            node_idx = stk[depth];
        }
    }

    /// Annex B.10.2 step for one node on the root-to-leaf path: writes a 0
    /// for every value below the node's, then the terminating 1 once, until
    /// `threshold`, starting from the larger of `low` and the node's stored
    /// lower bound. Returns the lower bound to carry to the child.
    fn encode_node(node: &mut TgtNode, bio: &mut PacketBio, mut low: i32, threshold: i32) -> i32 {
        if low > node.low {
            node.low = low;
        } else {
            low = node.low;
        }
        while low < threshold {
            if low < node.value {
                bio.putbit(0);
                low += 1;
                continue;
            }
            if node.known == 0 {
                bio.putbit(1);
                node.known = 1;
            }
            break;
        }
        node.low = low;
        low
    }
}

// ---------------------------------------------------------------------------
// Pass-count and comma-code helpers (ISO 15444-1 §B.10.6)
// ---------------------------------------------------------------------------

fn floor_log2(v: u32) -> u32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() }
}

fn numpasses_codeword(numpasses: u32) -> (u32, u32) {
    // ISO/IEC 15444-1 Annex B.10.6, Table B-4.
    if numpasses == 1 {
        (0, 1)
    } else if numpasses == 2 {
        (0b10, 2)
    } else if numpasses <= 5 {
        (0xc | (numpasses - 3), 4)
    } else if numpasses <= 36 {
        (0x1e0 | (numpasses - 6), 9)
    } else if numpasses <= 164 {
        (0xff80 | (numpasses - 37), 16)
    } else {
        // Clamp at maximum supported pass count.
        (0xff80 | (164 - 37), 16)
    }
}

fn put_numpasses(bio: &mut PacketBio, numpasses: u32) {
    let (codeword, width) = numpasses_codeword(numpasses);
    bio.write_bits(codeword, width);
}

fn put_commacode(bio: &mut PacketBio, n: u32) {
    for _ in 0..n {
        bio.putbit(1);
    }
    bio.putbit(0);
}

fn codeblock_segments(passes: &[super::t1::NativeEncodedTier1Pass]) -> Vec<(u32, u32)> {
    let mut segments = Vec::new();
    append_segments(&mut segments, passes);
    segments
}

fn append_segments(segments: &mut Vec<(u32, u32)>, passes: &[super::t1::NativeEncodedTier1Pass]) {
    let mut seg_len = 0u32;
    let mut seg_nump = 0u32;

    if passes.is_empty() {
        return;
    }

    let last = passes.len() - 1;
    for (passno, pass) in passes.iter().enumerate() {
        seg_nump += 1;
        seg_len += pass.length as u32;
        let boundary = pass.is_terminated || passno == last;
        if boundary {
            segments.push((seg_len, seg_nump));
            seg_len = 0;
            seg_nump = 0;
        }
    }
}

fn length_increment(numlenbits: u32, segments: &[(u32, u32)]) -> u32 {
    segments.iter().fold(0, |increment, &(seg_len, seg_nump)| {
        if seg_len == 0 {
            return increment;
        }
        let needed = floor_log2(seg_len) + 1;
        let have = numlenbits + floor_log2(seg_nump);
        increment.max(needed.saturating_sub(have))
    })
}

fn selected_pass_count(
    block: &super::t1::NativeEncodedTier1CodeBlock,
    selected_band: Option<&super::t1::NativeTier1SelectionBand>,
    block_index: usize,
) -> usize {
    selected_band
        .and_then(|band| band.selected_passes.get(block_index).copied())
        .map(usize::from)
        .unwrap_or(block.passes.len())
        .min(block.passes.len())
}

// ---------------------------------------------------------------------------
// Per-band codeblock count helpers
// ---------------------------------------------------------------------------

/// The first block can be clipped on either axis (Annex B.7). Count
/// the first row in raster order to size the packet's tag trees.
fn block_grid_dims<T>(blocks: &[T], y: impl Fn(&T) -> usize) -> (usize, usize) {
    let Some(first) = blocks.first() else {
        return (0, 0);
    };
    let y0 = y(first);
    let cols = blocks.iter().take_while(|b| y(b) == y0).count();
    (cols, blocks.len() / cols)
}

// ---------------------------------------------------------------------------
// Real ISO 15444-1 packet header encoder
// ---------------------------------------------------------------------------

/// Build one full LRCP packet header for a single (layer, resolution,
/// component, precinct). `bands` are listed in codestream order (LL for the
/// lowest resolution; HL/LH/HH for detail resolutions).
fn build_packet_header(
    bands: &[&NativeEncodedTier1Band],
    selected_bands: Option<&[&super::t1::NativeTier1SelectionBand]>,
) -> Vec<u8> {
    let mut bio = PacketBio::new();
    let packet_has_data = bands.iter().enumerate().any(|(band_index, band)| {
        let selected_band = selected_bands.and_then(|bands| bands.get(band_index).copied());
        band.blocks
            .iter()
            .enumerate()
            .any(|(block_index, block)| selected_pass_count(block, selected_band, block_index) > 0)
    });
    if !packet_has_data {
        bio.putbit(0);
        let header = bio.flush();
        crate::encode::counters::record_packet_header(header.len());
        return header;
    }

    bio.putbit(1);

    for (band_index, band) in bands.iter().enumerate() {
        let selected_band = selected_bands.and_then(|bands| bands.get(band_index).copied());
        let n = band.blocks.len();
        if n == 0 {
            continue;
        }

        let (cx, cy) = block_grid_dims(&band.blocks, |b| b.y0);
        let mut incltree = TagTree::new(cx.max(1), cy.max(1));
        let mut imsbtree = TagTree::new(cx.max(1), cy.max(1));
        incltree.reset();
        imsbtree.reset();

        for (cblkno, cblk) in band.blocks.iter().enumerate() {
            imsbtree.set_value(cblkno, cblk.zero_bitplanes as i32);
            if selected_pass_count(cblk, selected_band, cblkno) > 0 {
                incltree.set_value(cblkno, 0);
            }
        }

        let mut numlenbits_per_block: Vec<u32> = vec![3; n];

        for (cblkno, cblk) in band.blocks.iter().enumerate() {
            incltree.encode(&mut bio, cblkno, 1);

            let selected_count = selected_pass_count(cblk, selected_band, cblkno);
            if selected_count == 0 {
                continue;
            }

            imsbtree.encode(&mut bio, cblkno, 999);

            let selected_passes = &cblk.passes[..selected_count];
            let numpasses = selected_passes.len() as u32;
            put_numpasses(&mut bio, numpasses);

            let numlenbits = numlenbits_per_block[cblkno];

            // ISO/IEC 15444-1 Annex B.10.7 applies one Lblock increment at the
            // start of the sequence, sized for the largest segment in the packet.
            let segments = codeblock_segments(selected_passes);
            let increment = length_increment(numlenbits, &segments);

            put_commacode(&mut bio, increment);
            numlenbits_per_block[cblkno] = numlenbits + increment;

            let numlenbits_final = numlenbits_per_block[cblkno];
            for (seg_len, seg_nump) in segments {
                let bits = numlenbits_final + floor_log2(seg_nump);
                bio.write_bits(seg_len, bits);
            }
        }
    }

    let header = bio.flush();
    crate::encode::counters::record_packet_header(header.len());
    header
}

// ---------------------------------------------------------------------------
// Packet body: concatenated pass bytes per codeblock
// ---------------------------------------------------------------------------

#[cfg(test)]
fn build_packet_body(
    band: &NativeEncodedTier1Band,
    selected_band: Option<&super::t1::NativeTier1SelectionBand>,
) -> Vec<u8> {
    let mut body = Vec::new();
    for (cblkno, cblk) in band.blocks.iter().enumerate() {
        let selected_count = selected_pass_count(cblk, selected_band, cblkno);
        if selected_count > 0 {
            let last_pass = &cblk.passes[selected_count - 1];
            let selected_len = last_pass.cumulative_length.min(cblk.payload.len());
            body.extend_from_slice(&cblk.payload[..selected_len]);
        }
    }
    body
}

// ---------------------------------------------------------------------------
// Resolution-level packet grouping
// ---------------------------------------------------------------------------

/// `(layer, resolution, component)` triples in the order one tile's packets
/// are written (Annex B.12).
///
/// The encoder emits one precinct per subband, so the position loop of
/// B.12.1.3-B.12.1.5 visits a single position (the tile origin, where every
/// resolution's only precinct starts). What remains is the nesting of layer,
/// resolution and component: LRCP, RLCP and RPCL are resolution-major over
/// component and differ in where the layer loop sits; PCRL and CPRL are
/// component-major with the layer loop innermost.
pub(crate) fn packet_order(
    order: ProgressionOrder,
    max_resolution: u8,
    component_count: usize,
    layers: u16,
) -> Vec<(u16, u8, usize)> {
    let resolution_count = usize::from(max_resolution) + 1;
    let layer_count = usize::from(layers);
    let mut packets = Vec::with_capacity(resolution_count * component_count * layer_count);
    // Each index is below its axis' extent, so the narrowing casts are exact.
    match order {
        ProgressionOrder::Lrcp => push_loop_nest(
            &mut packets,
            [layer_count, resolution_count, component_count],
            |l, r, c| (l as u16, r as u8, c),
        ),
        ProgressionOrder::Rlcp => push_loop_nest(
            &mut packets,
            [resolution_count, layer_count, component_count],
            |r, l, c| (l as u16, r as u8, c),
        ),
        ProgressionOrder::Rpcl => push_loop_nest(
            &mut packets,
            [resolution_count, component_count, layer_count],
            |r, c, l| (l as u16, r as u8, c),
        ),
        ProgressionOrder::Pcrl | ProgressionOrder::Cprl => push_loop_nest(
            &mut packets,
            [component_count, resolution_count, layer_count],
            |c, r, l| (l as u16, r as u8, c),
        ),
    }
    packets
}

/// Appends one entry per iteration of three nested loops with the given
/// extents, outermost first; `triple` maps the loop indices, in the same
/// order, to `(layer, resolution, component)`.
fn push_loop_nest(
    packets: &mut Vec<(u16, u8, usize)>,
    [outer, middle, inner]: [usize; 3],
    triple: impl Fn(usize, usize, usize) -> (u16, u8, usize),
) {
    for a in 0..outer {
        for b in 0..middle {
            for c in 0..inner {
                packets.push(triple(a, b, c));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Layered packet headers (ISO 15444-1 B.10, state carried across layers)
// ---------------------------------------------------------------------------

/// What a packet header needs to know about one code-block.
#[derive(Clone, Copy)]
struct HeaderBlock<'a> {
    y0: usize,
    zero_bitplanes: u8,
    passes: &'a [super::t1::NativeEncodedTier1Pass],
}

impl<'a> From<&'a StoredCodeBlock> for HeaderBlock<'a> {
    fn from(block: &'a StoredCodeBlock) -> Self {
        Self {
            y0: block.y0,
            zero_bitplanes: block.zero_bitplanes,
            passes: &block.passes,
        }
    }
}

/// Per-code-block header state that persists from one layer's packet to the
/// next for the same (resolution, component, precinct): whether the block has
/// been included yet (B.10.4) and its current `Lblock` (B.10.7.1).
#[derive(Clone, Copy)]
struct BlockHeaderState {
    included: bool,
    lblock: u32,
}

impl BlockHeaderState {
    const INITIAL: Self = Self {
        included: false,
        lblock: 3,
    };
}

struct BandHeaderState {
    inclusion: TagTree,
    zero_bitplanes: TagTree,
    blocks: Vec<BlockHeaderState>,
}

impl BandHeaderState {
    fn reset(&mut self) {
        self.inclusion.reset();
        for node in &mut self.zero_bitplanes.nodes {
            node.low = 0;
            node.known = 0;
        }
        self.blocks.fill(BlockHeaderState::INITIAL);
    }
}

/// Header state for every band of one (resolution, component) packet, in the
/// band order the packets use.
pub(crate) struct PacketHeaderState {
    segments: Vec<(u32, u32)>,
    bands: Vec<BandHeaderState>,
}

impl PacketHeaderState {
    fn new(bands: &[Vec<HeaderBlock<'_>>]) -> Self {
        Self {
            segments: Vec::with_capacity(
                bands
                    .iter()
                    .flatten()
                    .map(|b| b.passes.len())
                    .max()
                    .unwrap_or(0),
            ),
            bands: bands
                .iter()
                .map(|blocks| {
                    let (cx, cy) = block_grid_dims(blocks, |b| b.y0);
                    let mut inclusion = TagTree::new(cx.max(1), cy.max(1));
                    let mut zero_bitplanes = TagTree::new(cx.max(1), cy.max(1));
                    inclusion.reset();
                    zero_bitplanes.reset();
                    for (index, block) in blocks.iter().enumerate() {
                        zero_bitplanes.set_value(index, i32::from(block.zero_bitplanes));
                    }
                    BandHeaderState {
                        inclusion,
                        zero_bitplanes,
                        blocks: vec![BlockHeaderState::INITIAL; blocks.len()],
                    }
                })
                .collect(),
        }
    }
}

/// One layer's packet header for a (resolution, component) packet. `bands`
/// lists each band's blocks; `starts[b][i]..ends[b][i]` are the passes block
/// `i` of band `b` contributes to this layer (cumulative counts, so `starts`
/// is the previous layer's `ends`). `state` carries inclusion and `Lblock`
/// across layers and must be the same object for every layer of this packet.
fn build_layer_packet_header(
    bands: &[Vec<HeaderBlock<'_>>],
    starts: &[&[u16]],
    ends: &[&[u16]],
    layer: u16,
    state: &mut PacketHeaderState,
) -> Vec<u8> {
    let mut bio = PacketBio::new();
    let packet_has_data = starts
        .iter()
        .zip(ends)
        .any(|(start, end)| start.iter().zip(end.iter()).any(|(s, e)| e > s));
    if !packet_has_data {
        bio.putbit(0);
        let header = bio.flush();
        crate::encode::counters::record_packet_header(header.len());
        return header;
    }

    write_layer_header(&mut bio, bands, layer, state, |band_index, index, block| {
        let start = usize::from(starts[band_index][index]).min(block.passes.len());
        let end = usize::from(ends[band_index][index])
            .min(block.passes.len())
            .max(start);
        (start, end)
    });
    let header = bio.flush();
    crate::encode::counters::record_packet_header(header.len());
    header
}

/// Header trees persist across probes, but their coding state starts fresh
/// for every candidate. Packet order cannot affect a single layer's length.
pub(super) struct SingleLayerProbe<'a> {
    packets: Vec<ProbePacket<'a>>,
}

struct ProbePacket<'a> {
    bands: Vec<Vec<HeaderBlock<'a>>>,
    offsets: Vec<usize>,
    state: PacketHeaderState,
}

impl<'a> SingleLayerProbe<'a> {
    pub(super) fn new(layouts: impl Iterator<Item = &'a StoredTier1Layout>) -> Self {
        let mut packets = Vec::new();
        let mut offset = 0;
        for layout in layouts {
            let mut groups = std::collections::BTreeMap::<u8, (Vec<_>, Vec<_>)>::new();
            for band in &layout.bands {
                let (bands, offsets) = groups.entry(band.resolution).or_default();
                offsets.push(offset);
                offset += band.blocks.len();
                bands.push(band.blocks.iter().map(HeaderBlock::from).collect());
            }
            for (bands, offsets) in groups.into_values() {
                packets.push(ProbePacket {
                    state: PacketHeaderState::new(&bands),
                    bands,
                    offsets,
                });
            }
        }
        Self { packets }
    }

    pub(super) fn payload_len(&mut self, selected: &[u16]) -> usize {
        self.packets
            .iter_mut()
            .map(|packet| packet.len(selected))
            .sum()
    }
}

impl ProbePacket<'_> {
    fn len(&mut self, selected: &[u16]) -> usize {
        let mut body = 0;
        for ((blocks, &offset), state) in self
            .bands
            .iter()
            .zip(&self.offsets)
            .zip(&mut self.state.bands)
        {
            state.reset();
            for (i, block) in blocks.iter().enumerate() {
                let n = usize::from(selected[offset + i]).min(block.passes.len());
                if n != 0 {
                    body += block.passes[n - 1].cumulative_length;
                }
            }
        }
        if body == 0 {
            return 1;
        }
        let mut bio = PacketBio::new();
        bio.count_only = true;
        write_layer_header(
            &mut bio,
            &self.bands,
            0,
            &mut self.state,
            |band, index, block| {
                let end = usize::from(selected[self.offsets[band] + index]).min(block.passes.len());
                // The materializer drops prefixes which have no coded bytes.
                if end == 0 || block.passes[end - 1].cumulative_length == 0 {
                    (0, 0)
                } else {
                    (0, end)
                }
            },
        );
        bio.finish();
        body + bio.bytes
    }
}

fn write_layer_header(
    bio: &mut PacketBio,
    bands: &[Vec<HeaderBlock<'_>>],
    layer: u16,
    state: &mut PacketHeaderState,
    range: impl Fn(usize, usize, &HeaderBlock<'_>) -> (usize, usize),
) {
    write_layer_fields(
        bio,
        layer,
        state,
        |b, i| range(b, i, &bands[b][i]),
        |b, i, start, end, segments| {
            append_segments(segments, &bands[b][i].passes[start..end]);
        },
    );
}

/// Shared B.10 syntax for stored pass tables and live single-segment cuts.
/// The caller supplies only pass ranges and the lengths of their segments.
fn write_layer_fields(
    bio: &mut PacketBio,
    layer: u16,
    state: &mut PacketHeaderState,
    range: impl Fn(usize, usize) -> (usize, usize),
    lengths: impl Fn(usize, usize, usize, usize, &mut Vec<(u32, u32)>),
) {
    bio.putbit(1);
    for (band_index, band_state) in state.bands.iter_mut().enumerate() {
        // Every block first included in this layer must be in the inclusion
        // tag tree before any block of the band is coded: a parent node's
        // value is the minimum over its subtree, and the first leaf coded
        // under it commits that value to the stream (B.10.2).
        for index in 0..band_state.blocks.len() {
            let (start, end) = range(band_index, index);
            if !band_state.blocks[index].included && end > start {
                band_state.inclusion.set_value(index, i32::from(layer));
            }
        }

        for index in 0..band_state.blocks.len() {
            let (start, end) = range(band_index, index);
            let new_passes = end - start;
            let block_state = &mut band_state.blocks[index];

            // B.10.4: first inclusion is tag-tree coded against the layer
            // threshold; later inclusion is a single bit.
            if block_state.included {
                bio.putbit(u32::from(new_passes > 0));
            } else {
                band_state
                    .inclusion
                    .encode(bio, index, i32::from(layer) + 1);
            }
            if new_passes == 0 {
                continue;
            }
            if !block_state.included {
                // B.10.5: zero bit-planes, only with the first inclusion.
                band_state.zero_bitplanes.encode(bio, index, 999);
                block_state.included = true;
            }

            put_numpasses(bio, new_passes as u32);

            // B.10.7: one Lblock increment for the layer, sized for the
            // largest codeword segment it carries, then one length per segment.
            let segments = &mut state.segments;
            segments.clear();
            lengths(band_index, index, start, end, segments);
            let increment = length_increment(block_state.lblock, segments);
            put_commacode(bio, increment);
            block_state.lblock += increment;
            for &(seg_len, seg_nump) in segments.iter() {
                bio.write_bits(seg_len, block_state.lblock + floor_log2(seg_nump));
            }
        }
    }
}

/// The tile-0 convenience wrappers that used to sit here
/// (`build_packet_sequence`, `_for_components`, `_for_components_with_selections`)
/// had no caller anywhere, including tests, and were deleted. This function
/// itself is `#[cfg(test)]`-gated because it's part of the legacy pipeline
/// (see `native::layout`'s module doc comment) but does have direct test
/// coverage below.
#[cfg(test)]
pub(crate) fn build_packet_sequence_for_tile_components_with_selections(
    tile_index: u16,
    layouts: &[NativeEncodedTier1Layout],
    selections: Option<&[NativeTier1SelectionLayout]>,
) -> Result<NativePacketSequence> {
    let _p = profile_enter("build_packet_sequence_for_components");
    validate_layouts_for_tile(tile_index, layouts)?;
    if let Some(selections) = selections {
        if selections.len() != layouts.len() {
            return Err(Jp2LamError::EncodeFailed(format!(
                "component selection count {} does not match layout count {}",
                selections.len(),
                layouts.len()
            )));
        }
    }
    let max_resolution = layouts
        .iter()
        .flat_map(|component| component.bands.iter().map(|band| band.resolution))
        .max()
        .unwrap_or(0);

    let mut packets = Vec::new();

    for resolution in 0..=max_resolution {
        // LRCP ordering with one tile and one precinct still emits packets per
        // component at each resolution (L=0 fixed): (R,C).
        for (component_index, component) in layouts.iter().enumerate() {
            let selection = selections.and_then(|all| all.get(component_index));
            if let Some(packet) = build_component_packet(resolution, component, selection) {
                packets.push(packet);
            }
        }
    }

    Ok(NativePacketSequence { packets })
}

/// The single-layer packet of one component at one resolution, or `None`
/// when the component has no band there.
#[cfg(test)]
fn build_component_packet(
    resolution: u8,
    component: &NativeEncodedTier1Layout,
    selection: Option<&NativeTier1SelectionLayout>,
) -> Option<NativePacket> {
    let bands: Vec<&NativeEncodedTier1Band> = component
        .bands
        .iter()
        .filter(|b| b.resolution == resolution)
        .collect();
    let selected_bands: Option<Vec<_>> = selection.map(|selection| {
        selection
            .bands
            .iter()
            .filter(|b| b.resolution == resolution)
            .collect::<Vec<_>>()
    });

    if bands.is_empty() {
        return None;
    }

    let header = build_packet_header(&bands, selected_bands.as_deref());
    let mut body = Vec::new();
    let mut codeblock_count = 0usize;
    let mut pass_count = 0usize;
    for (band_index, band) in bands.iter().enumerate() {
        let selected_band = selected_bands
            .as_ref()
            .and_then(|bands| bands.get(band_index).copied());
        body.extend_from_slice(&build_packet_body(band, selected_band));
        codeblock_count += band.blocks.len();
        pass_count += band
            .blocks
            .iter()
            .enumerate()
            .map(|(block_index, block)| selected_pass_count(block, selected_band, block_index))
            .sum::<usize>();
    }

    Some(NativePacket {
        resolution,
        codeblock_count,
        pass_count,
        header,
        body,
    })
}

/// Single-component convenience wrapper for tile 0. Only exercised by
/// tests; production always encodes multiple components together via
/// [`build_tile_part_payload_for_tile_components_owned`].
#[cfg(test)]
pub(crate) fn build_tile_part_payload(
    layout: &NativeEncodedTier1Layout,
) -> Result<TilePartPayload> {
    build_tile_part_payload_for_components(std::slice::from_ref(layout))
}

/// Tile-0, no-selections convenience wrapper. Only exercised by tests.
#[cfg(test)]
pub(crate) fn build_tile_part_payload_for_components(
    layouts: &[NativeEncodedTier1Layout],
) -> Result<TilePartPayload> {
    build_tile_part_payload_for_components_with_selections(layouts, None)
}

/// Tile-0 convenience wrapper over the borrowed tile-components form. Only
/// exercised by tests; production goes through the owned form via
/// [`build_tile_part_payload_for_tile_components_owned`].
#[cfg(test)]
pub(crate) fn build_tile_part_payload_for_components_with_selections(
    layouts: &[NativeEncodedTier1Layout],
    selections: Option<&[NativeTier1SelectionLayout]>,
) -> Result<TilePartPayload> {
    build_tile_part_payload_for_tile_components_with_selections(0, layouts, selections)
}

/// Borrowed-layouts form for an explicit tile index. Only exercised by
/// tests directly; production uses the owned form (which takes ownership of
/// the encoded layouts rather than borrowing them).
#[cfg(test)]
pub(crate) fn build_tile_part_payload_for_tile_components_with_selections(
    tile_index: u16,
    layouts: &[NativeEncodedTier1Layout],
    selections: Option<&[NativeTier1SelectionLayout]>,
) -> Result<TilePartPayload> {
    let _p = profile_enter("t2::build_tile_part_payload_for_components");
    let packet_sequence =
        build_packet_sequence_for_tile_components_with_selections(tile_index, layouts, selections)?;
    let mut builder = PacketSequenceBuilder::new();

    for packet in packet_sequence.packets {
        builder = builder.push_header_body_packet(packet.header, packet.body);
    }

    Ok(builder.finish_payload())
}

pub(crate) fn build_tile_part_payload_for_tile_components_owned(
    tile_index: u16,
    mut layouts: Vec<NativeEncodedTier1Layout>,
    selections: Option<&[NativeTier1SelectionLayout]>,
    order: ProgressionOrder,
) -> Result<TilePartPayload> {
    let _p = profile_enter("t2::build_tile_part_payload_for_components_owned");
    validate_layouts_for_tile(tile_index, &layouts)?;
    if let Some(selections) = selections {
        if selections.len() != layouts.len() {
            return Err(Jp2LamError::EncodeFailed(format!(
                "component selection count {} does not match layout count {}",
                selections.len(),
                layouts.len()
            )));
        }
    }

    let max_resolution = layouts
        .iter()
        .flat_map(|component| component.bands.iter().map(|band| band.resolution))
        .max()
        .unwrap_or(0);

    let mut builder = PacketSequenceBuilder::new();
    for (_, resolution, component_index) in packet_order(order, max_resolution, layouts.len(), 1) {
        let component = &mut layouts[component_index];
        let band_indices = component
            .bands
            .iter()
            .enumerate()
            .filter_map(|(index, band)| (band.resolution == resolution).then_some(index))
            .collect::<Vec<_>>();
        if band_indices.is_empty() {
            continue;
        }

        let selected_band_indices =
            selections
                .and_then(|all| all.get(component_index))
                .map(|selection| {
                    selection
                        .bands
                        .iter()
                        .enumerate()
                        .filter_map(|(index, band)| {
                            (band.resolution == resolution).then_some(index)
                        })
                        .collect::<Vec<_>>()
                });

        let header = owned_packet_header(
            component,
            &band_indices,
            selections.and_then(|all| all.get(component_index)),
            selected_band_indices.as_deref(),
        );

        let mut body_segments = Vec::new();
        for (packet_band_index, &band_index) in band_indices.iter().enumerate() {
            let selected_band = selected_band_indices
                .as_ref()
                .and_then(|indices| indices.get(packet_band_index).copied())
                .and_then(|selection_band_index| {
                    selections
                        .and_then(|all| all.get(component_index))
                        .and_then(|selection| selection.bands.get(selection_band_index))
                });
            body_segments.extend(build_packet_body_segments(
                &mut component.bands[band_index],
                selected_band,
            ));
        }

        builder = builder.push_header_body_segments(header, body_segments);
    }

    Ok(builder.finish_payload())
}

/// Header of the packet that carries the bands at `band_indices` of
/// `component`, with the selection's bands at `selected_band_indices`.
fn owned_packet_header(
    component: &NativeEncodedTier1Layout,
    band_indices: &[usize],
    selection: Option<&NativeTier1SelectionLayout>,
    selected_band_indices: Option<&[usize]>,
) -> Vec<u8> {
    let bands = band_indices
        .iter()
        .map(|&index| &component.bands[index])
        .collect::<Vec<_>>();
    let selected_bands = selected_band_indices.and_then(|indices| {
        selection.map(|selection| {
            indices
                .iter()
                .map(|&index| &selection.bands[index])
                .collect::<Vec<_>>()
        })
    });
    build_packet_header(&bands, selected_bands.as_deref())
}

/// Build packet headers plus store-backed payload ranges for one tile, for
/// every quality layer.
///
/// `layers[l][c]` is the cumulative pass selection of component `c` after
/// layer `l`; layer `l` carries the passes between `layers[l-1]` and
/// `layers[l]`. Packet planning clones only compact Tier-1 metadata:
/// compressed bytes remain in `EncodedBlockStore` and are read directly when
/// the final codestream writer emits each selected range.
pub(crate) fn build_stored_tile_part_payload(
    tile_index: u16,
    store: SharedEncodedBlockStore,
    layouts: &[StoredTier1Layout],
    layers: &[Vec<NativeTier1SelectionLayout>],
    order: ProgressionOrder,
) -> Result<TilePartPayload> {
    if layouts.iter().any(|layout| layout.tile_index != tile_index) {
        return Err(Jp2LamError::EncodeFailed(format!(
            "stored Tier-1 layouts do not all belong to tile {tile_index}"
        )));
    }
    if layers.is_empty() {
        return Err(Jp2LamError::EncodeFailed(
            "a tile needs at least one quality layer".into(),
        ));
    }
    if layers.iter().any(|layer| layer.len() != layouts.len()) {
        return Err(Jp2LamError::EncodeFailed(format!(
            "stored component selection count does not match layout count {}",
            layouts.len()
        )));
    }
    for (layout, selection) in layouts.iter().zip(&layers[0]) {
        if selection.bands.len() != layout.bands.len()
            || selection
                .bands
                .iter()
                .zip(&layout.bands)
                .any(|(s, b)| s.selected_passes.len() != b.blocks.len())
        {
            return Err(Jp2LamError::EncodeFailed(
                "stored packet selection does not match the layout's band or block counts".into(),
            ));
        }
    }
    let max_resolution = layouts
        .iter()
        .flat_map(|layout| layout.bands.iter().map(|band| band.resolution))
        .max()
        .unwrap_or(0);
    let layer_count = u16::try_from(layers.len())
        .map_err(|_| Jp2LamError::EncodeFailed("more than 65535 quality layers".into()))?;

    // Per-(component, resolution) header state, created at that packet's
    // first layer and reused by its later ones.
    let resolutions = usize::from(max_resolution) + 1;
    let mut states: Vec<Option<PacketHeaderState>> =
        (0..layouts.len() * resolutions).map(|_| None).collect();
    let empty: Vec<u16> = Vec::new();
    let mut packets = Vec::new();

    for (layer, resolution, component_index) in
        packet_order(order, max_resolution, layouts.len(), layer_count)
    {
        let layout = &layouts[component_index];
        let band_indices = layout
            .bands
            .iter()
            .enumerate()
            .filter_map(|(index, band)| (band.resolution == resolution).then_some(index))
            .collect::<Vec<_>>();
        if band_indices.is_empty() {
            continue;
        }
        let bands: Vec<Vec<HeaderBlock<'_>>> = band_indices
            .iter()
            .map(|&index| {
                layout.bands[index]
                    .blocks
                    .iter()
                    .map(HeaderBlock::from)
                    .collect()
            })
            .collect();
        let ends: Vec<&[u16]> = band_indices
            .iter()
            .map(|&index| {
                layers[usize::from(layer)][component_index].bands[index]
                    .selected_passes
                    .as_slice()
            })
            .collect();
        let starts: Vec<&[u16]> = band_indices
            .iter()
            .map(|&index| match layer.checked_sub(1) {
                Some(previous) => layers[usize::from(previous)][component_index].bands[index]
                    .selected_passes
                    .as_slice(),
                None => empty.as_slice(),
            })
            .collect();
        // Layer 0 starts every block at pass 0.
        let zero_starts: Vec<Vec<u16>>;
        let starts: Vec<&[u16]> = if layer == 0 {
            zero_starts = ends.iter().map(|end| vec![0u16; end.len()]).collect();
            zero_starts.iter().map(Vec::as_slice).collect()
        } else {
            starts
        };

        let state_slot = &mut states[component_index * resolutions + usize::from(resolution)];
        let state = state_slot.get_or_insert_with(|| PacketHeaderState::new(&bands));
        let header = build_layer_packet_header(&bands, &starts, &ends, layer, state);
        let mut body = Vec::new();
        for (packet_band_index, &band_index) in band_indices.iter().enumerate() {
            push_stored_band_ranges(
                &mut body,
                &layout.bands[band_index],
                starts[packet_band_index],
                ends[packet_band_index],
            )?;
        }
        packets.push(StoredPacket { header, body });
    }

    Ok(TilePartPayload::from_stored_packets(store, packets))
}

/// Appends the stored payload ranges one packet carries for one band: for
/// each block, the bytes of passes `starts[block]..ends[block]`.
fn push_stored_band_ranges(
    body: &mut Vec<StoredPayloadRange>,
    band: &StoredBand,
    starts: &[u16],
    ends: &[u16],
) -> Result<()> {
    for (block_index, block) in band.blocks.iter().enumerate() {
        let start = usize::from(starts[block_index]).min(block.passes.len());
        let end = usize::from(ends[block_index])
            .min(block.passes.len())
            .max(start);
        if end == start {
            continue;
        }
        let byte_start = if start == 0 {
            0
        } else {
            block.passes[start - 1].cumulative_length
        };
        let byte_end = block.passes[end - 1].cumulative_length;
        if byte_end > block.payload.len() || byte_start > byte_end {
            return Err(Jp2LamError::EncodeFailed(format!(
                "stored block {:?} pass range {byte_start}..{byte_end} exceeds payload length {}",
                block.id,
                block.payload.len()
            )));
        }
        if byte_end > byte_start {
            body.push(StoredPayloadRange {
                payload: block.payload,
                start: byte_start,
                len: byte_end - byte_start,
            });
        }
    }
    Ok(())
}

fn validate_layouts_for_tile(tile_index: u16, layouts: &[NativeEncodedTier1Layout]) -> Result<()> {
    for (component_index, layout) in layouts.iter().enumerate() {
        for band in &layout.bands {
            if let Some(block) = band
                .blocks
                .iter()
                .find(|block| block.tile_index != tile_index)
            {
                return Err(Jp2LamError::EncodeFailed(format!(
                    "component {component_index} resolution {} {:?} code-block ({},{}) belongs to tile {}, not tile {tile_index}",
                    band.resolution, band.band, block.x0, block.y0, block.tile_index
                )));
            }
        }
    }
    Ok(())
}

fn build_packet_body_segments(
    band: &mut NativeEncodedTier1Band,
    selected_band: Option<&super::t1::NativeTier1SelectionBand>,
) -> Vec<Vec<u8>> {
    let mut segments = Vec::new();
    for (cblkno, cblk) in band.blocks.iter_mut().enumerate() {
        let selected_count = selected_pass_count(cblk, selected_band, cblkno);
        if selected_count > 0 {
            let last_pass = &cblk.passes[selected_count - 1];
            let selected_len = last_pass.cumulative_length.min(cblk.payload.len());
            cblk.payload.truncate(selected_len);
            segments.push(std::mem::take(&mut cblk.payload));
        }
    }
    segments
}

// ---------------------------------------------------------------------------
// Retained for tests that use encode_placeholder_tier1
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use crate::plan::ProgressionOrder;

    use super::{
        PacketBio, TagTree, build_packet_sequence_for_tile_components_with_selections,
        build_tile_part_payload, build_tile_part_payload_for_components,
        build_tile_part_payload_for_components_with_selections,
        build_tile_part_payload_for_tile_components_owned,
        build_tile_part_payload_for_tile_components_with_selections, codeblock_segments,
        floor_log2, length_increment, numpasses_codeword, put_commacode, put_numpasses,
    };
    use crate::encode::backend::native::NativeComponentCoefficients;
    use crate::encode::backend::native::layout::build_component_layout;
    use crate::encode::backend::native::t1::{
        NativeEncodedTier1Pass, NativeTier1PassCodingMode, NativeTier1PassKind,
        NativeTier1PassTermination, NativeTier1SelectionBand, NativeTier1SelectionLayout,
        analyze_component_layout, encode_placeholder_tier1,
    };
    use crate::plan::CodeBlockSize;

    fn mock_pass(pass_index: u16, length: usize, is_terminated: bool) -> NativeEncodedTier1Pass {
        NativeEncodedTier1Pass {
            kind: NativeTier1PassKind::Cleanup,
            bitplane: 0,
            pass_index,
            coding_mode: NativeTier1PassCodingMode::Mq,
            termination: NativeTier1PassTermination::TermAll,
            segmark: false,
            is_terminated,
            newly_significant: 0,
            significant_before: 0,
            length,
            cumulative_length: 0,
            distortion_hint: 0,
            mse_numerator: 0.0,
        }
    }

    fn encoded_fixture_with_tile_index(tile_index: u16) -> super::NativeEncodedTier1Layout {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 4,
            levels: 2,
            data: vec![-38, 36, 0, 16, 144, 0, 0, 16, 0, 0, 0, 0, 64, 64, 0, 0],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");
        let analyzed = analyze_component_layout(&layout);
        let mut encoded = encode_placeholder_tier1(&analyzed);
        for band in &mut encoded.bands {
            for block in &mut band.blocks {
                block.tile_index = tile_index;
            }
        }
        encoded
    }

    #[test]
    fn counting_bio_matches_stuffed_and_terminal_bytes() {
        for bits in 0..=64 {
            let mut count = PacketBio::new();
            count.count_only = true;
            let mut real = PacketBio::new();
            for _ in 0..bits {
                real.putbit(1);
                count.putbit(1);
            }
            count.finish();
            assert_eq!(count.bytes, real.flush().len());
            assert_eq!(count.buf.capacity(), 0);
        }
    }

    #[test]
    fn bio_putbit_roundtrip_indicator_bit() {
        let mut bio = PacketBio::new();
        bio.putbit(1);
        let bytes = bio.flush();
        assert!(!bytes.is_empty());
        assert_eq!(bytes[0] & 0x80, 0x80, "indicator bit should be MSB");
    }

    #[test]
    fn tagtree_single_leaf_encodes_inclusion() {
        let mut tree = TagTree::new(1, 1);
        tree.reset();
        tree.set_value(0, 0);
        let mut bio = PacketBio::new();
        tree.encode(&mut bio, 0, 1);
        let bytes = bio.flush();
        assert!(!bytes.is_empty());
    }

    #[test]
    fn floor_log2_values() {
        assert_eq!(floor_log2(1), 0);
        assert_eq!(floor_log2(2), 1);
        assert_eq!(floor_log2(3), 1);
        assert_eq!(floor_log2(4), 2);
        assert_eq!(floor_log2(127), 6);
        assert_eq!(floor_log2(128), 7);
    }

    #[test]
    fn numpasses_writes_1_as_0_bit() {
        let mut bio = PacketBio::new();
        put_numpasses(&mut bio, 1);
        let bytes = bio.flush();
        assert_eq!(bytes[0] & 0x80, 0, "numpasses=1 should write a 0 bit first");
    }

    #[test]
    fn numpasses_writes_2_as_10() {
        let mut bio = PacketBio::new();
        put_numpasses(&mut bio, 2);
        let bytes = bio.flush();
        assert_eq!(
            bytes[0] >> 6,
            0b10,
            "numpasses=2 should write 10 in top 2 bits"
        );
    }

    #[test]
    fn b106_numpasses_boundary_values_follow_table_b4() {
        let cases = [
            (3, 4, 0b1100u16),
            (5, 4, 0b1110u16),
            (6, 9, 0b1111_00000u16),
            (36, 9, 0b1111_11110u16),
            (37, 16, 0b11111111_10000000u16),
            (164, 16, 0b11111111_11111111u16),
        ];

        for (numpasses, width, expected_prefix) in cases {
            let (actual, actual_width) = numpasses_codeword(numpasses);
            assert_eq!(
                (actual, actual_width),
                (expected_prefix as u32, width),
                "B.10.6 codeword mismatch for numpasses={numpasses}"
            );
        }
    }

    #[test]
    fn b107_commacode_zero_writes_single_0() {
        let mut bio = PacketBio::new();
        put_commacode(&mut bio, 0);
        let bytes = bio.flush();
        assert_eq!(
            bytes[0] & 0x80,
            0,
            "B.10.7 commacode(0) should write a 0 bit"
        );
    }

    #[test]
    fn b1071_single_segment_uses_initial_lblock_three() {
        let segments = codeblock_segments(&[mock_pass(0, 6, true)]);
        assert_eq!(segments, vec![(6, 1)]);
        assert_eq!(length_increment(3, &segments), 0);
    }

    #[test]
    fn b1072_multiple_segments_match_standard_note_partition() {
        // ISO/IEC 15444-1 Annex B.10.7.2 note:
        // pass lengths {6, 31, 44, 134, 192} with terminated-pass set
        // T = {0, 2, 3, 4} yields signaled segment lengths {6, 75, 134, 192}
        // and added-pass counts {1, 2, 1, 1}.
        let passes = vec![
            mock_pass(0, 6, true),
            mock_pass(1, 31, false),
            mock_pass(2, 44, true),
            mock_pass(3, 134, true),
            mock_pass(4, 192, true),
        ];
        let segments = codeblock_segments(&passes);
        assert_eq!(segments, vec![(6, 1), (75, 2), (134, 1), (192, 1)]);
        assert_eq!(length_increment(3, &segments), 5);
    }

    #[test]
    fn tile_part_payload_has_correct_packet_count() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 4,
            levels: 2,
            data: vec![-38, 36, 0, 16, 144, 0, 0, 16, 0, 0, 0, 0, 64, 64, 0, 0],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");
        let analyzed = analyze_component_layout(&layout);
        let encoded = encode_placeholder_tier1(&analyzed);
        let payload = build_tile_part_payload(&encoded).expect("build tile part payload");
        assert_eq!(payload.packet_count(), 3);
    }

    #[test]
    fn tile_part_payload_headers_start_with_indicator_bit() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 4,
            levels: 2,
            data: vec![-38, 36, 0, 16, 144, 0, 0, 16, 0, 0, 0, 0, 64, 64, 0, 0],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");
        let analyzed = analyze_component_layout(&layout);
        let encoded = encode_placeholder_tier1(&analyzed);
        let payload = build_tile_part_payload(&encoded).expect("build tile part payload");
        let mut out = Vec::new();
        payload.write_to(&mut out).expect("write payload");
        assert!(!out.is_empty());
    }

    #[test]
    fn tile_part_payload_for_explicit_tile_accepts_matching_layouts() {
        let encoded = encoded_fixture_with_tile_index(3);

        let borrowed = build_tile_part_payload_for_tile_components_with_selections(
            3,
            std::slice::from_ref(&encoded),
            None,
        )
        .expect("borrowed tile payload");
        assert_eq!(borrowed.packet_count(), 3);

        let owned = build_tile_part_payload_for_tile_components_owned(
            3,
            vec![encoded],
            None,
            ProgressionOrder::Lrcp,
        )
        .expect("owned tile payload");
        assert_eq!(owned.packet_count(), 3);
    }

    #[test]
    fn tile_part_payload_for_explicit_tile_rejects_mismatched_layouts() {
        let encoded = encoded_fixture_with_tile_index(4);

        let err = build_packet_sequence_for_tile_components_with_selections(
            3,
            std::slice::from_ref(&encoded),
            None,
        )
        .expect_err("packet sequence should reject wrong tile");
        assert!(err.to_string().contains("not tile 3"), "{err}");

        let owned_err = build_tile_part_payload_for_tile_components_owned(
            3,
            vec![encoded],
            None,
            ProgressionOrder::Lrcp,
        )
        .expect_err("owned payload should reject wrong tile");
        assert!(owned_err.to_string().contains("not tile 3"), "{owned_err}");
    }

    #[test]
    fn selection_table_limits_payload_without_mutating_encoded_layout() {
        let coefficients = NativeComponentCoefficients {
            x0: 0,
            y0: 0,
            width: 4,
            height: 4,
            levels: 2,
            data: vec![-38, 36, 0, 16, 144, 0, 0, 16, 0, 0, 0, 0, 64, 64, 0, 0],
        };
        let layout = build_component_layout(
            &coefficients,
            CodeBlockSize {
                width: 64,
                height: 64,
            },
        )
        .expect("build layout");
        let analyzed = analyze_component_layout(&layout);
        let encoded = encode_placeholder_tier1(&analyzed);
        let original = encoded.clone();
        let selection = NativeTier1SelectionLayout {
            bands: encoded
                .bands
                .iter()
                .map(|band| NativeTier1SelectionBand {
                    resolution: band.resolution,
                    band: band.band,
                    selected_passes: band
                        .blocks
                        .iter()
                        .map(|block| if block.passes.is_empty() { 0 } else { 1 })
                        .collect(),
                })
                .collect(),
        };

        let full = build_tile_part_payload_for_components(std::slice::from_ref(&encoded))
            .expect("full payload");
        let selected = build_tile_part_payload_for_components_with_selections(
            std::slice::from_ref(&encoded),
            Some(std::slice::from_ref(&selection)),
        )
        .expect("selected payload");

        let mut full_bytes = Vec::new();
        full.write_to(&mut full_bytes).expect("write full payload");
        let mut selected_bytes = Vec::new();
        selected
            .write_to(&mut selected_bytes)
            .expect("write selected payload");

        assert!(selected_bytes.len() <= full_bytes.len());
        assert_eq!(
            encoded, original,
            "selection must not mutate encoded layout"
        );
    }

    #[test]
    fn packet_with_no_selected_passes_uses_empty_packet_bit() {
        let encoded = encoded_fixture_with_tile_index(0);
        let bands = encoded.bands.iter().collect::<Vec<_>>();
        let selection = encoded
            .bands
            .iter()
            .map(|band| NativeTier1SelectionBand {
                resolution: band.resolution,
                band: band.band,
                selected_passes: vec![0; band.blocks.len()],
            })
            .collect::<Vec<_>>();
        let selected_bands = selection.iter().collect::<Vec<_>>();

        assert_eq!(
            super::build_packet_header(&bands, Some(&selected_bands)),
            vec![0x00]
        );
    }
}
