//! The request-specific CPU lowering stage (performance advice §1).
//!
//! `CompiledPage` describes *what* the PDF paints and is reusable across output
//! sizes and backends. `CpuPreparedPage` describes *how this render request*
//! executes on the CPU: geometry is already flattened into device space,
//! colors are resolved to premultiplied bytes, bounds are computed and culled
//! to the output, and each op is classified into a fast path. The executor
//! then walks compact commands with **no `Arc` indexing, transform
//! composition, or resource lookup in the hot loop** (advice §14).

use std::collections::HashSet;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::font::FontProgram;
use crate::page_ir::{
    CompiledPage, DeviceRect, DeviceSize, DisplayOp, GlyphRun, Matrix, Paint, PathData, PathVerb,
    Point, ShadingKind, ShadingResource, StrokeStyle, TilingPattern,
};

use crate::render_cpu::raster::FillRule;
use crate::render_cpu::stroke;
use crate::render_cpu::surface::{unique_arc_mut, zeroed_arc};

/// Worker-local parsed-font residency, keyed by the page's font table.
///
/// The map is indexed by per-page `FontId`, so it is valid only for the exact
/// font table it was built from. Identity is that table's allocation, held
/// through a [`Weak`](std::sync::Weak): while the `Weak` lives the allocation
/// cannot be freed and reused, so an address match cannot be an ABA match.
/// (Keying by the `CompiledPage`'s own address did have that hole: a later
/// page allocated where a freed one was inherited its font programs and drew
/// with them.) A `Weak` keeps only the allocation, not the font table's
/// contents or program bytes, so nothing is retained past the page's life.
#[derive(Debug, Default)]
pub(crate) struct FontProgramCache {
    fonts: Option<std::sync::Weak<[crate::page_ir::FontResource]>>,
    programs: HashMap<u32, Option<FontProgram>>,
}

impl FontProgramCache {
    fn is_for(&self, page: &CompiledPage) -> bool {
        self.fonts
            .as_ref()
            .is_some_and(|held| std::ptr::addr_eq(held.as_ptr(), Arc::as_ptr(&page.fonts)))
    }

    fn take_for_page(&mut self, page: &CompiledPage) -> (HashMap<u32, Option<FontProgram>>, bool) {
        if self.is_for(page) {
            (std::mem::take(&mut self.programs), true)
        } else {
            self.fonts = Some(Arc::downgrade(&page.fonts));
            self.programs.clear();
            (HashMap::new(), false)
        }
    }

    fn store_for_page(
        &mut self,
        page: &CompiledPage,
        mut programs: HashMap<u32, Option<FontProgram>>,
    ) {
        programs.retain(|_, program| {
            program
                .as_ref()
                .is_some_and(FontProgram::benefits_from_parse_cache)
        });
        if !self.is_for(page) {
            self.fonts = Some(Arc::downgrade(&page.fonts));
        }
        self.programs = programs;
    }
}

/// Content identity of an embedded font program. The renderer's scheduler
/// compiles each page independently, so the same embedded font yields a *fresh*
/// `Arc<[u8]>` per page — backing-pointer identity would never match across
/// pages (measured: 0 cross-page hits). A content hash of the program bytes
/// *does* match, so the parse is shared across every page that embeds the font.
///
/// The identity is a 128-bit one-pass content hash (two independent 64-bit
/// accumulators) plus the byte length and face index. At document scale (a few
/// hundred distinct programs) a 128-bit hash is collision-free with margin to
/// spare, so no stored-byte verification is needed — which is what keeps the
/// entry from retaining a second copy of the program bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FontProgramKey {
    h0: u64,
    h1: u64,
    len: usize,
    face: u32,
}

impl FontProgramKey {
    fn from_bytes(bytes: &[u8], face: u32) -> Self {
        let (h0, h1) = content_hash_128(bytes);
        Self {
            h0,
            h1,
            len: bytes.len(),
            face,
        }
    }

    fn for_resource(resource: &crate::page_ir::FontResource) -> Self {
        Self::from_bytes(&resource.program, resource.face_index)
    }
}

/// A fast, non-cryptographic 128-bit content hash: two multiply-mix
/// accumulators with distinct constants over the byte stream, eight bytes at a
/// time. Fast enough (multiple GB/s) that hashing each embedded program once per
/// page is negligible beside parsing it, while 128 bits of output make a
/// collision between two distinct programs vanishingly improbable at these
/// sizes.
fn content_hash_128(bytes: &[u8]) -> (u64, u64) {
    const P0: u64 = 0x9E37_79B9_7F4A_7C15;
    const P1: u64 = 0xC2B2_AE3D_27D4_EB4F;
    let mut a: u64 = 0xCBF2_9CE4_8422_2325 ^ (bytes.len() as u64).wrapping_mul(P0);
    let mut b: u64 = 0x0100_0000_01B3 ^ (bytes.len() as u64).wrapping_mul(P1);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        // `chunks_exact(8)` guarantees the length; the fallback is dead.
        let w = u64::from_le_bytes(chunk.try_into().unwrap_or([0; 8]));
        a = (a ^ w).wrapping_mul(P0).rotate_left(31);
        b = (b.rotate_left(27) ^ w).wrapping_mul(P1);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        let w = u64::from_le_bytes(buf);
        a = (a ^ w).wrapping_mul(P0).rotate_left(31);
        b = (b.rotate_left(27) ^ w).wrapping_mul(P1);
    }
    // Avalanche.
    a ^= a >> 33;
    a = a.wrapping_mul(P1);
    a ^= a >> 29;
    b ^= b >> 31;
    b = b.wrapping_mul(P0);
    b ^= b >> 27;
    (a, b)
}

/// Lock a cache mutex, recovering from poisoning.
///
/// POLICY — the single never-panic mutex rule for this backend, referenced by
/// every `Mutex` use in this module: a poisoned lock means another worker
/// panicked mid-operation, and that panic was already caught at the
/// page/render boundary. Each mutex here guards self-consistent cache state
/// (a map plus byte/clock accounting) whose worst post-panic inconsistency is
/// a stale byte charge, which the LRU sweep self-corrects. Reusing the state
/// is safe; turning an already-recovered page into a second panic is not.
fn lock_unpoisoned<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A document/render-session-scoped, thread-safe cache of parsed font programs,
/// shared by every render worker of one backend.
///
/// The worker-local `FontProgramCache` only survives repeated renders of the
/// *same* compiled page; different pages of a document that share a font each
/// re-parse it. Type 1 and bare-CFF programs are expensive to parse (a Type 1
/// parse decrypts the whole program and every charstring), so those — and
/// only those, matching [`FontProgram::benefits_from_parse_cache`] — are
/// retained here so the parse is paid once per document rather than once per
/// page.
///
/// **Identity** is a 128-bit content hash of the program bytes plus length and
/// face index (`FontProgramKey`): the scheduler compiles each page
/// independently, so the same embedded font reaches different pages through
/// different stream objects — pointer identity measured zero cross-page hits,
/// content identity shares fully. **Bound**: LRU by retained parsed
/// bytes, sharded so the cap is enforced per shard. **Sharing**: interior
/// mutability via per-shard `Mutex`; parsing happens outside the lock, so a
/// shard is held only for a map lookup/insert. `FontProgram` clones are cheap
/// `Arc` bumps.
#[derive(Debug)]
pub struct SharedFontProgramCache {
    shards: Box<[std::sync::Mutex<FontCacheShard>]>,
    per_shard_bytes: usize,
    /// Lifetime tallies for observability (a Type 1 program served without a
    /// reparse, and a program inserted after a parse). Relaxed: diagnostics only.
    hits: std::sync::atomic::AtomicU64,
    inserts: std::sync::atomic::AtomicU64,
}

#[derive(Debug, Default)]
struct FontCacheShard {
    map: HashMap<FontProgramKey, FontCacheEntry>,
    bytes: usize,
    clock: u64,
    /// Recency index: `last_used` clock to key, so eviction pops the oldest
    /// entry in O(log n) instead of scanning the map. Every `last_used`
    /// write updates it (clocks are unique within a shard).
    lru: BTreeMap<u64, FontProgramKey>,
}

#[derive(Debug)]
struct FontCacheEntry {
    program: FontProgram,
    charge: usize,
    last_used: u64,
}

impl SharedFontProgramCache {
    /// Default total budget. Embedded font programs run tens of KB each, so
    /// 48 MiB retains hundreds of distinct programs — far beyond any single
    /// document's font set — while bounding worst-case residency. Chosen inside
    /// the 32–64 MiB band the task prescribes.
    const DEFAULT_TOTAL_BYTES: usize = 48 * 1024 * 1024;
    const SHARDS: usize = 8;

    pub fn new(total_bytes: usize) -> Self {
        let shards = (0..Self::SHARDS)
            .map(|_| std::sync::Mutex::new(FontCacheShard::default()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            per_shard_bytes: (total_bytes / Self::SHARDS).max(1),
            hits: std::sync::atomic::AtomicU64::new(0),
            inserts: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Lifetime `(hits, inserts)` — a served parse avoided, and a program
    /// parsed then retained. Diagnostics for the parse-cache report.
    pub fn stats(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.hits.load(Relaxed), self.inserts.load(Relaxed))
    }

    fn shard(&self, key: &FontProgramKey) -> &std::sync::Mutex<FontCacheShard> {
        &self.shards[(key.h0 >> 32) as usize % Self::SHARDS]
    }

    /// Serve the cached program for `key` (a 128-bit content identity).
    fn get(&self, key: &FontProgramKey) -> Option<FontProgram> {
        let mut guard = lock_unpoisoned(self.shard(key));
        let shard = &mut *guard;
        shard.clock += 1;
        let clock = shard.clock;
        let entry = shard.map.get_mut(key)?;
        shard.lru.remove(&entry.last_used);
        entry.last_used = clock;
        shard.lru.insert(clock, *key);
        let program = entry.program.clone();
        drop(guard);
        self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(program)
    }

    fn insert(&self, key: FontProgramKey, program: FontProgram, charge: usize) {
        self.inserts
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut shard = lock_unpoisoned(self.shard(&key));
        shard.clock += 1;
        let clock = shard.clock;
        if let Some(prev) = shard.map.insert(
            key,
            FontCacheEntry {
                program,
                charge,
                last_used: clock,
            },
        ) {
            shard.bytes = shard.bytes.saturating_sub(prev.charge);
            shard.lru.remove(&prev.last_used);
        }
        shard.lru.insert(clock, key);
        shard.bytes += charge;
        // Evict least-recently-used entries until back under the per-shard cap.
        // Font sets are small and stable, so this rarely runs.
        while shard.bytes > self.per_shard_bytes && shard.map.len() > 1 {
            let Some((_, victim)) = shard.lru.pop_first() else {
                break;
            };
            if let Some(removed) = shard.map.remove(&victim) {
                shard.bytes = shard.bytes.saturating_sub(removed.charge);
            }
        }
    }

    /// Drop every retained program.
    pub(crate) fn clear(&self) {
        for shard in self.shards.iter() {
            let mut shard = lock_unpoisoned(shard);
            shard.map.clear();
            shard.lru.clear();
            shard.bytes = 0;
        }
    }

    /// Test-only view of the total retained entry count across shards.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| lock_unpoisoned(s).map.len())
            .sum()
    }
}

impl Default for SharedFontProgramCache {
    fn default() -> Self {
        Self::new(Self::DEFAULT_TOTAL_BYTES)
    }
}

/// Identity of one rendered glyph coverage bitmap (PDFium `CFX_GlyphCache`
/// analog, `core/fxge/cfx_glyphcache.cpp`). The pen translation is deliberately
/// **absent**: coverage is position-independent once the glyph origin is snapped
/// to the pixel grid, so every occurrence of a glyph at a given transform shares
/// one bitmap (the mechanism that collapses per-glyph raster to a blit).
///
/// - `font` — the 128-bit content identity of the embedded program (so the same
///   glyph shared across pages of a document hits, matching the parse cache).
/// - `glyph` — glyph index within that program.
/// - `la_bits`, `ld_bits` — the exact `f64` bits of the device-space scale
///   applied to the design-unit outline (`(font_size/upem)·CTM_linear`, whose
///   off-diagonal terms are ~0 because only axis-aligned runs are cached). These
///   are exactly the values a miss rasterises with, so a cached bitmap is a pure
///   function of its key and output cannot depend on which run filled the slot
///   first. An earlier key rounded the map ×10000 per design unit (about
///   0.1–0.2 px per em) while rasterising the exact values, so near-equal sizes
///   shared whichever bitmap was inserted first and page bytes depended on render
///   order and thread count.
/// - `ppem_bits` — for hinted glyphs, the exact `f32` ppem the hinter ran at
///   (hinted outlines come from ppem, not from `la`/`ld`); 0 when unhinted.
/// - `hinted` — grid-fitted vs exact. Hinted outlines produce different pixels,
///   so they must not share a slot with the unhinted outline.
///
/// - `sx`, `sy` — the quantized sub-pixel phase of the glyph origin (fractional
///   part × `GLYPH_SUBPIXEL_STEPS`, PDFium's LCD 3-phase idea generalized to a
///   small grid). Snapping the origin to whole pixels maximizes reuse but shifts
///   the anti-aliasing away from the exact PDF position; keeping a few phases per
///   axis holds positioning within a fraction of a pixel (near byte-parity with
///   the exact outline fill) while still collapsing occurrences to a handful of
///   shared bitmaps.
///
/// Fill rule is not in the key: glyph fills are always non-zero (both the cached
/// and the fallback path emit `FillRule::NonZero`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphCacheKey {
    font: FontProgramKey,
    glyph: u32,
    la_bits: u64,
    ld_bits: u64,
    ppem_bits: u32,
    sx: i16,
    sy: i16,
    hinted: bool,
}

/// A rendered glyph: a bbox-tight `u8` coverage bitmap plus the bearing offsets
/// of that box relative to the (integer, snapped) glyph origin. Blitting places
/// `cov` at device `(origin + (left, top))`. An empty glyph (a space, a missing
/// outline) is stored with `width == 0` so repeat occurrences hit and skip
/// rather than re-probing the font program each page.
#[derive(Debug)]
pub struct GlyphBitmap {
    /// Device-x of the bitmap's left column, relative to the glyph origin.
    pub left: i32,
    /// Device-y of the bitmap's top row, relative to the glyph origin.
    pub top: i32,
    pub width: u32,
    pub height: u32,
    /// `width * height` coverage bytes (255 = full), row-major.
    pub cov: Box<[u8]>,
}

impl GlyphBitmap {
    /// LRU charge: the coverage bytes plus a fixed per-entry overhead (key,
    /// `Arc` control block, map slot). Small glyphs are dominated by overhead,
    /// so this keeps the byte accounting honest against the cap.
    fn charge(&self) -> usize {
        self.cov.len() + std::mem::size_of::<Self>() + 64
    }
}

/// A document/render-session-scoped cache of rendered glyph coverage bitmaps —
/// PDFium mechanism #1 (`CFX_GlyphCache`). Same shape as
/// [`SharedFontProgramCache`]: sharded, per-shard `Mutex`, LRU by retained
/// coverage bytes, shared by every render worker of one backend. The expensive
/// work (outline extraction + curve flattening + edge build + scan conversion)
/// happens once per unique glyph; every other occurrence is a map probe and an
/// alpha blit.
#[derive(Debug)]
pub struct SharedGlyphCache {
    shards: Box<[std::sync::Mutex<GlyphCacheShard>]>,
    per_shard_bytes: usize,
    inserts: std::sync::atomic::AtomicU64,
}

/// Hasher for the glyph-cache shard maps. The derived `Hash` of
/// [`GlyphCacheKey`] makes about ten small `write_*` calls per key and the map
/// is probed once per glyph occurrence, so std's SipHash-1-3 was 10-16% of a
/// text page's instructions. foldhash is far cheaper but must stay seeded:
/// font bytes, glyph ids and matrices all come from the PDF, so a fixed hash
/// would let a crafted document pre-compute collisions. Each shard map's
/// per-hasher seed is drawn from the OS through std's `RandomState` (see
/// [`glyph_hash_state`]), on top of foldhash's process-wide seed.
type GlyphHashState = foldhash::fast::SeedableRandomState;

/// A fresh, OS-seeded [`GlyphHashState`] for one shard map.
fn glyph_hash_state() -> GlyphHashState {
    use std::hash::{BuildHasher, Hasher};
    // std seeds `RandomState` from the OS; the finish of an empty hash under
    // its keys is a uniformly distributed secret u64.
    let os_seed = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    foldhash::fast::SeedableRandomState::with_seed(os_seed, foldhash::SharedSeed::global_random())
}

#[derive(Debug, Default)]
struct GlyphCacheShard {
    map: HashMap<GlyphCacheKey, GlyphCacheEntry, GlyphHashState>,
    bytes: usize,
    clock: u64,
    /// Recency index (`last_used` clock to key); see `FontCacheShard::lru`.
    lru: BTreeMap<u64, GlyphCacheKey>,
    /// Lookup counters, bumped while the shard lock is already held, so the
    /// per-glyph probe performs no extra atomic read-modify-write on a line
    /// shared by every render worker. Summed across shards by `stats()`.
    hits: u64,
    misses: u64,
}

#[derive(Debug)]
struct GlyphCacheEntry {
    bitmap: Arc<GlyphBitmap>,
    charge: usize,
    last_used: u64,
}

impl SharedGlyphCache {
    /// Total budget. A body page's working set is a few hundred glyph×size
    /// bitmaps of a few hundred bytes each — well under 1 MiB — so 32 MiB holds
    /// many documents' worth while bounding worst-case residency (large display
    /// glyphs are routed to the outline path and never enter here). Chosen at the
    /// low end of the 32–64 MiB band the plan prescribes.
    const DEFAULT_TOTAL_BYTES: usize = 32 * 1024 * 1024;
    const SHARDS: usize = 8;

    pub fn new(total_bytes: usize) -> Self {
        let shards = (0..Self::SHARDS)
            .map(|_| {
                std::sync::Mutex::new(GlyphCacheShard {
                    map: HashMap::with_hasher(glyph_hash_state()),
                    ..GlyphCacheShard::default()
                })
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            per_shard_bytes: (total_bytes / Self::SHARDS).max(1),
            inserts: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Lifetime `(hits, misses, inserts)` for the cache measurement report.
    pub fn stats(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let (mut hits, mut misses) = (0u64, 0u64);
        for shard in self.shards.iter() {
            let shard = lock_unpoisoned(shard);
            hits += shard.hits;
            misses += shard.misses;
        }
        (hits, misses, self.inserts.load(Relaxed))
    }

    fn shard(&self, key: &GlyphCacheKey) -> &std::sync::Mutex<GlyphCacheShard> {
        // `font.h0` and the glyph index both vary within a page; mixing them
        // spreads a single font's glyphs across shards for better concurrency.
        let h = key.font.h0 ^ (key.glyph as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        &self.shards[(h >> 29) as usize % Self::SHARDS]
    }

    fn get(&self, key: &GlyphCacheKey) -> Option<Arc<GlyphBitmap>> {
        let mut guard = lock_unpoisoned(self.shard(key));
        let shard = &mut *guard;
        shard.clock += 1;
        let clock = shard.clock;
        let Some(entry) = shard.map.get_mut(key) else {
            shard.misses += 1;
            return None;
        };
        shard.lru.remove(&entry.last_used);
        entry.last_used = clock;
        shard.lru.insert(clock, *key);
        let bitmap = entry.bitmap.clone();
        shard.hits += 1;
        Some(bitmap)
    }

    fn insert(&self, key: GlyphCacheKey, bitmap: Arc<GlyphBitmap>) {
        use std::sync::atomic::Ordering::Relaxed;
        self.inserts.fetch_add(1, Relaxed);
        let charge = bitmap.charge();
        let mut shard = lock_unpoisoned(self.shard(&key));
        shard.clock += 1;
        let clock = shard.clock;
        if let Some(prev) = shard.map.insert(
            key,
            GlyphCacheEntry {
                bitmap,
                charge,
                last_used: clock,
            },
        ) {
            shard.bytes = shard.bytes.saturating_sub(prev.charge);
            shard.lru.remove(&prev.last_used);
        }
        shard.lru.insert(clock, key);
        shard.bytes += charge;
        while shard.bytes > self.per_shard_bytes && shard.map.len() > 1 {
            let Some((_, victim)) = shard.lru.pop_first() else {
                break;
            };
            if let Some(removed) = shard.map.remove(&victim) {
                shard.bytes = shard.bytes.saturating_sub(removed.charge);
            }
        }
    }

    /// Drop every retained bitmap. Pages being rendered keep the ones they
    /// hold.
    pub(crate) fn clear(&self) {
        for shard in self.shards.iter() {
            let mut shard = lock_unpoisoned(shard);
            shard.map.clear();
            shard.lru.clear();
            shard.bytes = 0;
        }
    }

    /// Test-only retained entry count across shards.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| lock_unpoisoned(s).map.len())
            .sum()
    }

    /// Test-only retained byte total across shards.
    #[cfg(test)]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.shards.iter().map(|s| lock_unpoisoned(s).bytes).sum()
    }
}

impl Default for SharedGlyphCache {
    fn default() -> Self {
        Self::new(Self::DEFAULT_TOTAL_BYTES)
    }
}

/// Profiling-only decoded-image residency shared across repeated lowering.
///
/// This deliberately is not a production resource cache: it exists only to
/// measure the renderer after encoded image decode has been made warm.
#[cfg(feature = "profiling")]
#[derive(Debug, Clone, Default)]
pub struct DecodedImageCache {
    entries: Arc<std::sync::Mutex<HashMap<DecodeCacheKey, CodecSamples>>>,
}

#[cfg(feature = "profiling")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DecodeCacheKey {
    data_ptr: usize,
    data_len: usize,
    codec: u8,
    width: u32,
    height: u32,
    bpc: u8,
    is_mask: bool,
    /// Device-footprint hint (Phase 2 reduced decode). A reduced decode cached
    /// for one destination scale must not be served for another, so the hint is
    /// part of the identity. `None` = full-resolution decode.
    target: Option<(u32, u32)>,
}

/// Identity of one decoded codec payload in the production image cache.
///
/// The core identity is a 128-bit content hash of the *encoded* bytes (same
/// scheme as [`FontProgramKey`]): `ImageIr::key` alone is not sufficient —
/// inline images synthesize `ResourceKey { 0, 0, variant }` which can collide
/// across pages, and soft masks (`ImageSMask`) carry no `ResourceKey` at all.
/// Hashing the payload costs ~sub-ms/MB against multi-ms decodes and makes the
/// identity exact, so no ResourceKey is needed in the key.
///
/// Every decode-relevant parameter is part of the identity:
/// - `codec`, declared `width`/`height`/`bpc`, `is_mask` — inputs to the
///   codec's descriptor;
/// - `space` — the declared colour space's family tag and component count,
///   exactly as the descriptor carries them. JPX reads both: an `/Indexed`
///   family returns the raw index plane instead of expanding a container
///   palette, and a two-component space keeps a duotone's two channels;
/// - `scale` — the resolution the codec decodes this draw at. JPX and DCT
///   decode a minified draw at a reduced resolution, so a reduced decode must
///   never be served for a draw that needs more (see [`DecodeScaleKey`]);
/// - `parms` — a hash over `CodecParms` (CCITT `/K`/`/Columns`/… and the
///   JBIG2 globals stream), which select entirely different bitstream
///   interpretations.
///
/// `/Decode` arrays are deliberately absent: they are applied at *sampling*
/// time (`build_sample_lut`), never during codec decode, so one decoded
/// payload serves every decode-array variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ImageCacheKey {
    h0: u64,
    h1: u64,
    len: usize,
    codec: u8,
    width: u32,
    height: u32,
    bpc: u8,
    is_mask: bool,
    want_alpha: bool,
    space: Option<(u8, u8)>,
    scale: DecodeScaleKey,
    parms: u64,
}

/// The resolution part of an [`ImageCacheKey`].
///
/// The key is the level the codec reports it will decode the draw at
/// ([`crate::image::ImageCodec::reduction_level`]), not the draw's footprint:
/// the footprint picks a level, and every footprint that picks the same level
/// gets the same raster. Keying by level gives a thumbnail and a full-size
/// render separate decodes, while draws that select one level share a decode:
/// a viewer zooming within a level, or every draw of a JBIG2 or CCITT image,
/// which never scales (always level 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DecodeScaleKey {
    /// Halvings below full resolution, as the codec reported for this draw.
    Level(u8),
    /// The codec could not report a level (an injected codec without
    /// `reduction_level`, or a stream whose header does not parse), so the
    /// footprint hint itself, exact but less shareable, is the identity.
    Target(Option<(u32, u32)>),
}

impl ImageCacheKey {
    #[allow(clippy::too_many_arguments)]
    fn new(
        kind: crate::page_ir::ImageCodecKind,
        data: &[u8],
        width: u32,
        height: u32,
        bpc: u8,
        is_mask: bool,
        want_alpha: bool,
        space: Option<&crate::color::ColorSpaceDesc>,
        parms: Option<&crate::page_ir::CodecParms>,
        scale: DecodeScaleKey,
    ) -> Self {
        let (h0, h1) = content_hash_128(data);
        // `ColorSpaceFamily` is fieldless, so its discriminant is a faithful tag.
        let space = space.map(|cs| (cs.family as u8, cs.components));
        // Only `/JPXDecode` carries an optional codestream opacity plane whose
        // inclusion changes the decoded layout (`Rgba8` vs `Rgb8`).
        let want_alpha = want_alpha && matches!(kind, crate::page_ir::ImageCodecKind::Jpx);
        let parms_hash = match parms {
            None => 0,
            Some(p) => {
                // Fold the scalar CCITT fields and the JBIG2 globals content
                // into one 64-bit identity.
                let scalars = [
                    p.k as u32 as u64,
                    p.columns as u64,
                    p.rows as u64,
                    (p.black_is_1 as u64)
                        | ((p.byte_align as u64) << 1)
                        | ((p.end_of_line as u64) << 2)
                        | ((p.end_of_block as u64) << 3),
                ];
                let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
                for s in scalars {
                    h = (h ^ s).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(29);
                }
                if let Some(globals) = p.jbig2_globals.as_deref() {
                    let (g0, g1) = content_hash_128(globals);
                    h ^= g0 ^ g1.rotate_left(17);
                }
                h | 1 // never collide with the "no parms" 0
            }
        };
        Self {
            h0,
            h1,
            len: data.len(),
            codec: match kind {
                crate::page_ir::ImageCodecKind::Dct => 0,
                crate::page_ir::ImageCodecKind::Jpx => 1,
                crate::page_ir::ImageCodecKind::Jbig2 => 2,
                crate::page_ir::ImageCodecKind::CcittFax => 3,
            },
            width,
            height,
            bpc,
            is_mask,
            want_alpha,
            space,
            scale,
            parms: parms_hash,
        }
    }
}

/// A document/render-session-scoped cache of **decoded image payloads** —
/// the production successor to the profiling-only [`DecodedImageCache`]
/// experiment (which remains for the profiling tooling's warm-decode A/B).
/// Hits use sharded `Mutex`es; inserts coordinate a global byte count and LRU
/// so shard skew cannot weaken the hard retained-byte bound.
///
/// The biggest win is image XObjects reused across pages and draws (a scanned
/// book's per-page background, a repeated logo, an MRC foreground/mask pair):
/// the expensive codec decode (DCT/JPX/JBIG2/CCITT) runs once per unique
/// payload; every other draw is a hash probe returning a shared `Arc`.
///
/// Serving a cached decode is byte-identical to decoding again by
/// construction — codecs are deterministic pure functions of
/// `(payload, descriptor, params)`, all of which are part of
/// [`ImageCacheKey`], the footprint hint through the reduction level the
/// codec reports for it — and is asserted by `image_cache_tests`, including
/// for a page rendered at several sizes in any order.
#[derive(Debug)]
pub(crate) struct SharedImageCache {
    shards: Box<[std::sync::Mutex<ImageCacheShard>]>,
    total_budget_bytes: usize,
    total_bytes: std::sync::Mutex<usize>,
    clock: std::sync::atomic::AtomicU64,
    flights: std::sync::Mutex<HashMap<ImageCacheKey, Arc<ImageDecodeFlight>>>,
    /// Bounded negative cache of non-cancelled codec failures so repeated draws
    /// of a corrupt or oversized image do not re-run the failing codec on every
    /// draw or strip.
    failed: std::sync::Mutex<HashMap<ImageCacheKey, FailedDecodeEntry>>,
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    inserts: std::sync::atomic::AtomicU64,
}

#[derive(Debug, Clone)]
struct FailedDecodeEntry {
    max_pixels: u64,
    max_output_bytes: u64,
    max_working_bytes: u64,
    reason: Arc<str>,
    is_limit: bool,
}

#[derive(Debug, Default)]
struct ImageCacheShard {
    map: HashMap<ImageCacheKey, ImageCacheEntry>,
    /// Recency index (`last_used` clock to key). Clocks come from the cache's
    /// global counter, so the oldest entry overall is the minimum over the
    /// shards' first keys.
    lru: BTreeMap<u64, ImageCacheKey>,
}

#[derive(Debug)]
struct ImageCacheEntry {
    decoded: CodecSamples,
    charge: usize,
    last_used: u64,
}

#[derive(Debug)]
struct ImageDecodeFlight {
    state: std::sync::Mutex<ImageDecodeFlightState>,
    ready: std::sync::Condvar,
}

#[derive(Debug, Clone)]
enum ImageDecodeFlightState {
    Running,
    Succeeded(CodecSamples),
    Failed,
}

impl ImageDecodeFlight {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(ImageDecodeFlightState::Running),
            ready: std::sync::Condvar::new(),
        }
    }

    fn wait(&self) -> Option<CodecSamples> {
        let mut state = lock_unpoisoned(&self.state);
        while matches!(*state, ImageDecodeFlightState::Running) {
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        match &*state {
            ImageDecodeFlightState::Succeeded(decoded) => Some(decoded.clone()),
            ImageDecodeFlightState::Failed => None,
            ImageDecodeFlightState::Running => unreachable!("wait loop exits only when resolved"),
        }
    }
}

enum ImageCacheProbe<'a> {
    Hit(CodecSamples),
    Leader(ImageDecodeFlightGuard<'a>),
}

struct ImageDecodeFlightGuard<'a> {
    cache: &'a SharedImageCache,
    key: ImageCacheKey,
    flight: Arc<ImageDecodeFlight>,
    resolved: bool,
}

impl ImageDecodeFlightGuard<'_> {
    fn complete(mut self, decoded: &CodecSamples) {
        self.cache.insert(self.key, decoded.clone());
        self.cache
            .resolve_flight(self.key, &self.flight, Some(decoded.clone()));
        self.resolved = true;
    }
}

impl Drop for ImageDecodeFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.resolved {
            // Every early return, cancellation, decode error, and unwind takes
            // this path. Remove the failed producer before waking waiters so
            // exactly one of them can install a fresh retry flight.
            self.cache.resolve_flight(self.key, &self.flight, None);
        }
    }
}

impl SharedImageCache {
    /// Total budget: 96 MiB. Decoded full-page images are the largest cached
    /// objects in the renderer — a 300-dpi RGB page scan decodes to ~25 MiB —
    /// so the budget is sized to hold ~3 such full-page payloads (the
    /// background + foreground + mask of an MRC scan working set) or hundreds
    /// of ordinary shared XObjects, while staying well under a typical
    /// per-process raster budget. Larger would mostly retain images no future
    /// page revisits; smaller would evict an MRC triple mid-document.
    const DEFAULT_TOTAL_BYTES: usize = 96 * 1024 * 1024;
    const SHARDS: usize = 8;
    const MAX_FAILED_ENTRIES: usize = 256;

    pub(crate) fn new(total_bytes: usize) -> Self {
        let shards = (0..Self::SHARDS)
            .map(|_| std::sync::Mutex::new(ImageCacheShard::default()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            total_budget_bytes: total_bytes,
            total_bytes: std::sync::Mutex::new(0),
            clock: std::sync::atomic::AtomicU64::new(0),
            flights: std::sync::Mutex::new(HashMap::new()),
            failed: std::sync::Mutex::new(HashMap::new()),
            hits: std::sync::atomic::AtomicU64::new(0),
            misses: std::sync::atomic::AtomicU64::new(0),
            inserts: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn get_failed(
        &self,
        key: &ImageCacheKey,
        limits: &crate::image::DecodeLimits,
    ) -> Option<(Arc<str>, bool)> {
        let failed = lock_unpoisoned(&self.failed);
        let entry = failed.get(key)?;
        if entry.is_limit
            && (limits.max_pixels > entry.max_pixels
                || limits.max_output_bytes > entry.max_output_bytes
                || limits.max_working_bytes > entry.max_working_bytes)
        {
            return None;
        }
        Some((Arc::clone(&entry.reason), entry.is_limit))
    }

    fn insert_failed(
        &self,
        key: ImageCacheKey,
        limits: &crate::image::DecodeLimits,
        reason: Arc<str>,
        is_limit: bool,
    ) {
        let mut failed = lock_unpoisoned(&self.failed);
        if failed.len() >= Self::MAX_FAILED_ENTRIES && !failed.contains_key(&key) {
            failed.clear();
        }
        failed.insert(
            key,
            FailedDecodeEntry {
                max_pixels: limits.max_pixels,
                max_output_bytes: limits.max_output_bytes,
                max_working_bytes: limits.max_working_bytes,
                reason,
                is_limit,
            },
        );
    }

    /// Lifetime `(hits, misses, inserts)` for observability.
    pub(crate) fn stats(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.hits.load(Relaxed),
            self.misses.load(Relaxed),
            self.inserts.load(Relaxed),
        )
    }

    fn shard(&self, key: &ImageCacheKey) -> &std::sync::Mutex<ImageCacheShard> {
        &self.shards[(key.h0 >> 32) as usize % Self::SHARDS]
    }

    fn get(&self, key: &ImageCacheKey) -> Option<CodecSamples> {
        self.get_inner(key, true)
    }

    fn get_inner(&self, key: &ImageCacheKey, record_stats: bool) -> Option<CodecSamples> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut guard = lock_unpoisoned(self.shard(key));
        let shard = &mut *guard;
        let clock = self.clock.fetch_add(1, Relaxed);
        let Some(entry) = shard.map.get_mut(key) else {
            drop(guard);
            if record_stats {
                self.misses.fetch_add(1, Relaxed);
            }
            return None;
        };
        shard.lru.remove(&entry.last_used);
        entry.last_used = clock;
        shard.lru.insert(clock, *key);
        let decoded = entry.decoded.clone();
        drop(guard);
        if record_stats {
            self.hits.fetch_add(1, Relaxed);
        }
        Some(decoded)
    }

    /// Return a retained decode, wait for the current producer, or appoint the
    /// caller as the sole producer for this key. No cache/flight lock remains
    /// held while the codec runs through the returned leader guard.
    fn probe(&self, key: ImageCacheKey) -> ImageCacheProbe<'_> {
        loop {
            if let Some(decoded) = self.get(&key) {
                return ImageCacheProbe::Hit(decoded);
            }

            let flight = {
                let mut flights = lock_unpoisoned(&self.flights);
                if let Some(flight) = flights.get(&key) {
                    Arc::clone(flight)
                } else if let Some(decoded) = self.get_inner(&key, false) {
                    // The previous producer may have inserted and removed its
                    // flight between our first cache probe and this election.
                    return ImageCacheProbe::Hit(decoded);
                } else {
                    let flight = Arc::new(ImageDecodeFlight::new());
                    flights.insert(key, Arc::clone(&flight));
                    return ImageCacheProbe::Leader(ImageDecodeFlightGuard {
                        cache: self,
                        key,
                        flight,
                        resolved: false,
                    });
                }
            };

            if let Some(decoded) = flight.wait() {
                return ImageCacheProbe::Hit(decoded);
            }
            // A producer failed, was cancelled, or unwound. Retry election;
            // this caller still has its own decode context and cancellation.
        }
    }

    fn resolve_flight(
        &self,
        key: ImageCacheKey,
        flight: &Arc<ImageDecodeFlight>,
        decoded: Option<CodecSamples>,
    ) {
        *lock_unpoisoned(&flight.state) = match decoded {
            Some(decoded) => ImageDecodeFlightState::Succeeded(decoded),
            None => ImageDecodeFlightState::Failed,
        };
        {
            let mut flights = lock_unpoisoned(&self.flights);
            if flights
                .get(&key)
                .is_some_and(|current| Arc::ptr_eq(current, flight))
            {
                flights.remove(&key);
            }
        }
        flight.ready.notify_all();
    }

    fn insert(&self, key: ImageCacheKey, decoded: CodecSamples) {
        use std::sync::atomic::Ordering::Relaxed;
        self.inserts.fetch_add(1, Relaxed);
        // Decoded bytes plus fixed per-entry overhead (key, Arc control
        // block, map slot).
        let charge = decoded
            .samples
            .len()
            .saturating_add(decoded.alpha.as_ref().map_or(0, |alpha| alpha.len()))
            .saturating_add(std::mem::size_of::<ImageCacheEntry>())
            .saturating_add(64);
        // An entry larger than the complete cache budget cannot be admitted.
        // Active callers still retain their Arc; only revisit residency is lost.
        if charge > self.total_budget_bytes {
            return;
        }
        // Inserts are rare compared with hits. Serialize admission/eviction so
        // the eight hit shards retain their concurrency while physical retained
        // bytes obey one true global bound.
        let mut total_bytes = lock_unpoisoned(&self.total_bytes);
        let clock = self.clock.fetch_add(1, Relaxed);
        {
            let mut shard = lock_unpoisoned(self.shard(&key));
            if let Some(previous) = shard.map.insert(
                key,
                ImageCacheEntry {
                    decoded,
                    charge,
                    last_used: clock,
                },
            ) {
                *total_bytes = total_bytes.saturating_sub(previous.charge);
                shard.lru.remove(&previous.last_used);
            }
            shard.lru.insert(clock, key);
            *total_bytes = total_bytes.saturating_add(charge);
        }

        while *total_bytes > self.total_budget_bytes {
            // The oldest entry overall is the minimum of the shards' oldest
            // (each a `BTreeMap` first key), not a scan of every entry.
            let mut victim: Option<(usize, u64, ImageCacheKey)> = None;
            for (index, shard) in self.shards.iter().enumerate() {
                let shard = lock_unpoisoned(shard);
                if let Some((&clock, &key)) = shard.lru.first_key_value()
                    && victim.is_none_or(|(_, oldest, _)| clock < oldest)
                {
                    victim = Some((index, clock, key));
                }
            }
            let Some((index, clock, key)) = victim else {
                break;
            };
            let mut shard = lock_unpoisoned(&self.shards[index]);
            // A hit between the peek and this lock moved the entry to a newer
            // clock; leave it and pick again.
            if shard
                .map
                .get(&key)
                .is_some_and(|entry| entry.last_used == clock)
            {
                shard.lru.remove(&clock);
                if let Some(removed) = shard.map.remove(&key) {
                    *total_bytes = total_bytes.saturating_sub(removed.charge);
                }
            }
        }
    }

    /// Drop every retained decode. Decodes in flight finish and are
    /// inserted as usual; pages being rendered keep the samples they hold.
    pub(crate) fn clear(&self) {
        // Same lock order as `insert`: the byte total, then each shard.
        let mut total_bytes = lock_unpoisoned(&self.total_bytes);
        for shard in self.shards.iter() {
            let mut shard = lock_unpoisoned(shard);
            shard.map.clear();
            shard.lru.clear();
        }
        *total_bytes = 0;
        lock_unpoisoned(&self.failed).clear();
    }

    /// Test-only retained entry count across shards.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| lock_unpoisoned(s).map.len())
            .sum()
    }

    /// Retained byte total across shards.
    pub(crate) fn retained_bytes(&self) -> usize {
        *lock_unpoisoned(&self.total_bytes)
    }
}

impl Default for SharedImageCache {
    fn default() -> Self {
        Self::new(Self::DEFAULT_TOTAL_BYTES)
    }
}

/// A shading paint prepared for one render request: the ramp resolved to
/// bytes, plus the device→shading-space transform and axis geometry needed to
/// map each device pixel to a ramp index (advice §1 — resolved once, then a
/// per-pixel kernel). The per-pixel evaluation is the documented baseline;
/// span-linear ramp stepping is the noted optimization seam.
#[derive(Debug, Clone)]
pub struct PreparedShading {
    pub kind: ShadingSpanKind,
    /// Maps a device point back into the shading's coordinate space.
    pub inv: Matrix,
    /// Straight RGBA color store: the ramp for Axial/Radial (index 0 =
    /// domain start), the row-major sample grid for `Grid`, the row-major
    /// pre-rasterized device pixels for `Layer`.
    pub ramp: Vec<[u8; 4]>,
    /// Extend past the axis start / end (Axial/Radial only).
    pub extend: [bool; 2],
    /// `/Background` straight RGBA, painted where the shading geometry does
    /// not reach (pattern fills only; ignored for `sh` per §8.7.4.3).
    pub background: Option<[u8; 4]>,
    /// The shading's `/BBox` clip (§8.7.4.3) as a device-space axis-aligned
    /// box `[x0, y0, x1, y1]`: pixels outside it are not painted. Exact for
    /// axis-aligned / flipped CTMs (the common case); a conservative AABB of
    /// the transformed box under rotation.
    pub bbox: Option<[f32; 4]>,
}

/// Axis geometry for the per-pixel parameter, precomputed in shading space.
#[derive(Debug, Clone, Copy)]
pub enum ShadingSpanKind {
    Axial {
        p0: [f64; 2],
        d: [f64; 2],
        dd: f64,
    },
    Radial {
        c0: [f64; 3],
        c1: [f64; 3],
    },
    /// Type 1 (function-based): `inv` maps device → `/Domain` space; the
    /// pre-sampled `gw × gh` grid lives in `ramp` (row-major, `t`-major).
    Grid {
        domain: [f64; 4],
        gw: usize,
        gh: usize,
    },
    /// Mesh shadings (types 4–7), pre-rasterized at lowering into a
    /// device-space RGBA layer in `ramp` (row-major over `w × h`, alpha 0 =
    /// not painted). `(x0, y0)` is the layer's device origin.
    Layer {
        x0: i32,
        y0: i32,
        w: usize,
        h: usize,
    },
}

/// Fast-path classification of a draw (advice §5). Extended as features land.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawClass {
    /// Axis-aligned, integer-aligned, opaque rectangle → direct row fill, no
    /// coverage generation.
    OpaqueRect,
    /// Any other solid fill → analytic coverage + span dispatch.
    SolidPath,
}

/// One lowered draw command. Geometry lives in the page's shared arenas; this
/// record is small and pointer-free.
#[derive(Debug, Clone)]
pub struct PreparedCommand {
    /// Diagnostic attribution only: the containing construct this operation
    /// came from. Never read while painting — see
    /// [`crate::render_cpu::attribution`].
    pub origin: crate::page_ir::PaintOrigin,
    pub class: DrawClass,
    /// `[start, end)` range into [`CpuPreparedPage::subpaths`].
    pub subpath_range: (u32, u32),
    pub rule: FillRule,
    /// Straight-alpha color bytes.
    pub rgb: [u8; 3],
    /// Premultiplied pixel for the opaque fast path (`[r, g, b, 255]`).
    pub premul: [u8; 4],
    /// Constant coverage-independent alpha (`ca`·color.a), 0..=255.
    pub alpha: u8,
    /// True when `alpha == 255` and the color is fully opaque.
    pub opaque: bool,
    /// Device-space integer bounds (already culled to the output and to the
    /// active clip's rectangular envelope).
    pub bounds: DeviceRect,
    /// Active clip at this command, if any (index into
    /// [`CpuPreparedPage::clips`]).
    pub clip: Option<u32>,
    /// Whether the active clip chain includes a non-rectangular clip that
    /// needs an `Alpha8` mask. Purely-rectangular clips are handled by
    /// `bounds` alone.
    pub clip_has_mask: bool,
    /// Blend mode (`Normal` uses the fast source-over path; separable modes
    /// use the general blend compositor).
    pub blend: crate::page_ir::BlendMode,
    /// When set, the fill is painted with this shading (per-pixel color from
    /// the ramp) instead of the solid `rgb`; coverage still applies.
    pub shading: Option<Box<PreparedShading>>,
    /// Optional `/ImageMask` coverage for a shading-painted stencil. The path
    /// bounds the image placement; this image supplies the authored per-pixel
    /// stencil coverage before the shading color is composited.
    pub stencil: Option<Box<crate::render_cpu::image::PreparedImage>>,
}

/// One placed occurrence of a cached glyph: a shared coverage bitmap and the
/// device coordinate of its top-left pixel (glyph origin already snapped to the
/// pixel grid and offset by the bitmap bearing).
#[derive(Debug, Clone)]
pub struct GlyphPlacement {
    pub bitmap: Arc<GlyphBitmap>,
    /// Device x of the bitmap's left column.
    pub dx: i32,
    /// Device y of the bitmap's top row.
    pub dy: i32,
}

/// A glyph run rendered from the shared glyph coverage cache (PDFium's
/// per-run accumulate-and-blit): a batch of cached-bitmap placements sharing one
/// solid color, alpha, clip, and blend. The heavy per-glyph raster is already
/// done and memoized; execution blits each bitmap through `blend_mask`.
#[derive(Debug, Clone)]
pub struct PreparedGlyphRun {
    /// Diagnostic attribution only: the containing construct this operation
    /// came from. Never read while painting — see
    /// [`crate::render_cpu::attribution`].
    pub origin: crate::page_ir::PaintOrigin,
    pub placements: Vec<GlyphPlacement>,
    pub rgb: [u8; 3],
    pub alpha: u8,
    pub opaque: bool,
    /// Device bounds (run bbox intersected with the active clip envelope).
    pub bounds: DeviceRect,
    pub clip: Option<u32>,
    pub clip_has_mask: bool,
    pub blend: crate::page_ir::BlendMode,
    /// A shading-pattern text fill: color each covered pixel from this shading
    /// instead of `rgb` (which is then a placeholder). `None` for solid text.
    pub shading: Option<Box<PreparedShading>>,
}

/// A clip in the persistent clip graph (advice §8). Dense `u32` ids; the
/// draw loop indexes vectors, never a hash map.
#[derive(Debug, Clone)]
pub struct PreparedClip {
    pub parent: Option<u32>,
    /// Intersection of this clip and all rectangular ancestors, culled to the
    /// output — the rectangular envelope of the whole chain.
    pub bounds: DeviceRect,
    /// The part of `bounds` a mask for this clip covers: `bounds` cut to the
    /// rows being painted ([`CpuPreparedPage::rows`]), which is all of it
    /// unless the page is rendered in strips. A strip then builds and holds
    /// each mask over its own rows only. `bounds` itself stays whole: draw
    /// bounds are cut by it before the strip's rows are, and the row extents
    /// recorded for the other strips ([`OpExtents`]) must not depend on the
    /// strip that recorded them.
    pub mask_bounds: DeviceRect,
    pub kind: ClipKind,
    /// True if this clip or any ancestor is a path clip (needs a mask).
    pub has_mask: bool,
    /// The nearest path clip at or above this one — the clip whose mask a draw
    /// under this clip actually uses. Every rect descendant of a given path clip
    /// shares one `mask_source`, so the path is rasterized **once** and cached,
    /// not rebuilt per descendant. `None` when the chain is purely rectangular.
    /// A shared map-boundary clip with N rect children collapses from N large
    /// mask builds (and N cached masks) to one.
    pub mask_source: Option<u32>,
}

#[derive(Debug, Clone)]
pub enum ClipKind {
    /// Purely rectangular: fully captured by `bounds`, no mask.
    Rect,
    /// A non-rectangular path clip contributing an `Alpha8` mask.
    Path {
        subpath_range: (u32, u32),
        rule: FillRule,
    },
}

/// A composited transparency group (advice §9). `bounds` is the device-space
/// union of the group's content — the size of the bounded offscreen surface.
#[derive(Debug, Clone)]
pub struct PreparedGroup {
    pub bounds: DeviceRect,
    /// Constant alpha applied when compositing the group back.
    pub opacity: u8,
    pub blend: crate::page_ir::BlendMode,
    pub isolated: bool,
    /// Knockout group (§11.6.6): every element composites against the
    /// group's *initial* backdrop, later elements replacing earlier ones
    /// where they overlap.
    pub knockout: bool,
}

/// A tiling-pattern fill prepared for one render request. The fill shape is a
/// device-space clip mask; the cell is replicated across the lattice that
/// covers the fill's device bounds, each instance rendered under its tile
/// transform (advice §1 — geometry resolved once, tiles enumerated up front).
#[derive(Debug, Clone)]
pub struct PreparedTiling {
    /// Diagnostic attribution only: the containing construct this operation
    /// came from. Never read while painting — see
    /// [`crate::render_cpu::attribution`].
    pub origin: crate::page_ir::PaintOrigin,
    /// Device bounds of the fill (clipped to output and to the active clip).
    pub bounds: DeviceRect,
    pub clip: Option<u32>,
    pub clip_has_mask: bool,
    /// The fill path's device-space subpaths (for the shape mask).
    pub fill_subpaths: (u32, u32),
    pub fill_rule: FillRule,
    pub alpha: u8,
    pub cell: Arc<CompiledPage>,
    /// Pattern space → device.
    pub pattern_to_device: Matrix,
    pub uncolored: bool,
    /// Straight RGBA under-color for an uncolored (PaintType 2) pattern.
    pub under: [u8; 4],
    pub color_policy: crate::render_api::RenderColorPolicy,
    /// Device transforms, one per lattice tile that overlaps `bounds`.
    pub tiles: Vec<Matrix>,
    /// Blend mode compositing the pattern layer onto the backdrop (`Normal`
    /// keeps the integer source-over path).
    pub blend: crate::page_ir::BlendMode,
    /// When set, an `/ImageMask` stencil painted with this tiling pattern: the
    /// pattern shows only through the stencil's coverage (§8.9.6.2 — an image
    /// mask is painted with the current fill colour, which may be a pattern).
    /// `None` for an ordinary path-shaped tiling fill (byte-identical there).
    pub stencil: Option<Box<crate::render_cpu::image::PreparedImage>>,
}

/// One entry in the executable op stream: a draw, or a transparency-group
/// scope. Group nesting is expressed by a matching `BeginGroup`/`EndGroup`
/// pair; `BeginGroup.end` is the index of its `EndGroup` for O(1) skipping.
#[derive(Debug, Clone)]
pub enum PreparedOp {
    Draw(PreparedCommand),
    /// A run of cached glyph coverage bitmaps blitted at snapped origins.
    GlyphRun(Box<PreparedGlyphRun>),
    /// A tiling-pattern fill (rendered by replicating the cell).
    TiledFill(Box<PreparedTiling>),
    /// An image blit (sampled per device pixel).
    Image(Box<crate::render_cpu::image::PreparedImage>),
    BeginGroup {
        group: PreparedGroup,
        end: u32,
    },
    EndGroup,
    /// Render the ops `[i+1, content_end)` into a `bounds`-sized offscreen,
    /// derive the per-pixel mask (luminosity or alpha), and push it as the
    /// active soft mask; execution continues at `content_end`.
    PushSoftMask {
        kind: crate::page_ir::MaskKind,
        /// `/TR` sampled to a 256-entry LUT (`None` = identity), applied
        /// after mask derivation (and to the outside-extent value).
        transfer: Option<crate::page_ir::TransferLut>,
        content_end: u32,
        bounds: DeviceRect,
    },
    /// `/SMask /None`: push a "no mask" onto the soft-mask stack.
    PushSoftMaskNone,
    /// Pop the active soft mask (at the end of its graphics-state scope).
    PopSoftMask,
}

/// Observable degradations recorded while lowering a page — today, image
/// draws that were **dropped** because their codec (JPX/DCT/JBIG2/CCITT) could
/// not decode. Without this, a failed decode silently produced a blank draw:
/// a page whose only content was an undecodable image rendered white and
/// masqueraded as a clean pass (the "610 silent-blank JPX pages", DEFERRED.md
/// corpus item 1 / Workstream B3). Interior mutability lets the ctx-less
/// decode path (which reads `codecs`/`decode_limits` from the prepared page
/// immutably) record a degradation without a mutable reborrow. The page is
/// request-local and never crosses threads.
#[derive(Debug, Default)]
pub struct RenderDiagnostics {
    /// Count of draws dropped or approximated this page.
    degraded_draws: std::cell::Cell<u32>,
    /// The display op being lowered, as its index in the page.
    op: std::cell::Cell<usize>,
    /// The op of each image or image mask that was dropped, in op order, so
    /// strips that meet the same draw report it once.
    dropped_images: std::cell::RefCell<Vec<usize>>,
    /// An image was dropped for a resource limit, not for damaged data.
    limit_reached: std::cell::Cell<bool>,
    /// A bounded sample of human-readable reasons (codec + error).
    notes: std::cell::RefCell<Vec<String>>,
}

impl RenderDiagnostics {
    /// Cap on retained note strings; the counter is always exact.
    const MAX_NOTES: usize = 32;

    /// Attribute what follows to display op `index`.
    fn begin_op(&self, index: usize) {
        self.op.set(index);
    }

    /// Record one image or image mask that could not be decoded.
    pub(crate) fn note_dropped_image(&self, reason: String, limit: bool) {
        self.dropped_images.borrow_mut().push(self.op.get());
        self.limit_reached.set(self.limit_reached.get() | limit);
        self.note_degraded(reason);
    }

    /// Images and image masks dropped.
    pub fn dropped_images(&self) -> u32 {
        u32::try_from(self.dropped_images.borrow().len()).unwrap_or(u32::MAX)
    }

    /// Whether a resource limit dropped any of them.
    pub fn limit_reached(&self) -> bool {
        self.limit_reached.get()
    }

    /// Add the images another strip of the same page dropped. A draw both
    /// strips dropped counts once.
    pub(crate) fn merge_strip(&self, other: &Self) {
        let mut mine = self.dropped_images.borrow_mut();
        let theirs = other.dropped_images.borrow();
        let mut merged = Vec::with_capacity(mine.len().max(theirs.len()));
        let (mut a, mut b) = (mine.iter().peekable(), theirs.iter().peekable());
        while let Some(&next) = a.peek().into_iter().chain(b.peek()).min() {
            merged.push(*next);
            a.next_if_eq(&next);
            b.next_if_eq(&next);
        }
        *mine = merged;
        self.limit_reached
            .set(self.limit_reached.get() | other.limit_reached.get());
        let mut notes = self.notes.borrow_mut();
        for note in other.notes.borrow().iter() {
            if notes.len() < Self::MAX_NOTES && !notes.contains(note) {
                notes.push(note.clone());
            }
        }
    }

    /// Record one degraded draw and (up to the cap) its reason.
    pub(crate) fn note_degraded(&self, reason: String) {
        self.degraded_draws.set(self.degraded_draws.get() + 1);
        let mut notes = self.notes.borrow_mut();
        if notes.len() < Self::MAX_NOTES {
            notes.push(reason);
        }
    }

    pub fn degraded_draws(&self) -> u32 {
        self.degraded_draws.get()
    }

    pub fn notes(&self) -> std::cell::Ref<'_, Vec<String>> {
        self.notes.borrow()
    }
}

/// A page lowered for one CPU render request.
#[derive(Debug)]
pub struct CpuPreparedPage {
    pub size: DeviceSize,
    pub ops: Vec<PreparedOp>,
    pub clips: Vec<PreparedClip>,
    /// Flattened device-space points, shared by all commands and clips.
    pub points: Vec<[f32; 2]>,
    /// `(start, end)` ranges into `points`, one per subpath.
    pub subpaths: Vec<(usize, usize)>,
    /// The backend's injected codec registry (cheap Arc clone), used when
    /// lowering codec-encoded images — including inside nested
    /// tiling-pattern cells lowered during execution.
    pub codecs: crate::image::CodecRegistry,
    /// Per-request decode bounds (derived from `RenderLimits`).
    pub decode_limits: crate::image::DecodeLimits,
    /// Glyph grid-fitting policy for this request (fonts.md Font Phase 4).
    pub hinting: crate::font::HintingPolicy,
    /// Recoloring contract for visible page paint. Nested soft-mask content
    /// always lowers with `Original` so mask luminosity remains semantic.
    pub color_policy: crate::render_api::RenderColorPolicy,
    /// Degradations observed while lowering (dropped codec draws). Surfaced
    /// into `RenderStats` so a silent blank can never pass unnoticed.
    pub diagnostics: RenderDiagnostics,
    /// The backend's document-scoped decoded-image cache (cheap Arc clone),
    /// consulted by codec decodes — including inside nested tiling-pattern
    /// cells lowered during execution. `None` = decode per draw.
    pub(crate) image_cache: Option<Arc<SharedImageCache>>,
    /// The request's image decode floor ([`crate::render_cpu::CpuRenderOptions`]), as the
    /// linear map from this page's device space to the reference raster's:
    /// every image decodes at no less than its footprint there. Tiling cells
    /// inherit it (their device space differs from the page's by a
    /// translation only). `None` = each image decodes for its own footprint.
    pub(crate) decode_floor: Option<Matrix>,
    /// Reference extent for the corrupt-geometry limit
    /// ([`device_bounds_sane`]), in device pixels: the largest absolute
    /// coordinate of the page's crop box in this render's device space, and
    /// at least the output size. A region crop (a translated page in a small
    /// output) keeps the page's own scale, so page-spanning paths far from
    /// the window's origin are not mistaken for corrupt geometry (B11).
    pub(crate) sanity_extent: f32,
    /// Device rows `[first, end)` this lowering paints: every op's bounds are
    /// clamped to them, in the same absolute device coordinates as a whole
    /// page (nothing is translated, so the rows that are painted come out
    /// byte-identical to a one-pass render). `(0, u32::MAX)` is the whole
    /// page. See `docs/plans/strip-rendering-2026-11-20.md`.
    pub(crate) rows: (u32, u32),
    /// Device rows `[first, end)` the IR op being lowered would paint with
    /// no row window: the union of its ops' bounds before they are clamped
    /// to [`Self::rows`]. Reset per IR op; see [`OpExtents`].
    pub(crate) op_extent: Option<(i32, i32)>,
    /// Decodes kept for the later strips of this render: see [`StripDecodes`].
    pub(crate) strip_decodes: Option<Arc<StripDecodes>>,
    /// Fine-grained timing and codec counters. Interior mutability is used
    /// because image decode helpers deliberately receive `&CpuPreparedPage`.
    #[cfg(feature = "profiling")]
    pub(crate) profile: std::cell::RefCell<crate::profiling::ProfileReport>,
    /// Optional warm-decode state used only by profiling experiments.
    #[cfg(feature = "profiling")]
    pub(crate) decode_cache: Option<DecodedImageCache>,
    /// Lowering hot-path attribution, flushed into `profile` once per page.
    #[cfg(feature = "profiling")]
    pub(crate) lower_prof: LowerProf,
}

impl CpuPreparedPage {
    #[cfg(feature = "profiling")]
    pub(crate) fn profile_report(&self) -> crate::profiling::ProfileReport {
        self.profile.borrow().clone()
    }
}

/// Exclusive lowering buckets for [`LowerProf::lap`]. The op loop laps at each
/// operation boundary for the previous op's kind; `lower_fill` and the stroke
/// expander lap at their internal boundaries, so every nanosecond of
/// `render.lower.total` lands in exactly one bucket.
#[cfg(feature = "profiling")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum LowerBucket {
    State = 0,
    Clip,
    FillFlatten,
    FillFinish,
    StrokeFlatten,
    StrokeExpand,
    StrokeFinish,
    Glyph,
    Image,
    Other,
    /// Counting passes that exist only for this report.
    Census,
}

#[cfg(feature = "profiling")]
const LOWER_BUCKETS: usize = 11;

/// Plain-field lowering attribution (feature `profiling`): exclusive stage
/// time plus the geometry counts that predict what each candidate optimization
/// could remove (curve device sizes, stroke polygon amplification, work done
/// for draws that are then culled).
#[cfg(feature = "profiling")]
#[derive(Debug, Clone, Default)]
pub(crate) struct LowerProf {
    /// Set for tiling cells: a cell is lowered once per tile instance, often
    /// tens of thousands of times, so it records nothing (the executor times
    /// cell lowering as a whole).
    disabled: bool,
    lap: Option<crate::profiling::Lap>,
    ns: [u64; LOWER_BUCKETS],
    clock_reads: u64,
    fill_ops: u64,
    stroke_ops: u64,
    clip_ops: u64,
    // Fill and clip path geometry.
    fill_lines: u64,
    fill_curves: u64,
    fill_points: u64,
    /// Segments an error-bounded (1/8 px) flattener would emit for the fill
    /// curves that today take 16 each.
    fill_curve_segments_adaptive: u64,
    /// Fill curves by predicted adaptive segment count: 1, 2, 3-4, 5-8,
    /// 9-16, more than 16.
    fill_curve_bins: [u64; 6],
    clip_rects: u64,
    clip_paths: u64,
    clip_lines: u64,
    clip_curves: u64,
    clip_path_points: u64,
    // Stroke geometry and polygon amplification.
    stroke_dashed_ops: u64,
    stroke_lines: u64,
    stroke_curves: u64,
    stroke_curve_segments_adaptive: u64,
    stroke_polylines: u64,
    stroke_centerline_points: u64,
    stroke_dash_pieces: u64,
    stroke_out_subpaths: u64,
    stroke_out_points: u64,
    stroke_quads: u64,
    stroke_tris: u64,
    stroke_disks: u64,
    stroke_other_polys: u64,
    stroke_join_round: u64,
    stroke_join_miter: u64,
    stroke_join_bevel: u64,
    /// Strokes by device half-width: at most 0.5 px, 1.6 px, 6.5 px, wider.
    stroke_hw_bins: [u64; 4],
    /// Interior polyline vertices (each gets a join today), and the subset a
    /// ribbon stroker could pass through within 1/8 px.
    stroke_vertices_interior: u64,
    stroke_vertices_smooth: u64,
    // Work done for draws that were then dropped.
    cull_fill_insane: u64,
    cull_fill_clipped: u64,
    cull_fill_clipped_points: u64,
    cull_stroke_insane: u64,
    cull_stroke_clipped: u64,
    cull_stroke_clipped_points: u64,
}

#[cfg(feature = "profiling")]
impl LowerProf {
    /// Charge the time since the previous lap to `bucket`.
    #[inline]
    pub(crate) fn lap(&mut self, bucket: LowerBucket) {
        if self.disabled {
            return;
        }
        match self.lap.as_mut() {
            Some(lap) => {
                self.ns[bucket as usize] += lap.lap_ns();
                self.clock_reads += 1;
            }
            None => self.lap = Some(crate::profiling::Lap::start()),
        }
    }

    /// Device-space second-difference bound of a cubic, which fixes how many
    /// uniform segments keep the chord error within a tolerance.
    fn adaptive_segments(ctm: Matrix, p0: Point, c1: Point, c2: Point, p3: Point) -> u64 {
        const TOLERANCE_PX: f64 = 0.125;
        let dev = |dx: f64, dy: f64| {
            let x = ctm.a * dx + ctm.c * dy;
            let y = ctm.b * dx + ctm.d * dy;
            (x * x + y * y).sqrt()
        };
        let d1 = dev(p0.x - 2.0 * c1.x + c2.x, p0.y - 2.0 * c1.y + c2.y);
        let d2 = dev(c1.x - 2.0 * c2.x + p3.x, c1.y - 2.0 * c2.y + p3.y);
        let d = d1.max(d2);
        if !d.is_finite() {
            return CURVE_SEGMENTS as u64;
        }
        ((0.75 * d / TOLERANCE_PX).sqrt().ceil() as u64).clamp(1, 256)
    }

    /// Count a path's lines and curves and the adaptive segment estimate.
    fn path_census(path: &PathData, ctm: Matrix) -> (u64, u64, u64, [u64; 6]) {
        let (mut lines, mut curves, mut adaptive) = (0u64, 0u64, 0u64);
        let mut bins = [0u64; 6];
        let mut pt = 0usize;
        let mut last = Point::default();
        for verb in path.verbs.iter() {
            match verb {
                PathVerb::MoveTo => {
                    if let Some(p) = path.points.get(pt) {
                        last = *p;
                    }
                    pt += 1;
                }
                PathVerb::LineTo => {
                    lines += 1;
                    if let Some(p) = path.points.get(pt) {
                        last = *p;
                    }
                    pt += 1;
                }
                PathVerb::CurveTo => {
                    curves += 1;
                    if let (Some(c1), Some(c2), Some(p3)) = (
                        path.points.get(pt),
                        path.points.get(pt + 1),
                        path.points.get(pt + 2),
                    ) {
                        let n = Self::adaptive_segments(ctm, last, *c1, *c2, *p3);
                        adaptive += n;
                        let bin = match n {
                            1 => 0,
                            2 => 1,
                            3..=4 => 2,
                            5..=8 => 3,
                            9..=16 => 4,
                            _ => 5,
                        };
                        bins[bin] += 1;
                        last = *p3;
                    }
                    pt += 3;
                }
                PathVerb::Close => {}
            }
        }
        (lines, curves, adaptive, bins)
    }

    /// Count the interior vertices of flattened stroke polylines and those a
    /// ribbon stroker could pass through (turn small enough that a mitered
    /// outline stays within 1/8 px of the round/bevel one, and the curvature
    /// radius at least the half-width so inner offsets cannot cross).
    fn vertex_census(&mut self, polylines: &[(Vec<[f32; 2]>, bool)], hw: f32) {
        const TOLERANCE_PX: f64 = 0.125;
        let hw = f64::from(hw);
        for (poly, closed) in polylines {
            let n = poly.len();
            self.stroke_polylines += 1;
            self.stroke_centerline_points += n as u64;
            if n < 3 {
                continue;
            }
            let range = if *closed { 0..n } else { 1..n - 1 };
            for i in range {
                let prev = poly[(i + n - 1) % n];
                let v = poly[i];
                let next = poly[(i + 1) % n];
                let (ax, ay) = (f64::from(v[0] - prev[0]), f64::from(v[1] - prev[1]));
                let (bx, by) = (f64::from(next[0] - v[0]), f64::from(next[1] - v[1]));
                let (la, lb) = ((ax * ax + ay * ay).sqrt(), (bx * bx + by * by).sqrt());
                self.stroke_vertices_interior += 1;
                if la <= 1e-12 || lb <= 1e-12 {
                    continue;
                }
                let c = ((ax * bx + ay * by) / (la * lb)).clamp(-1.0, 1.0);
                let q = (1.0 + c) / 2.0;
                let ratio = TOLERANCE_PX / hw.max(1e-9);
                let spread_ok = (1.0 - q) * (1.0 - q) <= ratio * ratio * q;
                let min_len = la.min(lb);
                let radius_ok =
                    c > -1.0 && hw * hw * (1.0 - c) / (1.0 + c) <= 0.25 * min_len * min_len;
                if spread_ok && radius_ok {
                    self.stroke_vertices_smooth += 1;
                }
            }
        }
    }

    /// Classify the polygons a stroke expansion appended, by vertex count.
    fn stroke_output_census(&mut self, subpaths: &[(usize, usize)]) {
        for &(start, end) in subpaths {
            let n = end - start;
            self.stroke_out_subpaths += 1;
            self.stroke_out_points += n as u64;
            match n {
                4 => self.stroke_quads += 1,
                3 => self.stroke_tris += 1,
                16 => self.stroke_disks += 1,
                _ => self.stroke_other_polys += 1,
            }
        }
    }

    fn flush_into(&mut self, out: &mut crate::profiling::ProfileReport) {
        const BUCKET_NAMES: [&str; LOWER_BUCKETS] = [
            "lower.x.state",
            "lower.x.clip",
            "lower.x.fill_flatten",
            "lower.x.fill_finish",
            "lower.x.stroke_flatten",
            "lower.x.stroke_expand",
            "lower.x.stroke_finish",
            "lower.x.glyph",
            "lower.x.image",
            "lower.x.other",
            "lower.x.census",
        ];
        for (name, ns) in BUCKET_NAMES.iter().zip(self.ns) {
            if ns != 0 {
                out.add_duration(name, std::time::Duration::from_nanos(ns));
            }
        }
        let counters: [(&'static str, u64); 45] = [
            ("lower.clock_reads", self.clock_reads),
            ("lower.in.fill_ops", self.fill_ops),
            ("lower.in.stroke_ops", self.stroke_ops),
            ("lower.in.clip_ops", self.clip_ops),
            ("lower.fill.lines", self.fill_lines),
            ("lower.fill.curves", self.fill_curves),
            ("lower.fill.points", self.fill_points),
            (
                "lower.fill.curve_segments_adaptive",
                self.fill_curve_segments_adaptive,
            ),
            ("lower.fill.curves_n1", self.fill_curve_bins[0]),
            ("lower.fill.curves_n2", self.fill_curve_bins[1]),
            ("lower.fill.curves_n3_4", self.fill_curve_bins[2]),
            ("lower.fill.curves_n5_8", self.fill_curve_bins[3]),
            ("lower.fill.curves_n9_16", self.fill_curve_bins[4]),
            ("lower.fill.curves_n_gt16", self.fill_curve_bins[5]),
            ("lower.clip.rects", self.clip_rects),
            ("lower.clip.paths", self.clip_paths),
            ("lower.clip.lines", self.clip_lines),
            ("lower.clip.curves", self.clip_curves),
            ("lower.clip.path_points", self.clip_path_points),
            ("lower.stroke.dashed_ops", self.stroke_dashed_ops),
            ("lower.stroke.lines", self.stroke_lines),
            ("lower.stroke.curves", self.stroke_curves),
            (
                "lower.stroke.curve_segments_adaptive",
                self.stroke_curve_segments_adaptive,
            ),
            ("lower.stroke.polylines", self.stroke_polylines),
            (
                "lower.stroke.centerline_points",
                self.stroke_centerline_points,
            ),
            ("lower.stroke.dash_pieces", self.stroke_dash_pieces),
            ("lower.stroke.out_subpaths", self.stroke_out_subpaths),
            ("lower.stroke.out_points", self.stroke_out_points),
            ("lower.stroke.quads", self.stroke_quads),
            ("lower.stroke.tris", self.stroke_tris),
            ("lower.stroke.disks", self.stroke_disks),
            ("lower.stroke.other_polys", self.stroke_other_polys),
            ("lower.stroke.join_round_ops", self.stroke_join_round),
            ("lower.stroke.join_miter_ops", self.stroke_join_miter),
            ("lower.stroke.join_bevel_ops", self.stroke_join_bevel),
            ("lower.stroke.hw_le_0_5px_ops", self.stroke_hw_bins[0]),
            ("lower.stroke.hw_le_1_6px_ops", self.stroke_hw_bins[1]),
            ("lower.stroke.hw_le_6_5px_ops", self.stroke_hw_bins[2]),
            ("lower.stroke.hw_gt_6_5px_ops", self.stroke_hw_bins[3]),
            (
                "lower.stroke.vertices_interior",
                self.stroke_vertices_interior,
            ),
            ("lower.stroke.vertices_smooth", self.stroke_vertices_smooth),
            ("lower.cull.fill_insane", self.cull_fill_insane),
            ("lower.cull.fill_clipped", self.cull_fill_clipped),
            (
                "lower.cull.fill_clipped_points",
                self.cull_fill_clipped_points,
            ),
            ("lower.cull.stroke_clipped", self.cull_stroke_clipped),
        ];
        for (name, count) in counters {
            if count != 0 {
                out.increment(name, count);
            }
        }
        if self.cull_stroke_insane != 0 {
            out.increment("lower.cull.stroke_insane", self.cull_stroke_insane);
        }
        if self.cull_stroke_clipped_points != 0 {
            out.increment(
                "lower.cull.stroke_clipped_points",
                self.cull_stroke_clipped_points,
            );
        }
        *self = Self::default();
    }
}

/// Curve flattening tolerance as a fixed subdivision count. A device-error
/// adaptive flattener is a measurable later optimization; this is the correct,
/// simple baseline.
const CURVE_SEGMENTS: usize = 16;

/// Lower `page` for a specific device transform and output size. `codecs`
/// and `decode_limits` govern the decoding of codec-encoded images.
// In-crate callers all use richer entry points now; this remains the plain
// profiling/bench entry (`CpuBackend::prepare_profiled`).
#[cfg_attr(not(feature = "profiling"), allow(dead_code))]
pub fn lower(
    page: &CompiledPage,
    base: Matrix,
    size: DeviceSize,
    codecs: &crate::image::CodecRegistry,
    decode_limits: &crate::image::DecodeLimits,
    hinting: crate::font::HintingPolicy,
) -> CpuPreparedPage {
    lower_impl(
        page,
        base,
        size,
        codecs,
        decode_limits,
        hinting,
        crate::render_api::RenderColorPolicy::Original,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        #[cfg(feature = "profiling")]
        None,
        #[cfg(feature = "profiling")]
        true,
    )
}

/// Lower a nested tiling-pattern cell during execution.
///
/// Tile-invariant work is hoisted out of the per-tile-instance loop (A3,
/// "lower once" — the *geometry* must still be lowered per instance, see
/// `render_tiling`): the outer page's decoded-image cache is propagated so a
/// cell's codec images decode once per render rather than once per tile, and
/// the caller passes one `FontProgramCache` reused across every instance so a
/// text cell parses each embedded font once per render (parsing is
/// transform-independent, so reuse is byte-identical by construction).
pub(crate) fn lower_cell(
    page: &CompiledPage,
    base: Matrix,
    size: DeviceSize,
    outer: &CpuPreparedPage,
    color_policy: crate::render_api::RenderColorPolicy,
    font_cache: &mut FontProgramCache,
) -> CpuPreparedPage {
    lower_impl(
        page,
        base,
        size,
        &outer.codecs,
        &outer.decode_limits,
        outer.hinting,
        color_policy,
        Some(font_cache),
        None,
        None,
        outer.image_cache.as_ref(),
        outer.decode_floor,
        false,
        None,
        #[cfg(feature = "profiling")]
        outer.decode_cache.clone(),
        #[cfg(feature = "profiling")]
        false,
    )
}

/// Lower while reusing parsed font programs owned by one render worker, backed
/// by a document-scoped shared parse cache for Type 1 / bare-CFF programs and a
/// document-scoped rendered-glyph coverage cache.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_with_font_cache(
    page: &CompiledPage,
    base: Matrix,
    size: DeviceSize,
    codecs: &crate::image::CodecRegistry,
    decode_limits: &crate::image::DecodeLimits,
    hinting: crate::font::HintingPolicy,
    color_policy: crate::render_api::RenderColorPolicy,
    font_cache: &mut FontProgramCache,
    shared_fonts: Option<&SharedFontProgramCache>,
    shared_glyphs: Option<&SharedGlyphCache>,
    shared_images: Option<&Arc<SharedImageCache>>,
    decode_floor: Option<Matrix>,
    sink: Option<&mut LowerSink<'_>>,
) -> CpuPreparedPage {
    lower_impl(
        page,
        base,
        size,
        codecs,
        decode_limits,
        hinting,
        color_policy,
        Some(font_cache),
        shared_fonts,
        shared_glyphs,
        shared_images,
        decode_floor,
        false,
        sink,
        #[cfg(feature = "profiling")]
        None,
        #[cfg(feature = "profiling")]
        true,
    )
}

/// Lower for a raster backend that consumes vector draw commands directly.
///
/// Visible glyph fills are emitted as small glyph-local batches instead of
/// one page-wide run. This keeps a GPU path rasterizer's bounds and edge
/// searches local while amortizing dispatch setup, without changing the CPU
/// renderer's normal cached-glyph lowering.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_for_external_raster(
    page: &CompiledPage,
    base: Matrix,
    size: DeviceSize,
    codecs: &crate::image::CodecRegistry,
    decode_limits: &crate::image::DecodeLimits,
    hinting: crate::font::HintingPolicy,
    color_policy: crate::render_api::RenderColorPolicy,
    font_cache: &mut FontProgramCache,
    shared_fonts: Option<&SharedFontProgramCache>,
    shared_images: Option<&Arc<SharedImageCache>>,
) -> CpuPreparedPage {
    lower_impl(
        page,
        base,
        size,
        codecs,
        decode_limits,
        hinting,
        color_policy,
        Some(font_cache),
        shared_fonts,
        None,
        shared_images,
        None,
        true,
        None,
        #[cfg(feature = "profiling")]
        None,
        #[cfg(feature = "profiling")]
        true,
    )
}

/// Lower while retaining decoded codec payloads across calls.
#[cfg(feature = "profiling")]
pub fn lower_with_decode_cache(
    page: &CompiledPage,
    base: Matrix,
    size: DeviceSize,
    codecs: &crate::image::CodecRegistry,
    decode_limits: &crate::image::DecodeLimits,
    hinting: crate::font::HintingPolicy,
    decode_cache: DecodedImageCache,
) -> CpuPreparedPage {
    lower_impl(
        page,
        base,
        size,
        codecs,
        decode_limits,
        hinting,
        crate::render_api::RenderColorPolicy::Original,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        Some(decode_cache),
        #[cfg(feature = "profiling")]
        true,
    )
}

/// Decode every unique image payload reachable from a compiled page, at full
/// size, without geometry lowering or raster work. Returns how many there
/// were; failures are in the returned page's diagnostics.
pub(crate) fn decode_page(
    page: &CompiledPage,
    codecs: &crate::image::CodecRegistry,
    decode_limits: &crate::image::DecodeLimits,
    hinting: crate::font::HintingPolicy,
) -> (CpuPreparedPage, u32) {
    let out = CpuPreparedPage {
        size: DeviceSize {
            width: 1,
            height: 1,
        },
        ops: Vec::new(),
        clips: Vec::new(),
        points: Vec::new(),
        subpaths: Vec::new(),
        codecs: codecs.clone(),
        decode_limits: decode_limits.clone(),
        hinting,
        color_policy: crate::render_api::RenderColorPolicy::Original,
        diagnostics: RenderDiagnostics::default(),
        image_cache: None,
        decode_floor: None,
        sanity_extent: 1.0,
        rows: (0, u32::MAX),
        op_extent: None,
        strip_decodes: None,
        #[cfg(feature = "profiling")]
        profile: std::cell::RefCell::new(crate::profiling::ProfileReport::new()),
        #[cfg(feature = "profiling")]
        decode_cache: None,
        #[cfg(feature = "profiling")]
        lower_prof: Default::default(),
    };
    let mut seen = HashSet::new();
    decode_page_images(page, &out, &mut seen);
    let unique = u32::try_from(seen.len()).unwrap_or(u32::MAX);
    (out, unique)
}

/// One payload as one kind of image: the same bytes decode once.
#[derive(Debug, PartialEq, Eq, Hash)]
struct PayloadKey {
    data: (usize, usize),
    size: (u32, u32),
    bits_per_component: u8,
    is_mask: bool,
}

impl PayloadKey {
    fn new(data: &[u8], size: (u32, u32), bits_per_component: u8, is_mask: bool) -> Self {
        Self {
            data: (data.as_ptr() as usize, data.len()),
            size,
            bits_per_component,
            is_mask,
        }
    }
}

fn decode_page_images(page: &CompiledPage, out: &CpuPreparedPage, seen: &mut HashSet<PayloadKey>) {
    for image in page.images.iter() {
        decode_unique_image(out, seen, image);
        if let Some(mask) = image.smask.as_deref() {
            decode_unique_mask(out, seen, mask);
        }
        if let Some(crate::page_ir::ImageMask::Stencil(mask)) = image.mask.as_ref() {
            decode_unique_mask(out, seen, mask);
        }
    }
    for tiling in page.tilings.iter() {
        decode_page_images(&tiling.cell, out, seen);
    }
}

fn decode_unique_image(
    out: &CpuPreparedPage,
    seen: &mut HashSet<PayloadKey>,
    image: &crate::page_ir::ImageIr,
) {
    let size = (image.width, image.height);
    let bits = image.bits_per_component;
    // Filter-decoded samples are the check; there is nothing left to decode.
    if let Some(samples) = image.samples.as_deref() {
        seen.insert(PayloadKey::new(samples, size, bits, image.is_stencil));
        return;
    }
    let Some(data) = image.codec_data.as_deref() else {
        out.diagnostics.note_dropped_image(
            "image has no decodable samples (upstream filter decode failed)".into(),
            false,
        );
        return;
    };
    if seen.insert(PayloadKey::new(data, size, bits, image.is_stencil))
        && let Some((decoded, _)) = decode_codec_image(out, image, None, true, None)
    {
        release_decoded(out, &decoded);
    }
}

fn decode_unique_mask(
    out: &CpuPreparedPage,
    seen: &mut HashSet<PayloadKey>,
    mask: &crate::page_ir::ImageSMask,
) {
    let data = mask.codec_data.as_deref().unwrap_or(&mask.samples);
    let size = (mask.width, mask.height);
    if seen.insert(PayloadKey::new(data, size, mask.bits_per_component, true))
        && let Some(decoded) = resolve_smask(out, Some(mask), None)
    {
        #[cfg(feature = "profiling")]
        out.profile
            .borrow_mut()
            .release_bytes(decoded.samples.len() as u64);
        drop(decoded);
    }
}

/// A decode-only pass drops each raster at once; keep the profile's live-byte
/// count in step.
#[cfg_attr(not(feature = "profiling"), allow(unused_variables))]
fn release_decoded(out: &CpuPreparedPage, decoded: &CodecSamples) {
    #[cfg(feature = "profiling")]
    out.profile
        .borrow_mut()
        .release_bytes(decoded.samples.len() as u64);
}

/// Where lowering hands finished ops when it runs in chunks.
///
/// Lowering used to flatten the whole page — every stroke outline, every
/// decoded image — before a pixel was painted, so a page's peak held all of
/// it beside the surface (84 MB of points for a stroke-dense map at 600 dpi;
/// every image of an image-heavy page at once). With a sink, whenever the
/// pending draw geometry and decoded image bytes pass `chunk_bytes` and no
/// group or soft-mask scope is open, the ops lowered so far are handed to
/// `flush`, painted, and dropped; only clip geometry is kept, because later
/// ops can still draw under those clips or share their masks. The ops, their
/// order and their geometry are exactly those of one-pass lowering, so the
/// pixels are too.
pub(crate) struct LowerSink<'a> {
    /// Pending draw-geometry bytes beyond which the ops lowered so far are
    /// flushed. 0 flushes after every top-level op.
    pub chunk_bytes: usize,
    /// Pending decoded-image bytes beyond which they are flushed. Larger than
    /// `chunk_bytes` on purpose: decoded images also sit in the image cache,
    /// so dropping a few from the pending ops frees nothing, while flushing
    /// brings the page surface into existence beside the next image's decode
    /// (a scan page measured 21 MB higher that way). Past the cache's size
    /// the pending images cannot all be cached, and flushing frees them.
    pub image_chunk_bytes: usize,
    /// Device rows to paint (see [`CpuPreparedPage::rows`]); `(0, u32::MAX)`
    /// for the whole page.
    pub rows: (u32, u32),
    /// Row extents of the page's painting ops, when it is rendered in strips:
    /// recorded by the first strip's lowering, used by the others to skip ops
    /// that cannot touch their rows. `None` lowers every op.
    pub extents: Option<&'a mut OpExtents>,
    /// Decoded images kept from one strip to the next: see [`StripDecodes`].
    pub decodes: Option<Arc<StripDecodes>>,
    /// Paint `page.ops` (they are dropped afterwards). The slice is the clip
    /// stack in force after them: clips later ops may still draw under.
    /// Returns `false` when the request was cancelled; lowering then stops.
    pub flush: &'a mut dyn FnMut(&CpuPreparedPage, &[u32]) -> bool,
}

/// Pending bytes after which a page's lowered ops are painted and dropped
/// (see [`LowerSink`]): 16 MiB, so an ordinary page still lowers in one piece
/// and a heavy one holds a bounded backlog. `PDF_RENDERER_LOWER_CHUNK_MB`
/// overrides it (0 = after every top-level op), for paired A/B isolation on
/// one binary. Read once.
pub(crate) fn lower_chunk_bytes() -> usize {
    lower_chunk_override().unwrap_or(16 << 20)
}

/// Pending decoded-image bytes after which they are painted and dropped: the
/// image cache's size (see [`LowerSink::image_chunk_bytes`]), or the
/// `PDF_RENDERER_LOWER_CHUNK_MB` override.
pub(crate) fn lower_image_chunk_bytes() -> usize {
    lower_chunk_override().unwrap_or(SharedImageCache::DEFAULT_TOTAL_BYTES)
}

fn lower_chunk_override() -> Option<usize> {
    use std::sync::OnceLock;
    static BYTES: OnceLock<Option<usize>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("PDF_RENDERER_LOWER_CHUNK_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1 << 20))
    })
}

/// The device rows each IR op of a page paints, indexed like
/// `CompiledPage::operations`.
///
/// A page rendered in strips is lowered once per strip, and without this every
/// op was lowered for every strip: four strips cost a text page 3.6 times its
/// render time. The first strip's lowering records, for each painting op, the
/// rows of everything it emitted *before* the clamp to the strip (so the range
/// does not depend on which strip recorded it). A later strip skips an op
/// whose range misses its rows. That is exact by construction: the range is
/// what lowering really produces, and an op it excludes would have had its
/// bounds clamped to nothing and painted nothing.
#[derive(Debug, Default)]
pub(crate) struct OpExtents {
    /// Set once a whole lowering has recorded every op.
    complete: bool,
    /// `[first, end)` device rows; `(0, 0)` for an op that emits nothing.
    rows: Vec<(i32, i32)>,
}

/// Decoded images, and images resolved to RGB8, that a later strip of the
/// same render will draw again.
///
/// A page rendered in strips lowers an image once per strip it crosses. The
/// shared image cache normally answers the second time, but not always: it
/// refuses an entry larger than its whole budget (a 600 dpi colour page scan
/// decodes to about 100 MB against 96 MiB), other pages rendering at the same
/// time can evict it, and it can be switched off. A codec decode repeated per
/// strip would cost several times the render, so the render itself keeps what
/// it will need again. An entry is held only when its draw reaches below the
/// strip being lowered, and released once the strips have passed its last
/// row, so an image that fits one strip is never held.
#[derive(Debug, Default)]
pub(crate) struct StripDecodes {
    /// The decode and the device row its draw ends at.
    held: std::sync::Mutex<HashMap<ImageCacheKey, (CodecSamples, i32)>>,
}

impl StripDecodes {
    fn get(&self, key: &ImageCacheKey) -> Option<CodecSamples> {
        lock_unpoisoned(&self.held)
            .get(key)
            .map(|(decoded, _)| decoded.clone())
    }

    fn hold(&self, key: ImageCacheKey, decoded: &CodecSamples, until_row: i32) {
        let mut held = lock_unpoisoned(&self.held);
        let entry = held
            .entry(key)
            .or_insert_with(|| (decoded.clone(), until_row));
        entry.1 = entry.1.max(until_row);
    }

    /// Drop what no strip after device row `end_row` draws.
    pub(crate) fn release_through(&self, end_row: u32) {
        lock_unpoisoned(&self.held).retain(|_, (_, until)| i64::from(*until) > i64::from(end_row));
    }

    /// Entries currently held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        lock_unpoisoned(&self.held).len()
    }
}

/// Keep `decoded` for the strips still to come, when the IR op being lowered
/// paints below the current strip.
fn hold_for_later_strips(out: &CpuPreparedPage, key: ImageCacheKey, decoded: &CodecSamples) {
    if let (Some(held), Some((_, end))) = (&out.strip_decodes, out.op_extent)
        && out.rows.1 != u32::MAX
        && i64::from(end) > i64::from(out.rows.1)
    {
        held.hold(key, decoded, end);
    }
}

/// Fold `bounds` into the row extent of the IR op being lowered.
fn note_extent(out: &mut CpuPreparedPage, bounds: DeviceRect) {
    if bounds.width == 0 || bounds.height == 0 {
        return;
    }
    let (first, end) = (bounds.y, bounds.y.saturating_add(bounds.height as i32));
    out.op_extent = Some(match out.op_extent {
        Some((lo, hi)) => (lo.min(first), hi.max(end)),
        None => (first, end),
    });
}

/// The device rectangle a lowering paints: the output, cut to its row window.
fn row_window(out: &CpuPreparedPage) -> DeviceRect {
    let first = out.rows.0.min(out.size.height);
    let end = out.rows.1.min(out.size.height).max(first);
    DeviceRect {
        x: 0,
        y: first as i32,
        width: out.size.width,
        height: end - first,
    }
}

/// Bytes of the geometry arenas in use.
fn arena_len_bytes(out: &CpuPreparedPage) -> usize {
    out.points.len() * std::mem::size_of::<[f32; 2]>()
        + out.subpaths.len() * std::mem::size_of::<(usize, usize)>()
}

/// Drop every draw's geometry from the arenas and keep the path clips', which
/// later ops still use: to build the mask they draw under, and to recognise an
/// identical clip. Clip ranges are rewritten to the compacted arenas; clips
/// that shared one range still do.
fn retain_clip_geometry(out: &mut CpuPreparedPage) {
    let mut points: Vec<[f32; 2]> = Vec::new();
    let mut subpaths: Vec<(usize, usize)> = Vec::new();
    let mut moved: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    for clip in &mut out.clips {
        let ClipKind::Path { subpath_range, .. } = &mut clip.kind else {
            continue;
        };
        let old = *subpath_range;
        let new = *moved.entry(old).or_insert_with(|| {
            let start = subpaths.len() as u32;
            for &(first, last) in &out.subpaths[old.0 as usize..old.1 as usize] {
                let base = points.len();
                points.extend_from_slice(&out.points[first..last]);
                subpaths.push((base, base + (last - first)));
            }
            (start, subpaths.len() as u32)
        });
        *subpath_range = new;
    }
    out.points = points;
    out.subpaths = subpaths;
}

#[allow(clippy::too_many_arguments)]
fn lower_impl(
    page: &CompiledPage,
    base: Matrix,
    size: DeviceSize,
    codecs: &crate::image::CodecRegistry,
    decode_limits: &crate::image::DecodeLimits,
    hinting: crate::font::HintingPolicy,
    color_policy: crate::render_api::RenderColorPolicy,
    mut font_cache: Option<&mut FontProgramCache>,
    shared_fonts: Option<&SharedFontProgramCache>,
    shared_glyphs: Option<&SharedGlyphCache>,
    shared_images: Option<&Arc<SharedImageCache>>,
    decode_floor: Option<Matrix>,
    split_glyph_draws: bool,
    mut sink: Option<&mut LowerSink<'_>>,
    #[cfg(feature = "profiling")] decode_cache: Option<DecodedImageCache>,
    #[cfg(feature = "profiling")] prof_enabled: bool,
) -> CpuPreparedPage {
    #[cfg(feature = "profiling")]
    let lower_start = std::time::Instant::now();
    let mut out = CpuPreparedPage {
        size,
        ops: Vec::with_capacity(page.operations.len()),
        clips: Vec::new(),
        points: Vec::new(),
        subpaths: Vec::new(),
        codecs: codecs.clone(),
        decode_limits: decode_limits.clone(),
        hinting,
        color_policy,
        diagnostics: RenderDiagnostics::default(),
        image_cache: shared_images.cloned(),
        strip_decodes: sink.as_deref().and_then(|sink| sink.decodes.clone()),
        decode_floor,
        sanity_extent: sanity_extent(page.bounds.crop, base, size),
        rows: (0, u32::MAX),
        op_extent: None,
        #[cfg(feature = "profiling")]
        profile: std::cell::RefCell::new(crate::profiling::ProfileReport::new()),
        #[cfg(feature = "profiling")]
        decode_cache,
        #[cfg(feature = "profiling")]
        lower_prof: LowerProf {
            disabled: !prof_enabled,
            ..LowerProf::default()
        },
    };
    if let Some(sink) = sink.as_deref() {
        out.rows = sink.rows;
    }
    #[cfg(feature = "profiling")]
    let mut prof_bucket = LowerBucket::State;
    #[cfg(feature = "profiling")]
    out.lower_prof.lap(LowerBucket::State);
    // Parsed embedded font programs, one parse per font (not per run). A
    // worker rendering the exact same compiled page again hands this map back
    // intact; a different page starts with the original empty local cache.
    let (font_programs, font_page_cache_hit) = match font_cache.as_deref_mut() {
        Some(cache) => cache.take_for_page(page),
        None => (HashMap::new(), false),
    };
    #[cfg(feature = "profiling")]
    if font_page_cache_hit && !font_programs.is_empty() {
        let mut profile = out.profile.borrow_mut();
        profile.increment("lower.font.page_cache_hits", 1);
        profile.increment(
            "lower.font.page_cached_programs",
            font_programs.len() as u64,
        );
    }
    #[cfg(not(feature = "profiling"))]
    let _ = font_page_cache_hit;

    let mut lowering = Lowering {
        page,
        base,
        size,
        shared_fonts,
        shared_glyphs,
        split_glyph_draws,
        ctm: base,
        ctm_stack: Vec::new(),
        clip_stack: Vec::new(),
        clip_share: ClipShare::default(),
        scope_stack: Vec::new(),
        soft_count: 0,
        soft_scope: Vec::new(),
        soft_mask_content_depth: 0,
        soft_at_group_entry: Vec::new(),
        font_programs,
        // Phase B glyph-coverage-cache scratch: a rasterizer reused for
        // cache-miss glyph bitmaps, and a per-font content-identity memo (one
        // 128-bit hash per font per page, not per run).
        glyph_raster: crate::render_cpu::raster::RasterKernel::default(),
        glyph_font_ids: HashMap::new(),
        origin_stack: Vec::new(),
    };
    #[cfg(feature = "profiling")]
    {
        lowering.glyph_raster.prof.class = crate::render_cpu::raster::RasterClass::Glyph;
    }

    // Chunked lowering (see [`LowerSink`]): arena bytes that survive a flush
    // (clip geometry), decoded image bytes among the pending ops, and what
    // earlier chunks held, for the profile.
    let mut retained_arena = 0usize;
    let mut pending_image_bytes = 0usize;
    #[cfg(feature = "profiling")]
    let (mut flushed_ops, mut flushed_points, mut flushed_subpaths, mut peak_arena) =
        (0u64, 0u64, 0u64, 0u64);

    // Set when the loop below stops before the last op (cancellation).
    let mut stopped_early = false;
    for (op_index, op) in page.operations.iter().enumerate() {
        // Lowering may include a long codec decode. Once its cooperative probe
        // fires, do not continue lowering the rest of a large display list;
        // the caller's post-lowering token check converts this to Cancelled.
        if out.decode_limits.is_cancelled() {
            stopped_early = true;
            break;
        }
        // Between top-level ops, with no group or soft-mask scope open (their
        // bounds and extents are patched into ops already emitted), a backlog
        // past the chunk size is painted and dropped.
        if let Some(sink) = sink.as_deref_mut()
            && lowering.scope_stack.is_empty()
            && !out.ops.is_empty()
            && (arena_len_bytes(&out).saturating_sub(retained_arena) > sink.chunk_bytes
                || pending_image_bytes > sink.image_chunk_bytes)
        {
            #[cfg(feature = "profiling")]
            {
                flushed_ops += out.ops.len() as u64;
                flushed_points += out.points.len() as u64;
                flushed_subpaths += out.subpaths.len() as u64;
                peak_arena = peak_arena.max(
                    (out.points.capacity() * std::mem::size_of::<[f32; 2]>()
                        + out.subpaths.capacity() * std::mem::size_of::<(usize, usize)>())
                        as u64,
                );
            }
            if !(sink.flush)(&out, &lowering.clip_stack) {
                stopped_early = true;
                break;
            }
            out.ops.clear();
            retain_clip_geometry(&mut out);
            retained_arena = arena_len_bytes(&out);
            pending_image_bytes = 0;
        }
        // A painting op whose recorded rows miss this strip is not lowered
        // at all (see [`OpExtents`]). State ops always run.
        if matches!(
            op,
            DisplayOp::FillPath { .. }
                | DisplayOp::StrokePath { .. }
                | DisplayOp::DrawGlyphRun { .. }
                | DisplayOp::DrawImage { .. }
                | DisplayOp::DrawShading { .. }
        ) && let Some(extents) = sink.as_deref().and_then(|sink| sink.extents.as_deref())
            && extents.complete
            && let Some(&(first, end)) = extents.rows.get(op_index)
        {
            let window = row_window(&out);
            if end <= window.y || first >= window.y.saturating_add(window.height as i32) {
                continue;
            }
        }
        out.op_extent = None;
        out.diagnostics.begin_op(op_index);
        #[cfg(feature = "profiling")]
        {
            // Close the previous operation's bucket, then open this one's.
            out.lower_prof.lap(prof_bucket);
            prof_bucket = match op {
                DisplayOp::PushClip { .. } | DisplayOp::PushClipText { .. } => LowerBucket::Clip,
                DisplayOp::FillPath { .. } => LowerBucket::FillFinish,
                DisplayOp::StrokePath { .. } => LowerBucket::StrokeFinish,
                DisplayOp::DrawGlyphRun { .. } => LowerBucket::Glyph,
                DisplayOp::DrawImage { .. } => LowerBucket::Image,
                DisplayOp::DrawShading { .. } => LowerBucket::Other,
                _ => LowerBucket::State,
            };
        }
        let ops_before = out.ops.len();
        if !lowering.lower_op(&mut out, op) {
            continue;
        }
        if let Some(extents) = sink
            .as_deref_mut()
            .and_then(|sink| sink.extents.as_deref_mut())
            && !extents.complete
        {
            record_op_extent(&mut out, extents, ops_before, op_index);
        }
        if out.rows != (0, u32::MAX) && out.ops.len() > ops_before {
            // Ops whose bounds were not clamped where they were computed
            // (glyph runs, shading fills). A tiling fill keeps its bounds:
            // its cells are lowered relative to their origin.
            let window = row_window(&out);
            clamp_ops_to_window(&mut out.ops[ops_before..], window);
        }
        if sink.is_some() {
            pending_image_bytes = pending_image_bytes.saturating_add(image_sample_bytes(
                &out.ops[ops_before.min(out.ops.len())..],
            ));
        }
        if let Some(&origin) = lowering.origin_stack.last()
            && out.ops.len() > ops_before
        {
            stamp_origin(&mut out.ops[ops_before..], origin);
        }
    }
    #[cfg(feature = "profiling")]
    if prof_enabled {
        out.lower_prof.lap(prof_bucket);
        let mut profile = out.profile.borrow_mut();
        out.lower_prof.flush_into(&mut profile);
        lowering.glyph_raster.prof.drain_into(&mut profile);
        profile.add_duration("render.lower.total", lower_start.elapsed());
        profile.increment("render.lower.operations", page.operations.len() as u64);
        // Totals over every chunk; the arena figure is the largest held.
        profile.increment(
            "render.lower.prepared_ops",
            flushed_ops + out.ops.len() as u64,
        );
        profile.increment(
            "render.lower.points",
            flushed_points + out.points.len() as u64,
        );
        profile.increment(
            "render.lower.subpaths",
            flushed_subpaths + out.subpaths.len() as u64,
        );
        profile.increment(
            "render.lower.arena_bytes",
            peak_arena.max(
                (out.points.capacity() * std::mem::size_of::<[f32; 2]>()
                    + out.subpaths.capacity() * std::mem::size_of::<(usize, usize)>())
                    as u64,
            ),
        );
    }
    // A lowering that ran to the end has recorded every op. One that stopped
    // early (cancellation) has not, and must not let later strips skip ops.
    if !stopped_early
        && !out.decode_limits.is_cancelled()
        && let Some(extents) = sink.and_then(|sink| sink.extents.as_deref_mut())
        && !extents.complete
    {
        extents.rows.resize(page.operations.len(), (0, 0));
        extents.complete = true;
    }
    if let Some(cache) = font_cache {
        cache.store_for_page(page, lowering.font_programs);
    }
    out
}

/// Record the row extent of the ops IR op `op_index` appended from
/// `ops_before` on, for the strips after this one.
fn record_op_extent(
    out: &mut CpuPreparedPage,
    extents: &mut OpExtents,
    ops_before: usize,
    op_index: usize,
) {
    // Ops whose bounds are clamped below, not where they were
    // computed, still carry their full bounds here.
    for index in ops_before.min(out.ops.len())..out.ops.len() {
        let bounds = match &out.ops[index] {
            PreparedOp::Draw(cmd) => Some(cmd.bounds),
            PreparedOp::GlyphRun(gr) => Some(gr.bounds),
            PreparedOp::Image(img) => Some(img.bounds),
            PreparedOp::TiledFill(t) => Some(t.bounds),
            _ => None,
        };
        if let Some(bounds) = bounds {
            note_extent(out, bounds);
        }
    }
    if extents.rows.len() <= op_index {
        extents.rows.resize(op_index + 1, (i32::MIN, i32::MAX));
    }
    extents.rows[op_index] = out.op_extent.unwrap_or((0, 0));
}

/// Cut the bounds of draw, glyph-run and image ops to the row `window`.
fn clamp_ops_to_window(ops: &mut [PreparedOp], window: DeviceRect) {
    for prepared in ops {
        match prepared {
            PreparedOp::Draw(cmd) => cmd.bounds = intersect(cmd.bounds, window),
            PreparedOp::GlyphRun(gr) => gr.bounds = intersect(gr.bounds, window),
            PreparedOp::Image(img) => img.bounds = intersect(img.bounds, window),
            _ => {}
        }
    }
}

/// Decoded sample bytes (image and soft mask) the image ops in `ops` hold.
fn image_sample_bytes(ops: &[PreparedOp]) -> usize {
    let mut bytes = 0usize;
    for prepared in ops {
        if let PreparedOp::Image(img) = prepared {
            bytes = bytes
                .saturating_add(img.samples.len())
                .saturating_add(img.smask.as_ref().map_or(0, |m| m.samples.len()));
        }
    }
    bytes
}

/// Stamp `origin` on every painting op in `ops` (diagnostic attribution).
fn stamp_origin(ops: &mut [PreparedOp], origin: crate::page_ir::PaintOrigin) {
    for prepared in ops {
        match prepared {
            PreparedOp::Draw(cmd) => cmd.origin = origin,
            PreparedOp::GlyphRun(gr) => gr.origin = origin,
            PreparedOp::TiledFill(t) => t.origin = origin,
            PreparedOp::Image(img) => img.origin = origin,
            _ => {}
        }
    }
}

/// One page's lowering in progress: what it reads from the compiled page and
/// the graphics state it carries from one display op to the next.
struct Lowering<'a> {
    page: &'a CompiledPage,
    base: Matrix,
    size: DeviceSize,
    shared_fonts: Option<&'a SharedFontProgramCache>,
    shared_glyphs: Option<&'a SharedGlyphCache>,
    split_glyph_draws: bool,
    ctm: Matrix,
    ctm_stack: Vec<Matrix>,
    /// Active clip ids. `Save`/`Restore` move the CTM, while
    /// `PushClip`/`PopClip` move the clip stack (they are emitted balanced by
    /// IR lowering).
    clip_stack: Vec<u32>,
    /// Path clips lowered so far, by content, so identical ones share a mask.
    clip_share: ClipShare,
    /// Open groups / soft-mask-content scopes, accumulating device bounds.
    scope_stack: Vec<ScopeBuilder>,
    /// Active soft masks, and the count captured at each Save so `Restore`
    /// can pop the masks activated within that graphics-state scope (the IR
    /// leaves the pop implicit, like a graphics-state revert).
    soft_count: u32,
    soft_scope: Vec<u32>,
    soft_mask_content_depth: u32,
    /// Soft-mask depth at each open group's `BeginGroup`, so `EndGroup` can
    /// unwind the §11.6.6 reset from inside the group.
    soft_at_group_entry: Vec<u32>,
    /// Parsed embedded font programs, one parse per font (not per run).
    font_programs: HashMap<u32, Option<FontProgram>>,
    /// Rasterizer reused for cache-miss glyph bitmaps.
    glyph_raster: crate::render_cpu::raster::RasterKernel,
    /// Per-font content identity for the glyph cache (one 128-bit hash per
    /// font per page, not per run).
    glyph_font_ids: HashMap<u32, FontProgramKey>,
    /// Diagnostic attribution (see `crate::render_cpu::attribution`): the
    /// stack of enclosing constructs. Painting never reads it; after each
    /// operation any ops it appended are stamped with the innermost origin,
    /// which is cheaper and far less invasive than threading a parameter
    /// through every `lower_*`.
    origin_stack: Vec<crate::page_ir::PaintOrigin>,
}

impl Lowering<'_> {
    /// Lower one display op into `out`. `false` when the op is skipped
    /// without the per-op bookkeeping (extents, row clamping, attribution)
    /// that follows a lowered op.
    fn lower_op(&mut self, out: &mut CpuPreparedPage, op: &DisplayOp) -> bool {
        match op {
            DisplayOp::BeginPaintOrigin(o) => self.origin_stack.push(*o),
            DisplayOp::EndPaintOrigin => {
                self.origin_stack.pop();
            }
            DisplayOp::Save => {
                self.ctm_stack.push(self.ctm);
                self.soft_scope.push(self.soft_count);
            }
            DisplayOp::Restore => self.restore(out),
            DisplayOp::ConcatTransform(m) => self.ctm = m.then(self.ctm),
            DisplayOp::PushClip { path, rule } => {
                push_clip(
                    out,
                    &mut self.clip_stack,
                    &mut self.clip_share,
                    &self.page.paths[path.index()],
                    self.ctm,
                    *rule,
                );
            }
            DisplayOp::PushClipText { runs } => {
                push_text_clip(
                    out,
                    &mut self.clip_stack,
                    &mut self.clip_share,
                    runs,
                    self.page,
                    self.ctm,
                    &mut self.font_programs,
                    self.shared_fonts,
                );
            }
            DisplayOp::PopClip => {
                self.clip_stack.pop();
            }
            DisplayOp::FillPath {
                path,
                paint,
                rule,
                alpha,
                blend,
            } => self.fill_path(out, *path, *paint, *rule, *alpha, *blend),
            DisplayOp::StrokePath {
                path,
                paint,
                style,
                alpha,
                blend,
            } => return self.stroke_path(out, *path, *paint, *style, *alpha, *blend),
            DisplayOp::DrawGlyphRun {
                run,
                paint,
                alpha,
                blend,
                stroke,
            } => return self.glyph_run(out, *run, *paint, *alpha, *blend, *stroke),
            DisplayOp::BeginTransparencyGroup { group } => self.begin_group(out, *group),
            DisplayOp::EndTransparencyGroup => self.end_group(out),
            DisplayOp::BeginSoftMask { kind, transfer } => {
                self.soft_mask_content_depth += 1;
                let begin_index = out.ops.len();
                out.ops.push(PreparedOp::PushSoftMask {
                    kind: *kind,
                    transfer: transfer.clone(),
                    content_end: 0,
                    bounds: DeviceRect {
                        x: 0,
                        y: 0,
                        width: 0,
                        height: 0,
                    },
                });
                self.scope_stack.push(ScopeBuilder {
                    begin_index,
                    bounds: None,
                });
            }
            DisplayOp::EndSoftMask => self.end_soft_mask(out),
            DisplayOp::ClearSoftMask => {
                out.ops.push(PreparedOp::PushSoftMaskNone);
                self.soft_count += 1;
            }
            DisplayOp::DrawShading { shading, .. } => {
                // `sh` paints the shading across the current clip in current
                // user space; shading space maps to device via the CTM.
                let clip = self.clip_stack.last().copied();
                let policy = self.paint_policy(out);
                let b = lower_shading_op(
                    out,
                    &self.page.shadings[shading.index()],
                    self.ctm,
                    clip,
                    policy,
                );
                accumulate_scope_bounds(&mut self.scope_stack, b);
            }
            DisplayOp::DrawImage {
                image,
                paint,
                alpha,
                blend,
                ..
            } => self.draw_image(out, *image, *paint, *alpha, *blend),
            // The deprecated ApplySoftMask op is superseded by BeginSoftMask.
            DisplayOp::ApplySoftMask { .. } => {}
        }
        true
    }

    /// The colour policy paint is lowered under: the page's, except inside
    /// soft-mask content, which keeps its original colours.
    fn paint_policy(&self, out: &CpuPreparedPage) -> crate::render_api::RenderColorPolicy {
        if self.soft_mask_content_depth == 0 {
            out.color_policy
        } else {
            crate::render_api::RenderColorPolicy::Original
        }
    }

    /// A shading paint prepared for device space: shading space maps to
    /// device via the pattern `/Matrix` composed onto the base transform.
    fn paint_shading(
        &self,
        shading: crate::page_ir::ShadingId,
        matrix: Matrix,
        policy: crate::render_api::RenderColorPolicy,
    ) -> Option<PreparedShading> {
        prepare_shading(
            &self.page.shadings[shading.index()],
            matrix.then(self.base),
            self.size,
            true,
            policy,
        )
    }

    /// `Restore`: revert the CTM and pop the soft masks activated within the
    /// graphics-state scope.
    fn restore(&mut self, out: &mut CpuPreparedPage) {
        if let Some(m) = self.ctm_stack.pop() {
            self.ctm = m;
        }
        let target = self.soft_scope.pop().unwrap_or(0);
        while self.soft_count > target {
            out.ops.push(PreparedOp::PopSoftMask);
            self.soft_count -= 1;
        }
    }

    /// `FillPath` with a solid, shading or tiling-pattern paint.
    fn fill_path(
        &mut self,
        out: &mut CpuPreparedPage,
        path: crate::page_ir::PathId,
        paint: crate::page_ir::PaintId,
        rule: crate::page_ir::FillRule,
        alpha: f32,
        blend: crate::page_ir::BlendMode,
    ) {
        let page = self.page;
        let paint_policy = self.paint_policy(out);
        let clip = self.clip_stack.last().copied();
        let b = match &page.paints[paint.index()] {
            // Solid paint under any blend mode (Normal fast path,
            // separable and non-separable via the general compositor).
            Paint::Solid(color) => lower_fill(
                out,
                &page.paths[path.index()],
                self.ctm,
                rule,
                recolor(*color, paint_policy),
                alpha,
                clip,
                blend,
                self.soft_count > 0,
                None,
                None,
            ),
            // Shading pattern: fill the path shape, coloring per pixel
            // from the shading ramp. Shading space maps to device via
            // the pattern `/Matrix` composed onto the base transform.
            Paint::Shading { shading, matrix } => {
                match self.paint_shading(*shading, *matrix, paint_policy) {
                    Some(sh) => lower_fill(
                        out,
                        &page.paths[path.index()],
                        self.ctm,
                        rule,
                        crate::page_ir::Color::BLACK,
                        alpha,
                        clip,
                        blend,
                        self.soft_count > 0,
                        Some(Box::new(sh)),
                        None,
                    ),
                    None => None,
                }
            }
            // Tiling pattern: replicate the compiled cell across the
            // fill shape.
            Paint::Pattern { tiling, matrix } => lower_tiled(
                out,
                &page.paths[path.index()],
                self.ctm,
                rule,
                &page.tilings[tiling.index()],
                matrix.then(self.base),
                alpha,
                clip,
                blend,
                paint_policy,
                None,
            ),
        };
        accumulate_scope_bounds(&mut self.scope_stack, b);
    }

    /// `StrokePath`. `false` when the op skips the per-op bookkeeping: an
    /// unpreparable shading paint, or a tiling-pattern stroke.
    fn stroke_path(
        &mut self,
        out: &mut CpuPreparedPage,
        path: crate::page_ir::PathId,
        paint: crate::page_ir::PaintId,
        style: crate::page_ir::StrokeStyleId,
        alpha: f32,
        blend: crate::page_ir::BlendMode,
    ) -> bool {
        let page = self.page;
        let paint_policy = self.paint_policy(out);
        // A stroke may carry a pattern the same way a fill does. The
        // stroke outline is lowered as an ordinary path, so a shading
        // rides along on the draw command and colours it per pixel —
        // identical to the fill case above. pdfjs/issue968 draws its
        // 96 petals as `/Pattern CS /p1 SCN … S`, and dropping
        // non-solid stroke paint left the page as eight bare centres.
        // A tiling stroke feeds the same expanded outline through the
        // ordinary tiling fill machinery as its fill shape.
        let (color, stroke_shading) = match &page.paints[paint.index()] {
            Paint::Solid(color) => (recolor(*color, paint_policy), None),
            Paint::Shading { shading, matrix } => {
                let Some(sh) = self.paint_shading(*shading, *matrix, paint_policy) else {
                    return false;
                };
                (crate::page_ir::Color::BLACK, Some(Box::new(sh)))
            }
            Paint::Pattern { tiling, matrix } => {
                let b = lower_tiled_stroke(
                    out,
                    &page.paths[path.index()],
                    self.ctm,
                    &page.stroke_styles[style.index()],
                    &page.tilings[tiling.index()],
                    matrix.then(self.base),
                    alpha,
                    self.clip_stack.last().copied(),
                    blend,
                    paint_policy,
                );
                accumulate_scope_bounds(&mut self.scope_stack, b);
                return false;
            }
        };
        let clip = self.clip_stack.last().copied();
        let b = lower_stroke(
            out,
            &page.paths[path.index()],
            self.ctm,
            &page.stroke_styles[style.index()],
            color,
            alpha,
            clip,
            blend,
            stroke_shading,
        );
        accumulate_scope_bounds(&mut self.scope_stack, b);
        true
    }

    /// `DrawGlyphRun`: fill and/or stroke per the text render mode. `false`
    /// when nothing is painted (an unpreparable shading paint, or an
    /// invisible / clip-only render mode).
    fn glyph_run(
        &mut self,
        out: &mut CpuPreparedPage,
        run: crate::page_ir::GlyphRunId,
        paint: crate::page_ir::PaintId,
        alpha: f32,
        blend: crate::page_ir::BlendMode,
        stroke: Option<crate::page_ir::GlyphStroke>,
    ) -> bool {
        let page = self.page;
        let paint_policy = self.paint_policy(out);
        // Solid text fills paint `color`; a shading-pattern text fill
        // renders the glyph coverage and colors it per pixel from the
        // shading (attached after lowering). A tiling-pattern fill
        // reuses the same glyph outlines as the fill mask for the
        // ordinary path tiler.
        let (color, run_shading, run_tiling) = match &page.paints[paint.index()] {
            Paint::Solid(color) => (recolor(*color, paint_policy), None, None),
            Paint::Shading { shading, matrix } => {
                let Some(sh) = self.paint_shading(*shading, *matrix, paint_policy) else {
                    return false;
                };
                (crate::page_ir::Color::BLACK, Some(Box::new(sh)), None)
            }
            Paint::Pattern { tiling, matrix } => (
                crate::page_ir::Color::BLACK,
                None,
                Some((*tiling, matrix.then(self.base))),
            ),
        };
        let glyph_op_start = out.ops.len();
        let gr = &page.glyph_runs[run.index()];
        // Text render modes (§9.3.1): fill for 0/2/4/6, stroke for
        // 1/2/5/6, nothing painted for 3 (invisible) and 7 (clip-only).
        let mode = gr.render_mode;
        let do_fill = matches!(mode, 0 | 2 | 4 | 6);
        let do_stroke = matches!(mode, 1 | 2 | 5 | 6) && stroke.is_some();
        if !do_fill && !do_stroke {
            return false;
        }
        // Parse (once) the embedded outline program, if any.
        #[cfg(feature = "profiling")]
        let font_parse_start = std::time::Instant::now();
        #[cfg(feature = "profiling")]
        let font_was_cached = self.font_programs.contains_key(&gr.font.0);
        let program =
            resolve_font_program(&mut self.font_programs, page, gr.font, self.shared_fonts);
        #[cfg(feature = "profiling")]
        {
            let mut profile = out.profile.borrow_mut();
            if font_was_cached {
                profile.increment("lower.font.program_cache_hits", 1);
            } else {
                profile.add_duration("lower.font.parse", font_parse_start.elapsed());
                profile.increment("lower.font.parses", 1);
            }
        }
        let clip = self.clip_stack.last().copied();
        let synth = GlyphSynthesis::for_font(&page.fonts[gr.font.index()]);
        let mut bounds: Option<DeviceRect> = None;
        if do_fill {
            let b = match (run_tiling, &program) {
                (Some((tiling, pattern_to_device)), _) => lower_tiled_glyph_run(
                    out,
                    gr,
                    program.as_ref(),
                    self.ctm,
                    synth,
                    &page.tilings[tiling.index()],
                    pattern_to_device,
                    alpha,
                    clip,
                    blend,
                    paint_policy,
                ),
                (None, Some(prog)) => {
                    self.glyph_outline_fill(out, gr, prog, color, alpha, clip, blend, synth)
                }
                (None, None) if self.split_glyph_draws => {
                    lower_glyph_boxes_split(out, gr, self.ctm, color, alpha, clip, blend)
                }
                (None, None) => lower_glyph_boxes(out, gr, self.ctm, color, alpha, clip, blend),
            };
            // Attach the shading to the fill glyph-run op(s) just emitted
            // (the three lowerings share one emitter with no shading param).
            if let Some(sh) = &run_shading {
                attach_glyph_shading(&mut out.ops[glyph_op_start..], sh);
            }
            bounds = union_rect(bounds, b);
        }
        // Stroke the glyph outlines (Tr 1/2/5/6). Only outline fonts can
        // be stroked; a box-substitute run (no program) is fill-only.
        if do_stroke && let (Some(prog), Some(gs)) = (&program, stroke) {
            let (stroke_color, stroke_shading) = self.glyph_stroke_paint(gs.paint, paint_policy);
            let b = lower_glyph_stroke(
                out,
                gr,
                prog,
                self.ctm,
                &page.stroke_styles[gs.style.index()],
                stroke_color,
                gs.alpha,
                clip,
                blend,
                synth,
                stroke_shading,
            );
            bounds = union_rect(bounds, b);
        }
        accumulate_scope_bounds(&mut self.scope_stack, bounds);
        true
    }

    /// Fill a glyph run from its outline program: from the shared glyph
    /// coverage cache when the run is eligible, else as exact outlines.
    #[allow(clippy::too_many_arguments)]
    fn glyph_outline_fill(
        &mut self,
        out: &mut CpuPreparedPage,
        gr: &GlyphRun,
        prog: &FontProgram,
        color: crate::page_ir::Color,
        alpha: f32,
        clip: Option<u32>,
        blend: crate::page_ir::BlendMode,
        synth: GlyphSynthesis,
    ) -> Option<DeviceRect> {
        let page = self.page;
        // Cached path: pure-fill (render mode 0) runs whose glyphs
        // are small and axis-aligned blit from the shared glyph
        // coverage cache. `None` means the run is ineligible
        // (rotated/skewed, oversized, or the cache is off), so it
        // falls back to the exact outline fill.
        // Synthetic bold/italic bypasses the shared glyph
        // cache (its key is font+gid+transform; adding the
        // synthesis axes buys nothing for the rare symbolic
        // substitutes that need it) and the hinter.
        let cached = match self.shared_glyphs {
            Some(gc) if gr.render_mode == 0 && !synth.is_active() => {
                let font_id = *self
                    .glyph_font_ids
                    .entry(gr.font.0)
                    .or_insert_with(|| FontProgramKey::for_resource(&page.fonts[gr.font.index()]));
                try_cached_glyph_run(
                    out,
                    gr,
                    prog,
                    self.ctm,
                    color,
                    alpha,
                    clip,
                    blend,
                    gc,
                    font_id,
                    &mut self.glyph_raster,
                )
            }
            _ => None,
        };
        match cached {
            Some(b) => b,
            None if self.split_glyph_draws => lower_glyph_outlines_split(
                out, gr, prog, self.ctm, color, alpha, clip, blend, synth,
            ),
            None => lower_glyph_outlines(out, gr, prog, self.ctm, color, alpha, clip, blend, synth),
        }
    }

    /// The colour and optional shading a glyph stroke paints with; anything
    /// but a solid or a preparable shading paint strokes black.
    fn glyph_stroke_paint(
        &self,
        paint: crate::page_ir::PaintId,
        policy: crate::render_api::RenderColorPolicy,
    ) -> (crate::page_ir::Color, Option<Box<PreparedShading>>) {
        match &self.page.paints[paint.index()] {
            Paint::Solid(c) => (recolor(*c, policy), None),
            Paint::Shading { shading, matrix } => (
                crate::page_ir::Color::BLACK,
                self.paint_shading(*shading, *matrix, policy).map(Box::new),
            ),
            _ => (crate::page_ir::Color::BLACK, None),
        }
    }

    /// `BeginTransparencyGroup`: open the group's scope with a placeholder
    /// bounds and end, patched by [`Self::end_group`].
    fn begin_group(
        &mut self,
        out: &mut CpuPreparedPage,
        group: crate::page_ir::TransparencyGroupId,
    ) {
        let g = &self.page.groups[group.index()];
        let begin_index = out.ops.len();
        out.ops.push(PreparedOp::BeginGroup {
            group: PreparedGroup {
                bounds: DeviceRect {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 0,
                },
                opacity: to_u8(g.opacity),
                blend: g.blend,
                isolated: g.isolated,
                knockout: g.knockout,
            },
            end: 0,
        });
        // §11.6.6: the content of a transparency group starts with the
        // soft mask reset to None. The mask in force at the invocation
        // applies to the *group's* composite instead (see
        // `composite_group`), so leaving it active here would apply it
        // twice. The interpreter already resets alpha and blend for the
        // same reason; this is the third member of that set.
        //
        // Many producers also write `/SMask /None` as the group's first
        // `gs` — `0041790.pdf` does — which made the omission invisible
        // until a file relied on the reset being implicit.
        self.soft_at_group_entry.push(self.soft_count);
        out.ops.push(PreparedOp::PushSoftMaskNone);
        self.soft_count += 1;
        self.scope_stack.push(ScopeBuilder {
            begin_index,
            bounds: None,
        });
    }

    /// `EndTransparencyGroup`: close the innermost scope and patch its
    /// `BeginGroup` with the content's bounds and the end index.
    fn end_group(&mut self, out: &mut CpuPreparedPage) {
        let Some(gb) = self.scope_stack.pop() else {
            return;
        };
        // Drop the §11.6.6 reset (plus anything the content pushed
        // and did not pop) while still *inside* the group, so the
        // executor sees a balanced stack and the mask that was
        // active at `BeginGroup` is back on top for the composite.
        let target = self.soft_at_group_entry.pop().unwrap_or(self.soft_count);
        while self.soft_count > target {
            out.ops.push(PreparedOp::PopSoftMask);
            self.soft_count -= 1;
        }
        let end_index = out.ops.len() as u32;
        out.ops.push(PreparedOp::EndGroup);
        let bounds = intersect(
            gb.bounds.unwrap_or(DeviceRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            }),
            row_window(out),
        );
        if let PreparedOp::BeginGroup { group, end } = &mut out.ops[gb.begin_index] {
            group.bounds = bounds;
            *end = end_index;
        }
        // A nested group contributes its bounds to its parent.
        accumulate_scope_bounds(&mut self.scope_stack, Some(bounds));
    }

    /// `EndSoftMask`: close the mask-content scope, patch its `PushSoftMask`
    /// and make the mask active.
    fn end_soft_mask(&mut self, out: &mut CpuPreparedPage) {
        self.soft_mask_content_depth = self.soft_mask_content_depth.saturating_sub(1);
        let Some(sb) = self.scope_stack.pop() else {
            return;
        };
        let content_end = out.ops.len() as u32;
        let bounds = intersect(
            sb.bounds.unwrap_or(DeviceRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            }),
            row_window(out),
        );
        if let PreparedOp::PushSoftMask {
            content_end: ce,
            bounds: b,
            ..
        } = &mut out.ops[sb.begin_index]
        {
            *ce = content_end;
            *b = bounds;
        }
        // The mask is now active for subsequent painting in scope.
        self.soft_count += 1;
    }

    /// `DrawImage`: an `/ImageMask` stencil painted with a pattern or a
    /// shading, or an ordinary image (a stencil painted with a solid colour).
    fn draw_image(
        &mut self,
        out: &mut CpuPreparedPage,
        image: crate::page_ir::ImageId,
        paint: crate::page_ir::PaintId,
        alpha: f32,
        blend: crate::page_ir::BlendMode,
    ) {
        let page = self.page;
        let paint_policy = self.paint_policy(out);
        let ir = &page.images[image.index()];
        let clip = self.clip_stack.last().copied();
        match &page.paints[paint.index()] {
            // An /ImageMask stencil painted with a tiling pattern (§8.9.6.2:
            // an image mask is painted with the current fill colour). Fill
            // the image's unit square with the pattern, masked by the
            // stencil's coverage — instead of the solid-colour fallback,
            // which painted the whole stencil black.
            Paint::Pattern { tiling, matrix } if ir.is_stencil => {
                let Some((stencil_img, _)) =
                    lower_image(out, ir, [255, 255, 255], self.ctm, alpha, blend, None)
                else {
                    return;
                };
                let unit = unit_square_path();
                let b = lower_tiled(
                    out,
                    &unit,
                    self.ctm,
                    crate::page_ir::FillRule::NonZero,
                    &page.tilings[tiling.index()],
                    matrix.then(self.base),
                    alpha,
                    clip,
                    blend,
                    paint_policy,
                    Some(stencil_img),
                );
                accumulate_scope_bounds(&mut self.scope_stack, b);
            }
            Paint::Shading { shading, matrix } if ir.is_stencil => {
                let prepared_shading = self.paint_shading(*shading, *matrix, paint_policy);
                let (Some(shading), Some((stencil, _))) = (
                    prepared_shading,
                    lower_image(
                        out,
                        ir,
                        [255, 255, 255],
                        self.ctm,
                        1.0,
                        crate::page_ir::BlendMode::Normal,
                        None,
                    ),
                ) else {
                    return;
                };
                let b = lower_fill(
                    out,
                    &unit_square_path(),
                    self.ctm,
                    crate::page_ir::FillRule::NonZero,
                    crate::page_ir::Color::BLACK,
                    alpha,
                    clip,
                    blend,
                    self.soft_count > 0,
                    Some(Box::new(shading)),
                    Some(stencil),
                );
                accumulate_scope_bounds(&mut self.scope_stack, b);
            }
            image_paint => {
                let stencil_rgb = match image_paint {
                    Paint::Solid(c) => {
                        let c = recolor(*c, paint_policy);
                        [to_u8(c.r), to_u8(c.g), to_u8(c.b)]
                    }
                    _ => [0, 0, 0],
                };
                let Some((img, b)) =
                    lower_image(out, ir, stencil_rgb, self.ctm, alpha, blend, clip)
                else {
                    return;
                };
                out.ops.push(PreparedOp::Image(img));
                accumulate_scope_bounds(&mut self.scope_stack, Some(b));
            }
        }
    }
}

/// Attach a shading-pattern text fill's shading to the glyph-run ops in `ops`.
fn attach_glyph_shading(ops: &mut [PreparedOp], shading: &PreparedShading) {
    for op in ops {
        if let PreparedOp::GlyphRun(g) = op {
            g.shading = Some(Box::new(shading.clone()));
        }
    }
}

/// The unit square `[0,1]²` as a closed path — the fill shape for a stencil
/// painted with a tiling pattern (the stencil's own coverage does the masking;
/// this rect just bounds the tiled region to the image placement).
fn unit_square_path() -> PathData {
    PathData {
        verbs: std::sync::Arc::from(
            [
                PathVerb::MoveTo,
                PathVerb::LineTo,
                PathVerb::LineTo,
                PathVerb::LineTo,
                PathVerb::Close,
            ]
            .as_slice(),
        ),
        points: std::sync::Arc::from(
            [
                Point { x: 0.0, y: 0.0 },
                Point { x: 1.0, y: 0.0 },
                Point { x: 1.0, y: 1.0 },
                Point { x: 0.0, y: 1.0 },
            ]
            .as_slice(),
        ),
    }
}

/// Lower an image draw: the image fills the unit square in current user space
/// (mapped to device by `ctm`); build its device bounds and inverse transform.
/// Returns the prepared image (the caller pushes it, or attaches it as a
/// stencil to a tiling fill) and its device bounds.
#[allow(clippy::too_many_arguments)]
fn lower_image(
    out: &mut CpuPreparedPage,
    ir: &crate::page_ir::ImageIr,
    stencil_rgb: [u8; 3],
    ctm: Matrix,
    alpha: f32,
    blend: crate::page_ir::BlendMode,
    clip: Option<u32>,
) -> Option<(Box<crate::render_cpu::image::PreparedImage>, DeviceRect)> {
    // R1: content lowering already degraded this image (a filter chain it
    // could only partially honour, etc.). The draw still paints, but the
    // degradation must reach RenderStats so the page is never mistaken for a
    // clean pass (same contract as the dropped-draw ticks below).
    if ir.lowering_degraded {
        out.diagnostics
            .note_degraded("image draw degraded during IR lowering (lowering_degraded)".into());
    }
    // Phase 2: destination footprint in device pixels, derived from the
    // placement CTM before decode. A codec that can scale resolution decodes
    // a minified draw at a reduced one (JPX drops wavelet levels, DCT decodes
    // at 1/2, 1/4 or 1/8 scale); JBIG2 and CCITT ignore the hint. A request's
    // decode floor raises it to at least the footprint on the reference
    // raster. Computed once and shared by the base image, its soft mask, and
    // any stencil mask (they share the placement).
    let target_size = decode_target_size(ctm, out.decode_floor);

    // Sampling needs a *trustworthy* inverse, not merely a defined one: an
    // ill-conditioned CTM inverts to noise and would smear garbage texels.
    // A degenerate placement collapses the image to no visible area (PDFium
    // likewise paints nothing), so this is a geometry no-op, not a
    // content-losing drop — intentionally not counted as degraded.
    if !ctm.is_stably_invertible() {
        return None;
    }
    let inv = ctm.invert()?;

    // Device bounds of the unit square.
    let corners = [
        ctm.apply(Point { x: 0.0, y: 0.0 }),
        ctm.apply(Point { x: 1.0, y: 0.0 }),
        ctm.apply(Point { x: 1.0, y: 1.0 }),
        ctm.apply(Point { x: 0.0, y: 1.0 }),
    ];
    let pts: Vec<[f32; 2]> = corners.iter().map(|p| [p.x as f32, p.y as f32]).collect();
    let (bx0, by0, bx1, by1) = device_bounds(&pts, out.size);
    let mut bounds = DeviceRect {
        x: bx0,
        y: by0,
        width: (bx1 - bx0).max(0) as u32,
        height: (by1 - by0).max(0) as u32,
    };
    let clip_has_mask = if let Some(cid) = clip {
        let c = &out.clips[cid as usize];
        bounds = intersect(bounds, c.bounds);
        c.has_mask
    } else {
        false
    };
    note_extent(out, bounds);
    bounds = intersect(bounds, row_window(out));
    // The image maps to a sub-pixel or off-surface rectangle: nothing visible
    // to paint (PDFium likewise), so this is a geometry no-op, not a
    // content-losing drop — intentionally not counted as degraded.
    //
    // The placement is settled before the image is decoded: it depends on the
    // CTM and the clip alone, and a draw outside a region render's window (a
    // zoomed viewer tile, a cropped print placement) used to decode its whole
    // image — and insert it in the image cache — to paint nothing.
    if bounds.width == 0 || bounds.height == 0 {
        return None;
    }

    let ring_ok = placement_ring_unchanged_by_promotion(&ctm);
    let alpha_u8 = to_u8(alpha);
    let interpolation = if matches!(
        ir.codec,
        Some(crate::page_ir::ImageCodecKind::Dct | crate::page_ir::ImageCodecKind::Jpx)
    ) && !ir.is_stencil
        && ir.interpolation == crate::page_ir::InterpolationMode::Nearest
    {
        crate::page_ir::InterpolationMode::Bilinear
    } else {
        ir.interpolation
    };

    // Fast pre-decode promotion probe: when a codec-backed image is eligible to
    // promote to RGB8 (`Indexed`, `IccRgb`, `IccCmyk`, `Lab`, `TintLut`,
    // `TintLut2`, or 16-bit device spaces), key the promoted RGB8 entry directly
    // off the compressed payload + colour-space/decode identity BEFORE running
    // the codec. A cache hit skips both codec decoding and full-raster sample
    // hashing; a miss decodes once without inserting the unpromoted intermediate
    // (e.g. 32 MiB CMYK8 or 48 MiB RGB16) alongside the 24 MiB RGB8 result.
    let mut pending_codec_promo: Option<(ImageCacheKey, Option<ImageDecodeFlightGuard<'_>>)> = None;
    if ir.samples.is_none()
        && codec_pre_promotion_candidate(ir, ring_ok, alpha_u8)
        && let (Some(kind), Some(data)) = (ir.codec, ir.codec_data.as_deref())
        && let Some(promo_key) = codec_promotion_cache_key(out, kind, data, ir, target_size)
    {
        if let Some(held) = &out.strip_decodes
            && let Some(hit) = held.get(&promo_key)
            && hit.width > 0
            && hit.height > 0
        {
            return Some((
                build_prepared_from_promoted(
                    out,
                    ir,
                    hit,
                    bounds,
                    clip,
                    clip_has_mask,
                    inv,
                    target_size,
                    interpolation,
                    stencil_rgb,
                    alpha_u8,
                    blend,
                ),
                bounds,
            ));
        }
        match out.image_cache.as_ref().map(|cache| cache.probe(promo_key)) {
            Some(ImageCacheProbe::Hit(hit)) if hit.width > 0 && hit.height > 0 => {
                hold_for_later_strips(out, promo_key, &hit);
                return Some((
                    build_prepared_from_promoted(
                        out,
                        ir,
                        hit,
                        bounds,
                        clip,
                        clip_has_mask,
                        inv,
                        target_size,
                        interpolation,
                        stencil_rgb,
                        alpha_u8,
                        blend,
                    ),
                    bounds,
                ));
            }
            Some(ImageCacheProbe::Hit(_)) => {}
            Some(ImageCacheProbe::Leader(flight)) => {
                pending_codec_promo = Some((promo_key, Some(flight)));
            }
            None => {
                pending_codec_promo = Some((promo_key, None));
            }
        }
    }

    // Direct samples, or a codec decode through the injected registry. A
    // zero-dimension image (malformed /Width or /Height) has no pixels to
    // sample regardless of its placement rectangle.
    // A JPX in-data opacity channel (`/SMaskInData`) is split out of the base
    // decode below and used as this image's soft mask.
    let mut in_data_smask: Option<std::sync::Arc<crate::page_ir::ImageSMask>> = None;
    let cache_raw = pending_codec_promo.is_none();
    let strip_region_ctx = (out.rows != (0, u32::MAX)
        && ir.codec == Some(crate::page_ir::ImageCodecKind::Jpx)
        && !ir.is_stencil
        && ir.smask.is_none()
        && ir.mask.is_none())
    .then_some(StripRegionContext { bounds, inv });
    let mut region_applied: Option<AppliedStripRegion> = None;
    let (samples, img_w, img_h, bpc, color_space) = match ir.samples.clone() {
        Some(s) => (
            s,
            ir.width,
            ir.height,
            ir.bits_per_component,
            ir.color_space.clone(),
        ),
        None => {
            // No direct samples means either a codec-encoded image or an upstream
            // general-filter decode that produced nothing (interpret.rs yields
            // `samples = None, codec = None` when the Flate/LZW/etc. chain fails).
            // The latter is a *content-losing* drop that must never be silent.
            let (Some(_), Some(_)) = (ir.codec, ir.codec_data.as_ref()) else {
                out.diagnostics.note_dropped_image(
                    "image draw dropped: no decodable samples (upstream filter decode failed)"
                        .into(),
                    false,
                );
                return None;
            };
            // A codec-decode failure is already recorded inside `decode_codec_image`.
            let (mut d, applied) =
                decode_codec_image(out, ir, target_size, cache_raw, strip_region_ctx)?;
            region_applied = applied;
            let declared_space = codec_color_space(out, ir, &d)?;
            in_data_smask = in_data_alpha_smask(out, ir, &mut d)?;
            let cs = declared_space.unwrap_or(d.color_space);
            (d.samples, d.width, d.height, d.bpc, cs)
        }
    };
    // A zero-dimension image (malformed /Width or /Height, or a codec that
    // decoded to nothing) has no pixels; PDFium paints nothing here either, so
    // this is not a content-losing drop and is intentionally *not* counted as
    // degraded (that would flag clean pages).
    if img_w == 0 || img_h == 0 {
        return None;
    }
    let (inv, footprint) = match region_applied {
        Some(applied) => {
            // A cropped region decode must never pollute the un-regioned
            // promotion cache under `promo_key`.
            pending_codec_promo = None;
            let cropped_inv = cropped_region_inv(&inv, applied.full_w, applied.full_h, applied.src_rect);
            let full_footprint = [
                (inv.a.abs() + inv.c.abs()) * f64::from(applied.full_w),
                (inv.b.abs() + inv.d.abs()) * f64::from(applied.full_h),
            ];
            (cropped_inv, full_footprint)
        }
        None => (
            inv,
            [
                (inv.a.abs() + inv.c.abs()) * img_w as f64,
                (inv.b.abs() + inv.d.abs()) * img_h as f64,
            ],
        ),
    };
    let sample_lut = crate::render_cpu::image::build_sample_lut(
        bpc,
        &color_space,
        ir.decode.as_deref(),
        ir.is_stencil,
    );
    let prepared = Box::new(crate::render_cpu::image::PreparedImage {
        origin: crate::page_ir::PaintOrigin::default(),
        bounds,
        clip,
        clip_has_mask,
        inv,
        width: img_w,
        height: img_h,
        bpc,
        color_space,
        decode: ir.decode.clone(),
        samples,
        sample_lut,
        smask: in_data_smask.or_else(|| resolve_smask(out, ir.smask.as_deref(), target_size)),
        mask: resolve_mask(out, ir.mask.as_ref(), target_size),
        interpolation,
        // How many source texels one device pixel spans. `inv` maps device to
        // the unit square, so a device pixel's edges become (a, b) and (c, d)
        // there; scaling by the image size gives texels. Summing the absolute
        // components takes the bounding box of the rotated case.
        footprint,
        is_stencil: ir.is_stencil,
        stencil_rgb,
        alpha: alpha_u8,
        blend,
    });
    let prepared = match (pending_codec_promo, region_applied) {
        (Some((promo_key, flight)), None) => {
            finish_codec_promotion(out, prepared, ring_ok, promo_key, flight)
        }
        (_, Some(_)) => promote_region_without_cache(prepared, ring_ok),
        (None, None) => promote_through_cache(out, prepared, ring_ok),
    };
    Some((prepared, bounds))
}

/// The declared PDF colour space a codec-decoded image is sampled in when
/// that space reinterprets the codec's channels; `Some(None)` keeps the
/// codec's own space. `None` drops the draw (recorded as degraded): a
/// palette or tint space over multi-component codec output.
fn codec_color_space(
    out: &CpuPreparedPage,
    ir: &crate::page_ir::ImageIr,
    d: &CodecSamples,
) -> Option<Option<crate::page_ir::ImageColorSpace>> {
    // The codec reports a device format from its own channels (a
    // 1-component JPEG → Gray). A *reinterpreting* PDF color space —
    // Indexed, or a `/Separation` tint (`TintLut`) — governs how a
    // *single* codec component is read; without this a Separation-DCT
    // scan is misread as DeviceGray and inverts near-white to near-black.
    match &ir.color_space {
        crate::page_ir::ImageColorSpace::Indexed { .. }
        | crate::page_ir::ImageColorSpace::TintLut { .. } => {
            if d.color_space == crate::page_ir::ImageColorSpace::Gray {
                // The single codec component is the index / tint.
                Some(Some(ir.color_space.clone()))
            } else {
                // The codec produced *multiple* components (Rgb/Cmyk),
                // so its stream is not the single-component palette/tint
                // stream the /ColorSpace describes — e.g. a JPXDecode
                // image whose real colour model is RGB carried under an
                // `[/Indexed …]` space with `hival 0` (one lookup
                // entry). Painting the raw channels would overwrite real
                // content with unintended pixels — a solid near-white JPX
                // overlay blanking the cover it sits on. Honouring
                // neither space faithfully, drop the draw rather than
                // paint garbage, and record it so the drop is never
                // silent (the tracking hole R1 exposed: a *successful*
                // decode can still blank a page).
                let reason = format!(
                    "image draw dropped: {} color space over a multi-component {:?} \
                     codec output (palette/tint expects one component)",
                    reinterpreting_space_name(&ir.color_space),
                    d.color_space,
                );
                out.diagnostics.note_dropped_image(reason, false);
                None
            }
        }
        // `/Lab` also reinterprets the codec's channels rather than
        // describing new ones: a 3-channel DCT stream under `[/Lab …]`
        // carries L*a*b*, not RGB. The codec has no way to know that —
        // it reports Rgb from its channel count — so the declared space
        // has to win. Reading those bytes as RGB renders
        // custom/image_lab yellow-green (a near-zero b* byte is a
        // strong blue, but as a blue channel it is black) where PDFium,
        // hayro and MuPDF all render blue.
        crate::page_ir::ImageColorSpace::Lab { .. }
            if d.color_space == crate::page_ir::ImageColorSpace::Rgb =>
        {
            Some(Some(ir.color_space.clone()))
        }
        // Same shape for a non-sRGB `/ICCBased` space: the codec reports
        // `Rgb` from its three channels and has no way to know they are
        // encoded in some other profile, so the declared space wins.
        crate::page_ir::ImageColorSpace::IccRgb { .. }
            if d.color_space == crate::page_ir::ImageColorSpace::Rgb =>
        {
            Some(Some(ir.color_space.clone()))
        }
        // A CMYK codec reports only channel arity. Preserve the
        // declared press-profile transform so sampling does not fall
        // back to DeviceCMYK's frozen table.
        crate::page_ir::ImageColorSpace::IccCmyk { .. }
            if d.color_space == crate::page_ir::ImageColorSpace::Cmyk =>
        {
            Some(Some(ir.color_space.clone()))
        }
        // A 2-colorant `/DeviceN` over a two-channel codec output: the
        // codec reports `Gray` from channel 0 alone, but both channels
        // are tints the baked table needs.
        crate::page_ir::ImageColorSpace::TintLut2 { .. }
            if matches!(d.format, crate::image::DecodedFormat::Multi2) =>
        {
            Some(Some(ir.color_space.clone()))
        }
        _ => Some(None),
    }
}

/// A JPX in-data opacity channel becomes this image's soft mask when the
/// dict opts in via `/SMaskInData` (and no `/SMask` overrides it); a
/// premultiplied one (`2`) is unassociated from `d`'s samples first.
/// `Some(None)` when there is no such mask; `None` drops the draw (recorded
/// as degraded).
fn in_data_alpha_smask(
    out: &CpuPreparedPage,
    ir: &crate::page_ir::ImageIr,
    d: &mut CodecSamples,
) -> Option<Option<std::sync::Arc<crate::page_ir::ImageSMask>>> {
    let Some(opacity) = d.alpha.clone() else {
        return Some(None);
    };
    match ir.smask_in_data {
        1 => {}
        2 => {
            let Some(unassociated) = unpremultiply_in_data_alpha(&d.samples, &opacity, d.format)
            else {
                out.diagnostics.note_dropped_image(
                    "JPX premultiplied in-data alpha has an invalid decoded layout, draw skipped"
                        .into(),
                    false,
                );
                return None;
            };
            d.samples = unassociated;
        }
        // /SMaskInData 0: ignore the alpha, paint the RGB opaque.
        _ => return Some(None),
    }
    Some(Some(std::sync::Arc::new(crate::page_ir::ImageSMask {
        width: d.width,
        height: d.height,
        bits_per_component: 8,
        decode: None,
        samples: opacity,
        codec: None,
        codec_data: None,
        codec_parms: None,
    })))
}

#[allow(clippy::too_many_arguments)]
fn build_prepared_from_promoted(
    out: &CpuPreparedPage,
    ir: &crate::page_ir::ImageIr,
    hit: CodecSamples,
    bounds: DeviceRect,
    clip: Option<u32>,
    clip_has_mask: bool,
    inv: Matrix,
    target_size: Option<(u32, u32)>,
    interpolation: crate::page_ir::InterpolationMode,
    stencil_rgb: [u8; 3],
    alpha: u8,
    blend: crate::page_ir::BlendMode,
) -> Box<crate::render_cpu::image::PreparedImage> {
    let (img_w, img_h) = (hit.width, hit.height);
    Box::new(crate::render_cpu::image::PreparedImage {
        origin: crate::page_ir::PaintOrigin::default(),
        bounds,
        clip,
        clip_has_mask,
        inv,
        width: img_w,
        height: img_h,
        bpc: 8,
        color_space: crate::page_ir::ImageColorSpace::Rgb,
        decode: None,
        samples: hit.samples,
        sample_lut: None,
        smask: resolve_smask(out, ir.smask.as_deref(), target_size),
        mask: resolve_mask(out, ir.mask.as_ref(), target_size),
        interpolation,
        footprint: [
            (inv.a.abs() + inv.c.abs()) * img_w as f64,
            (inv.b.abs() + inv.d.abs()) * img_h as f64,
        ],
        is_stencil: ir.is_stencil,
        stencil_rgb,
        alpha,
        blend,
    })
}

fn codec_pre_promotion_candidate(
    ir: &crate::page_ir::ImageIr,
    ring_ok: bool,
    alpha_u8: u8,
) -> bool {
    const MAX_PROMOTE_PIXELS: usize = 64 * 1024 * 1024;
    if ir.smask_in_data != 0
        || ir.is_stencil
        || !matches!(ir.bits_per_component, 8 | 16)
        || matches!(ir.mask, Some(crate::page_ir::ImageMask::ColorKey(_)))
    {
        return false;
    }
    if let Some(n) = (ir.width as usize).checked_mul(ir.height as usize)
        && n > MAX_PROMOTE_PIXELS
    {
        return false;
    }
    let sixteen_bit_device = ir.bits_per_component == 16
        && matches!(
            ir.color_space,
            crate::page_ir::ImageColorSpace::Gray
                | crate::page_ir::ImageColorSpace::Rgb
                | crate::page_ir::ImageColorSpace::Cmyk
        );
    if sixteen_bit_device {
        let unmasked_opaque = ir.smask.is_none() && ir.mask.is_none() && alpha_u8 == 255;
        return !unmasked_opaque || ring_ok;
    }
    matches!(
        ir.color_space,
        crate::page_ir::ImageColorSpace::Indexed { .. }
            | crate::page_ir::ImageColorSpace::IccRgb { .. }
            | crate::page_ir::ImageColorSpace::IccCmyk { .. }
            | crate::page_ir::ImageColorSpace::Lab { .. }
            | crate::page_ir::ImageColorSpace::TintLut { .. }
            | crate::page_ir::ImageColorSpace::TintLut2 { .. }
    )
}

fn codec_promotion_cache_key(
    out: &CpuPreparedPage,
    kind: crate::page_ir::ImageCodecKind,
    data: &[u8],
    ir: &crate::page_ir::ImageIr,
    target_size: Option<(u32, u32)>,
) -> Option<ImageCacheKey> {
    use crate::image::{DecodeParameters, ImageDescriptor, StreamFilter};
    if !(out.image_cache.is_some() || out.strip_decodes.is_some()) {
        return None;
    }
    let filter = match kind {
        crate::page_ir::ImageCodecKind::Dct => StreamFilter::DctDecode,
        crate::page_ir::ImageCodecKind::Jpx => StreamFilter::Jpx,
        crate::page_ir::ImageCodecKind::Jbig2 => StreamFilter::Jbig2,
        crate::page_ir::ImageCodecKind::CcittFax => StreamFilter::CcittFax,
    };
    let codec = out.codecs.get(filter)?;
    let space_desc = crate::color::ColorSpaceDesc {
        family: declared_space_family(&ir.color_space),
        components: ir.color_space.components() as u8,
        object: None,
    };
    let descriptor = ImageDescriptor {
        width: ir.width,
        height: ir.height,
        bits_per_component: ir.bits_per_component,
        color_space: Some(space_desc),
        is_mask: false,
        interpolate: false,
        filters: vec![filter],
        object: None,
    };
    let params = match &ir.codec_parms {
        Some(p) => DecodeParameters {
            decode: None,
            jbig2_globals: p.jbig2_globals.clone(),
            ccitt: Some(crate::image::CcittParams {
                k: p.k,
                columns: p.columns,
                rows: p.rows,
                black_is_1: p.black_is_1,
                byte_align: p.byte_align,
                end_of_line: p.end_of_line,
                end_of_block: p.end_of_block,
            }),
            target_size,
            ignore_alpha: true,
        },
        None => DecodeParameters {
            target_size,
            ignore_alpha: true,
            ..DecodeParameters::default()
        },
    };
    let scale = match codec.reduction_level(data, &descriptor, &params, &out.decode_limits) {
        Some(level) => DecodeScaleKey::Level(level),
        None => DecodeScaleKey::Target(target_size),
    };
    let mut key = ImageCacheKey::new(
        kind,
        data,
        ir.width,
        ir.height,
        ir.bits_per_component,
        false,
        false,
        descriptor.color_space.as_ref(),
        ir.codec_parms.as_ref(),
        scale,
    );
    let mut h = key.parms ^ 0x9E37_79B9_7F4A_7C15;
    let mut mix = |bytes: &[u8]| {
        let (a, b) = content_hash_128(bytes);
        h = (h ^ a).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(29) ^ b;
    };
    mix_color_space_identity(&ir.color_space, &mut mix);
    if let Some(d) = &ir.decode {
        mix(b"decode");
        let bytes: Vec<u8> = d
            .iter()
            .flatten()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect();
        mix(&bytes);
    }
    key.codec = PROMOTION_CACHE_CODEC | (1 + key.codec);
    key.parms = h | 1;
    Some(key)
}

fn finish_codec_promotion(
    out: &CpuPreparedPage,
    prepared: Box<crate::render_cpu::image::PreparedImage>,
    ring_ok: bool,
    promo_key: ImageCacheKey,
    flight: Option<ImageDecodeFlightGuard<'_>>,
) -> Box<crate::render_cpu::image::PreparedImage> {
    let indexed = prepared.indexed_promotion_eligible();
    let generic = !indexed && prepared.generic_promotion_eligible();
    if !indexed && !generic {
        return prepared;
    }
    let unmasked_opaque =
        prepared.smask.is_none() && prepared.mask.is_none() && prepared.alpha == 255;
    if prepared.is_sixteen_bit_device_family() && unmasked_opaque && !ring_ok {
        return prepared;
    }
    let samples = if indexed {
        prepared.indexed_source_as_rgb8()
    } else {
        prepared.generic_source_as_rgb8()
    };
    let Some(samples) = samples else {
        return prepared;
    };
    let resolved = CodecSamples {
        samples: samples.clone(),
        width: prepared.width,
        height: prepared.height,
        bpc: 8,
        color_space: crate::page_ir::ImageColorSpace::Rgb,
        format: crate::image::DecodedFormat::Rgb8,
        alpha: None,
    };
    if let Some(flight) = flight {
        flight.complete(&resolved);
    }
    hold_for_later_strips(out, promo_key, &resolved);
    Box::new(prepared.with_rgb8_samples(samples))
}

/// Sentinel `codec` byte of a promotion entry in the image cache (the real
/// codecs use `0..=3`), so a resolved-RGB8 payload can never be served as a
/// decode and vice versa.
const PROMOTION_CACHE_CODEC: u8 = 0x80;

/// Resolve a per-pixel-transform image (non-sRGB ICC, Lab, tint tables; see
/// `PreparedImage::generic_promotion_eligible`) to RGB8 once and keep the
/// result in the image cache by content, so every later draw of it — in this
/// render and the next — takes the executor's RGB8 fast paths instead of
/// running the transform per tap. Byte-identical by construction: the stored
/// triples are exactly what `pixel()` computes for each texel.
///
/// The key is the 128-bit hash of the *source samples* plus a hash of
/// everything that shapes the per-texel result (the colour space's tables and
/// the `/Decode` array), so two draws of one object, or two objects with the
/// same bytes, share one conversion, and nothing else can match it.
///
/// Indexed (palette) images take the same route. The executor used to expand
/// them to RGB8 at every draw (`paint_image`), which for a 7 Mpx cover is a
/// full pass over the source per render; behind the cache only the first draw
/// pays it. The expansion is the one `paint_image` performs
/// (`PreparedImage::indexed_source_as_rgb8`), so the draw is unchanged.
fn promote_through_cache(
    out: &CpuPreparedPage,
    prepared: Box<crate::render_cpu::image::PreparedImage>,
    ring_ok: bool,
) -> Box<crate::render_cpu::image::PreparedImage> {
    let indexed = prepared.indexed_promotion_eligible();
    if !indexed && !prepared.generic_promotion_eligible() {
        return prepared;
    }
    // 16-bit device-space images are new to promotion: hold them back where
    // the RGB8 fast paths would repaint the 1-px border ring differently.
    let unmasked_opaque =
        prepared.smask.is_none() && prepared.mask.is_none() && prepared.alpha == 255;
    if prepared.is_sixteen_bit_device_family() && unmasked_opaque && !ring_ok {
        return prepared;
    }
    let key = (out.image_cache.is_some() || out.strip_decodes.is_some())
        .then(|| promotion_cache_key(&prepared));
    let cache = out.image_cache.as_ref().zip(key);
    let expected = prepared.width as usize * prepared.height as usize * 3;
    if let (Some(held), Some(key)) = (&out.strip_decodes, &key)
        && let Some(hit) = held.get(key)
        && hit.samples.len() == expected
    {
        return Box::new(prepared.with_rgb8_samples(hit.samples));
    }
    if let Some((cache, key)) = &cache
        && let Some(hit) = cache.get(key)
        && hit.samples.len() == expected
    {
        hold_for_later_strips(out, *key, &hit);
        return Box::new(prepared.with_rgb8_samples(hit.samples));
    }
    let samples = if indexed {
        prepared.indexed_source_as_rgb8()
    } else {
        prepared.generic_source_as_rgb8()
    };
    let Some(samples) = samples else {
        return prepared;
    };
    if let Some(key) = key {
        let resolved = CodecSamples {
            samples: samples.clone(),
            width: prepared.width,
            height: prepared.height,
            bpc: 8,
            color_space: crate::page_ir::ImageColorSpace::Rgb,
            format: crate::image::DecodedFormat::Rgb8,
            alpha: None,
        };
        hold_for_later_strips(out, key, &resolved);
        if let Some((cache, key)) = cache {
            cache.insert(key, resolved);
        }
    }
    Box::new(prepared.with_rgb8_samples(samples))
}

/// Placement half of "promoting an image to RGB8 cannot change its border
/// ring" (see `promote_through_cache` for the opacity/mask half).
///
/// The RGB8 fast paths apply only to axis-aligned draws, and there an unmasked
/// opaque image's edge is painted by pixel centre where the generic body paints
/// A10 fractional coverage. On whole-pixel device edges both agree (no ring),
/// and rotated or skewed draws take the generic body either way. An
/// axis-aligned placement with a fractional edge is reported unsafe.
fn placement_ring_unchanged_by_promotion(ctm: &Matrix) -> bool {
    let scale = ctm
        .a
        .abs()
        .max(ctm.b.abs())
        .max(ctm.c.abs())
        .max(ctm.d.abs());
    let tol = 1e-9 * scale.max(1.0);
    let whole = |v: f64| (v - v.round()).abs() <= 1e-6;
    if ctm.b.abs() <= tol && ctm.c.abs() <= tol {
        whole(ctm.e) && whole(ctm.e + ctm.a) && whole(ctm.f) && whole(ctm.f + ctm.d)
    } else if ctm.a.abs() <= tol && ctm.d.abs() <= tol {
        whole(ctm.e) && whole(ctm.e + ctm.c) && whole(ctm.f) && whole(ctm.f + ctm.b)
    } else {
        true
    }
}

/// The cache identity of a promoted image: see [`promote_through_cache`].
fn promotion_cache_key(img: &crate::render_cpu::image::PreparedImage) -> ImageCacheKey {
    let (h0, h1) = content_hash_128(&img.samples);
    // Fold the colour space's tables and the /Decode array into `parms`.
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut mix = |bytes: &[u8]| {
        let (a, b) = content_hash_128(bytes);
        h = (h ^ a).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(29) ^ b;
    };
    let f32s =
        |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    mix_color_space_identity(&img.color_space, &mut mix);
    if let Some(d) = &img.decode {
        mix(b"decode");
        mix(&f32s(&d.iter().flatten().copied().collect::<Vec<f32>>()));
    }
    ImageCacheKey {
        h0,
        h1,
        len: img.samples.len(),
        codec: PROMOTION_CACHE_CODEC,
        width: img.width,
        height: img.height,
        bpc: img.bpc,
        is_mask: false,
        want_alpha: false,
        // The colour space is folded into `parms` below.
        space: None,
        // A promotion expands samples already at their final resolution,
        // which `width`/`height` and the content hash pin.
        scale: DecodeScaleKey::Level(0),
        parms: h | 1,
    }
}

/// Feed everything that shapes a texel's resolved colour under `space` into
/// `mix`: the family tag and its tables, and for an Indexed space the base
/// space (recursively), `hival` and the palette bytes.
fn mix_color_space_identity(space: &crate::page_ir::ImageColorSpace, mix: &mut impl FnMut(&[u8])) {
    use crate::page_ir::ImageColorSpace;
    let f32s =
        |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    match space {
        ImageColorSpace::Gray => mix(b"gray"),
        ImageColorSpace::Rgb => mix(b"rgb"),
        ImageColorSpace::Cmyk => mix(b"cmyk"),
        ImageColorSpace::Indexed {
            base,
            hival,
            lookup,
        } => {
            mix(b"indexed");
            mix_color_space_identity(base, mix);
            mix(&hival.to_le_bytes());
            mix(lookup);
        }
        ImageColorSpace::IccRgb { trc, matrix } => {
            mix(b"iccrgb");
            mix(&f32s(trc));
            mix(&f32s(matrix));
        }
        ImageColorSpace::IccCmyk { transform } => {
            mix(b"icccmyk");
            mix(&[transform.grid]);
            for t in &transform.input_tables {
                mix(&f32s(t));
            }
            mix(&f32s(
                &transform
                    .clut
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<f32>>(),
            ));
            for t in &transform.output_tables {
                mix(&f32s(t));
            }
        }
        ImageColorSpace::Lab { white_point, range } => {
            mix(b"lab");
            mix(&f32s(white_point));
            mix(&f32s(range));
        }
        ImageColorSpace::TintLut { rgb } => {
            mix(b"tint");
            mix(rgb);
        }
        ImageColorSpace::TintLut2 { rgb } => {
            mix(b"tint2");
            mix(rgb);
        }
    }
}

/// Resolve an image's soft mask, decoding it through the registry when it is
/// codec-encoded (MRC scans mask a JPX foreground with JBIG2). A mask that
/// cannot be decoded is dropped rather than failing the draw — the image
/// then paints unmasked, which preflight normally prevents by routing the
/// page away on the missing `NEEDS_*` feature.
fn resolve_smask(
    out: &CpuPreparedPage,
    smask: Option<&crate::page_ir::ImageSMask>,
    target_size: Option<(u32, u32)>,
) -> Option<std::sync::Arc<crate::page_ir::ImageSMask>> {
    let smask = smask?;
    if smask.codec.is_none() {
        return Some(std::sync::Arc::new(smask.clone()));
    }
    // A soft mask shares its base draw's device footprint (same placement CTM),
    // so it takes the same reduced-decode hint.
    let (decoded, _) = decode_codec_samples(
        out,
        smask.codec?,
        smask.codec_data.as_deref()?,
        smask.width,
        smask.height,
        smask.bits_per_component,
        true,
        false,
        true,
        smask.codec_parms.clone(),
        target_size,
        // A soft mask is grayscale by construction; it has no PDF colour space
        // to override the container's.
        None,
        None,
    )?;
    Some(std::sync::Arc::new(crate::page_ir::ImageSMask {
        width: decoded.width,
        height: decoded.height,
        bits_per_component: decoded.bpc,
        decode: smask.decode.clone(),
        samples: decoded.samples,
        codec: None,
        codec_data: None,
        codec_parms: None,
    }))
}

/// Resolve an explicit `/Mask`. Color-key passes through untouched; a stencil
/// mask is decoded through the codec registry when encoded (JBIG2/CCITT masks),
/// exactly like [`resolve_smask`]. A stencil that cannot be decoded is dropped
/// (the image then paints unmasked) rather than failing the draw.
fn resolve_mask(
    out: &CpuPreparedPage,
    mask: Option<&crate::page_ir::ImageMask>,
    target_size: Option<(u32, u32)>,
) -> Option<crate::page_ir::ImageMask> {
    match mask? {
        crate::page_ir::ImageMask::ColorKey(ranges) => {
            Some(crate::page_ir::ImageMask::ColorKey(ranges.clone()))
        }
        crate::page_ir::ImageMask::Stencil(sm) => {
            let resolved = resolve_smask(out, Some(sm), target_size)?;
            Some(crate::page_ir::ImageMask::Stencil(resolved))
        }
    }
}

/// Short name of a single-component *reinterpreting* image color space, for
/// degraded-draw diagnostics. Any other space maps to `"reinterpreting"`.
fn reinterpreting_space_name(cs: &crate::page_ir::ImageColorSpace) -> &'static str {
    match cs {
        crate::page_ir::ImageColorSpace::Indexed { .. } => "Indexed",
        crate::page_ir::ImageColorSpace::TintLut { .. } => "TintLut",
        crate::page_ir::ImageColorSpace::TintLut2 { .. } => "TintLut2",
        crate::page_ir::ImageColorSpace::IccRgb { .. } => "IccRgb",
        crate::page_ir::ImageColorSpace::IccCmyk { .. } => "IccCmyk",
        _ => "reinterpreting",
    }
}

/// A codec's output, repacked for [`crate::render_cpu::image::PreparedImage`] sampling.
#[derive(Debug, Clone)]
struct CodecSamples {
    samples: std::sync::Arc<[u8]>,
    width: u32,
    height: u32,
    bpc: u8,
    color_space: crate::page_ir::ImageColorSpace,
    /// The codec's own output layout, kept so a *reinterpreting* PDF space can
    /// tell a two-channel duotone from gray+alpha.
    format: crate::image::DecodedFormat,
    /// A tight 8-bit grayscale opacity plane split out of a JPX RGBA decode
    /// (`/SMaskInData`); `None` for every other codec output.
    alpha: Option<std::sync::Arc<[u8]>>,
}

/// Convert a JPX `/SMaskInData 2` base plane from associated to straight
/// samples before the alpha plane is used as an ordinary soft mask.
///
/// An alpha-zero pixel has no defined straight colour. Canonicalize it to zero
/// so interpolation cannot leak hidden premultiplied components into a
/// neighbouring partially-covered pixel.
fn unpremultiply_in_data_alpha(
    samples: &[u8],
    alpha: &[u8],
    format: crate::image::DecodedFormat,
) -> Option<std::sync::Arc<[u8]>> {
    let channels = match format {
        crate::image::DecodedFormat::Rgba8 => 3,
        crate::image::DecodedFormat::GrayA8 => 1,
        _ => return None,
    };
    if samples.len() != alpha.len().checked_mul(channels)? {
        return None;
    }
    let mut straight = zeroed_arc(samples.len());
    unique_arc_mut(&mut straight).copy_from_slice(samples);
    for (pixel, &a) in unique_arc_mut(&mut straight)
        .chunks_exact_mut(channels)
        .zip(alpha)
    {
        if a == 0 {
            pixel.fill(0);
            continue;
        }
        let a = u32::from(a);
        for component in pixel {
            let value = (u32::from(*component) * 255 + a / 2) / a;
            *component = value.min(255) as u8;
        }
    }
    Some(straight)
}

#[derive(Debug, Clone, Copy)]
struct StripRegionContext {
    bounds: DeviceRect,
    inv: Matrix,
}

#[derive(Debug, Clone, Copy)]
struct AppliedStripRegion {
    full_w: u32,
    full_h: u32,
    src_rect: (u32, u32, u32, u32),
}

fn cropped_region_inv(inv: &Matrix, full_w: u32, full_h: u32, src_rect: (u32, u32, u32, u32)) -> Matrix {
    let (sx, sy, sw, sh) = src_rect;
    let fw = f64::from(full_w);
    let fh = f64::from(full_h);
    let scale_x = fw / f64::from(sw);
    let scale_y = fh / f64::from(sh);
    Matrix {
        a: inv.a * scale_x,
        b: inv.b * scale_y,
        c: inv.c * scale_x,
        d: inv.d * scale_y,
        e: (inv.e * fw - f64::from(sx)) / f64::from(sw),
        f: 1.0 - ((1.0 - inv.f) * fh - f64::from(sy)) / f64::from(sh),
    }
}

fn compute_jpx_strip_region(
    codec: &dyn crate::image::ImageCodec,
    data: &[u8],
    descriptor: &crate::image::ImageDescriptor,
    params: &crate::image::DecodeParameters,
    limits: &crate::image::DecodeLimits,
    ctx: &StripRegionContext,
) -> Option<AppliedStripRegion> {
    if descriptor.width == 0 || descriptor.height == 0 {
        return None;
    }
    let level = codec.reduction_level(data, descriptor, params, limits)?;
    if level >= 31 {
        return None;
    }
    let full_w = (0..level).fold(descriptor.width, |v, _| v.div_ceil(2));
    let full_h = (0..level).fold(descriptor.height, |v, _| v.div_ceil(2));
    if full_w == 0 || full_h == 0 {
        return None;
    }
    let x0 = f64::from(ctx.bounds.x);
    let y0 = f64::from(ctx.bounds.y);
    let x1 = x0 + f64::from(ctx.bounds.width);
    let y1 = y0 + f64::from(ctx.bounds.height);
    let mut min_tx = f64::INFINITY;
    let mut max_tx = f64::NEG_INFINITY;
    let mut min_ty = f64::INFINITY;
    let mut max_ty = f64::NEG_INFINITY;
    for (dx, dy) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
        let p = ctx.inv.apply(Point { x: dx, y: dy });
        let tx = p.x * f64::from(full_w);
        let ty = (1.0 - p.y) * f64::from(full_h);
        if !tx.is_finite() || !ty.is_finite() {
            return None;
        }
        min_tx = min_tx.min(tx);
        max_tx = max_tx.max(tx);
        min_ty = min_ty.min(ty);
        max_ty = max_ty.max(ty);
    }
    let fp_x = (ctx.inv.a.abs() + ctx.inv.c.abs()) * f64::from(full_w);
    let fp_y = (ctx.inv.b.abs() + ctx.inv.d.abs()) * f64::from(full_h);
    let margin_x = (fp_x * 0.5).ceil().max(1.0);
    let margin_y = (fp_y * 0.5).ceil().max(1.0);
    let sx = (min_tx.floor() - margin_x).max(0.0) as u32;
    let sy = (min_ty.floor() - margin_y).max(0.0) as u32;
    let ex = (max_tx.ceil() + margin_x).min(f64::from(full_w)) as u32;
    let ey = (max_ty.ceil() + margin_y).min(f64::from(full_h)) as u32;
    if ex <= sx || ey <= sy {
        return None;
    }
    let sw = ex - sx;
    let sh = ey - sy;
    let crop_area = u128::from(sw) * u128::from(sh);
    let full_area = u128::from(full_w) * u128::from(full_h);
    if crop_area.saturating_mul(4) >= full_area.saturating_mul(3) {
        return None;
    }
    Some(AppliedStripRegion {
        full_w,
        full_h,
        src_rect: (sx, sy, sw, sh),
    })
}

fn promote_region_without_cache(
    prepared: Box<crate::render_cpu::image::PreparedImage>,
    ring_ok: bool,
) -> Box<crate::render_cpu::image::PreparedImage> {
    let indexed = prepared.indexed_promotion_eligible();
    if !indexed && !prepared.generic_promotion_eligible() {
        return prepared;
    }
    let unmasked_opaque =
        prepared.smask.is_none() && prepared.mask.is_none() && prepared.alpha == 255;
    if prepared.is_sixteen_bit_device_family() && unmasked_opaque && !ring_ok {
        return prepared;
    }
    let samples = if indexed {
        prepared.indexed_source_as_rgb8()
    } else {
        prepared.generic_source_as_rgb8()
    };
    match samples {
        Some(samples) => Box::new(prepared.with_rgb8_samples(samples)),
        None => prepared,
    }
}

/// Decode a codec-encoded image through the page's registry. The *decoded*
/// geometry wins over the dictionary's on mismatch, and the decoded format's
/// color space over the declared one — the codec knows what it produced.
fn decode_codec_image(
    out: &CpuPreparedPage,
    ir: &crate::page_ir::ImageIr,
    target_size: Option<(u32, u32)>,
    cache_raw: bool,
    strip_region: Option<StripRegionContext>,
) -> Option<(CodecSamples, Option<AppliedStripRegion>)> {
    decode_codec_samples(
        out,
        ir.codec?,
        ir.codec_data.as_deref()?,
        ir.width,
        ir.height,
        ir.bits_per_component,
        ir.is_stencil,
        !ir.is_stencil && ir.smask_in_data != 0,
        cache_raw,
        ir.codec_parms.clone(),
        target_size,
        Some(&ir.color_space),
        strip_region,
    )
}

/// The IR's image colour space as a `pdf_color` family, for the codec API's
/// descriptor. `TintLut` is a pre-resolved `/Separation`, and `Lab` keeps its
/// own family; the rest map by arity.
fn declared_space_family(
    space: &crate::page_ir::ImageColorSpace,
) -> crate::color::ColorSpaceFamily {
    match space {
        crate::page_ir::ImageColorSpace::Gray => crate::color::ColorSpaceFamily::DeviceGray,
        crate::page_ir::ImageColorSpace::Rgb => crate::color::ColorSpaceFamily::DeviceRgb,
        crate::page_ir::ImageColorSpace::Cmyk => crate::color::ColorSpaceFamily::DeviceCmyk,
        crate::page_ir::ImageColorSpace::Indexed { .. } => crate::color::ColorSpaceFamily::Indexed,
        crate::page_ir::ImageColorSpace::TintLut { .. }
        | crate::page_ir::ImageColorSpace::TintLut2 { .. } => {
            crate::color::ColorSpaceFamily::DeviceN
        }
        crate::page_ir::ImageColorSpace::Lab { .. } => crate::color::ColorSpaceFamily::Lab,
        crate::page_ir::ImageColorSpace::IccRgb { .. }
        | crate::page_ir::ImageColorSpace::IccCmyk { .. } => {
            crate::color::ColorSpaceFamily::IccBased
        }
    }
}

fn try_decode_strip_region(
    codec: &dyn crate::image::ImageCodec,
    data: &[u8],
    descriptor: &crate::image::ImageDescriptor,
    params: &crate::image::DecodeParameters,
    limits: &crate::image::DecodeLimits,
    region_plan: &mut Option<AppliedStripRegion>,
) -> Result<Option<crate::image::DecodedImage>, ()> {
    let Some(applied) = *region_plan else {
        return Ok(None);
    };
    match codec.decode_region(data, descriptor, params, applied.src_rect, limits) {
        Ok(img) if (img.width, img.height) == (applied.src_rect.2, applied.src_rect.3) => {
            Ok(Some(img))
        }
        Err(crate::image::ImageError::Cancelled) => Err(()),
        Ok(_) | Err(_) => {
            // Descriptor dimensions differed from codestream `siz` (or the
            // codec returned an uncropped raster): fall back to full decode
            // without applying the region UV crop.
            *region_plan = None;
            Ok(None)
        }
    }
}

/// The shared codec-decode path for base images and soft masks.
#[allow(clippy::too_many_arguments)]
fn decode_codec_samples(
    out: &CpuPreparedPage,
    kind: crate::page_ir::ImageCodecKind,
    data: &[u8],
    width: u32,
    height: u32,
    bits_per_component: u8,
    is_mask: bool,
    want_alpha: bool,
    cache_raw: bool,
    parms: Option<crate::page_ir::CodecParms>,
    target_size: Option<(u32, u32)>,
    declared_space: Option<&crate::page_ir::ImageColorSpace>,
    strip_region: Option<StripRegionContext>,
) -> Option<(CodecSamples, Option<AppliedStripRegion>)> {
    use crate::image::{DecodeParameters, DecodedFormat, ImageDescriptor, StreamFilter};
    if out.decode_limits.is_cancelled() {
        return None;
    }
    #[cfg(feature = "profiling")]
    let cache_key = DecodeCacheKey {
        data_ptr: data.as_ptr() as usize,
        data_len: data.len(),
        codec: match kind {
            crate::page_ir::ImageCodecKind::Dct => 0,
            crate::page_ir::ImageCodecKind::Jpx => 1,
            crate::page_ir::ImageCodecKind::Jbig2 => 2,
            crate::page_ir::ImageCodecKind::CcittFax => 3,
        },
        width,
        height,
        bpc: bits_per_component,
        is_mask,
        target: target_size,
    };
    #[cfg(feature = "profiling")]
    if strip_region.is_none()
        && let Some(cache) = &out.decode_cache
    {
        if let Some(cached) = lock_unpoisoned(&cache.entries).get(&cache_key).cloned() {
            let mut profile = out.profile.borrow_mut();
            profile.increment("codec.decode_cache.hits", 1);
            profile.increment("codec.decode_cache.hit_bytes", cached.samples.len() as u64);
            return Some((cached, None));
        }
        out.profile
            .borrow_mut()
            .increment("codec.decode_cache.misses", 1);
    }
    let filter = match kind {
        crate::page_ir::ImageCodecKind::Dct => StreamFilter::DctDecode,
        crate::page_ir::ImageCodecKind::Jpx => StreamFilter::Jpx,
        crate::page_ir::ImageCodecKind::Jbig2 => StreamFilter::Jbig2,
        crate::page_ir::ImageCodecKind::CcittFax => StreamFilter::CcittFax,
    };
    let Some(codec) = out.codecs.get(filter) else {
        out.diagnostics.note_dropped_image(
            format!("{filter:?} image draw skipped: no codec registered"),
            false,
        );
        return None;
    };
    let descriptor = ImageDescriptor {
        width,
        height,
        bits_per_component,
        // Read by codecs whose container carries a colour space the PDF
        // dictionary overrides (JPX: ISO 32000-1 §7.4.9): the family (an
        // `/Indexed` space bypasses a container palette) and the declared
        // component count (two keep a duotone's channels). Both are part of
        // the cache key below; no codec keys off `object`.
        color_space: declared_space.map(|space| crate::color::ColorSpaceDesc {
            family: declared_space_family(space),
            components: space.components() as u8,
            object: None,
        }),
        is_mask,
        interpolate: false,
        filters: vec![filter],
        object: None,
    };
    // Translate the IR's backend-neutral parms into the codec API's.
    let params = match &parms {
        Some(p) => DecodeParameters {
            decode: None,
            jbig2_globals: p.jbig2_globals.clone(),
            ccitt: Some(crate::image::CcittParams {
                k: p.k,
                columns: p.columns,
                rows: p.rows,
                black_is_1: p.black_is_1,
                byte_align: p.byte_align,
                end_of_line: p.end_of_line,
                end_of_block: p.end_of_block,
            }),
            target_size,
            ignore_alpha: !want_alpha,
        },
        None => DecodeParameters {
            target_size,
            ignore_alpha: !want_alpha,
            ..DecodeParameters::default()
        },
    };
    // Production decoded-image cache: content-hash probe before any decode.
    // The codec names the resolution it will decode this draw at, from the
    // same descriptor and parameters the decode below receives, so a reduced
    // decode is only ever served to draws the codec would reduce the same way.
    let image_key =
        (cache_raw && (out.image_cache.is_some() || out.strip_decodes.is_some())).then(|| {
            let scale = match codec.reduction_level(data, &descriptor, &params, &out.decode_limits)
            {
                Some(level) => DecodeScaleKey::Level(level),
                None => DecodeScaleKey::Target(target_size),
            };
            ImageCacheKey::new(
                kind,
                data,
                width,
                height,
                bits_per_component,
                is_mask,
                want_alpha,
                descriptor.color_space.as_ref(),
                parms.as_ref(),
                scale,
            )
        });
    // An earlier strip of this render decoded it and kept it for this one.
    if let (Some(held), Some(key)) = (&out.strip_decodes, &image_key)
        && let Some(decoded) = held.get(key)
    {
        return Some((decoded, None));
    }
    let mut region_plan = strip_region.and_then(|ctx| {
        compute_jpx_strip_region(codec, data, &descriptor, &params, &out.decode_limits, &ctx)
    });
    if region_plan.is_some()
        && let Some((cache, key)) = out.image_cache.as_ref().zip(image_key)
        && let Some(cached) = cache.get(&key)
    {
        hold_for_later_strips(out, key, &cached);
        return Some((cached, None));
    }
    #[cfg(feature = "profiling")]
    let decode_start = std::time::Instant::now();
    let Ok(region_img) = try_decode_strip_region(
        codec,
        data,
        &descriptor,
        &params,
        &out.decode_limits,
        &mut region_plan,
    ) else {
        return None;
    };
    let (image_key, image_decode_flight) = if region_img.is_some() {
        // Cropped region decodes must never be stored in SharedImageCache or StripDecodes.
        (None, None)
    } else {
        if let Some((cache, key)) = out.image_cache.as_ref().zip(image_key)
            && let Some((reason, is_limit)) = cache.get_failed(&key, &out.decode_limits)
        {
            out.diagnostics
                .note_dropped_image(reason.to_string(), is_limit);
            return None;
        }
        let flight = match out.image_cache.as_ref().zip(image_key) {
            Some((cache, key)) => match cache.probe(key) {
                ImageCacheProbe::Hit(cached) => {
                    hold_for_later_strips(out, key, &cached);
                    return Some((cached, None));
                }
                ImageCacheProbe::Leader(flight) => Some(flight),
            },
            None => None,
        };
        (image_key, flight)
    };
    let img = match region_img {
        Some(img) => img,
        None => match codec.decode(data, &descriptor, &params, &out.decode_limits) {
            Ok(img) => img,
            Err(crate::image::ImageError::Cancelled) => return None,
            Err(e) => {
                // The decode failed: this draw is silently dropped (blank). Record
                // it so a page left blank by an undecodable image is never mistaken
                // for a clean render (Workstream B3 / DEFERRED.md corpus item 1).
                let is_limit = e.is_limit();
                let reason = format!(
                    "{filter:?} {} image decode failed, draw skipped: {e}",
                    if is_mask { "mask" } else { "base" }
                );
                if let Some((cache, key)) = out.image_cache.as_ref().zip(image_key) {
                    cache.insert_failed(
                        key,
                        &out.decode_limits,
                        Arc::from(reason.as_str()),
                        is_limit,
                    );
                }
                out.diagnostics.note_dropped_image(reason, is_limit);
                return None;
            }
        },
    };
    if let Err(e) = img.validate(&out.decode_limits) {
        if !matches!(e, crate::image::ImageError::Cancelled) {
            let is_limit = e.is_limit();
            let reason = format!(
                "{filter:?} {} codec returned an invalid raster, draw skipped: {e}",
                if is_mask { "mask" } else { "base" }
            );
            if let Some((cache, key)) = out.image_cache.as_ref().zip(image_key) {
                cache.insert_failed(
                    key,
                    &out.decode_limits,
                    Arc::from(reason.as_str()),
                    is_limit,
                );
            }
            out.diagnostics.note_dropped_image(reason, is_limit);
        }
        return None;
    }
    #[cfg(feature = "profiling")]
    {
        let mut profile = out.profile.borrow_mut();
        profile.add_duration(
            match filter {
                StreamFilter::DctDecode => "codec.dct.decode",
                StreamFilter::Jpx => "codec.jpx.decode",
                StreamFilter::Jbig2 => "codec.jbig2.decode",
                StreamFilter::CcittFax => "codec.ccitt.decode",
                // The four codec kinds above are the only reachable filters.
                _ => "codec.other.decode",
            },
            decode_start.elapsed(),
        );
        profile.increment("codec.decode.calls", 1);
        profile.increment("codec.encoded_bytes", data.len() as u64);
        profile.increment("codec.decoded_pixels", img.width as u64 * img.height as u64);
        profile.increment("codec.decoded_bytes", img.data.len() as u64);
        profile.allocate_bytes(img.data.len() as u64);
    }
    #[cfg(feature = "profiling")]
    let decoded_allocation_bytes = img.data.len() as u64;
    let (color_space, comps, bpc, output_format_counter) = match img.format {
        DecodedFormat::Mono1 => (
            crate::page_ir::ImageColorSpace::Gray,
            1,
            1u8,
            "codec.output.mono1",
        ),
        DecodedFormat::Gray8 => (
            crate::page_ir::ImageColorSpace::Gray,
            1,
            8,
            "codec.output.gray8",
        ),
        DecodedFormat::Gray16 => (
            crate::page_ir::ImageColorSpace::Gray,
            1,
            16,
            "codec.output.gray16",
        ),
        // Gray+alpha repacks as 2 interleaved channels; the opacity plane is
        // split out below, leaving a 1-channel DeviceGray base raster.
        DecodedFormat::GrayA8 => (
            crate::page_ir::ImageColorSpace::Gray,
            2,
            8,
            "codec.output.graya8",
        ),
        // Two raw channels the PDF `/ColorSpace` interprets; the reinterpreting
        // branch above swaps `Gray` for the declared 2-component space.
        DecodedFormat::Multi2 => (
            crate::page_ir::ImageColorSpace::Gray,
            2,
            8,
            "codec.output.multi2",
        ),
        DecodedFormat::Rgb8 => (
            crate::page_ir::ImageColorSpace::Rgb,
            3,
            8,
            "codec.output.rgb8",
        ),
        // RGBA repacks as 4 interleaved channels; the opacity plane is split out
        // below into `alpha`, leaving a 3-channel DeviceRGB base raster.
        DecodedFormat::Rgba8 => (
            crate::page_ir::ImageColorSpace::Rgb,
            4,
            8,
            "codec.output.rgba8",
        ),
        DecodedFormat::Cmyk8 => (
            crate::page_ir::ImageColorSpace::Cmyk,
            4,
            8,
            "codec.output.cmyk8",
        ),
    };
    #[cfg(feature = "profiling")]
    out.profile.borrow_mut().increment(output_format_counter, 1);
    #[cfg(not(feature = "profiling"))]
    let _ = output_format_counter;
    // PreparedImage sampling assumes tight byte-aligned rows; repack if the
    // codec used a wider stride.
    let tight = (img.width as usize * comps * bpc as usize).div_ceil(8);
    #[cfg(feature = "profiling")]
    let repack_start = std::time::Instant::now();
    let samples: std::sync::Arc<[u8]> = if img.stride == tight {
        img.data
    } else {
        let mut packed = zeroed_arc(tight * img.height as usize);
        let packed_data = unique_arc_mut(&mut packed);
        for y in 0..img.height as usize {
            let src = &img.data[y * img.stride..y * img.stride + tight];
            packed_data[y * tight..(y + 1) * tight].copy_from_slice(src);
        }
        packed
    };
    #[cfg(feature = "profiling")]
    {
        let mut profile = out.profile.borrow_mut();
        profile.add_duration("codec.repack", repack_start.elapsed());
        if img.stride != tight {
            profile.increment("codec.repacked_rows", img.height as u64);
            profile.increment("codec.repacked_bytes", samples.len() as u64);
            profile.allocate_bytes(samples.len() as u64);
            profile.release_bytes(decoded_allocation_bytes);
        }
    }
    // A JPX RGBA decode carries an in-data opacity channel: de-interleave it
    // into a tight 3-channel DeviceRGB base raster plus a grayscale alpha plane
    // (the `/SMaskInData` soft mask). Other formats pass through unchanged.
    let (samples, alpha) = match img.format {
        // The opacity plane is the last of `n` interleaved channels; the base
        // raster keeps the leading `n - 1` (RGB for Rgba8, gray for GrayA8).
        // When `!want_alpha` (for example a GrayA8 JPX with `/SMaskInData 0`),
        // skip allocating and populating the unused opacity buffer.
        DecodedFormat::Rgba8 | DecodedFormat::GrayA8 => {
            let n = if matches!(img.format, DecodedFormat::Rgba8) {
                4
            } else {
                2
            };
            let base_n = n - 1;
            let px = img.width as usize * img.height as usize;
            let mut base = zeroed_arc(px * base_n);
            let base_data = unique_arc_mut(&mut base);
            if want_alpha {
                let mut opacity = zeroed_arc(px);
                let opacity_data = unique_arc_mut(&mut opacity);
                for i in 0..px {
                    base_data[i * base_n..(i + 1) * base_n]
                        .copy_from_slice(&samples[i * n..i * n + base_n]);
                    opacity_data[i] = samples[i * n + base_n];
                }
                (base, Some(opacity))
            } else {
                for i in 0..px {
                    base_data[i * base_n..(i + 1) * base_n]
                        .copy_from_slice(&samples[i * n..i * n + base_n]);
                }
                (base, None)
            }
        }
        _ => (samples, None),
    };
    let decoded = CodecSamples {
        samples,
        format: img.format,
        width: img.width,
        height: img.height,
        bpc,
        color_space,
        alpha,
    };
    if let Some(flight) = image_decode_flight {
        flight.complete(&decoded);
    }
    if let Some(key) = image_key {
        hold_for_later_strips(out, key, &decoded);
    }
    #[cfg(feature = "profiling")]
    if region_plan.is_none()
        && let Some(cache) = &out.decode_cache
    {
        lock_unpoisoned(&cache.entries).insert(cache_key, decoded.clone());
    }
    Some((decoded, region_plan))
}

/// Open group / soft-mask-content scope being lowered.
struct ScopeBuilder {
    begin_index: usize,
    bounds: Option<DeviceRect>,
}

/// Union a just-emitted command's device bounds into the innermost open scope.
fn accumulate_scope_bounds(scope_stack: &mut [ScopeBuilder], bounds: Option<DeviceRect>) {
    if let (Some(gb), Some(b)) = (scope_stack.last_mut(), bounds) {
        if b.width == 0 || b.height == 0 {
            return;
        }
        gb.bounds = Some(match gb.bounds {
            Some(cur) => union(cur, b),
            None => b,
        });
    }
}

/// Bounding union of two device rects (ignoring zero-size rects).
/// Union of two optional device bounds (a fill and a stroke of the same run).
fn union_rect(a: Option<DeviceRect>, b: Option<DeviceRect>) -> Option<DeviceRect> {
    match (a, b) {
        (Some(a), Some(b)) => Some(union(a, b)),
        (some, None) | (None, some) => some,
    }
}

fn union(a: DeviceRect, b: DeviceRect) -> DeviceRect {
    if a.width == 0 || a.height == 0 {
        return b;
    }
    if b.width == 0 || b.height == 0 {
        return a;
    }
    let x0 = a.x.min(b.x);
    let y0 = a.y.min(b.y);
    let x1 = (a.x + a.width as i32).max(b.x + b.width as i32);
    let y1 = (a.y + a.height as i32).max(b.y + b.height as i32);
    DeviceRect {
        x: x0,
        y: y0,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    }
}

/// Flatten a clip path, classify it (rect vs mask), intersect its rectangular
/// envelope with ancestors, and push it onto the clip graph.
fn push_clip(
    out: &mut CpuPreparedPage,
    clip_stack: &mut Vec<u32>,
    share: &mut ClipShare,
    path: &PathData,
    ctm: Matrix,
    rule: crate::page_ir::FillRule,
) {
    let pt_start = out.points.len();
    let range_start = out.subpaths.len() as u32;
    flatten_into(path, ctm, &mut out.points, &mut out.subpaths);
    let range_end = out.subpaths.len() as u32;
    #[cfg(feature = "profiling")]
    let prof_clip_points = (out.points.len() - pt_start) as u64;

    let (bx0, by0, bx1, by1) = device_bounds(&out.points[pt_start..], out.size);
    let path_rect = DeviceRect {
        x: bx0,
        y: by0,
        width: (bx1 - bx0).max(0) as u32,
        height: (by1 - by0).max(0) as u32,
    };

    let parent = clip_stack.last().copied();
    let parent_bounds = parent.map(|p| out.clips[p as usize].bounds);
    let bounds = match parent_bounds {
        Some(pb) => intersect(pb, path_rect),
        None => path_rect,
    };

    // A single-subpath axis-aligned rectangle → pure rect clip (bounds only, no
    // mask), whether or not its edges are pixel-aligned. A per-clip full-region
    // `Alpha8` mask for every fractional-edge `re W n` is what makes clip-dense
    // vector pages (music notation, maps) take seconds/page or time out.
    let is_rect = range_end - range_start == 1 && is_axis_aligned_rect(&out.points[pt_start..]);

    let kind = if is_rect {
        // Rect clips need no geometry; reclaim the arenas.
        out.points.truncate(pt_start);
        out.subpaths.truncate(range_start as usize);
        ClipKind::Rect
    } else {
        let krule = match rule {
            crate::page_ir::FillRule::NonZero => FillRule::NonZero,
            crate::page_ir::FillRule::EvenOdd => FillRule::EvenOdd,
        };
        ClipKind::Path {
            subpath_range: (range_start, range_end),
            rule: krule,
        }
    };
    #[cfg(feature = "profiling")]
    if !out.lower_prof.disabled {
        let prof = &mut out.lower_prof;
        prof.clip_ops += 1;
        if is_rect {
            prof.clip_rects += 1;
        } else {
            let (lines, curves, _, _) = LowerProf::path_census(path, ctm);
            prof.clip_paths += 1;
            prof.clip_lines += lines;
            prof.clip_curves += curves;
            prof.clip_path_points += prof_clip_points;
        }
    }
    let has_mask = matches!(kind, ClipKind::Path { .. })
        || parent
            .map(|p| out.clips[p as usize].has_mask)
            .unwrap_or(false);

    let (kind, mask_source) = share.resolve(out, kind, bounds, parent);
    let cid = out.clips.len() as u32;
    out.clips.push(PreparedClip {
        parent,
        bounds,
        mask_bounds: intersect(bounds, row_window(out)),
        kind,
        has_mask,
        mask_source,
    });
    clip_stack.push(cid);
}

/// Whether identical path clips share one mask. On by default;
/// `PDF_RENDERER_CLIPSHARE=off` (or `0`) disables it, for paired A/B isolation
/// on one binary. Read once.
fn clip_share_enabled() -> bool {
    #[cfg(test)]
    if CLIP_SHARE_OFF_FOR_TEST.with(std::cell::Cell::get) {
        return false;
    }
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("PDF_RENDERER_CLIPSHARE") {
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            v != "off" && v != "0" && v != "false"
        }
        Err(_) => true,
    })
}

#[cfg(test)]
thread_local! {
    /// Lets a test lower the same page with and without clip sharing.
    pub(crate) static CLIP_SHARE_OFF_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What makes two path clips the same mask: the same flattened geometry
/// (hashed here, compared bit for bit on a match), fill rule and envelope,
/// under the same mask above them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ClipShareKey {
    geometry: u64,
    even_odd: bool,
    bounds: (i32, i32, u32, u32),
    /// The (already shared) mask source of the parent chain.
    above: Option<u32>,
}

/// Path clips lowered so far, by content.
///
/// Producers re-establish one clip path around every element (`q <path> W n
/// ... Q`, repeated), and each `W` used to become a clip with a mask of its
/// own over the whole envelope: 200 repeats of a page-sized clip built and
/// held 200 identical masks. A clip's mask is the product of the coverage of
/// its path and of every path clip above it, over its envelope, so two clips
/// with bit-identical device geometry, the same rule and envelope, and the
/// same mask above them have byte-identical masks. The later clip is pointed
/// at the mask and geometry of the first, and its copy of the points is
/// dropped.
#[derive(Debug, Default)]
struct ClipShare {
    by_key: HashMap<ClipShareKey, Vec<u32>>,
}

impl ClipShare {
    /// Clips kept per key. The hash is not collision-resistant and its input
    /// comes from the document, so a crafted page could pile distinct clips
    /// onto one key; beyond this many they simply stop being shared.
    const MAX_PER_KEY: usize = 4;

    /// Decide the kind and mask source of the clip about to be pushed. For a
    /// path clip whose geometry sits at the tail of the arenas, an identical
    /// earlier clip takes over both (and the tail is reclaimed).
    fn resolve(
        &mut self,
        out: &mut CpuPreparedPage,
        kind: ClipKind,
        bounds: DeviceRect,
        parent: Option<u32>,
    ) -> (ClipKind, Option<u32>) {
        let above = parent.and_then(|p| out.clips[p as usize].mask_source);
        let ClipKind::Path {
            subpath_range,
            rule,
        } = kind
        else {
            return (kind, above);
        };
        let cid = out.clips.len() as u32;
        if bounds.width == 0 || bounds.height == 0 || !clip_share_enabled() {
            return (kind, Some(cid));
        }
        let (first, last) = (subpath_range.0 as usize, subpath_range.1 as usize);
        let mut geometry: u64 = 0x9E37_79B9_7F4A_7C15 ^ (last - first) as u64;
        let mut mix = |word: u64| {
            geometry = (geometry ^ word)
                .wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                .rotate_left(31);
        };
        for &(start, end) in &out.subpaths[first..last] {
            mix((end - start) as u64);
            for p in &out.points[start..end] {
                mix((u64::from(p[0].to_bits()) << 32) | u64::from(p[1].to_bits()));
            }
        }
        let key = ClipShareKey {
            geometry,
            even_odd: matches!(rule, FillRule::EvenOdd),
            bounds: (bounds.x, bounds.y, bounds.width, bounds.height),
            above,
        };
        let known = self.by_key.entry(key).or_default();
        for &candidate in known.iter() {
            let ClipKind::Path {
                subpath_range: shared,
                ..
            } = out.clips[candidate as usize].kind
            else {
                continue;
            };
            if !same_clip_geometry(out, subpath_range, shared) {
                continue;
            }
            // The new copy is the arena tail and nothing refers to it yet.
            if let Some(&(tail, _)) = out.subpaths.get(first) {
                out.points.truncate(tail);
            }
            out.subpaths.truncate(first);
            return (
                ClipKind::Path {
                    subpath_range: shared,
                    rule,
                },
                Some(candidate),
            );
        }
        if known.len() < Self::MAX_PER_KEY {
            known.push(cid);
        }
        (kind, Some(cid))
    }
}

/// Whether two subpath ranges hold bit-identical polylines.
fn same_clip_geometry(out: &CpuPreparedPage, a: (u32, u32), b: (u32, u32)) -> bool {
    let (sa, sb) = (
        &out.subpaths[a.0 as usize..a.1 as usize],
        &out.subpaths[b.0 as usize..b.1 as usize],
    );
    sa.len() == sb.len()
        && sa.iter().zip(sb).all(|(&(s0, e0), &(s1, e1))| {
            let (pa, pb) = (&out.points[s0..e0], &out.points[s1..e1]);
            pa.len() == pb.len()
                && pa.iter().zip(pb).all(|(p, q)| {
                    p[0].to_bits() == q[0].to_bits() && p[1].to_bits() == q[1].to_bits()
                })
        })
}

#[allow(clippy::too_many_arguments)]
fn lower_fill(
    out: &mut CpuPreparedPage,
    path: &PathData,
    ctm: Matrix,
    rule: crate::page_ir::FillRule,
    color: crate::page_ir::Color,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    soft_active: bool,
    shading: Option<Box<PreparedShading>>,
    stencil: Option<Box<crate::render_cpu::image::PreparedImage>>,
) -> Option<DeviceRect> {
    let range_start = out.subpaths.len() as u32;
    let pt_start = out.points.len();
    #[cfg(feature = "profiling")]
    if !out.lower_prof.disabled {
        // Everything since the op boundary is fill bookkeeping; the census is
        // charged to its own bucket so it cannot inflate the flatten share.
        out.lower_prof.lap(LowerBucket::FillFinish);
        let (lines, curves, adaptive, bins) = LowerProf::path_census(path, ctm);
        let prof = &mut out.lower_prof;
        prof.fill_ops += 1;
        prof.fill_lines += lines;
        prof.fill_curves += curves;
        prof.fill_curve_segments_adaptive += adaptive;
        for (total, bin) in prof.fill_curve_bins.iter_mut().zip(bins) {
            *total += bin;
        }
        prof.lap(LowerBucket::Census);
    }
    flatten_into(path, ctm, &mut out.points, &mut out.subpaths);
    #[cfg(feature = "profiling")]
    {
        out.lower_prof.lap(LowerBucket::FillFlatten);
        out.lower_prof.fill_points += (out.points.len() - pt_start) as u64;
    }
    let range_end = out.subpaths.len() as u32;
    if range_end == range_start {
        return None; // empty path
    }

    // Drop fills whose device geometry is corrupt (see `device_bounds_sane`).
    let Some((bx0, by0, bx1, by1)) =
        device_bounds_sane(&out.points[pt_start..], out.size, out.sanity_extent)
    else {
        #[cfg(feature = "profiling")]
        {
            out.lower_prof.cull_fill_insane += 1;
        }
        out.points.truncate(pt_start);
        out.subpaths.truncate(range_start as usize);
        return None;
    };
    let mut bounds = DeviceRect {
        x: bx0,
        y: by0,
        width: (bx1 - bx0).max(0) as u32,
        height: (by1 - by0).max(0) as u32,
    };

    // Intersect with the clip's rectangular envelope (rect clips are fully
    // handled here; path clips still leave `bounds` as a conservative box).
    let clip_has_mask = if let Some(cid) = clip {
        let c = &out.clips[cid as usize];
        bounds = intersect(bounds, c.bounds);
        c.has_mask
    } else {
        false
    };
    if let Some(stencil) = &stencil {
        bounds = intersect(bounds, stencil.bounds);
    }
    if bounds.width == 0 || bounds.height == 0 {
        #[cfg(feature = "profiling")]
        {
            out.lower_prof.cull_fill_clipped += 1;
            out.lower_prof.cull_fill_clipped_points += (out.points.len() - pt_start) as u64;
        }
        out.points.truncate(pt_start);
        out.subpaths.truncate(range_start as usize);
        return None;
    }

    let alpha = to_u8(op_alpha * color.a);
    let rgb = [to_u8(color.r), to_u8(color.g), to_u8(color.b)];
    let opaque = alpha == 255;
    let krule = match rule {
        crate::page_ir::FillRule::NonZero => FillRule::NonZero,
        crate::page_ir::FillRule::EvenOdd => FillRule::EvenOdd,
    };

    // Fast-path: a single axis/integer-aligned opaque rectangle under Normal
    // blend with no mask clip (a rect clip only shrinks `bounds`). A shading
    // fill is never the opaque-rect fast path (color varies per pixel).
    let class = if shading.is_none()
        && opaque
        && !clip_has_mask
        && !soft_active
        && matches!(blend, crate::page_ir::BlendMode::Normal)
        && range_end - range_start == 1
        && is_integer_rect(
            &out.points[pt_start..],
            bx0 as f32,
            by0 as f32,
            bx1 as f32,
            by1 as f32,
        ) {
        DrawClass::OpaqueRect
    } else {
        DrawClass::SolidPath
    };

    out.ops.push(PreparedOp::Draw(PreparedCommand {
        origin: crate::page_ir::PaintOrigin::default(),
        class,
        subpath_range: (range_start, range_end),
        rule: krule,
        rgb,
        premul: [rgb[0], rgb[1], rgb[2], 255],
        alpha,
        opaque,
        bounds,
        clip,
        clip_has_mask,
        blend,
        shading,
        stencil,
    }));
    Some(bounds)
}

/// A ceiling on tile instances per tiling fill — bounds adversarial patterns
/// with a tiny step over a huge fill (documented; a real clip-aware tiler is
/// the optimization). Beyond this the fill is left unpainted.
const MAX_TILES: usize = 1 << 14;

/// Lower a tiling-pattern fill: flatten the fill shape (device space), then
/// enumerate the lattice tiles whose cell overlaps the fill's device bounds.
#[allow(clippy::too_many_arguments)]
fn lower_tiled(
    out: &mut CpuPreparedPage,
    path: &PathData,
    ctm: Matrix,
    rule: crate::page_ir::FillRule,
    tiling: &TilingPattern,
    pattern_to_device: Matrix,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    color_policy: crate::render_api::RenderColorPolicy,
    stencil: Option<Box<crate::render_cpu::image::PreparedImage>>,
) -> Option<DeviceRect> {
    let range_start = out.subpaths.len() as u32;
    let pt_start = out.points.len();
    flatten_into(path, ctm, &mut out.points, &mut out.subpaths);
    finish_tiled_fill(
        out,
        range_start,
        pt_start,
        rule,
        tiling,
        pattern_to_device,
        op_alpha,
        clip,
        blend,
        color_policy,
        stencil,
    )
}

/// Finish a tiling fill whose device-space geometry has already been appended
/// to the shared point/subpath arena. Paths use this after flattening; text
/// uses it after appending glyph outlines, so both forms share identical
/// bounds, lattice enumeration, clipping, and execution.
#[allow(clippy::too_many_arguments)]
fn finish_tiled_fill(
    out: &mut CpuPreparedPage,
    range_start: u32,
    pt_start: usize,
    rule: crate::page_ir::FillRule,
    tiling: &TilingPattern,
    pattern_to_device: Matrix,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    color_policy: crate::render_api::RenderColorPolicy,
    stencil: Option<Box<crate::render_cpu::image::PreparedImage>>,
) -> Option<DeviceRect> {
    let range_end = out.subpaths.len() as u32;
    if range_end == range_start {
        return None;
    }
    let (bx0, by0, bx1, by1) = device_bounds(&out.points[pt_start..], out.size);
    let mut bounds = DeviceRect {
        x: bx0,
        y: by0,
        width: (bx1 - bx0).max(0) as u32,
        height: (by1 - by0).max(0) as u32,
    };
    let clip_has_mask = if let Some(cid) = clip {
        let c = &out.clips[cid as usize];
        bounds = intersect(bounds, c.bounds);
        c.has_mask
    } else {
        false
    };
    if bounds.width == 0 || bounds.height == 0 {
        out.points.truncate(pt_start);
        out.subpaths.truncate(range_start as usize);
        return None;
    }

    let x_step = tiling.x_step.abs() as f64;
    let y_step = tiling.y_step.abs() as f64;
    let tiles = enumerate_tiles(bounds, pattern_to_device, tiling, x_step, y_step);
    if tiles.is_empty() {
        out.points.truncate(pt_start);
        out.subpaths.truncate(range_start as usize);
        return None;
    }

    let krule = match rule {
        crate::page_ir::FillRule::NonZero => FillRule::NonZero,
        crate::page_ir::FillRule::EvenOdd => FillRule::EvenOdd,
    };
    out.ops.push(PreparedOp::TiledFill(Box::new(PreparedTiling {
        origin: crate::page_ir::PaintOrigin::default(),
        bounds,
        clip,
        clip_has_mask,
        fill_subpaths: (range_start, range_end),
        fill_rule: krule,
        alpha: to_u8(op_alpha),
        cell: tiling.cell.clone(),
        pattern_to_device,
        uncolored: tiling.uncolored,
        under: recolored_bytes(&tiling.under_color, color_policy),
        color_policy,
        tiles,
        blend,
        stencil,
    })));
    Some(bounds)
}

/// Lower a tiling-pattern stroke by expanding its device-space outline and
/// using that outline as the ordinary tiling fill shape. This keeps dashes,
/// anisotropic pens, bounds checks, clipping, alpha, blend, and color policy
/// aligned with solid and shading strokes.
#[allow(clippy::too_many_arguments)]
fn lower_tiled_stroke(
    out: &mut CpuPreparedPage,
    path: &PathData,
    ctm: Matrix,
    style: &StrokeStyle,
    tiling: &TilingPattern,
    pattern_to_device: Matrix,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    color_policy: crate::render_api::RenderColorPolicy,
) -> Option<DeviceRect> {
    let (range_start, pt_start, _) = append_stroke_outline(out, path, ctm, style)?;
    finish_tiled_fill(
        out,
        range_start,
        pt_start,
        crate::page_ir::FillRule::NonZero,
        tiling,
        pattern_to_device,
        op_alpha,
        clip,
        blend,
        color_policy,
        None,
    )
}

/// Enumerate the device transforms of every lattice tile whose cell bbox
/// overlaps `bounds`, capped at [`MAX_TILES`]. Returns empty when the step is
/// degenerate or the transform is singular.
fn enumerate_tiles(
    bounds: DeviceRect,
    pattern_to_device: Matrix,
    tiling: &TilingPattern,
    x_step: f64,
    y_step: f64,
) -> Vec<Matrix> {
    if x_step <= 1e-6 || y_step <= 1e-6 {
        return Vec::new();
    }
    if !pattern_to_device.is_stably_invertible() {
        return Vec::new();
    }
    let Some(inv) = pattern_to_device.invert() else {
        return Vec::new();
    };
    // Map the device bounds' corners back into pattern space.
    let (dx0, dy0) = (bounds.x as f64, bounds.y as f64);
    let (dx1, dy1) = (
        (bounds.x + bounds.width as i32) as f64,
        (bounds.y + bounds.height as i32) as f64,
    );
    let corners = [
        inv.apply(Point { x: dx0, y: dy0 }),
        inv.apply(Point { x: dx1, y: dy0 }),
        inv.apply(Point { x: dx1, y: dy1 }),
        inv.apply(Point { x: dx0, y: dy1 }),
    ];
    let (mut px0, mut py0, mut px1, mut py1) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for c in corners {
        px0 = px0.min(c.x);
        py0 = py0.min(c.y);
        px1 = px1.max(c.x);
        py1 = py1.max(c.y);
    }
    let [bbx0, bby0, bbx1, bby1] = [
        tiling.bbox[0] as f64,
        tiling.bbox[1] as f64,
        tiling.bbox[2] as f64,
        tiling.bbox[3] as f64,
    ];
    // Tile i overlaps in x when i*step + bbox spans [px0, px1].
    let i0 = ((px0 - bbx1) / x_step).floor() as i64;
    let i1 = ((px1 - bbx0) / x_step).ceil() as i64;
    let j0 = ((py0 - bby1) / y_step).floor() as i64;
    let j1 = ((py1 - bby0) / y_step).ceil() as i64;
    let (ni, nj) = ((i1 - i0 + 1).max(0) as u64, (j1 - j0 + 1).max(0) as u64);
    if ni.saturating_mul(nj) > MAX_TILES as u64 {
        return Vec::new();
    }
    let mut tiles = Vec::new();
    for j in j0..=j1 {
        for i in i0..=i1 {
            let t = Matrix::translate(i as f64 * x_step, j as f64 * y_step).then(pattern_to_device);
            tiles.push(t);
        }
    }
    tiles
}

/// Length of the transformed x basis vector (PDFium `CFX_Matrix::GetXUnit`).
///
/// The zero shortcuts are PDFium's and are kept: `hypot(a, 0)` and `|a|` can
/// differ in the last bit, and this feeds a width.
fn x_unit(m: Matrix) -> f64 {
    if m.b == 0.0 {
        m.a.abs()
    } else if m.a == 0.0 {
        m.b.abs()
    } else {
        m.a.hypot(m.b)
    }
}

/// Length of the transformed y basis vector (PDFium `CFX_Matrix::GetYUnit`).
fn y_unit(m: Matrix) -> f64 {
    if m.c == 0.0 {
        m.d.abs()
    } else if m.d == 0.0 {
        m.c.abs()
    } else {
        m.c.hypot(m.d)
    }
}

/// Split `ctm` into `(m1, m2)` such that `m1.then(m2) == ctm`, where `m1` is a
/// pure uniform scale (plus translation) and `m2` carries every anisotropic
/// and rotational part.
///
/// This is PDFium's `CFX_AggDriver::DrawPath` decomposition. `m1`'s scale is
/// `max(|a|, |b|)` — the first CTM column's dominant term — and `m2` is the
/// linear part divided through by it. Because `m1`'s linear part works out to
/// exactly `scale * I`, a circular pen expanded in m1-space is correct, and
/// applying `m2` afterwards produces the ellipse the CTM actually implies.
///
/// Returns `None` when the linear part is degenerate or not invertible, in
/// which case there is no meaningful pen to draw.
fn decompose_pen(ctm: Matrix) -> Option<(Matrix, Matrix)> {
    if !ctm.is_finite() {
        return None;
    }
    let s = ctm.a.abs().max(ctm.b.abs());
    if s == 0.0 || !s.is_finite() {
        return None;
    }
    let m2 = Matrix {
        a: ctm.a / s,
        b: ctm.b / s,
        c: ctm.c / s,
        d: ctm.d / s,
        e: 0.0,
        f: 0.0,
    };
    // Recovering m1 by composition rather than asserting `scale(s, s)` is
    // deliberate: it keeps `m1.then(m2) == ctm` exact, translation included.
    let m1 = ctm.then(m2.invert()?);
    Some((m1, m2))
}

struct StrokePen {
    m1: Matrix,
    m2: Matrix,
    hw: f32,
    miter: f32,
    dash: Vec<f32>,
    phase: f32,
    dashed: bool,
    #[cfg(feature = "profiling")]
    pen_axis: f32,
}

fn compute_stroke_pen(
    ctm: Matrix,
    style: &StrokeStyle,
    size: DeviceSize,
    sanity_extent: f32,
) -> Option<StrokePen> {
    let (m1, m2) = decompose_pen(ctm)?;
    let scale = m1.a as f32;
    let unit = 1.0 / ((x_unit(m2) + y_unit(m2)) / 2.0);
    let raw_dw = (style.width as f32 * scale).max(unit as f32);
    let pen_axis = x_unit(m2).max(y_unit(m2)) as f32;
    let device_extent = raw_dw * pen_axis;
    let max_output = sanity_extent.max(size.width.max(size.height).max(1) as f32);
    let dw = if device_extent.is_finite() && device_extent <= max_output {
        raw_dw
    } else {
        unit as f32
    };
    let dash: Vec<f32> = style
        .dash_pattern
        .iter()
        .map(|d| *d as f32 * scale)
        .collect();
    let phase = style.dash_phase as f32 * scale;
    let dashed = dash.iter().any(|d| *d > 0.0);
    Some(StrokePen {
        m1,
        m2,
        hw: dw * 0.5,
        miter: style.miter_limit as f32,
        dash,
        phase,
        dashed,
        #[cfg(feature = "profiling")]
        pen_axis,
    })
}

pub(crate) type StrokeOutlineRange = (u32, usize, (i32, i32, i32, i32));

fn finish_stroke_points(
    points: &mut Vec<[f32; 2]>,
    subpaths: &mut Vec<(usize, usize)>,
    range_start: u32,
    pt_start: usize,
    m2: Matrix,
    size: DeviceSize,
    sanity_extent: f32,
) -> Option<StrokeOutlineRange> {
    if subpaths.len() as u32 == range_start {
        return None;
    }
    if m2 != Matrix::IDENTITY {
        for p in &mut points[pt_start..] {
            let q = m2.apply(Point {
                x: p[0] as f64,
                y: p[1] as f64,
            });
            *p = [q.x as f32, q.y as f32];
        }
    }
    let Some(bounds) = device_bounds_sane(&points[pt_start..], size, sanity_extent) else {
        points.truncate(pt_start);
        subpaths.truncate(range_start as usize);
        return None;
    };
    Some((range_start, pt_start, bounds))
}

/// Geometry-only stroke expansion shared with [`crate::print_ir::coverage`].
/// Uses the exact pen decomposition, hairline/sanity clamps, dashing, and
/// `m2` anisotropy transform as [`append_stroke_outline`].
pub(crate) fn append_stroke_outline_into(
    points: &mut Vec<[f32; 2]>,
    subpaths: &mut Vec<(usize, usize)>,
    size: DeviceSize,
    sanity_extent: f32,
    path: &PathData,
    ctm: Matrix,
    style: &StrokeStyle,
) -> Option<StrokeOutlineRange> {
    let pen = compute_stroke_pen(ctm, style, size, sanity_extent)?;
    let range_start = subpaths.len() as u32;
    let pt_start = points.len();
    for (poly, closed) in flatten_polylines(path, pen.m1) {
        if pen.dashed {
            for piece in stroke::dash_polyline(&poly, closed, &pen.dash, pen.phase) {
                stroke::expand_stroke(
                    &piece, false, pen.hw, style.cap, style.join, pen.miter, points, subpaths,
                );
            }
        } else {
            stroke::expand_stroke(
                &poly, closed, pen.hw, style.cap, style.join, pen.miter, points, subpaths,
            );
        }
    }
    finish_stroke_points(
        points,
        subpaths,
        range_start,
        pt_start,
        pen.m2,
        size,
        sanity_extent,
    )
}

/// Expand a stroked path into device-space fill geometry in the shared arena.
/// Returns the appended ranges and raw device bounds, rolling the arena back
/// when the pen or outline is invalid. Solid, shading, and tiling strokes all
/// share this geometry path.
fn append_stroke_outline(
    out: &mut CpuPreparedPage,
    path: &PathData,
    ctm: Matrix,
    style: &StrokeStyle,
) -> Option<StrokeOutlineRange> {
    // A stroke pen is circular in *user* space, so under an anisotropic or
    // rotated CTM it lands as an ellipse on the device. Expanding the stroke
    // directly in device space can only ever produce a circular pen, so it
    // cannot represent that; picking one scalar scale to compensate is what
    // `sqrt(|det|)` used to do, and under `scale(10, 1)` it drew a uniform
    // 3.16-wide pen where 10-wide-by-1-tall was wanted.
    //
    // PDFium's answer (CFX_AggDriver::DrawPath) is to split the transform
    // rather than average it: `m1` takes a uniform scale, `m2` carries all the
    // anisotropy and rotation. Stroking happens in m1-space, where a circular
    // pen is *correct* by construction, and m2 then transforms the resulting
    // outline — turning the circle into exactly the right ellipse. Note m2 is
    // applied to the stroke's geometry, not to its width.
    // A degenerate linear part leaves no meaningful pen to draw.
    let pen = compute_stroke_pen(ctm, style, out.size, out.sanity_extent)?;
    let range_start = out.subpaths.len() as u32;
    let pt_start = out.points.len();
    #[cfg(feature = "profiling")]
    if !out.lower_prof.disabled {
        out.lower_prof.lap(LowerBucket::StrokeFinish);
        let (lines, curves, adaptive, _) = LowerProf::path_census(path, pen.m1);
        let prof = &mut out.lower_prof;
        prof.stroke_ops += 1;
        prof.stroke_lines += lines;
        prof.stroke_curves += curves;
        prof.stroke_curve_segments_adaptive += adaptive;
        if pen.dashed {
            prof.stroke_dashed_ops += 1;
        }
        match style.join {
            crate::page_ir::LineJoin::Round => prof.stroke_join_round += 1,
            crate::page_ir::LineJoin::Miter => prof.stroke_join_miter += 1,
            crate::page_ir::LineJoin::Bevel => prof.stroke_join_bevel += 1,
        }
        let device_hw = pen.hw * pen.pen_axis;
        let bin = if device_hw <= 0.5 {
            0
        } else if device_hw <= 1.6 {
            1
        } else if device_hw <= 6.5 {
            2
        } else {
            3
        };
        prof.stroke_hw_bins[bin] += 1;
        prof.lap(LowerBucket::Census);
    }
    let polylines = flatten_polylines(path, pen.m1);
    #[cfg(feature = "profiling")]
    if !out.lower_prof.disabled {
        out.lower_prof.lap(LowerBucket::StrokeFlatten);
        out.lower_prof.vertex_census(&polylines, pen.hw);
        out.lower_prof.lap(LowerBucket::Census);
    }
    for (poly, closed) in polylines {
        if pen.dashed {
            for piece in stroke::dash_polyline(&poly, closed, &pen.dash, pen.phase) {
                #[cfg(feature = "profiling")]
                {
                    out.lower_prof.stroke_dash_pieces += 1;
                }
                stroke::expand_stroke(
                    &piece,
                    false,
                    pen.hw,
                    style.cap,
                    style.join,
                    pen.miter,
                    &mut out.points,
                    &mut out.subpaths,
                );
            }
        } else {
            stroke::expand_stroke(
                &poly,
                closed,
                pen.hw,
                style.cap,
                style.join,
                pen.miter,
                &mut out.points,
                &mut out.subpaths,
            );
        }
    }
    #[cfg(feature = "profiling")]
    if !out.lower_prof.disabled {
        out.lower_prof.lap(LowerBucket::StrokeExpand);
        let appended = &out.subpaths[range_start as usize..];
        out.lower_prof.stroke_output_census(appended);
        out.lower_prof.lap(LowerBucket::Census);
    }
    let result = finish_stroke_points(
        &mut out.points,
        &mut out.subpaths,
        range_start,
        pt_start,
        pen.m2,
        out.size,
        out.sanity_extent,
    );
    #[cfg(feature = "profiling")]
    if result.is_none() && out.subpaths.len() as u32 == range_start {
        out.lower_prof.cull_stroke_insane += 1;
    }
    result
}

/// Expand a stroked path into fill geometry (advice §4E) and push one
/// non-zero fill command for the stroke.
#[allow(clippy::too_many_arguments)]
fn lower_stroke(
    out: &mut CpuPreparedPage,
    path: &PathData,
    ctm: Matrix,
    style: &StrokeStyle,
    color: crate::page_ir::Color,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    shading: Option<Box<PreparedShading>>,
) -> Option<DeviceRect> {
    let (range_start, pt_start, (bx0, by0, bx1, by1)) =
        append_stroke_outline(out, path, ctm, style)?;
    let range_end = out.subpaths.len() as u32;
    let mut bounds = DeviceRect {
        x: bx0,
        y: by0,
        width: (bx1 - bx0).max(0) as u32,
        height: (by1 - by0).max(0) as u32,
    };
    let clip_has_mask = if let Some(cid) = clip {
        let c = &out.clips[cid as usize];
        bounds = intersect(bounds, c.bounds);
        c.has_mask
    } else {
        false
    };
    if bounds.width == 0 || bounds.height == 0 {
        #[cfg(feature = "profiling")]
        {
            out.lower_prof.cull_stroke_clipped += 1;
            out.lower_prof.cull_stroke_clipped_points += (out.points.len() - pt_start) as u64;
        }
        out.points.truncate(pt_start);
        out.subpaths.truncate(range_start as usize);
        return None;
    }

    let alpha = to_u8(op_alpha * color.a);
    let rgb = [to_u8(color.r), to_u8(color.g), to_u8(color.b)];
    out.ops.push(PreparedOp::Draw(PreparedCommand {
        origin: crate::page_ir::PaintOrigin::default(),
        class: DrawClass::SolidPath,
        subpath_range: (range_start, range_end),
        rule: FillRule::NonZero, // stroke outline unions under non-zero
        rgb,
        premul: [rgb[0], rgb[1], rgb[2], 255],
        alpha,
        opaque: alpha == 255,
        bounds,
        clip,
        clip_has_mask,
        blend,
        shading,
        stencil: None,
    }));
    Some(bounds)
}

/// Lower a glyph run to **synthetic rectangle glyphs** (fonts.md Font Phase 1):
/// one box per glyph, sized from its advance, transformed text→device, filled
/// with the run's paint. This makes text placement visible and testable while
/// real outline rasterization (Skrifa / Type 1) is a later font phase. Spaces
/// (simple-font code 32) are skipped so gaps read as gaps.
#[allow(clippy::too_many_arguments)]
fn lower_glyph_boxes(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    ctm: Matrix,
    color: crate::page_ir::Color,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
) -> Option<DeviceRect> {
    if run.glyphs.is_empty() {
        return None;
    }
    let range_start = out.subpaths.len() as u32;
    let pt_start = out.points.len();
    append_glyph_boxes(out, run, ctm);
    finish_glyph_fill(out, range_start, pt_start, clip, color, op_alpha, blend)
}

#[allow(clippy::too_many_arguments)]
fn lower_glyph_boxes_split(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    ctm: Matrix,
    color: crate::page_ir::Color,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
) -> Option<DeviceRect> {
    let mut bounds = None;
    for glyphs in run.glyphs.chunks(8) {
        let batch = GlyphRun {
            glyphs: Arc::from(glyphs),
            ..run.clone()
        };
        bounds = union_rect(
            bounds,
            lower_glyph_boxes(out, &batch, ctm, color, op_alpha, clip, blend),
        );
    }
    bounds
}

/// Append a glyph run's fallback boxes (no outline program) into the shared
/// subpath arena. One quad per non-space glyph, sized from the pen advance —
/// the placeholder shape used both for painting and for text clipping when a
/// font carries no embedded outlines.
fn append_glyph_boxes(out: &mut CpuPreparedPage, run: &GlyphRun, ctm: Matrix) {
    // text space → user space (run.transform) → device (ctm).
    let m = run.transform.then(ctm);
    let fs = run.font_size;
    let pad = fs * 0.07;
    let asc = fs * 0.60;
    for (i, gph) in run.glyphs.iter().enumerate() {
        if gph.glyph == 32 {
            continue; // space (simple fonts): leave a gap
        }
        let adv = if i + 1 < run.glyphs.len() {
            run.glyphs[i + 1].x - gph.x
        } else {
            fs * 0.5
        };
        let box_w = (adv * 0.85).clamp(fs * 0.12, fs * 0.7);
        let (x0, y0) = (gph.x + pad, gph.y);
        let (x1, y1) = (x0 + box_w, gph.y + asc);
        let start = out.points.len();
        for p in [
            Point { x: x0, y: y0 },
            Point { x: x1, y: y0 },
            Point { x: x1, y: y1 },
            Point { x: x0, y: y1 },
        ] {
            let d = m.apply(p);
            out.points.push([d.x as f32, d.y as f32]);
        }
        out.subpaths.push((start, out.points.len()));
    }
}

/// Append one glyph run's outlines to the shared subpath arena for use as a
/// clip (no fill emitted). Real Skrifa outlines when the font program is
/// present, else the fallback boxes — the same geometry the painting path
/// would produce, so the clip matches what would be drawn. Unhinted on purpose:
/// a clip mask needs no grid-fitting, and staying unhinted keeps it
/// transform-agnostic and deterministic across render scales.
fn append_glyph_run_clip(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    program: Option<&FontProgram>,
    ctm: Matrix,
    synth: GlyphSynthesis,
) {
    if run.glyphs.is_empty() {
        return;
    }
    match program {
        Some(prog) => {
            let upem = prog.units_per_em().max(1) as f64;
            let scale = run.font_size / upem;
            let m = run.transform.then(ctm);
            let gids: Vec<u32> = run.glyphs.iter().map(|g| g.glyph).collect();
            let mut outlines = prog.outlines(&gids);
            // The clip uses the same synthesized geometry the paint would
            // (§9.4.3: the clip is the glyphs as drawn).
            synth.apply(&mut outlines, prog);
            for (gph, outline) in run.glyphs.iter().zip(&outlines) {
                if let Some(outline) = outline {
                    append_outline(out, outline, gph.x, gph.y, scale, m);
                }
            }
        }
        None => append_glyph_boxes(out, run, ctm),
    }
}

/// Push the text-clipping path of one text object: the union of `runs`' glyph
/// outlines intersected into the current clip (ISO 32000-1 §9.4.3), mirroring
/// PDFium's `ProcessClipPath` text branch (cpdf_renderstatus.cpp) which fills a
/// `CFX_Path` of the glyph outlines with `SetClip_PathFill`. An empty run set
/// (no glyph placed an outline) yields an empty clip — nothing passes — the
/// spec's empty-clip-path rule and PDFium's `AppendRect(-1,-1,0,0)` fallback.
#[allow(clippy::too_many_arguments)]
fn push_text_clip(
    out: &mut CpuPreparedPage,
    clip_stack: &mut Vec<u32>,
    share: &mut ClipShare,
    runs: &[crate::page_ir::GlyphRunId],
    page: &CompiledPage,
    ctm: Matrix,
    font_programs: &mut HashMap<u32, Option<FontProgram>>,
    shared: Option<&SharedFontProgramCache>,
) {
    let pt_start = out.points.len();
    let range_start = out.subpaths.len() as u32;
    for run_id in runs {
        let gr = &page.glyph_runs[run_id.index()];
        let program = resolve_font_program(font_programs, page, gr.font, shared);
        let synth = GlyphSynthesis::for_font(&page.fonts[gr.font.index()]);
        append_glyph_run_clip(out, gr, program.as_ref(), ctm, synth);
    }
    let range_end = out.subpaths.len() as u32;

    let parent = clip_stack.last().copied();
    let (kind, bounds) = if range_end == range_start {
        // No outlines placed: clip everything out.
        (
            ClipKind::Rect,
            DeviceRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
        )
    } else {
        let (bx0, by0, bx1, by1) = device_bounds(&out.points[pt_start..], out.size);
        let path_rect = DeviceRect {
            x: bx0,
            y: by0,
            width: (bx1 - bx0).max(0) as u32,
            height: (by1 - by0).max(0) as u32,
        };
        let bounds = match parent.map(|p| out.clips[p as usize].bounds) {
            Some(pb) => intersect(pb, path_rect),
            None => path_rect,
        };
        // Glyph outlines fill non-zero (matching the painting path and PDFium).
        (
            ClipKind::Path {
                subpath_range: (range_start, range_end),
                rule: FillRule::NonZero,
            },
            bounds,
        )
    };
    let has_mask = matches!(kind, ClipKind::Path { .. })
        || parent
            .map(|p| out.clips[p as usize].has_mask)
            .unwrap_or(false);

    let (kind, mask_source) = share.resolve(out, kind, bounds, parent);
    let cid = out.clips.len() as u32;
    out.clips.push(PreparedClip {
        parent,
        bounds,
        mask_bounds: intersect(bounds, row_window(out)),
        kind,
        has_mask,
        mask_source,
    });
    clip_stack.push(cid);
}

fn resolve_font_program(
    local: &mut HashMap<u32, Option<FontProgram>>,
    page: &CompiledPage,
    font: crate::page_ir::FontId,
    shared: Option<&SharedFontProgramCache>,
) -> Option<FontProgram> {
    if let Some(program) = local.get(&font.0) {
        return program.clone();
    }
    let resource = &page.fonts[font.index()];
    let program = resolve_program_bytes(resource, shared);
    local.insert(font.0, program.clone());
    program
}

/// How long a wrapped bare CFF parse must take for the program to be worth
/// retaining document-wide. Retention trades peak RSS for avoided reparses, so
/// it should pay only when the reparse it avoids is genuinely expensive. Small
/// subsetted CFF programs parse in microseconds and stay uncached, so a
/// document whose fonts are all cheap to parse (the Latin control) pays no
/// retention cost — the cache is self-financing. Native Type 1 is not timed;
/// see [`should_retain_font_program`].
const MIN_PARSE_TO_CACHE: std::time::Duration = std::time::Duration::from_micros(400);

/// Whether a freshly parsed program is retained document-wide.
///
/// A native Type 1 parse decrypts the whole program and then every
/// charstring, so reparsing it on each page always costs far more than the
/// content-hash lookup that replaces it: it is retained whatever the parse
/// took. Timing it stopped working once the parser lost its quadratic
/// encoding scan. Real Type 1 faces then parsed in 150–380 µs, under the gate
/// that was meant to keep them, and a 40-page document using six such faces
/// rendered 28% slower. Wrapped bare CFF still has to earn its place by
/// parse cost.
#[inline]
fn should_retain_font_program(program: &FontProgram, parse_cost: std::time::Duration) -> bool {
    program.is_type1() || (program.benefits_from_parse_cache() && parse_cost >= MIN_PARSE_TO_CACHE)
}

/// Parse embedded font program bytes, consulting `shared` first.
pub(crate) fn resolve_font_program_bytes(
    program_bytes: &Arc<[u8]>,
    face_index: u32,
    shared: Option<&SharedFontProgramCache>,
) -> Option<FontProgram> {
    if program_bytes.is_empty() {
        return None;
    }
    let Some(shared) = shared else {
        return FontProgram::parse_indexed(program_bytes.clone(), face_index);
    };
    let key = FontProgramKey::from_bytes(program_bytes, face_index);
    if let Some(program) = shared.get(&key) {
        return Some(program);
    }
    let start = std::time::Instant::now();
    let program = FontProgram::parse_indexed(program_bytes.clone(), face_index);
    let parse_cost = start.elapsed();
    if let Some(prog) = &program
        && should_retain_font_program(prog, parse_cost)
    {
        shared.insert(key, prog.clone(), prog.retained_bytes());
    }
    program
}

/// Parse `resource`'s embedded program, consulting the document-scoped cache
/// first. A parse is retained only per [`should_retain_font_program`]: native
/// Type 1 always, wrapped bare CFF when it took [`MIN_PARSE_TO_CACHE`];
/// anything else is parsed for each page and never written to the cache.
fn resolve_program_bytes(
    resource: &crate::page_ir::FontResource,
    shared: Option<&SharedFontProgramCache>,
) -> Option<FontProgram> {
    resolve_font_program_bytes(&resource.program, resource.face_index, shared)
}

/// Largest ppem (glyph em size in device pixels) served from the coverage
/// cache. Above this, the escape hatch (PDFium's `|a|+|b| > 50` analog) sends
/// the run to the exact outline fill so oversized display glyphs neither hold
/// large bitmaps in the LRU nor lose crispness. A 200 px em bounds a single
/// cached bitmap to a few tens of KiB.
const MAX_CACHED_PPEM: f64 = 200.0;

/// Hard guard on a single cached glyph bitmap's cell count (defense in depth
/// beside the ppem cap): a glyph whose device bbox somehow exceeds this is not
/// cached and its run falls back. 1 Mi cells = 1 MiB of coverage.
const MAX_GLYPH_CELLS: usize = 1 << 20;

/// Sub-pixel phases per axis for the glyph origin. `1` snaps to whole pixels
/// (maximal reuse, PDFium's grayscale behavior); higher values keep the origin
/// near its exact sub-pixel position — preserving the anti-aliasing the exact
/// outline fill produces — at the cost of a few more distinct cached bitmaps per
/// glyph. Measured default: 4×4 holds text severity at the exact-position
/// baseline while keeping ~99% hit rates. Tunable via
/// `PDF_RENDERER_GLYPH_SUBPIXEL="NX,NY"` for A/B isolation.
fn glyph_subpixel_steps() -> (i32, i32) {
    use std::sync::OnceLock;
    static STEPS: OnceLock<(i32, i32)> = OnceLock::new();
    *STEPS.get_or_init(|| match std::env::var("PDF_RENDERER_GLYPH_SUBPIXEL") {
        Ok(v) => {
            let mut it = v.split(',').map(|s| s.trim().parse::<i32>().ok());
            let nx = it.next().flatten().unwrap_or(4).clamp(1, 64);
            let ny = it.next().flatten().unwrap_or(nx).clamp(1, 64);
            (nx, ny)
        }
        Err(_) => (4, 4),
    })
}

/// Split a device-space origin coordinate into an integer pixel base and a
/// sub-pixel phase bucket in `0..n`. `n == 1` reduces to rounding to the nearest
/// pixel (the phase is always 0).
#[inline]
fn quantize_origin(v: f64, n: i32) -> (i32, i16) {
    let base = v.floor();
    let frac = v - base;
    let mut bucket = (frac * n as f64).round() as i32;
    let mut base = base as i32;
    if bucket >= n {
        bucket -= n;
        base += 1;
    }
    (base, bucket as i16)
}

/// Try to lower a pure-fill glyph run through the shared coverage cache
/// (PDFium mechanism #1). Returns:
///
/// - `None` — the run is **ineligible** (rotated/skewed, oversized, or hinting
///   was intended but unavailable). The caller falls back to the exact outline
///   fill, whose output is unchanged from before this phase.
/// - `Some(bounds)` — the run was emitted as a [`PreparedOp::GlyphRun`]; every
///   glyph is a cache hit or was rendered once and inserted. `bounds` is the
///   device-space extent (or `None` when nothing survives culling).
///
/// Correctness: only render mode 0 (pure fill) reaches here (the caller gates
/// on it), so the pre-existing wrong-fill of stroke/clip modes 1/2/4/5/6 is
/// **never baked into the cache** — those keep the exact outline path. The
/// glyph origin is snapped to whole device pixels (PDFium `FXSYS_roundf`), which
/// is what lets every occurrence share one bitmap; the IR carries each glyph's
/// absolute pen position, so independent rounding introduces no cumulative
/// spacing drift (no `AdjustGlyphSpace` pass needed).
#[allow(clippy::too_many_arguments)]
fn try_cached_glyph_run(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    prog: &FontProgram,
    ctm: Matrix,
    color: crate::page_ir::Color,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    cache: &SharedGlyphCache,
    font_id: FontProgramKey,
    raster: &mut crate::render_cpu::raster::RasterKernel,
) -> Option<Option<DeviceRect>> {
    if run.glyphs.is_empty() {
        return Some(None);
    }
    const EPS: f64 = 1e-6;
    let upem = prog.units_per_em().max(1) as f64;
    let scale = run.font_size / upem;
    let m = run.transform.then(ctm);

    // Escape hatch: cache only axis-aligned, modestly sized glyphs.
    let axis_aligned = m.b.abs() < EPS && m.c.abs() < EPS;
    if !axis_aligned {
        return None;
    }
    let ppem = run.font_size * m.d.abs();
    if !ppem.is_finite() || ppem <= 0.0 || ppem > MAX_CACHED_PPEM {
        return None;
    }

    // Effective device-space linear map applied to the design-unit outline
    // (`(font_size/upem)·CTM_linear`); axis-aligned, so only `la` and `ld` reach
    // the rasteriser, and the key carries exactly those values.
    let (la, ld) = (m.a * scale, m.d * scale);

    // Run-level hinting decision, fixed *without* building the (expensive)
    // hinting instance so it is deterministic and matches the key. Type 1 is
    // never hinted. Mirrors `try_hinted_glyphs`.
    let uniform = (m.a.abs() - m.d.abs()).abs() < 1e-4 * m.a.abs().max(1.0);
    let hinted = uniform && !prog.is_type1() && out.hinting.should_hint(ppem as f32, axis_aligned);
    let flip_x = m.a.signum();
    let flip_y = m.d.signum();

    let n = run.glyphs.len();
    let (nx, ny) = glyph_subpixel_steps();
    // Per glyph: integer device-pixel origin base plus a sub-pixel phase bucket.
    // The bucket enters the key (so occurrences at the same phase share a
    // bitmap) and the rasterization (so the bitmap carries that phase's exact
    // anti-aliasing); the base is where the bitmap is blitted.
    let placed: Vec<(i32, i32, i16, i16)> = run
        .glyphs
        .iter()
        .map(|g| {
            let o = m.apply(Point { x: g.x, y: g.y });
            let (ox, sx) = quantize_origin(o.x, nx);
            let (oy, sy) = quantize_origin(o.y, ny);
            (ox, oy, sx, sy)
        })
        .collect();

    // Probe the cache for every glyph; misses are extracted in one batch.
    let mut slots: Vec<Option<GlyphPlacement>> = vec![None; n];
    let mut miss_keys: Vec<(usize, GlyphCacheKey)> = Vec::new();
    let mut hits = 0u64;
    for (gi, gph) in run.glyphs.iter().enumerate() {
        let (ox, oy, sx, sy) = placed[gi];
        let key = GlyphCacheKey {
            font: font_id,
            glyph: gph.glyph,
            la_bits: la.to_bits(),
            ld_bits: ld.to_bits(),
            ppem_bits: if hinted { (ppem as f32).to_bits() } else { 0 },
            sx,
            sy,
            hinted,
        };
        match cache.get(&key) {
            Some(bitmap) => {
                hits += 1;
                slots[gi] = place_glyph(bitmap, (ox, oy));
            }
            None => miss_keys.push((gi, key)),
        }
    }

    // Batch-extract only the misses: one `FontRef`/`HintingInstance` for the
    // whole run, never one per glyph.
    if !miss_keys.is_empty() {
        let miss_gids: Vec<u32> = miss_keys
            .iter()
            .map(|&(gi, _)| run.glyphs[gi].glyph)
            .collect();
        let extracted: Vec<Option<crate::font::Outline>> = if hinted {
            // Hinting intended but unbuildable for this font/size → the whole
            // run falls back (deterministic: it fails identically every page, so
            // no glyph was ever cached under `hinted = true`).
            match prog.outlines_hinted(&miss_gids, ppem as f32) {
                Some(v) => v,
                None => return None,
            }
        } else {
            prog.outlines(&miss_gids)
        };

        for (&(gi, key), outline) in miss_keys.iter().zip(&extracted) {
            let (ox, oy, sx, sy) = placed[gi];
            // Sub-pixel origin phase baked into the rasterization frame.
            let fox = sx as f64 / nx as f64;
            let foy = sy as f64 / ny as f64;
            let bitmap = match outline {
                Some(outline) if hinted => rasterize_glyph_bitmap(
                    outline,
                    |p| {
                        [
                            (flip_x * p[0] as f64 + fox) as f32,
                            (flip_y * p[1] as f64 + foy) as f32,
                        ]
                    },
                    raster,
                ),
                Some(outline) => rasterize_glyph_bitmap(
                    outline,
                    |p| {
                        [
                            (la * p[0] as f64 + fox) as f32,
                            (ld * p[1] as f64 + foy) as f32,
                        ]
                    },
                    raster,
                ),
                None => empty_glyph_bitmap(),
            };
            cache.insert(key, bitmap.clone());
            slots[gi] = place_glyph(bitmap, (ox, oy));
        }
    }

    #[cfg(feature = "profiling")]
    {
        let mut profile = out.profile.borrow_mut();
        profile.increment("lower.glyph.count", n as u64);
        profile.increment("lower.glyph.cache_hits", hits);
        profile.increment("lower.glyph.cache_misses", miss_keys.len() as u64);
        profile.increment("lower.glyph.cached_runs", 1);
    }
    #[cfg(not(feature = "profiling"))]
    let _ = hits;

    let placements: Vec<GlyphPlacement> = slots.into_iter().flatten().collect();
    if placements.is_empty() {
        return Some(None);
    }

    // Device bounds: union of placement rects, clamped to output and clip.
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for p in &placements {
        x0 = x0.min(p.dx);
        y0 = y0.min(p.dy);
        x1 = x1.max(p.dx + p.bitmap.width as i32);
        y1 = y1.max(p.dy + p.bitmap.height as i32);
    }
    x0 = x0.max(0);
    y0 = y0.max(0);
    x1 = x1.min(out.size.width as i32);
    y1 = y1.min(out.size.height as i32);
    if x1 <= x0 || y1 <= y0 {
        return Some(None);
    }
    let mut bounds = DeviceRect {
        x: x0,
        y: y0,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    };
    let clip_has_mask = if let Some(cid) = clip {
        let c = &out.clips[cid as usize];
        bounds = intersect(bounds, c.bounds);
        c.has_mask
    } else {
        false
    };
    if bounds.width == 0 || bounds.height == 0 {
        return Some(None);
    }

    let alpha = to_u8(op_alpha * color.a);
    let rgb = [to_u8(color.r), to_u8(color.g), to_u8(color.b)];
    out.ops
        .push(PreparedOp::GlyphRun(Box::new(PreparedGlyphRun {
            origin: crate::page_ir::PaintOrigin::default(),
            placements,
            rgb,
            alpha,
            opaque: alpha == 255,
            bounds,
            clip,
            clip_has_mask,
            blend,
            // A shading-pattern text fill attaches its shading post-hoc (the
            // three glyph lowerings all share this emitter).
            shading: None,
        })));
    Some(Some(bounds))
}

/// Build a placement for a cached bitmap at a snapped origin, or `None` for an
/// empty (zero-area) glyph — a space or a glyph with no outline, which is cached
/// as an empty bitmap so it never re-extracts but paints nothing.
fn place_glyph(bitmap: Arc<GlyphBitmap>, origin: (i32, i32)) -> Option<GlyphPlacement> {
    if bitmap.width == 0 || bitmap.height == 0 {
        return None;
    }
    let (ox, oy) = origin;
    Some(GlyphPlacement {
        dx: ox + bitmap.left,
        dy: oy + bitmap.top,
        bitmap,
    })
}

fn empty_glyph_bitmap() -> Arc<GlyphBitmap> {
    Arc::new(GlyphBitmap {
        left: 0,
        top: 0,
        width: 0,
        height: 0,
        cov: Box::from([] as [u8; 0]),
    })
}

/// Render one glyph's outline into a bbox-tight coverage bitmap at a canonical
/// integer origin. `map` sends an outline point to its device-space offset from
/// the glyph origin (design-unit·linear for the unhinted path, pixel·flip for
/// the hinted path). The bitmap's `(left, top)` is the floor of that offset
/// box's corner, so blitting at `origin + (left, top)` places it exactly.
fn rasterize_glyph_bitmap(
    outline: &crate::font::Outline,
    map: impl Fn([f32; 2]) -> [f32; 2],
    raster: &mut crate::render_cpu::raster::RasterKernel,
) -> Arc<GlyphBitmap> {
    let mut points: Vec<[f32; 2]> = Vec::new();
    let mut subpaths: Vec<(usize, usize)> = Vec::new();
    flatten_outline_into(outline, map, &mut points, &mut subpaths);
    if points.is_empty() || subpaths.is_empty() {
        return empty_glyph_bitmap();
    }

    let (mut minx, mut miny, mut maxx, mut maxy) = (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for p in &points {
        minx = minx.min(p[0]);
        miny = miny.min(p[1]);
        maxx = maxx.max(p[0]);
        maxy = maxy.max(p[1]);
    }
    if !minx.is_finite() || !miny.is_finite() || !maxx.is_finite() || !maxy.is_finite() {
        return empty_glyph_bitmap();
    }
    let left = minx.floor() as i32;
    let top = miny.floor() as i32;
    let width = ((maxx.ceil() as i32) - left).max(1) as usize;
    let height = ((maxy.ceil() as i32) - top).max(1) as usize;
    if width.saturating_mul(height) > MAX_GLYPH_CELLS {
        return empty_glyph_bitmap();
    }

    // Shift into the local bitmap frame (all points ≥ 0).
    for p in &mut points {
        p[0] -= left as f32;
        p[1] -= top as f32;
    }

    let mut cov = vec![0u8; width * height];
    raster.fill(
        &points,
        &subpaths,
        width,
        height,
        FillRule::NonZero,
        |y, x0, x1, row: &mut [u8]| {
            let base = y * width;
            cov[base + x0..=base + x1].copy_from_slice(&row[x0..=x1]);
        },
    );

    Arc::new(GlyphBitmap {
        left,
        top,
        width: width as u32,
        height: height as u32,
        cov: cov.into_boxed_slice(),
    })
}

/// Flatten `outline` into local `points`/`subpaths`, mapping each point through
/// `dev`. Curve subdivision matches [`emit_outline_points`] (the same
/// [`OutlineFlatness`] policy over the same device-space control points), so
/// a cached glyph's coverage is identical to the outline path's at the same
/// transform up to the origin snap.
fn flatten_outline_into(
    outline: &crate::font::Outline,
    dev: impl Fn([f32; 2]) -> [f32; 2],
    points: &mut Vec<[f32; 2]>,
    subpaths: &mut Vec<(usize, usize)>,
) {
    let flatness = outline_flatness();
    let mut pt = 0usize;
    let mut start = points.len();
    let mut cur = [0f32; 2];
    for verb in &outline.verbs {
        match verb {
            crate::font::OutlineVerb::MoveTo => {
                if points.len() > start {
                    subpaths.push((start, points.len()));
                }
                start = points.len();
                cur = dev(outline.points[pt]);
                points.push(cur);
                pt += 1;
            }
            crate::font::OutlineVerb::LineTo => {
                cur = dev(outline.points[pt]);
                points.push(cur);
                pt += 1;
            }
            crate::font::OutlineVerb::QuadTo => {
                let c = dev(outline.points[pt]);
                let e = dev(outline.points[pt + 1]);
                pt += 2;
                flatten_quad(points, cur, c, e, flatness);
                cur = e;
            }
            crate::font::OutlineVerb::CurveTo => {
                let c1 = dev(outline.points[pt]);
                let c2 = dev(outline.points[pt + 1]);
                let e = dev(outline.points[pt + 2]);
                pt += 3;
                flatten_cubic(points, cur, c1, c2, e, flatness);
                cur = e;
            }
            crate::font::OutlineVerb::Close => {
                if points.len() > start {
                    subpaths.push((start, points.len()));
                }
                start = points.len();
            }
        }
    }
    if points.len() > start {
        subpaths.push((start, points.len()));
    }
}

/// Synthetic style application (fonts.md Phase 3): a substituted face
/// missing the requested cut gets the 12° oblique shear and/or the
/// PDFium-level outline embolden, applied to the freshly-extracted outlines
/// in font units — exactly where PDFium's FreeType glyph-load applies
/// `FT_Outline_Embolden` / the italic matrix (`cfx_face.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct GlyphSynthesis {
    /// Oblique shear tangent (glyph space).
    shear: f32,
    /// Embolden strength as an em fraction.
    embolden_em: f32,
}

impl GlyphSynthesis {
    pub(crate) fn new(shear: f32, embolden_em: f32) -> Self {
        Self { shear, embolden_em }
    }

    fn for_font(res: &crate::page_ir::FontResource) -> Self {
        Self {
            shear: res.synthetic_shear,
            embolden_em: res.synthetic_embolden_em,
        }
    }
    fn is_active(&self) -> bool {
        self.shear != 0.0 || self.embolden_em > 0.0
    }
    /// Apply to extracted outlines (font units).
    pub(crate) fn apply(&self, outlines: &mut [Option<crate::font::Outline>], prog: &FontProgram) {
        if !self.is_active() {
            return;
        }
        let strength = self.embolden_em * prog.units_per_em().max(1) as f32;
        for outline in outlines.iter_mut().flatten() {
            if strength > 0.0 {
                outline.embolden(strength);
            }
            outline.oblique(self.shear);
        }
    }
}

/// Flatten unhinted glyph outlines (or fallback placement boxes) directly into
/// a caller's `(points, subpaths)` arena. Shared with [`crate::print_ir::coverage`].
pub(crate) fn append_glyph_outlines_into(
    points: &mut Vec<[f32; 2]>,
    subpaths: &mut Vec<(usize, usize)>,
    run: &GlyphRun,
    program: Option<&FontProgram>,
    ctm: Matrix,
    synth: GlyphSynthesis,
) {
    if run.glyphs.is_empty() {
        return;
    }
    let m = run.transform.then(ctm);
    let Some(prog) = program else {
        let fs = run.font_size;
        let pad = fs * 0.07;
        let asc = fs * 0.60;
        for (i, gph) in run.glyphs.iter().enumerate() {
            if gph.glyph == 32 {
                continue;
            }
            let adv = if i + 1 < run.glyphs.len() {
                run.glyphs[i + 1].x - gph.x
            } else {
                fs * 0.5
            };
            let box_w = (adv * 0.85).clamp(fs * 0.12, fs * 0.7);
            let (x0, y0) = (gph.x + pad, gph.y);
            let (x1, y1) = (x0 + box_w, gph.y + asc);
            let start = points.len();
            for p in [
                Point { x: x0, y: y0 },
                Point { x: x1, y: y0 },
                Point { x: x1, y: y1 },
                Point { x: x0, y: y1 },
            ] {
                let d = m.apply(p);
                points.push([d.x as f32, d.y as f32]);
            }
            subpaths.push((start, points.len()));
        }
        return;
    };
    let upem = prog.units_per_em().max(1) as f64;
    let scale = run.font_size / upem;
    let gids: Vec<u32> = run.glyphs.iter().map(|g| g.glyph).collect();
    let mut outlines = prog.outlines(&gids);
    synth.apply(&mut outlines, prog);
    for (gph, outline) in run.glyphs.iter().zip(&outlines) {
        let Some(outline) = outline else {
            continue;
        };
        let (gx, gy) = (gph.x, gph.y);
        flatten_outline_into(
            outline,
            |o| {
                let d = m.apply(Point {
                    x: gx + o[0] as f64 * scale,
                    y: gy + o[1] as f64 * scale,
                });
                [d.x as f32, d.y as f32]
            },
            points,
            subpaths,
        );
    }
}

/// Build the user-space polyline [`PathData`] for stroking a glyph run.
pub(crate) fn build_glyph_stroke_path(
    run: &GlyphRun,
    prog: &FontProgram,
    synth: GlyphSynthesis,
) -> Option<PathData> {
    if run.glyphs.is_empty() {
        return None;
    }
    let upem = prog.units_per_em().max(1) as f64;
    let scale = run.font_size / upem;
    let gids: Vec<u32> = run.glyphs.iter().map(|g| g.glyph).collect();
    let mut outlines = prog.outlines(&gids);
    synth.apply(&mut outlines, prog);
    let mut verbs: Vec<crate::page_ir::PathVerb> = Vec::new();
    let mut points: Vec<Point> = Vec::new();
    for (gph, outline) in run.glyphs.iter().zip(&outlines) {
        if let Some(outline) = outline {
            append_glyph_stroke_path(
                &mut verbs,
                &mut points,
                outline,
                gph.x,
                gph.y,
                scale,
                run.transform,
            );
        }
    }
    if verbs.is_empty() {
        return None;
    }
    Some(PathData {
        verbs: verbs.into(),
        points: points.into(),
    })
}

/// Lower a glyph run to **real outlines** (fonts.md Font Phase 2): each glyph's
/// Skrifa outline (font units) is scaled by `font_size/units_per_em`, placed at
/// its pen position, transformed text→device, flattened, and filled non-zero
/// with the run's paint. Empty glyphs (spaces, missing) contribute nothing.
#[allow(clippy::too_many_arguments)]
fn lower_glyph_outlines(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    prog: &FontProgram,
    ctm: Matrix,
    color: crate::page_ir::Color,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    synth: GlyphSynthesis,
) -> Option<DeviceRect> {
    if run.glyphs.is_empty() {
        return None;
    }
    let range_start = out.subpaths.len() as u32;
    let pt_start = out.points.len();
    append_glyph_outlines(out, run, prog, ctm, synth);
    finish_glyph_fill(out, range_start, pt_start, clip, color, op_alpha, blend)
}

#[allow(clippy::too_many_arguments)]
fn lower_glyph_outlines_split(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    prog: &FontProgram,
    ctm: Matrix,
    color: crate::page_ir::Color,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    synth: GlyphSynthesis,
) -> Option<DeviceRect> {
    let mut bounds = None;
    for glyphs in run.glyphs.chunks(8) {
        let batch = GlyphRun {
            glyphs: Arc::from(glyphs),
            ..run.clone()
        };
        bounds = union_rect(
            bounds,
            lower_glyph_outlines(out, &batch, prog, ctm, color, op_alpha, clip, blend, synth),
        );
    }
    bounds
}

/// Lower a text fill whose paint is a tiling pattern. Glyph geometry is
/// appended directly to the ordinary tiler's device-space fill arena; unlike
/// solid text it cannot use the coverage-bitmap glyph cache because the color
/// varies at every destination pixel.
#[allow(clippy::too_many_arguments)]
fn lower_tiled_glyph_run(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    program: Option<&FontProgram>,
    ctm: Matrix,
    synth: GlyphSynthesis,
    tiling: &TilingPattern,
    pattern_to_device: Matrix,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    color_policy: crate::render_api::RenderColorPolicy,
) -> Option<DeviceRect> {
    if run.glyphs.is_empty() {
        return None;
    }
    let range_start = out.subpaths.len() as u32;
    let pt_start = out.points.len();
    match program {
        Some(prog) => append_glyph_outlines(out, run, prog, ctm, synth),
        None => append_glyph_boxes(out, run, ctm),
    }
    finish_tiled_fill(
        out,
        range_start,
        pt_start,
        crate::page_ir::FillRule::NonZero,
        tiling,
        pattern_to_device,
        op_alpha,
        clip,
        blend,
        color_policy,
        None,
    )
}

/// Append real glyph outlines to the shared device-space geometry arena
/// without emitting a paint operation. Solid and shading fills finish this as
/// a normal glyph draw; tiling fills finish it as a pattern-shaped path.
fn append_glyph_outlines(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    prog: &FontProgram,
    ctm: Matrix,
    synth: GlyphSynthesis,
) {
    let upem = prog.units_per_em().max(1) as f64;
    let scale = run.font_size / upem;
    let m = run.transform.then(ctm);
    let gids: Vec<u32> = run.glyphs.iter().map(|g| g.glyph).collect();

    // Synthesis forces the exact unhinted path: hinted outlines are already
    // grid-fit pixels, the wrong space to shear or embolden (PDFium loads
    // NO_HINTING when it synthesizes).
    let hinted = if synth.is_active() {
        None
    } else {
        try_hinted_glyphs(out, run, prog, m, &gids)
    };
    if let Some(hinted) = hinted {
        for (gph, outline) in run.glyphs.iter().zip(&hinted.outlines) {
            if let Some(outline) = outline {
                append_hinted_outline(out, outline, gph.x, gph.y, m, hinted.flip_x, hinted.flip_y);
            }
        }
    } else {
        #[cfg(feature = "profiling")]
        let outline_start = std::time::Instant::now();
        let mut outlines = prog.outlines(&gids);
        synth.apply(&mut outlines, prog);
        #[cfg(feature = "profiling")]
        {
            out.profile
                .borrow_mut()
                .add_duration("lower.glyph.outline_extract", outline_start.elapsed());
            out.profile
                .borrow_mut()
                .increment("lower.glyph.count", gids.len() as u64);
        }
        #[cfg(feature = "profiling")]
        let emit_start = std::time::Instant::now();
        for (gph, outline) in run.glyphs.iter().zip(&outlines) {
            if let Some(outline) = outline {
                append_outline(out, outline, gph.x, gph.y, scale, m);
            }
        }
        #[cfg(feature = "profiling")]
        out.profile
            .borrow_mut()
            .add_duration("lower.glyph.emit", emit_start.elapsed());
    }
}

/// Stroke a text run's glyph outlines (render modes Tr 1/2/5/6, §9.3.1).
///
/// The outlines are built as one user-space [`PathData`] — design units scaled
/// by `font_size/upem`, placed at each glyph origin, and mapped through the
/// text matrix (`run.transform`) but **not** the CTM — then handed to the
/// ordinary path stroker. `lower_stroke` applies the CTM and the current line
/// width, so the pen is scaled by the CTM alone (user-space width), while the
/// glyph geometry carries the text matrix, exactly as the spec prescribes.
#[allow(clippy::too_many_arguments)]
fn lower_glyph_stroke(
    out: &mut CpuPreparedPage,
    run: &GlyphRun,
    prog: &FontProgram,
    ctm: Matrix,
    style: &StrokeStyle,
    color: crate::page_ir::Color,
    op_alpha: f32,
    clip: Option<u32>,
    blend: crate::page_ir::BlendMode,
    synth: GlyphSynthesis,
    shading: Option<Box<PreparedShading>>,
) -> Option<DeviceRect> {
    if run.glyphs.is_empty() {
        return None;
    }
    let upem = prog.units_per_em().max(1) as f64;
    let scale = run.font_size / upem;
    let gids: Vec<u32> = run.glyphs.iter().map(|g| g.glyph).collect();
    let mut outlines = prog.outlines(&gids);
    synth.apply(&mut outlines, prog);

    let mut verbs: Vec<crate::page_ir::PathVerb> = Vec::new();
    let mut points: Vec<Point> = Vec::new();
    for (gph, outline) in run.glyphs.iter().zip(&outlines) {
        if let Some(outline) = outline {
            append_glyph_stroke_path(
                &mut verbs,
                &mut points,
                outline,
                gph.x,
                gph.y,
                scale,
                run.transform,
            );
        }
    }
    if verbs.is_empty() {
        return None;
    }
    let path = PathData {
        verbs: verbs.into(),
        points: points.into(),
    };
    lower_stroke(
        out, &path, ctm, style, color, op_alpha, clip, blend, shading,
    )
}

/// Append one glyph's outline to a user-space polyline [`PathData`] (MoveTo /
/// LineTo / Close), flattening quadratics and cubics to segments. Points are
/// mapped design-units → text space (`origin + scaled point`) → user space via
/// the text matrix `tm`; the CTM is applied later by the stroker.
fn append_glyph_stroke_path(
    verbs: &mut Vec<crate::page_ir::PathVerb>,
    points: &mut Vec<Point>,
    outline: &crate::font::Outline,
    gx: f64,
    gy: f64,
    scale: f64,
    tm: Matrix,
) {
    use crate::page_ir::PathVerb;
    let map = |o: [f32; 2]| -> Point {
        tm.apply(Point {
            x: gx + o[0] as f64 * scale,
            y: gy + o[1] as f64 * scale,
        })
    };
    let flatness = outline_flatness();
    let mut pt = 0usize;
    let mut cur = Point::default();
    for verb in &outline.verbs {
        match verb {
            crate::font::OutlineVerb::MoveTo => {
                cur = map(outline.points[pt]);
                pt += 1;
                verbs.push(PathVerb::MoveTo);
                points.push(cur);
            }
            crate::font::OutlineVerb::LineTo => {
                cur = map(outline.points[pt]);
                pt += 1;
                verbs.push(PathVerb::LineTo);
                points.push(cur);
            }
            crate::font::OutlineVerb::QuadTo => {
                let c = map(outline.points[pt]);
                let e = map(outline.points[pt + 1]);
                pt += 2;
                let n = curve_segments(
                    flatness,
                    quad_deviation([cur.x, cur.y], [c.x, c.y], [e.x, e.y]),
                    0.25,
                );
                for i in 1..=n {
                    let t = i as f64 / n as f64;
                    let u = 1.0 - t;
                    verbs.push(PathVerb::LineTo);
                    points.push(Point {
                        x: u * u * cur.x + 2.0 * u * t * c.x + t * t * e.x,
                        y: u * u * cur.y + 2.0 * u * t * c.y + t * t * e.y,
                    });
                }
                cur = e;
            }
            crate::font::OutlineVerb::CurveTo => {
                let c1 = map(outline.points[pt]);
                let c2 = map(outline.points[pt + 1]);
                let e = map(outline.points[pt + 2]);
                pt += 3;
                let n = curve_segments(
                    flatness,
                    cubic_deviation([cur.x, cur.y], [c1.x, c1.y], [c2.x, c2.y], [e.x, e.y]),
                    0.75,
                );
                for i in 1..=n {
                    let t = i as f64 / n as f64;
                    let u = 1.0 - t;
                    let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
                    verbs.push(PathVerb::LineTo);
                    points.push(Point {
                        x: w0 * cur.x + w1 * c1.x + w2 * c2.x + w3 * e.x,
                        y: w0 * cur.y + w1 * c1.y + w2 * c2.y + w3 * e.y,
                    });
                }
                cur = e;
            }
            crate::font::OutlineVerb::Close => verbs.push(PathVerb::Close),
        }
    }
}

/// A run's grid-fitted outlines plus the axis signs needed to place them.
struct HintedGlyphs {
    outlines: Vec<Option<crate::font::Outline>>,
    flip_x: f64,
    flip_y: f64,
}

/// Grid-fit a run's glyphs, if the policy and this transform allow it.
///
/// Hinting is only meaningful when the glyph lands square on the pixel grid
/// at a known pixels-per-em, so it requires an axis-aligned, uniformly
/// scaled transform. Anything else (rotation, skew, anisotropic scale) falls
/// through to the exact unhinted outline — fonts.md §4 makes the same call
/// for glyph caching.
fn try_hinted_glyphs(
    out: &CpuPreparedPage,
    run: &GlyphRun,
    prog: &FontProgram,
    m: Matrix,
    gids: &[u32],
) -> Option<HintedGlyphs> {
    const EPS: f64 = 1e-6;
    let axis_aligned = m.b.abs() < EPS && m.c.abs() < EPS;
    // Skrifa's hinting size is a single scalar ppem, so a non-uniform scale
    // has no one grid to fit.
    let uniform = (m.a.abs() - m.d.abs()).abs() < 1e-4 * m.a.abs().max(1.0);
    let ppem = (run.font_size * m.d.abs()) as f32;
    if !axis_aligned || !uniform || !out.hinting.should_hint(ppem, axis_aligned) {
        return None;
    }
    let outlines = prog.outlines_hinted(gids, ppem)?;
    Some(HintedGlyphs {
        outlines,
        flip_x: m.a.signum(),
        flip_y: m.d.signum(),
    })
}

/// Place an already-grid-fitted outline.
///
/// The points are pixels, not design units, so the transform must not scale
/// them again — only the glyph origin goes through `m`, and the outline is
/// laid down around it with the axis signs (`m.d` is normally negative: PDF
/// y-up into device y-down).
///
/// The origin's **y is snapped to the pixel grid** and its x is left exact:
/// vertical grid alignment is what hinting buys (baselines, x-height, stem
/// tops), while x positions carry the PDF's own `/Widths` and rounding them
/// would visibly damage spacing.
fn append_hinted_outline(
    out: &mut CpuPreparedPage,
    outline: &crate::font::Outline,
    ox: f64,
    oy: f64,
    m: Matrix,
    flip_x: f64,
    flip_y: f64,
) {
    let origin = m.apply(Point { x: ox, y: oy });
    let (ox, oy) = (origin.x, origin.y.round());
    let map = |p: &[f32; 2]| -> [f32; 2] {
        [
            (ox + flip_x * p[0] as f64) as f32,
            (oy + flip_y * p[1] as f64) as f32,
        ]
    };
    emit_outline_points(out, outline, map);
}

/// Flatten a glyph outline (font units) into device-space subpaths, placed at
/// pen `(gx, gy)`, scaled by `scale`, and transformed by `m` (text→device).
fn append_outline(
    out: &mut CpuPreparedPage,
    outline: &crate::font::Outline,
    gx: f64,
    gy: f64,
    scale: f64,
    m: Matrix,
) {
    // Design units → text space (glyph origin + scaled point) → device.
    emit_outline_points(out, outline, |o: &[f32; 2]| {
        let d = m.apply(Point {
            x: gx + o[0] as f64 * scale,
            y: gy + o[1] as f64 * scale,
        });
        [d.x as f32, d.y as f32]
    });
}

/// Flatten `outline` into `out`'s point/subpath arrays, mapping every point
/// through `dev`. Shared by the unhinted (design-unit) and hinted
/// (pixel-space) paths, which differ only in that mapping.
fn emit_outline_points(
    out: &mut CpuPreparedPage,
    outline: &crate::font::Outline,
    dev: impl Fn(&[f32; 2]) -> [f32; 2],
) {
    let dev = |p: [f32; 2]| dev(&p);
    let flatness = outline_flatness();
    let mut pt = 0usize;
    let mut start = out.points.len();
    let mut cur = [0f32; 2];
    for verb in &outline.verbs {
        match verb {
            crate::font::OutlineVerb::MoveTo => {
                if out.points.len() > start {
                    out.subpaths.push((start, out.points.len()));
                }
                start = out.points.len();
                cur = dev(outline.points[pt]);
                out.points.push(cur);
                pt += 1;
            }
            crate::font::OutlineVerb::LineTo => {
                cur = dev(outline.points[pt]);
                out.points.push(cur);
                pt += 1;
            }
            crate::font::OutlineVerb::QuadTo => {
                let c = dev(outline.points[pt]);
                let e = dev(outline.points[pt + 1]);
                pt += 2;
                flatten_quad(&mut out.points, cur, c, e, flatness);
                cur = e;
            }
            crate::font::OutlineVerb::CurveTo => {
                let c1 = dev(outline.points[pt]);
                let c2 = dev(outline.points[pt + 1]);
                let e = dev(outline.points[pt + 2]);
                pt += 3;
                flatten_cubic(&mut out.points, cur, c1, c2, e, flatness);
                cur = e;
            }
            crate::font::OutlineVerb::Close => {
                if out.points.len() > start {
                    out.subpaths.push((start, out.points.len()));
                }
                start = out.points.len();
            }
        }
    }
    if out.points.len() > start {
        out.subpaths.push((start, out.points.len()));
    }
}

/// How glyph outline curves are flattened into line segments, in device
/// pixels. Adaptive by default: a curve gets the fewest uniform segments
/// that keep every chord within [`OUTLINE_FLATNESS_PX`] of it, which is one
/// or two segments for the curves of body text at screen resolution and
/// more than the old fixed eight for display sizes. The old behaviour (every
/// curve cut into the same number of segments regardless of size) is kept
/// behind `PDF_RENDERER_OUTLINE_SEGMENTS=<n>` for paired A/B runs; `8`
/// reproduces the previous output exactly.
#[derive(Clone, Copy)]
enum OutlineFlatness {
    /// Every curve into this many segments.
    Fixed(usize),
    /// Segments from the curve's control-polygon deviation.
    Adaptive,
}

/// Largest chord-to-curve deviation the adaptive flattener allows: one
/// sixteenth of a pixel, FreeType's smooth-rasterizer threshold
/// (`ONE_PIXEL / 4` on the second-difference measure, which bounds the
/// deviation at a quarter of that).
const OUTLINE_FLATNESS_PX: f64 = 1.0 / 16.0;

/// Most segments one curve is cut into.
const OUTLINE_MAX_SEGMENTS: usize = 64;

fn outline_flatness() -> OutlineFlatness {
    use std::sync::OnceLock;
    static POLICY: OnceLock<OutlineFlatness> = OnceLock::new();
    *POLICY.get_or_init(|| {
        match std::env::var("PDF_RENDERER_OUTLINE_SEGMENTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            Some(n) if n > 0 => OutlineFlatness::Fixed(n.min(OUTLINE_MAX_SEGMENTS)),
            _ => OutlineFlatness::Adaptive,
        }
    })
}

/// Segments for a curve whose second-difference measure (the control
/// polygon's deviation from a straight line, max-norm, device pixels) is
/// `deviation`, scaled so `scale · deviation / n²` bounds the chord error:
/// `1/4` for a quadratic (`|B''| = 2·deviation`), `3/4` for a cubic
/// (`|B''| ≤ 6·deviation`).
#[inline]
fn curve_segments(flatness: OutlineFlatness, deviation: f64, scale: f64) -> usize {
    match flatness {
        OutlineFlatness::Fixed(n) => n,
        OutlineFlatness::Adaptive => {
            let n = (scale * deviation / OUTLINE_FLATNESS_PX).sqrt().ceil();
            if n.is_finite() {
                (n as usize).clamp(1, OUTLINE_MAX_SEGMENTS)
            } else {
                OUTLINE_MAX_SEGMENTS
            }
        }
    }
}

#[inline]
fn quad_deviation(p: [f64; 2], c: [f64; 2], e: [f64; 2]) -> f64 {
    (p[0] - 2.0 * c[0] + e[0])
        .abs()
        .max((p[1] - 2.0 * c[1] + e[1]).abs())
}

#[inline]
fn cubic_deviation(p: [f64; 2], c1: [f64; 2], c2: [f64; 2], e: [f64; 2]) -> f64 {
    quad_deviation(p, c1, c2).max(quad_deviation(c1, c2, e))
}

fn flatten_quad(
    points: &mut Vec<[f32; 2]>,
    p: [f32; 2],
    c: [f32; 2],
    e: [f32; 2],
    flatness: OutlineFlatness,
) {
    let wide = |v: [f32; 2]| [v[0] as f64, v[1] as f64];
    let n = curve_segments(flatness, quad_deviation(wide(p), wide(c), wide(e)), 0.25);
    for i in 1..=n {
        let t = i as f32 / n as f32;
        let u = 1.0 - t;
        let x = u * u * p[0] + 2.0 * u * t * c[0] + t * t * e[0];
        let y = u * u * p[1] + 2.0 * u * t * c[1] + t * t * e[1];
        points.push([x, y]);
    }
}

fn flatten_cubic(
    points: &mut Vec<[f32; 2]>,
    p: [f32; 2],
    c1: [f32; 2],
    c2: [f32; 2],
    e: [f32; 2],
    flatness: OutlineFlatness,
) {
    let wide = |v: [f32; 2]| [v[0] as f64, v[1] as f64];
    let n = curve_segments(
        flatness,
        cubic_deviation(wide(p), wide(c1), wide(c2), wide(e)),
        0.75,
    );
    for i in 1..=n {
        let t = i as f32 / n as f32;
        let u = 1.0 - t;
        let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
        let x = w0 * p[0] + w1 * c1[0] + w2 * c2[0] + w3 * e[0];
        let y = w0 * p[1] + w1 * c1[1] + w2 * c2[1] + w3 * e[1];
        points.push([x, y]);
    }
}

/// Emit a single non-zero solid-fill command for glyph geometry appended since
/// `range_start`/`pt_start` (shared by the box and outline paths).
fn finish_glyph_fill(
    out: &mut CpuPreparedPage,
    range_start: u32,
    pt_start: usize,
    clip: Option<u32>,
    color: crate::page_ir::Color,
    op_alpha: f32,
    blend: crate::page_ir::BlendMode,
) -> Option<DeviceRect> {
    let range_end = out.subpaths.len() as u32;
    if range_end == range_start {
        return None;
    }

    let (bx0, by0, bx1, by1) = device_bounds(&out.points[pt_start..], out.size);
    let mut bounds = DeviceRect {
        x: bx0,
        y: by0,
        width: (bx1 - bx0).max(0) as u32,
        height: (by1 - by0).max(0) as u32,
    };
    let clip_has_mask = if let Some(cid) = clip {
        let c = &out.clips[cid as usize];
        bounds = intersect(bounds, c.bounds);
        c.has_mask
    } else {
        false
    };
    note_extent(out, bounds);
    bounds = intersect(bounds, row_window(out));
    if bounds.width == 0 || bounds.height == 0 {
        out.points.truncate(pt_start);
        out.subpaths.truncate(range_start as usize);
        return None;
    }

    let alpha = to_u8(op_alpha * color.a);
    let rgb = [to_u8(color.r), to_u8(color.g), to_u8(color.b)];
    out.ops.push(PreparedOp::Draw(PreparedCommand {
        origin: crate::page_ir::PaintOrigin::default(),
        class: DrawClass::SolidPath,
        subpath_range: (range_start, range_end),
        rule: FillRule::NonZero,
        rgb,
        premul: [rgb[0], rgb[1], rgb[2], 255],
        alpha,
        opaque: alpha == 255,
        bounds,
        clip,
        clip_has_mask,
        blend,
        shading: None,
        stencil: None,
    }));
    Some(bounds)
}

/// Flatten a path into device-space polylines, one per subpath, each tagged
/// with whether it is closed (drives caps vs. joins in stroking).
fn flatten_polylines(path: &PathData, ctm: Matrix) -> Vec<(Vec<[f32; 2]>, bool)> {
    let mut out: Vec<(Vec<[f32; 2]>, bool)> = Vec::new();
    let mut cur: Vec<[f32; 2]> = Vec::new();
    let mut closed = false;
    let mut pt = 0usize;
    let mut last = Point::default();
    let map = |p: Point| {
        let d = ctm.apply(p);
        [d.x as f32, d.y as f32]
    };
    for verb in path.verbs.iter() {
        match verb {
            PathVerb::MoveTo => {
                if !cur.is_empty() {
                    out.push((std::mem::take(&mut cur), closed));
                    closed = false;
                }
                last = path.points[pt];
                cur.push(map(last));
                pt += 1;
            }
            PathVerb::LineTo => {
                last = path.points[pt];
                cur.push(map(last));
                pt += 1;
            }
            PathVerb::CurveTo => {
                let p0 = last;
                let (c1, c2, p3) = (path.points[pt], path.points[pt + 1], path.points[pt + 2]);
                pt += 3;
                for i in 1..=CURVE_SEGMENTS {
                    let t = i as f64 / CURVE_SEGMENTS as f64;
                    cur.push(map(cubic(p0, c1, c2, p3, t)));
                }
                last = p3;
            }
            PathVerb::Close => closed = true,
        }
    }
    if !cur.is_empty() {
        out.push((cur, closed));
    }
    out
}

fn codec_target_size(ctm: Matrix) -> Option<(u32, u32)> {
    crate::page_ir::codec_footprint_size(ctm)
}

/// The footprint hint for one image draw: its own device footprint
/// ([`codec_target_size`]), raised on each axis to at least its footprint on
/// the reference raster when the request sets a decode floor (`floor` maps
/// device space to the reference's, see [`decode_floor_map`]).
///
/// The floor only ever raises the hint, so a draw larger than the reference
/// (a region rendered at twice the page scale) keeps its own resolution, and
/// draws on every product that shares a reference smaller than it select the
/// reference's decode. The result depends on the request alone, never on what
/// was rendered or cached before. `None` stays `None`: reduction is disabled
/// or the placement is degenerate, and the full-resolution decode already
/// covers any reference.
fn decode_target_size(ctm: Matrix, floor: Option<Matrix>) -> Option<(u32, u32)> {
    let own = codec_target_size(ctm)?;
    let Some(floor) = floor else {
        return Some(own);
    };
    match codec_target_size(ctm.then(floor)) {
        Some((w, h)) => Some((own.0.max(w), own.1.max(h))),
        None => Some(own),
    }
}

/// The linear map from a render's device space (placed by `base`) to a
/// reference render's device space (placed by `reference`), for a request's
/// image decode floor. Only the size of a footprint matters, so translation
/// is dropped. `None` when `base` cannot be inverted (a degenerate request,
/// which paints nothing) or the map is not finite.
pub(crate) fn decode_floor_map(base: Matrix, reference: Matrix) -> Option<Matrix> {
    if !base.is_stably_invertible() {
        return None;
    }
    let map = Matrix {
        e: 0.0,
        f: 0.0,
        ..base.invert()?.then(reference)
    };
    map.is_finite().then_some(map)
}

/// The corrupt-geometry reference extent of a render: the largest absolute
/// device coordinate of the page's crop box under `base`, and at least the
/// output size. For a full-page render that is the output size (unchanged
/// from the size-only limit); for a region crop it is the page's extent in the
/// window's device space. Non-finite corners are ignored.
pub(crate) fn sanity_extent(crop: crate::page_ir::Rect, base: Matrix, size: DeviceSize) -> f32 {
    let r = base.transform_rect(crop);
    let page = [r.x0, r.y0, r.x1, r.y1]
        .into_iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    let out = f64::from(size.width.max(size.height).max(1));
    page.max(out).min(f64::from(f32::MAX)) as f32
}

/// Device-space integer bounds of `points`, culled to the output size.
/// `device_bounds`, but rejects corrupt geometry. Bad-deflate content, mangled
/// CTMs, and adversarial files decode to coordinates orders of magnitude beyond
/// the viewport; clamped to the page they rasterize as a full-page smear (the
/// 4778 black-fill / green-stroke flood). When any raw point is non-finite or
/// lands past `SANE_FACTOR × viewport`, drop the whole primitive — PDFium is
/// defensive here too. `SANE_FACTOR` is generous so legitimate partly-off-page
/// geometry is never touched (a shape 64× the viewport away does not occur in
/// real content, but a garbage 1e9 coordinate always trips it). The min/max is
/// computed in the same pass, so there is no extra traversal versus
/// `device_bounds`.
///
/// The limit is relative to `extent` (the page's own device extent, see
/// [`CpuPreparedPage::sanity_extent`]), never less than the output size: a
/// small region crop far from the page origin still paints the page-spanning
/// backgrounds and strokes the full render paints there (B11).
pub(crate) fn device_bounds_sane(
    points: &[[f32; 2]],
    size: DeviceSize,
    extent: f32,
) -> Option<(i32, i32, i32, i32)> {
    const SANE_FACTOR: f32 = 64.0;
    let limit = SANE_FACTOR * extent.max(size.width.max(size.height).max(1) as f32);
    let (mut x0, mut y0, mut x1, mut y1) = (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for p in points {
        if !p[0].is_finite() || !p[1].is_finite() || p[0].abs() > limit || p[1].abs() > limit {
            return None;
        }
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    Some((
        x0.floor().clamp(0.0, size.width as f32) as i32,
        y0.floor().clamp(0.0, size.height as f32) as i32,
        x1.ceil().clamp(0.0, size.width as f32) as i32,
        y1.ceil().clamp(0.0, size.height as f32) as i32,
    ))
}

pub(crate) fn device_bounds(points: &[[f32; 2]], size: DeviceSize) -> (i32, i32, i32, i32) {
    let (mut x0, mut y0, mut x1, mut y1) = (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for p in points {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    (
        x0.floor().clamp(0.0, size.width as f32) as i32,
        y0.floor().clamp(0.0, size.height as f32) as i32,
        x1.ceil().clamp(0.0, size.width as f32) as i32,
        y1.ceil().clamp(0.0, size.height as f32) as i32,
    )
}

/// Intersection of two device rects (zero-size when disjoint).
pub(crate) fn intersect(a: DeviceRect, b: DeviceRect) -> DeviceRect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width as i32).min(b.x + b.width as i32);
    let y1 = (a.y + a.height as i32).min(b.y + b.height as i32);
    if x1 <= x0 || y1 <= y0 {
        DeviceRect {
            x: x0,
            y: y0,
            width: 0,
            height: 0,
        }
    } else {
        DeviceRect {
            x: x0,
            y: y0,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        }
    }
}

/// True when the subpath's points are exactly the axis-aligned rectangle
/// `[x0,y0]..[x1,y1]` (in some corner order) with integer edges.
pub(crate) fn is_integer_rect(points: &[[f32; 2]], x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
    if points.len() != 4 {
        return false;
    }
    let near_int = |v: f32| (v - v.round()).abs() < 1e-4;
    for p in points {
        if !near_int(p[0]) || !near_int(p[1]) {
            return false;
        }
        let on_x = (p[0] - x0).abs() < 1e-4 || (p[0] - x1).abs() < 1e-4;
        let on_y = (p[1] - y0).abs() < 1e-4 || (p[1] - y1).abs() < 1e-4;
        if !on_x || !on_y {
            return false;
        }
    }
    true
}

/// Whether the four flattened points form an axis-aligned rectangle at *any*
/// (fractional) device coordinates — every corner sits on both an x- and a
/// y-extreme of their bounding box. Unlike [`is_integer_rect`] this does not
/// require pixel alignment, so a rect clip whose edges fall mid-pixel (the norm
/// at fractional scales) still takes the cheap bounds-only clip path instead of
/// a per-clip full-region `Alpha8` mask. The clip edge is then hard to the
/// conservative integer bounds (≤1 px looser than a rasterised AA mask) — a
/// trade that turns clip-dense vector pages (music, maps: thousands of `re W n`)
/// from seconds-per-page/timeout into milliseconds.
fn is_axis_aligned_rect(points: &[[f32; 2]]) -> bool {
    if points.len() != 4 {
        return false;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for p in points {
        if !p[0].is_finite() || !p[1].is_finite() {
            return false;
        }
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    // Reject degenerate (zero-area) "rectangles" — a line/point is not a rect.
    if (x1 - x0) < 1e-3 || (y1 - y0) < 1e-3 {
        return false;
    }
    let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
    points
        .iter()
        .all(|p| (near(p[0], x0) || near(p[0], x1)) && (near(p[1], y0) || near(p[1], y1)))
}

pub(crate) fn flatten_into(
    path: &PathData,
    ctm: Matrix,
    points: &mut Vec<[f32; 2]>,
    subpaths: &mut Vec<(usize, usize)>,
) {
    let mut pt = 0usize;
    let mut start = points.len();
    let mut last = Point::default();
    let map = |p: Point| {
        let d = ctm.apply(p);
        [d.x as f32, d.y as f32]
    };
    for verb in path.verbs.iter() {
        match verb {
            PathVerb::MoveTo => {
                if points.len() > start {
                    subpaths.push((start, points.len()));
                }
                start = points.len();
                last = path.points[pt];
                points.push(map(last));
                pt += 1;
            }
            PathVerb::LineTo => {
                last = path.points[pt];
                points.push(map(last));
                pt += 1;
            }
            PathVerb::CurveTo => {
                let p0 = last;
                let (c1, c2, p3) = (path.points[pt], path.points[pt + 1], path.points[pt + 2]);
                pt += 3;
                for i in 1..=CURVE_SEGMENTS {
                    let t = i as f64 / CURVE_SEGMENTS as f64;
                    points.push(map(cubic(p0, c1, c2, p3, t)));
                }
                last = p3;
            }
            PathVerb::Close => {}
        }
    }
    if points.len() > start {
        subpaths.push((start, points.len()));
    }
}

#[inline]
fn cubic(p0: Point, c1: Point, c2: Point, p3: Point, t: f64) -> Point {
    let u = 1.0 - t;
    let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    Point {
        x: w0 * p0.x + w1 * c1.x + w2 * c2.x + w3 * p3.x,
        y: w0 * p0.y + w1 * c1.y + w2 * c2.y + w3 * p3.y,
    }
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

fn color_to_bytes(c: &crate::page_ir::Color) -> [u8; 4] {
    [to_u8(c.r), to_u8(c.g), to_u8(c.b), to_u8(c.a)]
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn rgb8_linear(rgb: [u8; 3]) -> [f32; 3] {
    rgb.map(|component| srgb_to_linear(component as f32 / 255.0))
}

fn recolor(
    color: crate::page_ir::Color,
    policy: crate::render_api::RenderColorPolicy,
) -> crate::page_ir::Color {
    use crate::render_api::RenderColorPolicy;
    let source = [
        srgb_to_linear(color.r),
        srgb_to_linear(color.g),
        srgb_to_linear(color.b),
    ];
    let mapped = match policy {
        RenderColorPolicy::Original => return color,
        RenderColorPolicy::WarmPaper { paper_rgb } => {
            let paper = rgb8_linear(paper_rgb);
            [
                source[0] * paper[0],
                source[1] * paper[1],
                source[2] * paper[2],
            ]
        }
        RenderColorPolicy::Night {
            paper_rgb,
            text_rgb,
        } => {
            let paper = rgb8_linear(paper_rgb);
            let text = rgb8_linear(text_rgb);
            let luma =
                (source[0] * 0.2126 + source[1] * 0.7152 + source[2] * 0.0722).clamp(0.0, 1.0);
            [
                text[0] + (paper[0] - text[0]) * luma + (source[0] - luma) * 0.35,
                text[1] + (paper[1] - text[1]) * luma + (source[1] - luma) * 0.35,
                text[2] + (paper[2] - text[2]) * luma + (source[2] - luma) * 0.35,
            ]
        }
    };
    crate::page_ir::Color {
        r: linear_to_srgb(mapped[0]),
        g: linear_to_srgb(mapped[1]),
        b: linear_to_srgb(mapped[2]),
        a: color.a,
    }
}

fn recolored_bytes(
    color: &crate::page_ir::Color,
    policy: crate::render_api::RenderColorPolicy,
) -> [u8; 4] {
    color_to_bytes(&recolor(*color, policy))
}

/// Prepare a shading resource for rendering: resolve the ramp to bytes and
/// precompute the axis geometry. `to_device` maps shading space to device
/// space; its inverse maps each device pixel back to the shading parameter.
/// Returns `None` for unsupported shading types or a singular transform.
fn prepare_shading(
    res: &ShadingResource,
    to_device: Matrix,
    out_size: DeviceSize,
    honor_background: bool,
    color_policy: crate::render_api::RenderColorPolicy,
) -> Option<PreparedShading> {
    // `/BBox` clip mapped to a device-space AABB once, shared by every kind.
    let device_bbox = res.bbox.and_then(|bb| bbox_to_device_aabb(bb, to_device));
    // Mesh kinds rasterize a device-space layer and need no inverse.
    match &res.kind {
        ShadingKind::MeshTriangles {
            triangles,
            background,
        } => {
            let bg = background_bytes(background, honor_background, color_policy);
            return prepare_mesh_layer(
                triangles.iter().map(|t| {
                    [
                        device_vertex(&t[0], to_device, color_policy),
                        device_vertex(&t[1], to_device, color_policy),
                        device_vertex(&t[2], to_device, color_policy),
                    ]
                }),
                bg,
                out_size,
            )
            .map(|mut sh| {
                sh.bbox = device_bbox;
                sh
            });
        }
        ShadingKind::MeshPatches {
            patches,
            background,
        } => {
            let bg = background_bytes(background, honor_background, color_policy);
            let mut triangles: Vec<[DevVertex; 3]> = Vec::new();
            for p in patches.iter() {
                tessellate_patch(p, to_device, color_policy, &mut triangles);
            }
            return prepare_mesh_layer(triangles.into_iter(), bg, out_size).map(|mut sh| {
                sh.bbox = device_bbox;
                sh
            });
        }
        _ => {}
    }
    if !to_device.is_stably_invertible() {
        return None;
    }
    let inv = to_device.invert()?;
    match &res.kind {
        ShadingKind::FunctionGrid {
            domain,
            matrix,
            grid_w,
            grid_h,
            colors,
            background,
        } => {
            // Device → domain: invert (shading /Matrix ∘ to_device).
            let full = matrix.then(to_device);
            if !full.is_stably_invertible() {
                return None;
            }
            let (gw, gh) = (*grid_w as usize, *grid_h as usize);
            if gw == 0 || gh == 0 || colors.len() < gw * gh {
                return None;
            }
            Some(PreparedShading {
                kind: ShadingSpanKind::Grid {
                    domain: [
                        domain[0] as f64,
                        domain[1] as f64,
                        domain[2] as f64,
                        domain[3] as f64,
                    ],
                    gw,
                    gh,
                },
                inv: full.invert()?,
                ramp: colors
                    .iter()
                    .map(|color| recolored_bytes(color, color_policy))
                    .collect(),
                extend: [false, false],
                background: background_bytes(background, honor_background, color_policy),
                bbox: device_bbox,
            })
        }
        ShadingKind::Axial {
            coords,
            extend,
            ramp,
            background,
            ..
        } => {
            let d = [
                (coords[2] - coords[0]) as f64,
                (coords[3] - coords[1]) as f64,
            ];
            let dd = (d[0] * d[0] + d[1] * d[1]).max(1e-12);
            Some(PreparedShading {
                kind: ShadingSpanKind::Axial {
                    p0: [coords[0] as f64, coords[1] as f64],
                    d,
                    dd,
                },
                inv,
                ramp: ramp
                    .iter()
                    .map(|color| recolored_bytes(color, color_policy))
                    .collect(),
                extend: *extend,
                background: background_bytes(background, honor_background, color_policy),
                bbox: device_bbox,
            })
        }
        ShadingKind::Radial {
            coords,
            extend,
            ramp,
            background,
            ..
        } => Some(PreparedShading {
            kind: ShadingSpanKind::Radial {
                c0: [coords[0] as f64, coords[1] as f64, coords[2] as f64],
                c1: [coords[3] as f64, coords[4] as f64, coords[5] as f64],
            },
            inv,
            ramp: ramp
                .iter()
                .map(|color| recolored_bytes(color, color_policy))
                .collect(),
            extend: *extend,
            background: background_bytes(background, honor_background, color_policy),
            bbox: device_bbox,
        }),
        ShadingKind::Unsupported { .. } => None,
        // Handled above (early return); unreachable here.
        ShadingKind::MeshTriangles { .. } | ShadingKind::MeshPatches { .. } => None,
    }
}

/// `/Background` resolved to straight RGBA bytes, honoring the §8.7.4.3 rule
/// that `sh` ignores it (pattern fills pass `honor_background = true`).
fn background_bytes(
    background: &Option<crate::page_ir::Color>,
    honor_background: bool,
    color_policy: crate::render_api::RenderColorPolicy,
) -> Option<[u8; 4]> {
    if !honor_background {
        return None;
    }
    background
        .as_ref()
        .map(|color| recolored_bytes(color, color_policy))
}

/// A mesh vertex transformed to device space, color resolved to bytes.
#[derive(Debug, Clone, Copy)]
struct DevVertex {
    x: f64,
    y: f64,
    rgba: [f32; 4],
}

fn device_vertex(
    v: &crate::page_ir::MeshVertex,
    to_device: Matrix,
    color_policy: crate::render_api::RenderColorPolicy,
) -> DevVertex {
    let p = to_device.apply(Point {
        x: v.x as f64,
        y: v.y as f64,
    });
    let color = recolor(v.color, color_policy);
    DevVertex {
        x: p.x,
        y: p.y,
        rgba: [
            color.r.clamp(0.0, 1.0),
            color.g.clamp(0.0, 1.0),
            color.b.clamp(0.0, 1.0),
            color.a.clamp(0.0, 1.0),
        ],
    }
}

/// Rasterize device-space Gouraud triangles into a `Layer` shading: an RGBA
/// buffer over the triangles' device bounding box (or the whole output when a
/// `/Background` must fill the remainder), sampled at pixel centers with
/// barycentric color interpolation. Alpha 0 marks "not painted" — the layer
/// is consumed by `shade_pixel`, so clips, soft masks, fill shapes, and blend
/// modes all apply downstream exactly as for axial/radial shadings.
fn prepare_mesh_layer(
    triangles: impl Iterator<Item = [DevVertex; 3]>,
    background: Option<[u8; 4]>,
    out_size: DeviceSize,
) -> Option<PreparedShading> {
    let tris: Vec<[DevVertex; 3]> = triangles.collect();
    if tris.is_empty() && background.is_none() {
        return None;
    }
    let (ow, oh) = (out_size.width as f64, out_size.height as f64);
    let (mut x0, mut y0, mut x1, mut y1) = if background.is_some() {
        // Background fills everything the fill shape reaches: cover the output.
        (0.0f64, 0.0f64, ow, oh)
    } else {
        let (mut ax0, mut ay0, mut ax1, mut ay1) = (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        for t in &tris {
            for v in t {
                ax0 = ax0.min(v.x);
                ay0 = ay0.min(v.y);
                ax1 = ax1.max(v.x);
                ay1 = ay1.max(v.y);
            }
        }
        (ax0, ay0, ax1, ay1)
    };
    x0 = x0.max(0.0).floor();
    y0 = y0.max(0.0).floor();
    x1 = x1.min(ow).ceil();
    y1 = y1.min(oh).ceil();
    if !(x1 > x0 && y1 > y0) {
        return None;
    }
    let (lx0, ly0) = (x0 as i32, y0 as i32);
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let fill = background.unwrap_or([0, 0, 0, 0]);
    let mut layer = vec![fill; w * h];

    for t in &tris {
        fill_gouraud_triangle(&mut layer, w, h, lx0, ly0, t);
    }
    Some(PreparedShading {
        kind: ShadingSpanKind::Layer {
            x0: lx0,
            y0: ly0,
            w,
            h,
        },
        inv: Matrix::IDENTITY,
        ramp: layer,
        extend: [false, false],
        background,
        // Set by the caller (`prepare_shading`) from the shading's /BBox.
        bbox: None,
    })
}

/// Map a shading `/BBox` (target-space `[x0, y0, x1, y1]`) to a device-space
/// axis-aligned box via `to_device`. Exact under axis-aligned / flipped CTMs;
/// a conservative AABB of the four transformed corners under rotation. `None`
/// when a corner is non-finite (the clip is then simply not applied).
fn bbox_to_device_aabb(bb: [f32; 4], to_device: Matrix) -> Option<[f32; 4]> {
    let corners = [
        (bb[0], bb[1]),
        (bb[2], bb[1]),
        (bb[2], bb[3]),
        (bb[0], bb[3]),
    ];
    let (mut x0, mut y0, mut x1, mut y1) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for (cx, cy) in corners {
        let p = to_device.apply(Point {
            x: cx as f64,
            y: cy as f64,
        });
        if !p.x.is_finite() || !p.y.is_finite() {
            return None;
        }
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    Some([x0 as f32, y0 as f32, x1 as f32, y1 as f32])
}

/// Scanline-fill one device-space triangle into the layer with barycentric
/// Gouraud interpolation at pixel centers.
fn fill_gouraud_triangle(
    layer: &mut [[u8; 4]],
    w: usize,
    h: usize,
    lx0: i32,
    ly0: i32,
    t: &[DevVertex; 3],
) {
    let (ax, ay) = (t[0].x, t[0].y);
    let (bx, by) = (t[1].x, t[1].y);
    let (cx, cy) = (t[2].x, t[2].y);
    // Twice the signed area; degenerate triangles paint nothing.
    let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if area.abs() < 1e-12 {
        return;
    }
    let inv_area = 1.0 / area;
    let px0 = (ax.min(bx).min(cx).floor() as i64 - lx0 as i64).max(0) as usize;
    let py0 = (ay.min(by).min(cy).floor() as i64 - ly0 as i64).max(0) as usize;
    let px1 = ((ax.max(bx).max(cx).ceil() as i64 - lx0 as i64).max(0) as usize).min(w);
    let py1 = ((ay.max(by).max(cy).ceil() as i64 - ly0 as i64).max(0) as usize).min(h);
    for py in py0..py1 {
        let yc = (ly0 + py as i32) as f64 + 0.5;
        for px in px0..px1 {
            let xc = (lx0 + px as i32) as f64 + 0.5;
            // Barycentric weights of the pixel center.
            let wa = ((bx - xc) * (cy - yc) - (cx - xc) * (by - yc)) * inv_area;
            let wb = ((cx - xc) * (ay - yc) - (ax - xc) * (cy - yc)) * inv_area;
            let wc = 1.0 - wa - wb;
            if wa < 0.0 || wb < 0.0 || wc < 0.0 {
                continue;
            }
            let mut rgba = [0u8; 4];
            for ch in 0..4 {
                let v = wa * t[0].rgba[ch] as f64
                    + wb * t[1].rgba[ch] as f64
                    + wc * t[2].rgba[ch] as f64;
                rgba[ch] = (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
            layer[py * w + px] = rgba;
        }
    }
}

/// Tessellate one tensor patch into device-space Gouraud triangles: evaluate
/// the bicubic tensor surface on an adaptive `n × n` parameter grid (density
/// from the patch's device extent, the standard subdivision-to-quads
/// approach of PDFium's `CPDF_CoonsPatch::Draw`), bilinearly interpolate the
/// four corner colors in `(u, v)`, and emit two triangles per cell.
fn tessellate_patch(
    patch: &crate::page_ir::MeshPatch,
    to_device: Matrix,
    color_policy: crate::render_api::RenderColorPolicy,
    out: &mut Vec<[DevVertex; 3]>,
) {
    // Control points to device space once; the surface is affine-invariant.
    let mut p = [[0.0f64; 2]; 16];
    let (mut dx0, mut dy0, mut dx1, mut dy1) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for (i, cp) in patch.points.iter().enumerate() {
        let q = to_device.apply(Point {
            x: cp[0] as f64,
            y: cp[1] as f64,
        });
        p[i] = [q.x, q.y];
        dx0 = dx0.min(q.x);
        dy0 = dy0.min(q.y);
        dx1 = dx1.max(q.x);
        dy1 = dy1.max(q.y);
    }
    // Grid density: ~one cell per 6 device pixels of the larger extent.
    let extent = (dx1 - dx0).max(dy1 - dy0).max(0.0);
    let n = ((extent / 6.0).ceil() as usize).clamp(4, 32);

    let bez = |k: f64, a: f64, b: f64, c: f64, d: f64| {
        let mk = 1.0 - k;
        mk * mk * mk * a + 3.0 * mk * mk * k * b + 3.0 * mk * k * k * c + k * k * k * d
    };
    let eval = |u: f64, v: f64| -> [f64; 2] {
        let mut out_p = [0.0f64; 2];
        for (axis, val) in out_p.iter_mut().enumerate() {
            // Rows i (u-direction curves in v), then the column in u.
            let mut row = [0.0f64; 4];
            for (i, r) in row.iter_mut().enumerate() {
                *r = bez(
                    v,
                    p[i * 4][axis],
                    p[i * 4 + 1][axis],
                    p[i * 4 + 2][axis],
                    p[i * 4 + 3][axis],
                );
            }
            *val = bez(u, row[0], row[1], row[2], row[3]);
        }
        out_p
    };
    let corner = |c: &crate::page_ir::Color| -> [f32; 4] {
        let c = recolor(*c, color_policy);
        [
            c.r.clamp(0.0, 1.0),
            c.g.clamp(0.0, 1.0),
            c.b.clamp(0.0, 1.0),
            c.a.clamp(0.0, 1.0),
        ]
    };
    let c00 = corner(&patch.colors[0]); // (u=0, v=0)
    let c01 = corner(&patch.colors[1]); // (u=0, v=1)
    let c11 = corner(&patch.colors[2]); // (u=1, v=1)
    let c10 = corner(&patch.colors[3]); // (u=1, v=0)
    let color_at = |u: f64, v: f64| -> [f32; 4] {
        let mut c = [0.0f32; 4];
        for ch in 0..4 {
            let e0 = (1.0 - v) * c00[ch] as f64 + v * c01[ch] as f64;
            let e1 = (1.0 - v) * c10[ch] as f64 + v * c11[ch] as f64;
            c[ch] = ((1.0 - u) * e0 + u * e1) as f32;
        }
        c
    };

    // Evaluate the (n+1)² grid once, then emit two triangles per cell.
    let mut grid: Vec<DevVertex> = Vec::with_capacity((n + 1) * (n + 1));
    for iv in 0..=n {
        let v = iv as f64 / n as f64;
        for iu in 0..=n {
            let u = iu as f64 / n as f64;
            let q = eval(u, v);
            grid.push(DevVertex {
                x: q[0],
                y: q[1],
                rgba: color_at(u, v),
            });
        }
    }
    let idx = |iu: usize, iv: usize| iv * (n + 1) + iu;
    for iv in 0..n {
        for iu in 0..n {
            let a = grid[idx(iu, iv)];
            let b = grid[idx(iu + 1, iv)];
            let c = grid[idx(iu + 1, iv + 1)];
            let d = grid[idx(iu, iv + 1)];
            out.push([a, b, c]);
            out.push([a, c, d]);
        }
    }
}

/// Lower a `sh` operator into a shading-painted fill of the current clip
/// region (or the whole surface when unclipped).
fn lower_shading_op(
    out: &mut CpuPreparedPage,
    res: &ShadingResource,
    ctm: Matrix,
    clip: Option<u32>,
    color_policy: crate::render_api::RenderColorPolicy,
) -> Option<DeviceRect> {
    // `sh` ignores /Background (§8.7.4.3): honor_background = false.
    let shading = prepare_shading(res, ctm, out.size, false, color_policy)?;
    // The paint region: the clip's rectangular envelope, else the full output.
    let full = DeviceRect {
        x: 0,
        y: 0,
        width: out.size.width,
        height: out.size.height,
    };
    let (region, clip_has_mask) = match clip {
        Some(cid) => {
            let c = &out.clips[cid as usize];
            (intersect(full, c.bounds), c.has_mask)
        }
        None => (full, false),
    };
    if region.width == 0 || region.height == 0 {
        return None;
    }

    // A device-space rectangle covering the region (points are already device).
    let start = out.points.len();
    let x0 = region.x as f32;
    let y0 = region.y as f32;
    let x1 = (region.x + region.width as i32) as f32;
    let y1 = (region.y + region.height as i32) as f32;
    for p in [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] {
        out.points.push(p);
    }
    let range_start = out.subpaths.len() as u32;
    out.subpaths.push((start, out.points.len()));
    let range_end = out.subpaths.len() as u32;

    out.ops.push(PreparedOp::Draw(PreparedCommand {
        origin: crate::page_ir::PaintOrigin::default(),
        class: DrawClass::SolidPath,
        subpath_range: (range_start, range_end),
        rule: FillRule::NonZero,
        rgb: [0, 0, 0],
        premul: [0, 0, 0, 255],
        alpha: 255,
        opaque: false,
        bounds: region,
        clip,
        clip_has_mask,
        blend: crate::page_ir::BlendMode::Normal,
        shading: Some(Box::new(shading)),
        stencil: None,
    }));
    Some(region)
}

#[cfg(test)]
mod font_cache_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::page_ir::{FontResource, ResourceKey};

    /// A genuine bare CFF (as a PDF embeds it): the `CFF ` table lifted out of a
    /// bundled Foxit face. Parsing it yields a `wrapped_bare_cff` program, which
    /// is exactly what the shared cache retains.
    fn bare_cff() -> Arc<[u8]> {
        let sfnt = crate::font::StandardFont::Helvetica.program_data();
        let n = u16::from_be_bytes([sfnt[4], sfnt[5]]) as usize;
        for i in 0..n {
            let rec = 12 + i * 16;
            if &sfnt[rec..rec + 4] == b"CFF " {
                let off = u32::from_be_bytes(sfnt[rec + 8..rec + 12].try_into().unwrap()) as usize;
                let len = u32::from_be_bytes(sfnt[rec + 12..rec + 16].try_into().unwrap()) as usize;
                return Arc::from(&sfnt[off..off + len]);
            }
        }
        panic!("bundled face has no CFF table");
    }

    fn resource(program: Arc<[u8]>) -> FontResource {
        FontResource {
            key: ResourceKey {
                object_number: 1,
                generation: 0,
                variant: 0,
            },
            program,
            face_index: 0,
            synthetic_shear: 0.0,
            synthetic_embolden_em: 0.0,
        }
    }

    #[test]
    fn retains_and_serves_across_workers() {
        // Cache mechanics at the get/insert seam (the parse-cost gate in
        // `resolve_program_bytes` is exercised separately). A program inserted
        // by one worker is served to another keyed by content identity.
        let cache = SharedFontProgramCache::default();
        let res = resource(bare_cff());
        let key = FontProgramKey::for_resource(&res);
        let prog = FontProgram::parse(bare_cff()).expect("parse bare cff");
        assert!(prog.benefits_from_parse_cache());
        cache.insert(key, prog.clone(), prog.retained_bytes());
        assert_eq!(cache.len(), 1);
        let (h0, i0) = cache.stats();
        let served = cache.get(&key).expect("served from cache");
        let (h1, i1) = cache.stats();
        assert_eq!(h1 - h0, 1, "get is a shared hit");
        assert_eq!(i1, i0, "no extra insert");
        assert_eq!(served.units_per_em(), prog.units_per_em());
    }

    #[test]
    fn parse_cache_retention_policy_is_deterministic() {
        // Test the policy, not wall-clock scheduling. The production timer is
        // intentionally best-effort: a preempted parse may occasionally be
        // retained, but the bounded cache makes that harmless.
        let bare = FontProgram::parse(bare_cff()).expect("parse bare cff");
        assert!(bare.benefits_from_parse_cache());
        assert!(!should_retain_font_program(
            &bare,
            MIN_PARSE_TO_CACHE - std::time::Duration::from_micros(1)
        ));
        assert!(should_retain_font_program(&bare, MIN_PARSE_TO_CACHE));

        let sfnt = FontProgram::parse(crate::font::StandardFont::Helvetica.program_data())
            .expect("parse bundled sfnt");
        assert!(!sfnt.benefits_from_parse_cache());
        assert!(!should_retain_font_program(
            &sfnt,
            std::time::Duration::from_secs(1)
        ));

        // Native Type 1 is retained however fast it parsed: a reparse always
        // decrypts the whole program, which a hit never does.
        let t1 = FontProgram::parse(Arc::from(crate::test_support::fonts::minimal_type1()))
            .expect("parse type 1");
        assert!(t1.is_type1());
        assert!(should_retain_font_program(&t1, std::time::Duration::ZERO));
    }

    #[test]
    fn device_bounds_sane_rejects_corrupt_geometry() {
        let size = DeviceSize {
            width: 100,
            height: 80,
        };
        // Normal geometry within the viewport: accepted, clamped to the page.
        assert_eq!(
            device_bounds_sane(&[[10.0, 10.0], [50.0, 40.0]], size, 100.0),
            Some((10, 10, 50, 40))
        );
        // Off-page but within the sane envelope: accepted (a partly-visible
        // shape clamps to the page edge).
        assert!(device_bounds_sane(&[[-20.0, -20.0], [30.0, 30.0]], size, 100.0).is_some());
        // A coordinate far past 64× the viewport is corrupt: rejected.
        assert_eq!(
            device_bounds_sane(&[[0.0, 0.0], [1.0e9, 5.0]], size, 100.0),
            None
        );
        // Non-finite coordinates are rejected.
        assert_eq!(
            device_bounds_sane(&[[0.0, 0.0], [f32::NAN, 5.0]], size, 100.0),
            None
        );
        assert_eq!(
            device_bounds_sane(&[[f32::INFINITY, 0.0]], size, 100.0),
            None
        );
        // B11: the limit follows the page extent, not the output size. A
        // page-spanning corner 3100 px from a small window's origin is kept
        // when the page spans 3168 px, rejected against the window alone,
        // and a garbage coordinate is rejected either way.
        let window = DeviceSize {
            width: 8,
            height: 8,
        };
        let corner = [[-2400.0, -3100.0], [48.0, 68.0]];
        assert!(device_bounds_sane(&corner, window, 3168.0).is_some());
        assert_eq!(device_bounds_sane(&corner, window, 8.0), None);
        assert_eq!(
            device_bounds_sane(&[[0.0, 0.0], [1.0e9, 5.0]], window, 3168.0),
            None
        );
        let crop = crate::page_ir::Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 612.0,
            y1: 792.0,
        };
        let full = DeviceSize {
            width: 2448,
            height: 3168,
        };
        assert_eq!(sanity_extent(crop, Matrix::scale(4.0, 4.0), full), 3168.0);
        let shifted = Matrix::scale(4.0, 4.0).then(Matrix::translate(-2400.0, -3100.0));
        assert_eq!(sanity_extent(crop, shifted, window), 3100.0);
    }

    #[test]
    fn axis_aligned_rect_accepts_fractional_edges_rejects_rotated() {
        // A fractional-edge axis-aligned rectangle (the norm at scale != 1) —
        // the case is_integer_rect rejects, forcing a full-region mask.
        let frac = [
            [12.24, 12.06],
            [599.76, 12.06],
            [599.76, 780.5],
            [12.24, 780.5],
        ];
        assert!(
            is_axis_aligned_rect(&frac),
            "fractional rect must be a rect clip"
        );
        assert!(
            !is_integer_rect(&frac, 12.24, 12.06, 599.76, 780.5),
            "sanity: not integer"
        );
        // A rotated rectangle is not axis-aligned → stays a mask.
        let rot = [[10.0, 0.0], [20.0, 10.0], [10.0, 20.0], [0.0, 10.0]];
        assert!(
            !is_axis_aligned_rect(&rot),
            "rotated quad is not axis-aligned"
        );
        // A degenerate zero-area "rect" (a line) is not a rect.
        let line = [[0.0, 5.0], [100.0, 5.0], [100.0, 5.0], [0.0, 5.0]];
        assert!(
            !is_axis_aligned_rect(&line),
            "zero-area shape is not a rect"
        );
        // Wrong point count.
        assert!(!is_axis_aligned_rect(&[[0.0, 0.0], [1.0, 1.0]]));
    }

    #[test]
    fn identity_is_content_not_pointer() {
        let bytes = bare_cff();
        let r1 = resource(bytes.clone());
        // A *distinct allocation* with identical content is the SAME key — this
        // is what makes the cache hit across independently compiled pages, where
        // each page's font program is a fresh `Arc`.
        let independent: Arc<[u8]> = Arc::from(&bytes[..]);
        assert_ne!(
            bytes.as_ptr(),
            independent.as_ptr(),
            "genuinely distinct allocations"
        );
        assert_eq!(
            FontProgramKey::for_resource(&r1),
            FontProgramKey::for_resource(&resource(independent))
        );
        // Different content -> different key.
        let mut other = bytes.to_vec();
        other[10] ^= 0xff;
        assert_ne!(
            FontProgramKey::for_resource(&r1),
            FontProgramKey::for_resource(&resource(Arc::from(other)))
        );
    }

    #[test]
    fn serves_across_independent_allocations() {
        // The cross-page mechanism: two resources with identical bytes but
        // distinct `Arc`s (as separate page compilations produce) map to one
        // key, so an entry inserted for the first is served for the second.
        let cache = SharedFontProgramCache::default();
        let first = resource(bare_cff());
        let second = resource(Arc::from(&bare_cff()[..]));
        assert_ne!(first.program.as_ptr(), second.program.as_ptr());
        let key1 = FontProgramKey::for_resource(&first);
        let key2 = FontProgramKey::for_resource(&second);
        assert_eq!(key1, key2, "content identity, not pointer");
        let prog = FontProgram::parse(bare_cff()).expect("parse");
        cache.insert(key1, prog.clone(), prog.retained_bytes());
        let (h0, _) = cache.stats();
        assert!(cache.get(&key2).is_some(), "distinct allocation is a hit");
        assert_eq!(cache.stats().0 - h0, 1);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn evicts_by_byte_budget() {
        // A budget below one program's charge forces the cache to bound itself:
        // a single entry is always kept (the just-inserted one), never grows.
        let cache = SharedFontProgramCache::new(1);
        let program = FontProgram::parse(bare_cff()).expect("parse");
        for i in 0..8u64 {
            // Distinct synthetic keys sharing one shard behavior; charge each
            // above the cap so eviction runs every insert.
            let key = FontProgramKey {
                h0: 0x1000 + i * 0x40,
                h1: i,
                len: 4096,
                face: 0,
            };
            cache.insert(key, program.clone(), 4096);
        }
        // Per-shard cap of 0 (1/8) keeps at most one entry per shard it touched.
        assert!(cache.len() <= SharedFontProgramCache::SHARDS);
    }

    #[test]
    fn evicts_the_least_recently_used_entry_first() {
        // Per-shard cap of two programs (8 shards x 2 x 4096). The keys share
        // the high 32 bits of `h0`, so they land in one shard.
        let cache = SharedFontProgramCache::new(8 * 2 * 4096);
        let program = FontProgram::parse(bare_cff()).expect("parse");
        let key = |i: u64| FontProgramKey {
            h0: (7u64 << 32) | i,
            h1: i,
            len: 4096,
            face: 0,
        };
        cache.insert(key(1), program.clone(), 4096);
        cache.insert(key(2), program.clone(), 4096);
        // Touch 1 so 2 becomes the oldest.
        assert!(cache.get(&key(1)).is_some());
        cache.insert(key(3), program.clone(), 4096);
        assert!(
            cache.get(&key(2)).is_none(),
            "the least recently used entry goes"
        );
        assert!(cache.get(&key(1)).is_some(), "the touched entry stays");
        assert!(cache.get(&key(3)).is_some(), "the new entry stays");
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn none_shared_cache_still_parses() {
        let res = resource(bare_cff());
        let p = resolve_program_bytes(&res, None).expect("parse without cache");
        assert!(p.benefits_from_parse_cache());
    }
}

#[cfg(test)]
mod glyph_cache_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::page_ir::{Color, FontId, FontResource, PlacedGlyph, ResourceKey};

    fn helvetica() -> Arc<[u8]> {
        Arc::from(crate::font::StandardFont::Helvetica.program_data())
    }

    fn font_key() -> FontProgramKey {
        FontProgramKey::for_resource(&FontResource {
            key: ResourceKey {
                object_number: 1,
                generation: 0,
                variant: 0,
            },
            program: helvetica(),
            face_index: 0,
            synthetic_shear: 0.0,
            synthetic_embolden_em: 0.0,
        })
    }

    fn base_key(glyph: u32) -> GlyphCacheKey {
        GlyphCacheKey {
            font: font_key(),
            glyph,
            la_bits: 0.01f64.to_bits(),
            ld_bits: (-0.01f64).to_bits(),
            ppem_bits: 0,
            sx: 0,
            sy: 0,
            hinted: false,
        }
    }

    fn nonempty_bitmap() -> Arc<GlyphBitmap> {
        Arc::new(GlyphBitmap {
            left: 0,
            top: -8,
            width: 6,
            height: 8,
            cov: vec![200u8; 6 * 8].into_boxed_slice(),
        })
    }

    #[test]
    fn hit_miss_and_stats() {
        let cache = SharedGlyphCache::default();
        let key = base_key(3);
        assert!(cache.get(&key).is_none(), "cold miss");
        cache.insert(key, nonempty_bitmap());
        assert_eq!(cache.len(), 1);
        let (h0, m0, i0) = cache.stats();
        let served = cache.get(&key).expect("served after insert");
        assert_eq!(served.width, 6);
        let (h1, m1, i1) = cache.stats();
        assert_eq!(h1 - h0, 1, "one hit");
        assert_eq!(m1, m0, "no new miss");
        assert_eq!(i1, i0, "no new insert");
    }

    #[test]
    fn key_distinct_for_hinting_and_transform() {
        let cache = SharedGlyphCache::default();
        let unhinted = base_key(5);
        cache.insert(unhinted, nonempty_bitmap());

        // Same glyph, different hinting state → distinct slot (a miss).
        let hinted = GlyphCacheKey {
            hinted: true,
            ..unhinted
        };
        assert!(cache.get(&hinted).is_none(), "hinting state is part of key");

        // Same glyph, different transform → distinct slot.
        let scaled = GlyphCacheKey {
            ld_bits: (-0.02f64).to_bits(),
            ..unhinted
        };
        assert!(cache.get(&scaled).is_none(), "transform is part of key");

        // Same glyph, different sub-pixel phase → distinct slot.
        let phased = GlyphCacheKey { sx: 2, ..unhinted };
        assert!(
            cache.get(&phased).is_none(),
            "sub-pixel phase is part of key"
        );

        // Different glyph index → distinct slot.
        let other = GlyphCacheKey {
            glyph: 6,
            ..unhinted
        };
        assert!(cache.get(&other).is_none(), "glyph id is part of key");

        // The original still hits.
        assert!(cache.get(&unhinted).is_some(), "original entry retained");
    }

    #[test]
    fn evicts_by_byte_budget() {
        // A tiny budget forces bounded residency: each shard keeps at most one
        // entry, so the total never exceeds the shard count regardless of inserts.
        let cache = SharedGlyphCache::new(1);
        for i in 0..64u32 {
            let key = GlyphCacheKey {
                glyph: i,
                ..base_key(0)
            };
            cache.insert(key, nonempty_bitmap());
        }
        assert!(
            cache.len() <= SharedGlyphCache::SHARDS,
            "bounded to one entry per shard, got {}",
            cache.len()
        );
        // Byte accounting stays under the (per-shard × shards) budget.
        assert!(cache.retained_bytes() <= SharedGlyphCache::SHARDS * nonempty_bitmap().charge());
    }

    fn empty_page(w: u32, h: u32) -> CpuPreparedPage {
        CpuPreparedPage {
            size: DeviceSize {
                width: w,
                height: h,
            },
            ops: Vec::new(),
            clips: Vec::new(),
            points: Vec::new(),
            subpaths: Vec::new(),
            codecs: crate::image::CodecRegistry::default(),
            decode_limits: crate::image::DecodeLimits::default(),
            hinting: crate::font::HintingPolicy::None,
            color_policy: crate::render_api::RenderColorPolicy::Original,
            diagnostics: RenderDiagnostics::default(),
            image_cache: None,
            decode_floor: None,
            sanity_extent: w.max(h) as f32,
            rows: (0, u32::MAX),
            op_extent: None,
            strip_decodes: None,
            #[cfg(feature = "profiling")]
            profile: std::cell::RefCell::new(crate::profiling::ProfileReport::new()),
            #[cfg(feature = "profiling")]
            decode_cache: None,
            #[cfg(feature = "profiling")]
            lower_prof: Default::default(),
        }
    }

    fn run_at(font_size: f64, transform: Matrix, gid: u32) -> GlyphRun {
        GlyphRun {
            font: FontId(0),
            font_size,
            transform,
            glyphs: Arc::from([PlacedGlyph {
                glyph: gid,
                x: 0.0,
                y: 0.0,
            }]),
            render_mode: 0,
        }
    }

    #[test]
    fn eligible_run_populates_then_hits() {
        let prog = FontProgram::parse(helvetica()).expect("parse helvetica");
        let gid = prog.gid_for_char('A').expect("gid for A");
        let cache = SharedGlyphCache::default();
        let mut raster = crate::render_cpu::raster::RasterKernel::default();
        let color = Color::from_rgb(0.0, 0.0, 0.0);
        // Small, axis-aligned (ppem = 40) → eligible.
        let run = run_at(40.0, Matrix::translate(20.0, 60.0), gid);

        let mut page = empty_page(200, 200);
        let handled = try_cached_glyph_run(
            &mut page,
            &run,
            &prog,
            Matrix::IDENTITY,
            color,
            1.0,
            None,
            crate::page_ir::BlendMode::Normal,
            &cache,
            font_key(),
            &mut raster,
        );
        assert!(handled.is_some(), "eligible run is handled, not fallback");
        assert!(handled.unwrap().is_some(), "produced device bounds");
        assert_eq!(page.ops.len(), 1, "emitted one glyph-run op");
        assert!(matches!(page.ops[0], PreparedOp::GlyphRun(_)));
        let (h0, _, i0) = cache.stats();
        assert_eq!(i0, 1, "one glyph inserted on the miss");

        // A second identical run hits the cache (no new insert).
        let mut page2 = empty_page(200, 200);
        try_cached_glyph_run(
            &mut page2,
            &run,
            &prog,
            Matrix::IDENTITY,
            color,
            1.0,
            None,
            crate::page_ir::BlendMode::Normal,
            &cache,
            font_key(),
            &mut raster,
        );
        let (h1, _, i1) = cache.stats();
        assert_eq!(i1, i0, "no new insert on repeat");
        assert_eq!(h1 - h0, 1, "second occurrence is a hit");
    }

    #[test]
    fn rotated_and_oversized_runs_are_ineligible() {
        let prog = FontProgram::parse(helvetica()).expect("parse helvetica");
        let gid = prog.gid_for_char('A').expect("gid");
        let cache = SharedGlyphCache::default();
        let mut raster = crate::render_cpu::raster::RasterKernel::default();
        let color = Color::from_rgb(0.0, 0.0, 0.0);

        // Rotated/skewed transform → escape hatch → fallback (None), nothing cached.
        let skew = Matrix {
            a: 1.0,
            b: 0.4,
            c: -0.4,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        };
        let mut page = empty_page(400, 400);
        let r = try_cached_glyph_run(
            &mut page,
            &run_at(40.0, skew, gid),
            &prog,
            Matrix::IDENTITY,
            color,
            1.0,
            None,
            crate::page_ir::BlendMode::Normal,
            &cache,
            font_key(),
            &mut raster,
        );
        assert!(r.is_none(), "rotated run is ineligible");
        assert!(page.ops.is_empty(), "no op emitted for a fallback run");

        // Oversized (ppem 400 > cap) → ineligible.
        let big = try_cached_glyph_run(
            &mut page,
            &run_at(400.0, Matrix::translate(10.0, 10.0), gid),
            &prog,
            Matrix::IDENTITY,
            color,
            1.0,
            None,
            crate::page_ir::BlendMode::Normal,
            &cache,
            font_key(),
            &mut raster,
        );
        assert!(big.is_none(), "oversized run is ineligible");
        assert_eq!(cache.stats().2, 0, "nothing inserted by ineligible runs");
    }

    #[test]
    fn rasterizes_real_outline_to_tight_bitmap() {
        let prog = FontProgram::parse(helvetica()).expect("parse");
        let gid = prog.gid_for_char('H').expect("gid for H");
        let outline = prog.outline(gid).expect("H has an outline");
        let upem = prog.units_per_em() as f64;
        // Unhinted device linear map at 100 px em, y-flipped (device y-down).
        let s = 100.0 / upem;
        let mut raster = crate::render_cpu::raster::RasterKernel::default();
        let bmp = rasterize_glyph_bitmap(
            &outline,
            |p| [(s * p[0] as f64) as f32, (-s * p[1] as f64) as f32],
            &mut raster,
        );
        assert!(bmp.width > 0 && bmp.height > 0, "H has a non-empty bitmap");
        assert!(
            (bmp.cov.len()) == (bmp.width * bmp.height) as usize,
            "coverage sized to bbox"
        );
        assert!(bmp.cov.iter().any(|&c| c > 0), "some coverage painted");
        // 'H' cap height is near the em; at 100 px em it should be tens of px.
        assert!(
            bmp.height >= 40 && bmp.height <= 120,
            "plausible H height: {}",
            bmp.height
        );
        // Top is above the baseline (negative, since y-down and origin at baseline).
        assert!(bmp.top < 0, "cap sits above the baseline: top={}", bmp.top);
    }

    #[test]
    fn empty_outline_yields_empty_bitmap() {
        let mut raster = crate::render_cpu::raster::RasterKernel::default();
        let outline = crate::font::Outline::default();
        let bmp = rasterize_glyph_bitmap(&outline, |p| p, &mut raster);
        assert_eq!(bmp.width, 0);
        assert!(
            place_glyph(bmp, (10, 10)).is_none(),
            "empty glyph places nothing"
        );
    }
}

#[cfg(test)]
mod image_cache_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::page_ir::{
        Color, ImageColorSpace, ImageIr, InterpolationMode, PageBounds, PageComplexity,
        PageFeatures, Rect, ResourceKey,
    };
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A tiny valid grayscale JPEG payload produced by the in-house encoder.
    fn jpeg_payload(seed: u8) -> Vec<u8> {
        jpeg_payload_sized(16, seed)
    }

    /// A `size`x`size` grayscale JPEG of high-frequency content, so a decode
    /// the codec reduces to 1/2, 1/4 or 1/8 scale differs from the full one.
    fn jpeg_payload_sized(size: u16, seed: u8) -> Vec<u8> {
        let px: Vec<u8> = (0..size as usize * size as usize)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect();
        crate::image::jpeg::encoder::write_jpeg(&px, size, size, false, 90, false).expect("encode")
    }

    fn dct_page(payload: Vec<u8>) -> CompiledPage {
        dct_page_sized(payload, 16)
    }

    /// A `size`x`size` user-space page whose only draw is a `size`x`size` DCT
    /// image filling it.
    fn dct_page_sized(payload: Vec<u8>, size: u32) -> CompiledPage {
        let extent = f64::from(size);
        let image = ImageIr {
            key: ResourceKey {
                object_number: 7,
                generation: 0,
                variant: 0,
            },
            width: size,
            height: size,
            is_stencil: false,
            interpolation: InterpolationMode::Nearest,
            soft_mask: None,
            bits_per_component: 8,
            color_space: ImageColorSpace::Gray,
            decode: None,
            samples: None,
            codec: Some(crate::page_ir::ImageCodecKind::Dct),
            codec_data: Some(payload.into()),
            codec_parms: None,
            smask: None,
            mask: None,
            smask_in_data: 0,
            lowering_degraded: false,
        };
        CompiledPage {
            schema_version: crate::page_ir::IR_SCHEMA_VERSION,
            bounds: PageBounds {
                crop: Rect {
                    x0: 0.0,
                    y0: 0.0,
                    x1: extent,
                    y1: extent,
                },
                rotate: 0,
            },
            content_bounds: None,
            operations: Arc::from([
                DisplayOp::ConcatTransform(Matrix::scale(extent, extent)),
                DisplayOp::DrawImage {
                    image: crate::page_ir::ImageId(0),
                    paint: crate::page_ir::PaintId(0),
                    transform: Matrix::IDENTITY,
                    alpha: 1.0,
                    blend: crate::page_ir::BlendMode::Normal,
                },
            ]),
            paths: Arc::from([]),
            paints: Arc::from([Paint::Solid(Color::BLACK)]),
            stroke_styles: Arc::from([]),
            glyph_runs: Arc::from([]),
            fonts: Arc::from([]),
            images: Arc::from([image]),
            masks: Arc::from([]),
            groups: Arc::from([]),
            shadings: Arc::from([]),
            tilings: Arc::from([]),
            features: PageFeatures::IMAGES,
            complexity: PageComplexity::default(),
        }
    }

    fn registry() -> crate::image::CodecRegistry {
        crate::image::CodecRegistry::new([
            Arc::new(crate::image::JpegCodec) as Arc<dyn crate::image::ImageCodec>,
            Arc::new(crate::image::JpxCodec::default()),
        ])
    }

    fn cache_key_for_shard(shard: usize) -> ImageCacheKey {
        ImageCacheKey {
            h0: (shard as u64) << 32,
            h1: shard as u64,
            len: 1,
            codec: 0,
            width: 1,
            height: 1,
            bpc: 8,
            is_mask: false,
            want_alpha: false,
            space: None,
            scale: DecodeScaleKey::Level(0),
            parms: 0,
        }
    }

    fn cached_samples(sample_bytes: usize, alpha_bytes: usize) -> CodecSamples {
        CodecSamples {
            samples: Arc::from(vec![7; sample_bytes]),
            width: sample_bytes as u32,
            height: 1,
            bpc: 8,
            color_space: ImageColorSpace::Gray,
            format: crate::image::DecodedFormat::Gray8,
            alpha: (alpha_bytes != 0).then(|| Arc::from(vec![11; alpha_bytes])),
        }
    }

    fn lower_page(page: &CompiledPage, cache: Option<&Arc<SharedImageCache>>) -> CpuPreparedPage {
        lower_page_at(page, 1.0, 16, cache)
    }

    /// Lower `page` at `scale` device pixels per user unit onto a square
    /// `device`-pixel surface: the draw size a viewer zoom or one of a processor's
    /// per-page render products would request.
    fn lower_page_at(
        page: &CompiledPage,
        scale: f64,
        device: u32,
        cache: Option<&Arc<SharedImageCache>>,
    ) -> CpuPreparedPage {
        lower_with_codecs(page, scale, device, &registry(), cache)
    }

    fn lower_with_codecs(
        page: &CompiledPage,
        scale: f64,
        device: u32,
        codecs: &crate::image::CodecRegistry,
        cache: Option<&Arc<SharedImageCache>>,
    ) -> CpuPreparedPage {
        lower_with_floor(page, scale, device, codecs, None, cache)
    }

    /// As [`lower_with_codecs`], with an image decode floor at `reference`
    /// device pixels per user unit (the page scale of the reference raster).
    fn lower_with_floor(
        page: &CompiledPage,
        scale: f64,
        device: u32,
        codecs: &crate::image::CodecRegistry,
        reference: Option<f64>,
        cache: Option<&Arc<SharedImageCache>>,
    ) -> CpuPreparedPage {
        let base = Matrix::scale(scale, scale);
        lower_impl(
            page,
            base,
            DeviceSize {
                width: device,
                height: device,
            },
            codecs,
            &crate::image::DecodeLimits::default(),
            crate::font::HintingPolicy::None,
            crate::render_api::RenderColorPolicy::Original,
            None,
            None,
            None,
            cache,
            reference.and_then(|r| decode_floor_map(base, Matrix::scale(r, r))),
            false,
            None,
            #[cfg(feature = "profiling")]
            None,
            #[cfg(feature = "profiling")]
            true,
        )
    }

    fn render_pixels(prepared: &CpuPreparedPage) -> Vec<u8> {
        let mut surface = crate::render_cpu::surface::Surface::new(
            prepared.size.width as usize,
            prepared.size.height as usize,
            crate::render_api::Background::White,
        );
        let mut ctx = crate::render_cpu::exec::CpuWorkerContext::new();
        let mut stats = crate::render_cpu::stats::RenderStats::default();
        crate::render_cpu::exec::execute(prepared, &mut surface, &mut ctx, &mut stats);
        let (_stride, pixels) =
            surface.into_output(crate::render_api::OutputFormat::Rgba8PremultipliedSrgb);
        pixels.to_vec()
    }

    fn prepared_samples(prepared: &CpuPreparedPage) -> Arc<[u8]> {
        prepared
            .ops
            .iter()
            .find_map(|op| match op {
                PreparedOp::Image(img) => Some(img.samples.clone()),
                _ => None,
            })
            .expect("an image op was lowered")
    }

    /// The A2 gate: rendering with the cache (cold and warm) is byte-identical
    /// to rendering without it.
    #[test]
    fn cache_on_off_renders_byte_identical() {
        let page = dct_page(jpeg_payload(3));
        let cache = Arc::new(SharedImageCache::default());

        let uncached = lower_page(&page, None);
        let cold = lower_page(&page, Some(&cache));
        let warm = lower_page(&page, Some(&cache));

        assert_eq!(cache.stats(), (1, 1, 1), "miss+insert then hit");
        assert_eq!(
            prepared_samples(&uncached),
            prepared_samples(&cold),
            "cold cache decode matches uncached decode"
        );
        assert_eq!(
            prepared_samples(&cold),
            prepared_samples(&warm),
            "warm hit serves the identical payload"
        );
        let base = render_pixels(&uncached);
        assert_eq!(base, render_pixels(&cold), "cache-off vs cache-cold pixels");
        assert_eq!(base, render_pixels(&warm), "cache-off vs cache-warm pixels");
    }

    fn decoded_size(prepared: &CpuPreparedPage) -> (u32, u32) {
        let image = prepared_image(prepared);
        (image.width, image.height)
    }

    /// Output must not depend on render history. The DCT codec decodes a
    /// minified draw at 1/2, 1/4 or 1/8 scale, so a cache that kept one decode
    /// per payload whatever the draw size let a page's first render fix the
    /// JPEG resolution of every later render through the same backend: a
    /// thumbnail (or a processor's analysis render) followed by a full-size render
    /// magnified the thumbnail's decode.
    #[test]
    fn reduced_dct_decode_never_serves_a_larger_draw() {
        let page = dct_page_sized(jpeg_payload_sized(64, 5), 64);
        let shared = Arc::new(SharedImageCache::default());

        // A 16-pixel footprint decodes the 64x64 JPEG at 1/4 scale.
        let thumbnail = lower_page_at(&page, 0.25, 16, Some(&shared));
        assert_eq!(decoded_size(&thumbnail), (16, 16), "reduced decode");

        let after_thumbnail = lower_page_at(&page, 1.0, 64, Some(&shared));
        let fresh = lower_page_at(&page, 1.0, 64, Some(&Arc::new(SharedImageCache::default())));
        let uncached = lower_page_at(&page, 1.0, 64, None);
        assert_eq!(decoded_size(&fresh), (64, 64), "full-size decode");
        assert_eq!(prepared_samples(&fresh), prepared_samples(&uncached));

        assert_eq!(
            decoded_size(&after_thumbnail),
            (64, 64),
            "the thumbnail's reduced decode served the full-size draw"
        );
        assert_eq!(prepared_samples(&after_thumbnail), prepared_samples(&fresh));
        assert_eq!(
            render_pixels(&after_thumbnail),
            render_pixels(&fresh),
            "full-size pixels depend on what was rendered before"
        );
    }

    /// Draws whose footprints the codec serves at the same DCT scale share
    /// one decode, and each scale gets its own entry: the key is the scale
    /// the codec picks, not the raw footprint, so a viewer zooming between
    /// nearby sizes keeps hitting.
    #[test]
    fn dct_draws_share_one_entry_per_decode_scale() {
        let page = dct_page_sized(jpeg_payload_sized(64, 9), 64);
        let cache = Arc::new(SharedImageCache::default());

        // 20 and 30 device pixels both decode at 1/2 scale...
        let a = lower_page_at(&page, 20.0 / 64.0, 20, Some(&cache));
        let b = lower_page_at(&page, 30.0 / 64.0, 30, Some(&cache));
        assert_eq!(cache.stats(), (1, 1, 1), "miss+insert then hit");
        assert_eq!(decoded_size(&a), (32, 32));
        assert!(Arc::ptr_eq(&prepared_samples(&a), &prepared_samples(&b)));

        // ...while 48 and 64 both need the full-size decode.
        let c = lower_page_at(&page, 48.0 / 64.0, 48, Some(&cache));
        let d = lower_page_at(&page, 1.0, 64, Some(&cache));
        assert_eq!(cache.stats(), (2, 2, 2), "a new scale is a new entry");
        assert_eq!(decoded_size(&d), (64, 64));
        assert!(Arc::ptr_eq(&prepared_samples(&c), &prepared_samples(&d)));
        assert_eq!(cache.len(), 2);
    }

    /// JPX entries are keyed by the wavelet level the decode drops: a
    /// thumbnail's reduced decode never serves the full-size draw, and two
    /// footprints that drop the same level share one decode.
    #[test]
    fn jpx_draws_are_keyed_by_the_decoded_wavelet_level() {
        let size = 64u32;
        let src: Vec<u8> = (0..size * size).map(|i| (i * 31 % 251) as u8).collect();
        let image = jp2lam::Image::from_gray_bytes(size, size, &src).expect("gray image");
        let options = jp2lam::EncodeOptions {
            quality: 100,
            ..Default::default()
        };
        let mut page = dct_page_sized(jp2lam::encode(&image, &options).expect("encode"), size);
        let mut jpx = page.images[0].clone();
        jpx.codec = Some(crate::page_ir::ImageCodecKind::Jpx);
        page.images = Arc::from([jpx]);
        let shared = Arc::new(SharedImageCache::default());

        let thumbnail = lower_page_at(&page, 0.25, 16, Some(&shared));
        assert_eq!(decoded_size(&thumbnail), (16, 16), "two levels dropped");
        let full = lower_page_at(&page, 1.0, 64, Some(&shared));
        let fresh = lower_page_at(&page, 1.0, 64, Some(&Arc::new(SharedImageCache::default())));
        assert_eq!(decoded_size(&fresh), (64, 64));
        assert_eq!(prepared_samples(&full), prepared_samples(&fresh));
        assert_eq!(render_pixels(&full), render_pixels(&fresh));
        assert_eq!(shared.stats(), (0, 2, 2));

        // 20 and 30 device pixels both drop one level (32x32).
        let a = lower_page_at(&page, 20.0 / 64.0, 20, Some(&shared));
        let b = lower_page_at(&page, 30.0 / 64.0, 30, Some(&shared));
        assert_eq!(decoded_size(&a), (32, 32));
        assert!(Arc::ptr_eq(&prepared_samples(&a), &prepared_samples(&b)));
        assert_eq!(shared.stats(), (1, 3, 3));
    }

    /// Returns a flat raster of the declared size and counts its decodes.
    fn flat_decode(
        decodes: &AtomicUsize,
        descriptor: &crate::image::ImageDescriptor,
    ) -> Result<crate::image::DecodedImage, crate::image::ImageError> {
        decodes.fetch_add(1, Ordering::Relaxed);
        let (width, height) = (descriptor.width, descriptor.height);
        Ok(crate::image::DecodedImage {
            width,
            height,
            format: crate::image::DecodedFormat::Gray8,
            stride: width as usize,
            data: Arc::from(vec![128u8; width as usize * height as usize]),
        })
    }

    /// A page rendered in strips lowers an image once per strip it crosses.
    /// With nothing to remember the decode (no image cache, or one that
    /// refuses the entry) the codec would run once per strip; the render's
    /// own holder makes it once per render, and lets go of the decode as
    /// soon as the strips have passed the draw's last row.
    #[test]
    fn a_draw_crossing_strips_is_decoded_once_and_released_after_its_last_row() {
        let page = dct_page_sized(jpeg_payload_sized(64, 3), 64);
        for hold in [true, false] {
            let codec = Arc::new(FixedScaleCodec::default());
            let codecs = crate::image::CodecRegistry::new([
                Arc::clone(&codec) as Arc<dyn crate::image::ImageCodec>
            ]);
            let decodes = Arc::new(StripDecodes::default());
            let mut extents = OpExtents::default();
            // The image covers rows 0..64 of a taller page: three strips
            // cross it, the fourth is below it.
            for (first, end) in [(0u32, 24u32), (24, 48), (48, 72), (72, 96)] {
                let mut flush = |_: &CpuPreparedPage, _: &[u32]| true;
                let mut sink = LowerSink {
                    chunk_bytes: usize::MAX,
                    image_chunk_bytes: usize::MAX,
                    rows: (first, end),
                    extents: Some(&mut extents),
                    decodes: hold.then(|| Arc::clone(&decodes)),
                    flush: &mut flush,
                };
                let prepared = lower_impl(
                    &page,
                    // The page's top edge at device row 0, one pixel a unit.
                    Matrix {
                        a: 1.0,
                        b: 0.0,
                        c: 0.0,
                        d: 1.0,
                        e: 0.0,
                        f: 0.0,
                    },
                    DeviceSize {
                        width: 64,
                        height: 96,
                    },
                    &codecs,
                    &crate::image::DecodeLimits::default(),
                    crate::font::HintingPolicy::None,
                    crate::render_api::RenderColorPolicy::Original,
                    None,
                    None,
                    None,
                    None,
                    None,
                    false,
                    Some(&mut sink),
                    #[cfg(feature = "profiling")]
                    None,
                    #[cfg(feature = "profiling")]
                    true,
                );
                let drawn = prepared
                    .ops
                    .iter()
                    .any(|op| matches!(op, PreparedOp::Image(_)));
                assert_eq!(drawn, first < 64, "strip {first}..{end}");
                decodes.release_through(end);
                // Held while a later strip still draws it, then dropped.
                assert_eq!(
                    decodes.len(),
                    usize::from(hold && end < 64),
                    "strip {first}..{end}"
                );
            }
            assert_eq!(
                codec.decodes.load(Ordering::Relaxed),
                if hold { 1 } else { 3 },
                "hold={hold}"
            );
        }
    }

    /// An injected DCT codec that, like JBIG2 and CCITT, never scales and says
    /// so: level 0 for every footprint.
    #[derive(Debug, Default)]
    struct FixedScaleCodec {
        decodes: AtomicUsize,
    }

    impl crate::image::ImageCodec for FixedScaleCodec {
        fn filter(&self) -> crate::image::StreamFilter {
            crate::image::StreamFilter::DctDecode
        }
        fn decode(
            &self,
            _data: &[u8],
            descriptor: &crate::image::ImageDescriptor,
            _params: &crate::image::DecodeParameters,
            _limits: &crate::image::DecodeLimits,
        ) -> Result<crate::image::DecodedImage, crate::image::ImageError> {
            flat_decode(&self.decodes, descriptor)
        }
        fn reduction_level(
            &self,
            _data: &[u8],
            _descriptor: &crate::image::ImageDescriptor,
            _params: &crate::image::DecodeParameters,
            _limits: &crate::image::DecodeLimits,
        ) -> Option<u8> {
            Some(0)
        }
    }

    /// An injected DCT codec that keeps the trait's default: no level known.
    #[derive(Debug, Default)]
    struct UnknownScaleCodec {
        decodes: AtomicUsize,
    }

    impl crate::image::ImageCodec for UnknownScaleCodec {
        fn filter(&self) -> crate::image::StreamFilter {
            crate::image::StreamFilter::DctDecode
        }
        fn decode(
            &self,
            _data: &[u8],
            descriptor: &crate::image::ImageDescriptor,
            _params: &crate::image::DecodeParameters,
            _limits: &crate::image::DecodeLimits,
        ) -> Result<crate::image::DecodedImage, crate::image::ImageError> {
            flat_decode(&self.decodes, descriptor)
        }
    }

    /// A codec that reports level 0 for every footprint decodes a page drawn
    /// at several sizes once. One that cannot report a level is keyed by the
    /// footprint itself: exact, at one decode per draw size.
    #[test]
    fn the_reported_level_decides_sharing_across_draw_sizes() {
        let page = dct_page_sized(jpeg_payload_sized(64, 1), 64);
        let draw = |codecs: &crate::image::CodecRegistry, cache: &Arc<SharedImageCache>| {
            for device in [16u32, 32, 64, 16] {
                lower_with_codecs(&page, f64::from(device) / 64.0, device, codecs, Some(cache));
            }
        };

        let fixed = Arc::new(FixedScaleCodec::default());
        let cache = Arc::new(SharedImageCache::default());
        draw(
            &crate::image::CodecRegistry::new([fixed.clone() as Arc<dyn crate::image::ImageCodec>]),
            &cache,
        );
        assert_eq!(fixed.decodes.load(Ordering::Relaxed), 1);
        assert_eq!(cache.stats(), (3, 1, 1));

        let unknown = Arc::new(UnknownScaleCodec::default());
        let cache = Arc::new(SharedImageCache::default());
        draw(
            &crate::image::CodecRegistry::new([
                unknown.clone() as Arc<dyn crate::image::ImageCodec>
            ]),
            &cache,
        );
        assert_eq!(unknown.decodes.load(Ordering::Relaxed), 3);
        assert_eq!(cache.stats(), (1, 3, 3), "only the repeated size hits");
    }

    /// B6: the codec hint is the placed image's extent along its *own* axes
    /// (width along the image's x axis, height along its y axis), not the
    /// device-axis bounding box. Equal for axis-aligned placements; a quarter
    /// turn used to hand the codec a swapped (height, width) pair.
    #[test]
    fn codec_target_size_reads_image_axes() {
        assert_eq!(
            codec_target_size(Matrix::scale(100.0, 50.0)),
            Some((100, 50))
        );
        assert_eq!(
            codec_target_size(Matrix::scale(100.0, -50.0)),
            Some((100, 50))
        );
        let moved = Matrix::scale(100.0, 50.0).then(Matrix::translate(37.25, -12.5));
        assert_eq!(codec_target_size(moved), Some((100, 50)));
        // Width axis to device (0, 50), height axis to device (-100, 0).
        let quarter = Matrix {
            a: 0.0,
            b: 50.0,
            c: -100.0,
            d: 0.0,
            e: 300.0,
            f: 0.0,
        };
        assert_eq!(codec_target_size(quarter), Some((50, 100)));
        let three_quarter = Matrix {
            a: 0.0,
            b: -50.0,
            c: 100.0,
            d: 0.0,
            e: 0.0,
            f: 400.0,
        };
        assert_eq!(codec_target_size(three_quarter), Some((50, 100)));
        // A rotation's per-axis extent is its own projected box: 45 degrees
        // of a 100-unit side spans 100 * sqrt(2) along both device axes.
        let r = std::f64::consts::FRAC_1_SQRT_2 * 100.0;
        let diag = Matrix {
            a: r,
            b: r,
            c: -r,
            d: r,
            e: 0.0,
            f: 0.0,
        };
        assert_eq!(codec_target_size(diag), Some((142, 142)));
        // The decode floor composes on the image axes too: a quarter-turn
        // reference at twice the size raises both axes of the upright draw.
        let draw = Matrix::scale(16.0, 8.0);
        let floor = decode_floor_map(
            Matrix::IDENTITY,
            Matrix {
                a: 0.0,
                b: 2.0,
                c: -2.0,
                d: 0.0,
                e: 0.0,
                f: 0.0,
            },
        );
        assert_eq!(decode_target_size(draw, floor), Some((32, 16)));
        let turned = Matrix {
            a: 0.0,
            b: 16.0,
            c: -8.0,
            d: 0.0,
            e: 0.0,
            f: 0.0,
        };
        assert_eq!(decode_target_size(turned, None), Some((16, 8)));
    }

    /// A decode floor raises a draw's footprint hint to the reference raster's,
    /// on each axis, and never lowers it; translation plays no part.
    #[test]
    fn decode_floor_raises_the_hint_to_the_reference_footprint() {
        let draw = Matrix::scale(16.0, 16.0);
        assert_eq!(decode_target_size(draw, None), Some((16, 16)));
        let to_double = decode_floor_map(
            Matrix::scale(0.25, 0.25).then(Matrix::translate(5.0, 7.0)),
            Matrix::scale(0.5, 0.5),
        )
        .expect("invertible base");
        assert_eq!((to_double.e, to_double.f), (0.0, 0.0));
        assert_eq!(decode_target_size(draw, Some(to_double)), Some((32, 32)));
        let to_half = decode_floor_map(Matrix::IDENTITY, Matrix::scale(0.5, 0.5));
        assert_eq!(
            decode_target_size(draw, to_half),
            Some((16, 16)),
            "never lowered"
        );
        let skewed = decode_floor_map(Matrix::IDENTITY, Matrix::scale(2.0, 0.5));
        assert_eq!(decode_target_size(draw, skewed), Some((32, 16)), "per axis");
        assert_eq!(
            decode_floor_map(Matrix::scale(0.0, 1.0), Matrix::IDENTITY),
            None
        );
        assert_eq!(
            decode_target_size(Matrix::scale(0.0, 16.0), Some(to_double)),
            None,
            "a degenerate draw keeps the full-resolution hint"
        );
    }

    /// Products of one page that share a decode floor decode each image once:
    /// a 16-px "analysis" render and a 32-px "base" render with the base as
    /// reference both select the base's DCT scale, where without the floor
    /// they would decode the JPEG at 16x16 and at 32x32.
    #[test]
    fn decode_floor_shares_one_decode_between_products() {
        let page = dct_page_sized(jpeg_payload_sized(64, 11), 64);
        let codecs = registry();
        assert_eq!(
            decoded_size(&lower_with_floor(&page, 0.25, 16, &codecs, None, None)),
            (16, 16),
            "the analysis draw alone decodes at 1/4 scale"
        );

        let cache = Arc::new(SharedImageCache::default());
        let analysis = lower_with_floor(&page, 0.25, 16, &codecs, Some(0.5), Some(&cache));
        let base = lower_with_floor(&page, 0.5, 32, &codecs, Some(0.5), Some(&cache));
        assert_eq!(cache.stats(), (1, 1, 1), "one decode, then a hit");
        assert_eq!(decoded_size(&analysis), (32, 32));
        assert!(Arc::ptr_eq(
            &prepared_samples(&analysis),
            &prepared_samples(&base)
        ));
        // The base render is what it was without the floor.
        let unfloored = lower_with_floor(&page, 0.5, 32, &codecs, None, None);
        assert_eq!(render_pixels(&base), render_pixels(&unfloored));
    }

    /// The floor is a rendering policy, not a cache effect: a floored render
    /// paints the same pixels with no cache, first in a fresh cache, and after
    /// other renders of the page at other sizes have filled the cache.
    #[test]
    fn decode_floor_output_depends_on_the_request_alone() {
        let page = dct_page_sized(jpeg_payload_sized(64, 12), 64);
        let codecs = registry();
        let analysis = |cache: Option<&Arc<SharedImageCache>>| {
            render_pixels(&lower_with_floor(
                &page,
                0.25,
                16,
                &codecs,
                Some(0.5),
                cache,
            ))
        };
        let uncached = analysis(None);
        let fresh = Arc::new(SharedImageCache::default());
        assert_eq!(analysis(Some(&fresh)), uncached);

        let warm = Arc::new(SharedImageCache::default());
        for (scale, device) in [(1.0, 64), (0.125, 8), (0.5, 32)] {
            lower_with_floor(&page, scale, device, &codecs, None, Some(&warm));
        }
        assert_eq!(analysis(Some(&warm)), uncached);
    }

    /// A draw larger than the reference keeps its own resolution: a 2x
    /// region render under the base's floor decodes at full size, as its own
    /// footprint requires, in an entry of its own.
    #[test]
    fn decode_floor_never_lowers_a_larger_draw() {
        let page = dct_page_sized(jpeg_payload_sized(64, 13), 64);
        let codecs = registry();
        let cache = Arc::new(SharedImageCache::default());
        let base = lower_with_floor(&page, 0.5, 32, &codecs, Some(0.5), Some(&cache));
        let region = lower_with_floor(&page, 1.0, 64, &codecs, Some(0.5), Some(&cache));
        assert_eq!(decoded_size(&base), (32, 32));
        assert_eq!(decoded_size(&region), (64, 64));
        assert_eq!(cache.stats(), (0, 2, 2));
        let unfloored = lower_with_floor(&page, 1.0, 64, &codecs, None, None);
        assert_eq!(render_pixels(&region), render_pixels(&unfloored));
    }

    /// A JPX stand-in whose output depends on the declared colour space, as
    /// `JpxCodec`'s does: under an `/Indexed` family it returns the raw index
    /// plane (bypassing a container palette), otherwise the expanded RGB.
    #[derive(Debug, Default)]
    struct SpaceAwareJpxCodec {
        decodes: AtomicUsize,
    }

    impl crate::image::ImageCodec for SpaceAwareJpxCodec {
        fn filter(&self) -> crate::image::StreamFilter {
            crate::image::StreamFilter::Jpx
        }
        fn decode(
            &self,
            _data: &[u8],
            descriptor: &crate::image::ImageDescriptor,
            _params: &crate::image::DecodeParameters,
            _limits: &crate::image::DecodeLimits,
        ) -> Result<crate::image::DecodedImage, crate::image::ImageError> {
            self.decodes.fetch_add(1, Ordering::Relaxed);
            let indexed = descriptor
                .color_space
                .as_ref()
                .is_some_and(|cs| cs.family == crate::color::ColorSpaceFamily::Indexed);
            let (format, channels) = if indexed {
                (crate::image::DecodedFormat::Gray8, 1)
            } else {
                (crate::image::DecodedFormat::Rgb8, 3)
            };
            let (width, height) = (descriptor.width, descriptor.height);
            let len = width as usize * height as usize * channels;
            Ok(crate::image::DecodedImage {
                width,
                height,
                format,
                stride: width as usize * channels,
                data: Arc::from((0..len).map(|i| (i * 7 % 251) as u8).collect::<Vec<u8>>()),
            })
        }
        fn reduction_level(
            &self,
            _data: &[u8],
            _descriptor: &crate::image::ImageDescriptor,
            _params: &crate::image::DecodeParameters,
            _limits: &crate::image::DecodeLimits,
        ) -> Option<u8> {
            Some(0)
        }
    }

    /// The declared colour space is part of a decode's identity: one JPX
    /// payload drawn under `/Indexed` and under `/DeviceRGB` decodes to
    /// different rasters, so a cache shared by both draws must keep both and
    /// serve each the raster an uncached render would decode.
    #[test]
    fn declared_colour_space_is_part_of_the_decode_identity() {
        let mut indexed = dct_page_sized(b"one JPX payload, two dictionaries".to_vec(), 16);
        let mut image = indexed.images[0].clone();
        image.codec = Some(crate::page_ir::ImageCodecKind::Jpx);
        image.color_space = ImageColorSpace::Indexed {
            base: Box::new(ImageColorSpace::Rgb),
            hival: 255,
            lookup: Arc::from((0..768).map(|i| (i * 13 % 256) as u8).collect::<Vec<u8>>()),
        };
        indexed.images = Arc::from([image.clone()]);
        let mut rgb = indexed.clone();
        image.color_space = ImageColorSpace::Rgb;
        rgb.images = Arc::from([image]);

        let codec = Arc::new(SpaceAwareJpxCodec::default());
        let codecs =
            crate::image::CodecRegistry::new([codec.clone() as Arc<dyn crate::image::ImageCodec>]);
        let lower = |page: &CompiledPage, cache: Option<&Arc<SharedImageCache>>| {
            lower_with_codecs(page, 1.0, 16, &codecs, cache)
        };
        let cache = Arc::new(SharedImageCache::default());
        let indexed_cached = lower(&indexed, Some(&cache));
        let rgb_cached = lower(&rgb, Some(&cache));
        assert_eq!(
            codec.decodes.load(Ordering::Relaxed),
            2,
            "one decode per declared colour space"
        );
        for (cached, page) in [(&indexed_cached, &indexed), (&rgb_cached, &rgb)] {
            let uncached = lower(page, None);
            assert_eq!(
                prepared_image(cached).color_space,
                prepared_image(&uncached).color_space
            );
            assert_eq!(prepared_samples(cached), prepared_samples(&uncached));
            assert_eq!(render_pixels(cached), render_pixels(&uncached));
        }
    }

    /// A 16×16 Indexed page: 4-bit samples over an RGB palette of `lookup`.
    fn indexed_page(lookup: Vec<u8>, decode: Option<[f32; 2]>) -> CompiledPage {
        let mut page = dct_page(jpeg_payload(0));
        let mut image = page.images[0].clone();
        image.bits_per_component = 4;
        image.color_space = ImageColorSpace::Indexed {
            base: Box::new(ImageColorSpace::Rgb),
            hival: 15,
            lookup: Arc::from(lookup),
        };
        image.decode = decode.map(|d| Arc::from(vec![d]));
        image.samples = Some(Arc::from(
            (0..16 * 8)
                .map(|i| (i as u8).wrapping_mul(37))
                .collect::<Vec<u8>>(),
        ));
        image.codec = None;
        image.codec_data = None;
        page.images = Arc::from([image]);
        page
    }

    fn prepared_image(prepared: &CpuPreparedPage) -> &crate::render_cpu::image::PreparedImage {
        prepared
            .ops
            .iter()
            .find_map(|op| match op {
                PreparedOp::Image(img) => Some(&**img),
                _ => None,
            })
            .expect("an image op was lowered")
    }

    /// Indexed images are expanded at lowering behind the content-keyed cache:
    /// the lowered image is the expansion `paint_image` performs (RGB8, no
    /// `/Decode`, no LUT), a second lowering of the same bytes is a hit that
    /// shares the payload, a different palette or `/Decode` is a different
    /// entry, and the pixels match the uncached lowering and the draw-time
    /// expansion of the original.
    #[test]
    fn indexed_promotion_is_cached_by_content_and_renders_identically() {
        let lookup: Vec<u8> = (0..48u8).map(|i| i.wrapping_mul(53)).collect();
        let page = indexed_page(lookup.clone(), None);
        let cache = Arc::new(SharedImageCache::default());

        let uncached = lower_page(&page, None);
        let cold = lower_page(&page, Some(&cache));
        let warm = lower_page(&page, Some(&cache));
        assert_eq!(cache.stats(), (1, 1, 1), "miss+insert then hit");
        let img = prepared_image(&cold);
        assert_eq!(img.color_space, ImageColorSpace::Rgb);
        assert_eq!(
            (img.bpc, img.decode.is_none(), img.sample_lut.is_none()),
            (8, true, true)
        );
        assert!(Arc::ptr_eq(&img.samples, &prepared_image(&warm).samples));
        assert_eq!(prepared_samples(&uncached), prepared_samples(&cold));

        // The draw-time expansion of the original Indexed image.
        let mut original = img.clone();
        let ir = &page.images[0];
        original.color_space = ir.color_space.clone();
        original.bpc = 4;
        original.samples = ir.samples.clone().unwrap();
        original.sample_lut =
            crate::render_cpu::image::build_sample_lut(4, &ir.color_space, None, false);
        let expanded = original.indexed_promoted_to_rgb8().expect("eligible");
        assert_eq!(expanded.samples, img.samples);

        let base = render_pixels(&uncached);
        assert_eq!(base, render_pixels(&cold));
        assert_eq!(base, render_pixels(&warm));

        // Same samples, another palette; then the first palette under /Decode.
        let mut other = lookup.clone();
        other[3] ^= 0xff;
        let repaletted = lower_page(&indexed_page(other, None), Some(&cache));
        let decoded = lower_page(&indexed_page(lookup, Some([15.0, 0.0])), Some(&cache));
        assert_eq!(cache.len(), 3, "palette and /Decode are part of the key");
        assert_ne!(prepared_samples(&repaletted), prepared_samples(&cold));
        assert_ne!(prepared_samples(&decoded), prepared_samples(&cold));
    }

    /// A 16-bit raw image of the given family, drawn under `placement`.
    fn sixteen_bit_page(space: ImageColorSpace, comps: usize, placement: Matrix) -> CompiledPage {
        let mut page = dct_page(jpeg_payload(0));
        let mut image = page.images[0].clone();
        image.bits_per_component = 16;
        image.color_space = space;
        image.width = 16;
        image.height = 8;
        let n = 16 * 8 * comps;
        let mut samples = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = ((i as u32).wrapping_mul(2_654_435_761u32) >> 8) as u16;
            samples.extend_from_slice(&v.to_be_bytes());
        }
        image.samples = Some(Arc::from(samples));
        image.codec = None;
        image.codec_data = None;
        page.images = Arc::from([image]);
        page.operations = Arc::from([
            DisplayOp::ConcatTransform(placement),
            DisplayOp::DrawImage {
                image: crate::page_ir::ImageId(0),
                paint: crate::page_ir::PaintId(0),
                transform: Matrix::IDENTITY,
                alpha: 1.0,
                blend: crate::page_ir::BlendMode::Normal,
            },
        ]);
        page
    }

    /// 16-bit Gray/RGB/CMYK images promote to cached RGB8 where that cannot
    /// change the output: whole-pixel axis-aligned placements (the promoted
    /// render equals the generic render of the original 16-bit image byte for
    /// byte) and rotated ones. An unmasked opaque image on a fractional
    /// axis-aligned placement keeps the generic body, so its border ring is
    /// unchanged.
    /// Put `ir`'s own 16-bit samples back on every image op in `ops`.
    fn restore_original_samples(ops: &mut [PreparedOp], ir: &crate::page_ir::ImageIr) {
        for op in ops {
            if let PreparedOp::Image(img) = op {
                **img = crate::render_cpu::image::PreparedImage {
                    bpc: 16,
                    color_space: ir.color_space.clone(),
                    samples: ir.samples.clone().unwrap(),
                    ..(**img).clone()
                };
            }
        }
    }

    #[test]
    fn sixteen_bit_device_images_promote_only_where_the_ring_is_unchanged() {
        let whole = Matrix {
            a: 12.0,
            b: 0.0,
            c: 0.0,
            d: 12.0,
            e: 2.0,
            f: 3.0,
        };
        let fractional = Matrix {
            a: 11.5,
            b: 0.0,
            c: 0.0,
            d: 12.0,
            e: 2.25,
            f: 3.0,
        };
        let rotated = Matrix {
            a: 8.0,
            b: 5.0,
            c: -5.0,
            d: 8.0,
            e: 6.0,
            f: 1.0,
        };
        for (space, comps) in [
            (ImageColorSpace::Gray, 1usize),
            (ImageColorSpace::Rgb, 3),
            (ImageColorSpace::Cmyk, 4),
        ] {
            for (name, placement, promoted) in [
                ("whole", whole, true),
                ("fractional", fractional, false),
                ("rotated", rotated, true),
            ] {
                let page = sixteen_bit_page(space.clone(), comps, placement);
                let cache = Arc::new(SharedImageCache::default());
                let mut lowered = lower_page(&page, Some(&cache));
                let img = prepared_image(&lowered);
                assert_eq!(img.bpc == 8, promoted, "{space:?} {name}");
                let got = render_pixels(&lowered);
                // Reference: the same draw with the original 16-bit samples.
                restore_original_samples(&mut lowered.ops, &page.images[0]);
                assert_eq!(prepared_image(&lowered).bpc, 16);
                assert_eq!(got, render_pixels(&lowered), "{space:?} {name}");
                if promoted {
                    // A second lowering hits the promotion cache.
                    let again = lower_page(&page, Some(&cache));
                    assert_eq!(prepared_image(&again).bpc, 8);
                    assert_eq!(cache.stats().2, 1, "{space:?} {name}: one promotion hit");
                }
            }
        }
    }

    #[test]
    fn dct_nearest_hint_uses_continuous_tone_magnification_smoothing() {
        let prepared = lower_page(&dct_page(jpeg_payload(17)), None);
        let interpolation = prepared.ops.iter().find_map(|op| match op {
            PreparedOp::Image(image) => Some(image.interpolation),
            _ => None,
        });
        assert_eq!(
            interpolation,
            Some(InterpolationMode::Bilinear),
            "JPEG scans follow PDFium/MuPDF's magnification policy"
        );
    }

    /// Distinct payloads must not collide, and the LRU must bound residency.
    #[test]
    fn distinct_payloads_get_distinct_entries_and_lru_bounds_bytes() {
        let cache = Arc::new(SharedImageCache::default());
        let page_a = dct_page(jpeg_payload(3));
        let page_b = dct_page(jpeg_payload(200));
        let a = prepared_samples(&lower_page(&page_a, Some(&cache)));
        let b = prepared_samples(&lower_page(&page_b, Some(&cache)));
        assert_ne!(a, b, "different payloads decode differently");
        assert_eq!(cache.len(), 2);

        // A cache with a tiny budget stays bounded under repeated inserts.
        let tiny = Arc::new(SharedImageCache::new(SharedImageCache::SHARDS * 512));
        for seed in 0..32u8 {
            let _ = lower_page(&dct_page(jpeg_payload(seed)), Some(&tiny));
        }
        assert!(
            tiny.retained_bytes() <= SharedImageCache::SHARDS * 512,
            "retained {} bytes exceeds budget",
            tiny.retained_bytes()
        );
    }

    #[test]
    fn oversized_entries_and_alpha_cannot_escape_the_hard_cache_bound() {
        let total = SharedImageCache::SHARDS * 1024;
        let cache = SharedImageCache::new(total);

        // Each ordinary entry fits its shard and the sum stays at the global
        // budget. Distinct h0 high words place one entry in each shard.
        for shard in 0..SharedImageCache::SHARDS {
            cache.insert(cache_key_for_shard(shard), cached_samples(512, 0));
        }
        assert!(cache.retained_bytes() <= total);

        // An entry larger than one eighth of the budget still belongs in the
        // cache; only the global total is a hard limit.
        let scan_cache = SharedImageCache::new(total);
        scan_cache.insert(cache_key_for_shard(0), cached_samples(2048, 0));
        assert_eq!(scan_cache.len(), 1);
        assert!(scan_cache.retained_bytes() <= total);

        // Alpha is physical retained storage and participates in admission.
        // Without alpha accounting this entry would fit a 1 KiB cache.
        let alpha_cache = SharedImageCache::new(1024);
        alpha_cache.insert(cache_key_for_shard(0), cached_samples(512, 768));
        assert_eq!(alpha_cache.len(), 0);
        assert_eq!(alpha_cache.retained_bytes(), 0);

        // One giant entry must not survive merely because it is alone.
        let empty = SharedImageCache::new(total);
        empty.insert(cache_key_for_shard(0), cached_samples(total * 2, 0));
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.retained_bytes(), 0);
    }

    #[test]
    fn concurrent_misses_have_one_producer_and_share_its_result() {
        let workers = 8;
        let cache = Arc::new(SharedImageCache::default());
        let start = Arc::new(Barrier::new(workers));
        let producers = Arc::new(AtomicUsize::new(0));
        let key = cache_key_for_shard(0);
        let threads: Vec<_> = (0..workers)
            .map(|_| {
                let cache = Arc::clone(&cache);
                let start = Arc::clone(&start);
                let producers = Arc::clone(&producers);
                std::thread::spawn(move || {
                    start.wait();
                    match cache.probe(key) {
                        ImageCacheProbe::Hit(decoded) => decoded,
                        ImageCacheProbe::Leader(flight) => {
                            producers.fetch_add(1, Ordering::Relaxed);
                            let decoded = cached_samples(4096, 1024);
                            flight.complete(&decoded);
                            decoded
                        }
                    }
                })
            })
            .collect();

        let decoded: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect();
        assert_eq!(producers.load(Ordering::Relaxed), 1);
        for other in &decoded[1..] {
            assert!(Arc::ptr_eq(&decoded[0].samples, &other.samples));
            assert!(Arc::ptr_eq(
                decoded[0].alpha.as_ref().unwrap(),
                other.alpha.as_ref().unwrap()
            ));
        }
    }

    #[test]
    #[allow(
        clippy::panic,
        reason = "the test deliberately unwinds a producer to verify RAII wakeup"
    )]
    fn failed_cancelled_or_panicked_producer_wakes_and_allows_retry() {
        let cache = Arc::new(SharedImageCache::default());
        let key = cache_key_for_shard(0);

        let ImageCacheProbe::Leader(cancelled) = cache.probe(key) else {
            panic!("cold cache must elect a producer");
        };

        let waiter_cache = Arc::clone(&cache);
        let (waiting, waiter_is_ready) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            waiting.send(()).unwrap();
            let ImageCacheProbe::Leader(retry) = waiter_cache.probe(key) else {
                panic!("a failed producer has no cached result");
            };
            drop(retry);
        });
        waiter_is_ready.recv().unwrap();
        // The map and producer own two references. A third proves the waiter
        // cloned the same flight and entered its wait path before cancellation.
        while Arc::strong_count(&cancelled.flight) < 3 {
            std::thread::yield_now();
        }
        drop(cancelled);
        waiter.join().unwrap();

        let decode_error: Result<(), ()> = (|| {
            let ImageCacheProbe::Leader(_guard) = cache.probe(key) else {
                return Ok(());
            };
            Err(())
        })();
        assert_eq!(decode_error, Err(()));
        let ImageCacheProbe::Leader(error_retry) = cache.probe(key) else {
            panic!("a codec error must permit retry");
        };
        drop(error_retry);

        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ImageCacheProbe::Leader(_guard) = cache.probe(key) else {
                panic!("cold cache must elect a producer");
            };
            panic!("synthetic codec panic");
        }));
        assert!(unwind.is_err());
        assert!(matches!(cache.probe(key), ImageCacheProbe::Leader(_)));
    }

    #[test]
    fn promoted_codec_image_retains_only_single_rgb8_entry_in_cache() {
        let size = 16u32;
        let payload = jpeg_payload_sized(size as u16, 42);
        let mut page = dct_page_sized(payload, size);
        let mut lookup = Vec::with_capacity(256 * 3);
        for i in 0..=255u8 {
            lookup.extend_from_slice(&[i, 255 - i, i / 2]);
        }
        let mut img = page.images[0].clone();
        img.color_space = ImageColorSpace::Indexed {
            base: Box::new(ImageColorSpace::Rgb),
            hival: 255,
            lookup: Arc::from(lookup),
        };
        page.images = Arc::from([img]);

        let uncached = lower_page_at(&page, 1.0, size, None);
        let cache = Arc::new(SharedImageCache::default());
        let first = lower_page_at(&page, 1.0, size, Some(&cache));
        let expected_single_entry =
            (size * size * 3) as usize + std::mem::size_of::<ImageCacheEntry>() + 64;
        assert_eq!(
            cache.retained_bytes(),
            expected_single_entry,
            "cache must hold only the 3 B/px RGB8 promotion, not raw + promoted"
        );
        assert_eq!(cache.stats(), (0, 1, 1));

        let second = lower_page_at(&page, 1.0, size, Some(&cache));
        assert_eq!(
            cache.stats(),
            (1, 1, 1),
            "second draw hits pre-decode promotion key without decoding or hashing raw samples"
        );
        assert_eq!(cache.retained_bytes(), expected_single_entry);
        assert_eq!(render_pixels(&first), render_pixels(&uncached));
        assert_eq!(render_pixels(&second), render_pixels(&uncached));
    }

    fn shade_prepared_image_rows(
        prepared: &CpuPreparedPage,
        surface: &mut crate::render_cpu::surface::Surface,
        y0: u32,
        y1: u32,
        dev_dim: u32,
        expected_size: Option<(u32, u32)>,
        max_expected_height: Option<u32>,
    ) {
        for op in &prepared.ops {
            let PreparedOp::Image(image) = op else {
                continue;
            };
            if let Some(expected) = expected_size {
                assert_eq!((image.width, image.height), expected);
            }
            if let Some(limit) = max_expected_height {
                assert!(
                    image.height < limit,
                    "expected cropped decode height < {limit}, got {}",
                    image.height
                );
            }
            shade_one_image_rows(image, surface, y0, y1, dev_dim);
        }
    }

    fn shade_one_image_rows(
        image: &crate::render_cpu::image::PreparedImage,
        surface: &mut crate::render_cpu::surface::Surface,
        y0: u32,
        y1: u32,
        dev_dim: u32,
    ) {
        for y in y0..y1 {
            let row = surface.row_mut(y as usize);
            for x in 0..dev_dim {
                if let Some(rgba) = image.shade(f64::from(x) + 0.5, f64::from(y) + 0.5) {
                    let off = x as usize * 4;
                    row[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }
    }

    #[test]
    fn striped_jpx_sub75_region_bypasses_caches_and_matches_full_decode_pixels() {
        use crate::render_api::Background;
        use crate::render_cpu::surface::Surface;

        let size = 64u32;
        let mut rgb = Vec::with_capacity((size * size * 3) as usize);
        for y in 0..size {
            for x in 0..size {
                rgb.push(((x * 4 + y) & 0xff) as u8);
                rgb.push(((y * 4 + x * 2) & 0xff) as u8);
                rgb.push((((x ^ y) * 3) & 0xff) as u8);
            }
        }
        let img = jp2lam::Image::from_rgb_bytes(size, size, &rgb).expect("rgb");
        let encoded = jp2lam::encode(
            &img,
            &jp2lam::EncodeOptions {
                rate_control: Some(jp2lam::RateControl::Lossless),
                ..Default::default()
            },
        )
        .expect("encode jpx");

        let mut page = dct_page_sized(encoded, size);
        let mut jpx = page.images[0].clone();
        jpx.codec = Some(crate::page_ir::ImageCodecKind::Jpx);
        jpx.color_space = ImageColorSpace::Rgb;
        page.images = Arc::from([jpx]);

        let codecs = crate::image::CodecRegistry::new([
            Arc::new(crate::image::JpxCodec::default()) as Arc<dyn crate::image::ImageCodec>
        ]);

        // Test 1:1 (64x64) and magnified bilinear (96x96) and minified (32x32)
        for dev_dim in [64u32, 96u32, 32u32] {
            let scale = f64::from(dev_dim) / f64::from(size);
            let full_prepared = lower_impl(
                &page,
                Matrix {
                    a: scale,
                    b: 0.0,
                    c: 0.0,
                    d: scale,
                    e: 0.0,
                    f: 0.0,
                },
                DeviceSize {
                    width: dev_dim,
                    height: dev_dim,
                },
                &codecs,
                &crate::image::DecodeLimits::default(),
                crate::font::HintingPolicy::None,
                crate::render_api::RenderColorPolicy::Original,
                None,
                None,
                None,
                None,
                None,
                false,
                None,
                #[cfg(feature = "profiling")]
                None,
                #[cfg(feature = "profiling")]
                false,
            );
            let mut full_surface = Surface::new(dev_dim as usize, dev_dim as usize, Background::White);
            shade_prepared_image_rows(
                &full_prepared,
                &mut full_surface,
                0,
                dev_dim,
                dev_dim,
                None,
                None,
            );

            // Render in 16-row strips (< 75% per strip) with SharedImageCache + StripDecodes
            let cache = Arc::new(SharedImageCache::default());
            let decodes = Arc::new(StripDecodes::default());
            let mut extents = OpExtents::default();
            let strip_h = 16u32;
            let mut first = 0u32;
            let mut strip_surface =
                Surface::new(dev_dim as usize, dev_dim as usize, Background::White);
            while first < dev_dim {
                let end = (first + strip_h).min(dev_dim);
                let mut flush = |_: &CpuPreparedPage, _: &[u32]| true;
                let mut sink = LowerSink {
                    chunk_bytes: usize::MAX,
                    image_chunk_bytes: usize::MAX,
                    rows: (first, end),
                    extents: Some(&mut extents),
                    decodes: Some(Arc::clone(&decodes)),
                    flush: &mut flush,
                };
                let strip_prepared = lower_impl(
                    &page,
                    Matrix {
                        a: scale,
                        b: 0.0,
                        c: 0.0,
                        d: scale,
                        e: 0.0,
                        f: 0.0,
                    },
                    DeviceSize {
                        width: dev_dim,
                        height: dev_dim,
                    },
                    &codecs,
                    &crate::image::DecodeLimits::default(),
                    crate::font::HintingPolicy::None,
                    crate::render_api::RenderColorPolicy::Original,
                    None,
                    None,
                    None,
                    Some(&cache),
                    None,
                    false,
                    Some(&mut sink),
                    #[cfg(feature = "profiling")]
                    None,
                    #[cfg(feature = "profiling")]
                    false,
                );
                assert_eq!(
                    cache.len(),
                    0,
                    "cropped strip decode must NEVER populate SharedImageCache (dev_dim={dev_dim})"
                );
                assert_eq!(
                    decodes.len(),
                    0,
                    "cropped strip decode must NEVER populate StripDecodes (dev_dim={dev_dim})"
                );
                shade_prepared_image_rows(
                    &strip_prepared,
                    &mut strip_surface,
                    first,
                    end,
                    dev_dim,
                    None,
                    Some(size),
                );
                first = end;
            }
            for y in 0..dev_dim as usize {
                assert_eq!(
                    strip_surface.local_row(y),
                    full_surface.local_row(y),
                    "strip row {y} differs from full decode (dev_dim={dev_dim})"
                );
            }
        }
    }

    #[test]
    fn striped_jpx_descriptor_dimension_mismatch_falls_back_to_full_decode() {
        use crate::render_api::Background;
        use crate::render_cpu::surface::Surface;

        let real_size = 64u32;
        let declared_size = 128u32;
        let mut rgb = Vec::with_capacity((real_size * real_size * 3) as usize);
        for y in 0..real_size {
            for x in 0..real_size {
                rgb.push(((x * 4 + y) & 0xff) as u8);
                rgb.push(((y * 4 + x * 2) & 0xff) as u8);
                rgb.push((((x ^ y) * 3) & 0xff) as u8);
            }
        }
        let img = jp2lam::Image::from_rgb_bytes(real_size, real_size, &rgb).expect("rgb");
        let encoded = jp2lam::encode(
            &img,
            &jp2lam::EncodeOptions {
                rate_control: Some(jp2lam::RateControl::Lossless),
                ..Default::default()
            },
        )
        .expect("encode jpx");

        // Malformed PDF declares 128x128 while codestream SIZ is 64x64.
        let mut page = dct_page_sized(encoded, declared_size);
        let mut jpx = page.images[0].clone();
        jpx.codec = Some(crate::page_ir::ImageCodecKind::Jpx);
        jpx.color_space = ImageColorSpace::Rgb;
        page.images = Arc::from([jpx]);

        let codecs = crate::image::CodecRegistry::new([
            Arc::new(crate::image::JpxCodec::default()) as Arc<dyn crate::image::ImageCodec>
        ]);
        let dev_dim = 64u32;
        let scale = f64::from(dev_dim) / f64::from(declared_size);

        let full_prepared = lower_impl(
            &page,
            Matrix {
                a: scale,
                b: 0.0,
                c: 0.0,
                d: scale,
                e: 0.0,
                f: 0.0,
            },
            DeviceSize {
                width: dev_dim,
                height: dev_dim,
            },
            &codecs,
            &crate::image::DecodeLimits::default(),
            crate::font::HintingPolicy::None,
            crate::render_api::RenderColorPolicy::Original,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            #[cfg(feature = "profiling")]
            None,
            #[cfg(feature = "profiling")]
            false,
        );
        let mut full_surface = Surface::new(dev_dim as usize, dev_dim as usize, Background::White);
        shade_prepared_image_rows(
            &full_prepared,
            &mut full_surface,
            0,
            dev_dim,
            dev_dim,
            Some((real_size, real_size)),
            None,
        );

        let decodes = Arc::new(StripDecodes::default());
        let mut extents = OpExtents::default();
        let mut strip_surface = Surface::new(dev_dim as usize, dev_dim as usize, Background::White);
        let mut first = 0u32;
        while first < dev_dim {
            let end = (first + 16).min(dev_dim);
            let mut flush = |_: &CpuPreparedPage, _: &[u32]| true;
            let mut sink = LowerSink {
                chunk_bytes: usize::MAX,
                image_chunk_bytes: usize::MAX,
                rows: (first, end),
                extents: Some(&mut extents),
                decodes: Some(Arc::clone(&decodes)),
                flush: &mut flush,
            };
            let strip_prepared = lower_impl(
                &page,
                Matrix {
                    a: scale,
                    b: 0.0,
                    c: 0.0,
                    d: scale,
                    e: 0.0,
                    f: 0.0,
                },
                DeviceSize {
                    width: dev_dim,
                    height: dev_dim,
                },
                &codecs,
                &crate::image::DecodeLimits::default(),
                crate::font::HintingPolicy::None,
                crate::render_api::RenderColorPolicy::Original,
                None,
                None,
                None,
                None,
                None,
                false,
                Some(&mut sink),
                #[cfg(feature = "profiling")]
                None,
                #[cfg(feature = "profiling")]
                false,
            );
            shade_prepared_image_rows(
                &strip_prepared,
                &mut strip_surface,
                first,
                end,
                dev_dim,
                Some((real_size, real_size)),
                None,
            );
            first = end;
        }
        for y in 0..dev_dim as usize {
            assert_eq!(strip_surface.local_row(y), full_surface.local_row(y));
        }
    }

    #[test]
    fn shared_image_cache_negative_caches_corrupt_and_limit_failures() {
        let cache = SharedImageCache::new(0); // works even when positive cache budget is 0
        let key = cache_key_for_shard(0);
        let tight = crate::image::DecodeLimits {
            max_pixels: 1000,
            max_output_bytes: 4000,
            max_working_bytes: 8000,
            ..crate::image::DecodeLimits::default()
        };
        let looser = crate::image::DecodeLimits {
            max_pixels: 2000,
            max_output_bytes: 4000,
            max_working_bytes: 8000,
            ..crate::image::DecodeLimits::default()
        };

        // Limit failure hits at equal/tighter limits, misses when limits relax.
        cache.insert_failed(key, &tight, Arc::from("too large"), true);
        assert_eq!(
            cache
                .get_failed(&key, &tight)
                .map(|(r, l)| (r.to_string(), l)),
            Some(("too large".to_owned(), true))
        );
        assert!(cache.get_failed(&key, &looser).is_none());

        // Deterministic corrupt failure hits regardless of limits, and clears on `clear()`.
        let corrupt_key = cache_key_for_shard(1);
        cache.insert_failed(corrupt_key, &tight, Arc::from("corrupt stream"), false);
        assert_eq!(
            cache
                .get_failed(&corrupt_key, &looser)
                .map(|(r, l)| (r.to_string(), l)),
            Some(("corrupt stream".to_owned(), false))
        );
        cache.clear();
        assert!(cache.get_failed(&corrupt_key, &looser).is_none());
    }
}
