use std::sync::atomic::{AtomicU64, Ordering};

pub static TOTAL_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub static EMPTY_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub static MQ_SYMBOLS: AtomicU64 = AtomicU64::new(0);
pub static CLEANUP_PASSES: AtomicU64 = AtomicU64::new(0);
pub static SP_PASSES: AtomicU64 = AtomicU64::new(0);
pub static MR_PASSES: AtomicU64 = AtomicU64::new(0);
pub static TOTAL_PASS_BYTES: AtomicU64 = AtomicU64::new(0);
pub static TILE_SAMPLE_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);
pub static DWT_COEFFICIENT_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);
pub static DWT_SCRATCH_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);
pub static CODEBLOCK_WORKER_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);
pub static ENCODED_STORE_MEMORY_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);
pub static ENCODED_STORE_SPILLED_BYTES: AtomicU64 = AtomicU64::new(0);
pub static RD_METADATA_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);
pub static PACKET_HEADER_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);
pub static OUTPUT_BUFFER_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);

/// One-pass wavefront allocator counters.
///
/// All fields are aggregate per-run statistics recorded by `allocate`.
/// `max_rejected_passes` is the largest per-block gap between the passes the
/// cursor generated and the passes it retained (at most one plane's worth).
#[cfg(feature = "counters")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WavefrontStats {
    pub total_blocks: u64,
    pub active_blocks: u64,
    pub selected_blocks: u64,
    pub full_passes: u64,
    pub generated_passes: u64,
    pub retained_passes: u64,
    pub generated_scans: u64,
    pub retained_scans: u64,
    pub full_scans: u64,
    pub max_rejected_passes: u64,
    pub flushes: u64,
    pub packet_finalizations: u64,
    pub store_blocks: u64,
}

pub static WAVEFRONT_REQUESTS: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_TOTAL_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_ACTIVE_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_SELECTED_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_FULL_PASSES: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_GENERATED_PASSES: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_RETAINED_PASSES: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_GENERATED_SCANS: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_RETAINED_SCANS: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_FULL_SCANS: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_MAX_REJECTED_PASSES: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_FLUSHES: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_PACKET_FINALIZATIONS: AtomicU64 = AtomicU64::new(0);
pub static WAVEFRONT_STORE_BLOCKS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "counters")]
fn add(counter: &AtomicU64, value: u64) {
    counter.fetch_add(value, Ordering::Relaxed);
}

#[cfg(feature = "counters")]
pub(crate) fn record_wavefront(stats: WavefrontStats) {
    add(&WAVEFRONT_TOTAL_BLOCKS, stats.total_blocks);
    add(&WAVEFRONT_ACTIVE_BLOCKS, stats.active_blocks);
    add(&WAVEFRONT_SELECTED_BLOCKS, stats.selected_blocks);
    add(&WAVEFRONT_FULL_PASSES, stats.full_passes);
    add(&WAVEFRONT_GENERATED_PASSES, stats.generated_passes);
    add(&WAVEFRONT_RETAINED_PASSES, stats.retained_passes);
    add(&WAVEFRONT_GENERATED_SCANS, stats.generated_scans);
    add(&WAVEFRONT_RETAINED_SCANS, stats.retained_scans);
    add(&WAVEFRONT_FULL_SCANS, stats.full_scans);
    record_peak(
        &WAVEFRONT_MAX_REJECTED_PASSES,
        usize::try_from(stats.max_rejected_passes).unwrap_or(usize::MAX),
    );
    add(&WAVEFRONT_FLUSHES, stats.flushes);
    add(&WAVEFRONT_PACKET_FINALIZATIONS, stats.packet_finalizations);
    add(&WAVEFRONT_STORE_BLOCKS, stats.store_blocks);
}

#[cfg(feature = "counters")]
pub(crate) fn record_wavefront_request() {
    add(&WAVEFRONT_REQUESTS, 1);
}

#[cfg(feature = "counters")]
pub(crate) fn record_wavefront_flush() {
    add(&WAVEFRONT_FLUSHES, 1);
}

#[cfg(feature = "counters")]
pub(crate) fn record_wavefront_packet_finalization() {
    add(&WAVEFRONT_PACKET_FINALIZATIONS, 1);
}

/// Fold a wavefront run into the shared Tier-1 aggregate counters.
///
/// Pass counts are the passes the cursors actually generated (including a
/// plane's uncommitted endpoints, which were MQ-coded); `final_bytes` is the
/// retained selection's body length, matching the stream that is emitted.
#[cfg(feature = "counters")]
pub(crate) fn record_wavefront_tier1(
    blocks: u64,
    empty_blocks: u64,
    cleanup_passes: u64,
    sp_passes: u64,
    mr_passes: u64,
    final_bytes: u64,
) {
    add(&TOTAL_BLOCKS, blocks);
    add(&EMPTY_BLOCKS, empty_blocks);
    add(&CLEANUP_PASSES, cleanup_passes);
    add(&SP_PASSES, sp_passes);
    add(&MR_PASSES, mr_passes);
    add(&TOTAL_PASS_BYTES, final_bytes);
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryCounterSnapshot {
    pub tile_sample_bytes_peak: u64,
    pub dwt_coefficient_bytes_peak: u64,
    pub dwt_scratch_bytes_peak: u64,
    pub codeblock_worker_bytes_peak: u64,
    pub encoded_store_memory_bytes_peak: u64,
    pub encoded_store_spilled_bytes: u64,
    pub rd_metadata_bytes_peak: u64,
    pub packet_header_bytes_peak: u64,
    pub output_buffer_bytes_peak: u64,
}

fn record_peak(counter: &AtomicU64, bytes: usize) {
    counter.fetch_max(bytes as u64, Ordering::Relaxed);
}

pub(crate) fn record_tile_samples(bytes: usize) {
    record_peak(&TILE_SAMPLE_BYTES_PEAK, bytes);
}

pub(crate) fn record_dwt_coefficients(bytes: usize) {
    record_peak(&DWT_COEFFICIENT_BYTES_PEAK, bytes);
}

pub(crate) fn record_dwt_scratch(bytes: usize) {
    record_peak(&DWT_SCRATCH_BYTES_PEAK, bytes);
}

pub(crate) fn record_codeblock_worker(bytes: usize) {
    record_peak(&CODEBLOCK_WORKER_BYTES_PEAK, bytes);
}

pub(crate) fn record_encoded_store(memory_bytes: usize, spilled_bytes: u64) {
    record_peak(&ENCODED_STORE_MEMORY_BYTES_PEAK, memory_bytes);
    ENCODED_STORE_SPILLED_BYTES.store(spilled_bytes, Ordering::Relaxed);
}

pub(crate) fn record_rd_metadata(bytes: usize) {
    record_peak(&RD_METADATA_BYTES_PEAK, bytes);
}

pub(crate) fn record_packet_header(bytes: usize) {
    record_peak(&PACKET_HEADER_BYTES_PEAK, bytes);
}

pub(crate) fn record_output_buffer(bytes: usize) {
    record_peak(&OUTPUT_BUFFER_BYTES_PEAK, bytes);
}

pub fn memory_snapshot() -> MemoryCounterSnapshot {
    MemoryCounterSnapshot {
        tile_sample_bytes_peak: TILE_SAMPLE_BYTES_PEAK.load(Ordering::Relaxed),
        dwt_coefficient_bytes_peak: DWT_COEFFICIENT_BYTES_PEAK.load(Ordering::Relaxed),
        dwt_scratch_bytes_peak: DWT_SCRATCH_BYTES_PEAK.load(Ordering::Relaxed),
        codeblock_worker_bytes_peak: CODEBLOCK_WORKER_BYTES_PEAK.load(Ordering::Relaxed),
        encoded_store_memory_bytes_peak: ENCODED_STORE_MEMORY_BYTES_PEAK.load(Ordering::Relaxed),
        encoded_store_spilled_bytes: ENCODED_STORE_SPILLED_BYTES.load(Ordering::Relaxed),
        rd_metadata_bytes_peak: RD_METADATA_BYTES_PEAK.load(Ordering::Relaxed),
        packet_header_bytes_peak: PACKET_HEADER_BYTES_PEAK.load(Ordering::Relaxed),
        output_buffer_bytes_peak: OUTPUT_BUFFER_BYTES_PEAK.load(Ordering::Relaxed),
    }
}

pub fn reset() {
    TOTAL_BLOCKS.store(0, Ordering::Relaxed);
    EMPTY_BLOCKS.store(0, Ordering::Relaxed);
    MQ_SYMBOLS.store(0, Ordering::Relaxed);
    CLEANUP_PASSES.store(0, Ordering::Relaxed);
    SP_PASSES.store(0, Ordering::Relaxed);
    MR_PASSES.store(0, Ordering::Relaxed);
    TOTAL_PASS_BYTES.store(0, Ordering::Relaxed);
    TILE_SAMPLE_BYTES_PEAK.store(0, Ordering::Relaxed);
    DWT_COEFFICIENT_BYTES_PEAK.store(0, Ordering::Relaxed);
    DWT_SCRATCH_BYTES_PEAK.store(0, Ordering::Relaxed);
    CODEBLOCK_WORKER_BYTES_PEAK.store(0, Ordering::Relaxed);
    ENCODED_STORE_MEMORY_BYTES_PEAK.store(0, Ordering::Relaxed);
    ENCODED_STORE_SPILLED_BYTES.store(0, Ordering::Relaxed);
    RD_METADATA_BYTES_PEAK.store(0, Ordering::Relaxed);
    PACKET_HEADER_BYTES_PEAK.store(0, Ordering::Relaxed);
    OUTPUT_BUFFER_BYTES_PEAK.store(0, Ordering::Relaxed);
    WAVEFRONT_REQUESTS.store(0, Ordering::Relaxed);
    WAVEFRONT_TOTAL_BLOCKS.store(0, Ordering::Relaxed);
    WAVEFRONT_ACTIVE_BLOCKS.store(0, Ordering::Relaxed);
    WAVEFRONT_SELECTED_BLOCKS.store(0, Ordering::Relaxed);
    WAVEFRONT_FULL_PASSES.store(0, Ordering::Relaxed);
    WAVEFRONT_GENERATED_PASSES.store(0, Ordering::Relaxed);
    WAVEFRONT_RETAINED_PASSES.store(0, Ordering::Relaxed);
    WAVEFRONT_GENERATED_SCANS.store(0, Ordering::Relaxed);
    WAVEFRONT_RETAINED_SCANS.store(0, Ordering::Relaxed);
    WAVEFRONT_FULL_SCANS.store(0, Ordering::Relaxed);
    WAVEFRONT_MAX_REJECTED_PASSES.store(0, Ordering::Relaxed);
    WAVEFRONT_FLUSHES.store(0, Ordering::Relaxed);
    WAVEFRONT_PACKET_FINALIZATIONS.store(0, Ordering::Relaxed);
    WAVEFRONT_STORE_BLOCKS.store(0, Ordering::Relaxed);
}

pub fn print() {
    let total = TOTAL_BLOCKS.load(Ordering::Relaxed);
    let empty = EMPTY_BLOCKS.load(Ordering::Relaxed);
    let mq = MQ_SYMBOLS.load(Ordering::Relaxed);
    let cl = CLEANUP_PASSES.load(Ordering::Relaxed);
    let sp = SP_PASSES.load(Ordering::Relaxed);
    let mr = MR_PASSES.load(Ordering::Relaxed);
    let bytes = TOTAL_PASS_BYTES.load(Ordering::Relaxed);

    let total_passes = cl.saturating_add(sp).saturating_add(mr);

    println!("\n=== Tier-1 Counters ===");
    println!(
        "  Blocks: total={} empty={} ({:.1}%)",
        total,
        empty,
        if total > 0 {
            100.0 * empty as f64 / total as f64
        } else {
            0.0
        }
    );
    println!(
        "  Passes: cleanup={} SP={} MR={} (total={})",
        cl, sp, mr, total_passes
    );
    println!(
        "  MQ symbols: {} ({:.1} per block, {:.1} per pass)",
        mq,
        if total > 0 {
            mq as f64 / total as f64
        } else {
            0.0
        },
        if total_passes > 0 {
            mq as f64 / total_passes as f64
        } else {
            0.0
        }
    );
    println!(
        "  Bytes: {} (avg {:.1} per pass)",
        bytes,
        if total_passes > 0 {
            bytes as f64 / total_passes as f64
        } else {
            0.0
        }
    );
    println!("  Memory stages: {:?}", memory_snapshot());
    println!("\n=== Wavefront Counters ===");
    println!(
        "  Requests: {}  blocks: total={} active={} selected={}",
        WAVEFRONT_REQUESTS.load(Ordering::Relaxed),
        WAVEFRONT_TOTAL_BLOCKS.load(Ordering::Relaxed),
        WAVEFRONT_ACTIVE_BLOCKS.load(Ordering::Relaxed),
        WAVEFRONT_SELECTED_BLOCKS.load(Ordering::Relaxed),
    );
    println!(
        "  Passes: full={} generated={} retained={}",
        WAVEFRONT_FULL_PASSES.load(Ordering::Relaxed),
        WAVEFRONT_GENERATED_PASSES.load(Ordering::Relaxed),
        WAVEFRONT_RETAINED_PASSES.load(Ordering::Relaxed),
    );
    println!(
        "  Scans: full={} generated={} retained={}",
        WAVEFRONT_FULL_SCANS.load(Ordering::Relaxed),
        WAVEFRONT_GENERATED_SCANS.load(Ordering::Relaxed),
        WAVEFRONT_RETAINED_SCANS.load(Ordering::Relaxed),
    );
    println!(
        "  Max rejected passes/block: {}  flushes={} packet finalizations={} store blocks={}",
        WAVEFRONT_MAX_REJECTED_PASSES.load(Ordering::Relaxed),
        WAVEFRONT_FLUSHES.load(Ordering::Relaxed),
        WAVEFRONT_PACKET_FINALIZATIONS.load(Ordering::Relaxed),
        WAVEFRONT_STORE_BLOCKS.load(Ordering::Relaxed),
    );
}
