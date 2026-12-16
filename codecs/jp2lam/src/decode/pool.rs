//! Bounded, thread-safe pool of reusable coefficient and synthesis planes.
//!
//! Large JPEG 2000 decodes allocate multi-megabyte `f32` (irreversible 9/7) or
//! `i32` (reversible 5/3) subband planes per component. Above the system
//! allocator's heap threshold (~128–512 KiB), fresh allocations and drops go
//! directly to OS virtual-memory mappings (`VirtualAlloc`/`VirtualFree`,
//! `mmap`/`munmap`), paying kernel lock, soft-fault, and cross-core TLB
//! shootdown overhead on every image.
//!
//! [`Jp2BufferPool`] parks finished planes under a hard byte ceiling so
//! repeated decodes — whether on one [`super::Jp2Decoder`] or across worker
//! threads sharing a renderer session — reuse resident user-space memory and
//! release it deterministically when the pool or session is cleared or dropped.

use std::sync::Mutex;

/// Default maximum bytes retained in an idle [`Jp2BufferPool`] (192 MiB).
///
/// Sized to hold the working subband planes and coarse-level scratch of a
/// high-resolution colour page without evicting resident allocations back to
/// the OS allocator mid-decode.
pub const DEFAULT_DECODE_BUFFER_POOL_BYTES: usize = 192 * 1024 * 1024;

/// Minimum buffer capacity (in 4-byte elements = 64 KiB) eligible for pooling.
/// Smaller buffers stay in the thread-local small-block heap without touching
/// the pool lock or bucket table.
const MIN_POOLED_ELEMENTS: usize = 16 * 1024;

/// Maximum distinct geometric size-class buckets kept at once so a
/// long-lived pool moving across unrelated image geometries evicts stale sizes
/// even before reaching `cap_bytes`.
const MAX_POOL_BUCKETS: usize = 24;

#[inline]
fn vec_byte_capacity(buf: &Vec<u32>) -> usize {
    buf.capacity().saturating_mul(std::mem::size_of::<u32>())
}

/// Geometric ~12.5% size-class bucket for `cap`.
#[inline]
fn bucket_key(cap: usize) -> u16 {
    if cap == 0 {
        return 0;
    }
    let msb = usize::BITS - 1 - cap.leading_zeros();
    let sub_bin = (cap >> msb.saturating_sub(3)) & 0x7;
    ((msb as u16) << 3) | (sub_bin as u16)
}

#[inline]
fn f32_vec_into_u32(buf: Vec<f32>) -> Vec<u32> {
    const {
        assert!(std::mem::size_of::<f32>() == std::mem::size_of::<u32>());
        assert!(std::mem::align_of::<f32>() == std::mem::align_of::<u32>());
    }
    let mut buf = std::mem::ManuallyDrop::new(buf);
    let len = buf.len();
    let cap = buf.capacity();
    let ptr = buf.as_mut_ptr().cast::<u32>();
    // SAFETY: `f32` and `u32` both have size 4 and alignment 4, `f32` has no
    // Drop glue, all bit patterns in `0..len` are valid initialized `u32`
    // values, and `ManuallyDrop` prevents double-free of `buf`.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

#[inline]
fn i32_vec_into_u32(buf: Vec<i32>) -> Vec<u32> {
    const {
        assert!(std::mem::size_of::<i32>() == std::mem::size_of::<u32>());
        assert!(std::mem::align_of::<i32>() == std::mem::align_of::<u32>());
    }
    let mut buf = std::mem::ManuallyDrop::new(buf);
    let len = buf.len();
    let cap = buf.capacity();
    let ptr = buf.as_mut_ptr().cast::<u32>();
    // SAFETY: `i32` and `u32` both have size 4 and alignment 4, `i32` has no
    // Drop glue, all bit patterns in `0..len` are valid initialized `u32`
    // values, and `ManuallyDrop` prevents double-free of `buf`.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

#[inline]
fn u32_vec_into_f32(buf: Vec<u32>) -> Vec<f32> {
    const {
        assert!(std::mem::size_of::<f32>() == std::mem::size_of::<u32>());
        assert!(std::mem::align_of::<f32>() == std::mem::align_of::<u32>());
    }
    let mut buf = std::mem::ManuallyDrop::new(buf);
    let len = buf.len();
    let cap = buf.capacity();
    let ptr = buf.as_mut_ptr().cast::<f32>();
    // SAFETY: `u32` and `f32` both have size 4 and alignment 4, `u32` has no
    // Drop glue, every 32-bit pattern in `0..len` is a valid initialized `f32`
    // value, and `ManuallyDrop` prevents double-free of `buf`.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

#[inline]
fn u32_vec_into_i32(buf: Vec<u32>) -> Vec<i32> {
    const {
        assert!(std::mem::size_of::<i32>() == std::mem::size_of::<u32>());
        assert!(std::mem::align_of::<i32>() == std::mem::align_of::<u32>());
    }
    let mut buf = std::mem::ManuallyDrop::new(buf);
    let len = buf.len();
    let cap = buf.capacity();
    let ptr = buf.as_mut_ptr().cast::<i32>();
    // SAFETY: `u32` and `i32` both have size 4 and alignment 4, `u32` has no
    // Drop glue, every 32-bit pattern in `0..len` is a valid initialized `i32`
    // value, and `ManuallyDrop` prevents double-free of `buf`.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

#[derive(Default)]
struct PoolState {
    /// Oldest first; lookups scan from the back so the most recently used
    /// (warmest in cache/TLB) matching buffer is reused first.
    planes: Vec<Vec<u32>>,
    total_bytes: usize,
}

/// Thread-safe, byte-capped pool of `f32` and `i32` working planes for
/// [`super::Jp2Decoder`].
pub struct Jp2BufferPool {
    cap_bytes: usize,
    state: Mutex<PoolState>,
}

impl std::fmt::Debug for Jp2BufferPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Jp2BufferPool")
            .field("cap_bytes", &self.cap_bytes)
            .field("idle_bytes", &self.idle_bytes())
            .finish()
    }
}

impl Default for Jp2BufferPool {
    fn default() -> Self {
        Self::new(DEFAULT_DECODE_BUFFER_POOL_BYTES)
    }
}

#[inline]
fn max_reusable_capacity(len: usize) -> usize {
    len.saturating_add(len >> 2)
}

impl Jp2BufferPool {
    /// Create a pool retaining at most `cap_bytes` of idle plane capacity.
    /// Passing `0` disables retention completely.
    pub fn new(cap_bytes: usize) -> Self {
        Self {
            cap_bytes,
            state: Mutex::new(PoolState::default()),
        }
    }

    /// Create a zero-capacity pool that never retains buffers.
    pub fn disabled() -> Self {
        Self::new(0)
    }

    /// Maximum bytes of idle buffer capacity this pool will retain.
    pub fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    /// Bytes of buffer capacity currently parked in the pool.
    pub fn idle_bytes(&self) -> usize {
        if self.cap_bytes == 0 {
            return 0;
        }
        self.lock().total_bytes
    }

    /// Drop all parked buffers immediately, returning their memory to the
    /// allocator outside the internal lock.
    pub fn clear(&self) {
        if self.cap_bytes == 0 {
            return;
        }
        let dropped = {
            let mut state = self.lock();
            state.total_bytes = 0;
            std::mem::take(&mut state.planes)
        };
        drop(dropped);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn take_raw_u32(&self, len: usize) -> Option<Vec<u32>> {
        if self.cap_bytes == 0 || len < MIN_POOLED_ELEMENTS {
            return None;
        }
        let max_cap = max_reusable_capacity(len);
        let mut state = self.lock();
        let mut best: Option<(usize, usize)> = None;
        for (idx, buf) in state.planes.iter().enumerate().rev() {
            let cap = buf.capacity();
            if cap < len || cap > max_cap {
                continue;
            }
            if best.is_none_or(|(_, best_cap)| cap < best_cap) {
                best = Some((idx, cap));
                if cap == len {
                    break;
                }
            }
        }
        let (index, _) = best?;
        let buf = state.planes.remove(index);
        state.total_bytes = state.total_bytes.saturating_sub(vec_byte_capacity(&buf));
        Some(buf)
    }

    fn take_unscrubbed_u32(&self, len: usize) -> Vec<u32> {
        if let Some(mut buf) = self.take_raw_u32(len) {
            if buf.len() >= len {
                buf.truncate(len);
            } else {
                buf.resize(len, 0);
            }
            buf
        } else {
            vec![0u32; len]
        }
    }

    /// Take a `Vec<f32>` of length `len` whose elements are all `+0.0`.
    pub(crate) fn take_zeroed_f32(&self, len: usize) -> Vec<f32> {
        if let Some(mut buf) = self.take_raw_u32(len) {
            buf.clear();
            buf.resize(len, 0);
            u32_vec_into_f32(buf)
        } else {
            vec![0.0f32; len]
        }
    }

    /// Take a `Vec<f32>` of length `len` without scrubbing recycled elements.
    /// Callers must overwrite every active element and zero any gaps before reading.
    pub(crate) fn take_unscrubbed_f32(&self, len: usize) -> Vec<f32> {
        u32_vec_into_f32(self.take_unscrubbed_u32(len))
    }

    /// Take a `Vec<f32>` of length `len` when the caller will overwrite every
    /// element `0..len` before reading it.
    pub(crate) fn take_for_overwrite_f32(&self, len: usize) -> Vec<f32> {
        self.take_unscrubbed_f32(len)
    }

    /// Take a `Vec<i32>` of length `len` whose elements are all `0`.
    pub(crate) fn take_zeroed_i32(&self, len: usize) -> Vec<i32> {
        if let Some(mut buf) = self.take_raw_u32(len) {
            buf.clear();
            buf.resize(len, 0);
            u32_vec_into_i32(buf)
        } else {
            vec![0i32; len]
        }
    }

    /// Take a `Vec<i32>` of length `len` without scrubbing recycled elements.
    /// Callers must overwrite every active element and zero any gaps before reading.
    pub(crate) fn take_unscrubbed_i32(&self, len: usize) -> Vec<i32> {
        u32_vec_into_i32(self.take_unscrubbed_u32(len))
    }

    /// Take a `Vec<i32>` of length `len` when the caller will overwrite every
    /// element `0..len` before reading it.
    pub(crate) fn take_for_overwrite_i32(&self, len: usize) -> Vec<i32> {
        self.take_unscrubbed_i32(len)
    }

    pub(crate) fn park_f32(&self, buf: Vec<f32>) {
        if self.cap_bytes == 0 || buf.capacity() < MIN_POOLED_ELEMENTS {
            return;
        }
        self.park_plane(f32_vec_into_u32(buf));
    }

    pub(crate) fn park_i32(&self, buf: Vec<i32>) {
        if self.cap_bytes == 0 || buf.capacity() < MIN_POOLED_ELEMENTS {
            return;
        }
        self.park_plane(i32_vec_into_u32(buf));
    }

    fn park_plane(&self, plane: Vec<u32>) {
        let bytes = vec_byte_capacity(&plane);
        if bytes == 0 || bytes > self.cap_bytes {
            return;
        }
        let mut evicted: Vec<Vec<u32>> = Vec::new();
        {
            let mut state = self.lock();
            state.planes.push(plane);
            state.total_bytes = state.total_bytes.saturating_add(bytes);
            retain_recent_buckets(&mut state, &mut evicted);
            while state.total_bytes > self.cap_bytes && !state.planes.is_empty() {
                let old = state.planes.remove(0);
                state.total_bytes = state.total_bytes.saturating_sub(vec_byte_capacity(&old));
                evicted.push(old);
            }
        }
        drop(evicted);
    }
}

fn retain_recent_buckets(state: &mut PoolState, evicted: &mut Vec<Vec<u32>>) {
    let mut buckets = [0u16; MAX_POOL_BUCKETS];
    let mut bucket_count = 0usize;
    for item in state.planes.iter().rev() {
        let key = bucket_key(item.capacity());
        if !buckets[..bucket_count].contains(&key) && bucket_count < MAX_POOL_BUCKETS {
            buckets[bucket_count] = key;
            bucket_count += 1;
        }
    }
    let mut i = 0usize;
    while i < state.planes.len() {
        let key = bucket_key(state.planes[i].capacity());
        if !buckets[..bucket_count].contains(&key) {
            let old = state.planes.remove(i);
            state.total_bytes = state.total_bytes.saturating_sub(vec_byte_capacity(&old));
            evicted.push(old);
        } else {
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Jp2BufferPool, MIN_POOLED_ELEMENTS};

    #[test]
    fn zeroed_checkout_scrubs_dirty_f32_and_i32_bits() {
        let pool = Jp2BufferPool::new(4 * 1024 * 1024);
        let len = MIN_POOLED_ELEMENTS * 2;

        let mut dirty_f32 = vec![f32::NAN; len];
        dirty_f32[0] = -0.0;
        dirty_f32[len - 1] = 42.5;
        let ptr_f32 = dirty_f32.as_ptr() as usize;
        pool.park_f32(dirty_f32);
        assert!(pool.idle_bytes() >= len * 4);

        let clean_f32 = pool.take_zeroed_f32(len);
        assert_eq!(
            clean_f32.as_ptr() as usize,
            ptr_f32,
            "reused parked allocation"
        );
        assert_eq!(clean_f32.len(), len);
        assert!(
            clean_f32.iter().all(|v| v.to_bits() == 0),
            "every recycled f32 must be bit-exact +0.0"
        );

        let dirty_i32 = vec![-999_999i32; len];
        let ptr_i32 = dirty_i32.as_ptr() as usize;
        pool.park_i32(dirty_i32);
        let clean_i32 = pool.take_zeroed_i32(len);
        assert_eq!(clean_i32.as_ptr() as usize, ptr_i32);
        assert!(clean_i32.iter().all(|&v| v == 0));
    }

    #[test]
    fn pool_enforces_byte_cap_and_clear() {
        let len = MIN_POOLED_ELEMENTS * 2; // 128 KiB
        let cap = len * 4 * 2; // room for at most 2 buffers
        let pool = Jp2BufferPool::new(cap);

        pool.park_f32(vec![1.0; len]);
        pool.park_f32(vec![2.0; len]);
        pool.park_f32(vec![3.0; len]);
        assert!(pool.idle_bytes() <= cap);

        // Oversized single buffer (> cap) is never retained.
        pool.park_f32(vec![4.0; len * 4]);
        assert!(pool.idle_bytes() <= cap);

        pool.clear();
        assert_eq!(pool.idle_bytes(), 0);
    }

    #[test]
    fn disabled_pool_retains_nothing() {
        let pool = Jp2BufferPool::disabled();
        pool.park_f32(vec![1.0; MIN_POOLED_ELEMENTS * 2]);
        pool.park_i32(vec![1; MIN_POOLED_ELEMENTS * 2]);
        assert_eq!(pool.idle_bytes(), 0);
    }

    #[test]
    fn unified_backing_reuses_f32_and_i32_and_unscrubbed_skips_zeroing() {
        let pool = Jp2BufferPool::new(8 * 1024 * 1024);
        let len = MIN_POOLED_ELEMENTS * 2;
        let dirty_f32 = vec![12.5f32; len];
        let ptr = dirty_f32.as_ptr() as usize;
        pool.park_f32(dirty_f32);

        // Cross-type checkout (f32 -> i32) reuses the exact same allocation.
        let reused_i32 = pool.take_unscrubbed_i32(len);
        assert_eq!(reused_i32.as_ptr() as usize, ptr);
        assert_eq!(reused_i32[0], 12.5f32.to_bits() as i32);

        // Park back as i32 and check out as unscrubbed f32.
        pool.park_i32(reused_i32);
        let reused_f32 = pool.take_unscrubbed_f32(len);
        assert_eq!(reused_f32.as_ptr() as usize, ptr);
        assert_eq!(reused_f32[0], 12.5f32);
    }

    #[test]
    fn best_fit_and_geometric_buckets_retain_24_classes() {
        let pool = Jp2BufferPool::new(64 * 1024 * 1024);
        let base = MIN_POOLED_ELEMENTS;
        let small = vec![1i32; base];
        let small_ptr = small.as_ptr() as usize;
        let slightly_bigger = vec![2i32; base + (base >> 3)];
        pool.park_i32(small);
        pool.park_i32(slightly_bigger);

        // Best-fit prefers exact capacity `base` even though `slightly_bigger` was parked later.
        let chosen = pool.take_unscrubbed_i32(base);
        assert_eq!(chosen.as_ptr() as usize, small_ptr);

        // Geometric buckets retain >12 distinct 12.5% size classes simultaneously.
        pool.clear();
        let mut size = MIN_POOLED_ELEMENTS;
        for _ in 0..20 {
            pool.park_f32(vec![0.0; size]);
            size = size + (size >> 3) + 1;
        }
        // All 20 fit within MAX_POOL_BUCKETS = 24 and 64 MiB cap.
        let mut s = MIN_POOLED_ELEMENTS;
        for _ in 0..20 {
            let b = pool.take_unscrubbed_f32(s);
            assert!(b.capacity() >= s);
            s = s + (s >> 3) + 1;
        }
    }
}
