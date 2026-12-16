// src/iff/bs_byte_stream.rs

//! This module implements the BZZ compression algorithm as required by the DjVu specification.
//! It is a port of the C++ BSByteStream implementation from DjVuLibre.

use super::sais::suffix_array_bwt;
use crate::encode::zc::BitContext;
// IMPORTANT: Always use the Rust ZEncoder for BZZ to avoid FFI writer constraints
use crate::encode::zc::zcodec::ZEncoder as RustZEncoder;
use crate::utils::error::{DjvuError, Result};
use std::io::Write;

const MIN_BLOCK_SIZE: usize = 10 * 1024;
const MAX_BLOCK_SIZE: usize = 4096 * 1024;
const OVERFLOW: usize = 32; // Extra bytes for encoding safety
const FREQMAX: usize = 4; // Max frequencies for MTF
const CTXIDS: usize = 3; // Context IDs for ZP encoding
const FREQS0: u32 = 100000; // Thresholds for estimation speed
const FREQS1: u32 = 1000000;

pub struct BsEncoder<W: Write> {
    zp_encoder: RustZEncoder<W>,
    buffer: Vec<u8>,
    block_size: usize,
}

impl<W: Write> BsEncoder<W> {
    pub fn new(writer: W, block_size_k: usize) -> Result<Self> {
        let block_size = (block_size_k * 1024).clamp(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE);
        let zp_encoder = RustZEncoder::new(writer, true)?; // djvu_compat=true to match C++ BSByteStream
        Ok(Self {
            zp_encoder,
            buffer: Vec::with_capacity(block_size + OVERFLOW),
            block_size,
        })
    }

    fn encode_block(&mut self) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }

        // DjVuLibre encodes the size INCLUDING the sentinel byte.
        // It also sets markerpos = size-1 (the sentinel position in the original buffer)
        // before sorting, and the sort returns the marker position in the BWT output.
        self.buffer.push(0); // add sentinel
        let size = self.buffer.len() as u32;

        // 1. Burrows-Wheeler Transform
        let (mut transformed_block, markerpos) = self.bwt(&self.buffer);
        self.buffer.clear();

        // 2. Encode the transformed block using MTF and ZP
        self.encode_transformed(&mut transformed_block, size, markerpos)?;

        Ok(())
    }

    /// Performs the Burrows-Wheeler Transform on the input data.
    ///
    /// Sorts the `len` circular rotations of `block` via O(n) in-place SA-IS
    /// (`suffix_array_bwt`) treating `block[len - 1]` as the unique smallest
    /// `<EOB>` sentinel. Verified bit-for-bit against `bwt_naive_reference` and
    /// `bwt_inverse_reference` in `bwt_tests`.
    fn bwt(&self, block: &[u8]) -> (Vec<u8>, usize) {
        let len = block.len();
        assert!(len > 0);
        if len == 0 {
            return (Vec::new(), 0);
        }

        let rotations = suffix_array_bwt(block);

        let mut last_col = vec![0u8; len];
        // In DjVuLibre this value must be in 1..size-1 (decoder rejects 0).
        // The marker position is the primary index of the BWT: the position of the
        // rotation starting at 0 in the sorted rotations list.
        let mut markerpos = 0usize;
        for (i, &start_u32) in rotations.iter().enumerate() {
            let start = start_u32 as usize;
            if start == 0 {
                markerpos = i;
                last_col[i] = block[len - 1];
            } else {
                last_col[i] = block[start - 1];
            }
        }

        (last_col, markerpos)
    }

    /// Naive O(n^2 log n) circular rotation sort — the original
    /// implementation, kept only as the reference `circular_suffix_array`
    /// is checked against in tests (see `bwt_matches_naive_reference`).
    #[cfg(test)]
    fn bwt_naive_reference(block: &[u8]) -> (Vec<u8>, usize) {
        let len = block.len();
        assert!(len > 0);

        let mut rotations: Vec<usize> = (0..len).collect();
        rotations.sort_by(|&a, &b| {
            for k in 0..len {
                let ia = (a + k) % len;
                let ib = (b + k) % len;
                let va = if ia == len - 1 {
                    -1i32
                } else {
                    block[ia] as i32
                };
                let vb = if ib == len - 1 {
                    -1i32
                } else {
                    block[ib] as i32
                };
                if va != vb {
                    return va.cmp(&vb);
                }
            }
            std::cmp::Ordering::Equal
        });

        let mut last_col = vec![0u8; len];
        let mut markerpos = 0usize;
        for (i, &start) in rotations.iter().enumerate() {
            if start == 0 {
                markerpos = i;
            }
            last_col[i] = block[(start + len - 1) % len];
        }

        (last_col, markerpos)
    }

    /// Encodes the transformed block with MTF and ZP encoding.
    fn encode_transformed(&mut self, data: &mut [u8], size: u32, markerpos: usize) -> Result<()> {
        // Header: encode block size
        self.encode_raw(24, size)?;

        // Determine and encode estimation speed
        // DjVuLibre uses pass-thru coding for these bits: zp.encoder(bit)
        let fshift = if size < FREQS0 {
            self.zp_encoder.encode_raw(false)?;
            0
        } else if size < FREQS1 {
            self.zp_encoder.encode_raw(true)?;
            self.zp_encoder.encode_raw(false)?;
            1
        } else {
            self.zp_encoder.encode_raw(true)?;
            self.zp_encoder.encode_raw(true)?;
            2
        };

        // Initialize Move-to-Front (MTF) tables
        let mut mtf: Vec<u8> = (0..=255).collect();
        let mut rmtf = vec![0u8; 256];
        for (i, &val) in mtf.iter().enumerate() {
            rmtf[val as usize] = i as u8;
        }
        let mut freq = [0u32; FREQMAX];
        let mut fadd = 4u32;

        // Encode data with MTF and ZP
        let mut mtfno = 3; // This should be mutable and track current MTF state
        let mut contexts: Vec<BitContext> = vec![0; 300]; // Context array as in C++ code
        for (i, &c) in data.iter().enumerate() {
            let mut ctxid = (CTXIDS - 1) as u8;
            if ctxid as usize > mtfno {
                ctxid = mtfno as u8;
            }

            // Get MTF position for this character (or marker)
            let mtfno_current = if i == markerpos {
                256 // Special marker position
            } else {
                rmtf[c as usize] as usize
            };

            // Update mtfno for next iteration (C++ does this)
            mtfno = mtfno_current;

            let mut cx_idx = 0;
            let bit = mtfno_current == 0;
            self.zp_encoder
                .encode(bit, &mut contexts[cx_idx + ctxid as usize])?;
            if bit {
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            cx_idx += CTXIDS;
            let bit = mtfno_current == 1;
            self.zp_encoder
                .encode(bit, &mut contexts[cx_idx + ctxid as usize])?;
            if bit {
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            cx_idx += CTXIDS;
            let bit = mtfno_current < 4;
            self.zp_encoder.encode(bit, &mut contexts[cx_idx])?;
            if bit {
                self.encode_binary(&mut contexts[cx_idx + 1..], 1, mtfno_current - 2)?;
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            cx_idx += 1 + 1;
            let bit = mtfno_current < 8;
            self.zp_encoder.encode(bit, &mut contexts[cx_idx])?;
            if bit {
                self.encode_binary(&mut contexts[cx_idx + 1..], 2, mtfno_current - 4)?;
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            cx_idx += 1 + 3;
            let bit = mtfno_current < 16;
            self.zp_encoder.encode(bit, &mut contexts[cx_idx])?;
            if bit {
                self.encode_binary(&mut contexts[cx_idx + 1..], 3, mtfno_current - 8)?;
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            cx_idx += 1 + 7;
            let bit = mtfno_current < 32;
            self.zp_encoder.encode(bit, &mut contexts[cx_idx])?;
            if bit {
                self.encode_binary(&mut contexts[cx_idx + 1..], 4, mtfno_current - 16)?;
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            cx_idx += 1 + 15;
            let bit = mtfno_current < 64;
            self.zp_encoder.encode(bit, &mut contexts[cx_idx])?;
            if bit {
                self.encode_binary(&mut contexts[cx_idx + 1..], 5, mtfno_current - 32)?;
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            cx_idx += 1 + 31;
            let bit = mtfno_current < 128;
            self.zp_encoder.encode(bit, &mut contexts[cx_idx])?;
            if bit {
                self.encode_binary(&mut contexts[cx_idx + 1..], 6, mtfno_current - 64)?;
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            cx_idx += 1 + 63;
            let bit = mtfno_current < 256;
            self.zp_encoder.encode(bit, &mut contexts[cx_idx])?;
            if bit {
                self.encode_binary(&mut contexts[cx_idx + 1..], 7, mtfno_current - 128)?;
                self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
                continue;
            }

            // Marker position (mtfno == 256): DjVuLibre does not rotate.
            if mtfno_current == 256 {
                continue;
            }

            // Should not be reachable, but keep behavior consistent.
            self.rotate_mtf(&mut mtf, &mut rmtf, &mut freq, c, &mut fadd, fshift as u8);
        }

        Ok(())
    }

    /// Encodes a raw integer value with the specified number of bits.
    /// Matches C++ encode_raw exactly: tree-based encoding using zp.encoder(b)
    fn encode_raw(&mut self, bits: u8, x: u32) -> Result<()> {
        let mut n = 1u32;
        let m = 1u32 << bits;
        let mut x = x;
        while n < m {
            x = (x & (m - 1)) << 1;
            let b = (x >> bits) != 0;
            // Use raw encoder (no context) - matches C++ zp.encoder(b)
            self.zp_encoder.encode_raw(b)?;
            n = (n << 1) | (b as u32);
        }
        Ok(())
    }

    /// Encodes a binary value with the specified number of bits using contexts.
    fn encode_binary(&mut self, ctx: &mut [BitContext], bits: u8, x: usize) -> Result<()> {
        // Implementation matches C++ exactly: ctx = ctx - 1; ctx[n]
        let mut n = 1u32;
        let m = 1u32 << bits;
        let mut x = x as u32;

        // C++ does: ctx = ctx - 1, then uses ctx[n]
        // This means we need to offset by -1 from the slice start
        // But since we can't have negative indices, we adjust our indexing
        while n < m {
            x = (x & (m - 1)) << 1;
            let b = (x >> bits) != 0;

            // Use n-1 as the index since C++ pre-decrements ctx pointer
            let ctx_idx = (n - 1) as usize;
            if ctx_idx < ctx.len() {
                self.zp_encoder.encode(b, &mut ctx[ctx_idx])?;
            }
            n = (n << 1) | (b as u32);
        }
        Ok(())
    }

    /// Rotates the MTF table and updates frequencies.
    /// c: the actual character value (not MTF position)
    fn rotate_mtf(
        &mut self,
        mtf: &mut Vec<u8>,
        rmtf: &mut [u8],
        freq: &mut [u32; FREQMAX],
        c: u8,
        fadd: &mut u32,
        fshift: u8,
    ) {
        let mtfno = rmtf[c as usize] as usize; // Get current MTF position of character

        // Adjust frequencies for overflow (matches C++ exactly)
        *fadd = *fadd + (*fadd >> fshift);
        if *fadd > 0x10000000 {
            *fadd = *fadd >> 24;
            for f in freq.iter_mut() {
                *f = *f >> 24;
            }
        }

        let mut fc = *fadd;
        if mtfno < FREQMAX {
            fc += freq[mtfno];
        }

        // Relocate char according to new frequency (exact C++ logic)
        let mut k = mtfno;
        while k >= FREQMAX {
            mtf[k] = mtf[k - 1];
            rmtf[mtf[k] as usize] = k as u8;
            k -= 1;
        }
        while k > 0 && fc >= freq[k - 1] {
            mtf[k] = mtf[k - 1];
            freq[k] = freq[k - 1];
            rmtf[mtf[k] as usize] = k as u8;
            k -= 1;
        }
        mtf[k] = c;
        freq[k] = fc;
        rmtf[c as usize] = k as u8;
    }
}

impl<W: Write> Write for BsEncoder<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut bytes_written = 0;
        while bytes_written < buf.len() {
            let remaining_in_block = self.block_size - self.buffer.len();
            let to_write = (buf.len() - bytes_written).min(remaining_in_block);

            self.buffer
                .extend_from_slice(&buf[bytes_written..bytes_written + to_write]);
            bytes_written += to_write;

            if self.buffer.len() == self.block_size {
                self.encode_block()
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
            }
        }
        Ok(bytes_written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.encode_block()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        // Note: ZEncoder doesn't have a public flush method, finish() will be called in Drop
        Ok(())
    }
}

impl<W: Write> Drop for BsEncoder<W> {
    fn drop(&mut self) {
        let _ = self.flush();
        // Encode EOF marker (zero-length block) - matches C++ BSByteStream::Encode::~Encode()
        let _ = self.encode_raw(24, 0);
        // Note: ZEncoder will be dropped naturally, which calls its Drop impl that flushes
    }
}

/// Compresses data using the DjVu BZZ compression algorithm.
/// This is a convenience function that creates a BsEncoder, writes the data,
/// and returns the compressed result.
///
/// # Arguments
/// * `data` - The raw byte slice to compress
/// * `block_size_k` - Block size in kilobytes (clamped between 10KB and 4MB)
///
/// # Returns
/// A `Result` containing the compressed data as a `Vec<u8>`
pub fn bzz_compress(data: &[u8], block_size_k: usize) -> Result<Vec<u8>> {
    let mut compressed_data = Vec::new();
    {
        let mut encoder = BsEncoder::new(&mut compressed_data, block_size_k)?;
        encoder.write_all(data).map_err(|e| DjvuError::Io(e))?;
        encoder.flush().map_err(|e| DjvuError::Io(e))?;
    }
    Ok(compressed_data)
}

#[cfg(test)]
mod bwt_tests {
    use super::*;

    fn xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    /// Mirrors exactly what `BsEncoder::bwt` does, without needing a real
    /// encoder instance — the suffix-array path under test.
    fn bwt_via_suffix_array(block: &[u8]) -> (Vec<u8>, usize) {
        let len = block.len();
        let rotations = suffix_array_bwt(block);

        let mut last_col = vec![0u8; len];
        let mut markerpos = 0usize;
        for (i, &start_u32) in rotations.iter().enumerate() {
            let start = start_u32 as usize;
            if start == 0 {
                markerpos = i;
                last_col[i] = block[len - 1];
            } else {
                last_col[i] = block[start - 1];
            }
        }
        (last_col, markerpos)
    }

    /// Reference inverse BWT per DjVu3Spec (`BSByteStream::decode`, lines 4161-4197).
    fn bwt_inverse_reference(last_col: &[u8], markerpos: usize) -> Vec<u8> {
        let len = last_col.len();
        assert!(len >= 2);
        assert!(markerpos > 0 && markerpos < len);

        let mut count = [0usize; 256];
        let mut posn = vec![0usize; len];
        for (i, &c) in last_col.iter().enumerate() {
            if i != markerpos {
                posn[i] = count[c as usize];
                count[c as usize] += 1;
            }
        }

        let mut start = [0usize; 256];
        let mut sum = 1usize; // slot 0 is reserved for unique <EOB> sentinel
        for b in 0..256 {
            start[b] = sum;
            sum += count[b];
        }

        let mut out = vec![0u8; len];
        let mut k = 0usize;
        for idx in (0..len - 1).rev() {
            let c = last_col[k];
            out[idx] = c;
            k = start[c as usize] + posn[k];
        }
        assert_eq!(k, markerpos);
        out[len - 1] = 0;
        out
    }

    fn naive(block: &[u8]) -> (Vec<u8>, usize) {
        BsEncoder::<Vec<u8>>::bwt_naive_reference(block)
    }

    fn check(block: &[u8], label: &str) {
        let expected = naive(block);
        let actual = bwt_via_suffix_array(block);
        assert_eq!(
            expected,
            actual,
            "BWT mismatch for {label} (len={})",
            block.len()
        );
    }

    #[test]
    fn matches_naive_small_and_boundary_sizes() {
        // Sentinel (0) is pushed by the caller before bwt() is ever called
        // in production, so every test block here ends with 0 too.
        for &len in &[
            1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 257, 300,
        ] {
            let mut state = len as u32 | 1;
            let mut block: Vec<u8> = (0..len - 1)
                .map(|_| (xorshift(&mut state) & 0xFF) as u8)
                .collect();
            block.push(0); // sentinel
            check(&block, "random+sentinel");
        }
    }

    #[test]
    fn matches_naive_repeated_byte_runs() {
        // Worst case for BWT: every rotation shares a long common prefix,
        // maximally exercising the prefix-doubling tie-breaking logic.
        for &len in &[2usize, 8, 33, 100, 300, 1000] {
            let mut block = vec![b'a'; len - 1];
            block.push(0);
            check(&block, "all-same-byte+sentinel");

            // Two distinct repeated runs back to back.
            let half = (len - 1) / 2;
            let mut block2 = vec![b'a'; half];
            block2.extend(vec![b'b'; len - 1 - half]);
            block2.push(0);
            check(&block2, "two-runs+sentinel");
        }
    }

    #[test]
    fn matches_naive_all_byte_values_present() {
        // Every possible byte 0..255 appears at least once (0 also appears
        // as real data, not just as the sentinel — this is the case the
        // -1 sentinel trick specifically has to disambiguate).
        let mut block: Vec<u8> = (0..=255u8).collect();
        block.push(0); // sentinel, distinct from the real 0 earlier in block
        check(&block, "all-byte-values+sentinel");
    }

    #[test]
    fn matches_naive_random_larger() {
        for &len in &[1000usize, 5000, 20000] {
            let mut state = (len as u32).wrapping_mul(2654435761);
            let mut block: Vec<u8> = (0..len - 1)
                .map(|_| (xorshift(&mut state) & 0xFF) as u8)
                .collect();
            block.push(0);
            check(&block, "random-larger+sentinel");
        }
    }

    #[test]
    fn matches_naive_deep_recursion_patterns() {
        // Fibonacci word and Thue-Morse word maximize SA-IS recursion depth.
        let mut a = vec![b'a'];
        let mut b = vec![b'a', b'b'];
        while b.len() < 4096 {
            let mut next = b.clone();
            next.extend_from_slice(&a);
            a = b;
            b = next;
        }
        b.push(0);
        check(&b, "fibonacci+sentinel");

        let mut tm = vec![0u8; 4096];
        for (i, slot) in tm.iter_mut().enumerate() {
            *slot = if i.count_ones() % 2 == 0 { b'0' } else { b'1' };
        }
        tm.push(0);
        check(&tm, "thue-morse+sentinel");
    }

    #[test]
    fn inverse_bwt_roundtrips_large_and_uniform_blocks() {
        // All-zero payload (worst-case FGbz stream) + large random blocks.
        for &payload_len in &[10 * 1024usize, 100 * 1024, 1024 * 1024] {
            let uniform = vec![0u8; payload_len + 1];
            let (bwt, mp) = bwt_via_suffix_array(&uniform);
            assert_eq!(bwt_inverse_reference(&bwt, mp), uniform);

            let mut state = (payload_len as u32) | 1;
            let mut rand_block: Vec<u8> = (0..payload_len)
                .map(|_| (xorshift(&mut state) & 0xFF) as u8)
                .collect();
            rand_block.push(0);
            let (bwt_r, mp_r) = bwt_via_suffix_array(&rand_block);
            assert_eq!(bwt_inverse_reference(&bwt_r, mp_r), rand_block);
        }
    }
}

#[cfg(test)]
mod bwt_benchmark {
    use super::*;

    fn xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    fn random_block(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed | 1;
        let mut block: Vec<u8> = (0..len - 1)
            .map(|_| (xorshift(&mut state) & 0xFF) as u8)
            .collect();
        block.push(0);
        block
    }

    #[test]
    fn small_sizes_naive_vs_suffix_array() {
        // Sizes where the naive O(n^2 log n) is still tractable, to show
        // the actual crossover — not just assert the new one is faster.
        for &len in &[1000usize, 5000, 20000, 50000] {
            let block = random_block(len, len as u32);

            let start = std::time::Instant::now();
            let naive_result = BsEncoder::<Vec<u8>>::bwt_naive_reference(&block);
            let naive_elapsed = start.elapsed();

            let start = std::time::Instant::now();
            let rotations = suffix_array_bwt(&block);
            let sa_elapsed = start.elapsed();

            let mut last_col = vec![0u8; len];
            let mut markerpos = 0usize;
            for (i, &s_u32) in rotations.iter().enumerate() {
                let s = s_u32 as usize;
                if s == 0 {
                    markerpos = i;
                    last_col[i] = block[len - 1];
                } else {
                    last_col[i] = block[s - 1];
                }
            }
            assert_eq!(naive_result, (last_col, markerpos));

            eprintln!(
                "len={len:6}: naive={:9.3}ms  suffix_array={:7.3}ms  speedup={:.1}x",
                naive_elapsed.as_secs_f64() * 1000.0,
                sa_elapsed.as_secs_f64() * 1000.0,
                naive_elapsed.as_secs_f64() / sa_elapsed.as_secs_f64().max(1e-9),
            );
        }
    }

    #[test]
    fn realistic_block_sizes_suffix_array_only() {
        // Real BZZ block sizes (10KB-4MB); naive is computationally
        // infeasible here (would be O(n^2 log n) on up to 4M elements), so
        // this only times the new implementation — correctness at these
        // sizes is covered by matches_naive_random_larger plus the
        // djvulibre-comparison integration tests (bzz_compare_test etc.)
        // at smaller sizes, and the algorithm is size-independent.
        for &len in &[10 * 1024usize, 100 * 1024, 1024 * 1024, 4096 * 1024] {
            let block = random_block(len, len as u32);

            let start = std::time::Instant::now();
            let _rotations = suffix_array_bwt(&block);
            let elapsed = start.elapsed();

            eprintln!(
                "len={:8} ({:5.1} MB): suffix_array={:8.3}ms",
                len,
                len as f64 / 1_048_576.0,
                elapsed.as_secs_f64() * 1000.0,
            );
        }
    }
}
