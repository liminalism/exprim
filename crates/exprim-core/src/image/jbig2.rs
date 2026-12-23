//! `/JBIG2Decode` — adapter over our in-house JBIG2 decoder (`jbig2enc-rust`,
//! decode half).
//!
//! JBIG2 is what archive.org's MRC scans use for the foreground mask, so a
//! decoder is needed before those documents render at all. The decoder is the
//! decode half of the same crate that holds our JBIG2 *encoder*; the renderer
//! depends on it `default-features = false, features = ["decode"]`, so the
//! encoder and its heavier dependencies are gated out of this build.
//!
//! The dependency is confined to this file and one registry entry, so the
//! codec seam stays swappable: replacing the decoder means changing
//! [`Jbig2Codec`]'s body, with no change anywhere else in the engine.
//!
//! # Polarity
//! JBIG2 codes **1 = black**; PDF image samples are DeviceGray, where
//! **0 = black**. The filter therefore inverts, matching every PDF
//! implementation (ISO 32000-1 §7.4.7). This is what makes an MRC mask work:
//! archive.org marks foreground text white in the source bitmap, so it codes
//! as JBIG2 0, inverts to sample 1, and yields alpha 1 (opaque text) when the
//! mask is used as an `/SMask`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use jbig2enc_rust::MonoBitmap;
use jbig2enc_rust::decode::{
    DecodeError, DecodeOptions, DecodeStrictness, DecodedGlobals, DecoderContext,
    decode_embedded_with_globals_into, decode_globals,
};
use jbig2enc_rust::shared::limits::DecodeLimits as Jbig2Limits;

use crate::image::codec::{DecodeLimits, DecodedFormat, DecodedImage, ImageCodec};
use crate::image::{DecodeParameters, ImageDescriptor, ImageError, StreamFilter};

struct Jbig2Scratch {
    ctx: DecoderContext,
    bitmap: MonoBitmap,
}

// Decoder scratch is internal implementation state, not a process-global
// document cache.
thread_local! {
    /// Decoder scratch belongs to one render worker and is reused across page
    /// streams. This mirrors the JPX adapter's worker-local session and avoids
    /// reallocating arithmetic contexts and region/page buffers for every page.
    static JBIG2_SCRATCH: RefCell<Jbig2Scratch> = RefCell::new(Jbig2Scratch {
        ctx: DecoderContext::new(),
        bitmap: MonoBitmap::default(),
    });
}

/// Ceiling on the one cached globals entry (decoded plus encoded bytes).
///
/// Globals over it are decoded again for every page, so it has to admit what
/// real documents carry: a 600-page Acrobat Capture scan with cumulative
/// dictionaries holds about 44 MB and takes over half a second to decode.
const MAX_CACHED_GLOBALS_BYTES: usize = 64 * 1024 * 1024;

struct CachedGlobals {
    encoded: Arc<[u8]>,
    limits: Jbig2Limits,
    decoded: Arc<DecodedGlobals>,
}

/// The `/JBIG2Decode` codec for a [`crate::image::CodecRegistry`].
///
/// One immutable decoded `/JBIG2Globals` entry is shared by all workers using
/// this registry. A one-entry cache is deliberate: a renderer normally serves
/// one active document, it bounds retained memory, and replacing the entry is
/// cheaper than an unbounded document-keyed map.
#[derive(Default)]
pub struct Jbig2Codec {
    globals_cache: Mutex<Option<CachedGlobals>>,
    globals_decodes: AtomicU64,
}

impl std::fmt::Debug for Jbig2Codec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Jbig2Codec")
            .field(
                "globals_cached",
                &lock_unpoisoned(&self.globals_cache).is_some(),
            )
            .finish()
    }
}

impl ImageCodec for Jbig2Codec {
    fn filter(&self) -> StreamFilter {
        StreamFilter::Jbig2
    }

    fn decode(
        &self,
        data: &[u8],
        _descriptor: &ImageDescriptor,
        params: &DecodeParameters,
        limits: &DecodeLimits,
    ) -> Result<DecodedImage, ImageError> {
        // PDF embeds a bare JBIG2 segment stream (no file header); the
        // optional `/JBIG2Globals` stream carries shared symbol dictionaries.
        let globals = params
            .jbig2_globals
            .as_ref()
            .filter(|globals| !globals.is_empty());

        let input_bytes = data
            .len()
            .checked_add(globals.map_or(0, |g| g.len()))
            .ok_or_else(|| ImageError::Decode("JBIG2: input size overflow".into()))?;
        limits.check_input(input_bytes)?;

        // Push our codec-level pixel budget down into the decoder so a
        // malformed stream fails before it allocates, rather than after.
        // Compatible strictness: wild PDFs carry malformed-but-recoverable
        // streams; the decoder's documented recoveries apply instead of
        // strict rejection (its recovery log is internal to the decode).
        // JBIG2 output is bilevel, so the pixel budget scales with the 1 bpp
        // output density (see `max_pixels_at_bpp`).
        let px_budget = limits.max_pixels_at_bpp(1);
        let options = DecodeOptions {
            limits: decoder_limits(limits, px_budget),
            strictness: DecodeStrictness::Compatible,
        };

        let decoded_globals = globals
            .map(|bytes| self.decode_globals_cached(bytes, &options))
            .transpose()?;
        JBIG2_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let Jbig2Scratch { ctx, bitmap } = &mut *scratch;
            decode_embedded_with_globals_into(
                bitmap,
                decoded_globals.as_deref(),
                data,
                &options,
                ctx,
            )
            .map_err(map_err)?;
            if limits.is_cancelled() {
                return Err(ImageError::Cancelled);
            }
            copy_inverted_bitmap(bitmap, limits, px_budget)
        })
    }

    /// JBIG2 has no reduced-resolution decode: every footprint gets the same
    /// raster, so a page rendered at several sizes decodes its mask once.
    fn reduction_level(
        &self,
        _data: &[u8],
        _descriptor: &ImageDescriptor,
        _params: &DecodeParameters,
        _limits: &DecodeLimits,
    ) -> Option<u8> {
        Some(0)
    }

    fn clear_caches(&self) {
        *lock_unpoisoned(&self.globals_cache) = None;
    }

    fn release_idle_memory(&self) {
        JBIG2_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            scratch.ctx.trim_idle_memory();
            scratch.bitmap = MonoBitmap::default();
        });
    }
}

impl Jbig2Codec {
    /// Construct a codec with an empty bounded globals cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of times this codec has decoded a `/JBIG2Globals` stream (misses
    /// on the shared cache). Useful for verifying document-wide reuse.
    #[doc(hidden)]
    pub fn globals_decode_count(&self) -> u64 {
        self.globals_decodes.load(Ordering::Relaxed)
    }

    fn decode_globals_cached(
        &self,
        encoded: &Arc<[u8]>,
        options: &DecodeOptions,
    ) -> Result<Arc<DecodedGlobals>, ImageError> {
        {
            let cache = lock_unpoisoned(&self.globals_cache);
            if let Some(cached) = cache.as_ref()
                && cached.limits == options.limits
                && (Arc::ptr_eq(&cached.encoded, encoded)
                    || cached.encoded.as_ref() == encoded.as_ref())
            {
                return Ok(Arc::clone(&cached.decoded));
            }
        }

        // Decode outside the lock. Concurrent first-page misses may duplicate
        // this work once, but page decodes never serialize behind the cache.
        let decoded = Arc::new(decode_globals(encoded, options).map_err(map_err)?);
        self.globals_decodes.fetch_add(1, Ordering::Relaxed);
        let retained = decoded.retained_bytes().saturating_add(encoded.len());
        let caller_budget = options.limits.max_retained_bytes;
        if retained <= caller_budget.min(MAX_CACHED_GLOBALS_BYTES) {
            *lock_unpoisoned(&self.globals_cache) = Some(CachedGlobals {
                encoded: Arc::clone(encoded),
                limits: options.limits,
                decoded: Arc::clone(&decoded),
            });
        }
        Ok(decoded)
    }
}

fn copy_inverted_bitmap(
    bitmap: &MonoBitmap,
    limits: &DecodeLimits,
    px_budget: u64,
) -> Result<DecodedImage, ImageError> {
    let (width, height) = (bitmap.width(), bitmap.height());
    if width == 0 || height == 0 {
        return Err(ImageError::Decode("JBIG2: zero dimension".into()));
    }
    if u64::from(width) * u64::from(height) > px_budget {
        return Err(ImageError::TooLarge { width, height });
    }

    // The decoder's rows are MSB-first `u32` words, so their big-endian
    // bytes are exactly the packed Mono1 layout the engine wants:
    // `ceil(width / 8)` bytes per row, MSB = leftmost pixel. Its
    // `set bit = black` polarity is the opposite of PDF's, so every word
    // is inverted (black -> sample 0, white -> sample 1). Both happen in
    // one pass straight into the shared output allocation.
    let stride = (width as usize).div_ceil(8);
    let bytes = stride
        .checked_mul(height as usize)
        .ok_or_else(|| ImageError::Decode("JBIG2: size overflow".into()))?;
    if bytes as u64 > limits.max_output_bytes {
        return Err(ImageError::TooLarge { width, height });
    }

    let mut data = zeroed_arc(bytes);
    let Some(out) = Arc::get_mut(&mut data) else {
        return Err(ImageError::Decode(
            "JBIG2: output allocation unexpectedly became shared".into(),
        ));
    };
    for (y, dst) in out.chunks_exact_mut(stride).enumerate() {
        if y % 256 == 0 && limits.is_cancelled() {
            return Err(ImageError::Cancelled);
        }
        write_inverted_row(dst, bitmap.row(y as u32));
    }

    Ok(DecodedImage {
        width,
        height,
        format: DecodedFormat::Mono1,
        stride,
        data,
    })
}

#[inline]
fn write_inverted_row(dst: &mut [u8], src: &[u32]) {
    let (chunks, tail) = dst.as_chunks_mut::<4>();
    for (chunk, &w) in chunks.iter_mut().zip(src) {
        *chunk = (!w).to_be_bytes();
    }
    if !tail.is_empty()
        && let Some(&last_word) = src.get(chunks.len())
    {
        let bytes = (!last_word).to_be_bytes();
        tail.copy_from_slice(&bytes[..tail.len()]);
    }
}

#[allow(
    unsafe_code,
    reason = "Arc::new_zeroed_slice hands back MaybeUninit; see SAFETY comment"
)]
fn zeroed_arc(len: usize) -> Arc<[u8]> {
    let data = Arc::<[u8]>::new_zeroed_slice(len);
    // SAFETY: `new_zeroed_slice` initialized every `u8` to a valid zero value.
    unsafe { data.assume_init() }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn decoder_limits(limits: &DecodeLimits, px_budget: u64) -> Jbig2Limits {
    let defaults = Jbig2Limits::default();
    let retained_byte_budget = usize::try_from(limits.max_working_bytes)
        .unwrap_or(usize::MAX)
        .min(defaults.max_retained_bytes);
    Jbig2Limits {
        max_page_pixels: px_budget,
        max_region_pixels: px_budget,
        // Real scans encode a page-sized generic region as one symbol
        // (600 dpi A4 is ~31 Mpx), which the decoder's own 16 Mpx
        // symbol default rejects as malformed. PDFium has no such
        // symbol-specific cap, so our budget is the only one that
        // should apply here — otherwise the page renders blank.
        max_symbol_pixels: px_budget,
        max_total_dictionary_pixels: px_budget,
        // Retained dictionaries, regions and arithmetic contexts are part of
        // the renderer's decode working set, not just the final page.
        max_retained_bytes: retained_byte_budget,
        ..defaults
    }
}

/// Map a decoder error into the codec's error, keeping resource-limit failures
/// reported distinctly from malformed input.
fn map_err(e: DecodeError) -> ImageError {
    match &e {
        DecodeError::Limit(_) => ImageError::LimitExceeded(format!("JBIG2: {e}")),
        _ => ImageError::Decode(format!("JBIG2: {e}")),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    /// A 12×5 embedded JBIG2 generic-region stream (no file header, no globals)
    /// encoding an 'L' of black pixels: column 0 for all five rows, plus the
    /// bottom row's first six pixels. Produced by `encode_document_pdf_split`
    /// (generic config) from our own encoder — the exact bytes a PDF would
    /// carry in a `/JBIG2Decode` stream.
    const JBIG2_L_12X5: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x30, 0x00, 0x01, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x0c,
        0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x01, 0x2c, 0x00, 0x00, 0x01, 0x2c, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x02, 0x26, 0x00, 0x01, 0x00, 0x00, 0x00, 0x22, 0x00, 0x00, 0x00, 0x0c,
        0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
        0xff, 0xfd, 0xff, 0x02, 0xfe, 0xfe, 0xfe, 0xd2, 0x47, 0xc5, 0xc3, 0x1b, 0xff, 0xff, 0xac,
    ];

    /// Expected packed Mono1 output (stride 2, MSB-first) after the codec's
    /// polarity inversion: black -> sample bit 0, white -> bit 1. Column-0
    /// black clears bit 7 (`0x7f`); the bottom row's six black pixels clear the
    /// top six bits (`0x03`). Trailing 4 padding bits are 1.
    const EXPECT_L: &[u8] = &[0x7f, 0xff, 0x7f, 0xff, 0x7f, 0xff, 0x7f, 0xff, 0x03, 0xff];

    fn descriptor() -> ImageDescriptor {
        ImageDescriptor {
            width: 12,
            height: 5,
            bits_per_component: 1,
            color_space: None,
            is_mask: false,
            interpolate: false,
            filters: vec![StreamFilter::Jbig2],
            object: None,
        }
    }

    #[test]
    fn decodes_embedded_generic_region_with_pdf_polarity() {
        let codec = Jbig2Codec::new();
        let img = codec
            .decode(
                JBIG2_L_12X5,
                &descriptor(),
                &DecodeParameters::default(),
                &DecodeLimits::default(),
            )
            .expect("decode L fixture");

        assert_eq!((img.width, img.height), (12, 5));
        assert_eq!(img.format, DecodedFormat::Mono1);
        assert_eq!(img.stride, 2);
        assert_eq!(&*img.data, EXPECT_L);

        // A worker-local DecoderContext is reset and safely reusable.
        let again = codec
            .decode(
                JBIG2_L_12X5,
                &descriptor(),
                &DecodeParameters::default(),
                &DecodeLimits::default(),
            )
            .expect("repeat decode L fixture");
        assert_eq!(again.data, img.data);
    }

    #[test]
    fn cancellation_wins_over_malformed_input() {
        let limits = DecodeLimits {
            should_cancel: Some(Arc::new(|| true)),
            ..DecodeLimits::default()
        };
        let result = Jbig2Codec::new().decode(
            b"not a jbig2 stream",
            &descriptor(),
            &DecodeParameters::default(),
            &limits,
        );
        assert!(matches!(result, Err(ImageError::Cancelled)));
    }

    /// ISO 32000-1 §7.4.7 requires the embedded organization for a
    /// `/JBIG2Decode` stream, so standalone T.88 file magic must fail typed.
    #[test]
    fn standalone_file_header_is_rejected_in_embedded_stream() {
        let mut with_header = jbig2enc_rust::decode::file::FILE_MAGIC.to_vec();
        with_header.extend_from_slice(JBIG2_L_12X5);
        let err = Jbig2Codec::default().decode(
            &with_header,
            &descriptor(),
            &DecodeParameters::default(),
            &DecodeLimits::default(),
        );
        assert!(matches!(err, Err(ImageError::Decode(_))));
    }

    #[test]
    fn garbage_is_a_typed_error_not_a_panic() {
        let err = Jbig2Codec::default().decode(
            b"not a jbig2 stream at all",
            &descriptor(),
            &DecodeParameters::default(),
            &DecodeLimits::default(),
        );
        assert!(matches!(err, Err(ImageError::Decode(_))));
    }

    #[test]
    fn pixel_limit_is_enforced() {
        // JBIG2 is bilevel, so the budget is `max_pixels * 8` (one bit per
        // pixel — see `DecodeLimits::max_pixels_at_bpp`). 4 * 8 = 32 px still
        // rejects this 12×5 = 60 px page.
        let tight = DecodeLimits {
            max_pixels: 4,
            ..DecodeLimits::default()
        };
        let err = Jbig2Codec::default().decode(
            JBIG2_L_12X5,
            &descriptor(),
            &DecodeParameters::default(),
            &tight,
        );
        assert!(matches!(
            err,
            Err(ImageError::LimitExceeded(_)) | Err(ImageError::TooLarge { .. })
        ));
    }

    /// The bilevel budget is what lets 600 dpi scans through: a page over
    /// `max_pixels` but inside `max_pixels * 8` must decode, not blank out.
    #[test]
    fn bilevel_budget_admits_a_page_over_the_raw_pixel_cap() {
        let limits = DecodeLimits {
            max_pixels: 8,
            ..DecodeLimits::default()
        };
        let out = Jbig2Codec::default()
            .decode(
                JBIG2_L_12X5,
                &descriptor(),
                &DecodeParameters::default(),
                &limits,
            )
            .expect("60 px is over max_pixels=8 but inside the 64 px bilevel budget");
        assert_eq!((out.width, out.height), (12, 5));
    }

    #[test]
    fn renderer_byte_ceiling_limits_retained_decoder_state() {
        let limits = DecodeLimits {
            max_output_bytes: 8192,
            max_working_bytes: 4096,
            ..DecodeLimits::default()
        };
        let mapped = decoder_limits(&limits, limits.max_pixels_at_bpp(1));
        assert_eq!(mapped.max_retained_bytes, 4096);

        let loose = decoder_limits(&DecodeLimits::default(), u64::MAX);
        assert_eq!(
            loose.max_retained_bytes,
            Jbig2Limits::default().max_retained_bytes
        );
    }

    fn patterned_bitmap(width: u32, height: u32) -> MonoBitmap {
        let mut bm = MonoBitmap::new(width, height, false, &Jbig2Limits::default()).unwrap();
        for y in 0..height {
            for x in 0..width {
                bm.set(x, y, (x * 3 + y * 5) % 7 < 3);
            }
        }
        bm
    }

    #[test]
    fn word_wise_row_invert_matches_byte_reference_for_all_width_mod_32_and_offsets() {
        for width in [
            1u32, 7, 8, 9, 12, 16, 24, 25, 31, 32, 33, 40, 63, 64, 65, 97,
        ] {
            let bm = patterned_bitmap(width, 3);
            let img = copy_inverted_bitmap(&bm, &DecodeLimits::default(), u64::MAX).unwrap();
            assert_eq!(img.stride, (width as usize).div_ceil(8));

            for (y, row_bytes) in img.data.chunks_exact(img.stride).enumerate() {
                let mut expected = vec![0u8; img.stride];
                for (d, &w) in expected.chunks_mut(4).zip(bm.row(y as u32)) {
                    let inverted = (!w).to_be_bytes();
                    d.copy_from_slice(&inverted[..d.len()]);
                }
                assert_eq!(row_bytes, expected.as_slice(), "width={width}, y={y}");
            }
        }
    }

    #[test]
    fn release_idle_memory_trims_and_remains_reusable() {
        let codec = Jbig2Codec::new();
        let first = codec
            .decode(
                JBIG2_L_12X5,
                &descriptor(),
                &DecodeParameters::default(),
                &DecodeLimits::default(),
            )
            .expect("first decode");
        codec.release_idle_memory();
        let second = codec
            .decode(
                JBIG2_L_12X5,
                &descriptor(),
                &DecodeParameters::default(),
                &DecodeLimits::default(),
            )
            .expect("decode after release_idle_memory");
        assert_eq!(&*first.data, EXPECT_L);
        assert_eq!(second.data, first.data);
    }

    /// MSB-first bit packer for hand-built Huffman segments.
    #[derive(Default)]
    struct Bits {
        bytes: Vec<u8>,
        used: usize,
    }

    impl Bits {
        fn push(&mut self, value: u64, count: u8) {
            for shift in (0..count).rev() {
                if self.used.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                let bit = (value >> shift & 1) as u8;
                *self.bytes.last_mut().unwrap() |= bit << (7 - self.used % 8);
                self.used += 1;
            }
        }

        /// Append `value` coded with standard Huffman table B.`table`.
        fn value(&mut self, table: u8, value: i32) {
            let table = jbig2enc_rust::decode::huffman::standard_table(table).unwrap();
            let (code, len, offset, offset_len) = table.encode_value(value).unwrap();
            self.push(u64::from(code), len);
            self.push(offset, offset_len);
        }
    }

    const CHAIN_SYMBOL_SIDE: i32 = 16;

    /// A Huffman symbol dictionary adding `new` solid square symbols to
    /// `imported` ones and exporting all of them.
    fn dictionary_payload(imported: i32, new: i32) -> Vec<u8> {
        let mut bits = Bits::default();
        if new > 0 {
            bits.value(4, CHAIN_SYMBOL_SIDE); // height class
            bits.value(2, CHAIN_SYMBOL_SIDE); // first width, then unchanged
            for _ in 1..new {
                bits.value(2, 0);
            }
            bits.push(0b11_1111, 6); // out-of-band: end of height class
            bits.value(1, 0); // uncompressed collective bitmap follows
            let bytes = (new * CHAIN_SYMBOL_SIDE * CHAIN_SYMBOL_SIDE / 8) as usize;
            bits.bytes.resize(bits.bytes.len() + bytes, 0xff);
            bits.used = bits.bytes.len() * 8;
        }
        bits.value(1, 0); // skip none
        bits.value(1, imported + new); // export everything

        let mut payload = 1u16.to_be_bytes().to_vec(); // SDHUFF
        payload.extend((imported + new).to_be_bytes());
        payload.extend(new.to_be_bytes());
        payload.extend(bits.bytes);
        payload
    }

    /// Globals whose first dictionary defines `symbols` symbols and whose
    /// other `links - 1` dictionaries each re-export the previous one whole.
    fn chained_globals(symbols: i32, links: u32) -> Vec<u8> {
        let mut stream = Vec::new();
        for number in 0..links {
            let payload = if number == 0 {
                dictionary_payload(0, symbols)
            } else {
                dictionary_payload(symbols, 0)
            };
            stream.extend(number.to_be_bytes());
            stream.push(0); // symbol dictionary
            stream.push(u8::from(number > 0) << 5); // referred-to count
            match number.checked_sub(1) {
                None => {}
                Some(previous) if number <= 256 => stream.push(previous as u8),
                Some(previous) => stream.extend((previous as u16).to_be_bytes()),
            }
            stream.push(0); // page association: global
            stream.extend((payload.len() as u32).to_be_bytes());
            stream.extend(payload);
        }
        stream
    }

    /// Acrobat Capture shares one chain of cumulative symbol dictionaries
    /// across every page. The summed exports exceed the 256 MiB retained limit
    /// while the real footprint is tens of megabytes: it must decode, and it
    /// must be cached rather than decoded again for each page.
    #[test]
    fn cumulative_dictionary_globals_decode_and_are_cached() {
        const SYMBOLS: i32 = 10_000;
        const LINKS: u32 = 500;
        let symbol_bytes = CHAIN_SYMBOL_SIDE as usize * size_of::<u32>();
        let exports = SYMBOLS as usize * LINKS as usize;
        assert!(exports * symbol_bytes > Jbig2Limits::default().max_retained_bytes);

        let params = DecodeParameters {
            jbig2_globals: Some(chained_globals(SYMBOLS, LINKS).into()),
            ..DecodeParameters::default()
        };
        let codec = Jbig2Codec::new();
        let decode = || {
            let limits = DecodeLimits::default();
            let image = codec
                .decode(JBIG2_L_12X5, &descriptor(), &params, &limits)
                .expect("page over chained globals");
            assert_eq!(&*image.data, EXPECT_L);
            let cache = lock_unpoisoned(&codec.globals_cache);
            Arc::clone(&cache.as_ref().expect("globals are cached").decoded)
        };
        let first = decode();
        assert_eq!(
            first.retained_bytes(),
            SYMBOLS as usize * symbol_bytes + (exports - SYMBOLS as usize) * size_of::<usize>()
        );
        assert!(
            Arc::ptr_eq(&first, &decode()),
            "second page reuses the entry"
        );
    }
}
