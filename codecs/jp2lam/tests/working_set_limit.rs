//! `max_working_bytes` against the allocator: what a decode really holds at
//! its peak, on dense (noise) images, for every output path.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use jp2lam::{
    DecodeConcurrency, DecodeLimits, DecodeOutputFormat, DecodeRegion, DecodeRequest,
    DecodeResolution, DecodeResult, DecodeTarget, EncodeOptions, EncodeRequest, ImageView,
    Jp2LamError, Jp2StripDecoder, OutputFormat, RateControl, TilePolicy, decode_jp2_request,
    encode_view_with_request, prepare_jp2,
};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call forwards to `System` unchanged; the counters never touch
// the returned memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(now, Ordering::Relaxed);
        // SAFETY: the caller's contract is passed through.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller's contract is passed through.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Bytes allocated above the starting level at the peak of `run`.
fn peak_of<T>(run: impl FnOnce() -> T) -> (T, usize) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let value = run();
    (value, PEAK.load(Ordering::Relaxed) - base)
}

/// Incompressible samples, so no subband is empty and none goes unallocated.
fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9u32;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        })
        .collect()
}

const SIDE: u32 = 512;
const WORKERS: usize = 4;

struct Stream {
    name: String,
    bytes: Vec<u8>,
    packed: DecodeOutputFormat,
}

fn encode(
    name: &str,
    view: &ImageView<'_>,
    packed: DecodeOutputFormat,
    lossless: bool,
    tile: Option<u32>,
) -> Stream {
    let options = EncodeOptions {
        format: OutputFormat::Jp2,
        rate_control: Some(if lossless {
            RateControl::Lossless
        } else {
            RateControl::ApproxQuality(80)
        }),
        tile_policy: tile.map_or(TilePolicy::Single, |side| TilePolicy::Fixed {
            width: side,
            height: side,
        }),
        ..EncodeOptions::default()
    };
    let name = format!("{name} lossless={lossless} tile={tile:?}");
    let bytes = encode_view_with_request(view.clone(), &EncodeRequest::new(options))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    Stream {
        name,
        bytes,
        packed,
    }
}

fn request(output: DecodeOutputFormat, workers: usize, limit: usize) -> DecodeRequest {
    DecodeRequest {
        output,
        concurrency: DecodeConcurrency::Budgeted(workers),
        limits: DecodeLimits {
            max_working_bytes: limit,
            ..DecodeLimits::default()
        },
        ..DecodeRequest::default()
    }
}

/// The estimate a rejected request reports: the smallest limit it fits.
fn estimate(stream: &Stream, mut request: DecodeRequest) -> usize {
    // Room for the codestream structure, none for the planes.
    request.limits.max_working_bytes = 64 * 1024;
    let error = decode_jp2_request(&stream.bytes, &request).expect_err("planes cannot fit");
    reported_estimate(&error)
}

/// The working-set estimate in a limit error's message.
fn reported_estimate(error: &Jp2LamError) -> usize {
    assert!(error.is_limit_exceeded(), "{error:?}");
    let text = error.to_string();
    let digits = text
        .split_once("working set ")
        .and_then(|(_, rest)| rest.split_once(' '))
        .map(|(digits, _)| digits)
        .unwrap_or_else(|| panic!("no estimate in {text:?}"));
    digits.parse().expect("estimate")
}

/// Decode at exactly the estimate, then with room to spare: neither may
/// allocate past its limit, and a whole-image estimate may not be wildly
/// pessimistic (fixed overheads dominate a small region's).
fn check(stream: &Stream, base: &DecodeRequest) {
    let least = estimate(stream, base.clone());
    let mut tight = 0;
    for limit in [least, least * 2] {
        let mut request = base.clone();
        request.limits.max_working_bytes = limit;
        let (result, peak) = peak_of(|| decode_jp2_request(&stream.bytes, &request));
        result.unwrap_or_else(|error| panic!("{}: {request:?}: {error}", stream.name));
        assert!(
            peak <= limit,
            "{}: peak {peak} over limit {limit}: {request:?}",
            stream.name
        );
        tight = tight.max(peak);
    }
    let slack = WORKERS * 256 * 1024;
    assert!(
        base.region.is_some() || least <= tight * 2 + slack,
        "{}: estimate {least} for a peak of {tight}: {base:?}",
        stream.name
    );
}

fn check_strips(stream: &Stream, base: &DecodeRequest) {
    let prepared = prepare_jp2(&stream.bytes, &DecodeLimits::default()).expect("prepare");
    let mut starved = base.clone();
    starved.limits.max_working_bytes = 64 * 1024;
    let error = Jp2StripDecoder::new(&prepared, &starved)
        .err()
        .expect("strips cannot fit");
    let limit = reported_estimate(&error);
    let mut roomy = base.clone();
    roomy.limits.max_working_bytes = limit;
    let mut buffer = vec![0u8; SIDE as usize * 64 * 4];
    let ((), peak) = peak_of(|| {
        let mut strips = Jp2StripDecoder::new(&prepared, &roomy).expect("strips fit");
        let (width, _) = strips.decoded_dimensions();
        loop {
            let target = DecodeTarget {
                data: &mut buffer,
                width,
                height: 64,
                stride: width as usize * base.output.bytes_per_pixel(),
                format: base.output,
                premultiplied: false,
            };
            if strips.next_strip_into(64, target).expect("strip").is_none() {
                break;
            }
        }
    });
    assert!(
        peak <= limit,
        "{}: strips peak {peak} over {limit}",
        stream.name
    );
}

fn check_stream(stream: &Stream) {
    let region = DecodeRegion {
        x: 50,
        y: 50,
        width: 256,
        height: 256,
    };
    let outputs = [stream.packed, DecodeOutputFormat::NativePlanarI32];
    for case in 0..16usize {
        let workers = if case & 2 == 0 { 1 } else { WORKERS };
        let base = DecodeRequest {
            resolution: DecodeResolution::ReduceLevels((case >> 3) as u8),
            region: (case & 4 != 0).then_some(region),
            ..request(outputs[case & 1], workers, usize::MAX)
        };
        check(stream, &base);
    }
    check_strips(stream, &request(stream.packed, 1, usize::MAX));
}

/// One test, so nothing else allocates while a peak is measured.
#[test]
fn working_set_limit_bounds_real_allocation() {
    let pixels = (SIDE * SIDE) as usize;
    let data = noise(pixels * 4);
    let gray = ImageView::from_gray8(SIDE, SIDE, &data[..pixels]).expect("gray");
    let rgb = ImageView::from_rgb8_interleaved(SIDE, SIDE, &data[..pixels * 3]).expect("rgb");
    let sycc = ImageView::from_sycc8_interleaved(SIDE, SIDE, &data[..pixels * 3]).expect("sycc");
    let rgba = ImageView::from_rgba8_interleaved(SIDE, SIDE, &data).expect("rgba");
    let cmyk = ImageView::from_cmyk8_interleaved(SIDE, SIDE, &data).expect("cmyk");
    use DecodeOutputFormat::{Cmyk8, Gray8, Rgb8, Rgba8};
    let streams = [
        encode("gray", &gray, Gray8, false, None),
        encode("gray", &gray, Gray8, true, Some(150)),
        encode("gray", &gray, Gray8, false, Some(350)),
        encode("rgb", &rgb, Rgb8, false, None),
        encode("rgb", &rgb, Rgb8, true, None),
        encode("rgb", &rgb, Rgb8, false, Some(128)),
        encode("rgb", &rgb, Rgb8, false, Some(350)),
        encode("rgba", &rgba, Rgba8, false, None),
        encode("cmyk", &cmyk, Cmyk8, false, None),
        encode("cmyk", &cmyk, Cmyk8, true, Some(350)),
        encode("sycc", &sycc, Rgb8, true, Some(350)),
    ];
    for stream in &streams {
        check_stream(stream);
    }

    // A limit too small for the whole image still serves a reduced decode of
    // it, and one too small for four tiles at once decodes them in turn.
    let single = &streams[3];
    let full = request(Rgb8, 1, 2 << 20);
    let error = decode_jp2_request(&single.bytes, &full).expect_err("full size needs more");
    assert!(error.is_limit_exceeded(), "{error:?}");
    let quarter = DecodeRequest {
        resolution: DecodeResolution::ReduceLevels(2),
        ..full
    };
    decode_jp2_request(&single.bytes, &quarter).expect("quarter size fits");

    let tiled = &streams[6];
    let roomy = request(Rgb8, WORKERS, usize::MAX);
    let least = estimate(tiled, roomy.clone());
    let in_turn =
        decode_jp2_request(&tiled.bytes, &request(Rgb8, WORKERS, least)).expect("in turn");
    let at_once = decode_jp2_request(&tiled.bytes, &roomy).expect("at once");
    let (DecodeResult::Raster(in_turn), DecodeResult::Raster(at_once)) = (in_turn, at_once) else {
        panic!("packed output expected");
    };
    assert!(
        in_turn.data == at_once.data,
        "tile parallelism changed the pixels"
    );
}
