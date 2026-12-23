//! Raw-byte JPEG 2000 (`/JPXDecode` -> `jp2lam`) fuzzer covering full decode,
//! resolution reduction inspection, metadata inspection, and region decode.

#![no_main]

use exprim::image::codec::ImageCodec;
use exprim::image::{DecodeParameters, ImageDescriptor, JpxCodec, StreamFilter};
use exprim::color::{ColorSpaceDesc, ColorSpaceFamily};
use exprim_fuzz::limits::codec_decode_limits;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 || data.len() > 1024 * 1024 {
        return;
    }
    let flags = data[0];
    let w = 1 + u32::from(data[1]);
    let h = 1 + u32::from(data[2]);
    let target_side = u32::from(data[3]);
    let payload = &data[4..];

    let color_space = match flags & 0x03 {
        0 => None,
        1 => Some(ColorSpaceDesc { family: ColorSpaceFamily::DeviceGray, components: 1, object: None }),
        2 => Some(ColorSpaceDesc { family: ColorSpaceFamily::DeviceRgb, components: 3, object: None }),
        _ => Some(ColorSpaceDesc { family: ColorSpaceFamily::DeviceCmyk, components: 4, object: None }),
    };
    let descriptor = ImageDescriptor {
        width: w,
        height: h,
        bits_per_component: 8,
        color_space,
        is_mask: (flags & 0x04) != 0,
        interpolate: false,
        filters: vec![StreamFilter::Jpx],
        object: None,
    };
    let target_size = if target_side > 0 && (flags & 0x08) != 0 {
        Some((target_side, target_side))
    } else {
        None
    };
    let params = DecodeParameters {
        ignore_alpha: (flags & 0x10) != 0,
        target_size,
        ..DecodeParameters::default()
    };
    let limits = codec_decode_limits(1 << 20, 16 << 20);
    let codec = JpxCodec::with_buffer_pool_bytes(4 << 20);

    let _ = codec.inspect_color_metadata(payload, &limits);
    let _ = codec.reduction_level(payload, &descriptor, &params, &limits);
    if let Ok(decoded) = codec.decode(payload, &descriptor, &params, &limits) {
        let rw = decoded.width.min(32);
        let rh = decoded.height.min(32);
        if rw > 0 && rh > 0 {
            let _ = codec.decode_region(payload, &descriptor, &params, (0, 0, rw, rh), &limits);
        }
    }
    codec.release_idle_memory();
});
