//! Stream filter encoders and real image-codec payload generators for the
//! structure-aware PDF fuzzer.

use std::io::Write;

use arbitrary::Arbitrary;
use flate2::Compression;
use flate2::write::ZlibEncoder;

/// PDF general stream filter applied to content, form, or raw image streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum StreamEncoding {
    Raw,
    Flate,
    FlatePngSub,
    AsciiHex,
    Ascii85,
    RunLength,
    ChainedA85Flate,
}

impl StreamEncoding {
    /// Encode `raw` and return `(filter_dict_fragment, encoded_bytes)`.
    pub fn encode(self, raw: &[u8]) -> (&'static str, Vec<u8>) {
        match self {
            Self::Raw => ("", raw.to_vec()),
            Self::Flate => ("/Filter/FlateDecode", zlib_encode(raw)),
            Self::FlatePngSub => (
                "/Filter/FlateDecode/DecodeParms<</Predictor 11/Colors 1/BitsPerComponent 8/Columns 8>>",
                zlib_encode(&png_sub_encode(raw, 8)),
            ),
            Self::AsciiHex => ("/Filter/ASCIIHexDecode", ascii_hex_encode(raw)),
            Self::Ascii85 => ("/Filter/ASCII85Decode", ascii85_encode(raw)),
            Self::RunLength => ("/Filter/RunLengthDecode", run_length_encode(raw)),
            Self::ChainedA85Flate => (
                "/Filter[/ASCII85Decode/FlateDecode]",
                ascii85_encode(&zlib_encode(raw)),
            ),
        }
    }
}

pub fn zlib_encode(raw: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    let _ = enc.write_all(raw);
    enc.finish().unwrap_or_else(|_| raw.to_vec())
}

fn png_sub_encode(raw: &[u8], cols: usize) -> Vec<u8> {
    let padded_len = raw.len().next_multiple_of(cols);
    let mut padded = Vec::with_capacity(padded_len);
    padded.extend_from_slice(raw);
    padded.resize(padded_len, b' ');
    let mut out = Vec::with_capacity(padded.len() + padded.len() / cols);
    for row in padded.chunks_exact(cols) {
        out.push(1); // PNG Sub filter tag
        let mut prev = 0u8;
        for &b in row {
            out.push(b.wrapping_sub(prev));
            prev = b;
        }
    }
    out
}

fn ascii_hex_encode(raw: &[u8]) -> Vec<u8> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = Vec::with_capacity(raw.len() * 2 + 1);
    for &b in raw {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 0x0F) as usize]);
    }
    out.push(b'>');
    out
}

fn ascii85_encode(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() * 5 / 4 + 4);
    for chunk in raw.chunks(4) {
        if chunk.len() == 4 && chunk == [0, 0, 0, 0] {
            out.push(b'z');
            continue;
        }
        let mut padded = [0u8; 4];
        padded[..chunk.len()].copy_from_slice(chunk);
        let mut v = u32::from_be_bytes(padded);
        let mut digits = [0u8; 5];
        for slot in digits.iter_mut().rev() {
            *slot = (v % 85) as u8 + b'!';
            v /= 85;
        }
        out.extend_from_slice(&digits[..chunk.len() + 1]);
    }
    out.extend_from_slice(b"~>");
    out
}

fn run_length_encode(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / 64 + 2);
    for chunk in raw.chunks(128) {
        out.push((chunk.len() - 1) as u8);
        out.extend_from_slice(chunk);
    }
    out.push(128); // EOD
    out
}

/// Image codec & pixel layout chosen for an embedded PDF image XObject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum ImageCodecSpec {
    RawGray8,
    FlateRgb8,
    FlateCmyk8,
    FlateGray1,
    FlateGray4,
    IndexedRgb8,
    JpegGray,
    JpegRgb,
    JpegCmyk,
    Jp2GrayLossless,
    Jp2RgbLossy,
    Jbig2Standalone,
    Jbig2WithGlobals,
    CcittG4,
    ImageMask1,
}

/// Encoded image XObject ready to be added as a PDF stream.
pub struct EncodedImage {
    pub dict: String,
    pub data: Vec<u8>,
    pub globals: Option<Vec<u8>>,
    pub width: u16,
    pub height: u16,
    pub is_bilevel: bool,
}

/// Synthesize a deterministic, valid image stream for `spec` with bounded size.
pub fn build_image(
    spec: ImageCodecSpec,
    width: u16,
    height: u16,
    seed: u8,
    globals_obj: Option<u32>,
) -> EncodedImage {
    let w = width.clamp(4, 96);
    let h = height.clamp(4, 96);
    match spec {
        ImageCodecSpec::RawGray8 => encode_raw_gray8(w, h, seed),
        ImageCodecSpec::FlateRgb8 => encode_flate_rgb8(w, h, seed),
        ImageCodecSpec::FlateCmyk8 => encode_flate_cmyk8(w, h, seed),
        ImageCodecSpec::FlateGray1 => encode_flate_gray1(w, h, seed, false),
        ImageCodecSpec::FlateGray4 => encode_flate_gray4(w, h, seed),
        ImageCodecSpec::IndexedRgb8 => encode_indexed_rgb8(w, h, seed),
        ImageCodecSpec::JpegGray => encode_jpeg(w, h, seed, 1),
        ImageCodecSpec::JpegRgb => encode_jpeg(w, h, seed, 3),
        ImageCodecSpec::JpegCmyk => encode_jpeg(w, h, seed, 4),
        ImageCodecSpec::Jp2GrayLossless => encode_jp2(w, h, seed, false),
        ImageCodecSpec::Jp2RgbLossy => encode_jp2(w, h, seed, true),
        ImageCodecSpec::Jbig2Standalone => encode_jbig2(w, h, seed, None),
        ImageCodecSpec::Jbig2WithGlobals => encode_jbig2(w, h, seed, globals_obj),
        ImageCodecSpec::CcittG4 => encode_ccitt_g4(w, h),
        ImageCodecSpec::ImageMask1 => encode_flate_gray1(w, h, seed, true),
    }
}

fn gray_pattern(w: u16, h: u16, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(usize::from(w) * usize::from(h));
    for y in 0..h {
        for x in 0..w {
            let v = ((u32::from(x) * 13 + u32::from(y) * 7 + u32::from(seed) * 29) & 0xFF) as u8;
            out.push(v);
        }
    }
    out
}

fn rgb_pattern(w: u16, h: u16, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(usize::from(w) * usize::from(h) * 3);
    for y in 0..h {
        for x in 0..w {
            out.push(((u32::from(x) * 9 + u32::from(seed) * 17) & 0xFF) as u8);
            out.push(((u32::from(y) * 11 + u32::from(seed) * 31) & 0xFF) as u8);
            out.push(((u32::from(x + y) * 5 + 40) & 0xFF) as u8);
        }
    }
    out
}

fn cmyk_pattern(w: u16, h: u16, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(usize::from(w) * usize::from(h) * 4);
    for y in 0..h {
        for x in 0..w {
            out.push(((u32::from(x) * 7 + u32::from(seed) * 13) & 0x7F) as u8);
            out.push(((u32::from(y) * 7 + 32) & 0x7F) as u8);
            out.push(((u32::from(x ^ y) * 5) & 0x7F) as u8);
            out.push(16);
        }
    }
    out
}

fn encode_raw_gray8(w: u16, h: u16, seed: u8) -> EncodedImage {
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 8/ColorSpace/DeviceGray"
        ),
        data: gray_pattern(w, h, seed),
        globals: None,
        width: w,
        height: h,
        is_bilevel: false,
    }
}

fn encode_flate_rgb8(w: u16, h: u16, seed: u8) -> EncodedImage {
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 8/ColorSpace/DeviceRGB/Filter/FlateDecode"
        ),
        data: zlib_encode(&rgb_pattern(w, h, seed)),
        globals: None,
        width: w,
        height: h,
        is_bilevel: false,
    }
}

fn encode_flate_cmyk8(w: u16, h: u16, seed: u8) -> EncodedImage {
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 8/ColorSpace/DeviceCMYK/Filter/FlateDecode"
        ),
        data: zlib_encode(&cmyk_pattern(w, h, seed)),
        globals: None,
        width: w,
        height: h,
        is_bilevel: false,
    }
}

fn encode_flate_gray1(w: u16, h: u16, seed: u8, stencil: bool) -> EncodedImage {
    let stride = usize::from(w).div_ceil(8);
    let mut raw = vec![0u8; stride * usize::from(h)];
    for (idx, byte) in raw.iter_mut().enumerate() {
        *byte = ((idx as u8).wrapping_mul(37)).wrapping_add(seed) ^ 0xAA;
    }
    let dict = if stencil {
        format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 1/ImageMask true/Filter/FlateDecode"
        )
    } else {
        format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 1/ColorSpace/DeviceGray/Filter/FlateDecode"
        )
    };
    EncodedImage {
        dict,
        data: zlib_encode(&raw),
        globals: None,
        width: w,
        height: h,
        is_bilevel: true,
    }
}

fn encode_flate_gray4(w: u16, h: u16, seed: u8) -> EncodedImage {
    let stride = usize::from(w).div_ceil(2);
    let mut raw = vec![0u8; stride * usize::from(h)];
    for (idx, byte) in raw.iter_mut().enumerate() {
        *byte = ((idx as u8).wrapping_mul(19)).wrapping_add(seed);
    }
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 4/ColorSpace/DeviceGray/Filter/FlateDecode"
        ),
        data: zlib_encode(&raw),
        globals: None,
        width: w,
        height: h,
        is_bilevel: false,
    }
}

fn encode_indexed_rgb8(w: u16, h: u16, seed: u8) -> EncodedImage {
    let raw: Vec<u8> = gray_pattern(w, h, seed).into_iter().map(|v| v & 3).collect();
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 8\
             /ColorSpace[/Indexed/DeviceRGB 3 <102030 C04020 20A040 F0D010>]\
             /Filter/FlateDecode"
        ),
        data: zlib_encode(&raw),
        globals: None,
        width: w,
        height: h,
        is_bilevel: false,
    }
}

fn encode_jpeg(w: u16, h: u16, seed: u8, comps: u8) -> EncodedImage {
    let mut data = Vec::new();
    let encoder = jpeg_encoder::Encoder::new(&mut data, 80);
    let (pixels, color_type, cs) = match comps {
        1 => (
            gray_pattern(w, h, seed),
            jpeg_encoder::ColorType::Luma,
            "/DeviceGray",
        ),
        4 => (
            cmyk_pattern(w, h, seed),
            jpeg_encoder::ColorType::Cmyk,
            "/DeviceCMYK",
        ),
        _ => (
            rgb_pattern(w, h, seed),
            jpeg_encoder::ColorType::Rgb,
            "/DeviceRGB",
        ),
    };
    if encoder.encode(&pixels, w, h, color_type).is_err() {
        return encode_raw_gray8(w, h, seed);
    }
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 8/ColorSpace{cs}/Filter/DCTDecode"
        ),
        data,
        globals: None,
        width: w,
        height: h,
        is_bilevel: false,
    }
}

fn encode_jp2(w: u16, h: u16, seed: u8, rgb_lossy: bool) -> EncodedImage {
    let img_res = if rgb_lossy {
        jp2lam::Image::from_rgb_bytes(u32::from(w), u32::from(h), &rgb_pattern(w, h, seed))
    } else {
        jp2lam::Image::from_gray_bytes(u32::from(w), u32::from(h), &gray_pattern(w, h, seed))
    };
    let Ok(image) = img_res else {
        return encode_raw_gray8(w, h, seed);
    };
    let opts = if rgb_lossy {
        jp2lam::EncodeOptions::photo(75, jp2lam::OutputFormat::Jp2)
    } else {
        jp2lam::EncodeOptions::default()
    };
    let Ok(data) = jp2lam::encode(&image, &opts) else {
        return encode_raw_gray8(w, h, seed);
    };
    let cs = if rgb_lossy {
        "/DeviceRGB"
    } else {
        "/DeviceGray"
    };
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 8/ColorSpace{cs}/Filter/JPXDecode"
        ),
        data,
        globals: None,
        width: w,
        height: h,
        is_bilevel: false,
    }
}

/// Minimal valid JBIG2Globals stream: one empty Huffman symbol dictionary.
const JBIG2_EMPTY_GLOBALS: &[u8] = &[
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

fn encode_jbig2(w: u16, h: u16, seed: u8, globals_obj: Option<u32>) -> EncodedImage {
    let mut pixels = vec![0u8; usize::from(w) * usize::from(h)];
    for y in 0..usize::from(h) {
        for x in 0..usize::from(w) {
            let on = ((x + y + usize::from(seed)) % 5 == 0) || (x == 1 && y < usize::from(h));
            pixels[y * usize::from(w) + x] = if on { 255 } else { 0 };
        }
    }
    let Ok(encoded) = jbig2enc_rust::encode_single_image(&pixels, u32::from(w), u32::from(h), true)
    else {
        return encode_flate_gray1(w, h, seed, false);
    };
    let (data, globals, parms) = match (globals_obj, encoded.global_data) {
        (Some(id), Some(g)) if !g.is_empty() => (
            encoded.page_data,
            Some(g),
            format!("/DecodeParms<</JBIG2Globals {id} 0 R>>"),
        ),
        (Some(id), _) => (
            encoded.page_data,
            Some(JBIG2_EMPTY_GLOBALS.to_vec()),
            format!("/DecodeParms<</JBIG2Globals {id} 0 R>>"),
        ),
        (None, Some(mut g)) if !g.is_empty() => {
            g.extend_from_slice(&encoded.page_data);
            (g, None, String::new())
        }
        (None, _) => (encoded.page_data, None, String::new()),
    };
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 1/ColorSpace/DeviceGray/Filter/JBIG2Decode{parms}"
        ),
        data,
        globals,
        width: w,
        height: h,
        is_bilevel: true,
    }
}

fn encode_ccitt_g4(w: u16, h: u16) -> EncodedImage {
    // Group 4: `0xFF` bytes repeat the initial all-white reference line cleanly.
    let data = vec![0xFFu8; usize::from(w).div_ceil(8) * usize::from(h).min(2) + 4];
    EncodedImage {
        dict: format!(
            "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
             /BitsPerComponent 1/ColorSpace/DeviceGray/Filter/CCITTFaxDecode\
             /DecodeParms<</K -1/Columns {w}/Rows {h}/EndOfBlock false>>"
        ),
        data,
        globals: None,
        width: w,
        height: h,
        is_bilevel: true,
    }
}
