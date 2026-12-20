use crate::error::{Jp2LamError, Result};
use crate::model::{
    ChannelRole, ColorEncoding, ComponentView, ContainerConformance, ExtendedColorEncoding,
    ExtendedIccComponentModel, IccComponentModel, ImageView, validate_restricted_icc,
};
use std::io::Write;

const JP2_SIGNATURE_BOX_LEN: u32 = 12;
const JP2_FILE_TYPE_BOX_LEN: u32 = 20;
const JP2_RREQ_BOX_LEN: u32 = 18;
const JP2_IMAGE_HEADER_BOX_LEN: u32 = 22;
const JP2_ENUM_CMYK: u32 = 12;
const JP2_ENUM_CIELAB: u32 = 14;
const JP2_ENUM_SRGB: u32 = 16;
const JP2_ENUM_GRAY: u32 = 17;
const JP2_ENUM_SYCC: u32 = 18;
const JP2_COMPRESSION_TYPE_J2K: u8 = 7;

#[allow(dead_code)]
pub(crate) fn wrap_codestream_view(
    image: &ImageView<'_>,
    color_encoding: &ColorEncoding,
    codestream: &[u8],
) -> Result<Vec<u8>> {
    let extended = ExtendedColorEncoding::from_color_encoding(color_encoding);
    wrap_codestream_extended(image, &extended, None, codestream)
}

pub(crate) fn wrap_codestream_extended(
    image: &ImageView<'_>,
    color_encoding: &ExtendedColorEncoding,
    channel_roles: Option<&[ChannelRole]>,
    codestream: &[u8],
) -> Result<Vec<u8>> {
    wrap_codestream_metadata(
        image.width,
        image.height,
        &image.components,
        color_encoding,
        channel_roles,
        codestream,
    )
}

#[allow(dead_code)]
pub(crate) fn write_jp2_header_for_view<W: Write>(
    image: &ImageView<'_>,
    color_encoding: &ColorEncoding,
    codestream_len: usize,
    writer: &mut W,
) -> Result<()> {
    let extended = ExtendedColorEncoding::from_color_encoding(color_encoding);
    write_jp2_header_extended(image, &extended, None, codestream_len, writer)
}

pub(crate) fn write_jp2_header_extended<W: Write>(
    image: &ImageView<'_>,
    color_encoding: &ExtendedColorEncoding,
    channel_roles: Option<&[ChannelRole]>,
    codestream_len: usize,
    writer: &mut W,
) -> Result<()> {
    write_jp2_header_metadata(
        image.width,
        image.height,
        &image.components,
        color_encoding,
        channel_roles,
        codestream_len,
        writer,
    )
}

pub(crate) fn jp2_header_len_extended(
    image: &ImageView<'_>,
    color_encoding: &ExtendedColorEncoding,
    channel_roles: Option<&[ChannelRole]>,
    codestream_len: usize,
) -> Result<usize> {
    let codestream_header = codestream_box_header(codestream_len)?;
    let (_, bpcc) = jp2_component_depths(&image.components)?;
    let bpcc_box_len = bpcc.as_ref().map_or(0, |values| 8 + values.len() as u32);
    let is_jpx = uses_jpx_container(color_encoding);
    let rreq_len = if is_jpx { JP2_RREQ_BOX_LEN as usize } else { 0 };
    let color_box_len = color_spec_box_len(color_encoding)?;
    let cdef = channel_definition_box(image.components.len(), color_encoding, channel_roles);
    let jp2_header_box_len =
        8 + JP2_IMAGE_HEADER_BOX_LEN + bpcc_box_len + color_box_len + cdef.len() as u32;
    Ok(JP2_SIGNATURE_BOX_LEN as usize
        + JP2_FILE_TYPE_BOX_LEN as usize
        + rreq_len
        + jp2_header_box_len as usize
        + codestream_header.len())
}

/// Largest codestream that fits a complete JP2 file. Only the jp2c box
/// changes size with its payload. There are eight file sizes just above
/// the largest short box where extending its header buys no extra payload.
pub(crate) fn codestream_capacity(
    image: &ImageView<'_>,
    color_encoding: &ExtendedColorEncoding,
    channel_roles: Option<&[ChannelRole]>,
    file_bytes: u64,
) -> Result<Option<u64>> {
    let overhead = jp2_header_len_extended(image, color_encoding, channel_roles, 0)? as u64;
    let short_max = u64::from(u32::MAX) - 8;
    Ok(file_bytes.checked_sub(overhead).map(|available| {
        if available <= short_max {
            available
        } else {
            (available - 8).max(short_max)
        }
    }))
}

fn uses_jpx_container(color_encoding: &ExtendedColorEncoding) -> bool {
    match color_encoding {
        ExtendedColorEncoding::Gray
        | ExtendedColorEncoding::Srgb
        | ExtendedColorEncoding::Sycc
        | ExtendedColorEncoding::Cmyk => false,
        ExtendedColorEncoding::CieLab { .. } | ExtendedColorEncoding::DeviceN { .. } => true,
        ExtendedColorEncoding::IccProfile {
            bytes,
            component_model,
            conformance,
        } => {
            if *conformance == ContainerConformance::LegacyJp2Icc {
                return false;
            }
            let legacy = match component_model {
                ExtendedIccComponentModel::Gray => Some(IccComponentModel::Gray),
                ExtendedIccComponentModel::Rgb => Some(IccComponentModel::Rgb),
                _ => None,
            };
            !legacy.is_some_and(|model| validate_restricted_icc(bytes, model).is_ok())
        }
    }
}

fn rreq_feature_code(color_encoding: &ExtendedColorEncoding) -> u16 {
    match color_encoding {
        ExtendedColorEncoding::IccProfile { .. } => 44, // ISO 15444-2 Any ICC
        ExtendedColorEncoding::CieLab { .. } => 19,     // ISO 15444-2 CIELab
        ExtendedColorEncoding::DeviceN { .. } => 45,
        _ => 1,
    }
}

fn wrap_codestream_metadata(
    width: u32,
    height: u32,
    components: &[ComponentView<'_>],
    color_encoding: &ExtendedColorEncoding,
    channel_roles: Option<&[ChannelRole]>,
    codestream: &[u8],
) -> Result<Vec<u8>> {
    let codestream_header = codestream_box_header(codestream.len())?;
    let (shared_bpc, bpcc) = jp2_component_depths(components)?;
    let bpcc_box_len = bpcc.as_ref().map_or(0, |values| 8 + values.len() as u32);
    let is_jpx = uses_jpx_container(color_encoding);
    let rreq_len = if is_jpx { JP2_RREQ_BOX_LEN as usize } else { 0 };
    let color_box_len = color_spec_box_len(color_encoding)?;
    let cdef = channel_definition_box(components.len(), color_encoding, channel_roles);
    let jp2_header_box_len =
        8 + JP2_IMAGE_HEADER_BOX_LEN + bpcc_box_len + color_box_len + cdef.len() as u32;
    let total_len = JP2_SIGNATURE_BOX_LEN as usize
        + JP2_FILE_TYPE_BOX_LEN as usize
        + rreq_len
        + jp2_header_box_len as usize
        + codestream_header.len()
        + codestream.len();
    let mut out = Vec::with_capacity(total_len);

    write_box_header(&mut out, JP2_SIGNATURE_BOX_LEN, b"jP  ");
    out.extend_from_slice(&[0x0d, 0x0a, 0x87, 0x0a]);

    write_box_header(&mut out, JP2_FILE_TYPE_BOX_LEN, b"ftyp");
    let brand = if is_jpx { b"jpx " } else { b"jp2 " };
    out.extend_from_slice(brand);
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(brand);

    if is_jpx {
        write_rreq_box(&mut out, rreq_feature_code(color_encoding));
    }

    write_box_header(&mut out, jp2_header_box_len, b"jp2h");

    write_box_header(&mut out, JP2_IMAGE_HEADER_BOX_LEN, b"ihdr");
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&(components.len() as u16).to_be_bytes());
    out.push(shared_bpc);
    out.push(JP2_COMPRESSION_TYPE_J2K);
    out.push(0);
    out.push(0);

    if let Some(values) = bpcc {
        write_box_header(&mut out, 8 + values.len() as u32, b"bpcc");
        out.extend_from_slice(&values);
    }

    write_color_spec(&mut out, color_encoding, is_jpx)?;
    out.extend_from_slice(&cdef);

    out.extend_from_slice(&codestream_header);
    out.extend_from_slice(codestream);

    Ok(out)
}

fn write_jp2_header_metadata<W: Write>(
    width: u32,
    height: u32,
    components: &[ComponentView<'_>],
    color_encoding: &ExtendedColorEncoding,
    channel_roles: Option<&[ChannelRole]>,
    codestream_len: usize,
    writer: &mut W,
) -> Result<()> {
    let codestream_header = codestream_box_header(codestream_len)?;
    let (shared_bpc, bpcc) = jp2_component_depths(components)?;
    let bpcc_box_len = bpcc.as_ref().map_or(0, |values| 8 + values.len() as u32);
    let is_jpx = uses_jpx_container(color_encoding);
    let color_box_len = color_spec_box_len(color_encoding)?;
    let cdef = channel_definition_box(components.len(), color_encoding, channel_roles);
    let jp2_header_box_len =
        8 + JP2_IMAGE_HEADER_BOX_LEN + bpcc_box_len + color_box_len + cdef.len() as u32;

    write_box_header_to(writer, JP2_SIGNATURE_BOX_LEN, b"jP  ")?;
    write_all(writer, &[0x0d, 0x0a, 0x87, 0x0a])?;

    write_box_header_to(writer, JP2_FILE_TYPE_BOX_LEN, b"ftyp")?;
    let brand = if is_jpx { b"jpx " } else { b"jp2 " };
    write_all(writer, brand)?;
    write_all(writer, &0u32.to_be_bytes())?;
    write_all(writer, brand)?;

    if is_jpx {
        let mut rreq = Vec::with_capacity(JP2_RREQ_BOX_LEN as usize);
        write_rreq_box(&mut rreq, rreq_feature_code(color_encoding));
        write_all(writer, &rreq)?;
    }

    write_box_header_to(writer, jp2_header_box_len, b"jp2h")?;

    write_box_header_to(writer, JP2_IMAGE_HEADER_BOX_LEN, b"ihdr")?;
    write_all(writer, &height.to_be_bytes())?;
    write_all(writer, &width.to_be_bytes())?;
    write_all(writer, &(components.len() as u16).to_be_bytes())?;
    write_all(writer, &[shared_bpc, JP2_COMPRESSION_TYPE_J2K, 0, 0])?;

    if let Some(values) = bpcc {
        write_box_header_to(writer, 8 + values.len() as u32, b"bpcc")?;
        write_all(writer, &values)?;
    }

    write_color_spec_to(writer, color_encoding, is_jpx)?;
    write_all(writer, &cdef)?;

    write_all(writer, &codestream_header)
}

fn write_rreq_box(out: &mut Vec<u8>, feature_code: u16) {
    write_box_header(out, JP2_RREQ_BOX_LEN, b"rreq");
    out.push(1); // ML = 1 byte
    out.push(0x01); // FUAM
    out.push(0x01); // DCM
    out.extend_from_slice(&1u16.to_be_bytes()); // NSF = 1 standard feature
    out.extend_from_slice(&feature_code.to_be_bytes());
    out.push(0x01); // SM
    out.extend_from_slice(&0u16.to_be_bytes()); // NVF = 0 vendor features
}

/// The channel definition box (I.5.3.6) emitted when explicit `channel_roles`
/// are supplied, when `DeviceN` is used, or when the image carries a trailing
/// opacity channel (`component_count == colour + 1`).
fn channel_definition_box(
    component_count: usize,
    color_encoding: &ExtendedColorEncoding,
    channel_roles: Option<&[ChannelRole]>,
) -> Vec<u8> {
    if let Some(roles) = channel_roles
        && !roles.is_empty()
    {
        return encode_cdef_roles(roles);
    }
    let colour = color_encoding.colour_channel_count();
    if matches!(color_encoding, ExtendedColorEncoding::DeviceN { .. }) {
        let roles = vec![ChannelRole::UnspecifiedAuxiliary; component_count];
        return encode_cdef_roles(&roles);
    }
    if component_count != colour + 1 {
        return Vec::new();
    }
    let mut roles = Vec::with_capacity(component_count);
    for channel in 0..colour as u16 {
        roles.push(ChannelRole::Color(channel + 1));
    }
    roles.push(ChannelRole::UnassociatedAlpha);
    encode_cdef_roles(&roles)
}

fn encode_cdef_roles(roles: &[ChannelRole]) -> Vec<u8> {
    let entries = roles.len() as u16;
    let mut out = Vec::with_capacity(10 + 6 * roles.len());
    write_box_header(&mut out, 10 + 6 * u32::from(entries), b"cdef");
    out.extend_from_slice(&entries.to_be_bytes());
    for (channel, role) in roles.iter().enumerate() {
        let (typ, asoc) = match *role {
            ChannelRole::Color(assoc) => (0u16, assoc),
            ChannelRole::UnassociatedAlpha => (1u16, 0u16),
            ChannelRole::PremultipliedAlpha => (2u16, 0u16),
            ChannelRole::UnspecifiedAuxiliary => (65535u16, 0u16),
        };
        out.extend_from_slice(&(channel as u16).to_be_bytes());
        out.extend_from_slice(&typ.to_be_bytes());
        out.extend_from_slice(&asoc.to_be_bytes());
    }
    out
}

/// ISO/IEC 15444-1 Annex I.5.3.1/I.5.3.2: BPC is `precision - 1`
/// with signedness in the high bit. Mixed component depths use BPC=255 and a
/// `bpcc` box containing one equivalent value per SIZ component.
fn jp2_component_depths(components: &[ComponentView<'_>]) -> Result<(u8, Option<Vec<u8>>)> {
    let values = components
        .iter()
        .map(|component| {
            let precision = u8::try_from(component.precision).map_err(|_| {
                Jp2LamError::EncodeFailed("component precision exceeds JP2 BPC range".into())
            })?;
            Ok((if component.signed { 0x80 } else { 0 }) | (precision - 1))
        })
        .collect::<Result<Vec<_>>>()?;
    let first = *values
        .first()
        .ok_or_else(|| Jp2LamError::EncodeFailed("JP2 requires at least one component".into()))?;
    if values.iter().all(|&value| value == first) {
        Ok((first, None))
    } else {
        Ok((0xff, Some(values)))
    }
}

fn color_spec_box_len(color_encoding: &ExtendedColorEncoding) -> Result<u32> {
    match color_encoding {
        ExtendedColorEncoding::Gray
        | ExtendedColorEncoding::Srgb
        | ExtendedColorEncoding::Sycc
        | ExtendedColorEncoding::Cmyk
        | ExtendedColorEncoding::CieLab { default_d50: true } => Ok(15),
        ExtendedColorEncoding::CieLab { default_d50: false } => Ok(43),
        ExtendedColorEncoding::DeviceN { .. } => Ok(11),
        ExtendedColorEncoding::IccProfile { bytes, .. } => u32::try_from(11usize + bytes.len())
            .map_err(|_| Jp2LamError::EncodeFailed("ICC colr box exceeds u32".into())),
    }
}

/// Enumerated `EnumCS` value for an enumerated color encoding.
fn enum_cs_value(color_encoding: &ExtendedColorEncoding) -> u32 {
    match color_encoding {
        ExtendedColorEncoding::Gray => JP2_ENUM_GRAY,
        ExtendedColorEncoding::Cmyk => JP2_ENUM_CMYK,
        ExtendedColorEncoding::Sycc => JP2_ENUM_SYCC,
        ExtendedColorEncoding::CieLab { .. } => JP2_ENUM_CIELAB,
        _ => JP2_ENUM_SRGB,
    }
}

fn cielab_ep_bytes() -> [u8; 28] {
    let mut out = [0u8; 28];
    let fields: [u32; 7] = [100, 0, 255, 128, 255, 128, 0x0044_3530];
    for (idx, field) in fields.iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&field.to_be_bytes());
    }
    out
}

fn write_color_spec(
    out: &mut Vec<u8>,
    color_encoding: &ExtendedColorEncoding,
    is_jpx: bool,
) -> Result<()> {
    let len = color_spec_box_len(color_encoding)?;
    write_box_header(out, len, b"colr");
    match color_encoding {
        ExtendedColorEncoding::Gray
        | ExtendedColorEncoding::Srgb
        | ExtendedColorEncoding::Sycc
        | ExtendedColorEncoding::Cmyk
        | ExtendedColorEncoding::CieLab { default_d50: true } => {
            out.extend_from_slice(&[1, 0, 0]);
            out.extend_from_slice(&enum_cs_value(color_encoding).to_be_bytes());
        }
        ExtendedColorEncoding::CieLab { default_d50: false } => {
            out.extend_from_slice(&[1, 0, 0]);
            out.extend_from_slice(&JP2_ENUM_CIELAB.to_be_bytes());
            out.extend_from_slice(&cielab_ep_bytes());
        }
        ExtendedColorEncoding::DeviceN { .. } => {
            out.extend_from_slice(&[4, 0, 0]);
        }
        ExtendedColorEncoding::IccProfile { bytes, .. } => {
            let method = if is_jpx { 3 } else { 2 };
            out.extend_from_slice(&[method, 0, 0]);
            out.extend_from_slice(bytes);
        }
    }
    Ok(())
}

fn write_color_spec_to<W: Write>(
    writer: &mut W,
    color_encoding: &ExtendedColorEncoding,
    is_jpx: bool,
) -> Result<()> {
    write_box_header_to(writer, color_spec_box_len(color_encoding)?, b"colr")?;
    match color_encoding {
        ExtendedColorEncoding::Gray
        | ExtendedColorEncoding::Srgb
        | ExtendedColorEncoding::Sycc
        | ExtendedColorEncoding::Cmyk
        | ExtendedColorEncoding::CieLab { default_d50: true } => {
            write_all(writer, &[1, 0, 0])?;
            write_all(writer, &enum_cs_value(color_encoding).to_be_bytes())
        }
        ExtendedColorEncoding::CieLab { default_d50: false } => {
            write_all(writer, &[1, 0, 0])?;
            write_all(writer, &JP2_ENUM_CIELAB.to_be_bytes())?;
            write_all(writer, &cielab_ep_bytes())
        }
        ExtendedColorEncoding::DeviceN { .. } => write_all(writer, &[4, 0, 0]),
        ExtendedColorEncoding::IccProfile { bytes, .. } => {
            let method = if is_jpx { 3 } else { 2 };
            write_all(writer, &[method, 0, 0])?;
            write_all(writer, bytes)
        }
    }
}

/// Header of the contiguous codestream box. A codestream whose box would not
/// fit a 32-bit `LBox` uses the extended form (I.4): `LBox` = 1 followed by a
/// 64-bit `XLBox` that counts the whole box, its 16 header bytes included.
fn codestream_box_header(payload_len: usize) -> Result<Vec<u8>> {
    if let Ok(len) = box_len(payload_len) {
        let mut header = Vec::with_capacity(8);
        write_box_header(&mut header, len, b"jp2c");
        return Ok(header);
    }
    let extended_len = u64::try_from(payload_len)
        .ok()
        .and_then(|len| len.checked_add(16))
        .ok_or_else(|| Jp2LamError::EncodeFailed("JP2 box length overflow".to_string()))?;
    let mut header = Vec::with_capacity(16);
    write_box_header(&mut header, 1, b"jp2c");
    header.extend_from_slice(&extended_len.to_be_bytes());
    Ok(header)
}

fn box_len(payload_len: usize) -> Result<u32> {
    let total_len = payload_len
        .checked_add(8)
        .ok_or_else(|| Jp2LamError::EncodeFailed("JP2 box length overflow".to_string()))?;
    u32::try_from(total_len)
        .map_err(|_| Jp2LamError::EncodeFailed("JP2 box length exceeds 32-bit limit".to_string()))
}

fn write_box_header(out: &mut Vec<u8>, len: u32, box_type: &[u8; 4]) {
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(box_type);
}

fn write_box_header_to<W: Write>(writer: &mut W, len: u32, box_type: &[u8; 4]) -> Result<()> {
    write_all(writer, &len.to_be_bytes())?;
    write_all(writer, box_type)
}

fn write_all<W: Write>(writer: &mut W, bytes: &[u8]) -> Result<()> {
    writer
        .write_all(bytes)
        .map_err(|err| Jp2LamError::EncodeFailed(err.to_string()))
}

#[cfg(test)]
mod tests {
    use super::{codestream_box_header, jp2_component_depths, wrap_codestream_metadata};
    use crate::model::{ColorEncoding, ComponentView, ExtendedColorEncoding};

    #[test]
    fn annex_i_4_codestream_box_switches_to_xlbox_past_32_bits() {
        assert_eq!(
            codestream_box_header(100).expect("small box"),
            [0, 0, 0, 108, b'j', b'p', b'2', b'c']
        );
        let limit = u32::MAX as usize - 8;
        assert_eq!(codestream_box_header(limit).expect("largest LBox").len(), 8);
        let header = codestream_box_header(limit + 1).expect("extended box");
        assert_eq!(&header[..8], &[0, 0, 0, 1, b'j', b'p', b'2', b'c']);
        assert_eq!(
            u64::from_be_bytes(header[8..].try_into().expect("XLBox")),
            limit as u64 + 1 + 16
        );
    }

    #[test]
    fn annex_i_5_3_component_depths_use_shared_bpc_or_bpcc() {
        let samples = [0u16; 1];
        let ten = ComponentView::planar_u16(1, 1, &samples, 10).expect("10-bit view");
        let twelve = ComponentView::planar_u16(1, 1, &samples, 12).expect("12-bit view");

        assert_eq!(
            jp2_component_depths(&[ten, ten]).expect("shared BPC"),
            (9, None)
        );
        assert_eq!(
            jp2_component_depths(&[ten, twelve]).expect("mixed BPC"),
            (0xff, Some(vec![9, 11]))
        );
    }

    #[test]
    fn buffered_mixed_precision_header_closes_ihdr_before_bpcc() {
        let samples = [0u16];
        let components = [8, 10, 12, 16]
            .into_iter()
            .map(|precision| {
                ComponentView::planar_u16(1, 1, &samples, precision).expect("component view")
            })
            .collect::<Vec<_>>();
        let bytes = wrap_codestream_metadata(
            1,
            1,
            &components,
            &ExtendedColorEncoding::from_color_encoding(&ColorEncoding::Cmyk),
            None,
            &[0xff, 0x4f, 0xff, 0xd9],
        )
        .expect("buffered JP2");

        // Signature (12) + ftyp (20) + jp2h header (8) puts ihdr at 40.
        assert_eq!(&bytes[40..44], &22u32.to_be_bytes());
        assert_eq!(&bytes[44..48], b"ihdr");
        assert_eq!(bytes[61], 0, "IPR must be the final ihdr payload byte");
        assert_eq!(&bytes[62..66], &12u32.to_be_bytes());
        assert_eq!(&bytes[66..70], b"bpcc");
        assert_eq!(&bytes[70..74], &[7, 9, 11, 15]);
    }
}
