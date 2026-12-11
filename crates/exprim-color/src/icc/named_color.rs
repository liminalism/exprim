//! Zero-copy ICC.1 `namedColor2Type` (`ncl2`) decoder and validator.
//!
//! Per ICC.1:2010 §10.14 (`namedColor2Type`), the tag carries a vendor flags
//! word, named color count, device coordinate count (`0..=15`), 32-byte
//! null-terminated 7-bit ASCII prefix and suffix strings, and `count` entries
//! each containing a 32-byte root name, three 16-bit PCS coordinates, and
//! `device_coords` 16-bit device coordinates.

use super::{Error, LabEncoding, Limits, Signature, ascii, field, require_type, segment, word};

/// Fixed header length of a `namedColor2Type` (`ncl2`) tag payload, in bytes.
const HEADER_LEN: usize = 84;

/// Fixed prefix within each `ncl2` entry: 32-byte root name + 3x `u16` PCS.
const ENTRY_BASE_LEN: usize = 38;

/// Maximum ICC.1 device coordinate count per named color entry (ICC.1 Table 50).
pub const MAX_DEVICE_COORDS: usize = 15;

/// Validate an ICC.1 `namedColor2Type` (`ncl2`) tag payload against `limits`.
pub(super) fn validate_ncl2(b: &[u8], limits: &Limits) -> Result<(), Error> {
    parse_header(b, limits).map(|_| ())
}

struct Ncl2Header<'a> {
    vendor_flags: u32,
    count: usize,
    device_coords: u8,
    stride: usize,
    prefix: [u8; 32],
    suffix: [u8; 32],
    entries: &'a [u8],
}

fn parse_header<'a>(b: &'a [u8], limits: &Limits) -> Result<Ncl2Header<'a>, Error> {
    require_type(b, *b"ncl2", *b"ncl2")?;
    let _ = segment(b, 0, HEADER_LEN)?;

    let vendor_flags = u32::from_be_bytes(field(b, 8)?);
    let count = word(b, 12)?;
    let device_coords = word(b, 16)?;
    if device_coords > MAX_DEVICE_COORDS {
        return Err(Error::Payload(*b"ncl2"));
    }
    if count > limits.named_colors {
        return Err(Error::Limit);
    }

    let prefix = field(b, 20)?;
    let suffix = field(b, 52)?;
    let device_bytes = device_coords.checked_mul(2).ok_or(Error::Limit)?;
    let stride = ENTRY_BASE_LEN
        .checked_add(device_bytes)
        .ok_or(Error::Limit)?;
    let total = count.checked_mul(stride).ok_or(Error::Limit)?;
    let entries = segment(b, HEADER_LEN, total)?;

    Ok(Ncl2Header {
        vendor_flags,
        count,
        device_coords: device_coords as u8,
        stride,
        prefix,
        suffix,
        entries,
    })
}

/// Borrowed view over a validated ICC.1 `namedColor2Type` (`ncl2`) tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedColorTable<'a> {
    pub vendor_flags: u32,
    pub device_coords: u8,
    pub prefix: [u8; 32],
    pub suffix: [u8; 32],
    pub pcs: Signature,
    pub version: u8,
    count: usize,
    stride: usize,
    entries: &'a [u8],
}

/// One decoded named color entry from an `ncl2` tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedColorEntry {
    pub root_name: [u8; 32],
    pub pcs: [u16; 3],
    pub device_coords: u8,
    pub device: [u16; MAX_DEVICE_COORDS],
}

impl NamedColorEntry {
    /// Active device coordinate values (`0..=15` channels).
    pub fn device_slice(&self) -> &[u16] {
        self.device
            .get(..usize::from(self.device_coords))
            .unwrap_or(&[])
    }

    /// Root color name trimmed at the first NUL byte.
    pub fn root_name_str(&self) -> String {
        ascii(&self.root_name)
    }
}

impl<'a> NamedColorTable<'a> {
    /// Parse and validate a `namedColor2Type` (`ncl2`) tag payload using the
    /// owning profile's header `pcs` (`*b"Lab "` or `*b"XYZ "`) and major
    /// `version` (`2` or `4`).
    pub fn parse(
        tag: &'a [u8],
        pcs: Signature,
        version: u8,
        limits: &Limits,
    ) -> Result<Self, Error> {
        let header = parse_header(tag, limits)?;
        Ok(Self {
            vendor_flags: header.vendor_flags,
            device_coords: header.device_coords,
            prefix: header.prefix,
            suffix: header.suffix,
            pcs,
            version,
            count: header.count,
            stride: header.stride,
            entries: header.entries,
        })
    }

    /// Number of named color entries in this table.
    pub fn len(&self) -> usize {
        self.count
    }

    /// True when the table contains zero entries.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Prefix string trimmed at the first NUL byte.
    pub fn prefix_str(&self) -> String {
        ascii(&self.prefix)
    }

    /// Suffix string trimmed at the first NUL byte.
    pub fn suffix_str(&self) -> String {
        ascii(&self.suffix)
    }

    /// Decode entry at `index`, returning `None` if out of bounds.
    pub fn get(&self, index: usize) -> Option<NamedColorEntry> {
        if index >= self.count {
            return None;
        }
        let offset = index.checked_mul(self.stride)?;
        let end = offset.checked_add(self.stride)?;
        let row = self.entries.get(offset..end)?;
        let root_name = field::<32>(row, 0).ok()?;
        let pcs = [
            u16::from_be_bytes(field(row, 32).ok()?),
            u16::from_be_bytes(field(row, 34).ok()?),
            u16::from_be_bytes(field(row, 36).ok()?),
        ];
        let mut device = [0u16; MAX_DEVICE_COORDS];
        let device_count = usize::from(self.device_coords);
        for (i, slot) in device.iter_mut().take(device_count).enumerate() {
            *slot = u16::from_be_bytes(field(row, ENTRY_BASE_LEN + i * 2).ok()?);
        }
        Some(NamedColorEntry {
            root_name,
            pcs,
            device_coords: self.device_coords,
            device,
        })
    }

    /// Iterate over all named color entries in table order.
    pub fn iter(&self) -> impl Iterator<Item = NamedColorEntry> + 'a {
        let table = *self;
        (0..self.count).filter_map(move |index| table.get(index))
    }

    /// Assemble the full ICC color name:
    /// `trim_nul(prefix) + trim_nul(root_name) + trim_nul(suffix)`.
    pub fn full_name(&self, entry: &NamedColorEntry) -> String {
        let mut out = ascii(&self.prefix);
        out.push_str(&ascii(&entry.root_name));
        out.push_str(&ascii(&self.suffix));
        out
    }

    /// Lab PCS encoding dictated by the owning profile's major version.
    pub fn lab_encoding(&self) -> Option<LabEncoding> {
        if self.pcs != *b"Lab " {
            return None;
        }
        match self.version {
            2 => Some(LabEncoding::V2Lut16),
            4 => Some(LabEncoding::V4FullRange),
            _ => None,
        }
    }

    /// Decode PCS coordinates into CIE `[L*, a*, b*]` when `self.pcs == *b"Lab "`,
    /// applying legacy v2 `0xFF00` scaling for ICC v2 profiles and full-range
    /// v4 `0xFFFF` scaling for ICC v4 profiles.
    pub fn pcs_lab(&self, entry: &NamedColorEntry) -> Option<[f64; 3]> {
        let encoding = self.lab_encoding()?;
        let norm = entry.pcs.map(|v| f64::from(v) / 65535.0);
        Some(encoding.decode_norm(norm))
    }

    /// Decode PCS coordinates into CIE `[X, Y, Z]` (`u1Fixed15`: `u / 32768.0`)
    /// when `self.pcs == *b"XYZ "`.
    pub fn pcs_xyz(&self, entry: &NamedColorEntry) -> Option<[f64; 3]> {
        if self.pcs != *b"XYZ " {
            return None;
        }
        Some(entry.pcs.map(|v| f64::from(v) / 32768.0))
    }
}
