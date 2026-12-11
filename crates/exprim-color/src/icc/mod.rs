//! Bounded, borrowing ICC v2/v4 tag directory and LUT/TRC/named-color decoders.
//! Unknown payloads remain opaque until explicitly decoded.

pub mod lut;
pub mod named_color;

pub use lut::{
    AffineMatrix, ClutView, Curve, DeviceTransform, GrayTrc, LabEncoding, LutIntent, LutKind,
    LutStage, LutTag, MatrixTrc, ParametricCurve, Precision,
};
pub use named_color::{NamedColorEntry, NamedColorTable};

use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

pub type Signature = [u8; 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Colorant {
    /// Null-terminated name as stored in the colourant table.
    pub name: [u8; 32],
    /// Encoded PCS coordinates in the profile's PCS.
    pub pcs: [u16; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Truncated,
    Header,
    Version(u8),
    Limit,
    Directory,
    Duplicate,
    Overlap,
    Payload(Signature),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ICC {self:?}")
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub bytes: usize,
    pub tags: usize,
    pub clut_entries: usize,
    pub named_colors: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            bytes: 64 << 20,
            tags: 4096,
            clut_entries: 16 << 20,
            named_colors: 65_536,
        }
    }
}

pub(super) fn field<const N: usize>(b: &[u8], i: usize) -> Result<[u8; N], Error> {
    b.get(i..)
        .and_then(|v| v.first_chunk())
        .copied()
        .ok_or(Error::Truncated)
}

pub(super) fn word(b: &[u8], i: usize) -> Result<usize, Error> {
    Ok(u32::from_be_bytes(field(b, i)?) as usize)
}

pub(super) fn short(b: &[u8], i: usize) -> Result<usize, Error> {
    Ok(u16::from_be_bytes(field(b, i)?) as usize)
}

pub(super) fn s15_fixed_16(b: &[u8], i: usize) -> Result<f64, Error> {
    Ok(f64::from(i32::from_be_bytes(field(b, i)?)) / 65536.0)
}

pub(super) fn segment(b: &[u8], offset: usize, len: usize) -> Result<&[u8], Error> {
    b.get(offset..)
        .and_then(|tail| tail.get(..len))
        .ok_or(Error::Truncated)
}

pub(super) fn require_type(b: &[u8], expected: Signature, tag: Signature) -> Result<(), Error> {
    if field::<4>(b, 0)? == expected {
        Ok(())
    } else {
        Err(Error::Payload(tag))
    }
}

pub(super) fn xyz(b: &[u8], offset: usize) -> Result<[f64; 3], Error> {
    Ok([
        s15_fixed_16(b, offset)?,
        s15_fixed_16(b, offset + 4)?,
        s15_fixed_16(b, offset + 8)?,
    ])
}

#[derive(Clone, Debug)]
pub struct Profile<'a> {
    bytes: &'a [u8],
    tags: BTreeMap<Signature, Range<usize>>,
    clut_entries: usize,
    named_colors: usize,
    pub version: u8,
    pub class: Signature,
    pub space: Signature,
    pub pcs: Signature,
    pub rendering_intent: u8,
}

impl<'a> Profile<'a> {
    pub fn parse(b: &'a [u8], limits: &Limits) -> Result<Self, Error> {
        if b.len() > limits.bytes {
            return Err(Error::Limit);
        }
        let rendering_intent = word(b, 64)?;
        if word(b, 0)? != b.len() || field::<4>(b, 36)? != *b"acsp" || rendering_intent > 3 {
            return Err(Error::Header);
        }
        let version = *b.get(8).ok_or(Error::Truncated)?;
        if !matches!(version, 2 | 4) {
            return Err(Error::Version(version));
        }
        let count = word(b, 128)?;
        if count > limits.tags {
            return Err(Error::Limit);
        }
        let table_bytes = count.checked_mul(12).ok_or(Error::Directory)?;
        let table = segment(b, 132, table_bytes).map_err(|_| Error::Directory)?;
        let min_offset = 132usize.checked_add(table.len()).ok_or(Error::Directory)?;
        let (tags, ranges) = parse_directory(table, min_offset, b.len())?;
        validate_ranges(b, &ranges, limits)?;
        Ok(Self {
            bytes: b,
            tags,
            clut_entries: limits.clut_entries,
            named_colors: limits.named_colors,
            version,
            class: field(b, 12)?,
            space: field(b, 16)?,
            pcs: field(b, 20)?,
            rendering_intent: rendering_intent as u8,
        })
    }

    pub fn tags(&self) -> impl Iterator<Item = (Signature, &'a [u8])> + '_ {
        self.tags
            .iter()
            .filter_map(|(sig, r)| self.bytes.get(r.clone()).map(|slice| (*sig, slice)))
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn tag(&self, signature: Signature) -> Option<&'a [u8]> {
        self.tags
            .get(&signature)
            .and_then(|range| self.bytes.get(range.clone()))
    }

    /// Decode a single `XYZ ` tag (such as `wtpt`, `bkpt`, `rXYZ`, `gXYZ`, `bXYZ`).
    pub fn xyz_tag(&self, signature: Signature) -> Result<Option<[f64; 3]>, Error> {
        self.tag(signature)
            .map(|tag| {
                require_type(tag, *b"XYZ ", signature)?;
                if tag.len() != 20 {
                    return Err(Error::Payload(signature));
                }
                xyz(tag, 8)
            })
            .transpose()
    }

    pub fn media_white_point(&self) -> Result<Option<[f64; 3]>, Error> {
        self.xyz_tag(*b"wtpt")
    }

    pub fn chromatic_adaptation(&self) -> Result<Option<[[f64; 3]; 3]>, Error> {
        self.tag(*b"chad")
            .map(|tag| {
                require_type(tag, *b"sf32", *b"chad")?;
                if tag.len() != 44 {
                    return Err(Error::Payload(*b"chad"));
                }
                Ok([xyz(tag, 8)?, xyz(tag, 20)?, xyz(tag, 32)?])
            })
            .transpose()
    }

    /// Decode a standalone `curv` or `para` tag (such as `rTRC`, `gTRC`, `bTRC`, `kTRC`).
    pub fn curve_tag(&self, signature: Signature) -> Result<Option<Curve<'a>>, Error> {
        self.tag(signature)
            .map(|tag| Curve::parse_tag(tag, signature))
            .transpose()
    }

    /// Decode a standalone `mft1`, `mft2`, `mAB `, or `mBA ` LUT tag using the
    /// CLUT entry ceiling established when this profile was parsed.
    pub fn lut_tag(&self, signature: Signature) -> Result<Option<LutTag<'a>>, Error> {
        let limits = Limits {
            bytes: self.bytes.len(),
            tags: self.tags.len(),
            clut_entries: self.clut_entries,
            named_colors: self.named_colors,
        };
        self.tag(signature)
            .map(|tag| LutTag::parse_tag(tag, signature, &limits))
            .transpose()
    }

    /// Decode the `ncl2` (Named Color 2) tag when present, using the named
    /// color ceiling established when this profile was parsed.
    pub fn named_colors(&self) -> Result<Option<NamedColorTable<'a>>, Error> {
        let limits = Limits {
            bytes: self.bytes.len(),
            tags: self.tags.len(),
            clut_entries: self.clut_entries,
            named_colors: self.named_colors,
        };
        self.tag(*b"ncl2")
            .map(|tag| NamedColorTable::parse(tag, self.pcs, self.version, &limits))
            .transpose()
    }

    /// Extract the three-component RGB matrix-shaper model (`rXYZ`, `gXYZ`, `bXYZ`,
    /// `rTRC`, `gTRC`, `bTRC`) when all six tags are present.
    pub fn matrix_trc(&self) -> Result<Option<MatrixTrc<'a>>, Error> {
        let (Some(r_col), Some(g_col), Some(b_col)) = (
            self.xyz_tag(*b"rXYZ")?,
            self.xyz_tag(*b"gXYZ")?,
            self.xyz_tag(*b"bXYZ")?,
        ) else {
            return Ok(None);
        };
        let (Some(r_trc), Some(g_trc), Some(b_trc)) = (
            self.curve_tag(*b"rTRC")?,
            self.curve_tag(*b"gTRC")?,
            self.curve_tag(*b"bTRC")?,
        ) else {
            return Ok(None);
        };
        let matrix = [
            [r_col[0], g_col[0], b_col[0]],
            [r_col[1], g_col[1], b_col[1]],
            [r_col[2], g_col[2], b_col[2]],
        ];
        Ok(Some(MatrixTrc {
            matrix,
            curves: [r_trc, g_trc, b_trc],
        }))
    }

    /// Extract the monochrome Gray TRC model (`kTRC`) when present.
    pub fn gray_trc(&self) -> Result<Option<GrayTrc<'a>>, Error> {
        Ok(self.curve_tag(*b"kTRC")?.map(|curve| GrayTrc { curve }))
    }

    /// Select the forward (`Device -> PCS`, or `Device -> Device` for `link`)
    /// transform according to ICC.1 Table 25 precedence rules.
    pub fn select_a2b(&self, intent: LutIntent) -> Result<Option<DeviceTransform<'a>>, Error> {
        if matches!(&self.class, b"link" | b"abst") {
            return Ok(self.lut_tag(*b"A2B0")?.map(|lut| DeviceTransform::Lut {
                signature: *b"A2B0",
                lut,
            }));
        }
        let primary = intent.a2b_tag();
        if let Some(lut) = self.lut_tag(primary)? {
            return Ok(Some(DeviceTransform::Lut {
                signature: primary,
                lut,
            }));
        }
        if primary != *b"A2B0"
            && let Some(lut) = self.lut_tag(*b"A2B0")?
        {
            return Ok(Some(DeviceTransform::Lut {
                signature: *b"A2B0",
                lut,
            }));
        }
        self.select_shaper_fallback()
    }

    /// Select the reverse (`PCS -> Device`) transform according to ICC.1 Table 25
    /// precedence rules. DeviceLink and Abstract profiles have no reverse path.
    pub fn select_b2a(&self, intent: LutIntent) -> Result<Option<DeviceTransform<'a>>, Error> {
        if matches!(&self.class, b"link" | b"abst") {
            return Ok(None);
        }
        let primary = intent.b2a_tag();
        if let Some(lut) = self.lut_tag(primary)? {
            return Ok(Some(DeviceTransform::Lut {
                signature: primary,
                lut,
            }));
        }
        if primary != *b"B2A0"
            && let Some(lut) = self.lut_tag(*b"B2A0")?
        {
            return Ok(Some(DeviceTransform::Lut {
                signature: *b"B2A0",
                lut,
            }));
        }
        self.select_shaper_fallback()
    }

    fn select_shaper_fallback(&self) -> Result<Option<DeviceTransform<'a>>, Error> {
        if self.space == *b"RGB "
            && self.pcs == *b"XYZ "
            && let Some(shaper) = self.matrix_trc()?
        {
            return Ok(Some(DeviceTransform::MatrixTrc(shaper)));
        }
        if self.space == *b"GRAY"
            && matches!(&self.pcs, b"XYZ " | b"Lab ")
            && let Some(gray) = self.gray_trc()?
        {
            return Ok(Some(DeviceTransform::GrayTrc(gray)));
        }
        Ok(None)
    }

    pub fn description(&self) -> Result<Option<String>, Error> {
        self.text(*b"desc")
    }

    pub fn copyright(&self) -> Result<Option<String>, Error> {
        self.text(*b"cprt")
    }

    /// Returns the en-US string when available, or the first localized record.
    fn text(&self, signature: Signature) -> Result<Option<String>, Error> {
        let Some(tag) = self.tag(signature) else {
            return Ok(None);
        };
        match &field::<4>(tag, 0)? {
            b"desc" => Ok(Some(ascii(segment(tag, 12, word(tag, 8)?)?))),
            b"text" => Ok(Some(ascii(segment(tag, 8, tag.len().saturating_sub(8))?))),
            b"mluc" => decode_mluc(tag),
            _ => Err(Error::Payload(signature)),
        }
    }

    pub fn colorants(&self) -> Result<Option<Vec<Colorant>>, Error> {
        self.tag(*b"clrt")
            .map(|tag| {
                require_type(tag, *b"clrt", *b"clrt")?;
                let bytes = word(tag, 8)?
                    .checked_mul(38)
                    .ok_or(Error::Payload(*b"clrt"))?;
                segment(tag, 12, bytes)?
                    .as_chunks::<38>()
                    .0
                    .iter()
                    .map(|row| parse_colorant_row(row))
                    .collect()
            })
            .transpose()
    }

    pub fn hash(&self) -> String {
        format!("{:x}", Sha256::digest(self.bytes))
    }
}

type TagDirectory = (BTreeMap<Signature, Range<usize>>, BTreeSet<(usize, usize)>);

fn parse_directory(
    table: &[u8],
    min_offset: usize,
    total_len: usize,
) -> Result<TagDirectory, Error> {
    let mut tags = BTreeMap::new();
    let mut ranges = BTreeSet::new();
    for row in table.as_chunks::<12>().0 {
        let start = word(row, 4)?;
        let len = word(row, 8)?;
        let end = start.checked_add(len).ok_or(Error::Directory)?;
        if !start.is_multiple_of(4) || start < min_offset || end > total_len || len < 8 {
            return Err(Error::Directory);
        }
        if tags.insert(field(row, 0)?, start..end).is_some() {
            return Err(Error::Duplicate);
        }
        // Exact aliases are legal. Distinct ranges must be disjoint.
        ranges.insert((start, end));
    }
    Ok((tags, ranges))
}

fn validate_ranges(
    b: &[u8],
    ranges: &BTreeSet<(usize, usize)>,
    limits: &Limits,
) -> Result<(), Error> {
    let mut prev = 0usize;
    for &(start, end) in ranges {
        if start < prev {
            return Err(Error::Overlap);
        }
        prev = end;
    }
    for &(start, end) in ranges {
        let slice = segment(b, start, end.saturating_sub(start))?;
        validate(slice, limits)?;
    }
    Ok(())
}

fn parse_colorant_row(row: &[u8]) -> Result<Colorant, Error> {
    Ok(Colorant {
        name: field(row, 0)?,
        pcs: [
            u16::from_be_bytes(field(row, 32)?),
            u16::from_be_bytes(field(row, 34)?),
            u16::from_be_bytes(field(row, 36)?),
        ],
    })
}

fn decode_mluc(tag: &[u8]) -> Result<Option<String>, Error> {
    let (records, size) = localized_records(tag)?;
    let mut entries = records.chunks_exact(size);
    let first = entries.next();
    let Some(row) = first
        .filter(|row| row.starts_with(b"enUS"))
        .or_else(|| entries.find(|row| row.starts_with(b"enUS")))
        .or(first)
    else {
        return Ok(None);
    };
    let encoded = segment(tag, word(row, 8)?, word(row, 4)?)?;
    Ok(Some(
        char::decode_utf16(
            encoded
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_be_bytes),
        )
        .map(|unit| unit.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect(),
    ))
}

pub(super) fn ascii(b: &[u8]) -> String {
    let end = b.iter().position(|&byte| byte == 0).unwrap_or(b.len());
    let prefix = b.get(..end).unwrap_or(b);
    String::from_utf8_lossy(prefix).into_owned()
}

fn localized_records(b: &[u8]) -> Result<(&[u8], usize), Error> {
    let count = word(b, 8)?;
    let size = word(b, 12)?;
    if size != 12 {
        return Err(Error::Payload(*b"mluc"));
    }
    Ok((
        segment(b, 16, count.checked_mul(size).ok_or(Error::Limit)?)?,
        size,
    ))
}

pub(super) fn curve_byte_len(b: &[u8]) -> Result<usize, Error> {
    let size = match &field::<4>(b, 0)? {
        b"curv" => 12u64 + 2 * word(b, 8)? as u64,
        b"para" => {
            12 + 4 * [1u64, 3, 4, 5, 7]
                .get(short(b, 8)?)
                .ok_or(Error::Payload(*b"para"))?
        }
        sig => return Err(Error::Payload(*sig)),
    };
    if size > b.len() as u64 {
        return Err(Error::Truncated);
    }
    Ok(size as usize)
}

pub(super) fn grid(points: &[u8], outputs: usize, limits: &Limits) -> Result<usize, Error> {
    points.iter().try_fold(outputs, |n, &p| {
        if p < 2 {
            return Err(Error::Directory);
        }
        n.checked_mul(p as usize)
            .filter(|&v| v <= limits.clut_entries)
            .ok_or(Error::Limit)
    })
}

pub(super) fn validate_mab_header(
    b: &[u8],
    sig: Signature,
) -> Result<(usize, usize, usize, usize, [usize; 5]), Error> {
    let [inc, out] = field::<2>(b, 8)?.map(usize::from);
    if !(1..=15).contains(&inc) || !(1..=15).contains(&out) {
        return Err(Error::Payload(sig));
    }
    let offsets = [
        word(b, 12)?,
        word(b, 16)?,
        word(b, 20)?,
        word(b, 24)?,
        word(b, 28)?,
    ];
    let (ac, bc) = if sig == *b"mAB " {
        (inc, out)
    } else {
        (out, inc)
    };
    let [b_off, mat_off, m_off, clut_off, a_off] = offsets;
    if b_off == 0
        || (mat_off == 0) != (m_off == 0)
        || (mat_off != 0 && bc != 3)
        || (clut_off == 0) != (a_off == 0)
        || (clut_off == 0 && inc != out)
    {
        return Err(Error::Payload(sig));
    }
    let shapes = [bc, 0, bc, 0, ac];
    for (index, start) in offsets.into_iter().enumerate() {
        if start == 0 {
            continue;
        }
        if start < 32
            || !start.is_multiple_of(4)
            || has_illegal_alias(&offsets, &shapes, index, start)
        {
            return Err(Error::Payload(sig));
        }
    }
    Ok((inc, out, ac, bc, offsets))
}

fn validate(b: &[u8], limits: &Limits) -> Result<(), Error> {
    let sig = field(b, 0)?;
    match &sig {
        b"XYZ " if b.len() < 20 || !(b.len() - 8).is_multiple_of(12) => Err(Error::Payload(sig)),
        b"sf32" if !(b.len() - 8).is_multiple_of(4) => Err(Error::Payload(sig)),
        b"desc" => segment(b, 12, word(b, 8)?).map(|_| ()),
        b"mluc" => validate_mluc(b, sig),
        b"clrt" => validate_clrt(b, sig),
        b"ncl2" => named_color::validate_ncl2(b, limits),
        b"curv" | b"para" => curve_byte_len(b).map(|_| ()),
        b"mft1" | b"mft2" => validate_mft(b, sig, limits),
        b"mAB " | b"mBA " => validate_mab_or_mba(b, sig, limits),
        _ => Ok(()),
    }
}

fn validate_mluc(b: &[u8], sig: Signature) -> Result<(), Error> {
    let (records, size) = localized_records(b)?;
    let strings_start = 16 + records.len();
    for row in records.chunks_exact(size) {
        let len = word(row, 4)?;
        let offset = word(row, 8)?;
        if !len.is_multiple_of(2) || (len != 0 && offset < strings_start) {
            return Err(Error::Payload(sig));
        }
        segment(b, offset, len)?;
    }
    Ok(())
}

fn validate_clrt(b: &[u8], sig: Signature) -> Result<(), Error> {
    let count = word(b, 8)?;
    if count > 15 {
        return Err(Error::Payload(sig));
    }
    segment(b, 12, count * 38).map(|_| ())
}

fn validate_mft(b: &[u8], sig: Signature, limits: &Limits) -> Result<(), Error> {
    let [inc, out] = field::<2>(b, 8)?.map(usize::from);
    if !(1..=15).contains(&inc) || !(1..=15).contains(&out) {
        return Err(Error::Payload(sig));
    }
    let dims = [field::<1>(b, 10)?[0]; 15];
    let axis_slice = dims.get(..inc).ok_or(Error::Payload(sig))?;
    let entries = grid(axis_slice, out, limits)? as u64;
    let needed = if sig == *b"mft1" {
        48 + 256 * (inc + out) as u64 + entries
    } else {
        let n = short(b, 48)?;
        let m = short(b, 50)?;
        if !(2..=4096).contains(&n) || !(2..=4096).contains(&m) {
            return Err(Error::Payload(sig));
        }
        52 + 2 * (entries + (inc * n + out * m) as u64)
    };
    if needed > b.len() as u64 {
        return Err(Error::Truncated);
    }
    Ok(())
}

fn validate_mab_or_mba(b: &[u8], sig: Signature, limits: &Limits) -> Result<(), Error> {
    let (inc, out, ac, bc, offsets) = validate_mab_header(b, sig)?;
    for (index, start) in offsets.into_iter().enumerate() {
        if start == 0 {
            continue;
        }
        let sub = lut::subblock_slice(b, &offsets, start).ok_or(Error::Payload(sig))?;
        match index {
            1 => {
                field::<48>(sub, 0)?;
            }
            3 => validate_mab_clut(sub, sig, inc, out, limits)?,
            4 => validate_curve_array(sub, ac)?,
            _ => validate_curve_array(sub, bc)?,
        }
    }
    Ok(())
}

fn has_illegal_alias(
    offsets: &[usize; 5],
    shapes: &[usize; 5],
    index: usize,
    start: usize,
) -> bool {
    let Some(prior_offsets) = offsets.get(..index) else {
        return true;
    };
    let current_shape = shapes.get(index).copied().unwrap_or(0);
    prior_offsets.iter().enumerate().any(|(j, &prior)| {
        let prior_shape = shapes.get(j).copied().unwrap_or(0);
        prior == start && (current_shape == 0 || current_shape != prior_shape)
    })
}

fn validate_mab_clut(
    sub: &[u8],
    sig: Signature,
    inc: usize,
    out: usize,
    limits: &Limits,
) -> Result<(), Error> {
    let points = field::<16>(sub, 0)?;
    let prec = field::<1>(sub, 16)?[0];
    if !matches!(prec, 1 | 2) {
        return Err(Error::Payload(sig));
    }
    let dims = points.get(..inc).ok_or(Error::Payload(sig))?;
    let needed = 20 + grid(dims, out, limits)? as u64 * u64::from(prec);
    if needed > sub.len() as u64 {
        return Err(Error::Truncated);
    }
    Ok(())
}

fn validate_curve_array(sub: &[u8], count: usize) -> Result<(), Error> {
    let mut pos = 0usize;
    for _ in 0..count {
        let tail = sub.get(pos..).ok_or(Error::Truncated)?;
        let n = curve_byte_len(tail)?;
        pos = pos.checked_add(n.next_multiple_of(4)).ok_or(Error::Limit)?;
    }
    Ok(())
}
