//! The binding-neutral encode API.
//!
//! Everything a language binding needs, and nothing it would have to
//! reimplement: a borrowed view over the caller's pixels in whatever layout
//! they already hold ([`BilevelImage`]), a small, stable set of named
//! configurations ([`Preset`], [`EncodeOptions`]), an encoder that owns its
//! configuration and so can live behind an opaque handle ([`DocumentEncoder`]),
//! and errors with a stable class ([`Jbig2Error::kind`]).
//!
//! The C ABI (`jbig2enc-ffi`) and the Python wheel (`jbig2enc-py`) are thin
//! translations of this module. Polarity, packing, thresholding, preset
//! normalisation and error classification live here once, not in each.

use crate::Jbig2Error;
use crate::encode::arith::Jbig2ArithCoder;
use crate::encode::document::{Jbig2Encoder, PdfSplitOutput, ResourceLimitExceeded};
use crate::encode::halftone::{EncodedHalftonePage, HalftoneEdgeOverlay};
pub use crate::encode::halftone::{
    HalftoneOptions, HalftonePreset, HalftoneScreen, ToneCurve, encode_halftone_gray8,
};
use crate::encode::structs::{FileHeader, Jbig2Config, PageInfo, Segment, SegmentType};
use crate::encode::sym::{BitImage, Rect};
use crate::shared::bitmap::Polarity;
use fax::encoder::Encoder as FaxEncoder;
use fax::{Color as FaxColor, VecWriter as FaxVecWriter};
use std::collections::BTreeMap;

/// How a [`BilevelImage`]'s bytes encode its pixels. Every layout is
/// row-major and top-down, with rows `stride` bytes apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PixelLayout {
    /// One bit per pixel, MSB first: PBM, Leptonica `PIX`, TIFF bilevel
    /// strips, 1bpp DIBs. Bits past the width in each row are ignored.
    Packed1 { stride: usize },
    /// One byte per pixel. With [`Polarity::OneIsBlack`] any non-zero byte is
    /// black; with [`Polarity::ZeroIsBlack`] only a zero byte is.
    Bytes { stride: usize },
    /// 8-bit grayscale, thresholded: a pixel is black when its value is
    /// **below** `threshold`. Polarity is ignored, since grayscale is always
    /// 0 = black.
    Gray8 { stride: usize, threshold: u8 },
}

impl PixelLayout {
    /// Bytes between the starts of consecutive rows.
    pub fn stride(&self) -> usize {
        match *self {
            PixelLayout::Packed1 { stride }
            | PixelLayout::Bytes { stride }
            | PixelLayout::Gray8 { stride, .. } => stride,
        }
    }

    /// Bytes one row of `width` pixels occupies in this layout.
    pub fn row_bytes(&self, width: u32) -> usize {
        let width = width as usize;
        match self {
            PixelLayout::Packed1 { .. } => width.div_ceil(8),
            PixelLayout::Bytes { .. } | PixelLayout::Gray8 { .. } => width,
        }
    }
}

/// A borrowed, validated view of a bilevel (or grayscale, to be thresholded)
/// image in the caller's own buffer.
///
/// Construction checks the dimensions, the stride and the buffer length, so
/// a `BilevelImage` that exists can always be converted.
#[derive(Clone, Copy, Debug)]
pub struct BilevelImage<'a> {
    width: u32,
    height: u32,
    data: &'a [u8],
    layout: PixelLayout,
    polarity: Polarity,
}

impl<'a> BilevelImage<'a> {
    /// A view over `data` in any layout. `data` needs
    /// `stride * (height - 1) + row_bytes` bytes: the last row need not be
    /// padded out to the stride.
    pub fn new(
        width: u32,
        height: u32,
        data: &'a [u8],
        layout: PixelLayout,
        polarity: Polarity,
    ) -> Result<Self, Jbig2Error> {
        let max = BitImage::MAX_DIMENSION as u64;
        for (name, value) in [("width", width), ("height", height)] {
            if value == 0 || u64::from(value) > max {
                return Err(Jbig2Error::invalid_input(format!(
                    "{name} must be between 1 and {max}, got {value}"
                )));
            }
        }
        let row_bytes = layout.row_bytes(width);
        let stride = layout.stride();
        if stride < row_bytes {
            return Err(Jbig2Error::invalid_input(format!(
                "stride {stride} is shorter than a {width}-pixel row ({row_bytes} bytes)"
            )));
        }
        let required = stride
            .checked_mul(height as usize - 1)
            .and_then(|bytes| bytes.checked_add(row_bytes))
            .ok_or_else(|| {
                Jbig2Error::invalid_input("image size overflows the address space".to_string())
            })?;
        if data.len() < required {
            // Packed data passed where bytes were declared is *the* mistake a
            // byte-per-pixel API invites; name it rather than a bare length.
            if matches!(layout, PixelLayout::Bytes { .. })
                && stride == width as usize
                && data.len() == (width as usize).div_ceil(8) * height as usize
            {
                return Err(Jbig2Error::PackedDataDetected);
            }
            return Err(Jbig2Error::invalid_input(format!(
                "buffer has {} bytes but a {width}x{height} image needs {required}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
            layout,
            polarity,
        })
    }

    /// Packed 1bpp rows, MSB first, `stride` bytes apart.
    pub fn packed(
        width: u32,
        height: u32,
        stride: usize,
        data: &'a [u8],
        polarity: Polarity,
    ) -> Result<Self, Jbig2Error> {
        Self::new(
            width,
            height,
            data,
            PixelLayout::Packed1 { stride },
            polarity,
        )
    }

    /// One byte per pixel, unpadded rows, any non-zero byte black: the layout
    /// [`encode_single_image`](crate::encode_single_image) has always taken.
    pub fn bytes(width: u32, height: u32, data: &'a [u8]) -> Result<Self, Jbig2Error> {
        Self::new(
            width,
            height,
            data,
            PixelLayout::Bytes {
                stride: width as usize,
            },
            Polarity::OneIsBlack,
        )
    }

    /// 8-bit grayscale, unpadded rows, black where the value is below
    /// `threshold`.
    pub fn gray8(
        width: u32,
        height: u32,
        data: &'a [u8],
        threshold: u8,
    ) -> Result<Self, Jbig2Error> {
        Self::new(
            width,
            height,
            data,
            PixelLayout::Gray8 {
                stride: width as usize,
                threshold,
            },
            Polarity::ZeroIsBlack,
        )
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn layout(&self) -> PixelLayout {
        self.layout
    }

    pub fn polarity(&self) -> Polarity {
        self.polarity
    }

    /// Convert to the encoder's packed bitmap (1 = black).
    pub fn to_bit_image(&self) -> Result<BitImage, Jbig2Error> {
        let (width, height) = (self.width as usize, self.height as usize);
        let result = match (self.layout, self.polarity) {
            (PixelLayout::Packed1 { stride }, polarity) => BitImage::from_packed_rows(
                width,
                height,
                stride,
                self.data,
                polarity == Polarity::ZeroIsBlack,
            ),
            (PixelLayout::Bytes { stride }, Polarity::OneIsBlack) => {
                BitImage::from_byte_rows(width, height, stride, self.data, |value| value != 0)
            }
            (PixelLayout::Bytes { stride }, Polarity::ZeroIsBlack) => {
                BitImage::from_byte_rows(width, height, stride, self.data, |value| value == 0)
            }
            (PixelLayout::Gray8 { stride, threshold }, _) => {
                BitImage::from_byte_rows(width, height, stride, self.data, |value| {
                    value < threshold
                })
            }
        };
        result.map_err(Jbig2Error::invalid_input)
    }
}

/// A named encoder configuration. These are the configurations that were
/// measured to matter; [`Jbig2Config`] remains the expert surface for the
/// fifty-odd tuning fields underneath them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Preset {
    /// [`Jbig2Config::default`]: symbol coding on.
    #[default]
    Default,
    /// [`Jbig2Config::text`]: symbol coding tuned for text.
    Text,
    /// [`Jbig2Config::generic`]: one generic region per page, bit-exact.
    Generic,
    /// [`Jbig2Config::lossless`]: generic region, no duplicate-line removal,
    /// no dictionary. The safest choice for viewers that mishandle globals.
    Lossless,
    /// [`Jbig2Config::text_lossless`]: pixel-exact symbol coding.
    TextLossless,
    /// [`Jbig2Config::text_lossless_max_compression`]: slower pixel-exact
    /// symbol coding that measures its alternatives.
    TextLosslessMaxCompression,
    /// [`Jbig2Config::text_symbol_unify`]: lossy glyph unification.
    TextSymbolUnify,
    /// [`Jbig2Config::text_symbol_unify_safe`]: lossy unification with a
    /// topology guard on every substitution.
    TextSymbolUnifySafe,
}

impl Preset {
    /// Every preset, in declaration order.
    pub const ALL: [Preset; 8] = [
        Preset::Default,
        Preset::Text,
        Preset::Generic,
        Preset::Lossless,
        Preset::TextLossless,
        Preset::TextLosslessMaxCompression,
        Preset::TextSymbolUnify,
        Preset::TextSymbolUnifySafe,
    ];

    /// The preset's configuration, before any [`EncodeOptions`] overrides.
    pub fn config(self) -> Jbig2Config {
        match self {
            Preset::Default => Jbig2Config::default(),
            Preset::Text => Jbig2Config::text(),
            Preset::Generic => Jbig2Config::generic(),
            Preset::Lossless => Jbig2Config::lossless(),
            Preset::TextLossless => Jbig2Config::text_lossless(),
            Preset::TextLosslessMaxCompression => Jbig2Config::text_lossless_max_compression(),
            Preset::TextSymbolUnify => Jbig2Config::text_symbol_unify(),
            Preset::TextSymbolUnifySafe => Jbig2Config::text_symbol_unify_safe(),
        }
    }

    /// Stable snake_case name, for options parsed from text.
    pub fn name(self) -> &'static str {
        match self {
            Preset::Default => "default",
            Preset::Text => "text",
            Preset::Generic => "generic",
            Preset::Lossless => "lossless",
            Preset::TextLossless => "text_lossless",
            Preset::TextLosslessMaxCompression => "text_lossless_max_compression",
            Preset::TextSymbolUnify => "text_symbol_unify",
            Preset::TextSymbolUnifySafe => "text_symbol_unify_safe",
        }
    }

    /// The preset with this [`name`](Self::name), if any.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|preset| preset.name() == name)
    }

    /// Whether the preset uses symbol coding (and so can take `refine`).
    pub fn uses_symbols(self) -> bool {
        self.config().symbol_mode
    }
}

/// The stable option surface: a [`Preset`] plus the overrides that were
/// measured to change the output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodeOptions {
    pub preset: Preset,
    /// Override the preset's refinement-coding flag. Only meaningful with a
    /// symbol-coding preset; `Some(true)` on a generic preset is an error.
    pub refine: Option<bool>,
}

impl EncodeOptions {
    pub fn new(preset: Preset) -> Self {
        Self {
            preset,
            refine: None,
        }
    }

    pub fn with_refine(mut self, refine: bool) -> Self {
        self.refine = Some(refine);
        self
    }

    /// The validated configuration these options describe.
    pub fn to_config(&self) -> Result<Jbig2Config, Jbig2Error> {
        let mut config = self.preset.config();
        if let Some(refine) = self.refine {
            if refine && !config.symbol_mode {
                return Err(Jbig2Error::invalid_config(format!(
                    "refinement requires a symbol-coding preset; '{}' codes generic regions",
                    self.preset.name()
                )));
            }
            config.refine = refine;
        }
        validate_config(&mut config)?;
        Ok(config)
    }
}

/// Normalise and validate a configuration for [`DocumentEncoder`].
///
/// Clears `text_refine` without symbol coding (it is inert there) and asks
/// for file headers (only [`DocumentEncoder::finish_file`] reads them).
fn validate_config(config: &mut Jbig2Config) -> Result<(), Jbig2Error> {
    config.want_full_headers = true;
    if !config.symbol_mode {
        config.text_refine = false;
    }
    let invalid = |message: &str| Jbig2Error::invalid_config(message);
    if config.refine && !config.symbol_mode {
        return Err(invalid("refinement requires symbol mode to be enabled"));
    }
    config.validate_exact_symbol_mode().map_err(invalid)?;
    config.generic.validate().map_err(invalid)?;
    Ok(())
}

struct HalftoneDocumentPage {
    width: u32,
    height: u32,
    dpi: u32,
    lossless: bool,
    canonical_arithmetic_termination: bool,
    parts: EncodedHalftonePage,
}

/// A multi-page encoder that owns its configuration.
///
/// Every page added to one `DocumentEncoder` shares one symbol dictionary,
/// so its output is a single JBIG2 file or a PDF `JBIG2Globals` stream plus
/// one page stream per page. Pages are analysed as they are added; the
/// source pixels are not retained.
///
/// `Send`, so it can be built on one thread and finished on another.
pub struct DocumentEncoder {
    inner: Jbig2Encoder<'static>,
    halftone_pages: Vec<HalftoneDocumentPage>,
}

impl std::fmt::Debug for DocumentEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocumentEncoder")
            .field("pages", &self.page_count())
            .finish_non_exhaustive()
    }
}

impl DocumentEncoder {
    /// An encoder for `config`, validated up front so that a bad
    /// configuration fails here as [`ErrorKind::InvalidConfig`](crate::ErrorKind::InvalidConfig).
    pub fn new(mut config: Jbig2Config) -> Result<Self, Jbig2Error> {
        validate_config(&mut config)?;
        Ok(Self {
            inner: Jbig2Encoder::owned(config),
            halftone_pages: Vec::new(),
        })
    }

    pub fn from_options(options: &EncodeOptions) -> Result<Self, Jbig2Error> {
        Self::new(options.to_config()?)
    }

    /// Add the next page.
    pub fn add_page(&mut self, image: &BilevelImage<'_>) -> Result<(), Jbig2Error> {
        self.add_bit_image(image.to_bit_image()?)
    }

    /// Add the next page from an already-packed bitmap.
    pub fn add_bit_image(&mut self, image: BitImage) -> Result<(), Jbig2Error> {
        if !self.halftone_pages.is_empty() {
            return Err(Jbig2Error::invalid_config(
                "cannot mix bilevel and halftone pages in one DocumentEncoder",
            ));
        }
        self.inner
            .add_page_bitimage(image)
            .map_err(Jbig2Error::from)
    }

    /// Add the next 8-bit grayscale page using [`HalftoneOptions`].
    pub fn add_halftone_gray8(
        &mut self,
        width: u32,
        height: u32,
        gray: &[u8],
        stride: usize,
        options: &HalftoneOptions,
    ) -> Result<(), Jbig2Error> {
        if self.inner.get_page_count() > 0 {
            return Err(Jbig2Error::invalid_config(
                "cannot mix bilevel and halftone pages in one DocumentEncoder",
            ));
        }
        let parts =
            crate::encode::halftone::encode_halftone_gray8_parts(width, height, gray, stride, options)?;
        self.halftone_pages.push(HalftoneDocumentPage {
            width,
            height,
            dpi: options.dpi,
            lossless: options.lossless,
            canonical_arithmetic_termination: options.canonical_arithmetic_termination,
            parts,
        });
        Ok(())
    }

    pub fn page_count(&self) -> usize {
        self.inner.get_page_count() + self.halftone_pages.len()
    }

    /// Finish as a standalone JBIG2 file (with file header).
    pub fn finish_file(mut self) -> Result<Vec<u8>, Jbig2Error> {
        self.require_pages()?;
        if !self.halftone_pages.is_empty() {
            return finish_halftone_file(&self.halftone_pages).map_err(Jbig2Error::from);
        }
        self.inner.flush().map_err(Jbig2Error::from)
    }

    /// Finish as PDF fragments: optional globals plus one stream per page.
    pub fn finish_pdf(mut self) -> Result<PdfSplitOutput, Jbig2Error> {
        self.require_pages()?;
        if !self.halftone_pages.is_empty() {
            return finish_halftone_pdf(&self.halftone_pages).map_err(Jbig2Error::from);
        }
        self.inner.flush_pdf_split().map_err(Jbig2Error::from)
    }

    fn require_pages(&self) -> Result<(), Jbig2Error> {
        if self.page_count() == 0 {
            return Err(Jbig2Error::invalid_input("no pages were added".to_string()));
        }
        Ok(())
    }
}

pub(crate) const MAX_RESIDUAL_PACK_REGIONS: usize = 64;
pub(crate) const AGGLOMERATIVE_PRECLUSTER_CAP: usize = 256;

#[derive(Clone)]
pub(crate) struct BBoxCluster {
    pub(crate) x0: u32,
    pub(crate) y0: u32,
    pub(crate) x1: u32,
    pub(crate) y1: u32,
    pub(crate) members: Vec<usize>,
}

impl BBoxCluster {
    #[inline]
    pub(crate) fn area(&self) -> u64 {
        u64::from(self.x1.saturating_sub(self.x0))
            .saturating_mul(u64::from(self.y1.saturating_sub(self.y0)))
    }

    #[inline]
    pub(crate) fn union_with(&self, other: &Self) -> (u32, u32, u32, u32, u64) {
        let x0 = self.x0.min(other.x0);
        let y0 = self.y0.min(other.y0);
        let x1 = self.x1.max(other.x1);
        let y1 = self.y1.max(other.y1);
        let area =
            u64::from(x1.saturating_sub(x0)).saturating_mul(u64::from(y1.saturating_sub(y0)));
        (x0, y0, x1, y1, area)
    }

    #[inline]
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        self.x0 < other.x1 && other.x0 < self.x1 && self.y0 < other.y1 && other.y0 < self.y1
    }
}

pub(crate) fn precluster_by_spatial_grid(
    mut clusters: Vec<BBoxCluster>,
    cap: usize,
) -> Vec<BBoxCluster> {
    let mut cell = 64u32;
    while clusters.len() > cap && cell <= 4096 {
        let mut grid: BTreeMap<(u32, u32), BBoxCluster> = BTreeMap::new();
        for cluster in clusters {
            let key = (cluster.y0 / cell, cluster.x0 / cell);
            match grid.get_mut(&key) {
                Some(existing) => {
                    existing.x0 = existing.x0.min(cluster.x0);
                    existing.y0 = existing.y0.min(cluster.y0);
                    existing.x1 = existing.x1.max(cluster.x1);
                    existing.y1 = existing.y1.max(cluster.y1);
                    existing.members.extend(cluster.members);
                }
                None => {
                    grid.insert(key, cluster);
                }
            }
        }
        clusters = grid.into_values().collect();
        cell = cell.saturating_mul(2);
    }
    clusters
}

pub(crate) fn find_best_merge_pair(
    clusters: &[BBoxCluster],
    prioritize_overlap: bool,
) -> (usize, usize, i64) {
    let mut best_i = 0usize;
    let mut best_j = 1usize;
    let mut best_cost = i64::MAX;
    let mut best_union_area = u64::MAX;

    for i in 0..clusters.len() {
        let area_i = clusters[i].area();
        for j in (i + 1)..clusters.len() {
            let (_, _, _, _, union_area) = clusters[i].union_with(&clusters[j]);
            let added = union_area as i64 - area_i as i64 - clusters[j].area() as i64;
            let cost = if prioritize_overlap && clusters[i].overlaps(&clusters[j]) {
                i64::MIN
            } else {
                added
            };
            if cost < best_cost || (cost == best_cost && union_area < best_union_area) {
                best_cost = cost;
                best_union_area = union_area;
                best_i = i;
                best_j = j;
            }
        }
    }
    (best_i, best_j, best_cost)
}

pub(crate) fn merge_cluster_pair(clusters: &mut Vec<BBoxCluster>, i: usize, j: usize) {
    let removed = clusters.swap_remove(j);
    let target = &mut clusters[i];
    target.x0 = target.x0.min(removed.x0);
    target.y0 = target.y0.min(removed.y0);
    target.x1 = target.x1.max(removed.x1);
    target.y1 = target.y1.max(removed.y1);
    target.members.extend(removed.members);
}

pub(crate) fn encode_generic_region_payload_with_options(
    image: &BitImage,
    x: u32,
    y: u32,
    comb_operator: u8,
    mmr: bool,
    template: u8,
    tpgdon: bool,
    canonical: bool,
) -> anyhow::Result<Vec<u8>> {
    let mut payload = Vec::with_capacity(18 + 8);
    payload.extend_from_slice(&(image.width as u32).to_be_bytes());
    payload.extend_from_slice(&(image.height as u32).to_be_bytes());
    payload.extend_from_slice(&x.to_be_bytes());
    payload.extend_from_slice(&y.to_be_bytes());
    payload.push(comb_operator & 0x07);

    if mmr {
        payload.push(0x01); // MMR = 1, 0 AT bytes per T.88 §7.4.6.3
        let mmr_bytes = encode_bitmap_mmr_bytes(image)?;
        payload.extend_from_slice(&mmr_bytes);
        return Ok(payload);
    }

    let mut flags = (template & 0x03) << 1;
    if tpgdon {
        flags |= 0x08;
    }
    payload.push(flags);

    let at: [(i16, i8); 4] = match template {
        0 => [(3, -1), (-3, -1), (2, -2), (-2, -2)],
        1 => [(3, -1), (0, 0), (0, 0), (0, 0)],
        _ => [(2, -1), (0, 0), (0, 0), (0, 0)],
    };
    let at_count = if template == 0 { 4 } else { 1 };
    for &(ax, ay) in at.iter().take(at_count) {
        payload.push(ax as i8 as u8);
        payload.push(ay as u8);
    }

    let mut coder = Jbig2ArithCoder::new();
    coder.encode_generic_region_with_options(
        image.packed_words(),
        image.width,
        image.height,
        template,
        &at,
        tpgdon,
    )?;
    coder.flush_with_termination(true, canonical);
    payload.extend_from_slice(coder.as_bytes());
    Ok(payload)
}

fn encode_bitmap_mmr_bytes(image: &BitImage) -> anyhow::Result<Vec<u8>> {
    let width = u16::try_from(image.width).map_err(|_| {
        anyhow::anyhow!("bitmap width {} exceeds MMR encoder limit", image.width)
    })?;
    let mut encoder = FaxEncoder::new(FaxVecWriter::new());
    for y in 0..image.height {
        let row = (0..image.width).map(|x| {
            if image.get_usize(x, y) {
                FaxColor::Black
            } else {
                FaxColor::White
            }
        });
        encoder
            .encode_line(row, u32::from(width))
            .map_err(|e| anyhow::anyhow!("fax encoder failed: {e:?}"))?;
    }
    let writer = encoder
        .finish()
        .map_err(|e| anyhow::anyhow!("fax encoder finish failed: {e:?}"))?;
    Ok(writer.finish())
}

pub(crate) fn encode_best_generic_region_payload(
    image: &BitImage,
    x: u32,
    y: u32,
    comb_operator: u8,
    canonical: bool,
) -> anyhow::Result<Vec<u8>> {
    let pixels = image.width.saturating_mul(image.height);
    let mut best = encode_generic_region_payload_with_options(
        image,
        x,
        y,
        comb_operator,
        false,
        0,
        true,
        canonical,
    )?;

    if pixels <= 262_144 {
        let t2 = encode_generic_region_payload_with_options(
            image,
            x,
            y,
            comb_operator,
            false,
            2,
            true,
            canonical,
        )?;
        if t2.len() < best.len() {
            best = t2;
        }
    }

    if image.width <= u16::MAX as usize && pixels <= 2_000_000 {
        let mmr = encode_generic_region_payload_with_options(
            image,
            x,
            y,
            comb_operator,
            true,
            0,
            false,
            canonical,
        )?;
        if mmr.len() < best.len() {
            best = mmr;
        }
    }

    Ok(best)
}

fn encoded_segments_bytes(segments: &[Segment]) -> anyhow::Result<usize> {
    let mut bytes = Vec::new();
    for segment in segments {
        segment.write_into(&mut bytes)?;
    }
    Ok(bytes.len())
}

fn tile_ink_bbox(
    bitmap: &BitImage,
    tx: usize,
    ty: usize,
    tw: usize,
    th: usize,
) -> Option<(u32, u32, u32, u32)> {
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    for y in ty..(ty + th) {
        for x in tx..(tx + tw) {
            if bitmap.get_usize(x, y) {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x == usize::MAX {
        return None;
    }
    Some((
        min_x as u32,
        min_y as u32,
        max_x as u32 + 1,
        max_y as u32 + 1,
    ))
}

fn collect_overlay_tile_boxes(bitmap: &BitImage) -> Vec<BBoxCluster> {
    const TILE: usize = 32;
    let mut boxes = Vec::new();
    let mut ty = 0usize;
    while ty < bitmap.height {
        let th = (bitmap.height - ty).min(TILE);
        let mut tx = 0usize;
        while tx < bitmap.width {
            let tw = (bitmap.width - tx).min(TILE);
            if let Some((x0, y0, x1, y1)) = tile_ink_bbox(bitmap, tx, ty, tw, th) {
                boxes.push(BBoxCluster {
                    x0,
                    y0,
                    x1,
                    y1,
                    members: Vec::new(),
                });
            }
            tx += TILE;
        }
        ty += TILE;
    }
    boxes
}

fn any_boxes_overlap(boxes: &[BBoxCluster]) -> bool {
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            if boxes[i].overlaps(&boxes[j]) {
                return true;
            }
        }
    }
    false
}

fn crop_overlay_subimage(
    source: &BitImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> anyhow::Result<BitImage> {
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    let mut sub = BitImage::new(w, h).map_err(|e| anyhow::anyhow!(e))?;
    let block = Rect {
        x: x0,
        y: y0,
        width: w,
        height: h,
    };
    sub.or_block_from(source, &block, 0, 0);
    Ok(sub)
}

fn capture_overlay_candidate(
    boxes: &[BBoxCluster],
    cost: i64,
    thresholds: &[i64; 3],
    captured: &mut [bool; 3],
    last_count: &mut usize,
    candidate_sets: &mut Vec<Vec<(u32, u32, u32, u32)>>,
) {
    for (slot, &thresh) in thresholds.iter().enumerate() {
        if !captured[slot] && cost > thresh {
            captured[slot] = true;
            if boxes.len() != *last_count {
                *last_count = boxes.len();
                candidate_sets.push(boxes.iter().map(|b| (b.x0, b.y0, b.x1, b.y1)).collect());
            }
        }
    }
}

fn pack_halftone_edge_overlay_regions(
    overlay: &HalftoneEdgeOverlay,
    first_number: u32,
    page_number: u32,
    lossless: bool,
    canonical: bool,
) -> anyhow::Result<Vec<Segment>> {
    let mut boxes = collect_overlay_tile_boxes(&overlay.bitmap);
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    if boxes.len() > AGGLOMERATIVE_PRECLUSTER_CAP {
        boxes = precluster_by_spatial_grid(boxes, AGGLOMERATIVE_PRECLUSTER_CAP);
    }

    let thresholds = [512i64, 2048, 8192];
    let mut captured = [false; 3];
    let mut candidate_sets: Vec<Vec<(u32, u32, u32, u32)>> = Vec::with_capacity(4);
    let mut last_count = usize::MAX;

    while boxes.len() > 1 {
        let (i, j, cost) = find_best_merge_pair(&boxes, true);
        if cost != i64::MIN && boxes.len() <= MAX_RESIDUAL_PACK_REGIONS && !any_boxes_overlap(&boxes) {
            capture_overlay_candidate(
                &boxes,
                cost,
                &thresholds,
                &mut captured,
                &mut last_count,
                &mut candidate_sets,
            );
        }
        merge_cluster_pair(&mut boxes, i, j);
    }
    candidate_sets.push(vec![(boxes[0].x0, boxes[0].y0, boxes[0].x1, boxes[0].y1)]);

    let seg_type = if lossless {
        SegmentType::ImmediateLosslessGenericRegion
    } else {
        SegmentType::ImmediateGenericRegion
    };
    let mut best_segments = Vec::new();
    let mut best_bytes = usize::MAX;

    for mut rects in candidate_sets {
        rects.sort_unstable_by_key(|r| (r.1, r.0));
        let mut segments = Vec::with_capacity(rects.len());
        for (x0, y0, x1, y1) in rects {
            let sub = crop_overlay_subimage(&overlay.bitmap, x0, y0, x1, y1)?;
            let (off, trimmed) = sub.trim();
            if trimmed.count_ones() == 0 {
                continue;
            }
            let payload = encode_best_generic_region_payload(
                &trimmed,
                x0 + off.x,
                y0 + off.y,
                overlay.comb_operator,
                canonical,
            )?;
            segments.push(Segment {
                number: first_number + segments.len() as u32,
                seg_type,
                deferred_non_retain: false,
                retain_flags: 0,
                page_association_type: 0,
                referred_to: Vec::new(),
                page: Some(page_number),
                payload,
            });
        }
        let bytes = encoded_segments_bytes(&segments)?;
        if bytes < best_bytes {
            best_bytes = bytes;
            best_segments = segments;
        }
    }

    Ok(best_segments)
}

fn build_halftone_overlay_segments(
    page: &HalftoneDocumentPage,
    first_number: u32,
    page_number: u32,
) -> anyhow::Result<Vec<Segment>> {
    let Some(overlay) = &page.parts.edge_overlay else {
        return Ok(Vec::new());
    };
    pack_halftone_edge_overlay_regions(
        overlay,
        first_number,
        page_number,
        page.lossless,
        page.canonical_arithmetic_termination,
    )
}

fn finish_halftone_file(pages: &[HalftoneDocumentPage]) -> anyhow::Result<Vec<u8>> {
    let mut out = FileHeader {
        organisation_type: false,
        unknown_n_pages: false,
        n_pages: pages.len() as u32,
    }
    .to_bytes();

    let mut seg_num = 1u32;
    for (idx, page) in pages.iter().enumerate() {
        let page_num = idx as u32 + 1;
        let page_info_num = seg_num;
        let dict_num = seg_num + 1;
        let ht_num = seg_num + 2;
        let overlay_segs = build_halftone_overlay_segments(page, seg_num + 3, page_num)?;
        let eop_num = seg_num + 3 + overlay_segs.len() as u32;
        seg_num = eop_num + 1;

        Segment {
            number: page_info_num,
            seg_type: SegmentType::PageInformation,
            deferred_non_retain: false,
            retain_flags: 0,
            page_association_type: 0,
            referred_to: Vec::new(),
            page: Some(page_num),
            payload: PageInfo {
                width: page.width,
                height: page.height,
                xres: page.dpi,
                yres: page.dpi,
                default_pixel: false,
                operator_override: !overlay_segs.is_empty(),
                ..Default::default()
            }
            .to_bytes(),
        }
        .write_into(&mut out)?;

        Segment {
            number: dict_num,
            seg_type: SegmentType::PatternDictionary,
            deferred_non_retain: false,
            retain_flags: 0,
            page_association_type: 0,
            referred_to: Vec::new(),
            page: Some(page_num),
            payload: page.parts.pattern_dict_payload.clone(),
        }
        .write_into(&mut out)?;

        Segment {
            number: ht_num,
            seg_type: page.parts.halftone_seg_type,
            deferred_non_retain: false,
            retain_flags: 0,
            page_association_type: 0,
            referred_to: vec![dict_num],
            page: Some(page_num),
            payload: page.parts.halftone_region_payload.clone(),
        }
        .write_into(&mut out)?;

        for seg in &overlay_segs {
            seg.write_into(&mut out)?;
        }

        Segment {
            number: eop_num,
            seg_type: SegmentType::EndOfPage,
            deferred_non_retain: false,
            retain_flags: 0,
            page_association_type: 0,
            referred_to: Vec::new(),
            page: Some(page_num),
            payload: Vec::new(),
        }
        .write_into(&mut out)?;
    }

    Segment {
        number: seg_num,
        seg_type: SegmentType::EndOfFile,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 2,
        referred_to: Vec::new(),
        page: None,
        payload: Vec::new(),
    }
    .write_into(&mut out)?;

    Ok(out)
}

fn finish_halftone_pdf(pages: &[HalftoneDocumentPage]) -> anyhow::Result<PdfSplitOutput> {
    let dict_count = pages.len() as u32;
    let mut globals = Vec::new();
    for (idx, page) in pages.iter().enumerate() {
        Segment {
            number: idx as u32 + 1,
            seg_type: SegmentType::PatternDictionary,
            deferred_non_retain: false,
            retain_flags: 0,
            page_association_type: 2,
            referred_to: Vec::new(),
            page: None,
            payload: page.parts.pattern_dict_payload.clone(),
        }
        .write_into(&mut globals)?;
    }

    let mut page_streams = Vec::with_capacity(pages.len());
    let mut generic_region_bytes_per_page = Vec::with_capacity(pages.len());
    let local_dict_bytes_per_page = vec![0usize; pages.len()];
    let text_region_bytes_per_page = vec![0usize; pages.len()];

    for (idx, page) in pages.iter().enumerate() {
        let dict_num = idx as u32 + 1;
        let page_info_num = dict_count + 1;
        let ht_num = dict_count + 2;
        let overlay_segs = build_halftone_overlay_segments(page, dict_count + 3, 1)?;

        let mut page_stream = Vec::new();
        Segment {
            number: page_info_num,
            seg_type: SegmentType::PageInformation,
            deferred_non_retain: false,
            retain_flags: 0,
            page_association_type: 0,
            referred_to: Vec::new(),
            page: Some(1),
            payload: PageInfo {
                width: page.width,
                height: page.height,
                xres: page.dpi,
                yres: page.dpi,
                default_pixel: false,
                operator_override: !overlay_segs.is_empty(),
                ..Default::default()
            }
            .to_bytes(),
        }
        .write_into(&mut page_stream)?;

        Segment {
            number: ht_num,
            seg_type: page.parts.halftone_seg_type,
            deferred_non_retain: false,
            retain_flags: 0,
            page_association_type: 0,
            referred_to: vec![dict_num],
            page: Some(1),
            payload: page.parts.halftone_region_payload.clone(),
        }
        .write_into(&mut page_stream)?;

        let overlay_start = page_stream.len();
        for seg in &overlay_segs {
            seg.write_into(&mut page_stream)?;
        }
        generic_region_bytes_per_page.push(page_stream.len().saturating_sub(overlay_start));
        page_streams.push(page_stream);
    }

    Ok(PdfSplitOutput {
        global_segments: Some(globals),
        page_streams,
        local_dict_bytes_per_page,
        text_region_bytes_per_page,
        generic_region_bytes_per_page,
    })
}

/// Classify an encoder-internal error: a configured resource budget the
/// output would exceed is classified [`ErrorKind::ResourceLimit`](crate::ErrorKind::ResourceLimit);
/// anything else is an encoding failure.
impl From<anyhow::Error> for Jbig2Error {
    fn from(error: anyhow::Error) -> Self {
        if let Some(limit) = error.downcast_ref::<ResourceLimitExceeded>() {
            return Jbig2Error::resource_limit(&limit.0);
        }
        Jbig2Error::EncodingFailed {
            message: error.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<DocumentEncoder>();
    };

    /// A deterministic test page with repeated glyph-like marks.
    fn page(width: u32, height: u32) -> Vec<u8> {
        (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                u8::from((x / 3 + y / 5) % 7 == 0 || (x % 11 == 0 && y % 13 < 6))
            })
            .collect()
    }

    fn pack(pixels: &[u8], width: u32, height: u32, stride: usize, zero_is_black: bool) -> Vec<u8> {
        let mut out = vec![if zero_is_black { 0xFF } else { 0 }; stride * height as usize];
        for y in 0..height as usize {
            for x in 0..width as usize {
                let black = pixels[y * width as usize + x] != 0;
                if black != zero_is_black {
                    out[y * stride + x / 8] |= 0x80 >> (x % 8);
                } else {
                    out[y * stride + x / 8] &= !(0x80 >> (x % 8));
                }
            }
        }
        out
    }

    fn encode(image: &BilevelImage<'_>, preset: Preset) -> Vec<u8> {
        let mut encoder = DocumentEncoder::from_options(&EncodeOptions::new(preset)).unwrap();
        encoder.add_page(image).unwrap();
        encoder.finish_file().unwrap()
    }

    /// Checks that the page packed at `stride` in either polarity encodes
    /// to `reference`.
    fn assert_packed_layouts_match(
        pixels: &[u8],
        width: u32,
        height: u32,
        stride: usize,
        preset: Preset,
        reference: &[u8],
    ) {
        for zero_is_black in [false, true] {
            let packed = pack(pixels, width, height, stride, zero_is_black);
            let polarity = if zero_is_black {
                Polarity::ZeroIsBlack
            } else {
                Polarity::OneIsBlack
            };
            let image = BilevelImage::packed(width, height, stride, &packed, polarity).unwrap();
            assert_eq!(
                encode(&image, preset),
                reference,
                "packed stride {stride} {polarity:?}"
            );
        }
    }

    #[test]
    fn every_layout_and_polarity_encodes_identically() {
        let (width, height) = (77u32, 41u32);
        let pixels = page(width, height);
        for preset in [Preset::Default, Preset::Generic] {
            let reference = encode(
                &BilevelImage::bytes(width, height, &pixels).unwrap(),
                preset,
            );
            for stride in [10usize, 13, 16] {
                assert_packed_layouts_match(&pixels, width, height, stride, preset, &reference);
            }
            let inverted: Vec<u8> = pixels.iter().map(|&p| u8::from(p == 0)).collect();
            let image = BilevelImage::new(
                width,
                height,
                &inverted,
                PixelLayout::Bytes {
                    stride: width as usize,
                },
                Polarity::ZeroIsBlack,
            )
            .unwrap();
            assert_eq!(encode(&image, preset), reference);
            let gray: Vec<u8> = pixels
                .iter()
                .map(|&p| if p != 0 { 30 } else { 220 })
                .collect();
            let image = BilevelImage::gray8(width, height, &gray, 128).unwrap();
            assert_eq!(encode(&image, preset), reference);
        }
    }

    #[test]
    fn the_facade_matches_the_legacy_entry_points() {
        let (width, height) = (64u32, 48u32);
        let pixels = page(width, height);
        let image = BilevelImage::bytes(width, height, &pixels).unwrap();
        let legacy = crate::encode_single_image(&pixels, width, height, false).unwrap();
        assert_eq!(encode(&image, Preset::Default), legacy.page_data);

        let legacy = crate::encode_single_image(&pixels, width, height, true).unwrap();
        let mut encoder = DocumentEncoder::new(Jbig2Config::default()).unwrap();
        encoder.add_page(&image).unwrap();
        let split = encoder.finish_pdf().unwrap();
        assert_eq!(split.global_segments, legacy.global_data);
        assert_eq!(split.page_streams, vec![legacy.page_data]);
    }

    #[test]
    fn validation_errors_carry_their_kind() {
        let err = BilevelImage::bytes(0, 4, &[]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        let err = BilevelImage::packed(9, 2, 1, &[0; 4], Polarity::OneIsBlack).unwrap_err();
        assert_eq!(
            err.kind(),
            ErrorKind::InvalidInput,
            "stride shorter than a row"
        );
        let err = BilevelImage::packed(9, 2, 2, &[0; 3], Polarity::OneIsBlack).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "buffer too short");
        // The last row need not be padded out to the stride.
        BilevelImage::packed(9, 2, 4, &[0; 6], Polarity::OneIsBlack).unwrap();
        let err = BilevelImage::bytes(16, 2, &[0; 4]).unwrap_err();
        assert!(matches!(err, Jbig2Error::PackedDataDetected));

        let err = EncodeOptions::new(Preset::Generic)
            .with_refine(true)
            .to_config()
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidConfig);
        let mut config = Jbig2Config::generic();
        config.refine = true;
        assert_eq!(
            DocumentEncoder::new(config).unwrap_err().kind(),
            ErrorKind::InvalidConfig
        );

        let err = DocumentEncoder::new(Jbig2Config::default())
            .unwrap()
            .finish_file()
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn resource_limit_refusals_are_classified() {
        let (width, height) = (64u32, 48u32);
        let pixels = page(width, height);
        let mut config = Jbig2Config::default();
        config.decoder_resource_limits.max_cold_page_work_pixels = Some(1);
        let mut encoder = DocumentEncoder::new(config).unwrap();
        encoder
            .add_page(&BilevelImage::bytes(width, height, &pixels).unwrap())
            .unwrap();
        let err = encoder.finish_pdf().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ResourceLimit, "{err}");
    }

    #[cfg(feature = "decode")]
    #[test]
    fn decoded_bitmaps_copy_out_in_any_stride_and_polarity() {
        use crate::decode::{DecodeOptions, decode_file};
        let (width, height) = (77u32, 41u32);
        let pixels = page(width, height);
        let file = encode(
            &BilevelImage::bytes(width, height, &pixels).unwrap(),
            Preset::Generic,
        );
        let document = decode_file(&file, &DecodeOptions::default()).unwrap();
        let bitmap = document.first_page().unwrap();
        assert_eq!(bitmap.to_bytes_per_pixel(), pixels);
        for stride in [10usize, 16] {
            for (polarity, zero_is_black) in
                [(Polarity::OneIsBlack, false), (Polarity::ZeroIsBlack, true)]
            {
                let mut out = vec![0u8; stride * height as usize];
                bitmap.copy_packed_rows(&mut out, stride, polarity).unwrap();
                let expected = pack(&pixels, width, height, stride, zero_is_black);
                // Bits past the width are white in the requested polarity;
                // compare only the image bits and the row bytes it occupies.
                let image = BilevelImage::packed(width, height, stride, &out, polarity).unwrap();
                let again =
                    BilevelImage::packed(width, height, stride, &expected, polarity).unwrap();
                assert_eq!(
                    image.to_bit_image().unwrap().packed_words(),
                    again.to_bit_image().unwrap().packed_words()
                );
            }
        }
        let mut short = vec![0u8; 9];
        assert!(
            bitmap
                .copy_packed_rows(&mut short, 10, Polarity::OneIsBlack)
                .is_err()
        );
    }

    #[test]
    fn every_preset_has_a_valid_round_tripping_name() {
        for preset in Preset::ALL {
            assert_eq!(Preset::from_name(preset.name()), Some(preset));
            let result = EncodeOptions::new(preset).to_config();
            if cfg!(feature = "symboldict") {
                result.unwrap();
            }
        }
        assert_eq!(Preset::from_name("nonsense"), None);
    }
}
