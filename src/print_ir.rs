//! Opt-in PDF print inspection. These declarations describe the authored PDF
//! colour and graphics state independently of the display renderer's conversions.

use std::{collections::HashMap, sync::Arc};

pub mod coverage;

use crate::document::{DocumentError, DocumentSnapshot, PageIndex, ParseContext};
use crate::object::{Dictionary, ObjectId, PdfObject, decode_text_string_lossy};

/// Resource ceilings for one document or page print inspection.
#[derive(Debug, Clone)]
pub struct PrintRetentionLimits {
    /// Maximum number of output-intent dictionaries per document.
    pub max_output_intents: usize,
    /// Maximum number of distinct embedded profiles per report.
    pub max_icc_profiles: usize,
    /// Total decoded embedded ICC bytes across the returned profiles.
    pub max_icc_bytes: usize,
    /// Maximum bytes of original packed and codec-encoded image samples held by a report.
    pub max_sample_bytes: usize,
    /// Maximum combined source bytes in output-intent text strings.
    pub max_text_bytes: usize,
    /// Maximum number of recorded draws per page.
    pub max_draws: usize,
    /// Maximum number of distinct graphics states or transparency groups per page.
    pub max_states: usize,
    /// Maximum number of distinct paint values or colour declarations per page.
    pub max_paints: usize,
}

impl Default for PrintRetentionLimits {
    fn default() -> Self {
        Self {
            max_output_intents: 64,
            max_icc_profiles: 64,
            max_icc_bytes: 64 << 20,
            max_sample_bytes: 64 << 20,
            max_text_bytes: 64 << 10,
            max_draws: 500_000,
            max_states: 65_536,
            max_paints: 131_072,
        }
    }
}

/// An error reading or retaining print metadata.
#[derive(Debug, Clone, thiserror::Error)]
pub enum PrintInspectionError {
    /// Object resolution or stream decoding failed.
    #[error(transparent)]
    Document(#[from] DocumentError),
    /// The page interpreter failed to finish.
    #[error(transparent)]
    Content(#[from] crate::content::ContentError),
    /// A declaration has an invalid value or PDF object type.
    #[error("invalid print metadata /{0}")]
    Invalid(&'static str),
    /// An inspection resource ceiling was reached.
    #[error("print inspection limit exceeded: {0}")]
    Limit(&'static str),
}

/// Identifier into an inspection report's embedded profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IccProfileId(usize);

/// One embedded profile, as decoded from the PDF stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddedIccProfile {
    /// SHA-256 of the decoded ICC payload.
    pub sha256: [u8; 32],
    /// Complete decoded ICC payload.
    pub bytes: Arc<[u8]>,
}

/// An authored PDF output-intent declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputIntent {
    /// Source indirect object, when available.
    pub object: Option<ObjectId>,
    /// The byte string of the PDF name in `/S`, e.g. `GTS_PDFX`.
    pub subtype: Option<Arc<[u8]>>,
    /// Human-readable output condition.
    pub output_condition: Option<String>,
    /// Registry or custom identifier of the output condition.
    pub output_condition_identifier: Option<String>,
    /// Registry name supplied by the PDF.
    pub registry_name: Option<String>,
    /// Additional information supplied by the PDF.
    pub info: Option<String>,
    /// Original indirect embedded profile object, when present.
    pub profile_object: Option<ObjectId>,
    /// Identifier of the embedded profile in the inspection report.
    pub profile: Option<IccProfileId>,
}

/// Catalog-level output intents and their embedded profiles.
#[derive(Debug, Clone)]
pub struct DocumentPrintMetadata {
    /// Indirect catalog object supplying the output intents.
    pub catalog: ObjectId,
    intents: Vec<OutputIntent>,
    profiles: Vec<EmbeddedIccProfile>,
}

#[derive(Debug, Default)]
struct ProfileTable {
    profiles: Vec<EmbeddedIccProfile>,
    by_object: HashMap<ObjectId, IccProfileId>,
    bytes: usize,
}

impl ProfileTable {
    fn retain(
        &mut self,
        document: &DocumentSnapshot,
        ctx: &mut ParseContext,
        source: &PdfObject,
        limits: &PrintRetentionLimits,
    ) -> Result<IccProfileId, PrintInspectionError> {
        let object = source.as_reference();
        if let Some(id) = object.and_then(|id| self.by_object.get(&id)) {
            return Ok(*id);
        }
        let value = resolve(document, ctx, source)?;
        let PdfObject::Stream(stream) = &*value else {
            return Err(PrintInspectionError::Invalid("ICC profile stream"));
        };
        let bytes = document.decode_stream_data_bounded(
            stream,
            ctx,
            limits.max_icc_bytes.saturating_sub(self.bytes),
        )?;
        let sha256 = crate::security::sha256(&bytes);
        let id = if let Some(index) = self
            .profiles
            .iter()
            .position(|profile| profile.sha256 == sha256 && profile.bytes.as_ref() == bytes)
        {
            IccProfileId(index)
        } else {
            if self.profiles.len() >= limits.max_icc_profiles {
                return Err(PrintInspectionError::Limit("embedded ICC profiles"));
            }
            self.bytes += bytes.len();
            let id = IccProfileId(self.profiles.len());
            self.profiles.push(EmbeddedIccProfile {
                sha256,
                bytes: bytes.into(),
            });
            id
        };
        if let Some(object) = object {
            self.by_object.insert(object, id);
        }
        Ok(id)
    }
}

impl DocumentPrintMetadata {
    /// Return declarations in PDF array order.
    pub fn output_intents(&self) -> &[OutputIntent] {
        &self.intents
    }

    /// Resolve an embedded profile in this report.
    pub fn profile(&self, id: IccProfileId) -> Option<&EmbeddedIccProfile> {
        self.profiles.get(id.0)
    }

    /// Return the distinct embedded profiles in this report.
    pub fn profiles(&self) -> &[EmbeddedIccProfile] {
        &self.profiles
    }
}

/// Read the Catalog's `/OutputIntents` in PDF order. Embedded profile data is
/// decoded with the inspection budget and shared between identical profiles.
pub fn inspect_document_print(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    limits: &PrintRetentionLimits,
) -> Result<DocumentPrintMetadata, PrintInspectionError> {
    use PrintInspectionError::{Invalid, Limit};

    let catalog_id = document.structure().trailer.root;
    let catalog = document.objects().resolve(document, catalog_id, ctx)?;
    let mut result = DocumentPrintMetadata {
        catalog: catalog_id,
        intents: Vec::new(),
        profiles: Vec::new(),
    };
    let Some(value) = catalog
        .as_dict()
        .and_then(|dict| entry(document, dict, b"OutputIntents"))
    else {
        return Ok(result);
    };
    let entries = resolve(document, ctx, value)?;
    let PdfObject::Array(entries) = &*entries else {
        return Err(Invalid("OutputIntents"));
    };
    if entries.len() > limits.max_output_intents {
        return Err(Limit("output intents"));
    }

    let mut profiles = ProfileTable::default();
    let mut text_bytes = 0usize;
    for value in entries.iter() {
        let object = value.as_reference();
        let value = resolve(document, ctx, value)?;
        let PdfObject::Dictionary(dict) = &*value else {
            return Err(Invalid("OutputIntent"));
        };
        let mut read_text = |key| {
            let Some(value) = entry(document, dict, key) else {
                return Ok(None);
            };
            let value = resolve(document, ctx, value)?;
            let PdfObject::String(value) = &*value else {
                return Err(Invalid("OutputIntent text"));
            };
            text_bytes = text_bytes
                .checked_add(value.as_bytes().len())
                .ok_or(Limit("output intent text bytes"))?;
            if text_bytes > limits.max_text_bytes {
                return Err(Limit("output intent text bytes"));
            }
            Ok(Some(decode_text_string_lossy(value.as_bytes())))
        };
        let mut intent = OutputIntent {
            object,
            subtype: None,
            output_condition: read_text(b"OutputCondition")?,
            output_condition_identifier: read_text(b"OutputConditionIdentifier")?,
            registry_name: read_text(b"RegistryName")?,
            info: read_text(b"Info")?,
            profile: None,
            profile_object: None,
        };
        if let Some(value) = entry(document, dict, b"S") {
            let name = resolve(document, ctx, value)?
                .as_name()
                .ok_or(Invalid("OutputIntent/S"))?;
            intent.subtype = Some(document.names().resolve(name));
        }
        if let Some(value) = entry(document, dict, b"DestOutputProfile") {
            intent.profile_object = value.as_reference();
            intent.profile = Some(profiles.retain(document, ctx, value, limits)?);
        }
        result.intents.push(intent);
    }
    result.profiles = profiles.profiles;
    Ok(result)
}

/// The original definition in a resource dictionary or a transparency group.
/// The family name is resolved to PDF bytes and the declaration, including its
/// alternate and function objects, is preserved for colour-aware callers.
#[derive(Debug, Clone)]
pub struct ColorSpaceDeclaration {
    /// PDF family name as decoded bytes.
    pub family: Arc<[u8]>,
    /// Source indirect object, when available.
    pub object: Option<ObjectId>,
    /// Resolved top-level declaration with its original operands.
    pub definition: Arc<PdfObject>,
    resources: Option<Arc<Dictionary>>,
}

impl ColorSpaceDeclaration {
    /// Resolve the authored base or alternate in this declaration's resource
    /// scope. Use this for Indexed, Pattern, spot and ICC alternate spaces.
    pub fn alternate(
        &self,
        document: &DocumentSnapshot,
        ctx: &mut ParseContext,
    ) -> Result<Option<Self>, PrintInspectionError> {
        let PdfObject::Array(items) = self.definition.as_ref() else {
            return Ok(None);
        };
        let child = match self.family.as_ref() {
            b"Indexed" | b"Pattern" => items.get(1).cloned(),
            b"Separation" | b"DeviceN" => items.get(2).cloned(),
            b"ICCBased" => {
                let source = self
                    .icc_source()
                    .ok_or(PrintInspectionError::Invalid("ICCBased"))?;
                let stream = resolve(document, ctx, source)?;
                stream
                    .as_dict()
                    .and_then(|dict| entry(document, dict, b"Alternate"))
                    .cloned()
            }
            _ => None,
        };
        child
            .as_ref()
            .map(|value| read_space(document, ctx, value, self.resources.as_ref(), 8))
            .transpose()
    }

    /// Return spot colourants as decoded PDF names, in component order.
    pub fn spot_colorants(
        &self,
        document: &DocumentSnapshot,
        ctx: &mut ParseContext,
    ) -> Result<Option<Vec<Arc<[u8]>>>, PrintInspectionError> {
        let PdfObject::Array(items) = self.definition.as_ref() else {
            return Ok(None);
        };
        let invalid = PrintInspectionError::Invalid("spot colourants");
        let colors = match self.family.as_ref() {
            b"Separation" => vec![items.get(1).and_then(PdfObject::as_name).ok_or(invalid)?],
            b"DeviceN" => {
                let value = resolve(document, ctx, items.get(1).ok_or(invalid.clone())?)?;
                let PdfObject::Array(names) = &*value else {
                    return Err(invalid);
                };
                if names.is_empty() {
                    return Err(invalid);
                }
                if names.len() > 32 {
                    return Err(PrintInspectionError::Limit("DeviceN colourants"));
                }
                names
                    .iter()
                    .map(|item| item.as_name().ok_or(invalid.clone()))
                    .collect::<Result<_, _>>()?
            }
            _ => return Ok(None),
        };
        Ok(Some(
            colors
                .into_iter()
                .map(|id| document.names().resolve(id))
                .collect(),
        ))
    }

    /// Original stream object for an ICCBased declaration.
    pub fn icc_object(&self) -> Option<ObjectId> {
        self.icc_source().and_then(PdfObject::as_reference)
    }

    /// Read an Indexed palette with an explicit caller byte budget.
    pub fn indexed_lookup(
        &self,
        document: &DocumentSnapshot,
        ctx: &mut ParseContext,
        max_bytes: usize,
    ) -> Result<Option<(u8, Vec<u8>)>, PrintInspectionError> {
        if self.family.as_ref() != b"Indexed" {
            return Ok(None);
        }
        let invalid = PrintInspectionError::Invalid("Indexed lookup");
        let PdfObject::Array(items) = self.definition.as_ref() else {
            return Err(invalid);
        };
        let max = resolve(document, ctx, items.get(2).ok_or(invalid.clone())?)?
            .as_number()
            .filter(|n| (0.0..=255.0).contains(n) && n.fract() == 0.0)
            .ok_or(invalid.clone())? as u8;
        let lookup = resolve(document, ctx, items.get(3).ok_or(invalid.clone())?)?;
        let table = match lookup.as_ref() {
            PdfObject::String(string) if string.as_bytes().len() <= max_bytes => {
                string.as_bytes().to_vec()
            }
            PdfObject::String(_) => {
                return Err(PrintInspectionError::Limit("Indexed lookup bytes"));
            }
            PdfObject::Stream(stream) => {
                document.decode_stream_data_bounded(stream, ctx, max_bytes)?
            }
            _ => return Err(invalid),
        };
        Ok(Some((max, table)))
    }

    /// Build the authored tint function with Exprim's PDF function evaluator.
    /// Unreadable functions and non-spot spaces return `None`.
    pub fn tint_function(
        &self,
        document: &DocumentSnapshot,
        ctx: &mut ParseContext,
    ) -> Option<crate::function::Function> {
        if !matches!(self.family.as_ref(), b"Separation" | b"DeviceN") {
            return None;
        }
        let PdfObject::Array(items) = self.definition.as_ref() else {
            return None;
        };
        crate::content::read_print_function(document, ctx, items.get(3)?)
    }

    fn icc_source(&self) -> Option<&PdfObject> {
        match (self.family.as_ref(), self.definition.as_ref()) {
            (b"ICCBased", PdfObject::Array(items)) => items.get(1),
            _ => None,
        }
    }
}

/// Print declarations associated with a page and its resources.
#[derive(Debug, Clone)]
pub struct PagePrintMetadata {
    /// Zero-based page index.
    pub page: PageIndex,
    /// Source indirect object, when available.
    pub object: Option<ObjectId>,
    /// Scale from default PDF user units to points, initially 1.0.
    pub user_unit: f64,
    /// Declared default substitution for DeviceGray.
    pub default_gray: Option<ColorSpaceDeclaration>,
    /// Declared default substitution for DeviceRGB.
    pub default_rgb: Option<ColorSpaceDeclaration>,
    /// Declared default substitution for DeviceCMYK.
    pub default_cmyk: Option<ColorSpaceDeclaration>,
    /// Page transparency group, when declared.
    pub group: Option<TransparencyGroup>,
}

/// Colour and compositing declarations of a PDF transparency group.
#[derive(Debug, Clone)]
pub struct TransparencyGroup {
    /// Source indirect object, when available.
    pub object: Option<ObjectId>,
    /// Declared group blending colour space.
    pub color_space: Option<ColorSpaceDeclaration>,
    /// Whether the group is isolated from its backdrop.
    pub isolated: bool,
    /// Whether group members knock out earlier members.
    pub knockout: bool,
}

/// Read page geometry scale, page-group colour and the inherited page resource
/// defaults. Recovered pages without a dictionary use the initial scale.
pub fn inspect_page_print_metadata(
    document: &DocumentSnapshot,
    page: PageIndex,
    ctx: &mut ParseContext,
) -> Result<PagePrintMetadata, PrintInspectionError> {
    let page_ref = document.page(page)?;
    let page_dict = page_ref
        .object
        .map(|id| document.objects().resolve(document, id, ctx))
        .transpose()?;
    let dict = page_dict.as_deref().and_then(PdfObject::as_dict);
    let user_unit = match dict.and_then(|d| entry(document, d, b"UserUnit")) {
        Some(value) => resolve(document, ctx, value)?
            .as_number()
            .filter(|unit| unit.is_finite() && *unit > 0.0)
            .ok_or(PrintInspectionError::Invalid("UserUnit"))?,
        None => 1.0,
    };
    let resources = page_ref
        .resources
        .as_ref()
        .map(|v| resolve(document, ctx, v))
        .transpose()?;
    let spaces = color_resources(document, ctx, resources.as_deref())?;

    let group = match dict.and_then(|d| entry(document, d, b"Group")) {
        Some(value) => read_group(document, ctx, value, spaces.as_ref())?,
        None => None,
    };
    let mut default = |key| {
        spaces
            .as_deref()
            .and_then(|d| entry(document, d, key))
            .map(|v| read_space(document, ctx, v, spaces.as_ref(), 8))
            .transpose()
    };
    Ok(PagePrintMetadata {
        page,
        object: page_ref.object,
        user_unit,
        default_gray: default(b"DefaultGray")?,
        default_rgb: default(b"DefaultRGB")?,
        default_cmyk: default(b"DefaultCMYK")?,
        group,
    })
}

pub(crate) fn entry<'a>(
    document: &DocumentSnapshot,
    dict: &'a Dictionary,
    key: &[u8],
) -> Option<&'a PdfObject> {
    document.names().lookup(key).and_then(|key| dict.get(key))
}

pub(crate) fn resolve(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    value: &PdfObject,
) -> Result<Arc<PdfObject>, DocumentError> {
    match value.as_reference() {
        Some(id) => document.objects().resolve(document, id, ctx),
        None => Ok(Arc::new(value.clone())),
    }
}

fn color_resources(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    resources: Option<&PdfObject>,
) -> Result<Option<Arc<Dictionary>>, PrintInspectionError> {
    let value = resources
        .and_then(PdfObject::as_dict)
        .and_then(|dict| entry(document, dict, b"ColorSpace"))
        .map(|value| resolve(document, ctx, value))
        .transpose()?;
    match value.as_deref() {
        Some(PdfObject::Dictionary(dict)) => Ok(Some(dict.clone())),
        None | Some(PdfObject::Null) => Ok(None),
        _ => Err(PrintInspectionError::Invalid("Resources/ColorSpace")),
    }
}

pub(crate) fn read_space(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    value: &PdfObject,
    resources: Option<&Arc<Dictionary>>,
    max_depth: u32,
) -> Result<ColorSpaceDeclaration, PrintInspectionError> {
    let mut object = value.as_reference();
    let mut definition = resolve(document, ctx, value)?;
    let mut remaining = max_depth;
    loop {
        let name = match &*definition {
            PdfObject::Name(name) => {
                let seen = document.names().resolve(*name);
                if !matches!(
                    seen.as_ref(),
                    b"DeviceGray"
                        | b"G"
                        | b"DeviceRGB"
                        | b"RGB"
                        | b"DeviceCMYK"
                        | b"CMYK"
                        | b"Pattern"
                ) && let Some(value) = resources.and_then(|dict| dict.get(*name))
                {
                    remaining = remaining
                        .checked_sub(1)
                        .ok_or(PrintInspectionError::Limit("colour space aliases"))?;
                    object = value.as_reference().or(object);
                    definition = resolve(document, ctx, value)?;
                    continue;
                }
                *name
            }
            PdfObject::Array(items) => items
                .first()
                .and_then(PdfObject::as_name)
                .ok_or(PrintInspectionError::Invalid("ColorSpace"))?,
            _ => return Err(PrintInspectionError::Invalid("ColorSpace")),
        };
        let family = document.names().resolve(name);
        let family = match family.as_ref() {
            b"G" => Arc::from(b"DeviceGray".as_slice()),
            b"RGB" => Arc::from(b"DeviceRGB".as_slice()),
            b"CMYK" => Arc::from(b"DeviceCMYK".as_slice()),
            b"I" if matches!(&*definition, PdfObject::Array(_)) => Arc::from(b"Indexed".as_slice()),
            _ => family,
        };
        return Ok(ColorSpaceDeclaration {
            family,
            object,
            definition,
            resources: resources.cloned(),
        });
    }
}

pub(crate) fn read_group(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    value: &PdfObject,
    resources: Option<&Arc<Dictionary>>,
) -> Result<Option<TransparencyGroup>, PrintInspectionError> {
    let object = value.as_reference();
    let value = resolve(document, ctx, value)?;
    let dict = value
        .as_dict()
        .ok_or(PrintInspectionError::Invalid("Group"))?;
    let Some(subtype) = entry(document, dict, b"S") else {
        return Ok(None);
    };
    let subtype = resolve(document, ctx, subtype)?.as_name();
    if !subtype.is_some_and(|name| document.names().resolve(name).as_ref() == b"Transparency") {
        return Ok(None);
    }
    let color_space = entry(document, dict, b"CS")
        .map(|v| read_space(document, ctx, v, resources, 8))
        .transpose()?;
    let mut flag = |key| match entry(document, dict, key) {
        Some(value) => match &*resolve(document, ctx, value)? {
            PdfObject::Boolean(flag) => Ok(*flag),
            _ => Err(PrintInspectionError::Invalid("Group flag")),
        },
        None => Ok(false),
    };
    Ok(Some(TransparencyGroup {
        object,
        color_space,
        isolated: flag(b"I")?,
        knockout: flag(b"K")?,
    }))
}

/// The print state in effect at a draw. Unknown intent names are preserved.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PrintGraphicsState {
    /// Current stroking overprint flag.
    pub stroke_overprint: bool,
    /// Current nonstroking overprint flag.
    pub fill_overprint: bool,
    /// Current PDF overprint mode, 0 or 1.
    pub overprint_mode: u8,
    /// Intent selected by the content graphics state.
    pub rendering_intent: PdfRenderingIntent,
    /// Index of an enclosing Form or soft-mask group, if present.
    pub group: Option<PrintGroupId>,
    /// Indirect ExtGState most recently used to set overprint or mode.
    pub overprint_source: Option<ObjectId>,
    /// Indirect ExtGState that set the intent, when it came from `gs`.
    pub intent_source: Option<ObjectId>,
}

impl Default for PrintGraphicsState {
    fn default() -> Self {
        Self {
            stroke_overprint: false,
            fill_overprint: false,
            overprint_mode: 0,
            rendering_intent: PdfRenderingIntent::RelativeColorimetric,
            group: None,
            overprint_source: None,
            intent_source: None,
        }
    }
}

/// Named rendering intent from the PDF graphics state or a resource.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PdfRenderingIntent {
    /// Media-relative colorimetric conversion.
    RelativeColorimetric,
    /// ICC-absolute colorimetric conversion.
    AbsoluteColorimetric,
    /// Perceptual gamut mapping.
    Perceptual,
    /// Saturation-prioritizing gamut mapping.
    Saturation,
    /// Unrecognized name retained as authored.
    Other(Arc<[u8]>),
}

impl From<Arc<[u8]>> for PdfRenderingIntent {
    fn from(name: Arc<[u8]>) -> Self {
        match name.as_ref() {
            b"RelativeColorimetric" => Self::RelativeColorimetric,
            b"AbsoluteColorimetric" => Self::AbsoluteColorimetric,
            b"Perceptual" => Self::Perceptual,
            b"Saturation" => Self::Saturation,
            _ => Self::Other(name),
        }
    }
}

/// Identifier of an interned colour space in a retained page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorSpaceId(u32);

/// Identifier of an interned paint in a retained page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PaintId(u32);

/// Identifier of an interned graphics state in a retained page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrintStateId(u16);

/// Index of a transparency group in a retained page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrintGroupId(usize);

/// Identifier of an image placement in a retained page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImagePrintId(std::num::NonZeroU32);

/// Identifier of an authored standalone shading in this retained page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShadingPrintId(std::num::NonZeroU32);

/// A standalone shading with its original PDF function definition.
#[derive(Debug, Clone)]
pub struct PrintShading {
    /// Authored colour-space handle.
    pub color_space: Option<ColorSpaceId>,
    /// Source shading dictionary or stream, retaining functions and operands.
    pub definition: Arc<PdfObject>,
}

/// Sample authored components from a function-based, axial or radial shading.
/// Returns `None` for mesh shadings, whose components reside in the mesh data.
/// The grid includes endpoints, with at most 16 evaluations along each axis.
pub fn sample_shading_colors(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    definition: &PdfObject,
    points_per_axis: u8,
) -> Result<Option<Vec<Vec<f32>>>, PrintInspectionError> {
    let invalid = PrintInspectionError::Invalid("Shading function");
    let dict = definition.as_dict().ok_or(invalid.clone())?;
    let Some(kind) = entry(document, dict, b"ShadingType") else {
        return Err(invalid);
    };
    let dims = match resolve(document, ctx, kind)?.as_int() {
        Some(1) => 2,
        Some(2 | 3) => 1,
        _ => return Ok(None),
    };
    let side = usize::from(points_per_axis.clamp(2, 16));
    let mut domain = [0.0, 1.0, 0.0, 1.0];
    if let Some(value) = entry(document, dict, b"Domain") {
        let value = resolve(document, ctx, value)?;
        let PdfObject::Array(values) = value.as_ref() else {
            return Err(invalid);
        };
        if values.len() != dims * 2 {
            return Err(invalid);
        }
        for (out, value) in domain.iter_mut().zip(values.iter()) {
            *out = resolve(document, ctx, value)?
                .as_number()
                .map(|value| value as f32)
                .filter(|value| value.is_finite())
                .ok_or(invalid.clone())?;
        }
    }
    let functions = resolve(
        document,
        ctx,
        entry(document, dict, b"Function").ok_or(invalid.clone())?,
    )?;
    let sources = match functions.as_ref() {
        PdfObject::Array(items) if (1..=32).contains(&items.len()) => items.as_ref(),
        PdfObject::Array(_) => return Err(invalid),
        source => std::slice::from_ref(source),
    };
    let functions = sources
        .iter()
        .map(|source| {
            crate::content::read_print_function(document, ctx, source).ok_or(invalid.clone())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let interpolate = |axis: usize, index: usize| {
        let fraction = index as f32 / (side - 1) as f32;
        // A convex combination avoids overflow when endpoints have opposite signs.
        domain[axis * 2] * (1.0 - fraction) + domain[axis * 2 + 1] * fraction
    };
    let mut colors = Vec::new();
    let rows = if dims == 2 { side } else { 1 };
    for row in 0..rows {
        for column in 0..side {
            let point = [interpolate(0, column), interpolate(1, row)];
            let components = functions
                .iter()
                .flat_map(|function| function.eval_n(&point[..dims]))
                .take(33)
                .collect::<Vec<_>>();
            if components.len() > 32 || components.iter().any(|value| !value.is_finite()) {
                return Err(invalid);
            }
            colors.push(components);
        }
    }
    Ok(Some(colors))
}

/// A device colour retains its PDF source family and any scoped substitution.
#[derive(Debug, Clone)]
pub struct RetainedColorSpace {
    /// Colour space selected by the content.
    pub declared: ColorSpaceDeclaration,
    /// Scoped substitution for an explicitly selected device family.
    pub device_default: Option<ColorSpaceDeclaration>,
}

/// Original numeric operands, in the declared colour space before conversion.
#[derive(Debug, Clone)]
pub struct RetainedPaint {
    /// Colour space in which the original operands are expressed.
    pub space: ColorSpaceId,
    /// Original components retained at 32-bit floating-point precision.
    pub components: Arc<[f32]>,
    /// Name operand of a pattern paint, when present.
    pub pattern: Option<Arc<[u8]>>,
    /// Resolved pattern used by this paint.
    pub pattern_id: Option<PrintPatternId>,
}

impl PartialEq for RetainedPaint {
    fn eq(&self, other: &Self) -> bool {
        self.space == other.space
            && self.pattern == other.pattern
            && self.pattern_id == other.pattern_id
            && self
                .components
                .iter()
                .map(|n| n.to_bits())
                .eq(other.components.iter().map(|n| n.to_bits()))
    }
}

impl Eq for RetainedPaint {}

impl std::hash::Hash for RetainedPaint {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.space.hash(state);
        self.pattern.hash(state);
        self.pattern_id.hash(state);
        self.components.len().hash(state);
        for n in self.components.iter() {
            n.to_bits().hash(state);
        }
    }
}

/// Identifier of a pattern in a retained page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrintPatternId(u32);

/// The original pattern resource and its authored content.
#[derive(Debug)]
pub struct PrintPattern {
    /// Pattern resource name in the active scope.
    pub name: Arc<[u8]>,
    /// Indirect pattern object, if present.
    pub object: Option<ObjectId>,
    /// Pattern coordinates to page default user space.
    pub transform: crate::geom::Matrix,
    /// Pattern family and its retained content.
    pub kind: PrintPatternKind,
}

/// The two PDF pattern families and their retained data.
#[derive(Debug)]
pub enum PrintPatternKind {
    /// A reusable tiling cell.
    Tiling {
        /// Cell bounds in pattern coordinates.
        bounds: [f64; 4],
        /// Horizontal and vertical repetition intervals.
        step: [f64; 2],
        /// Whether the enclosing paint supplies the cell's colour.
        uncolored: bool,
        /// Cell draws in painter order. The page report resolves their handles.
        draws: Vec<PrintDraw>,
    },
    /// A shading drawn in pattern space.
    Shading {
        /// Indirect shading dictionary or stream object, if present.
        object: Option<ObjectId>,
        /// Original colour space, when declared.
        color_space: Option<ColorSpaceId>,
        /// Dictionary or stream with the original functions and parameters.
        definition: Arc<PdfObject>,
        /// Original pattern-local graphics-state declaration.
        graphics_state: Option<PdfObject>,
    },
}

/// Class of a painting operation in the retained page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrintDrawKind {
    /// A filled or stroked path.
    Path,
    /// A visible text show operation.
    Text,
    /// An inline image or image XObject.
    Image,
    /// A shading painted by the shading operator.
    Shading,
}

/// Original colour and placement facts for an image draw.
#[derive(Debug, Clone)]
pub struct ImagePrintMetadata {
    /// Image XObject, or `None` for an inline image.
    pub object: Option<ObjectId>,
    /// Authored colour declaration, absent for stencils and implicit JPX colour.
    pub color_space: Option<ColorSpaceId>,
    /// Width and height in source pixels.
    pub pixels: [u32; 2],
    /// Source precision before image conversion.
    pub bits_per_component: u8,
    /// Whether the draw uses the current fill as a stencil.
    pub is_mask: bool,
    /// Request to interpolate the placed image.
    pub interpolate: bool,
    /// PDF `/SMaskInData` value for codec images.
    pub smask_in_data: u8,
    /// Declared component remapping, if present.
    pub decode: Option<Vec<[f32; 2]>>,
    /// Original packed samples after general PDF filters and before display
    /// conversion. Codec images use `encoded_samples` instead.
    pub original_samples: Option<Arc<[u8]>>,
    /// Original JPEG or JPEG 2000 data after any general stream filters.
    /// This shares the interpreter's bytes and counts against the sample budget.
    pub encoded_samples: Option<PrintImageEncoding>,
    /// Local intent override, if supplied by the image dictionary.
    pub intent: Option<PdfRenderingIntent>,
    /// Placement of the image's unit square in page user units.
    pub transform: crate::geom::Matrix,
}

/// Source codec payload that can be decoded without display-space conversion.
#[derive(Debug, Clone)]
pub struct PrintImageEncoding {
    /// Codec of the source image.
    pub kind: crate::page_ir::ImageCodecKind,
    /// Source bytes without any general PDF stream filters.
    pub data: crate::page_ir::SharedBytes,
}

impl ImagePrintMetadata {
    /// Effective source pixels per inch along the placed image's two axes.
    pub fn effective_ppi(&self, user_unit: f64) -> Option<[f64; 2]> {
        let [width, height] = self.pixels.map(f64::from);
        let transform = self.transform;
        let x = width * 72.0 / (transform.a.hypot(transform.b) * user_unit);
        let y = height * 72.0 / (transform.c.hypot(transform.d) * user_unit);
        (x.is_finite() && x > 0.0 && y.is_finite() && y > 0.0).then_some([x, y])
    }
}

/// Compact operation reference for one retained print draw.
///
/// The high bit selects the owning tiling cell's local operation array; the
/// remaining bits are an index into that array. Without the bit the index
/// addresses the top-level semantic page's operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PrintOperationRef(u32);

impl PrintOperationRef {
    /// Set when the index addresses a tiling cell's local operation array.
    const PATTERN_SCOPE_BIT: u32 = 1 << 31;
    const INDEX_MASK: u32 = !Self::PATTERN_SCOPE_BIT;

    pub(crate) fn new(pattern_scope: bool, index: usize) -> Result<Self, PrintInspectionError> {
        let index = u32::try_from(index)
            .map_err(|_| PrintInspectionError::Limit("operation references"))?;
        if index > Self::INDEX_MASK {
            return Err(PrintInspectionError::Limit("operation references"));
        }
        Ok(Self(if pattern_scope {
            index | Self::PATTERN_SCOPE_BIT
        } else {
            index
        }))
    }

    /// Index into the top-level semantic page's operation array.
    pub fn page_index(self) -> Option<usize> {
        (self.0 & Self::PATTERN_SCOPE_BIT == 0).then_some((self.0 & Self::INDEX_MASK) as usize)
    }

    /// Index into the owning tiling cell's local operation array.
    pub fn pattern_index(self) -> Option<usize> {
        (self.0 & Self::PATTERN_SCOPE_BIT != 0).then_some((self.0 & Self::INDEX_MASK) as usize)
    }
}

/// Retained print facts for one draw in painter order.
#[derive(Debug, Clone)]
pub struct PrintDraw {
    /// Category of the draw operation.
    pub kind: PrintDrawKind,
    /// Source stream object when indirect. Direct content uses the page object
    /// as a fallback when one is available.
    pub stream_object: Option<ObjectId>,
    /// Kind of the innermost content container.
    pub origin: crate::page_ir::PaintOrigin,
    /// Graphics state active at this draw.
    pub state: PrintStateId,
    /// Nonstroking paint used by this draw.
    pub fill: Option<PaintId>,
    /// Stroking paint used by this draw.
    pub stroke: Option<PaintId>,
    /// Authored geometric extent in page user units before clipping or stroke
    /// expansion. Text uses its advance-derived extent, and shadings require
    /// a declared box.
    pub bounds: Option<crate::geom::Rect>,
    /// Effective point size in page user units at a text draw.
    pub font_size: Option<f32>,
    /// Whether the font object supplies an authored font program.
    pub font_embedded: Option<bool>,
    /// Stroke width in page user units, using the largest CTM stretch.
    pub stroke_width: Option<f32>,
    /// Image information for image draws.
    pub image: Option<ImagePrintId>,
    /// Indirect image, shading or font resource when known.
    pub resource_object: Option<ObjectId>,
    /// Original definition of a standalone shading, where available.
    pub shading: Option<ShadingPrintId>,
    operation: PrintOperationRef,
}

impl PrintDraw {
    /// Semantic operation associated with this draw.
    pub fn operation(&self) -> PrintOperationRef {
        self.operation
    }
}

/// Page print metadata, draws and their shared tables.
#[derive(Debug)]
pub struct RetainedPagePrint {
    /// Print metadata from the page and its resources.
    pub metadata: PagePrintMetadata,
    draws: Vec<PrintDraw>,
    states: Vec<PrintGraphicsState>,
    paints: Vec<RetainedPaint>,
    spaces: Vec<RetainedColorSpace>,
    groups: Vec<TransparencyGroup>,
    images: Vec<ImagePrintMetadata>,
    shadings: Vec<PrintShading>,
    patterns: Vec<PrintPattern>,
    profiles: ProfileTable,
    sample_bytes: usize,
}

impl RetainedPagePrint {
    /// Draw operations in painter order.
    pub fn draws(&self) -> &[PrintDraw] {
        &self.draws
    }

    /// Resolve a graphics-state handle from this report.
    pub fn state(&self, id: PrintStateId) -> Option<&PrintGraphicsState> {
        self.states.get(id.0 as usize)
    }

    /// Resolve a paint handle from this report.
    pub fn paint(&self, id: PaintId) -> Option<&RetainedPaint> {
        self.paints.get(id.0 as usize)
    }

    /// Resolve a colour-space handle from this report.
    pub fn color_space(&self, id: ColorSpaceId) -> Option<&RetainedColorSpace> {
        self.spaces.get(id.0 as usize)
    }

    /// Resolve an enclosing group in this report.
    pub fn group(&self, id: PrintGroupId) -> Option<&TransparencyGroup> {
        self.groups.get(id.0)
    }

    /// Resolve an image placement in this report.
    pub fn image(&self, id: ImagePrintId) -> Option<&ImagePrintMetadata> {
        self.images.get(id.0.get() as usize - 1)
    }

    /// Resolve an authored standalone shading.
    pub fn shading(&self, id: ShadingPrintId) -> Option<&PrintShading> {
        self.shadings.get(id.0.get() as usize - 1)
    }

    /// Resolve a pattern used by a paint.
    pub fn pattern(&self, id: PrintPatternId) -> Option<&PrintPattern> {
        self.patterns.get(id.0 as usize)
    }

    /// Resolve the decoded profile for a retained ICC stream object.
    pub fn icc_profile(&self, object: ObjectId) -> Option<&EmbeddedIccProfile> {
        self.profiles
            .by_object
            .get(&object)
            .and_then(|id| self.profiles.profiles.get(id.0))
    }

    /// Profile streams retained from page and nested colour declarations.
    pub fn icc_profiles(&self) -> impl Iterator<Item = (ObjectId, &EmbeddedIccProfile)> + '_ {
        self.profiles.by_object.iter().filter_map(|(&object, id)| {
            self.profiles
                .profiles
                .get(id.0)
                .map(|profile| (object, profile))
        })
    }

    /// Logical payload bytes in the draw and shared tables, components and
    /// embedded profiles. This excludes spare capacity, shared PDF objects,
    /// names, and interpreter working memory.
    pub fn retained_table_bytes(&self) -> usize {
        std::mem::size_of_val(self.draws.as_slice())
            + std::mem::size_of_val(self.states.as_slice())
            + std::mem::size_of_val(self.paints.as_slice())
            + std::mem::size_of_val(self.spaces.as_slice())
            + std::mem::size_of_val(self.groups.as_slice())
            + std::mem::size_of_val(self.images.as_slice())
            + std::mem::size_of_val(self.shadings.as_slice())
            + std::mem::size_of_val(self.patterns.as_slice())
            + self
                .patterns
                .iter()
                .filter_map(|pattern| match &pattern.kind {
                    PrintPatternKind::Tiling { draws, .. } => {
                        Some(std::mem::size_of_val(draws.as_slice()))
                    }
                    PrintPatternKind::Shading { .. } => None,
                })
                .sum::<usize>()
            + std::mem::size_of_val(self.profiles.profiles.as_slice())
            + self
                .paints
                .iter()
                .map(|p| std::mem::size_of_val(p.components.as_ref()))
                .sum::<usize>()
            + self
                .images
                .iter()
                .filter_map(|image| image.decode.as_deref())
                .map(std::mem::size_of_val)
                .sum::<usize>()
            + self.profiles.bytes
            + self.sample_bytes
    }
}

/// Paired semantic page and retained print report from one inspection pass.
#[derive(Debug)]
pub struct PrintPageCapture {
    /// Display semantic page produced by the same interpretation pass.
    pub semantic: crate::content::SemanticPage,
    /// Retained print facts for the page.
    pub retained: RetainedPagePrint,
}

/// Capture both the display semantic page and retained print report for one
/// PDF page. The display compilation path is unchanged; this is the print
/// sidecar paired with the semantic page from the same pass.
pub fn capture_page_print(
    document: &DocumentSnapshot,
    page: PageIndex,
    ctx: &mut ParseContext,
    limits: &PrintRetentionLimits,
) -> Result<PrintPageCapture, PrintInspectionError> {
    let metadata = inspect_page_print_metadata(document, page, ctx)?;
    let (semantic, recorder) = crate::content::PageCompiler::new().compile_print_sidecar(
        document,
        page,
        ctx,
        limits.clone(),
    )?;
    let retained = recorder.finish(document, ctx, metadata)?;
    Ok(PrintPageCapture { semantic, retained })
}

/// Inspect the drawn content of one PDF page using the same interpreter as
/// display compilation. All retained data is owned by the returned sidecar.
pub fn inspect_page_print(
    document: &DocumentSnapshot,
    page: PageIndex,
    ctx: &mut ParseContext,
    limits: &PrintRetentionLimits,
) -> Result<RetainedPagePrint, PrintInspectionError> {
    capture_page_print(document, page, ctx, limits).map(|capture| capture.retained)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PrintFrame {
    pub state: PrintGraphicsState,
    /// Nonstroking paint used by this draw.
    pub fill: Option<PaintId>,
    /// Stroking paint used by this draw.
    pub stroke: Option<PaintId>,
}

#[derive(Default)]
pub(crate) struct DrawGeometry {
    pub bounds: Option<crate::geom::Rect>,
    pub font_size: Option<f32>,
    pub font_embedded: Option<bool>,
    pub stroke_width: Option<f32>,
}

#[derive(Default)]
pub(crate) struct DrawResource {
    pub image: Option<ImagePrintMetadata>,
    /// Source indirect object, when available.
    pub object: Option<ObjectId>,
    pub shading: Option<PrintShading>,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) enum SpaceKey {
    Named(crate::object::NameId),
    Image(ObjectId),
    Shading(ObjectId),
}

pub(crate) struct PrintCellFrame {
    graphics: PrintFrame,
    stack: Vec<PrintFrame>,
    draw_start: usize,
}

/// Exists only on the print inspection path. Paint and state tables are interned
/// as draws are interpreted, and provenance comes from the existing trace.
pub(crate) struct PrintRecorder {
    pub frame: PrintFrame,
    pub stack: Vec<PrintFrame>,
    pub error: Option<PrintInspectionError>,
    limits: PrintRetentionLimits,
    states: Vec<PrintGraphicsState>,
    state_ids: HashMap<PrintGraphicsState, PrintStateId>,
    paints: Vec<RetainedPaint>,
    paint_ids: HashMap<RetainedPaint, PaintId>,
    spaces: Vec<RetainedColorSpace>,
    space_ids: HashMap<(usize, SpaceKey), ColorSpaceId>,
    scopes: HashMap<usize, Arc<PdfObject>>,
    groups: Vec<TransparencyGroup>,
    group_ids: HashMap<(usize, ObjectId), PrintGroupId>,
    draws: Vec<PrintDraw>,
    draw_count: usize,
    images: Vec<ImagePrintMetadata>,
    shadings: Vec<PrintShading>,
    sample_bytes: usize,
    samples_by_object: HashMap<ObjectId, PrintImageSampleData>,
    patterns: Vec<PrintPattern>,
    pattern_ids: HashMap<(usize, crate::object::NameId), PrintPatternId>,
}

#[derive(Clone)]
struct PrintImageSampleData {
    packed: Option<Arc<[u8]>>,
    encoded: Option<PrintImageEncoding>,
}

impl PrintRecorder {
    pub fn new(limits: PrintRetentionLimits) -> Self {
        Self {
            frame: PrintFrame::default(),
            stack: Vec::new(),
            error: None,
            limits,
            states: Vec::new(),
            state_ids: HashMap::new(),
            paints: Vec::new(),
            paint_ids: HashMap::new(),
            spaces: Vec::new(),
            space_ids: HashMap::new(),
            scopes: HashMap::new(),
            groups: Vec::new(),
            group_ids: HashMap::new(),
            draws: Vec::new(),
            draw_count: 0,
            images: Vec::new(),
            shadings: Vec::new(),
            sample_bytes: 0,
            samples_by_object: HashMap::new(),
            patterns: Vec::new(),
            pattern_ids: HashMap::new(),
        }
    }

    pub fn enter_cell(&mut self) -> PrintCellFrame {
        PrintCellFrame {
            graphics: std::mem::take(&mut self.frame),
            stack: std::mem::take(&mut self.stack),
            draw_start: self.draws.len(),
        }
    }

    pub fn leave_cell(&mut self, frame: PrintCellFrame) -> Vec<PrintDraw> {
        self.frame = frame.graphics;
        self.stack = frame.stack;
        self.draws.split_off(frame.draw_start)
    }

    pub fn pattern_id(
        &self,
        scope: Option<&Arc<PdfObject>>,
        name: crate::object::NameId,
    ) -> Option<PrintPatternId> {
        let key = scope.map_or(0, |resources| Arc::as_ptr(resources) as usize);
        self.pattern_ids.get(&(key, name)).copied()
    }

    fn retain_image_samples(&mut self, image: &mut ImagePrintMetadata) {
        if let Some(existing) = image.object.and_then(|id| self.samples_by_object.get(&id)) {
            image.original_samples.clone_from(&existing.packed);
            image.encoded_samples.clone_from(&existing.encoded);
            return;
        }
        let bytes = image
            .original_samples
            .as_ref()
            .map_or(0, |data| data.len())
            .saturating_add(
                image
                    .encoded_samples
                    .as_ref()
                    .map_or(0, |encoded| encoded.data.len()),
            );
        if let Some(total) = self.sample_bytes.checked_add(bytes)
            && total <= self.limits.max_sample_bytes
        {
            self.sample_bytes = total;
        } else {
            image.original_samples = None;
            image.encoded_samples = None;
        }
        if let Some(object) = image.object {
            self.samples_by_object.insert(
                object,
                PrintImageSampleData {
                    packed: image.original_samples.clone(),
                    encoded: image.encoded_samples.clone(),
                },
            );
        }
    }

    pub fn retain_pattern(
        &mut self,
        scope: Option<Arc<PdfObject>>,
        name: crate::object::NameId,
        pattern: PrintPattern,
    ) -> Result<(), PrintInspectionError> {
        if self.patterns.len() >= self.limits.max_paints {
            return Err(PrintInspectionError::Limit("patterns"));
        }
        let id = PrintPatternId(
            u32::try_from(self.patterns.len())
                .map_err(|_| PrintInspectionError::Limit("patterns"))?,
        );
        let key = scope
            .as_ref()
            .map_or(0, |resources| Arc::as_ptr(resources) as usize);
        if let Some(scope) = scope {
            self.scopes.entry(key).or_insert(scope);
        }
        self.patterns.push(pattern);
        self.pattern_ids.insert((key, name), id);
        Ok(())
    }

    pub fn space(
        &mut self,
        doc: &DocumentSnapshot,
        ctx: &mut ParseContext,
        resources: Option<Arc<PdfObject>>,
        (value, key): (&PdfObject, Option<SpaceKey>),
        max_depth: u32,
    ) -> Result<ColorSpaceId, PrintInspectionError> {
        let scope = resources.as_ref().map_or(0, |r| Arc::as_ptr(r) as usize);
        if let Some(id) = key.and_then(|key| self.space_ids.get(&(scope, key))) {
            return Ok(*id);
        }
        if self.spaces.len() >= self.limits.max_paints {
            return Err(PrintInspectionError::Limit("colour spaces"));
        }
        let spaces = color_resources(doc, ctx, resources.as_deref())?;
        let declared = read_space(doc, ctx, value, spaces.as_ref(), max_depth)?;
        let default_key = match declared.family.as_ref() {
            b"DeviceGray" => Some(b"DefaultGray".as_slice()),
            b"DeviceRGB" => Some(b"DefaultRGB".as_slice()),
            b"DeviceCMYK" => Some(b"DefaultCMYK".as_slice()),
            _ => None,
        };
        let device_default = default_key
            .and_then(|key| spaces.as_deref().and_then(|d| entry(doc, d, key)))
            .map(|value| read_space(doc, ctx, value, spaces.as_ref(), max_depth))
            .transpose()?;

        let id = ColorSpaceId(
            u32::try_from(self.spaces.len())
                .map_err(|_| PrintInspectionError::Limit("colour spaces"))?,
        );
        self.spaces.push(RetainedColorSpace {
            declared,
            device_default,
        });
        if let Some(resources) = resources {
            // Keep the identity live for the duration of the cache.
            self.scopes.entry(scope).or_insert(resources);
        }
        if let Some(key) = key {
            self.space_ids.insert((scope, key), id);
        }
        Ok(id)
    }

    pub fn enter_group(
        &mut self,
        doc: &DocumentSnapshot,
        ctx: &mut ParseContext,
        resources: Option<Arc<PdfObject>>,
        value: &PdfObject,
        form: Option<ObjectId>,
    ) -> Result<(), PrintInspectionError> {
        let scope = resources.as_ref().map_or(0, |r| Arc::as_ptr(r) as usize);
        if let Some(id) = form.and_then(|id| self.group_ids.get(&(scope, id))) {
            self.frame.state.group = Some(*id);
            return Ok(());
        }
        let spaces = color_resources(doc, ctx, resources.as_deref())?;
        if let Some(mut group) = read_group(doc, ctx, value, spaces.as_ref())? {
            if self.groups.len() >= self.limits.max_states {
                return Err(PrintInspectionError::Limit("transparency groups"));
            }
            group.object = group.object.or(form);
            let id = PrintGroupId(self.groups.len());
            self.groups.push(group);
            if let Some(form) = form {
                self.group_ids.insert((scope, form), id);
                if let Some(resources) = resources {
                    self.scopes.entry(scope).or_insert(resources);
                }
            }
            self.frame.state.group = Some(id);
        }
        Ok(())
    }

    pub fn space_for_paint(&self, stroke: bool) -> Option<ColorSpaceId> {
        let id = if stroke {
            self.frame.stroke
        } else {
            self.frame.fill
        }?;
        self.paints.get(id.0 as usize).map(|p| p.space)
    }

    pub fn initial_components(
        &self,
        space: ColorSpaceId,
        doc: &DocumentSnapshot,
        ctx: &mut ParseContext,
    ) -> Result<Vec<f64>, PrintInspectionError> {
        let declared = &self.spaces[space.0 as usize].declared;
        let components = match declared.family.as_ref() {
            b"DeviceGray" | b"Indexed" | b"CalGray" => vec![0.0],
            b"DeviceRGB" | b"CalRGB" | b"Lab" => vec![0.0; 3],
            b"DeviceCMYK" => vec![0.0, 0.0, 0.0, 1.0],
            b"Separation" => vec![1.0],
            b"DeviceN" => {
                let names = declared
                    .spot_colorants(doc, ctx)?
                    .ok_or(PrintInspectionError::Invalid("DeviceN"))?;
                vec![1.0; names.len()]
            }
            b"ICCBased" => {
                let PdfObject::Array(items) = &*declared.definition else {
                    return Err(PrintInspectionError::Invalid("ICCBased"));
                };
                let profile = resolve(
                    doc,
                    ctx,
                    items
                        .get(1)
                        .ok_or(PrintInspectionError::Invalid("ICCBased"))?,
                )?;
                let n = profile
                    .as_dict()
                    .and_then(|dict| entry(doc, dict, b"N"))
                    .and_then(PdfObject::as_int)
                    .filter(|n| (1..=32).contains(n))
                    .ok_or(PrintInspectionError::Invalid("ICCBased/N"))?;
                vec![0.0; n as usize]
            }
            _ => Vec::new(),
        };
        Ok(components)
    }

    pub fn set_paint(
        &mut self,
        stroke: bool,
        space: ColorSpaceId,
        components: &[f64],
        pattern: Option<(Arc<[u8]>, Option<PrintPatternId>)>,
    ) -> Result<(), PrintInspectionError> {
        if components.len() > 32 {
            return Err(PrintInspectionError::Limit("paint colour components"));
        }
        let components = components
            .iter()
            .map(|&n| n as f32)
            .map(|n| if n == 0.0 { 0.0 } else { n })
            .collect::<Arc<[f32]>>();
        if components.iter().any(|value| !value.is_finite()) {
            return Err(PrintInspectionError::Invalid("paint colour components"));
        }
        let (pattern, pattern_id) = pattern.map_or((None, None), |(name, id)| (Some(name), id));
        let paint = RetainedPaint {
            space,
            components,
            pattern,
            pattern_id,
        };
        let id = if let Some(id) = self.paint_ids.get(&paint) {
            *id
        } else {
            if self.paints.len() >= self.limits.max_paints {
                return Err(PrintInspectionError::Limit("paint values"));
            }
            let id = PaintId(
                u32::try_from(self.paints.len())
                    .map_err(|_| PrintInspectionError::Limit("paint values"))?,
            );
            self.paint_ids.insert(paint.clone(), id);
            self.paints.push(paint);
            id
        };
        if stroke {
            self.frame.stroke = Some(id);
        } else {
            self.frame.fill = Some(id);
        }
        Ok(())
    }

    pub fn draw(
        &mut self,
        (kind, fill, stroke): (PrintDrawKind, bool, bool),
        (stream, origin): (Option<ObjectId>, crate::page_ir::PaintOrigin),
        operation: PrintOperationRef,
        source: DrawResource,
        geometry: DrawGeometry,
    ) -> Result<(), PrintInspectionError> {
        if self.draw_count >= self.limits.max_draws {
            return Err(PrintInspectionError::Limit("draw operations"));
        }
        let state = if let Some(id) = self.state_ids.get(&self.frame.state) {
            *id
        } else {
            if self.states.len() >= self.limits.max_states {
                return Err(PrintInspectionError::Limit("graphics states"));
            }
            let id = PrintStateId(
                u16::try_from(self.states.len())
                    .map_err(|_| PrintInspectionError::Limit("graphics states"))?,
            );
            self.state_ids.insert(self.frame.state.clone(), id);
            self.states.push(self.frame.state.clone());
            id
        };
        let image = if let Some(mut metadata) = source.image {
            let index = u32::try_from(self.images.len())
                .ok()
                .and_then(|n| n.checked_add(1))
                .and_then(std::num::NonZeroU32::new)
                .ok_or(PrintInspectionError::Limit("image placements"))?;
            self.retain_image_samples(&mut metadata);
            self.images.push(metadata);
            Some(ImagePrintId(index))
        } else {
            None
        };
        let shading = if let Some(metadata) = source.shading {
            let index = u32::try_from(self.shadings.len())
                .ok()
                .and_then(|n| n.checked_add(1))
                .and_then(std::num::NonZeroU32::new)
                .ok_or(PrintInspectionError::Limit("shading placements"))?;
            self.shadings.push(metadata);
            Some(ShadingPrintId(index))
        } else {
            None
        };
        self.draws.push(PrintDraw {
            kind,
            stream_object: stream,
            origin,
            state,
            fill: if fill { self.frame.fill } else { None },
            stroke: if stroke { self.frame.stroke } else { None },
            bounds: geometry.bounds,
            font_size: geometry.font_size,
            font_embedded: geometry.font_embedded,
            stroke_width: geometry.stroke_width,
            image,
            resource_object: source.object,
            shading,
            operation,
        });
        self.draw_count += 1;
        Ok(())
    }

    pub(crate) fn finish(
        mut self,
        document: &DocumentSnapshot,
        ctx: &mut ParseContext,
        metadata: PagePrintMetadata,
    ) -> Result<RetainedPagePrint, PrintInspectionError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let roots = self
            .spaces
            .iter()
            .flat_map(|space| {
                [&space.declared]
                    .into_iter()
                    .chain(space.device_default.as_ref())
            })
            .chain(
                self.groups
                    .iter()
                    .filter_map(|group| group.color_space.as_ref()),
            )
            .chain(
                metadata
                    .group
                    .iter()
                    .filter_map(|group| group.color_space.as_ref()),
            )
            .chain(
                [
                    metadata.default_gray.as_ref(),
                    metadata.default_rgb.as_ref(),
                    metadata.default_cmyk.as_ref(),
                ]
                .into_iter()
                .flatten(),
            );
        let mut profiles = ProfileTable::default();
        for root in roots {
            let mut declaration = Some(root.clone());
            for _ in 0..8 {
                let Some(space) = declaration.take() else {
                    break;
                };
                if let Some(profile) = space.icc_source() {
                    profiles.retain(document, ctx, profile, &self.limits)?;
                }
                if matches!(space.family.as_ref(), b"Separation" | b"DeviceN") {
                    space.spot_colorants(document, ctx)?;
                }
                declaration = space.alternate(document, ctx)?;
            }
            if declaration.is_some() {
                return Err(PrintInspectionError::Limit("alternate colour space depth"));
            }
        }
        for draw in &mut self.draws {
            draw.stream_object = draw.stream_object.or(metadata.object);
        }
        Ok(RetainedPagePrint {
            metadata,
            draws: self.draws,
            states: self.states,
            paints: self.paints,
            spaces: self.spaces,
            groups: self.groups,
            images: self.images,
            shadings: self.shadings,
            patterns: self.patterns,
            profiles,
            sample_bytes: self.sample_bytes,
        })
    }
}
