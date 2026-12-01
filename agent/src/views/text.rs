use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct TextProvenance {
    /// `native` or `ocr`.
    pub source: &'static str,
    /// `native-text`, `scanned-image`, `hybrid`, `render-required`, or
    /// `blank` (the page draws nothing).
    pub page_content_kind: &'static str,
    pub native_text_trustworthy: bool,
    pub native_char_count: usize,
    /// Images drawn on the page.
    pub image_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_engine: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_language: Option<String>,
    /// How OCR found the scan's text to sit, when it was not upright and level.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_frame: Option<OcrFrameView>,
}

/// The orientation of a scan's text as OCR found it.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct OcrFrameView {
    /// Quarter turns clockwise that make the text upright (0-3); the page
    /// image was turned this way for recognition.
    pub quarter_turns: u8,
    /// Tilt of the text lines in degrees, positive when they descend to the right.
    pub skew_degrees: f64,
    /// Whether the tilt was levelled out of the page image before recognition;
    /// false when the engine reads it as well as it stands.
    pub skew_levelled: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TextPageData {
    pub unit: &'static str,
    pub layout: String,
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<WordView>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chars: Option<Vec<CharView>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocks: Option<Vec<BlockView>>,
    /// `layout=regions`: the page's layout regions in reading order, each
    /// with the words that fall in it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regions: Option<Vec<RegionView>>,
    pub char_count: usize,
    pub provenance: TextProvenance,
    /// Running headers, footers and page numbers found on the page, when
    /// the request asked for them to be marked or omitted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub furniture: Option<Vec<crate::analysis::FurnitureLine>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WordView {
    pub text: String,
    #[serde(serialize_with = "super::rounded_box")]
    pub bbox: [f64; 4],
    /// Where the word starts in the page text, in characters.
    pub first_char: usize,
    /// How many characters of the page text it covers: for a piece ending in
    /// a line-end hyphen, one fewer than its own text, as the page text
    /// leaves that hyphen out.
    pub char_count: usize,
    /// The word goes on at the start of the next line.
    pub continued: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CharView {
    pub unicode: u32,
    pub text: String,
    pub char_code: u32,
    pub cid: u32,
    pub glyph_id: u32,
    pub text_object: u32,
    #[serde(serialize_with = "super::rounded_box")]
    pub tight_box: [f64; 4],
    #[serde(serialize_with = "super::rounded_box")]
    pub loose_box: [f64; 4],
    pub char_type: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlockView {
    /// Set on a block that is running furniture (`furniture="mark"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub furniture: Option<crate::analysis::Role>,
    pub text: String,
    #[serde(serialize_with = "super::rounded_box")]
    pub bbox: [f64; 4],
    pub lines: Vec<LineView>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LineView {
    pub text: String,
    #[serde(serialize_with = "super::rounded_box")]
    pub bbox: [f64; 4],
    pub words: Vec<WordView>,
}

/// One layout region of a page and the text that falls in it.
#[derive(Debug, Clone, Serialize)]
pub struct RegionView {
    /// What the layout model called it (`text`, `heading`, `table`,
    /// `running-header`, ...), or `unlabelled` for text outside every region.
    pub label: &'static str,
    /// The model's confidence; absent for `unlabelled` text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(serialize_with = "super::rounded_box")]
    pub bbox: [f64; 4],
    /// Running header, running footer or page number: not running text.
    pub furniture: bool,
    pub text: String,
}
