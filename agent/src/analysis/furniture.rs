//! Running headers, footers and page numbers: the lines a page repeats from
//! its neighbours rather than say for itself.
//!
//! Ported from Lege's `apply_lightweight_layout` (text in the top or bottom
//! tenth of the page that repeats on at least half the pages) and the
//! cross-page idea of `resolve_furniture`, over exprim's own lines. Two
//! things differ from the OCR pipeline:
//!
//! * a line is compared by a key in which every digit run is `#` and a folio
//!   at either end is dropped, so `Page 12` and `Page 13`, `12 Title` and
//!   `Title 13` all agree; and
//! * a running head that changes with each chapter repeats on few pages, so
//!   a second test accepts a *position*: a short line, set apart from the
//!   body, at the same height and size on most sampled pages.
//!
//! The statistics come from a bounded sample of pages (see
//! [`SAMPLE_PAGES`]); every page is then classified against them.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use exprim::document::DocumentSnapshot;
use serde::Serialize;

use super::lines::{Line, PageLines};
use crate::bounds::Bounds;
use crate::commands::{PageOutcome, for_pages};
use crate::pages::PageZero;

/// Pages whose lines are compared. Forty-eight pages put the repeat share
/// within about seven points of the truth for a sixty-percent slot, and cost
/// about a second at the speed pages are read; a document shorter than that
/// is read in full, so a short document is judged on all of it.
pub const SAMPLE_PAGES: usize = 48;
/// The top and bottom share of the displayed page that can hold furniture
/// (Lege uses a tenth; scans with generous margins need a little more).
const BAND: f64 = 0.12;
/// A repeated text must appear on at least this share of the sample.
const REPEAT_SHARE: f64 = 0.5;
/// A slot must be filled on at least this share of the sample, and on this
/// many pages, to count without the text repeating.
const SLOT_SHARE: f64 = 0.5;
const SLOT_MIN_PAGES: usize = 4;
/// Size tolerance when two lines are "the same slot".
const SLOT_SIZE: f64 = 0.15;
/// A furniture line is short.
const MAX_WORDS: usize = 14;
const MAX_CHARS: usize = 110;
/// A slot's line stands apart from the body by this many of its own heights.
const SLOT_GAP: f64 = 1.2;
/// Fewer pages than this carry no evidence of repetition.
const MIN_PAGES: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Header,
    Footer,
    PageNumber,
}

impl Role {
    pub fn label(self) -> &'static str {
        match self {
            Role::Header => "header",
            Role::Footer => "footer",
            Role::PageNumber => "page_number",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Band {
    Top,
    Bottom,
}

/// Which edge of the displayed page a furniture line sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Position {
    Top,
    Bottom,
}

/// One furniture line found on a page.
#[derive(Debug, Clone, Serialize)]
pub struct FurnitureLine {
    pub role: Role,
    pub position: Position,
    pub text: String,
    /// `[x0, y0, x1, y1]` in the page's text space, as pdf_text reports.
    pub bbox: [f64; 4],
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    band: Band,
    size: f64,
}

/// A slot is the outermost row of a band, set apart from the body, in one
/// size relative to the page's body text. Its place is not part of it: a
/// scan's head wanders by a line's height from one page to the next, and
/// scans differ in scale, so only the ratio to the body size is compared.
impl Slot {
    fn matches(&self, line: &Line, band: Band, body: f64) -> bool {
        let ratio = line.size / body.max(f64::MIN_POSITIVE);
        self.band == band && (ratio - self.size).abs() <= SLOT_SIZE * self.size
    }
}

/// What the sample says about a document's furniture.
#[derive(Debug, Default)]
pub struct FurnitureIndex {
    keys: HashSet<(Band, String)>,
    slots: Vec<Slot>,
    /// Pages the statistics were taken from.
    pub sampled_pages: usize,
    /// False when the time budget ended the sample early; not cached then.
    pub complete: bool,
}

impl FurnitureIndex {
    /// Whether any furniture was found at all.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.slots.is_empty()
    }

    /// The furniture lines of one page.
    pub fn classify(&self, page: &PageLines) -> Vec<FurnitureLine> {
        self.classify_indices(page)
            .into_iter()
            .map(|(at, role)| FurnitureLine {
                role,
                position: if page.lines[at].center_y() * 2.0 < page.height {
                    Position::Top
                } else {
                    Position::Bottom
                },
                text: page.lines[at].text.clone(),
                bbox: page.lines[at].bbox,
            })
            .collect()
    }

    /// The same, as positions in `page.lines` with their roles.
    pub fn classify_indices(&self, page: &PageLines) -> Vec<(usize, Role)> {
        let mut found = Vec::new();
        for (at, line) in page.lines.iter().enumerate() {
            let Some(band) = band_of(line, page.height) else {
                continue;
            };
            let key = line_key(&line.text);
            if key.is_empty() || !is_short(line) {
                continue;
            }
            let repeats = self.keys.contains(&(band, key.clone()));
            let in_slot = self
                .slots
                .iter()
                .any(|slot| slot.matches(line, band, page.body_size))
                && starts_like_a_head(&line.text)
                && is_outermost(&page.lines, at, band)
                && stands_apart(&page.lines, at, band);
            if repeats || in_slot {
                found.push((at, role_for(band, &key)));
            }
        }
        found
    }
}

/// A head does not start in the middle of a sentence: a line that opens
/// with a lowercase word is the top of a body paragraph.
fn starts_like_a_head(text: &str) -> bool {
    let first = text.chars().find(|ch| ch.is_alphabetic());
    let words = text.split_whitespace().count();
    first.is_none_or(|ch| !ch.is_lowercase()) && words <= 10
}

fn role_for(band: Band, key: &str) -> Role {
    if key == "#" {
        return Role::PageNumber;
    }
    match band {
        Band::Top => Role::Header,
        Band::Bottom => Role::Footer,
    }
}

fn is_short(line: &Line) -> bool {
    line.text.split_whitespace().count() <= MAX_WORDS && line.text.chars().count() <= MAX_CHARS
}

fn band_of(line: &Line, page_height: f64) -> Option<Band> {
    if page_height <= 0.0 {
        return None;
    }
    let centre = line.center_y() / page_height;
    if centre <= BAND {
        Some(Band::Top)
    } else if centre >= 1.0 - BAND {
        Some(Band::Bottom)
    } else {
        None
    }
}

/// The pages sampled: all of a short document, else evenly spread ones.
pub fn sample_pages(page_count: u32) -> Vec<PageZero> {
    let count = page_count as usize;
    if count <= SAMPLE_PAGES {
        return (0..page_count).map(PageZero).collect();
    }
    (0..SAMPLE_PAGES)
        .map(|step| PageZero((step * (count - 1) / (SAMPLE_PAGES - 1)) as u32))
        .collect()
}

/// Read the sample and build the index.
pub fn build_index(snapshot: &DocumentSnapshot, bounds: &Bounds) -> FurnitureIndex {
    let pages = sample_pages(snapshot.page_count());
    let mut sampled: Vec<PageLines> = Vec::with_capacity(pages.len());
    let mut complete = true;
    for_pages(
        &pages,
        bounds.threads,
        || crate::commands::text::PageState::new(false),
        |state, page, _| super::read_page(snapshot, state, page),
        |_, _, outcome, _| match outcome {
            PageOutcome::Done(lines) => {
                sampled.push(lines);
                ControlFlow::Continue(())
            }
            PageOutcome::Failed(_) => ControlFlow::Continue(()),
            PageOutcome::TimedOut => {
                complete = false;
                ControlFlow::Break(())
            }
        },
    );
    let mut index = index_from_pages(&sampled);
    index.complete = complete;
    index
}

/// A group of lines, on different pages, that share a place and a size.
struct Cluster {
    slot: Slot,
    pages: usize,
}

/// The index for already-read pages. Separate from [`build_index`] so the
/// heuristics can be tested without a PDF.
pub fn index_from_pages(pages: &[PageLines]) -> FurnitureIndex {
    let usable: Vec<&PageLines> = pages.iter().filter(|page| !page.lines.is_empty()).collect();
    let mut index = FurnitureIndex {
        sampled_pages: usable.len(),
        complete: true,
        ..FurnitureIndex::default()
    };
    if usable.len() < MIN_PAGES {
        return index;
    }
    let mut key_pages: HashMap<(Band, String), usize> = HashMap::new();
    let mut clusters: Vec<Cluster> = Vec::new();
    for page in &usable {
        count_page(page, &mut key_pages, &mut clusters);
    }
    let repeat_pages = ((usable.len() as f64 * REPEAT_SHARE).ceil() as usize).max(2);
    index.keys = key_pages
        .into_iter()
        .filter(|(_, pages)| *pages >= repeat_pages)
        .map(|(entry, _)| entry)
        .collect();
    let slot_pages = ((usable.len() as f64 * SLOT_SHARE).ceil() as usize).max(SLOT_MIN_PAGES);
    index.slots = clusters
        .into_iter()
        .filter(|cluster| cluster.pages >= slot_pages)
        .map(|cluster| cluster.slot)
        .collect();
    index
}

/// Add one page's band lines to the key counts and the slot clusters, each
/// at most once per page.
fn count_page(
    page: &PageLines,
    key_pages: &mut HashMap<(Band, String), usize>,
    clusters: &mut Vec<Cluster>,
) {
    let mut keys: HashSet<(Band, String)> = HashSet::new();
    let mut slots_seen: HashSet<usize> = HashSet::new();
    for (at, line) in page.lines.iter().enumerate() {
        let Some(band) = band_of(line, page.height) else {
            continue;
        };
        let key = line_key(&line.text);
        if key.is_empty() || !is_short(line) {
            continue;
        }
        keys.insert((band, key));
        if starts_like_a_head(&line.text)
            && is_outermost(&page.lines, at, band)
            && stands_apart(&page.lines, at, band)
        {
            note_slot(clusters, &mut slots_seen, line, band, page.body_size);
        }
    }
    for entry in keys {
        *key_pages.entry(entry).or_default() += 1;
    }
}

/// Count `line` toward the slot it falls in, once per page.
fn note_slot(
    clusters: &mut Vec<Cluster>,
    seen_on_page: &mut HashSet<usize>,
    line: &Line,
    band: Band,
    body: f64,
) {
    let found = clusters
        .iter()
        .position(|cluster| cluster.slot.matches(line, band, body));
    let at = match found {
        Some(at) => at,
        None => {
            clusters.push(Cluster {
                slot: Slot {
                    band,
                    size: line.size / body.max(f64::MIN_POSITIVE),
                },
                pages: 0,
            });
            clusters.len() - 1
        }
    };
    if seen_on_page.insert(at) {
        clusters[at].pages += 1;
    }
}

/// Whether no line lies further out toward the page edge than this one, not
/// counting lines on its own row.
fn is_outermost(lines: &[Line], at: usize, band: Band) -> bool {
    let line = &lines[at];
    let height = line.height().max(line.size);
    lines.iter().enumerate().all(|(other_at, other)| {
        let apart = (other.center_y() - line.center_y()).abs() >= 0.5 * height;
        let further_out = match band {
            Band::Top => other.center_y() < line.center_y(),
            Band::Bottom => other.center_y() > line.center_y(),
        };
        other_at == at || !(apart && further_out)
    })
}

/// A band line stands apart when the next line toward the body is at least
/// [`SLOT_GAP`] of its own heights away, or there is none. Lines on its own
/// row (a head and its folio) do not count.
fn stands_apart(lines: &[Line], at: usize, band: Band) -> bool {
    let line = &lines[at];
    let height = line.height().max(line.size);
    let mut nearest = f64::INFINITY;
    for (other_at, other) in lines.iter().enumerate() {
        if other_at == at || (other.center_y() - line.center_y()).abs() < 0.5 * height {
            continue;
        }
        let gap = match band {
            Band::Top => other.top() - line.bottom(),
            Band::Bottom => line.top() - other.bottom(),
        };
        if gap >= -0.5 * height {
            nearest = nearest.min(gap.max(0.0));
        }
    }
    nearest >= SLOT_GAP * height
}

/// The comparison key of a line: lowercase, digit runs as `#`, a folio at
/// either end dropped. A line that is only a folio is `#`.
pub fn line_key(text: &str) -> String {
    // A dash or a rule around a folio is not a word.
    let mut tokens: Vec<&str> = text
        .split_whitespace()
        .filter(|token| token.chars().any(char::is_alphanumeric))
        .collect();
    if !tokens.is_empty() && tokens.iter().all(|token| is_folio(token)) {
        return "#".to_owned();
    }
    while tokens.last().is_some_and(|token| is_folio(token)) {
        tokens.pop();
    }
    while tokens.first().is_some_and(|token| is_folio(token)) {
        tokens.remove(0);
    }
    let joined = tokens.join(" ").to_lowercase();
    let mut key = String::with_capacity(joined.len());
    let mut in_digits = false;
    for ch in joined.chars() {
        if !ch.is_ascii_digit() {
            in_digits = false;
            key.push(ch);
        } else if !in_digits {
            in_digits = true;
            key.push('#');
        }
    }
    // A key with no letters or digits (a rule, a bullet) is not text.
    if key.chars().any(char::is_alphanumeric) {
        key
    } else {
        String::new()
    }
}

/// A page number token: digits, or a canonical roman numeral of one case,
/// with surrounding punctuation (`12`, `(12)`, `- 12 -`, `xiv`) ignored.
pub fn is_folio(token: &str) -> bool {
    let token = token.trim_matches(|ch: char| !ch.is_alphanumeric());
    if token.is_empty() {
        return false;
    }
    if token.len() <= 5 && token.chars().all(|ch| ch.is_ascii_digit()) {
        return true;
    }
    roman_value(token).is_some()
}

/// The value of a canonical roman numeral written in one case, up to six
/// characters: `civil` and `mild` are words, not numerals.
pub fn roman_value(token: &str) -> Option<u32> {
    let lower = token.chars().all(|ch| ch.is_ascii_lowercase());
    let upper = token.chars().all(|ch| ch.is_ascii_uppercase());
    if token.is_empty() || token.len() > 6 || !(lower || upper) {
        return None;
    }
    let upper_text = token.to_ascii_uppercase();
    let mut total = 0u32;
    let mut previous = 0u32;
    for ch in upper_text.chars().rev() {
        let value = match ch {
            'I' => 1,
            'V' => 5,
            'X' => 10,
            'L' => 50,
            'C' => 100,
            'D' => 500,
            'M' => 1000,
            _ => return None,
        };
        if value < previous {
            total = total.checked_sub(value)?;
        } else {
            total += value;
            previous = value;
        }
    }
    (total > 0 && roman_text(total) == upper_text).then_some(total)
}

fn roman_text(mut value: u32) -> String {
    const STEPS: [(u32, &str); 13] = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut out = String::new();
    for (step, text) in STEPS {
        while value >= step {
            out.push_str(text);
            value -= step;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str, top: f64, size: f64, x: f64) -> Line {
        Line {
            text: text.to_owned(),
            bbox: [x, 0.0, x + 100.0, 0.0],
            view: [x, top, x + 100.0, top + size],
            size,
            bold: false,
            chars: text.chars().filter(|c| !c.is_whitespace()).count(),
        }
    }

    fn page(lines: Vec<Line>) -> PageLines {
        PageLines {
            width: 612.0,
            height: 792.0,
            body_size: 11.0,
            lines,
        }
    }

    /// A page with a head, a folio, two body lines and a footer.
    fn book_page(n: usize, head: &str, folio_x: f64) -> PageLines {
        page(vec![
            line(head, 30.0, 9.0, 200.0),
            line(&n.to_string(), 30.0, 9.0, folio_x),
            line(
                "The first line of an ordinary paragraph runs on",
                90.0,
                11.0,
                72.0,
            ),
            line(
                "and the second line follows directly beneath it",
                103.0,
                11.0,
                72.0,
            ),
            line(&format!("Page {n}"), 740.0, 9.0, 280.0),
        ])
    }

    fn book(count: usize, head: &str) -> Vec<PageLines> {
        (1..=count)
            .map(|n| book_page(n, head, if n % 2 == 1 { 72.0 } else { 480.0 }))
            .collect()
    }

    #[test]
    fn keys_ignore_folios_and_digits() {
        assert_eq!(line_key("12 THE ART OF PRINTING"), "the art of printing");
        assert_eq!(line_key("THE ART OF PRINTING 13"), "the art of printing");
        assert_eq!(line_key("Page 12 of 340"), "page # of");
        assert_eq!(line_key("Figure 3.2 shows"), "figure #.# shows");
        assert_eq!(line_key("xiv"), "#");
        assert_eq!(line_key("- 12 -"), "#");
        assert_eq!(line_key("-----"), "");
    }

    #[test]
    fn roman_numerals_are_canonical_only() {
        for yes in ["i", "ii", "iv", "ix", "xiv", "XLII", "mix", "CXC"] {
            assert!(is_folio(yes), "{yes}");
        }
        for no in ["civil", "mild", "did", "Mix", "viiii", "abc", ""] {
            assert!(!is_folio(no), "{no}");
        }
    }

    #[test]
    fn a_repeated_head_and_folio_are_found_with_changing_numbers() {
        let pages = book(20, "THE ART OF PRINTING");
        let index = index_from_pages(&pages);
        let found = index.classify(&pages[6]);
        let roles: Vec<(Role, &str)> = found.iter().map(|f| (f.role, f.text.as_str())).collect();
        assert!(
            roles.contains(&(Role::Header, "THE ART OF PRINTING")),
            "{roles:?}"
        );
        assert!(roles.contains(&(Role::PageNumber, "7")), "{roles:?}");
        // "Page 7" is a footer: its key is "page", repeated on every page.
        assert!(roles.contains(&(Role::Footer, "Page 7")), "{roles:?}");
        assert_eq!(found.len(), 3, "{roles:?}");
    }

    #[test]
    fn alternating_heads_each_repeat_on_half_the_pages() {
        let pages: Vec<PageLines> = (1..=24)
            .map(|n| {
                let head = if n % 2 == 0 {
                    "THE BOOK"
                } else {
                    "A TALE OF NOTHING"
                };
                book_page(n, head, 480.0)
            })
            .collect();
        let index = index_from_pages(&pages);
        assert!(
            index
                .classify(&pages[3])
                .iter()
                .any(|f| f.text == "THE BOOK")
        );
        assert!(
            index
                .classify(&pages[4])
                .iter()
                .any(|f| f.text == "A TALE OF NOTHING")
        );
    }

    #[test]
    fn a_head_that_changes_by_chapter_is_found_by_its_place() {
        let heads = ["ALPHA BEGINS", "BETA CONTINUES", "GAMMA ENDS"];
        let pages: Vec<PageLines> = (0..30)
            .map(|n| book_page(n + 1, heads[n / 10], 480.0))
            .collect();
        // Each name is on a third of the pages: none repeats on half.
        let index = index_from_pages(&pages);
        let found = index.classify(&pages[12]);
        assert!(
            found.iter().any(|f| f.text == "BETA CONTINUES"),
            "{found:?}"
        );
    }

    #[test]
    fn the_first_body_line_in_a_tight_margin_is_not_furniture() {
        let pages: Vec<PageLines> = (1..=12)
            .map(|n| {
                page(vec![
                    line(
                        &format!(
                            "Sentence {} opens the page and goes",
                            "abcdefghijkl".chars().nth(n - 1).unwrap_or('z')
                        ),
                        50.0,
                        11.0,
                        72.0,
                    ),
                    line(
                        &format!(
                            "on beneath {} without any gap at all",
                            "abcdefghijkl".chars().nth(n - 1).unwrap_or('z')
                        ),
                        63.0,
                        11.0,
                        72.0,
                    ),
                    line(
                        &format!(
                            "and continues {} for a good while longer",
                            "abcdefghijkl".chars().nth(n - 1).unwrap_or('z')
                        ),
                        76.0,
                        11.0,
                        72.0,
                    ),
                ])
            })
            .collect();
        let index = index_from_pages(&pages);
        assert!(index.classify(&pages[3]).is_empty());
    }

    #[test]
    fn a_title_that_appears_once_is_kept() {
        let mut pages = book(20, "THE ART OF PRINTING");
        // A title page sets its title larger and lower than the head slot.
        pages[0].lines[0] = line("A UNIQUE OPENING TITLE", 60.0, 20.0, 200.0);
        let index = index_from_pages(&pages);
        let found = index.classify(&pages[0]);
        assert!(
            found.iter().all(|f| f.text != "A UNIQUE OPENING TITLE"),
            "{found:?}"
        );
    }

    #[test]
    fn two_pages_are_too_few_to_call_anything_furniture() {
        assert!(index_from_pages(&book(2, "THE ART OF PRINTING")).is_empty());
    }

    #[test]
    fn a_long_document_is_sampled_evenly() {
        assert_eq!(sample_pages(10).len(), 10);
        let sample = sample_pages(1000);
        assert_eq!(sample.len(), SAMPLE_PAGES);
        assert_eq!(sample[0], PageZero(0));
        assert_eq!(sample[SAMPLE_PAGES - 1], PageZero(999));
    }
}
