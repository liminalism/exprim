//! Applying furniture to extracted text: keep it, mark it, or leave it out.
//!
//! `analysis::furniture` says which lines of a page are running headers,
//! footers and page numbers. This module changes what a text layout returns
//! because of them. A marked line is moved out of the flow and written once,
//! labelled, before the body (top of page) or after it (bottom), so a reader
//! never takes a running head for the first sentence of the page.

use crate::analysis::furniture::Position;
use crate::analysis::{FurnitureIndex, FurnitureLine, Role};
use crate::views::text::WordView;

/// What to do with the furniture of a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum FurnitureMode {
    /// Return the page as it is.
    #[default]
    Keep,
    /// Label running heads, footers and page numbers and set them apart.
    Mark,
    /// Leave them out; the result lists what was left out.
    Omit,
}

impl FurnitureMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Mark => "mark",
            Self::Omit => "omit",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "keep" => Some(Self::Keep),
            "mark" => Some(Self::Mark),
            "omit" => Some(Self::Omit),
            _ => None,
        }
    }
}

/// The document's furniture statistics and what to do with them.
#[derive(Debug, Clone, Copy)]
pub struct Furnish<'a> {
    pub mode: FurnitureMode,
    pub index: &'a FurnitureIndex,
}

/// How a role reads in marked text.
pub fn label(role: Role) -> &'static str {
    match role {
        Role::Header => "running head",
        Role::Footer => "running foot",
        Role::PageNumber => "page number",
    }
}

/// Whether `word` lies on `line` (its centre is inside the line's box).
fn on_line(word: &WordView, line: &FurnitureLine) -> bool {
    let cx = (word.bbox[0] + word.bbox[2]) * 0.5;
    let cy = (word.bbox[1] + word.bbox[3]) * 0.5;
    let pad = 0.5;
    cx >= line.bbox[0] - pad
        && cx <= line.bbox[2] + pad
        && cy >= line.bbox[1] - pad
        && cy <= line.bbox[3] + pad
}

/// The words that are not on any furniture line.
pub fn body_words(words: Vec<WordView>, hits: &[FurnitureLine]) -> Vec<WordView> {
    words
        .into_iter()
        .filter(|word| !hits.iter().any(|hit| on_line(word, hit)))
        .collect()
}

/// The words of each furniture line, in the order of `hits`.
pub fn words_by_hit(words: &[WordView], hits: &[FurnitureLine]) -> Vec<Vec<WordView>> {
    hits.iter()
        .map(|hit| {
            words
                .iter()
                .filter(|word| on_line(word, hit))
                .cloned()
                .collect()
        })
        .collect()
}

/// The labelled furniture lines: those in the top band first, then the rest.
pub fn marked_lines(hits: &[FurnitureLine]) -> (Vec<String>, Vec<String>) {
    let render = |hit: &FurnitureLine| format!("[{}] {}", label(hit.role), hit.text);
    let top = hits
        .iter()
        .filter(|hit| hit.position == Position::Top)
        .map(render)
        .collect();
    let bottom = hits
        .iter()
        .filter(|hit| hit.position == Position::Bottom)
        .map(render)
        .collect();
    (top, bottom)
}

/// Wrap body text with the marked lines.
pub fn with_marks(body: String, hits: &[FurnitureLine]) -> String {
    let (top, bottom) = marked_lines(hits);
    let mut out = String::with_capacity(body.len() + 64);
    for line in &top {
        out.push_str(line);
        out.push_str("\r\n");
    }
    out.push_str(&body);
    if !bottom.is_empty() && !body.is_empty() && !body.ends_with('\n') {
        out.push_str("\r\n");
    }
    for line in &bottom {
        out.push_str(line);
        out.push_str("\r\n");
    }
    out
}

/// Page text with the furniture words taken out. A line that held nothing
/// else goes with them, so no blank lines are left behind.
pub fn plain_without(text: &[u16], words: &[WordView], hits: &[FurnitureLine]) -> String {
    let mut removed = vec![false; text.len()];
    for word in words
        .iter()
        .filter(|word| hits.iter().any(|hit| on_line(word, hit)))
    {
        let end = (word.first_char + word.char_count).min(text.len());
        for flag in removed.iter_mut().take(end).skip(word.first_char) {
            *flag = true;
        }
    }
    let mut out = String::new();
    let mut start = 0usize;
    while start < text.len() {
        let mut end = start;
        while end < text.len() && !matches!(text[end], 0x0A | 0x0D) {
            end += 1;
        }
        // One line break ends the line, whichever way it is spelled.
        let terminator = match (text.get(end), text.get(end + 1)) {
            (Some(0x0D), Some(0x0A)) => end + 2,
            (Some(_), _) => end + 1,
            (None, _) => end,
        };
        push_line(
            &mut out,
            &text[start..end],
            &removed[start..end],
            &text[end..terminator],
        );
        start = terminator.max(start + 1);
    }
    out
}

fn push_line(out: &mut String, line: &[u16], removed: &[bool], terminator: &[u16]) {
    let any_removed = removed.iter().any(|flag| *flag);
    let kept: Vec<u16> = line
        .iter()
        .zip(removed)
        .filter(|(_, flag)| !**flag)
        .map(|(unit, _)| *unit)
        .collect();
    let text = String::from_utf16_lossy(&kept);
    if any_removed && text.trim().is_empty() {
        return;
    }
    out.push_str(if any_removed { text.trim() } else { &text });
    out.push_str(&String::from_utf16_lossy(terminator));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, first_char: usize, bbox: [f64; 4]) -> WordView {
        WordView {
            text: text.to_owned(),
            bbox,
            first_char,
            char_count: text.encode_utf16().count(),
            continued: false,
        }
    }

    fn hit(role: Role, text: &str, bbox: [f64; 4], top: bool) -> FurnitureLine {
        FurnitureLine {
            role,
            text: text.to_owned(),
            bbox,
            position: if top { Position::Top } else { Position::Bottom },
        }
    }

    /// "12 HEAD\r\nBody text here.\r\nPage 12\r\n" as a page of three lines.
    fn page() -> (Vec<u16>, Vec<WordView>, Vec<FurnitureLine>) {
        let text: Vec<u16> = "12 HEAD\r\nBody text here.\r\nPage 12\r\n"
            .encode_utf16()
            .collect();
        let words = vec![
            word("12", 0, [10.0, 700.0, 20.0, 710.0]),
            word("HEAD", 3, [100.0, 700.0, 140.0, 710.0]),
            word("Body", 9, [72.0, 600.0, 100.0, 610.0]),
            word("text", 14, [104.0, 600.0, 130.0, 610.0]),
            word("here.", 19, [134.0, 600.0, 170.0, 610.0]),
            word("Page", 26, [250.0, 50.0, 280.0, 60.0]),
            word("12", 31, [284.0, 50.0, 294.0, 60.0]),
        ];
        let hits = vec![
            hit(Role::PageNumber, "12", [10.0, 700.0, 20.0, 710.0], true),
            hit(Role::Header, "HEAD", [100.0, 700.0, 140.0, 710.0], true),
            hit(Role::Footer, "Page 12", [250.0, 50.0, 294.0, 60.0], false),
        ];
        (text, words, hits)
    }

    #[test]
    fn omitted_furniture_takes_its_lines_with_it() {
        let (text, words, hits) = page();
        assert_eq!(plain_without(&text, &words, &hits), "Body text here.\r\n");
    }

    #[test]
    fn a_furniture_word_beside_body_words_leaves_the_rest_of_the_line() {
        let text: Vec<u16> = "12 A real line of text\r\n".encode_utf16().collect();
        let words = vec![
            word("12", 0, [10.0, 700.0, 20.0, 710.0]),
            word("A", 3, [100.0, 700.0, 108.0, 710.0]),
        ];
        let hits = vec![hit(
            Role::PageNumber,
            "12",
            [10.0, 700.0, 20.0, 710.0],
            true,
        )];
        assert_eq!(
            plain_without(&text, &words, &hits),
            "A real line of text\r\n"
        );
    }

    #[test]
    fn marked_furniture_is_set_apart_and_labelled() {
        let (_, _, hits) = page();
        let marked = with_marks("Body text here.\r\n".to_owned(), &hits);
        assert_eq!(
            marked,
            "[page number] 12\r\n[running head] HEAD\r\nBody text here.\r\n[running foot] Page 12\r\n"
        );
    }

    #[test]
    fn body_words_exclude_the_furniture_words() {
        let (_, words, hits) = page();
        let body: Vec<String> = body_words(words.clone(), &hits)
            .into_iter()
            .map(|w| w.text)
            .collect();
        assert_eq!(body, ["Body", "text", "here."]);
        let by_hit = words_by_hit(&words, &hits);
        assert_eq!(by_hit.iter().map(Vec::len).collect::<Vec<_>>(), [1, 1, 2]);
    }

    #[test]
    fn the_mode_parses_by_name() {
        assert_eq!(FurnitureMode::parse("omit"), Some(FurnitureMode::Omit));
        assert_eq!(FurnitureMode::parse("mark"), Some(FurnitureMode::Mark));
        assert_eq!(FurnitureMode::parse("keep"), Some(FurnitureMode::Keep));
        assert_eq!(FurnitureMode::parse("drop"), None);
    }
}
