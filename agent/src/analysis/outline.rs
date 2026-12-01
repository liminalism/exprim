//! An outline for a PDF that has no bookmarks, from how its pages are set.
//!
//! Ported from Lege's `toc.rs` (`build_outline`, `score_candidate` and their
//! filters), which scores layout-detector title boxes. Here there is no
//! detector: a candidate is a short line that is set larger than the body
//! text, or bold with chapter-style numbering, and the same scores decide
//! which survive. As there, doubt resolves toward emitting nothing: a wrong
//! outline is worse than none, so a document where fewer than two headings
//! pass, or whose headings cluster on a few pages, gets no outline.

use std::collections::HashMap;
use std::ops::ControlFlow;

use exprim::document::DocumentSnapshot;
use serde::Serialize;

use super::furniture::{FurnitureIndex, is_folio, roman_value};
use super::lines::{Line, PageLines, weighted_median};
use crate::bounds::Bounds;
use crate::commands::{PageOutcome, for_pages};
use crate::pages::PageZero;

/// Pages read for an outline. A heading can be anywhere, so every page is
/// read up to this bound; past it the outline covers the first pages only and
/// says so.
pub const MAX_SCAN_PAGES: usize = 800;
/// Entries one outline holds, however long the document.
pub const MAX_ENTRIES: usize = 2000;

const MIN_ENTRIES: usize = 2;
/// At most one heading per this many pages, past a floor of [`MIN_ALLOWED`].
const MAX_PAGES_PER_ENTRY: usize = 4;
const MIN_ALLOWED: usize = 40;
/// Deepest size rank used for nesting.
const MAX_RANK: usize = 3;
/// Dots in a heading number past which it numbers a clause, not a heading.
const MAX_DOTS: usize = 3;
const SCORE_THRESHOLD: f64 = 2.0;
/// A heading is at least this much larger than body text...
const MIN_SIZE_RATIO: f64 = 1.1;
/// ...unless it is bold and numbered like a heading, when it may match it.
const MIN_BOLD_RATIO: f64 = 0.95;
const MAX_WORDS: usize = 15;
const MAX_CHARS: usize = 120;
const MAX_TITLE_CHARS: usize = 120;
const RUNNING_HEADER_PAGES: usize = 3;
const MIN_NUMBER_RUN: usize = 3;
const MAX_NUMBER_STEP: u32 = 3;
const MIN_REACH_PERCENT: usize = 20;
const MIN_PAGES_FOR_REACH_CHECK: usize = 8;
/// Candidates kept per page, largest first: a page set entirely in display
/// type must not flood the outline.
const MAX_PER_PAGE: usize = 5;
/// A top edge closer than this share of the page height is a running head.
const HEADER_BAND_FRACTION: f64 = 0.06;
/// Lines ending in a page number that make a page look like printed contents.
const TOC_LIKE_LINES: usize = 6;
/// The printed contents is looked for in the front of the document.
const TOC_WINDOW_PAGES: usize = 60;

/// One line that might be a heading, with what scoring needs of its page.
#[derive(Debug, Clone)]
pub struct Cand {
    pub text: String,
    pub size: f64,
    pub bold: bool,
    pub height: f64,
    /// Where the line's centre falls, as a share of the page height.
    pub top_fraction: f64,
    /// Space between the line and the next one below it, in points.
    pub gap_below: f64,
    pub left: f64,
    pub right: f64,
}

/// What one page contributes to the document's outline.
#[derive(Debug, Clone, Default)]
pub struct PageSummary {
    pub index: usize,
    /// Characters of text per font size (in half points): the body size is
    /// the weighted median over the document.
    pub sizes: HashMap<i32, usize>,
    pub cands: Vec<Cand>,
    /// Lines that end in a number, as a printed contents page has.
    pub numbered_lines: usize,
}

/// One entry of an inferred outline.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InferredItem {
    pub title: String,
    /// One-based page the heading is on.
    pub page: u32,
    pub depth: u16,
}

/// The outline, what it covered, and whether it is trustworthy as a whole.
#[derive(Debug, Clone, Default)]
pub struct InferredOutline {
    pub items: Vec<InferredItem>,
    pub scanned_pages: usize,
    pub complete: bool,
}

/// Reduce one page's lines (furniture already known) to its summary.
pub fn summarize_page(index: usize, page: &PageLines, furniture: &FurnitureIndex) -> PageSummary {
    let skip: std::collections::HashSet<usize> = furniture
        .classify_indices(page)
        .into_iter()
        .map(|(at, _)| at)
        .collect();
    let body: Vec<Line> = page
        .lines
        .iter()
        .enumerate()
        .filter(|(at, _)| !skip.contains(at))
        .map(|(_, line)| line.clone())
        .collect();
    let page = PageLines {
        width: page.width,
        height: page.height,
        body_size: page.body_size,
        lines: join_heading_numbers(body),
    };
    let mut summary = PageSummary {
        index,
        ..PageSummary::default()
    };
    for (at, line) in page.lines.iter().enumerate() {
        if line.chars == 0 {
            continue;
        }
        *summary
            .sizes
            .entry((line.size * 2.0).round() as i32)
            .or_default() += line.chars;
        if ends_in_number(&line.text) {
            summary.numbered_lines += 1;
        }
        if !is_candidate_text(&line.text) {
            continue;
        }
        summary.cands.push(Cand {
            text: tidy(&line.text),
            size: line.size,
            bold: line.bold,
            height: line.height().max(line.size),
            top_fraction: if page.height > 0.0 {
                line.center_y() / page.height
            } else {
                0.5
            },
            gap_below: gap_below(&page, at),
            left: line.view[0],
            right: line.view[2],
        });
    }
    summary
}

/// Whether a line is only the number of a heading: `1`, `3.2`, `IV`,
/// `Annex A`, `Chapter 7`. Typeset headings often set it off from its title
/// by a tab, so the two arrive as separate lines.
fn is_number_label(text: &str) -> bool {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let number = |token: &str| {
        let token = token.trim_end_matches(['.', ':']);
        is_dotted_number(token)
            || roman_value(token).is_some()
            || (token.len() == 1 && token.chars().all(|ch| ch.is_ascii_uppercase()))
    };
    match tokens.as_slice() {
        [one] => number(one),
        [word, label] => CHAPTER_WORDS.contains(&word.to_lowercase().as_str()) && number(label),
        _ => false,
    }
}

/// Join a heading number to its title: the line set beside it on the same
/// row, or, for a labelled number (`Annex A`, `Chapter 7`), the line set
/// directly under it.
fn join_heading_numbers(mut lines: Vec<Line>) -> Vec<Line> {
    let mut at = 0;
    while at < lines.len() {
        if is_number_label(&lines[at].text)
            && let Some(partner) = title_partner(&lines, at)
        {
            let title = lines.remove(partner);
            let at_after = if partner < at { at - 1 } else { at };
            lines[at_after] = merged(&lines[at_after], &title);
            at = at_after;
        }
        at += 1;
    }
    lines
}

fn title_partner(lines: &[Line], at: usize) -> Option<usize> {
    let label = &lines[at];
    let height = label.height().max(label.size);
    let labelled = label.text.split_whitespace().count() == 2;
    let mut best: Option<(f64, usize)> = None;
    for (other, line) in lines.iter().enumerate() {
        if other == at {
            continue;
        }
        let same_row = (line.center_y() - label.center_y()).abs() < 0.5 * height
            && line.view[0] >= label.view[2]
            && line.view[0] - label.view[2] <= 8.0 * label.size;
        let centres = ((line.view[0] + line.view[2]) - (label.view[0] + label.view[2])).abs() * 0.5;
        let aligned =
            (line.view[0] - label.view[0]).abs() <= 3.0 * label.size || centres <= 2.0 * label.size;
        let under = line.top() >= label.bottom() - 0.2 * height
            && line.top() - label.bottom() <= if labelled { 2.5 } else { 1.5 } * height
            && aligned;
        if !(same_row || under) {
            continue;
        }
        let distance = (line.view[0] - label.view[2]).abs() + (line.top() - label.top()).abs();
        if best.is_none_or(|(nearest, _)| distance < nearest) {
            best = Some((distance, other));
        }
    }
    best.map(|(_, other)| other)
}

fn merged(label: &Line, title: &Line) -> Line {
    let same_row =
        (title.center_y() - label.center_y()).abs() < 0.5 * label.height().max(label.size);
    let title_first = if same_row {
        title.view[0] < label.view[0]
    } else {
        title.top() < label.top()
    };
    let (first, second) = if title_first {
        (title, label)
    } else {
        (label, title)
    };
    Line {
        text: format!("{} {}", first.text, second.text),
        bbox: [
            label.bbox[0].min(title.bbox[0]),
            label.bbox[1].min(title.bbox[1]),
            label.bbox[2].max(title.bbox[2]),
            label.bbox[3].max(title.bbox[3]),
        ],
        view: [
            label.view[0].min(title.view[0]),
            label.view[1].min(title.view[1]),
            label.view[2].max(title.view[2]),
            label.view[3].max(title.view[3]),
        ],
        size: title.size,
        bold: label.bold || title.bold,
        chars: label.chars + title.chars,
    }
}

fn gap_below(page: &PageLines, at: usize) -> f64 {
    let line = &page.lines[at];
    let mut nearest = page.height.max(0.0) - line.bottom();
    for (other_at, other) in page.lines.iter().enumerate() {
        let below = other.center_y() > line.center_y() + 0.5 * line.height();
        if other_at != at && below && line.overlaps_horizontally(other) {
            nearest = nearest.min(other.top() - line.bottom());
        }
    }
    nearest.max(0.0)
}

fn ends_in_number(text: &str) -> bool {
    let mut tokens = text.split_whitespace();
    let last = tokens.next_back();
    last.is_some_and(is_folio) && text.split_whitespace().count() >= 2
}

/// Whether a line could be a heading by its text alone.
fn is_candidate_text(text: &str) -> bool {
    let words = text.split_whitespace().count();
    let chars = text.chars().count();
    let letters = text.chars().filter(|ch| ch.is_alphabetic()).count();
    if words == 0 || words > MAX_WORDS || !(2..=MAX_CHARS).contains(&chars) || letters < 2 {
        return false;
    }
    if letters * 10 < chars * 4 {
        return false;
    }
    let trimmed = text.trim_end();
    if trimmed.ends_with([',', ';', ':']) {
        return false;
    }
    // "term: a definition that runs on" is a glossary entry, not a heading.
    if words > 10 && trimmed.contains(": ") {
        return false;
    }
    if !looks_like_words(trimmed) || looks_like_formula(trimmed) {
        return false;
    }
    // Four-part numbers (6.5.8.2) number clauses and definitions, not headings.
    if dotted_depth(trimmed).is_some_and(|dots| dots >= MAX_DOTS) {
        return false;
    }
    // A full stop ends a sentence, not a heading, unless it follows a number.
    !(trimmed.ends_with('.') && words > 6)
}

/// Operators, unbalanced brackets, or a short lowercase scrap: what the OCR
/// of a formula or a figure label leaves, never a heading.
fn looks_like_formula(text: &str) -> bool {
    if text.contains(['+', '=', '×', '∑', '∫', '<', '>']) {
        return true;
    }
    let close = text.matches(')').count();
    let open = text.matches('(').count();
    if close > open {
        return true;
    }
    let lowercase_start = text
        .chars()
        .find(|ch| ch.is_alphabetic())
        .is_some_and(char::is_lowercase);
    lowercase_start && text.split_whitespace().count() <= 3
}

/// Whether most of the text's tokens are words: letters with a vowel, or
/// numbers. OCR of a figure or a formula reads as scraps like `Bj` or
/// `y a2`, and a heading is never that.
fn looks_like_words(text: &str) -> bool {
    let tokens: Vec<&str> = text
        .split_whitespace()
        .map(|token| token.trim_matches(|ch: char| !ch.is_alphanumeric()))
        .filter(|token| !token.is_empty())
        .collect();
    let wordlike = tokens
        .iter()
        .filter(|token| {
            let letters = token.chars().filter(|ch| ch.is_alphabetic()).count();
            let vowel = token
                .chars()
                .any(|ch| "aeiouyAEIOUYäöüéèàáíóúÄÖÜ".contains(ch));
            (letters >= 2 && vowel)
                || ((2..=4).contains(&letters) && token.chars().all(char::is_uppercase))
                || (letters == 0 && token.chars().all(|ch| ch.is_ascii_digit() || ch == '.'))
        })
        .count();
    let longest = tokens
        .iter()
        .map(|token| token.chars().filter(|ch| ch.is_alphabetic()).count())
        .max()
        .unwrap_or(0);
    longest >= 3 && wordlike * 4 >= tokens.len() * 3
}

fn tidy(text: &str) -> String {
    let text: String = text.chars().filter(|ch| !ch.is_control()).collect();
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    // Trailing dot leaders and the folio they lead to belong to a contents
    // page, not to the title.
    let text = text.trim_end_matches(['.', '…', ' ']);
    text.to_owned()
}

/// Read pages and reduce each to its summary. `complete` is false when the
/// time budget ended the scan early.
pub fn scan(
    snapshot: &DocumentSnapshot,
    pages: &[PageZero],
    furniture: &FurnitureIndex,
    bounds: &Bounds,
) -> (Vec<PageSummary>, bool) {
    let mut summaries = Vec::with_capacity(pages.len());
    let mut complete = true;
    for_pages(
        pages,
        bounds.threads,
        || crate::commands::text::PageState::new(false),
        |state, page, _| {
            let lines = super::read_page(snapshot, state, page)?;
            Ok(summarize_page(page.0 as usize, &lines, furniture))
        },
        |_, page, outcome, _| match outcome {
            PageOutcome::Done(summary) => {
                summaries.push(summary);
                ControlFlow::Continue(())
            }
            PageOutcome::Failed(_) => {
                summaries.push(PageSummary {
                    index: page.0 as usize,
                    ..PageSummary::default()
                });
                ControlFlow::Continue(())
            }
            PageOutcome::TimedOut => {
                complete = false;
                ControlFlow::Break(())
            }
        },
    );
    (summaries, complete)
}

/// The body text size: the size most characters are set in.
pub fn body_size(pages: &[PageSummary]) -> f64 {
    let mut merged: HashMap<i32, usize> = HashMap::new();
    for page in pages {
        for (size, chars) in &page.sizes {
            *merged.entry(*size).or_default() += chars;
        }
    }
    weighted_median(
        merged
            .into_iter()
            .map(|(size, chars)| (f64::from(size) / 2.0, chars))
            .collect(),
    )
}

/// The outline of a scanned document, or nothing when the evidence is thin.
pub fn build_outline(pages: &[PageSummary], total_pages: usize) -> Vec<InferredItem> {
    let body = body_size(pages);
    if body <= 0.0 || total_pages == 0 {
        return Vec::new();
    }
    let contents = printed_contents(pages, body);
    let mut candidates: Vec<(usize, Cand)> = Vec::new();
    for page in pages {
        let on_contents = contents.pages.contains(&page.index);
        let merged = merge_wrapped(&page.cands, body);
        let mut kept: Vec<Cand> = merged
            .into_iter()
            .filter(|cand| passes_gate(cand, body))
            .filter(|cand| !on_contents || is_contents_title(&cand.text))
            .collect();
        kept.sort_by(|a, b| b.size.total_cmp(&a.size));
        // A cover sets many lines large; one of them is its title.
        kept.truncate(if page.index == 0 { 1 } else { MAX_PER_PAGE });
        kept.sort_by(|a, b| a.top_fraction.total_cmp(&b.top_fraction));
        candidates.extend(kept.into_iter().map(|cand| (page.index, cand)));
    }
    let candidates = drop_running_heads(candidates);
    if candidates.len() < MIN_ENTRIES {
        return Vec::new();
    }
    let scored = cap_density(score_all(candidates, body, &contents.lines), total_pages);
    if scored.len() < MIN_ENTRIES || !reaches_far_enough(&scored, total_pages) {
        return Vec::new();
    }
    build_levels(scored)
}

/// Join the lines of a heading that wraps: consecutive lines, the same size
/// and weight, close together, one under the other.
fn merge_wrapped(cands: &[Cand], body: f64) -> Vec<Cand> {
    let mut out: Vec<Cand> = Vec::with_capacity(cands.len());
    for cand in cands {
        let joins = out.last().is_some_and(|last| {
            let same_set =
                (last.size - cand.size).abs() <= 0.04 * last.size && last.bold == cand.bold;
            let close = last.gap_below <= 0.9 * last.height;
            let stacked = cand.left < last.right && last.left < cand.right;
            let display = last.size >= body * MIN_SIZE_RATIO;
            same_set && close && stacked && display && cand.top_fraction > last.top_fraction
        });
        if joins && let Some(last) = out.last_mut() {
            last.text = format!("{} {}", last.text, cand.text);
            last.gap_below = cand.gap_below;
            last.left = last.left.min(cand.left);
            last.right = last.right.max(cand.right);
        } else {
            out.push(cand.clone());
        }
    }
    out
}

fn passes_gate(cand: &Cand, body: f64) -> bool {
    if cand.size >= body * MIN_SIZE_RATIO {
        return true;
    }
    cand.bold && cand.size >= body * MIN_BOLD_RATIO && has_chapter_pattern(&cand.text)
}

/// Candidates whose text, folios aside, repeats on several pages are running
/// heads that escaped the furniture pass, or repeated section names.
fn drop_running_heads(candidates: Vec<(usize, Cand)>) -> Vec<(usize, Cand)> {
    let mut pages_by_key: HashMap<String, Vec<usize>> = HashMap::new();
    for (page, cand) in &candidates {
        let pages = pages_by_key.entry(heading_key(&cand.text)).or_default();
        if !pages.contains(page) {
            pages.push(*page);
        }
    }
    candidates
        .into_iter()
        .filter(|(_, cand)| {
            pages_by_key
                .get(&heading_key(&cand.text))
                .is_none_or(|pages| pages.len() < RUNNING_HEADER_PAGES)
        })
        .collect()
}

/// A chapter heading keeps its number (`Chapter 3` is not `Chapter 4`), and
/// so does one that ends in a roman numeral (`Red Coast II`). Other text is
/// compared with page numbers stripped from its ends, but only when words
/// remain: `THE ART OF WAR 12` repeats, `Part 3` does not.
fn heading_key(text: &str) -> String {
    let lower = text.to_lowercase();
    if starts_with_chapter_word(text) {
        return lower;
    }
    let mut tokens: Vec<&str> = lower.split_whitespace().collect();
    let digits = |token: &&str| token.chars().all(|ch| ch.is_ascii_digit());
    while tokens.len() > 2 && tokens.last().is_some_and(digits) {
        tokens.pop();
    }
    while tokens.len() > 2 && tokens.first().is_some_and(digits) {
        tokens.remove(0);
    }
    tokens.join(" ")
}

fn score_all(
    candidates: Vec<(usize, Cand)>,
    body: f64,
    printed: &[String],
) -> Vec<(f64, usize, Cand)> {
    let numbers: Vec<Option<Vec<u32>>> = candidates
        .iter()
        .map(|(_, cand)| leading_number(&cand.text))
        .collect();
    let monotonic = monotonic_positions(&candidates, &numbers);
    candidates
        .into_iter()
        .enumerate()
        .map(|(at, (page, cand))| {
            let matched = printed
                .iter()
                .any(|line| printed_toc_matches(line, &cand.text));
            let score = score_candidate(&cand, body, numbers[at].is_some(), monotonic[at], matched);
            (score, page, cand)
        })
        .filter(|(score, _, _)| *score >= SCORE_THRESHOLD)
        .collect()
}

/// A document with more unnumbered headings than a quarter of its pages
/// (past a floor) is a specimen book, a catalogue or a noisy scan, not a
/// chaptered text: keep the best-scoring ones, in page order. Headings with
/// chapter-style numbering are evidence of structure and are not counted.
fn cap_density(
    mut scored: Vec<(f64, usize, Cand)>,
    total_pages: usize,
) -> Vec<(f64, usize, Cand)> {
    let allowed = (total_pages / MAX_PAGES_PER_ENTRY).max(MIN_ALLOWED);
    let mut plain: Vec<usize> = (0..scored.len())
        .filter(|at| !has_chapter_pattern(&scored[*at].2.text))
        .collect();
    if plain.len() <= allowed {
        return scored;
    }
    plain.sort_by(|a, b| scored[*b].0.total_cmp(&scored[*a].0));
    let mut drop = vec![false; scored.len()];
    for at in plain.into_iter().skip(allowed) {
        drop[at] = true;
    }
    let mut at = 0;
    scored.retain(|_| {
        at += 1;
        !drop[at - 1]
    });
    scored
}

fn reaches_far_enough(scored: &[(f64, usize, Cand)], total_pages: usize) -> bool {
    let first = scored.first().map_or(0, |entry| entry.1);
    let last = scored.last().map_or(0, |entry| entry.1);
    total_pages < MIN_PAGES_FOR_REACH_CHECK
        || (last - first) * 100 >= total_pages * MIN_REACH_PERCENT
}

/// Lege's `score_candidate`, without the detector's confidence and class.
pub fn score_candidate(
    cand: &Cand,
    body: f64,
    has_number: bool,
    monotonic: bool,
    printed_match: bool,
) -> f64 {
    let ratio = cand.size / body;
    let mut score = if ratio >= 1.6 {
        2.0
    } else if ratio >= 1.35 {
        1.5
    } else if ratio >= 1.15 {
        0.75
    } else {
        0.0
    };
    if cand.bold {
        score += 0.5;
    }
    if cand.top_fraction < HEADER_BAND_FRACTION {
        score -= 1.5;
    } else if cand.top_fraction <= 0.40 {
        score += 0.75;
    } else if cand.top_fraction <= 0.60 {
        score += 0.25;
    }
    if cand.gap_below >= cand.height * 3.0 {
        score += 1.0;
    } else if cand.gap_below >= cand.height * 1.5 {
        score += 0.5;
    }
    let words = cand.text.split_whitespace().count();
    if words <= 12 {
        score += 0.5;
    }
    if words > 20 {
        score -= 1.0;
    }
    if has_chapter_pattern(&cand.text) {
        score += 1.0;
    } else if has_number {
        score += 0.25;
    }
    if monotonic {
        score += 1.5;
    } else if has_number {
        score -= 1.0;
    }
    if is_heading_case(&cand.text) {
        score += 0.25;
    }
    if printed_match {
        score += 0.75;
    }
    score
}

/// Pages of printed contents and the lines on them.
#[derive(Debug, Default)]
struct PrintedContents {
    pages: Vec<usize>,
    lines: Vec<String>,
}

const CONTENTS_TITLES: &[&str] = &[
    "contents",
    "table of contents",
    "inhalt",
    "inhaltsverzeichnis",
    "sommaire",
    "table des matières",
    "indice",
    "índice",
    "contenido",
    "indice generale",
    "inhoud",
    "содержание",
    "оглавление",
];

fn is_contents_title(text: &str) -> bool {
    let lower = text.to_lowercase();
    let lower = lower.trim_matches(|ch: char| !ch.is_alphanumeric());
    CONTENTS_TITLES.contains(&lower)
}

/// The printed contents: the front pages that look like one, starting at a
/// page titled "Contents" and following while pages keep listing entries.
fn printed_contents(pages: &[PageSummary], body: f64) -> PrintedContents {
    let mut found = PrintedContents::default();
    let limit = TOC_WINDOW_PAGES.max(pages.len() / 5).min(pages.len());
    let mut in_toc = false;
    for page in &pages[..limit.min(pages.len())] {
        let titled = page
            .cands
            .iter()
            .any(|cand| is_contents_title(&cand.text) && cand.size >= body);
        let listing = page.numbered_lines >= TOC_LIKE_LINES;
        in_toc = (titled && (listing || !in_toc)) || (in_toc && listing);
        if !in_toc {
            continue;
        }
        found.pages.push(page.index);
        found
            .lines
            .extend(page.cands.iter().map(|cand| cand.text.clone()));
    }
    found
}

fn printed_toc_matches(line: &str, title: &str) -> bool {
    let normalise = |text: &str| {
        let mut words: Vec<String> = text
            .split_whitespace()
            .map(|word| {
                word.trim_matches(|ch: char| !ch.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|word| !word.is_empty())
            .collect();
        while words.last().is_some_and(|word| word.parse::<u32>().is_ok()) {
            words.pop();
        }
        words
    };
    let (line, title) = (normalise(line), normalise(title));
    if title.is_empty() || line.is_empty() {
        return false;
    }
    if line == title {
        return true;
    }
    let common = title.iter().filter(|word| line.contains(word)).count();
    common * 4 >= title.len() * 3
}

/// Whether `next` is the heading number that comes after `previous` in a
/// numbered document: the next sibling (`5.1` to `5.2`, skipping at most
/// [`MAX_NUMBER_STEP`]), a first child (`5` to `5.1`), or the next number
/// of an ancestor (`5.6` to `6`).
fn follows(previous: &[u32], next: &[u32]) -> bool {
    let (n, m) = (previous.len(), next.len());
    if m == n + 1 {
        return next[..n] == *previous && next[n] <= 1;
    }
    if m > n || m == 0 {
        return false;
    }
    let depth = m - 1;
    previous[..depth] == next[..depth]
        && next[depth] > previous[depth]
        && next[depth] - previous[depth] <= MAX_NUMBER_STEP
}

fn monotonic_positions(candidates: &[(usize, Cand)], numbers: &[Option<Vec<u32>>]) -> Vec<bool> {
    let mut order: Vec<usize> = (0..candidates.len())
        .filter(|at| numbers[*at].is_some())
        .collect();
    order.sort_by_key(|at| candidates[*at].0);
    let mut monotonic = vec![false; candidates.len()];
    let mut run: Vec<usize> = Vec::new();
    for at in order {
        let continues =
            run.last()
                .is_some_and(|previous| match (&numbers[*previous], &numbers[at]) {
                    (Some(before), Some(now)) => follows(before, now),
                    _ => false,
                });
        if !continues {
            flush_run(&mut run, &mut monotonic);
        }
        run.push(at);
    }
    flush_run(&mut run, &mut monotonic);
    monotonic
}

fn flush_run(run: &mut Vec<usize>, monotonic: &mut [bool]) {
    if run.len() >= MIN_NUMBER_RUN {
        for at in run.iter() {
            monotonic[*at] = true;
        }
    }
    run.clear();
}

const CHAPTER_WORDS: &[&str] = &[
    "chapter",
    "part",
    "book",
    "section",
    "appendix",
    "annex",
    "kapitel",
    "teil",
    "abschnitt",
    "anhang",
    "chapitre",
    "partie",
    "annexe",
    "capitolo",
    "capitulo",
    "capítulo",
    "parte",
    "hoofdstuk",
    "rozdzial",
    "rozdział",
    "глава",
    "часть",
];

fn first_token(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '§')
        .to_owned()
}

fn starts_with_chapter_word(text: &str) -> bool {
    let first = first_token(text);
    first.starts_with('§') || CHAPTER_WORDS.contains(&first.as_str())
}

/// Chapter words, `§`, a leading number (`3`, `3.2`, `IV`).
pub fn has_chapter_pattern(text: &str) -> bool {
    if starts_with_chapter_word(text) {
        return true;
    }
    let first = text.split_whitespace().next().unwrap_or_default();
    // `1)` and `a:` mark list items.
    if first.ends_with(')') || first.ends_with(':') {
        return false;
    }
    let first = first.trim_matches(|ch: char| !ch.is_alphanumeric());
    !first.is_empty() && (is_dotted_number(first) || roman_value(first).is_some())
}

fn is_dotted_number(token: &str) -> bool {
    let parts: Vec<&str> = token.split('.').collect();
    parts
        .iter()
        .all(|part| !part.is_empty() && part.len() <= 4 && part.chars().all(|c| c.is_ascii_digit()))
}

/// The number a heading opens with, as its parts: `Chapter 3` and `3 Methods`
/// are `[3]`, `3.2 Aims` is `[3, 2]`, `IV The Fall` is `[4]`. A list marker
/// (`1)`) is not one.
pub fn leading_number(text: &str) -> Option<Vec<u32>> {
    let lower = text.to_lowercase();
    let mut tokens = lower.split_whitespace();
    let mut first = tokens.next()?;
    let word = first.trim_matches(|ch: char| !ch.is_alphanumeric());
    if CHAPTER_WORDS.contains(&word) {
        first = tokens.next()?;
    }
    if first.ends_with(')') || first.ends_with(':') {
        return None;
    }
    let token = first.trim_matches(|ch: char| !ch.is_alphanumeric());
    if is_dotted_number(token) {
        let parts: Vec<u32> = token
            .split('.')
            .filter_map(|part| part.parse().ok())
            .collect();
        let major = *parts.first()?;
        return (major > 0 && major < 2000).then_some(parts);
    }
    roman_value(token).map(|value| vec![value])
}

fn is_heading_case(text: &str) -> bool {
    let letters: Vec<char> = text.chars().filter(|ch| ch.is_alphabetic()).collect();
    if letters.is_empty() {
        return false;
    }
    let upper = letters.iter().filter(|ch| ch.is_uppercase()).count();
    upper * 2 >= letters.len()
}

/// Nest the entries: a dotted number says its depth (`1.2.3` is level two),
/// else the size cluster does (largest is the top level).
fn build_levels(scored: Vec<(f64, usize, Cand)>) -> Vec<InferredItem> {
    let ranks = size_ranks(&scored);
    let mut depths: Vec<usize> = scored
        .iter()
        .zip(&ranks)
        .map(|((_, _, cand), rank)| dotted_depth(&cand.text).unwrap_or(*rank))
        .collect();
    let floor = depths.iter().copied().min().unwrap_or(0);
    let mut previous = 0usize;
    for (at, depth) in depths.iter_mut().enumerate() {
        *depth -= floor;
        if at == 0 {
            *depth = 0;
        }
        *depth = (*depth).min(previous + 1);
        previous = *depth;
    }
    scored
        .into_iter()
        .zip(depths)
        .take(MAX_ENTRIES)
        .map(|((_, page, cand), depth)| InferredItem {
            title: truncate_title(&cand.text),
            page: page as u32 + 1,
            depth: depth.min(MAX_RANK) as u16,
        })
        .collect()
}

/// The rank of each entry's size among the sizes that headings are set in,
/// largest first. Sizes within eight percent of one another are one size,
/// and a size only one heading uses (a cover title) is not a level of its
/// own: it ranks with the next size that is.
fn size_ranks(scored: &[(f64, usize, Cand)]) -> Vec<usize> {
    let mut sizes: Vec<f64> = scored.iter().map(|(_, _, cand)| cand.size).collect();
    sizes.sort_by(|a, b| b.total_cmp(a));
    let mut clusters: Vec<(f64, usize)> = Vec::new();
    for size in sizes {
        match clusters.last_mut() {
            Some((top, count)) if size >= *top * 0.92 => *count += 1,
            _ => clusters.push((size, 1)),
        }
    }
    let levels: Vec<f64> = clusters
        .iter()
        .filter(|(_, count)| *count >= 2)
        .map(|(top, _)| *top)
        .collect();
    scored
        .iter()
        .map(|(_, _, cand)| {
            levels
                .iter()
                .position(|top| cand.size >= top * 0.92)
                .unwrap_or(levels.len().saturating_sub(1))
                .min(MAX_RANK)
        })
        .collect()
}

fn dotted_depth(text: &str) -> Option<usize> {
    let first = text.split_whitespace().next()?;
    let first = first.trim_end_matches('.');
    (first.contains('.') && is_dotted_number(first)).then(|| first.matches('.').count())
}

fn truncate_title(text: &str) -> String {
    if text.chars().count() <= MAX_TITLE_CHARS {
        return text.to_owned();
    }
    let cut: String = text.chars().take(MAX_TITLE_CHARS).collect();
    match cut.rfind(' ') {
        Some(space) if space > MAX_TITLE_CHARS / 2 => cut[..space].to_owned(),
        _ => cut,
    }
}

/// A title for a document whose metadata has none: the largest, most
/// prominent line on the first pages, if it is clearly the one.
pub fn suggest_title(front: &[PageSummary]) -> Option<String> {
    let body = body_size(front);
    if body <= 0.0 {
        return None;
    }
    let mut ranked: Vec<(f64, String)> = Vec::new();
    for page in front {
        for cand in merge_wrapped(&page.cands, body) {
            if cand.size < body * 1.35 || !credible_title(&cand.text) {
                continue;
            }
            let position = if cand.top_fraction <= 0.55 { 1.0 } else { 0.0 };
            ranked.push(((cand.size / body).min(3.0) + position, cand.text));
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (best_score, best) = ranked.first()?.clone();
    let contested = ranked.get(1).is_some_and(|(score, text)| {
        best_score - score < 0.75 && text.to_lowercase() != best.to_lowercase()
    });
    (!contested).then(|| truncate_title(&best))
}

fn credible_title(text: &str) -> bool {
    let lower = text.to_lowercase();
    let words = text.split_whitespace().count();
    text.chars().count() >= 3
        && text.chars().count() <= 160
        && words <= 20
        && !matches!(lower.as_str(), "document" | "untitled" | "unknown")
        && !has_chapter_pattern(text)
        && !is_contents_title(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BODY: f64 = 10.0;

    fn cand(text: &str, size: f64) -> Cand {
        Cand {
            text: text.to_owned(),
            size,
            bold: false,
            height: size,
            top_fraction: 0.15,
            gap_below: size * 3.5,
            left: 72.0,
            right: 400.0,
        }
    }

    fn page_with(index: usize, cands: Vec<Cand>) -> PageSummary {
        PageSummary {
            index,
            sizes: HashMap::from([((BODY * 2.0) as i32, 2000)]),
            cands,
            numbered_lines: 0,
        }
    }

    fn doc(headings: &[(usize, &str, f64)], pages: usize) -> Vec<PageSummary> {
        (0..pages)
            .map(|index| {
                let cands = headings
                    .iter()
                    .filter(|(page, _, _)| *page == index)
                    .map(|(_, text, size)| cand(text, *size))
                    .collect();
                page_with(index, cands)
            })
            .collect()
    }

    fn titles(items: &[InferredItem]) -> Vec<&str> {
        items.iter().map(|item| item.title.as_str()).collect()
    }

    #[test]
    fn a_clean_chapter_book_gets_its_chapters() {
        let pages = doc(
            &[
                (3, "Chapter 1 The Beginning", 20.0),
                (30, "Chapter 2 The Middle", 20.0),
                (61, "Chapter 3 The End", 20.0),
            ],
            90,
        );
        let items = build_outline(&pages, 90);
        assert_eq!(
            titles(&items),
            [
                "Chapter 1 The Beginning",
                "Chapter 2 The Middle",
                "Chapter 3 The End"
            ]
        );
        assert_eq!(items[1].page, 31);
        assert!(items.iter().all(|item| item.depth == 0));
    }

    #[test]
    fn a_heading_repeated_on_every_page_is_a_running_head() {
        let heads: Vec<(usize, &str, f64)> = (0..30).map(|p| (p, "THE ART OF WAR", 14.0)).collect();
        assert!(build_outline(&doc(&heads, 30), 30).is_empty());
    }

    #[test]
    fn one_surviving_heading_produces_nothing() {
        let pages = doc(&[(5, "Chapter 1 Alone", 20.0)], 40);
        assert!(build_outline(&pages, 40).is_empty());
    }

    #[test]
    fn text_the_size_of_the_body_produces_nothing() {
        let pages = doc(&[(2, "Introduction", 10.0), (20, "Conclusion", 10.0)], 40);
        assert!(build_outline(&pages, 40).is_empty());
    }

    #[test]
    fn two_sizes_nest_one_level_deep() {
        let pages = doc(
            &[
                (2, "Part One", 24.0),
                (3, "A first section", 15.0),
                (20, "A second section", 15.0),
                (40, "Part Two", 24.0),
                (41, "A third section", 15.0),
            ],
            60,
        );
        let items = build_outline(&pages, 60);
        let depths: Vec<u16> = items.iter().map(|item| item.depth).collect();
        assert_eq!(depths, [0, 1, 1, 0, 1], "{items:?}");
    }

    #[test]
    fn dotted_numbers_nest_by_their_dots() {
        let mut pages = doc(
            &[
                (2, "1 Introduction", 14.0),
                (4, "1.1 Background", 14.0),
                (9, "1.2 Aims", 14.0),
                (15, "2 Method", 14.0),
                (18, "2.1 Data", 14.0),
                (20, "2.1.1 Sources", 14.0),
            ],
            24,
        );
        for page in &mut pages {
            for cand in &mut page.cands {
                cand.bold = true;
            }
        }
        let items = build_outline(&pages, 24);
        let depths: Vec<u16> = items.iter().map(|item| item.depth).collect();
        assert_eq!(depths, [0, 1, 1, 0, 1, 2], "{items:?}");
    }

    #[test]
    fn two_increasing_numbers_are_not_a_chapter_sequence() {
        let mut a = cand("12 Pages of notes", 12.0);
        a.top_fraction = 0.5;
        let numbers = [leading_number(&a.text), leading_number("14 more notes")];
        let monotonic = monotonic_positions(&[(1, a.clone()), (9, a)], &numbers);
        assert_eq!(monotonic, [false, false]);
    }

    #[test]
    fn three_close_numbers_in_order_are_one() {
        let c = cand("x", 12.0);
        let items: Vec<(usize, Cand)> = (0..3).map(|p| (p * 10, c.clone())).collect();
        let numbers = [Some(vec![1]), Some(vec![2]), Some(vec![3])];
        assert_eq!(monotonic_positions(&items, &numbers), [true, true, true]);
    }

    #[test]
    fn sections_follow_their_chapters_in_a_numbered_document() {
        assert!(follows(&[5], &[5, 1]));
        assert!(follows(&[5, 1], &[5, 2]));
        assert!(follows(&[5, 6], &[6]));
        assert!(follows(&[5, 6, 2], &[5, 7]));
        assert!(!follows(&[5, 2], &[5, 1]));
        assert!(!follows(&[5, 1], &[7, 1]));
        assert!(!follows(&[5], &[5, 4]));
    }

    #[test]
    fn a_number_set_off_by_a_tab_joins_its_title() {
        let line = |text: &str, left: f64, size: f64| Line {
            text: text.to_owned(),
            bbox: [left, 0.0, left + 40.0, 0.0],
            view: [left, 100.0, left + 40.0, 100.0 + size],
            size,
            bold: true,
            chars: text.len(),
        };
        let lines = vec![line("Conventions", 95.0, 12.0), line("5", 55.0, 12.0)];
        let joined = join_heading_numbers(lines);
        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].text, "5 Conventions");
        let stacked = vec![
            Line {
                view: [55.0, 100.0, 95.0, 112.0],
                ..line("Annex A", 55.0, 12.0)
            },
            Line {
                view: [55.0, 116.0, 95.0, 128.0],
                ..line("Arithmetic Coding", 55.0, 12.0)
            },
        ];
        assert_eq!(
            join_heading_numbers(stacked)[0].text,
            "Annex A Arithmetic Coding"
        );
        // Prose that starts with a number-like word is left alone.
        let prose = vec![
            line("I", 55.0, 12.0),
            line("went home and slept", 400.0, 12.0),
        ];
        assert_eq!(join_heading_numbers(prose).len(), 2);
    }

    #[test]
    fn a_book_of_display_type_keeps_only_its_best_headings() {
        let headings: Vec<(usize, String, f64)> = (0..400)
            .map(|page| {
                (
                    page,
                    format!("Specimen number {page}"),
                    14.0 + (page % 7) as f64,
                )
            })
            .collect();
        let borrowed: Vec<(usize, &str, f64)> = headings
            .iter()
            .map(|(p, t, s)| (*p, t.as_str(), *s))
            .collect();
        let items = build_outline(&doc(&borrowed, 400), 400);
        assert!(items.len() <= 400 / MAX_PAGES_PER_ENTRY, "{}", items.len());
    }

    #[test]
    fn headings_bunched_at_the_front_do_not_make_an_outline() {
        let pages = doc(
            &[
                (1, "Chapter 1 One", 20.0),
                (2, "Chapter 2 Two", 20.0),
                (3, "Chapter 3 Three", 20.0),
            ],
            100,
        );
        assert!(build_outline(&pages, 100).is_empty());
    }

    #[test]
    fn a_printed_contents_page_is_not_the_outline() {
        let mut pages = doc(
            &[
                (40, "Chapter 1 Real One", 20.0),
                (80, "Chapter 2 Real Two", 20.0),
            ],
            120,
        );
        // A contents page whose entries are set a little larger than the body.
        let mut toc = page_with(1, vec![cand("Contents", 20.0)]);
        for n in 0..10 {
            toc.cands
                .push(cand(&format!("Entry number {n} of the book"), 11.5));
        }
        toc.numbered_lines = 10;
        pages[1] = toc;
        let items = build_outline(&pages, 120);
        let found = titles(&items);
        assert!(found.contains(&"Chapter 1 Real One"), "{found:?}");
        assert!(
            !found.iter().any(|title| title.starts_with("Entry number")),
            "{found:?}"
        );
    }

    #[test]
    fn a_wrapped_heading_is_joined() {
        let mut first = cand("A Very Long Chapter Title That", 20.0);
        first.gap_below = 14.0;
        first.height = 20.0;
        let mut second = cand("Wraps Onto A Second Line", 20.0);
        second.top_fraction = 0.2;
        let merged = merge_wrapped(&[first, second], BODY);
        assert_eq!(merged.len(), 1);
        assert_eq!(
            merged[0].text,
            "A Very Long Chapter Title That Wraps Onto A Second Line"
        );
    }

    #[test]
    fn chapter_numbers_parse_in_arabic_and_roman_forms() {
        assert_eq!(leading_number("Chapter 12 Title"), Some(vec![12]));
        assert_eq!(leading_number("3.2 Aims"), Some(vec![3, 2]));
        assert_eq!(leading_number("IV The Fall"), Some(vec![4]));
        assert_eq!(leading_number("1) A list item"), None);
        assert_eq!(leading_number("Plain words"), None);
        assert!(has_chapter_pattern("Kapitel Eins"));
        assert!(has_chapter_pattern("§ 4 Haftung"));
        assert!(!has_chapter_pattern("Plain words"));
    }

    #[test]
    fn sentences_and_fragments_are_not_headings() {
        assert!(!is_candidate_text(
            "This is a sentence that runs a little long, doesn't it."
        ));
        assert!(!is_candidate_text("and then it went on,"));
        assert!(!is_candidate_text("123 456 789"));
        assert!(is_candidate_text("1. Introduction"));
        assert!(is_candidate_text("Results and discussion"));
    }

    #[test]
    fn titles_are_truncated_at_a_word_boundary() {
        let long = "word ".repeat(40);
        let cut = truncate_title(long.trim());
        assert!(cut.chars().count() <= MAX_TITLE_CHARS);
        assert!(cut.ends_with("word"));
    }

    #[test]
    fn printed_contents_lines_match_titles_by_their_words() {
        assert!(printed_toc_matches(
            "The Great Flood ........ 14",
            "The Great Flood"
        ));
        assert!(!printed_toc_matches(
            "Something else entirely",
            "The Great Flood"
        ));
    }

    #[test]
    fn a_clear_cover_title_is_suggested_and_a_contested_one_is_not() {
        let front = vec![page_with(
            0,
            vec![cand("A Short History of Printing", 30.0)],
        )];
        assert_eq!(
            suggest_title(&front).as_deref(),
            Some("A Short History of Printing")
        );
        let rival = vec![page_with(
            0,
            vec![
                cand("A Short History of Printing", 30.0),
                cand("Another Equal Title", 29.0),
            ],
        )];
        assert_eq!(suggest_title(&rival), None);
        let chapter = vec![page_with(0, vec![cand("Chapter 1 Opening", 30.0)])];
        assert_eq!(suggest_title(&chapter), None);
    }
}
