//! Styled text lines of one page: what the furniture and outline heuristics
//! look at. A line is a run of words on one baseline with no wide gap in it,
//! carrying the font size and weight the page text itself does not report.

use exprim::content::SemanticPage;
use exprim::page_ir::Rect;
use exprim::text::TextPage;

/// A gap wider than this many font sizes ends a line: it separates columns,
/// table cells, a running head from its folio, a title from its leader dots.
const GAP_EM: f64 = 1.5;
/// A gap also has to be this many times the page's usual gap between words
/// to end a line: an OCR text layer stretches each word to the scan's glyph
/// boxes, and the spaces between its words are far wider than the type.
const GAP_MEDIAN: f64 = 3.0;
/// Words closer than this fraction of the font size vertically share a row.
const ROW_TOLERANCE: f64 = 0.35;
/// Share of a line's characters that must be bold for the line to be bold.
const BOLD_SHARE: f64 = 0.6;

#[derive(Debug, Clone)]
pub struct Line {
    pub text: String,
    /// `[x0, y0, x1, y1]` in the page's text space (origin bottom left).
    pub bbox: [f64; 4],
    /// The same box as displayed: `[left, top, right, bottom]`, measured in
    /// points from the top left corner of the rotated page.
    pub view: [f64; 4],
    /// Effective font size in points: the run's size times the matrix scale.
    pub size: f64,
    pub bold: bool,
    /// Characters that are not whitespace.
    pub chars: usize,
}

impl Line {
    /// Distance of the line's top edge from the top of the displayed page.
    pub fn top(&self) -> f64 {
        self.view[1]
    }

    pub fn bottom(&self) -> f64 {
        self.view[3]
    }

    pub fn height(&self) -> f64 {
        (self.view[3] - self.view[1]).max(0.0)
    }

    pub fn center_y(&self) -> f64 {
        (self.view[1] + self.view[3]) * 0.5
    }

    pub fn overlaps_horizontally(&self, other: &Line) -> bool {
        self.view[0] < other.view[2] && other.view[0] < self.view[2]
    }
}

/// The lines of one page and the size it is displayed at.
#[derive(Debug, Clone, Default)]
pub struct PageLines {
    pub width: f64,
    pub height: f64,
    /// The size most of the page's text is set in.
    pub body_size: f64,
    pub lines: Vec<Line>,
}

/// Maps user-space boxes to the displayed page (origin top left, y down).
#[derive(Debug, Clone, Copy)]
struct Frame {
    crop: Rect,
    rotate: u16,
}

impl Frame {
    fn size(&self) -> (f64, f64) {
        let (w, h) = (self.crop.x1 - self.crop.x0, self.crop.y1 - self.crop.y0);
        if self.rotate % 180 == 90 {
            (h, w)
        } else {
            (w, h)
        }
    }

    /// Display coordinates (x right, y down from the top) of a user point.
    fn point(&self, x: f64, y: f64) -> (f64, f64) {
        let c = self.crop;
        let (up_x, up_y) = match self.rotate {
            90 => (y - c.y0, c.x1 - x),
            180 => (c.x1 - x, c.y1 - y),
            270 => (c.y1 - y, x - c.x0),
            _ => (x - c.x0, y - c.y0),
        };
        let (_, height) = self.size();
        (up_x, height - up_y)
    }

    fn view(&self, bbox: [f64; 4]) -> [f64; 4] {
        let a = self.point(bbox[0], bbox[1]);
        let b = self.point(bbox[2], bbox[3]);
        [a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1)]
    }
}

struct StyledWord {
    text: String,
    bbox: [f64; 4],
    size: f64,
    bold: bool,
    chars: usize,
}

/// Whether a PDF font name says the face is bold. A subset prefix
/// (`ABCDEF+`) is ignored.
pub fn is_bold_name(name: &[u8]) -> bool {
    let name = String::from_utf8_lossy(name).to_ascii_lowercase();
    let name = name.rsplit('+').next().unwrap_or_default();
    ["bold", "black", "heavy", "semibold", "demi", "extrabold"]
        .iter()
        .any(|word| name.contains(word))
        || name.ends_with("-bd")
        || name.ends_with(",bd")
}

fn style_words(page: &SemanticPage, text_page: &TextPage) -> Vec<StyledWord> {
    let chars = text_page.chars();
    let mut out = Vec::new();
    for word in text_page.words() {
        let text = word.text.trim().to_owned();
        if text.is_empty() || word.bbox.x1 <= word.bbox.x0 || word.bbox.y1 <= word.bbox.y0 {
            continue;
        }
        let Some(info) = chars.get(word.first_char) else {
            continue;
        };
        let Some(run) = page.text_runs.get(info.text_object.index()) else {
            continue;
        };
        let m = info.matrix;
        let scale = (m.a * m.d - m.b * m.c).abs().sqrt();
        let size = run.font_size.abs() * if scale > 0.0 { scale } else { 1.0 };
        if !size.is_finite() || size <= 0.0 {
            continue;
        }
        let bold = page
            .fonts
            .get(run.font.index())
            .is_some_and(|font| is_bold_name(&font.base_font))
            || run.render_mode == 2;
        out.push(StyledWord {
            chars: text.chars().filter(|c| !c.is_whitespace()).count(),
            text,
            bbox: [word.bbox.x0, word.bbox.y0, word.bbox.x1, word.bbox.y1],
            size,
            bold,
        });
    }
    out
}

/// The lines of a page, top to bottom, left to right within a row.
pub fn page_lines(page: &SemanticPage, text_page: &TextPage) -> PageLines {
    let frame = Frame {
        crop: page.bounds.crop,
        rotate: page.bounds.rotate,
    };
    let mut words = style_words(page, text_page);
    words.sort_by(|a, b| {
        let (ay, by) = ((a.bbox[1] + a.bbox[3]), (b.bbox[1] + b.bbox[3]));
        by.total_cmp(&ay).then(a.bbox[0].total_cmp(&b.bbox[0]))
    });
    let mut rows: Vec<Vec<StyledWord>> = Vec::new();
    for word in words {
        let cy = (word.bbox[1] + word.bbox[3]) * 0.5;
        let joins = rows.last().is_some_and(|row| {
            let first = &row[0];
            let row_cy = (first.bbox[1] + first.bbox[3]) * 0.5;
            (row_cy - cy).abs() <= ROW_TOLERANCE * word.size.min(first.size)
        });
        if joins && let Some(row) = rows.last_mut() {
            row.push(word);
        } else {
            rows.push(vec![word]);
        }
    }
    for row in &mut rows {
        row.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
    }
    let usual = usual_gap(&rows);
    let mut lines = Vec::new();
    for row in rows {
        split_row(row, usual, &mut lines);
    }
    for line in &mut lines {
        line.view = frame.view(line.bbox);
    }
    // Reading order for the heuristics: top to bottom, then left to right.
    lines.sort_by(|a, b| {
        a.center_y()
            .total_cmp(&b.center_y())
            .then(a.view[0].total_cmp(&b.view[0]))
    });
    let (width, height) = frame.size();
    let body_size = weighted_median(
        lines
            .iter()
            .map(|line| (line.size, line.chars.max(1)))
            .collect(),
    );
    PageLines {
        width,
        height,
        body_size,
        lines,
    }
}

/// The median gap between neighbouring words of a row, over the page.
fn usual_gap(rows: &[Vec<StyledWord>]) -> f64 {
    let mut gaps: Vec<f64> = rows
        .iter()
        .flat_map(|row| row.windows(2).map(|pair| pair[1].bbox[0] - pair[0].bbox[2]))
        .filter(|gap| *gap > 0.0)
        .collect();
    gaps.sort_by(f64::total_cmp);
    gaps.get(gaps.len() / 2).copied().unwrap_or(0.0)
}

fn split_row(row: Vec<StyledWord>, usual: f64, lines: &mut Vec<Line>) {
    let mut current: Vec<StyledWord> = Vec::new();
    for word in row {
        let breaks = current.last().is_some_and(|last| {
            let gap = word.bbox[0] - last.bbox[2];
            gap > GAP_EM * word.size.min(last.size) && gap > GAP_MEDIAN * usual
        });
        if breaks {
            lines.push(finish(std::mem::take(&mut current)));
        }
        current.push(word);
    }
    if !current.is_empty() {
        lines.push(finish(current));
    }
}

fn finish(words: Vec<StyledWord>) -> Line {
    let text = words
        .iter()
        .map(|word| word.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let mut bbox = words[0].bbox;
    let mut chars = 0usize;
    let mut bold_chars = 0usize;
    let mut sizes: Vec<(f64, usize)> = Vec::with_capacity(words.len());
    for word in &words {
        bbox[0] = bbox[0].min(word.bbox[0]);
        bbox[1] = bbox[1].min(word.bbox[1]);
        bbox[2] = bbox[2].max(word.bbox[2]);
        bbox[3] = bbox[3].max(word.bbox[3]);
        chars += word.chars;
        if word.bold {
            bold_chars += word.chars;
        }
        sizes.push((word.size, word.chars.max(1)));
    }
    Line {
        text,
        bbox,
        view: bbox,
        size: weighted_median(sizes),
        bold: chars > 0 && bold_chars as f64 >= BOLD_SHARE * chars as f64,
        chars,
    }
}

/// The value at which half of the total weight lies below.
pub fn weighted_median(mut values: Vec<(f64, usize)>) -> f64 {
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: usize = values.iter().map(|value| value.1).sum();
    let mut seen = 0usize;
    for (value, weight) in &values {
        seen += weight;
        if seen * 2 >= total {
            return *value;
        }
    }
    values.last().map_or(0.0, |value| value.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bold_is_read_from_the_font_name() {
        assert!(is_bold_name(b"ABCDEF+Garamond-Bold"));
        assert!(is_bold_name(b"Helvetica-BoldOblique"));
        assert!(is_bold_name(b"MinionPro-Semibold"));
        assert!(!is_bold_name(b"Times-Roman"));
        assert!(!is_bold_name(b""));
    }

    #[test]
    fn the_weighted_median_follows_the_characters() {
        let sizes = vec![(24.0, 10), (10.0, 400), (12.0, 20)];
        assert_eq!(weighted_median(sizes), 10.0);
        assert_eq!(weighted_median(Vec::new()), 0.0);
    }
}
