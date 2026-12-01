//! `pdf_text layout=regions`: a page's words (native or OCR) grouped into
//! its layout regions, the regions in reading order.
//!
//! After Lege's document pipeline (`lege-document-ocr` `layout.rs`,
//! `group_native_words` and `group_ocr_lines`): a word belongs to the smallest
//! region that holds its centre. Two things differ. Words outside every
//! region are not dropped or lumped together: they are grouped into blocks
//! with the `blocks` layout's heuristic and read in place as `unlabelled`
//! regions. And nothing is removed: running heads, footers and page numbers
//! are kept and marked `furniture`, and the text inside figures is kept, so
//! the caller decides what to skip.
//!
//! Assignment and ordering happen in page pixels (origin top left, the page
//! as displayed), so a rotated page reads the way it looks.

use exprim::page_ir::{Matrix, Point};

use crate::commands::text::{group_blocks, physical_text, union_boxes};
use crate::views::round2;
use crate::views::text::{RegionView, WordView};

use super::layout::{Detection, is_furniture, is_picture, order_pixel_boxes};

/// A detected region already mapped to PDF points.
#[derive(Debug, Clone)]
pub struct PdfRegion {
    pub label: &'static str,
    pub confidence: f32,
    /// `[x0, y0, x1, y1]` in PDF points, origin bottom left.
    pub bbox: [f64; 4],
}

/// The label of text that falls in no detected region.
pub const UNLABELLED: &str = "unlabelled";

/// Group `words` into `regions` and return them in reading order. `device`
/// maps PDF points to the page as displayed, `page_size` (width, height)
/// pixels.
pub fn group(
    regions: &[PdfRegion],
    words: Vec<WordView>,
    device: Matrix,
    page_size: (u32, u32),
) -> Vec<RegionView> {
    let pixel_boxes: Vec<[f64; 4]> = regions
        .iter()
        .map(|region| to_pixels(region.bbox, device))
        .collect();
    let mut members: Vec<Vec<WordView>> = vec![Vec::new(); regions.len()];
    let mut unassigned = Vec::new();
    for word in words {
        let [x0, y0, x1, y1] = to_pixels(word.bbox, device);
        match smallest_containing(&pixel_boxes, (x0 + x1) / 2.0, (y0 + y1) / 2.0) {
            Some(index) => members[index].push(word),
            None => unassigned.push(word),
        }
    }

    let mut out: Vec<(RegionView, [f64; 4])> = Vec::new();
    for ((region, words), pixels) in regions.iter().zip(members).zip(&pixel_boxes) {
        // An empty text region is a detection with nothing to read; a
        // picture or a table without words is still worth knowing about.
        if words.is_empty() && !(is_picture(region.label) || region.label == "table") {
            continue;
        }
        let text = region_text(region.label, words);
        out.push((
            RegionView {
                label: region.label,
                confidence: Some(f64::from((region.confidence * 1000.0).round()) / 1000.0),
                bbox: region.bbox,
                furniture: is_furniture(region.label),
                text,
            },
            *pixels,
        ));
    }
    for block in group_blocks(unassigned) {
        out.push((
            RegionView {
                label: UNLABELLED,
                confidence: None,
                bbox: block.bbox,
                furniture: false,
                text: block.text,
            },
            to_pixels(block.bbox, device),
        ));
    }

    let out = out
        .into_iter()
        .map(|(view, pixels)| (view, pixels.map(|edge| edge as f32)))
        .collect();
    in_reading_order(out, page_size)
}

/// A region's words as text: a table keeps its columns on a character grid;
/// anything else reads as the `blocks` layout reads it.
fn region_text(label: &str, words: Vec<WordView>) -> String {
    if words.is_empty() {
        return String::new();
    }
    if label == "table" {
        return physical_text(words).trim_end().to_owned();
    }
    group_blocks(words)
        .into_iter()
        .map(|block| block.text)
        .collect::<Vec<_>>()
        .join("\n")
}

fn smallest_containing(boxes: &[[f64; 4]], x: f64, y: f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (index, [x0, y0, x1, y1]) in boxes.iter().copied().enumerate() {
        if x < x0 || x > x1 || y < y0 || y > y1 {
            continue;
        }
        let area = (x1 - x0) * (y1 - y0);
        if best.is_none_or(|(_, least)| area < least) {
            best = Some((index, area));
        }
    }
    best.map(|(index, _)| index)
}

/// A PDF box as the axis-aligned pixel box that covers it.
pub fn to_pixels(bbox: [f64; 4], device: Matrix) -> [f64; 4] {
    let corners = [
        (bbox[0], bbox[1]),
        (bbox[2], bbox[1]),
        (bbox[0], bbox[3]),
        (bbox[2], bbox[3]),
    ];
    let points = corners.map(|(x, y)| device.apply(Point { x, y }));
    union_boxes(points.iter().map(|p| [p.x, p.y, p.x, p.y]))
}

/// OCR lines (text and box on the raster OCR read) grouped into the regions
/// detected on that same raster, in reading order there. A line belongs to
/// the smallest region holding its centre and keeps the engine's line order;
/// consecutive lines outside every region form one `unlabelled` region.
/// `to_pdf` maps a raster box to PDF points for the reported boxes.
pub fn group_ocr_lines(
    found: &[Detection],
    lines: &[(String, [u32; 4])],
    to_pdf: impl Fn([u32; 4]) -> [f64; 4],
    raster_size: (u32, u32),
) -> Vec<RegionView> {
    let pixel_boxes: Vec<[f64; 4]> = found.iter().map(|d| d.bbox.map(f64::from)).collect();
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); found.len()];
    // Runs of lines outside every region, in engine order.
    let mut loose: Vec<Vec<usize>> = Vec::new();
    let mut previous_loose = false;
    for (index, (_, bbox)) in lines.iter().enumerate() {
        let centre_x = f64::from(bbox[0] + bbox[2]) / 2.0;
        let centre_y = f64::from(bbox[1] + bbox[3]) / 2.0;
        let Some(region) = smallest_containing(&pixel_boxes, centre_x, centre_y) else {
            match loose.last_mut() {
                Some(run) if previous_loose => run.push(index),
                _ => loose.push(vec![index]),
            }
            previous_loose = true;
            continue;
        };
        members[region].push(index);
        previous_loose = false;
    }

    let line_box = |indices: &[usize]| -> [u32; 4] {
        indices.iter().fold([u32::MAX, u32::MAX, 0, 0], |acc, &i| {
            let b = lines[i].1;
            [
                acc[0].min(b[0]),
                acc[1].min(b[1]),
                acc[2].max(b[2]),
                acc[3].max(b[3]),
            ]
        })
    };
    let joined = |indices: &[usize]| -> String {
        indices
            .iter()
            .map(|&i| lines[i].0.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    };
    let mut out: Vec<(RegionView, [f32; 4])> = Vec::new();
    for ((detection, indices), pixels) in found.iter().zip(&members).zip(&pixel_boxes) {
        if indices.is_empty() && !(is_picture(detection.label) || detection.label == "table") {
            continue;
        }
        out.push((
            RegionView {
                label: detection.label,
                confidence: Some(f64::from((detection.confidence * 1000.0).round()) / 1000.0),
                bbox: to_pdf(pixels.map(|edge| edge.max(0.0).round() as u32)),
                furniture: is_furniture(detection.label),
                text: joined(indices),
            },
            detection.bbox,
        ));
    }
    for run in &loose {
        let bbox = line_box(run);
        out.push((
            RegionView {
                label: UNLABELLED,
                confidence: None,
                bbox: to_pdf(bbox),
                furniture: false,
                text: joined(run),
            },
            bbox.map(|edge| edge as f32),
        ));
    }
    in_reading_order(out, raster_size)
}

fn in_reading_order(out: Vec<(RegionView, [f32; 4])>, page_size: (u32, u32)) -> Vec<RegionView> {
    let boxes: Vec<([f32; 4], &str)> = out
        .iter()
        .map(|(view, pixels)| (*pixels, view.label))
        .collect();
    let order = order_pixel_boxes(&boxes, page_size.0, page_size.1);
    let mut slots: Vec<Option<RegionView>> = out.into_iter().map(|(view, _)| Some(view)).collect();
    order
        .into_iter()
        .filter_map(|index| slots.get_mut(index).and_then(Option::take))
        .collect()
}

/// A region's text as it is written in the `regions` layout: every region
/// but plain text under a `[label]` line, figures and tables with their box
/// so they can be cropped.
pub fn region_block(region: &RegionView) -> String {
    let mut out = String::new();
    if region.label != "text" && region.label != UNLABELLED {
        out.push('[');
        out.push_str(region.label);
        if is_picture(region.label) || region.label == "table" {
            let [x0, y0, x1, y1] = region.bbox.map(round2);
            out.push_str(&format!(" {x0},{y0},{x1},{y1}"));
        }
        out.push_str("]\n");
    }
    out.push_str(&region.text);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, x: f64, y: f64) -> WordView {
        WordView {
            text: text.to_owned(),
            bbox: [x, y, x + 20.0, y + 10.0],
            first_char: 0,
            char_count: text.len(),
            continued: false,
        }
    }

    /// An upright US Letter page at 1 pixel per point.
    fn upright() -> Matrix {
        Matrix {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: -1.0,
            e: 0.0,
            f: 792.0,
        }
    }

    #[test]
    fn words_go_to_their_region_and_the_rest_reads_in_place() {
        let regions = vec![
            PdfRegion {
                label: "running-header",
                confidence: 0.9,
                bbox: [50.0, 740.0, 560.0, 770.0],
            },
            PdfRegion {
                label: "heading",
                confidence: 0.8,
                bbox: [50.0, 600.0, 560.0, 640.0],
            },
        ];
        let words = vec![
            word("Body", 60.0, 400.0),
            word("Title", 60.0, 610.0),
            word("Header", 60.0, 750.0),
        ];
        let grouped = group(&regions, words, upright(), (612, 792));
        let labels: Vec<_> = grouped.iter().map(|r| r.label).collect();
        assert_eq!(labels, vec!["running-header", "heading", UNLABELLED]);
        assert!(grouped[0].furniture);
        assert_eq!(grouped[1].text, "Title");
        assert_eq!(grouped[2].text, "Body");
        assert_eq!(region_block(&grouped[1]), "[heading]\nTitle");
    }

    #[test]
    fn ocr_lines_keep_their_order_and_loose_lines_form_one_region() {
        let found = vec![Detection {
            label: "footnote",
            confidence: 0.8,
            bbox: [0.0, 900.0, 1000.0, 1000.0],
        }];
        let lines = vec![
            ("first body line".to_owned(), [10, 100, 900, 130]),
            ("second body line".to_owned(), [10, 140, 900, 170]),
            ("1 A footnote.".to_owned(), [10, 920, 500, 950]),
        ];
        let identity = |b: [u32; 4]| b.map(f64::from);
        let grouped = group_ocr_lines(&found, &lines, identity, (1000, 1000));
        let got: Vec<_> = grouped.iter().map(|r| (r.label, r.text.as_str())).collect();
        assert_eq!(
            got,
            vec![
                (UNLABELLED, "first body line\nsecond body line"),
                ("footnote", "1 A footnote.")
            ]
        );
    }

    #[test]
    fn an_empty_figure_is_kept_with_its_box_and_an_empty_text_region_is_not() {
        let regions = vec![
            PdfRegion {
                label: "figure",
                confidence: 0.95,
                bbox: [100.0, 300.0, 400.0, 500.0],
            },
            PdfRegion {
                label: "text",
                confidence: 0.5,
                bbox: [100.0, 100.0, 400.0, 200.0],
            },
        ];
        let grouped = group(&regions, Vec::new(), upright(), (612, 792));
        assert_eq!(grouped.len(), 1);
        assert_eq!(region_block(&grouped[0]), "[figure 100,300,400,500]\n");
    }
}
