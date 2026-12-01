//! Page layout regions from Lege's book layout model.
//!
//! The model is RF-DETR-S trained on book pages, exported with a head that
//! maps its classes onto PP-DocLayout's 23 class ids so it runs through
//! lege-gpu's `LayoutDetector` (Lege-ecosystem
//! `lege-process/models/layout-rfdetr-s.md`). It emits eleven of those ids;
//! they are reported here under the book names it was trained with. It has no
//! table-of-contents, reference or formula class: such regions come out as
//! `text`. Detection follows what Lege does with the model today
//! (`lege-process/core/engine_impl.rs`): decode at confidence 0.20 with
//! class-aware NMS, then Lege's second, cross-class NMS pass. Two steps are
//! added: a box mostly inside a stronger box of the same label is dropped
//! (the model often reports a caption both whole and in its two lines), and
//! running heads, page numbers and footers are read first or last by where
//! they sit, not among the columns. The rest is put in reading order with
//! lege-ocr's band-and-column ordering, the one Lege's document pipeline uses.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use image::RgbImage;
use lege_gpu::vision::{LayoutConfig, LayoutDetection, LayoutDetector};

/// Below this the decoder drops a detection; Lege's own threshold.
pub const DEFAULT_MIN_CONFIDENCE: f32 = 0.20;
/// Same-class boxes overlapping more than this are one region.
const CLASS_IOU: f32 = 0.50;
/// A box of another class overlapping a stronger one more than this, and
/// scoring under 90 % of it, is dropped.
const CROSS_CLASS_IOU: f32 = 0.50;
/// A box with at least this share of its area inside a stronger box of the
/// same label is a part of that region, reported twice.
const CONTAINED: f32 = 0.85;

/// The model's name, for reports.
pub const MODEL_NAME: &str = "RF-DETR-S (Lege book layout v2)";

/// The labels the model can emit, in the order of the tool documentation.
pub const LABELS: &[&str] = &[
    "text",
    "heading",
    "caption",
    "footnote",
    "table",
    "figure",
    "marginalia",
    "ornament",
    "running-header",
    "running-footer",
    "page-number",
];

/// The label for a PP-DocLayout class name, as the model was trained to use
/// it. A class this model does not emit keeps its PP-DocLayout name.
pub fn label_for(class_name: &'static str) -> &'static str {
    match class_name {
        "text" => "text",
        "paragraph_title" => "heading",
        "header" => "running-header",
        "footer" => "running-footer",
        "number" => "page-number",
        "footnote" => "footnote",
        "image" => "figure",
        "figure_title" => "caption",
        "table" => "table",
        "aside_text" => "marginalia",
        "header_image" => "ornament",
        other => other,
    }
}

/// Page furniture: repeated on every page, not part of the running text.
pub fn is_furniture(label: &str) -> bool {
    matches!(label, "running-header" | "running-footer" | "page-number")
}

/// Regions with no text of their own to read: pictures.
pub fn is_picture(label: &str) -> bool {
    matches!(label, "figure" | "ornament")
}

/// One detected region, in pixels of the image it was found on.
#[derive(Debug, Clone)]
pub struct Detection {
    pub label: &'static str,
    pub confidence: f32,
    /// `[x0, y0, x1, y1]`, origin top left, y down.
    pub bbox: [f32; 4],
}

pub struct LayoutEngine {
    detector: Mutex<LayoutDetector>,
    model: PathBuf,
}

impl std::fmt::Debug for LayoutEngine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LayoutEngine")
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl LayoutEngine {
    /// Load the model and compile it on lege-gpu's shared device.
    pub fn load(model: &Path) -> Result<Self> {
        let config = LayoutConfig {
            model_path: model.to_path_buf(),
            confidence_threshold: DEFAULT_MIN_CONFIDENCE,
            iou_threshold: CLASS_IOU,
            max_detections: 300,
        };
        let detector = LayoutDetector::new(config)
            .with_context(|| format!("loading layout model {}", model.display()))?;
        Ok(Self {
            detector: Mutex::new(detector),
            model: model.to_path_buf(),
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model
    }

    /// The regions of a page image at or above `min_confidence`, in reading
    /// order, and how long the model took (not counting a wait for another
    /// page's turn on the GPU).
    pub fn detect(
        &self,
        image: &RgbImage,
        min_confidence: f32,
    ) -> Result<(Vec<Detection>, std::time::Duration)> {
        let (raw, took) = {
            let detector = self
                .detector
                .lock()
                .map_err(|_| anyhow::anyhow!("layout detector lock poisoned"))?;
            let started = std::time::Instant::now();
            let raw = detector
                .detect_rgb(image)
                .context("layout inference failed")?;
            (raw, started.elapsed())
        };
        let (width, height) = (image.width() as f32, image.height() as f32);
        let candidates = raw
            .into_iter()
            .filter(|found| found.confidence >= min_confidence)
            .filter_map(|found| clamp_detection(found, width, height))
            .collect();
        let kept = drop_contained(two_pass_nms(candidates));
        Ok((reading_order(kept, image.width(), image.height()), took))
    }
}

fn clamp_detection(found: LayoutDetection, width: f32, height: f32) -> Option<Detection> {
    let [x0, y0, x1, y1] = found.bbox;
    let (x0, x1) = (x0.min(x1).clamp(0.0, width), x0.max(x1).clamp(0.0, width));
    let (y0, y1) = (y0.min(y1).clamp(0.0, height), y0.max(y1).clamp(0.0, height));
    if x1 - x0 < 1.0 || y1 - y0 < 1.0 {
        return None;
    }
    Some(Detection {
        label: label_for(found.class_name),
        confidence: found.confidence,
        bbox: [x0, y0, x1, y1],
    })
}

/// Lege's two NMS passes (`lege-process/core/nms.rs`): per class, then
/// across classes, a weaker box under a stronger one of another class.
fn two_pass_nms(mut detections: Vec<Detection>) -> Vec<Detection> {
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut per_class: Vec<Detection> = Vec::with_capacity(detections.len());
    for detection in detections {
        let overlapped = per_class.iter().any(|kept| {
            kept.label == detection.label && iou(kept.bbox, detection.bbox) > CLASS_IOU
        });
        if !overlapped {
            per_class.push(detection);
        }
    }
    let mut kept: Vec<Detection> = Vec::with_capacity(per_class.len());
    for detection in per_class {
        let suppressed = kept.iter().any(|stronger| {
            stronger.label != detection.label
                && iou(stronger.bbox, detection.bbox) > CROSS_CLASS_IOU
                && detection.confidence < stronger.confidence * 0.9
        });
        if !suppressed {
            kept.push(detection);
        }
    }
    kept
}

/// Drop a box that lies mostly inside a stronger one of the same label.
fn drop_contained(detections: Vec<Detection>) -> Vec<Detection> {
    let mut kept: Vec<Detection> = Vec::with_capacity(detections.len());
    for detection in detections {
        let [x0, y0, x1, y1] = detection.bbox;
        let area = (x1 - x0) * (y1 - y0);
        let inside = kept.iter().any(|stronger| {
            stronger.label == detection.label
                && intersection(stronger.bbox, detection.bbox) >= CONTAINED * area
        });
        if !inside {
            kept.push(detection);
        }
    }
    kept
}

fn intersection(a: [f32; 4], b: [f32; 4]) -> f32 {
    let inter_w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let inter_h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    inter_w * inter_h
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let inter_w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let inter_h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = inter_w * inter_h;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Order labelled pixel boxes (origin top left) for reading. Page furniture
/// in the upper half of the page comes first and in the lower half last,
/// each top to bottom; the rest is read in bands split by full-width boxes,
/// and inside a band column by column, left to right.
pub fn order_pixel_boxes(
    boxes: &[([f32; 4], &str)],
    page_width: u32,
    page_height: u32,
) -> Vec<usize> {
    let middle = page_height as f32 / 2.0;
    let mut head = Vec::new();
    let mut body = Vec::new();
    let mut foot = Vec::new();
    for (index, (bbox, label)) in boxes.iter().enumerate() {
        let upper = (bbox[1] + bbox[3]) / 2.0 < middle;
        match (is_furniture(label), upper) {
            (true, true) => head.push(index),
            (true, false) => foot.push(index),
            (false, _) => body.push(index),
        }
    }
    let by_position = |a: &usize, b: &usize| {
        let (pa, pb) = (boxes[*a].0, boxes[*b].0);
        pa[1].total_cmp(&pb[1]).then(pa[0].total_cmp(&pb[0]))
    };
    head.sort_by(by_position);
    foot.sort_by(by_position);
    let body_boxes: Vec<[u32; 4]> = body
        .iter()
        .map(|&index| boxes[index].0.map(|edge| edge.max(0.0).round() as u32))
        .collect();
    let body_order = lege_ocr::reading_order::order_bboxes(&body_boxes, page_width.max(1));
    head.into_iter()
        .chain(
            body_order
                .into_iter()
                .filter_map(|at| body.get(at).copied()),
        )
        .chain(foot)
        .collect()
}

fn reading_order(detections: Vec<Detection>, page_width: u32, page_height: u32) -> Vec<Detection> {
    let boxes: Vec<([f32; 4], &str)> = detections.iter().map(|d| (d.bbox, d.label)).collect();
    let order = order_pixel_boxes(&boxes, page_width, page_height);
    let mut slots: Vec<Option<Detection>> = detections.into_iter().map(Some).collect();
    order
        .into_iter()
        .filter_map(|index| slots.get_mut(index).and_then(Option::take))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(label: &'static str, confidence: f32, bbox: [f32; 4]) -> Detection {
        Detection {
            label,
            confidence,
            bbox,
        }
    }

    #[test]
    fn every_class_the_model_emits_has_a_book_label() {
        for class in [
            "text",
            "paragraph_title",
            "header",
            "footer",
            "number",
            "footnote",
            "image",
            "figure_title",
            "table",
            "aside_text",
            "header_image",
        ] {
            assert!(LABELS.contains(&label_for(class)), "{class}");
        }
        assert_eq!(label_for("formula"), "formula");
    }

    #[test]
    fn nms_keeps_one_of_a_class_and_drops_a_weak_box_of_another_class() {
        let kept = two_pass_nms(vec![
            found("text", 0.9, [0.0, 0.0, 100.0, 100.0]),
            found("text", 0.8, [2.0, 2.0, 100.0, 100.0]),
            found("table", 0.5, [0.0, 0.0, 98.0, 100.0]),
            found("table", 0.7, [200.0, 0.0, 300.0, 100.0]),
        ]);
        let labels: Vec<_> = kept.iter().map(|d| (d.label, d.confidence)).collect();
        assert_eq!(labels, vec![("text", 0.9), ("table", 0.7)]);
    }

    #[test]
    fn two_columns_under_a_title_read_title_then_left_then_right() {
        let ordered = reading_order(
            vec![
                found("page-number", 0.8, [40.0, 1350.0, 80.0, 1380.0]),
                found("text", 0.9, [520.0, 200.0, 950.0, 900.0]),
                found("text", 0.9, [50.0, 200.0, 480.0, 900.0]),
                found("heading", 0.9, [50.0, 50.0, 950.0, 120.0]),
                found("running-header", 0.9, [300.0, 10.0, 700.0, 30.0]),
            ],
            1000,
            1400,
        );
        let labels: Vec<_> = ordered
            .iter()
            .map(|d| (d.label, d.bbox[0] as u32))
            .collect();
        assert_eq!(
            labels,
            vec![
                ("running-header", 300),
                ("heading", 50),
                ("text", 50),
                ("text", 520),
                ("page-number", 40)
            ]
        );
    }

    #[test]
    fn a_caption_reported_whole_and_in_parts_is_kept_whole() {
        let kept = drop_contained(vec![
            found("caption", 0.63, [100.0, 100.0, 900.0, 160.0]),
            found("caption", 0.45, [110.0, 100.0, 700.0, 130.0]),
            found("text", 0.40, [110.0, 100.0, 700.0, 130.0]),
        ]);
        let labels: Vec<_> = kept.iter().map(|d| (d.label, d.confidence)).collect();
        assert_eq!(labels, vec![("caption", 0.63), ("text", 0.40)]);
    }
}
