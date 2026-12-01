//! The recognizer copes with about a degree of skew; sideways, upside-down or steeper pages come back
//! as noise. The raster is turned upright for recognition and every box is mapped back onto the page
//! as scanned, where the text layer and the glyph dictionary expect it.
//!
//! Ported from Lege-ecosystem `lege-process/ocr/orient.rs` (531af070), for grey rasters, with the
//! skew threshold chosen per engine ([`skew_min_degrees`]) and the pre-OCR step
//! ([`straighten_for_ocr`]) added.

use image::GrayImage;
use lege_ocr::types::OcrLineResult;

use crate::straighten::{PageFrame, detect_frame_of_pixels};

// Below this the recognizer loses nothing from the tilt, and resampling costs sharpness.
pub const OCR_SKEW_MIN_DEG: f64 = 0.75;
// Never: WinRT OCR reads tilted lines itself, and levelling them first did not
// help it (see `skew_min_degrees`).
pub const WINOCR_SKEW_MIN_DEG: f64 = f64::INFINITY;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Upright {
    frame: PageFrame,
    canvas_w: u32,
    canvas_h: u32,
    ox: f64,
    oy: f64,
}

impl Upright {
    #[cfg(test)]
    pub fn of(frame: &PageFrame, width: u32, height: u32) -> Option<Self> {
        Self::with_skew_min(frame, width, height, OCR_SKEW_MIN_DEG)
    }

    /// As [`Self::of`], leaving a skew under `skew_min_deg` degrees in place.
    pub fn with_skew_min(
        frame: &PageFrame,
        width: u32,
        height: u32,
        skew_min_deg: f64,
    ) -> Option<Self> {
        let mut frame = frame.resized(width, height);
        if frame.skew.abs().to_degrees() < skew_min_deg {
            frame.skew = 0.0;
        }
        if frame.is_identity() || width == 0 || height == 0 {
            return None;
        }
        let (x0, y0, x1, y1) = frame.upright_bounds();
        Some(Self {
            frame,
            canvas_w: ((x1 - x0).ceil() as u32).max(1),
            canvas_h: ((y1 - y0).ceil() as u32).max(1),
            ox: -x0,
            oy: -y0,
        })
    }

    pub fn frame(&self) -> &PageFrame {
        &self.frame
    }

    #[cfg(test)]
    pub fn canvas_size(&self) -> (u32, u32) {
        (self.canvas_w, self.canvas_h)
    }

    #[cfg(test)]
    pub fn to_canvas(self, x: f64, y: f64) -> (f64, f64) {
        let (ux, uy) = self.frame.to_upright(x, y);
        (ux + self.ox, uy + self.oy)
    }

    pub fn to_page(self, x: f64, y: f64) -> (f64, f64) {
        self.frame.to_scanned(x - self.ox, y - self.oy)
    }

    #[cfg(test)]
    pub fn rect_to_canvas(&self, rect: [u32; 4]) -> [u32; 4] {
        bounds_of(
            rect,
            |x, y| self.to_canvas(x, y),
            self.canvas_w,
            self.canvas_h,
        )
    }

    pub fn rect_to_page(&self, rect: [u32; 4]) -> [u32; 4] {
        bounds_of(
            rect,
            |x, y| self.to_page(x, y),
            self.frame.width,
            self.frame.height,
        )
    }

    pub fn resample(&self, pixels: &[u8], width: u32, height: u32, channels: usize) -> Vec<u8> {
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (self.canvas_w as usize, self.canvas_h as usize);
        let mut out = vec![255u8; cw * ch * channels];
        if pixels.len() < w * h * channels || w == 0 || h == 0 {
            return out;
        }
        let (ax, ay) = self.frame.scanned_direction(1.0, 0.0);
        let exact = self.frame.skew == 0.0;
        for cy in 0..ch {
            let (sx0, sy0) = self.to_page(0.5, cy as f64 + 0.5);
            let (sx0, sy0) = (sx0 - 0.5, sy0 - 0.5);
            let row = &mut out[cy * cw * channels..(cy + 1) * cw * channels];
            for cx in 0..cw {
                let sx = sx0 + cx as f64 * ax;
                let sy = sy0 + cy_step(cx, ay);
                let dst = &mut row[cx * channels..(cx + 1) * channels];
                if exact {
                    sample_nearest(pixels, (w, h), (sx, sy), dst);
                } else {
                    sample_bilinear(pixels, (w, h), (sx, sy), dst);
                }
            }
        }
        out
    }

    pub fn gray(&self, image: &GrayImage) -> Option<GrayImage> {
        let pixels = self.resample(image.as_raw(), image.width(), image.height(), 1);
        GrayImage::from_raw(self.canvas_w, self.canvas_h, pixels)
    }

    // Word boxes stay relative to their line box, which becomes the box covering the mapped words.
    pub fn lines_to_page(&self, lines: &mut [OcrLineResult]) {
        for line in lines.iter_mut() {
            let [lx, ly, _, _] = line.bbox_highres;
            let words: Vec<[u32; 4]> = line
                .words
                .iter()
                .map(|word| {
                    let [x1, y1, x2, y2] = word.bbox_crop_local;
                    self.rect_to_page([
                        x1.saturating_add(lx),
                        y1.saturating_add(ly),
                        x2.saturating_add(lx),
                        y2.saturating_add(ly),
                    ])
                })
                .collect();
            let line_box = if words.is_empty() {
                self.rect_to_page(line.bbox_highres)
            } else {
                words.iter().fold(words[0], |u, b| {
                    [
                        u[0].min(b[0]),
                        u[1].min(b[1]),
                        u[2].max(b[2]),
                        u[3].max(b[3]),
                    ]
                })
            };
            line.bbox_highres = line_box;
            for (word, b) in line.words.iter_mut().zip(words) {
                word.bbox_crop_local = [
                    b[0] - line_box[0],
                    b[1] - line_box[1],
                    b[2] - line_box[0],
                    b[3] - line_box[1],
                ];
            }
        }
    }
}

#[inline]
fn cy_step(cx: usize, ay: f64) -> f64 {
    cx as f64 * ay
}

#[inline]
// Pixel-centre coordinates; dst keeps its value off the raster.
fn sample_nearest(pixels: &[u8], (w, h): (usize, usize), (sx, sy): (f64, f64), dst: &mut [u8]) {
    let channels = dst.len();
    let (x, y) = (sx.round() as i64, sy.round() as i64);
    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
        let src = (y as usize * w + x as usize) * channels;
        dst.copy_from_slice(&pixels[src..src + channels]);
    }
}

#[inline]
// Pixel-centre coordinates; white beyond the edges; dst keeps its value a pixel or more off the raster.
fn sample_bilinear(pixels: &[u8], (w, h): (usize, usize), (sx, sy): (f64, f64), dst: &mut [u8]) {
    let channels = dst.len();
    let (fx, fy) = (sx.floor(), sy.floor());
    let (tx, ty) = (sx - fx, sy - fy);
    let (x0, y0) = (fx as i64, fy as i64);
    if x0 < -1 || y0 < -1 || x0 >= w as i64 || y0 >= h as i64 {
        return;
    }
    let at = |x: i64, y: i64, c: usize| -> f64 {
        if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
            255.0
        } else {
            pixels[(y as usize * w + x as usize) * channels + c] as f64
        }
    };
    for (c, d) in dst.iter_mut().enumerate() {
        let top = at(x0, y0, c) * (1.0 - tx) + at(x0 + 1, y0, c) * tx;
        let bottom = at(x0, y0 + 1, c) * (1.0 - tx) + at(x0 + 1, y0 + 1, c) * tx;
        *d = (top * (1.0 - ty) + bottom * ty).round().clamp(0.0, 255.0) as u8;
    }
}

fn bounds_of(
    rect: [u32; 4],
    map: impl Fn(f64, f64) -> (f64, f64),
    max_w: u32,
    max_h: u32,
) -> [u32; 4] {
    let [x1, y1, x2, y2] = rect.map(|v| v as f64);
    let corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)].map(|(x, y)| map(x, y));
    let (mut bx0, mut by0, mut bx1, mut by1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (x, y) in corners {
        bx0 = bx0.min(x);
        by0 = by0.min(y);
        bx1 = bx1.max(x);
        by1 = by1.max(y);
    }
    let clamp = |v: f64, max: u32| v.round().clamp(0.0, max as f64) as u32;
    [
        clamp(bx0, max_w),
        clamp(by0, max_h),
        clamp(bx1, max_w),
        clamp(by1, max_h),
    ]
}

/// Below this tilt `engine` reads a scan as well as a levelled one, so the
/// raster is not resampled for it.
///
/// WinRT OCR (`winocr`) reads a scan tilted 3-8 degrees as well as the level
/// page and still most of one tilted 30, and levelling the raster first gained
/// nothing (2026-12-01, one book page: word similarity 0.988 tilted 8 degrees,
/// 0.982 levelled); but it returns nothing for a page turned a quarter and
/// noise for one upside down, so for it only quarter turns are corrected.
/// Other engines take the threshold Lege measured for its recognizers.
pub fn skew_min_degrees(engine: &str) -> f64 {
    match engine {
        "winocr" => WINOCR_SKEW_MIN_DEG,
        _ => OCR_SKEW_MIN_DEG,
    }
}

/// A page raster made ready for OCR: the frame its text was found in and,
/// when that frame is not upright enough for the engine, the upright raster
/// to recognise instead.
#[derive(Debug)]
pub struct OcrRaster {
    /// The frame detected on the page, before any threshold.
    pub frame: PageFrame,
    upright: Option<(Upright, GrayImage)>,
}

/// Find how the text of `image` sits and, if it is turned or tilted more than
/// `skew_min_deg`, turn it upright. `dpi` is the raster's resolution; it only
/// tunes speck removal in the component analysis.
pub fn straighten_for_ocr(image: &GrayImage, dpi: f64, skew_min_deg: f64) -> OcrRaster {
    let (width, height) = image.dimensions();
    let dpi = dpi.round().clamp(72.0, 1200.0) as i32;
    let frame = detect_frame_of_pixels(image.as_raw(), width as usize, height as usize, dpi);
    let upright = Upright::with_skew_min(&frame, width, height, skew_min_deg)
        .and_then(|upright| upright.gray(image).map(|turned| (upright, turned)));
    OcrRaster { frame, upright }
}

impl OcrRaster {
    /// The raster to recognise: the upright one, or `original` when the page
    /// needed nothing.
    pub fn image<'a>(&'a self, original: &'a GrayImage) -> &'a GrayImage {
        self.upright.as_ref().map_or(original, |(_, turned)| turned)
    }

    /// The correction applied: quarter turns clockwise and the skew levelled
    /// (zero when it was under the threshold), or `None` when the raster was
    /// recognised as it is.
    pub fn applied(&self) -> Option<PageFrame> {
        self.upright.as_ref().map(|(upright, _)| *upright.frame())
    }

    /// Map lines recognised on [`Self::image`] back onto the original raster.
    pub fn lines_to_page(&self, lines: &mut [OcrLineResult]) {
        if let Some((upright, _)) = &self.upright {
            upright.lines_to_page(lines);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use lege_ocr::types::OcrWord;

    fn frame(w: u32, h: u32, turns: u8, skew_deg: f64) -> PageFrame {
        PageFrame {
            width: w,
            height: h,
            turns,
            skew: skew_deg.to_radians(),
        }
    }

    #[test]
    fn level_pages_need_nothing() {
        assert!(Upright::of(&frame(100, 80, 0, 0.0), 100, 80).is_none());
        assert!(Upright::of(&frame(100, 80, 0, 0.5), 100, 80).is_none());
        assert!(Upright::of(&frame(100, 80, 1, 0.0), 100, 80).is_some());
        assert!(Upright::of(&frame(100, 80, 0, 3.0), 100, 80).is_some());
    }

    #[test]
    fn a_quarter_turn_copies_pixels_exactly() {
        let pixels = [10u8, 20, 30, 40, 50, 60, 70, 80];
        let up = Upright::of(&frame(4, 2, 1, 0.0), 4, 2).unwrap();
        assert_eq!(up.canvas_size(), (2, 4));
        let out = up.resample(&pixels, 4, 2, 1);
        assert_eq!(out, vec![50, 10, 60, 20, 70, 30, 80, 40]);
        let (x, y) = up.to_page(0.5, 0.5);
        assert!((x - 0.5).abs() < 1e-9 && (y - 1.5).abs() < 1e-9);
    }

    #[test]
    fn a_skewed_raster_is_resampled_onto_a_larger_canvas() {
        let (w, h) = (40u32, 30u32);
        let mut pixels = vec![255u8; (w * h) as usize];
        for x in 5..35 {
            pixels[(15 * w + x) as usize] = 0;
        }
        let up = Upright::of(&frame(w, h, 0, 10.0), w, h).unwrap();
        let (cw, ch) = up.canvas_size();
        assert!(cw > w && ch > h);
        let out = up.resample(&pixels, w, h, 1);
        assert_eq!(out.len(), (cw * ch) as usize);
        assert!(out.iter().any(|&v| v < 128));
        assert_eq!(out[0], 255);
        assert_eq!(out[(cw * ch - 1) as usize], 255);
        let c = up.rect_to_canvas([5, 15, 35, 16]);
        let back = up.rect_to_page(c);
        assert!(
            back[0] <= 6 && back[2] >= 34 && back[1] <= 15 && back[3] >= 16,
            "{back:?}"
        );
    }

    #[test]
    fn recognized_lines_come_back_onto_the_page() {
        let up = Upright::of(&frame(100, 60, 1, 0.0), 100, 60).unwrap();
        let mut lines = vec![OcrLineResult {
            text: "ab".into(),
            confidence: None,
            words: vec![
                OcrWord {
                    text: "a".into(),
                    bbox_crop_local: [0, 0, 10, 8],
                    confidence: None,
                },
                OcrWord {
                    text: "b".into(),
                    bbox_crop_local: [12, 0, 22, 8],
                    confidence: None,
                },
            ],
            bbox_highres: [5, 3, 27, 11],
        }];
        up.lines_to_page(&mut lines);
        let line = &lines[0];
        assert_eq!(line.bbox_highres, [3, 33, 11, 55]);
        let a = line.words[0].bbox_crop_local;
        let b = line.words[1].bbox_crop_local;
        assert_eq!(a, [0, 12, 8, 22]);
        assert_eq!(b, [0, 0, 8, 10]);
    }

    /// Scans made from a rendered page of text, turned and tilted, and the
    /// OCR path that reads them.
    mod scans {
        use std::sync::Arc;

        use exprim::document::{DocumentLimits, DocumentSnapshot};
        use exprim::render_cpu::{CpuBackend, CpuBackendOptions};
        use exprim::source::OwnedBytesSource;
        use exprim::test_support::builder::PdfBuilder;
        use image::GrayImage;

        use super::super::{OCR_SKEW_MIN_DEG, Upright, straighten_for_ocr};
        use crate::commands::text::{OcrMode, TextLayout, TextRequest, text_pages};
        use crate::pages::PageZero;
        use crate::straighten::PageFrame;

        const DPI: f64 = 200.0;
        const WORDS: [&str; 12] = [
            "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dogs", "while", "seven",
            "zebras", "watch",
        ];

        fn open(bytes: Vec<u8>) -> Arc<DocumentSnapshot> {
            let source = Arc::new(OwnedBytesSource::new(bytes));
            Arc::new(DocumentSnapshot::open(source, DocumentLimits::default()).unwrap())
        }

        /// A letter page of 34 lines of 11pt Helvetica prose.
        fn text_page() -> Vec<u8> {
            let mut content = String::from("BT /F1 11 Tf 14 TL 72 740 Td\n");
            for line in 0..34 {
                let words: Vec<&str> = (0..9).map(|i| WORDS[(line * 5 + i * 7) % 12]).collect();
                content.push_str(&format!("({}) Tj T*\n", words.join(" ")));
            }
            content.push_str("ET");
            let mut builder = PdfBuilder::new();
            builder.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
            builder.add_object(
                2,
                "<</Type/Pages/Kids[3 0 R]/Count 1/MediaBox[0 0 612 792]>>",
            );
            builder.add_object(
                3,
                "<</Type/Page/Parent 2 0 R/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            );
            builder.add_stream(4, "", content.as_bytes());
            builder.add_object(5, "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>");
            builder.finish_classic_xref("/Root 1 0 R");
            builder.into_bytes()
        }

        fn render(bytes: Vec<u8>) -> GrayImage {
            let snapshot = open(bytes);
            let compiler = crate::commands::page_compiler(false, true);
            let backend = CpuBackend::new(CpuBackendOptions::default());
            crate::commands::render::render_gray_for_ocr(
                &snapshot,
                &compiler,
                PageZero(0),
                DPI,
                0,
                &backend,
            )
            .unwrap()
            .0
        }

        /// `image` as a scanner would see it turned `turns` quarter turns
        /// anticlockwise (so it needs `turns` clockwise) and tilted by
        /// `tilt_deg`, lines descending to the right when positive.
        fn scanned(image: &GrayImage, turns: u8, tilt_deg: f64) -> GrayImage {
            let (width, height) = image.dimensions();
            let frame = PageFrame {
                width,
                height,
                turns: (4 - turns) % 4,
                skew: 0.0,
            };
            let turned = match Upright::with_skew_min(&frame, width, height, 0.0) {
                Some(upright) => upright.gray(image).unwrap(),
                None => image.clone(),
            };
            let (width, height) = turned.dimensions();
            let tilt = PageFrame {
                width,
                height,
                turns: 0,
                skew: -tilt_deg.to_radians(),
            };
            match Upright::with_skew_min(&tilt, width, height, 0.0) {
                Some(upright) => upright.gray(&turned).unwrap(),
                None => turned,
            }
        }

        /// One page holding `image` at [`DPI`], as a scanner writes it.
        fn image_pdf(image: &GrayImage) -> Vec<u8> {
            let (width, height) = image.dimensions();
            let w = f64::from(width) * 72.0 / DPI;
            let h = f64::from(height) * 72.0 / DPI;
            let mut builder = PdfBuilder::new();
            builder.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
            builder.add_object(
                2,
                &format!("<</Type/Pages/Kids[3 0 R]/Count 1/MediaBox[0 0 {w:.2} {h:.2}]>>"),
            );
            builder.add_object(
                3,
                "<</Type/Page/Parent 2 0 R/Contents 4 0 R/Resources<</XObject<</Im 5 0 R>>>>>>",
            );
            let content = format!("q {w:.2} 0 0 {h:.2} 0 0 cm /Im Do Q");
            builder.add_stream(4, "", content.as_bytes());
            let dict = format!(
                "/Type/XObject/Subtype/Image/Width {width}/Height {height}/BitsPerComponent 8/ColorSpace/DeviceGray"
            );
            builder.add_stream(5, &dict, image.as_raw());
            builder.finish_classic_xref("/Root 1 0 R");
            builder.into_bytes()
        }

        #[test]
        fn a_rendered_page_is_found_turned_and_tilted() {
            let page = render(text_page());
            let level = straighten_for_ocr(&page, DPI, OCR_SKEW_MIN_DEG);
            assert_eq!((level.frame.turns, level.frame.skew), (0, 0.0));
            assert!(level.applied().is_none());
            for (turns, tilt) in [
                (1u8, 0.0),
                (2, 0.0),
                (3, 0.0),
                (0, 3.0),
                (0, -2.0),
                (1, 4.0),
            ] {
                let scan = scanned(&page, turns, tilt);
                let raster = straighten_for_ocr(&scan, DPI, OCR_SKEW_MIN_DEG);
                assert_eq!(raster.frame.turns, turns, "turned {turns}, tilted {tilt}");
                let found = raster.frame.skew.to_degrees();
                assert!((found - tilt).abs() < 0.2, "tilted {tilt}: found {found}");
                assert_eq!(raster.applied().map(|frame| frame.turns), Some(turns));
                // A tilt the engine reads as it stands is left alone.
                let kept = straighten_for_ocr(&scan, DPI, f64::INFINITY);
                assert_eq!(kept.applied().is_some(), turns != 0);
            }
        }

        #[test]
        fn a_sideways_scan_reads_by_ocr_with_its_boxes_on_the_page() {
            if lege_ocr::engine::default_engine().name() == "unavailable" {
                return;
            }
            let scan = scanned(&render(text_page()), 1, 0.0);
            let (scan_w, scan_h) = scan.dimensions();
            let snapshot = open(image_pdf(&scan));
            let request = TextRequest {
                layout: TextLayout::Words,
                bbox: None,
                options: exprim::text::TextPageOptions::default(),
                ocr: OcrMode::Always,
                ocr_language: "eng",
                bounds: crate::Bounds::default(),
                max_chars: 0,
                start_char: 0,
                dewarp: crate::vision::DewarpMode::Never,
                furnish: None,
            };
            let result = text_pages(&snapshot, Some("1"), &request).unwrap();
            let data = &result["pages"][0]["data"];
            assert_eq!(
                data["provenance"]["ocr_frame"]["quarter_turns"], 1,
                "{data}"
            );
            let text = data["text"].as_str().unwrap().to_ascii_lowercase();
            let found = WORDS.iter().filter(|word| text.contains(*word)).count();
            assert!(found >= 10, "{text}");
            // Boxes are on the page as it lies: inside it, and a turned word
            // is taller than it is wide.
            let page_w = f64::from(scan_w) * 72.0 / DPI;
            let page_h = f64::from(scan_h) * 72.0 / DPI;
            for word in data["words"].as_array().unwrap() {
                let b: Vec<f64> = word["bbox"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_f64().unwrap())
                    .collect();
                assert!(b[0] >= -1.0 && b[1] >= -1.0, "{word}");
                assert!(b[2] <= page_w + 1.0 && b[3] <= page_h + 1.0, "{word}");
                if word["text"].as_str().unwrap().len() >= 5 {
                    assert!(b[3] - b[1] > b[2] - b[0], "{word}");
                }
            }
        }
    }
}
