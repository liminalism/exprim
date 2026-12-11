//! The desktop window for print review.
//!
//! The window owns no review state of its own: it borrows the actions and
//! readouts exposed by [`Review`] and draws them. Everything that decides what
//! a finding means, or what a preview contains, lives in `review.rs`; this
//! module only routes button presses and clicks to it and paints the result.

use crate::review::{Preview, Review, ReviewView};
use liminalkit::prelude::*;
use liminalkit::raster::ScaleFilter;
use liminalkit::text::BreakMode;
use liminalkit::ui::ButtonStyle;

const LATIN: FaceId = FaceId(0);

fn fonts() -> crate::Result<&'static FontSet> {
    static FONTS: std::sync::OnceLock<Option<FontSet>> = std::sync::OnceLock::new();
    FONTS
        .get_or_init(|| {
            let face = Face::from_bytes(include_bytes!("../fonts/NotoSans-Regular.ttf"))?;
            let mut fonts = FontSet::new();
            fonts.add_owned(std::sync::Arc::new(face));
            Some(fonts)
        })
        .as_ref()
        .ok_or_else(|| "bundled font could not be opened".into())
}

const INK: u32 = 0x182027;
const MUTED: u32 = 0x68727b;
const LINE: u32 = 0xd7d8d4;
const PAPER: u32 = 0xfaf9f5;
const CANVAS: u32 = 0xf4f3ef;
const PREVIEW_BACKDROP: u32 = 0x101418;
const FINDING_BOX_COLOR: u32 = 0xf59e0b;
const CROSSHAIR_COLOR: u32 = 0xe63946;

/// One user action offered by the toolbar.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    PreviousFinding,
    NextFinding,
    PreviousPage,
    NextPage,
    Rules,
    Proof,
    Sim,
    Plate,
    Tac,
    Gamut,
    Export,
}

const ACTIONS: [(&str, Action); 11] = [
    ("PREV F", Action::PreviousFinding),
    ("NEXT F", Action::NextFinding),
    ("PREV P", Action::PreviousPage),
    ("NEXT P", Action::NextPage),
    ("RULES", Action::Rules),
    ("PROOF", Action::Proof),
    ("SIM", Action::Sim),
    ("PLATE", Action::Plate),
    ("TAC", Action::Tac),
    ("GAMUT", Action::Gamut),
    ("EXPORT", Action::Export),
];

/// The window's only state: the review it acts on.
struct Window {
    review: Review,
}

/// Open the review window and run it until the user closes it.
pub(crate) fn show(review: Review) -> Result<(), Box<dyn std::error::Error>> {
    let title = review.title.clone();
    App::new(Window { review }, fonts()?)
        .theme(theme())
        .run(WindowConfig::new(title.as_str(), 1100.0, 720.0).min_size(900.0, 480.0))?;
    Ok(())
}

impl Screen for Window {
    fn on_file_drop(&mut self, path: std::path::PathBuf) {
        if let Err(error) = self.review.load_profile(&path) {
            self.review.status = error.to_string();
        }
    }

    fn draw(&mut self, ui: &mut Ui<'_>, _ctx: &mut Context) {
        // Finished renders are only ever applied here, on the UI thread.
        self.review.poll();
        ui.painter.clear(CANVAS);
        let bounds = ui.painter.bounds();
        let outer = Insets::uniform(16).scaled(ui.scale).apply(bounds);
        let panel = ui.flat_panel(outer, PAPER, LINE, true);
        let rows = vstack(
            panel,
            ui.px(10),
            &[
                Length::Px(ui.px(32)),
                Length::Px(ui.px(28)),
                Length::FILL,
                Length::Px(ui.px(22)),
            ],
        );
        let header = slice(&rows, 0);
        let toolbar = slice(&rows, 1);
        let content = slice(&rows, 2);
        let status = slice(&rows, 3);

        let heading = ui.text_style(TextStyle::new(LATIN, 16.0));
        let section_heading = ui.text_style(TextStyle::new(LATIN, 13.0));
        let mono = ui.text_style(TextStyle::tracked(LATIN, 10.0, 0.06));

        ui.label_styled(
            header,
            self.review.title.as_str(),
            heading,
            INK,
            Align::Left,
        );

        let active_view = self.review.preview.is_some().then_some(self.review.view());
        if let Some(action) = button_row(ui, toolbar, mono, active_view) {
            self.apply(action);
        }

        let columns = hstack(content, ui.px(12), &[Length::Px(ui.px(340)), Length::FILL]);
        let sidebar = slice(&columns, 0);
        let preview_panel = slice(&columns, 1);

        self.draw_sidebar(ui, sidebar, section_heading, mono);
        self.draw_preview_panel(ui, preview_panel, mono);

        ui.label_styled(status, &self.review.status, mono, MUTED, Align::Left);
    }
}

impl Window {
    /// Route one toolbar press to the review method that owns the behaviour.
    fn apply(&mut self, action: Action) {
        match action {
            Action::PreviousFinding => self.review.step_finding(-1),
            Action::NextFinding => self.review.step_finding(1),
            Action::PreviousPage => self.review.step_page(-1),
            Action::NextPage => self.review.step_page(1),
            Action::Rules => self.review.step_profile(),
            Action::Proof => self.review.proof(),
            Action::Sim => self.review.plate_sim(),
            Action::Plate => self.review.step_plate(),
            Action::Tac => self.review.tac_map(),
            Action::Gamut => self.review.gamut_warn(),
            Action::Export => self.review.export(),
        }
    }

    fn draw_sidebar(
        &mut self,
        ui: &mut Ui<'_>,
        area: Rect,
        section_heading: TextStyle,
        mono: TextStyle,
    ) {
        let sections = vstack(
            area,
            ui.px(10),
            &[Length::Flex(1.0), Length::Flex(1.1), Length::Flex(1.3)],
        );
        let findings_panel = slice(&sections, 0);
        let plates_panel = slice(&sections, 1);
        let readout_panel = slice(&sections, 2);

        // 1. Findings panel
        ui.flat_panel(findings_panel, 0xffffff, LINE, false);
        let finding_rows = vstack(
            findings_panel.inset(ui.px(10)),
            ui.px(6),
            &[Length::Px(ui.px(20)), Length::FILL],
        );
        ui.label_styled(
            slice(&finding_rows, 0),
            "Findings",
            section_heading,
            INK,
            Align::Left,
        );
        ui.paragraph(
            slice(&finding_rows, 1),
            TextRole::Body,
            &self.review.finding(),
            &TextPaint::solid(INK),
            BreakMode::Greedy,
        );

        // 2. Plates panel
        ui.flat_panel(plates_panel, 0xffffff, LINE, false);
        let plate_rows = vstack(
            plates_panel.inset(ui.px(10)),
            ui.px(6),
            &[Length::Px(ui.px(20)), Length::FILL],
        );
        let plates_title = match self.review.plates() {
            Some(plates) => format!("Plates ({} · {})", plates.plates.len(), plates.backend),
            None => "Plates".into(),
        };
        ui.label_styled(
            slice(&plate_rows, 0),
            &plates_title,
            section_heading,
            INK,
            Align::Left,
        );
        if let Some(index) = draw_plate_toggles(ui, slice(&plate_rows, 1), &self.review, mono) {
            self.review.toggle_plate(index);
        }

        // 3. Pixel readout panel
        ui.flat_panel(readout_panel, 0xffffff, LINE, false);
        let readout_rows = vstack(
            readout_panel.inset(ui.px(10)),
            ui.px(6),
            &[Length::Px(ui.px(20)), Length::FILL],
        );
        let has_warning = self
            .review
            .inspected_readout()
            .is_some_and(|r| r.tac_exceeds_limit || r.display_gamut_warning);
        let (readout_title, readout_color) = if has_warning {
            ("Pixel Readout · WARN", CROSSHAIR_COLOR)
        } else {
            ("Pixel Readout", INK)
        };
        ui.label_styled(
            slice(&readout_rows, 0),
            readout_title,
            section_heading,
            readout_color,
            Align::Left,
        );
        ui.paragraph(
            slice(&readout_rows, 1),
            TextRole::Body,
            &self.review.readout_text(),
            &TextPaint::solid(INK),
            BreakMode::Greedy,
        );
    }

    fn draw_preview_panel(&mut self, ui: &mut Ui<'_>, area: Rect, mono: TextStyle) {
        ui.flat_panel(area, 0xffffff, LINE, false);
        let preview_rows = vstack(
            area.inset(ui.px(10)),
            ui.px(6),
            &[Length::FILL, Length::Px(ui.px(18))],
        );
        let image_area = slice(&preview_rows, 0);
        let caption = slice(&preview_rows, 1);

        let clicked_pixel = match self.review.preview.as_ref() {
            Some(image) => draw_preview(
                ui,
                image_area,
                image,
                self.review.finding_box_px(),
                self.review.inspected_pixel(),
            ),
            None => {
                ui.label_styled(
                    image_area,
                    "Choose PLATE or TAC, or drop a press ICC and choose SIM / PROOF / GAMUT.",
                    mono,
                    MUTED,
                    Align::Left,
                );
                None
            }
        };
        if let Some((x, y)) = clicked_pixel {
            self.review.inspect_pixel(x, y);
        }
        ui.label_styled(caption, self.review.caption(), mono, MUTED, Align::Left);
    }
}

/// Draw the toolbar and report the last button pressed, if any.
fn button_row(
    ui: &mut Ui<'_>,
    area: Rect,
    style: TextStyle,
    active_view: Option<ReviewView>,
) -> Option<Action> {
    let widths = [Length::FILL; ACTIONS.len()];
    let cells = hstack(area, ui.px(4), &widths);
    let buttons = buttons();
    let mut clicked = None;
    for (index, &(label, action)) in ACTIONS.iter().enumerate() {
        let active = matches!(
            (action, active_view),
            (Action::Proof, Some(ReviewView::FastProof))
                | (Action::Sim, Some(ReviewView::PlateSim))
                | (Action::Plate, Some(ReviewView::SinglePlate { .. }))
                | (Action::Tac, Some(ReviewView::TacMap))
                | (Action::Gamut, Some(ReviewView::GamutWarn))
        );
        if ui.text_button(slice(&cells, index), label, style, buttons, active, true) {
            clicked = Some(action);
        }
    }
    clicked
}

/// Draw clickable per-plate toggles in a 2-column grid, returning any toggled plate index.
fn draw_plate_toggles(
    ui: &mut Ui<'_>,
    area: Rect,
    review: &Review,
    mono: TextStyle,
) -> Option<usize> {
    let plates = review.plate_names();
    if plates.is_empty() {
        ui.label_styled(
            area,
            "No plates loaded for this page.",
            mono,
            MUTED,
            Align::Left,
        );
        return None;
    }
    let gap = ui.px(6);
    let row_h = ui.px(24);
    let col_w = ((area.w - gap) / 2).max(1);
    let style = buttons();
    let mut toggled = None;
    ui.painter.push_clip(area);
    for (index, (name, enabled)) in plates.iter().enumerate() {
        let row = (index / 2) as i32;
        let col = (index % 2) as i32;
        let cell = Rect::new(
            area.x + col * (col_w + gap),
            area.y + row * (row_h + gap),
            col_w,
            row_h,
        );
        if cell.y >= area.bottom() {
            break;
        }
        let marker = if *enabled { "[x]" } else { "[ ]" };
        let label = format!("{marker} {name}");
        if ui.text_button(cell, &label, mono, style, *enabled, true) {
            toggled = Some(index);
        }
    }
    ui.painter.pop_clip();
    toggled
}

/// Paint the preview, optional finding highlight, and optional pixel crosshair.
/// Returns the clicked image pixel `(x, y)` if the user clicked inside the image.
fn draw_preview(
    ui: &mut Ui<'_>,
    area: Rect,
    image: &Preview,
    finding_box: Option<[u32; 4]>,
    inspected: Option<(u32, u32)>,
) -> Option<(u32, u32)> {
    ui.painter.fill_rect(area, PREVIEW_BACKDROP);
    let fitted = fit(area, image.width, image.height)?;
    ui.painter.blit(image, fitted, ScaleFilter::Nearest);

    if let Some(box_px) = finding_box
        && let Some(rect) = image_rect_to_screen(fitted, image.width, image.height, box_px)
    {
        ui.painter.stroke_rect(rect, 1, FINDING_BOX_COLOR);
    }

    if let Some((px, py)) = inspected
        && let Some((cx, cy)) = image_pixel_to_screen(fitted, image.width, image.height, px, py)
    {
        ui.painter.push_clip(fitted);
        ui.painter
            .fill_rect(Rect::new(cx - 6, cy, 13, 1), CROSSHAIR_COLOR);
        ui.painter
            .fill_rect(Rect::new(cx, cy - 6, 1, 13), CROSSHAIR_COLOR);
        ui.painter.pop_clip();
    }

    let pos = ui.input.press_position();
    if ui.input.take_click(fitted)
        && let Some((mx, my)) = pos
    {
        return screen_to_image_pixel(fitted, image.width, image.height, mx, my);
    }
    None
}

fn image_rect_to_screen(fitted: Rect, width: u32, height: u32, box_px: [u32; 4]) -> Option<Rect> {
    if width == 0 || height == 0 || fitted.w <= 0 || fitted.h <= 0 {
        return None;
    }
    let w = i64::from(width);
    let h = i64::from(height);
    let fw = i64::from(fitted.w);
    let fh = i64::from(fitted.h);
    let sx0 = fitted.x + (i64::from(box_px[0]) * fw / w) as i32;
    let sy0 = fitted.y + (i64::from(box_px[1]) * fh / h) as i32;
    let sx1 = fitted.x + ((i64::from(box_px[2]) * fw + w - 1) / w) as i32;
    let sy1 = fitted.y + ((i64::from(box_px[3]) * fh + h - 1) / h) as i32;
    let rect = Rect::new(sx0, sy0, (sx1 - sx0).max(2), (sy1 - sy0).max(2)).intersect(fitted);
    (!rect.is_empty()).then_some(rect)
}

fn image_pixel_to_screen(
    fitted: Rect,
    width: u32,
    height: u32,
    px: u32,
    py: u32,
) -> Option<(i32, i32)> {
    if width == 0 || height == 0 || px >= width || py >= height || fitted.w <= 0 || fitted.h <= 0 {
        return None;
    }
    let cx =
        fitted.x + ((i64::from(px) * 2 + 1) * i64::from(fitted.w) / (i64::from(width) * 2)) as i32;
    let cy =
        fitted.y + ((i64::from(py) * 2 + 1) * i64::from(fitted.h) / (i64::from(height) * 2)) as i32;
    Some((cx, cy))
}

fn screen_to_image_pixel(
    fitted: Rect,
    width: u32,
    height: u32,
    mx: i32,
    my: i32,
) -> Option<(u32, u32)> {
    if width == 0 || height == 0 || fitted.w <= 0 || fitted.h <= 0 || !fitted.contains(mx, my) {
        return None;
    }
    let dx = i64::from(mx - fitted.x);
    let dy = i64::from(my - fitted.y);
    let px = (dx * i64::from(width) / i64::from(fitted.w)).clamp(0, i64::from(width - 1)) as u32;
    let py = (dy * i64::from(height) / i64::from(fitted.h)).clamp(0, i64::from(height - 1)) as u32;
    Some((px, py))
}

/// The largest rect with the source aspect ratio that fits inside `area`.
fn fit(area: Rect, width: u32, height: u32) -> Option<Rect> {
    let source_width = i64::from(width);
    let source_height = i64::from(height);
    let area_width = i64::from(area.w);
    let area_height = i64::from(area.h);
    if source_width <= 0 || source_height <= 0 || area_width <= 0 || area_height <= 0 {
        return None;
    }
    let height_at_full_width = area_width * source_height / source_width;
    if height_at_full_width <= area_height {
        let fitted_height = height_at_full_width.max(1) as i32;
        return Some(Rect {
            x: area.x,
            y: area.y + (area.h - fitted_height) / 2,
            w: area.w,
            h: fitted_height,
        });
    }
    let fitted_width = (area_height * source_width / source_height).max(1) as i32;
    Some(Rect {
        x: area.x + (area.w - fitted_width) / 2,
        y: area.y,
        w: fitted_width,
        h: area.h,
    })
}

/// One layout slot, or an empty rect when the stack is shorter than expected.
fn slice(rects: &[Rect], index: usize) -> Rect {
    rects.get(index).copied().unwrap_or_default()
}

fn buttons() -> ButtonStyle {
    ButtonStyle {
        text: MUTED,
        text_active: 0xffffff,
        fill: PAPER,
        fill_hover: 0xecebe6,
        fill_active: INK,
        edge: LINE,
        edge_active: INK,
        radius: 0,
    }
}

fn theme() -> Theme {
    Theme {
        background: CANVAS,
        panel: PAPER,
        panel_edge: LINE,
        text: INK,
        text_dim: MUTED,
        hover: 0xecebe6,
        selection: 0xe3e6e2,
        accent: INK,
        body: TextStyle::new(LATIN, 13.0),
        heading: TextStyle::new(LATIN, 18.0),
        ..Theme::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::review::Options;
    use liminalkit::windowing::PixelApp;
    use std::path::Path;

    #[test]
    fn desktop_frame_displays_the_authored_cyan_plate() -> crate::Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/exprim-prepress/tests/fixtures/analytical-plates.pdf");
        let mut review = Review::open(&path, Options::new(&path))?;
        review.step_plate();
        review.settle();
        let mut app = App::new(Window { review }, fonts()?).theme(theme());
        let mut buffer = WindowBuffer::new(1100, 720);
        app.render(&mut buffer, Scale::ONE);
        // The cyan rectangle occupies the left side of the fitted plate.
        assert_eq!(buffer.pixels[360 * 1100 + 485] & 0xffffff, 0);
        assert_eq!(buffer.pixels[360 * 1100 + 1000] & 0xffffff, 0xffffff);
        Ok(())
    }

    #[test]
    fn screen_and_image_pixel_mapping_round_trips() {
        let fitted = Rect::new(400, 100, 400, 300);
        let (cx, cy) = image_pixel_to_screen(fitted, 40, 30, 10, 14).unwrap_or((0, 0));
        assert_eq!(
            screen_to_image_pixel(fitted, 40, 30, cx, cy),
            Some((10, 14))
        );
        assert_eq!(screen_to_image_pixel(fitted, 40, 30, 399, 100), None);
    }
}
