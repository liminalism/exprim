//! Stable-Rust corpus runner, crash reproducer, and Stage-2 differential helper.
//!
//! Examples:
//! - Check all PDFs in a directory against all in-process oracles:
//!   `cargo run --manifest-path fuzz/Cargo.toml --no-default-features --bin corpus_check -- fuzz/corpus/session_multipage --check-oracles`
//! - Reproduce a `structured_pdf_full` crash artifact and dump its PDF:
//!   `cargo run --manifest-path fuzz/Cargo.toml --no-default-features --bin corpus_check -- crash-abc --structured --check-oracles --dump-pdf repro.pdf`
//! - Render a corpus to JSON (+ optional PNGs) for MuPDF differential comparison:
//!   `cargo run --manifest-path fuzz/Cargo.toml --no-default-features --bin corpus_check -- fuzz/corpus/session_multipage --out-json report.json --render-pngs pngs/`

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use arbitrary::{Arbitrary, Unstructured};
use exprim::source::{OwnedBytesSource, PdfSource};
use exprim::{RasterPlane, RasterProduct, RenderSession};
use exprim_fuzz::limits::session_whole_options;
use exprim_fuzz::oracles::{
    OracleHints, check_doctor_and_text_invariants, check_prepress_and_plates_invariants,
    check_print_compose_invariants, check_render_session_invariants,
};
use exprim_fuzz::pdf_gen::{PdfDocSpec, StressSpec};
use serde::Serialize;

#[derive(Debug, Default)]
struct Args {
    input: PathBuf,
    check_oracles: bool,
    structured: bool,
    stress: bool,
    dump_pdf: Option<PathBuf>,
    out_json: Option<PathBuf>,
    render_pngs: Option<PathBuf>,
    dpi: f64,
    max_pages: u32,
}

#[derive(Debug, Serialize)]
struct PageSummary {
    page: u32,
    width: u32,
    height: u32,
    non_white_ratio: f64,
    dropped_images: u32,
    dropped_operations: u32,
    limit_reached: bool,
    blank: bool,
    has_dropped_content: bool,
    png_path: Option<String>,
}

#[derive(Debug, Serialize)]
struct FileSummary {
    file: String,
    opened: bool,
    error: Option<String>,
    page_count: u32,
    pages: Vec<PageSummary>,
}

fn parse_args() -> Result<Args, String> {
    let mut raw: Vec<String> = env::args().skip(1).collect();
    if raw.is_empty() {
        return Err(usage());
    }
    let mut args = Args {
        dpi: 72.0,
        max_pages: 3,
        ..Args::default()
    };
    let mut i = 0;
    while i < raw.len() {
        i = consume_arg(&mut args, &raw, i)?;
    }
    if args.input.as_os_str().is_empty() {
        raw.clear();
        return Err(usage());
    }
    Ok(args)
}

fn consume_arg(args: &mut Args, raw: &[String], i: usize) -> Result<usize, String> {
    match raw[i].as_str() {
        "--check-oracles" => {
            args.check_oracles = true;
            Ok(i + 1)
        }
        "--structured" => {
            args.structured = true;
            Ok(i + 1)
        }
        "--stress" => {
            args.stress = true;
            Ok(i + 1)
        }
        "--dump-pdf" => {
            let val = raw.get(i + 1).ok_or("--dump-pdf requires a path")?;
            args.dump_pdf = Some(PathBuf::from(val));
            Ok(i + 2)
        }
        "--out-json" => {
            let val = raw.get(i + 1).ok_or("--out-json requires a path")?;
            args.out_json = Some(PathBuf::from(val));
            Ok(i + 2)
        }
        "--render-pngs" => {
            let val = raw.get(i + 1).ok_or("--render-pngs requires a dir")?;
            args.render_pngs = Some(PathBuf::from(val));
            Ok(i + 2)
        }
        "--dpi" => {
            let val = raw.get(i + 1).ok_or("--dpi requires a float")?;
            args.dpi = val.parse().map_err(|_| format!("invalid --dpi: {val}"))?;
            Ok(i + 2)
        }
        "--max-pages" => {
            let val = raw.get(i + 1).ok_or("--max-pages requires a u32")?;
            args.max_pages = val.parse().map_err(|_| format!("invalid --max-pages: {val}"))?;
            Ok(i + 2)
        }
        other if other.starts_with("--") => Err(format!("unknown option: {other}\n{}", usage())),
        path => {
            args.input = PathBuf::from(path);
            Ok(i + 1)
        }
    }
}

fn usage() -> String {
    "usage: corpus_check <input-file-or-dir> [--check-oracles] [--structured|--stress] \
     [--dump-pdf <path>] [--out-json <path>] [--render-pngs <dir>] [--dpi <f64>] [--max-pages <n>]"
        .to_owned()
}

fn collect_inputs(path: &Path) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(format!("input path does not exist: {}", path.display()));
    }
    let mut files = Vec::new();
    let entries = fs::read_dir(path).map_err(|e| format!("read_dir failed: {e}"))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

fn materialize_input(raw: &[u8], args: &Args) -> Option<(Vec<u8>, Option<String>, OracleHints)> {
    if args.structured {
        let mut u = Unstructured::new(raw);
        let spec = PdfDocSpec::arbitrary(&mut u).ok()?;
        let g = spec.serialize();
        let hints = OracleHints {
            expect_valid: g.expect_valid,
            repeat_image_draws: g.repeat_image_draws,
            shared_jbig2_globals: g.shared_jbig2_globals,
        };
        return Some((g.bytes, g.password, hints));
    }
    if args.stress {
        let mut u = Unstructured::new(raw);
        let spec = StressSpec::arbitrary(&mut u).ok()?;
        let g = spec.serialize();
        let hints = OracleHints {
            expect_valid: g.expect_valid,
            repeat_image_draws: g.repeat_image_draws,
            shared_jbig2_globals: g.shared_jbig2_globals,
        };
        return Some((g.bytes, g.password, hints));
    }
    Some((raw.to_vec(), None, OracleHints::default()))
}

fn run_all_oracles(pdf: &[u8], password: Option<&str>, hints: OracleHints) {
    check_render_session_invariants(pdf, password, hints);
    check_print_compose_invariants(pdf, password);
    check_prepress_and_plates_invariants(pdf, hints);
    check_doctor_and_text_invariants(pdf, password, hints.expect_valid);
}

fn non_white_rgb_ratio(rgb: &[u8]) -> f64 {
    let pixels = rgb.len() / 3;
    if pixels == 0 {
        return 0.0;
    }
    let non_white = rgb
        .chunks_exact(3)
        .filter(|px| px[0] < 252 || px[1] < 252 || px[2] < 252)
        .count();
    non_white as f64 / pixels as f64
}

fn write_rgb_png(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgb).map_err(|e| e.to_string())
}

fn summarize_file(path: &Path, pdf: &[u8], password: Option<&str>, args: &Args) -> FileSummary {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let shared: Arc<[u8]> = Arc::from(pdf);
    let src: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(shared));
    let session = match RenderSession::open_source_with_options(src, password, &session_whole_options())
    {
        Ok(s) => s,
        Err(e) => {
            return FileSummary {
                file: name,
                opened: false,
                error: Some(e.to_string()),
                page_count: 0,
                pages: Vec::new(),
            };
        }
    };
    let page_count = session.page_count();
    let mut pages = Vec::new();
    for p in 0..page_count.min(args.max_pages) {
        if let Some(summary) = render_page_summary(&session, &name, p, args) {
            pages.push(summary);
        }
    }
    FileSummary {
        file: name,
        opened: true,
        error: None,
        page_count,
        pages,
    }
}

fn render_page_summary(
    session: &RenderSession,
    file_name: &str,
    page: u32,
    args: &Args,
) -> Option<PageSummary> {
    let (raw_w, raw_h) = session.page_pixel_size(page, args.dpi).ok()?;
    let w = raw_w.clamp(1, 512);
    let h = raw_h.clamp(1, 512);
    let compiled = session.compile(page).ok()?;
    let rendered = session
        .render_with_report(&compiled, &RasterProduct::rgb8(w, h), None)
        .ok()?;
    let RasterPlane::Rgb8(surface) = rendered.plane else {
        return None;
    };
    let rgb = surface.as_bytes();
    let ratio = non_white_rgb_ratio(rgb);
    let png_path = maybe_save_png(args, file_name, page, w, h, rgb);
    Some(PageSummary {
        page,
        width: w,
        height: h,
        non_white_ratio: ratio,
        dropped_images: rendered.report.dropped_images,
        dropped_operations: rendered.report.dropped_operations,
        limit_reached: rendered.report.limit_reached,
        blank: rendered.report.blank,
        has_dropped_content: rendered.report.has_dropped_content(),
        png_path,
    })
}

fn maybe_save_png(
    args: &Args,
    file_name: &str,
    page: u32,
    w: u32,
    h: u32,
    rgb: &[u8],
) -> Option<String> {
    let dir = args.render_pngs.as_ref()?;
    let _ = fs::create_dir_all(dir);
    let stem = file_name.replace(['/', '\\', ' '], "_");
    let out = dir.join(format!("{stem}_p{page}.png"));
    write_rgb_png(&out, w, h, rgb).ok()?;
    Some(out.display().to_string())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };
    let files = match collect_inputs(&args.input) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    let mut summaries = Vec::new();
    for path in &files {
        let Ok(raw) = fs::read(path) else {
            continue;
        };
        let Some((pdf, password, hints)) = materialize_input(&raw, &args) else {
            continue;
        };
        if let Some(dump) = &args.dump_pdf {
            let _ = fs::write(dump, &pdf);
        }
        if args.check_oracles {
            run_all_oracles(&pdf, password.as_deref(), hints);
        }
        if args.out_json.is_some() || args.render_pngs.is_some() {
            summaries.push(summarize_file(path, &pdf, password.as_deref(), &args));
        }
    }

    if let Some(out_json) = &args.out_json {
        let text = serde_json::to_string_pretty(&summaries).expect("serialize JSON");
        fs::write(out_json, text).expect("write JSON report");
    }
    println!("corpus_check: processed {} file(s) cleanly", files.len());
    ExitCode::SUCCESS
}
