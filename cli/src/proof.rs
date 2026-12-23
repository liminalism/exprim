use std::{
    borrow::Cow,
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::Path,
};

use exprim::{
    RasterPlane, RasterProduct, RenderSession,
    cie::{
        IccD50, Lab,
        metrics::delta_e_2000,
        raster::{Quantiles, summarize},
    },
    cmm::{ColorManagementModule, Intent, Options, Provenance, production_backend},
    gamut::{RoundTrip, SearchLimits, distances, lab16, nearest},
    icc::{Limits, Profile},
};
use serde_json::{Value, json};

use crate::{Result, builtin, intent, load, resolve_backend};

const PIXEL_LIMIT: usize = 16_000_000;
const APPROXIMATION: &str = "Approximate proof from Exprim's sRGB composite. Spot inks and plate overprint are unavailable.";

fn build_gamut_overlay(display_pixels: &[u8], mask: &[u8]) -> Vec<u8> {
    display_pixels
        .as_chunks::<3>()
        .0
        .iter()
        .zip(mask)
        .flat_map(|(pixel, &warn)| {
            if warn != 0 {
                [
                    (u16::from(pixel[0]) / 2 + 128).min(255) as u8,
                    pixel[1] / 2,
                    pixel[2] / 2,
                ]
            } else {
                [pixel[0], pixel[1], pixel[2]]
            }
        })
        .collect()
}

pub(crate) fn proof(input: &str, press: &str, out: &str, args: &[&str]) -> Result<()> {
    let args = flags(
        args,
        &[
            "--page",
            "--dpi",
            "--display",
            "--intent",
            "--mode",
            "--backend",
            "--threshold",
        ],
        &["--bpc"],
    )?;
    let page: u32 = args.get("--page").copied().unwrap_or("1").parse()?;
    let index = page.checked_sub(1).ok_or("page numbers start at 1")?;
    let dpi: f64 = args.get("--dpi").copied().unwrap_or("144").parse()?;
    if !dpi.is_finite() || !(1.0..=1200.0).contains(&dpi) {
        return Err("DPI must be between 1 and 1200".into());
    }
    let mode = args.get("--mode").copied().unwrap_or("paper");
    let appearance_intent = match mode {
        "paper" => Intent::AbsoluteColorimetric,
        "relative" => Intent::RelativeColorimetric,
        _ => return Err("proof mode must be paper or relative".into()),
    };
    let bpc = args.contains_key("--bpc");
    let cmm = engine(&args)?;
    let press_intent = intent(args.get("--intent").copied().unwrap_or("relative"))?;
    let threshold = threshold(&args)?;
    let display = args.get("--display").copied().unwrap_or("srgb");
    let [source_bytes, press_bytes, display_bytes, lab_bytes] = [
        builtin("srgb")?,
        load(press)?,
        load(display)?,
        builtin("lab")?,
    ];
    let bounds = Limits::default();
    let source = Profile::parse(&source_bytes, &bounds)?;
    let press = Profile::parse(&press_bytes, &bounds)?;
    let screen = Profile::parse(&display_bytes, &bounds)?;
    let lab = Profile::parse(&lab_bytes, &bounds)?;
    if screen.space != *b"RGB " || press.class != *b"prtr" {
        return Err(
            "proof requires an ICC output-class press profile and an RGB display profile".into(),
        );
    }
    let forward = Options {
        intent: press_intent,
        bpc,
        ..Options::default()
    };
    let round_trip = RoundTrip::compile(cmm, &source, &press, &lab, forward)?;
    let appearance = cmm.compile(
        &press,
        &screen,
        Options {
            intent: appearance_intent,
            ..Options::default()
        },
    )?;
    let session = RenderSession::open_path(input, None)?;
    let (width, height) = session.page_pixel_size(index, dpi)?;
    let count = pixels(width, height)?;
    let page_handle = session.compile(index)?;
    let rendered_page = session.render_in_place_with_report(
        &page_handle,
        &RasterProduct::rgb8(width, height),
        None,
    )?;
    let render_report = rendered_page.report;
    let RasterPlane::Rgb8(rendered) = rendered_page.plane else {
        return Err("expected an RGB surface from Exprim".into());
    };
    if rendered.as_bytes().len() != count * 3 {
        return Err("Exprim returned an unexpected RGB row layout".into());
    }
    let mut display_pixels = Vec::with_capacity(count * 3);
    let mut distances = Vec::with_capacity(count);
    for block in rendered.as_bytes().chunks(8192 * 3) {
        let assessment = round_trip.assess(&promote(block))?;
        let mut light = vec![0; block.len()];
        appearance.apply(&assessment.device, &mut light)?;
        display_pixels.extend(
            light
                .into_iter()
                .map(|n| ((u32::from(n) + 128) / 257) as u8),
        );
        distances.extend(assessment.delta_e00);
    }
    let maps = maps(&distances, width, height, threshold)?;
    let overlay = build_gamut_overlay(&display_pixels, &maps.mask);
    let anchors = round_trip.assess(&[65535, 65535, 65535, 0, 0, 0])?;
    let mut displayed_anchors = [0; 6];
    appearance.apply(&anchors.device, &mut displayed_anchors)?;
    let mut report = json!({
        "schema_version": 1,
        "preview": "approximate_exprim_srgb",
        "coverage": APPROXIMATION,
        "page": page, "dpi": dpi, "width": width, "height": height,
        "mode": mode, "black_point_compensation": bpc,
        "press_intent": args.get("--intent").copied().unwrap_or("relative"),
        "appearance_intent": if mode == "paper" { "absolute" } else { "relative" },
        "source_sha256": source.hash(), "press_sha256": press.hash(),
        "display_sha256": screen.hash(), "pcs_sha256": lab.hash(),
        "stages": round_trip.stages().into_iter().chain([&appearance.provenance]).map(stage).collect::<Vec<_>>(),
        "gamut_warning": maps.report,
        "delta_e_values_png": {"filename":"delta-e-values.png","integer_units_per_delta_e00":100},
        "source_white_display_rgb16": &displayed_anchors[..3],
        "source_black_display_rgb16": &displayed_anchors[3..],
    });
    if render_report.has_dropped_content() || !render_report.notes.is_empty() {
        report["render_report"] = json!({
            "dropped_images": render_report.dropped_images,
            "dropped_operations": render_report.dropped_operations,
            "limit_reached": render_report.limit_reached,
            "blank": render_report.blank,
            "notes": render_report.notes,
        });
    }
    let dir = Path::new(out);
    fs::create_dir(dir)?;
    write_png(
        &dir.join("proof.png"),
        width,
        height,
        png::ColorType::Rgb,
        &display_pixels,
        Some(&display_bytes),
        Some(APPROXIMATION),
    )?;
    write_png(
        &dir.join("gamut-overlay.png"),
        width,
        height,
        png::ColorType::Rgb,
        &overlay,
        Some(&display_bytes),
        Some(APPROXIMATION),
    )?;
    write_png(
        &dir.join("delta-e.png"),
        width,
        height,
        png::ColorType::Rgb,
        &maps.heat,
        Some(&source_bytes),
        Some("Media-relative round-trip Delta E00"),
    )?;
    write_png(
        &dir.join("gamut-mask.png"),
        width,
        height,
        png::ColorType::Grayscale,
        &maps.mask,
        None,
        Some("Round-trip Delta E00 above threshold"),
    )?;
    write_values(&dir.join("delta-e-values.png"), width, height, &distances)?;
    let mut writer = BufWriter::new(File::create(dir.join("proof.json"))?);
    serde_json::to_writer_pretty(&mut writer, &report)?;
    writer.flush()?;
    println!("{}  {}", APPROXIMATION, dir.display());
    if render_report.has_dropped_content() {
        let cause = if render_report.limit_reached {
            " (a resource limit was reached)"
        } else {
            ""
        };
        eprintln!(
            "warning: {} image(s) and {} operation(s) dropped{cause}",
            render_report.dropped_images, render_report.dropped_operations,
        );
    } else if !render_report.notes.is_empty() {
        eprintln!("warning: some content was approximated");
    }
    for note in &render_report.notes {
        eprintln!("  - {note}");
    }
    if render_report.blank {
        return Err("the page came out blank: none of its content could be drawn".into());
    }
    Ok(())
}

pub(crate) fn heatmap(a: &str, b: &str, out: &str, args: &[&str]) -> Result<()> {
    let args = flags(args, &["--threshold", "--backend", "--values"], &[])?;
    let cmm = engine(&args)?;
    let threshold = threshold(&args)?;
    let srgb = builtin("srgb")?;
    let lab = builtin("lab")?;
    let lab = Profile::parse(&lab, &Limits::default())?;
    let a = read_png(a)?;
    let b = read_png(b)?;
    if a.size != b.size {
        return Err("PNG rasters must have the same dimensions".into());
    }
    let convert = |raster: &InputRaster| -> Result<(Vec<u16>, String)> {
        let profile = Profile::parse(raster.icc.as_deref().unwrap_or(&srgb), &Limits::default())?;
        if profile.space != raster.space {
            return Err("PNG channel count and embedded ICC profile disagree".into());
        }
        let transform = cmm.compile(
            &profile,
            &lab,
            Options {
                intent: Intent::RelativeColorimetric,
                ..Options::default()
            },
        )?;
        let mut out = vec![0; 3 * pixels(raster.size[0], raster.size[1])?];
        transform.apply(&raster.samples, &mut out)?;
        Ok((out, profile.hash()))
    };
    let (a_lab, a_hash) = convert(&a)?;
    let (b_lab, b_hash) = convert(&b)?;
    let [width, height] = a.size;
    let distances = distances(&a_lab, &b_lab)?;
    let maps = maps(&distances, width, height, threshold)?;
    let output = Path::new(out);
    write_png(
        output,
        width,
        height,
        png::ColorType::Rgb,
        &maps.heat,
        Some(&srgb),
        Some("Raster Delta E00 in ICC D50 Lab"),
    )?;
    if let Some(path) = args.get("--values") {
        write_values(Path::new(path), width, height, &distances)?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": 1, "width": width, "height": height,
            "first_profile_sha256": a_hash, "second_profile_sha256": b_hash,
            "first_assumed_srgb": a.icc.is_none(), "second_assumed_srgb": b.icc.is_none(),
            "metric": "delta_e00", "statistics": maps.report,
        }))?
    );
    Ok(())
}

pub(crate) fn gamut(press: &str, values: [&str; 3], args: &[&str]) -> Result<()> {
    let flags = flags(args, &["--levels", "--backend"], &[])?;
    let cmm = engine(&flags)?;
    let [l, a, b] = values;
    let [l, a, b]: [f64; 3] = [l.parse()?, a.parse()?, b.parse()?];
    if !(0.0..=100.0).contains(&l)
        || !(-128.0..=127.0).contains(&a)
        || !(-128.0..=127.0).contains(&b)
    {
        return Err("Lab coordinates are outside ICC v4 sample range".into());
    }
    let target = Lab::<IccD50>::new(l, a, b)?;
    let press = load(press)?;
    let lab = builtin("lab")?;
    let limits = Limits::default();
    let press = Profile::parse(&press, &limits)?;
    let lab = Profile::parse(&lab, &limits)?;
    let options = Options {
        intent: Intent::RelativeColorimetric,
        ..Options::default()
    };
    let round_trip = RoundTrip::compile(cmm, &lab, &press, &lab, options)?;
    let encoded =
        [l / 100., (a + 128.) / 255., (b + 128.) / 255.].map(|n| (n * 65535.).round() as u16);
    let assessed = round_trip.assess(&encoded)?;
    let search = flags
        .get("--levels")
        .map(|s| s.parse())
        .transpose()?
        .map_or_else(SearchLimits::default, |levels| SearchLimits {
            levels,
            ..SearchLimits::default()
        });
    let nearest = nearest(cmm, &press, &lab, target, search)?;
    // The intent result is also a feasible candidate, including when the
    // coarse search misses a narrow valley around the mapped colour.
    let mapped = assessed
        .press_lab
        .as_chunks::<3>()
        .0
        .first()
        .ok_or("missing Lab readback")?;
    let mapped = lab16(*mapped)?;
    let round_trip_delta = delta_e_2000(target, mapped, [1.; 3])?;
    let (best_lab, best_device, best_delta) = if round_trip_delta < nearest.delta_e00 {
        (mapped.components(), assessed.device, round_trip_delta)
    } else {
        (nearest.lab_d50, nearest.device, nearest.delta_e00)
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": 1, "profile_sha256": press.hash(), "target_lab_d50": [l, a, b],
            "round_trip_delta_e00": round_trip_delta, "closest_lab_d50": best_lab,
            "device_u16": best_device, "achievable_delta_e00": best_delta,
            "method": "bounded device-space search; achievable upper bound",
            "evaluations": nearest.evaluations + 1, "backend": round_trip.stages()[0].backend,
        }))?
    );
    Ok(())
}

fn stage(p: &Provenance) -> Value {
    json!({
        "backend": p.backend,
        "input_sha256": p.input_hash,
        "output_sha256": p.output_hash,
        "intent": format!("{:?}", p.intent),
        "bpc": p.bpc,
        "interpolation": p.interpolation,
        "precision": p.precision,
    })
}

struct Maps {
    heat: Vec<u8>,
    mask: Vec<u8>,
    report: Value,
}

fn maps(values: &[f64], width: u32, height: u32, threshold: f64) -> Result<Maps> {
    let stats = summarize(
        values.iter().copied().map(Ok),
        width as usize,
        height as usize,
        threshold,
        Quantiles::Histogram,
    )?;
    let scale = threshold.max(1.) * 2.;
    let mask = values
        .iter()
        .map(|&n| if n > threshold { 255 } else { 0 })
        .collect();
    let heat = values
        .iter()
        .flat_map(|&n| {
            let t = (n / scale).clamp(0., 1.);
            let red = (t * 2.).min(1.);
            let green = (1. - (2. * t - 1.).abs()).clamp(0., 1.);
            [red, green, (1. - 2. * t).max(0.)].map(|v| (255. * v).round() as u8)
        })
        .collect();
    Ok(Maps {
        heat,
        mask,
        report: json!({
            "mean": stats.mean, "p95": stats.p95, "p99": stats.p99, "max": stats.maximum,
            "worst_xy": stats.position, "warning_fraction": stats.fraction_above,
            "warning_threshold": threshold, "heatmap_max_delta_e00": scale,
            "quantiles": "0.1 Delta E00 histogram upper bounds",
        }),
    })
}

fn write_png(
    path: &Path,
    width: u32,
    height: u32,
    color: png::ColorType,
    data: &[u8],
    icc: Option<&[u8]>,
    label: Option<&str>,
) -> Result<()> {
    let mut info = png::Info::with_size(width, height);
    info.color_type = color;
    info.icc_profile = icc.map(Cow::Borrowed);
    let mut encoder = png::Encoder::with_info(
        BufWriter::new(File::options().write(true).create_new(true).open(path)?),
        info,
    )?;
    if let Some(label) = label {
        encoder.add_text_chunk("Description".to_owned(), label.to_owned())?;
    }
    let mut output = encoder.write_header()?;
    output.write_image_data(data)?;
    output.finish()?;
    Ok(())
}

fn write_values(path: &Path, width: u32, height: u32, values: &[f64]) -> Result<()> {
    let data: Vec<_> = values
        .iter()
        .flat_map(|&n| ((100. * n).round() as u16).to_be_bytes())
        .collect();
    let file = File::options().write(true).create_new(true).open(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder.add_text_chunk(
        "Description".into(),
        "Unsigned samples in hundredths of Delta E00".into(),
    )?;
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&data)?;
    writer.finish()?;
    Ok(())
}

struct InputRaster {
    size: [u32; 2],
    samples: Vec<u16>,
    space: [u8; 4],
    icc: Option<Vec<u8>>,
}

fn read_png(path: &str) -> Result<InputRaster> {
    let mut decoder = png::Decoder::new_with_limits(
        BufReader::new(File::open(path)?),
        png::Limits {
            bytes: 160 * 1024 * 1024,
        },
    );
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info()?;
    let size = [reader.info().width, reader.info().height];
    let count = pixels(size[0], size[1])?;
    if reader.info().animation_control.is_some() {
        return Err("heatmap requires still PNG images".into());
    }
    let icc = reader.info().icc_profile.as_deref().map(<[u8]>::to_vec);
    if icc.is_none()
        && reader.info().srgb.is_none()
        && (reader.info().source_gamma.is_some() || reader.info().source_chromaticities.is_some())
    {
        return Err("PNG colour metadata needs an ICC profile or sRGB marking".into());
    }
    let bytes = reader.output_buffer_size().ok_or("PNG size overflow")?;
    let mut data = vec![0; bytes];
    let frame = reader.next_frame(&mut data)?;
    let (channels, alpha) = match frame.color_type {
        png::ColorType::Grayscale => (1, false),
        png::ColorType::GrayscaleAlpha => (1, true),
        png::ColorType::Rgb => (3, false),
        png::ColorType::Rgba => (3, true),
        _ => return Err("unsupported PNG colour type".into()),
    };
    let data = &data[..frame.buffer_size()];
    let samples = match frame.bit_depth {
        png::BitDepth::Eight => promote(data),
        png::BitDepth::Sixteen => data
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_be_bytes)
            .collect(),
        _ => return Err("expected an 8-bit or 16-bit expanded PNG".into()),
    };
    let width = channels + usize::from(alpha);
    if samples.len() != count * width {
        return Err("PNG row layout mismatch".into());
    }
    let expand_gray = channels == 1 && icc.is_none();
    let mut out = Vec::with_capacity(count * if expand_gray { 3 } else { channels });
    for pixel in samples.chunks_exact(width) {
        if alpha && pixel[channels] != u16::MAX {
            return Err(
                "composite transparent PNGs over the same background before comparison".into(),
            );
        }
        if expand_gray {
            out.extend([pixel[0]; 3]);
        } else {
            out.extend(&pixel[..channels]);
        }
    }
    let space = if channels == 3 || expand_gray {
        *b"RGB "
    } else {
        *b"GRAY"
    };
    Ok(InputRaster {
        size,
        samples: out,
        space,
        icc,
    })
}

fn pixels(w: u32, h: u32) -> Result<usize> {
    (w as usize)
        .checked_mul(h as usize)
        .filter(|&n| n > 0 && n <= PIXEL_LIMIT)
        .ok_or_else(|| "raster exceeds the 16 million pixel limit".into())
}

fn promote(bytes: &[u8]) -> Vec<u16> {
    bytes.iter().map(|&n| u16::from(n) * 257).collect()
}

fn threshold(args: &BTreeMap<&str, &str>) -> Result<f64> {
    let value: f64 = args.get("--threshold").copied().unwrap_or("3").parse()?;
    if !value.is_finite() || !(0.0..=200.0).contains(&value) {
        return Err("threshold must be between 0 and 200 Delta E00".into());
    }
    Ok(value)
}

fn engine(args: &BTreeMap<&str, &str>) -> Result<&'static dyn ColorManagementModule> {
    let Some(name) = args.get("--backend").copied() else {
        return Ok(production_backend());
    };
    resolve_backend(name)
}

pub(crate) fn flags<'a>(
    mut args: &[&'a str],
    valued: &[&str],
    switches: &[&str],
) -> Result<BTreeMap<&'a str, &'a str>> {
    let mut parsed = BTreeMap::new();
    while let Some((&flag, remaining)) = args.split_first() {
        args = remaining;
        let value = if valued.contains(&flag) {
            let (&value, tail) = args
                .split_first()
                .ok_or_else(|| format!("{flag} requires a value"))?;
            args = tail;
            value
        } else if switches.contains(&flag) {
            ""
        } else {
            return Err(format!("unexpected option {flag:?}").into());
        };
        if parsed.insert(flag, value).is_some() {
            return Err(format!("duplicate option {flag}").into());
        }
    }
    Ok(parsed)
}
