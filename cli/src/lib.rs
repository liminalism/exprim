//! Host library for the `exprim` prepress and colour command-line tools.
//!
//! The `exprim` binary in `src/bin/exprim.rs` is a thin wrapper around [`run`];
//! every command is also reachable as a typed function so an external Rust crate
//! can embed the same behaviour without parsing command lines.

use exprim::{
    cie::raster::{Quantiles, summarize},
    cmm::{ColorManagementModule, Intent, Native, Options, builtin, channels},
    icc::{Limits, Profile, Signature},
    prepress,
};
use std::{error::Error, fs::File, io::Read};

/// The boxed error every command entry point returns.
pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Shared executable usage text.
pub const USAGE: &str = "usage: exprim inspect PDF [OPTIONS] | preflight PDF --profile TOML [OPTIONS]
       exprim profile inspect ICC | diff SOURCE DEST [SECOND_DEST | --oracle] [--levels N] [--neutral-focus] [--bpc] [--json]
       exprim proof PDF PRESS_ICC NEW_OUTPUT_DIR [--mode paper|relative] [--display ICC] [--page N] [--dpi N]
       exprim heatmap FIRST.png SECOND.png OUTPUT.png [--threshold DELTA_E00]
       exprim gamut PRESS_ICC L a b [--levels N]
       exprim measure REFERENCE.cgats SAMPLE.cgats [--tolerances iso12647-7-2016|TOML]
       exprim measure profile REFERENCE.cgats PRESS_ICC [--reference-conditions TOML] [--tolerances iso12647-7-2016|TOML]
       exprim ink build PRESS_ICC NEW_ARTIFACT --tac PERCENT [--levels N]
       exprim ink apply PRESS_ICC ARTIFACT C M Y K
       exprim ink link ICC_DEVICE_LINK C M Y K
       exprim separate PDF NEW_OUTPUT_DIR --gs EXECUTABLE [--page N] [--dpi N]
       exprim separate-native PDF NEW_OUTPUT_DIR [--page N] [--dpi N]
       exprim separate-auto PDF NEW_OUTPUT_DIR --gs EXECUTABLE [--page N] [--dpi N]
 Colour options: --intent perceptual|relative|saturation|absolute --backend native|mox|lcms.
 PDF inspection options: --target ICC --compare-intents --bpc --json. Built-ins: srgb, p3, lab";

pub mod fallback;

mod ink;
mod measure;
mod proof;

pub use fallback::{
    Backend, BackendChoice, FallbackReason, SeparationError, SeparationOutcome, SeparationRequest,
};

/// Run the command line from the process arguments.
pub fn run() -> Result<u8> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    dispatch(&args)
}

/// Run one command from already split arguments.
pub fn dispatch(args: &[&str]) -> Result<u8> {
    match args {
        ["profile", "inspect", file] => inspect(file).map(|()| 0),
        ["inspect", file, rest @ ..] => pdf_command(file, false, rest),
        ["preflight", file, rest @ ..] => pdf_command(file, true, rest),
        ["diff", src, dst, rest @ ..] => diff(src, dst, rest).map(|()| 0),
        ["proof", input, press, out, rest @ ..] => {
            proof::proof(input, press, out, rest).map(|()| 0)
        }
        ["heatmap", a, b, out, rest @ ..] => proof::heatmap(a, b, out, rest).map(|()| 0),
        ["gamut", press, l, a, b, rest @ ..] => proof::gamut(press, [l, a, b], rest).map(|()| 0),
        ["measure", "profile", reference, press, rest @ ..] => {
            measure::compare_profile(reference, press, rest)
        }
        ["measure", reference, sample, rest @ ..] => measure::compare(reference, sample, rest),
        ["separate", input, output, rest @ ..] => {
            fallback::run_ghostscript(input, output, rest).map(|_| 0)
        }
        ["separate-native", input, output, rest @ ..] => {
            fallback::run_native(input, output, rest).map(|_| 0)
        }
        ["separate-auto", input, output, rest @ ..] => {
            fallback::run_auto(input, output, rest).map(|outcome| {
                println!("{outcome}");
                0
            })
        }
        ["ink", rest @ ..] => ink::run(rest),
        _ => Err(USAGE.into()),
    }
}

fn load(name: &str) -> Result<Vec<u8>> {
    if matches!(name, "lab" | "srgb" | "p3") {
        return Ok(builtin(name)?);
    }
    let mut bytes = Vec::new();
    File::open(name)?
        .take(Limits::default().bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn open_pdf(
    path: &str,
    limits: &prepress::InspectLimits,
) -> Result<exprim::document::DocumentSnapshot> {
    use exprim::document::{DocumentLimits, DocumentSnapshot};
    use exprim::source::FileReadAtSource;
    use std::sync::Arc;

    let source = Arc::new(FileReadAtSource::open(path)?);
    Ok(DocumentSnapshot::open(
        source,
        DocumentLimits {
            max_pages: limits.max_pages,
            ..DocumentLimits::default()
        },
    )?)
}

fn resolve_backend(name: &str) -> Result<&'static dyn ColorManagementModule> {
    match name {
        "native" => Ok(&Native),
        "mox" => mox(),
        "lcms" => little_cms(),
        other => Err(format!("unknown backend {other:?}").into()),
    }
}

fn pdf_command(path: &str, preflight: bool, mut args: &[&str]) -> Result<u8> {
    let limits = prepress::InspectLimits::default();
    let mut settings = prepress::SimulationTarget::default();
    let mut target_path = None;
    let mut rule_path = None;
    let mut json = false;
    let mut seen = std::collections::BTreeSet::new();
    while let Some((&flag, rest)) = args.split_first() {
        if !seen.insert(flag) {
            return Err(format!("duplicate PDF argument {flag:?}").into());
        }
        args = rest;
        match (flag, rest) {
            ("--target", [value, tail @ ..]) => {
                target_path = Some(*value);
                args = tail;
            }
            ("--profile", [value, tail @ ..]) if preflight => {
                rule_path = Some(*value);
                args = tail;
            }
            ("--intent", [value, tail @ ..]) => {
                settings.primary_intent = intent(value)?;
                args = tail;
            }
            ("--backend", [value, tail @ ..]) => {
                settings.cmm = resolve_backend(value)?;
                args = tail;
            }
            ("--bpc", _) => settings.bpc = true,
            ("--compare-intents", _) => settings.compare_intents = true,
            ("--json", _) => json = true,
            _ => return Err(format!("invalid PDF argument {flag:?}\n{USAGE}").into()),
        }
    }
    if preflight && rule_path.is_none() {
        return Err(format!("preflight requires --profile\n{USAGE}").into());
    }
    let target = target_path.map(load).transpose()?;
    let profile = target
        .as_deref()
        .map(|bytes| Profile::parse(bytes, &Limits::default()))
        .transpose()?;
    settings.destination_profile = profile.as_ref();
    let document = open_pdf(path, &limits)?;
    if let Some(rule_path) = rule_path {
        let mut rules = String::new();
        File::open(rule_path)?
            .take(prepress::MAX_PROFILE_BYTES as u64 + 1)
            .read_to_string(&mut rules)?;
        let profile = prepress::PreflightProfile::from_toml(&rules)?;
        let report = prepress::preflight_with_simulation(&document, &profile, &settings, &limits)?;
        report_preflight(&report, json)?;
        return Ok(if report.has_errors() { 2 } else { 0 });
    }
    report_inspection(
        &prepress::inspect_with_simulation(&document, &settings, &limits)?,
        json,
    )?;
    Ok(0)
}

fn report_preflight(report: &prepress::PreflightReport, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("{}  {} findings", report.profile, report.findings.len());
        for finding in &report.findings {
            println!(
                "{:?} {}  page {}  object {} {}  box {:?}  {}",
                finding.severity,
                serde_json::to_value(finding.code)?,
                finding.page,
                finding.obj_ref.number,
                finding.obj_ref.generation,
                finding.bbox_pt,
                finding.message
            );
        }
        for check in &report.unevaluated_checks {
            println!("Unevaluated {}", serde_json::to_value(check)?);
        }
        report_reproduction(
            report.reproduction.as_ref(),
            report.reproduction_unavailable.as_deref(),
        );
    }
    Ok(())
}

fn report_inspection(report: &prepress::InspectionReport, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!(
        "{} pages, {} output intents, {} embedded ICC profiles",
        report.page_count,
        report.output_intents.len(),
        report.embedded_icc_profiles.len()
    );
    for intent in &report.output_intents {
        println!(
            "Output intent {} {}",
            intent.subtype.as_deref().unwrap_or(""),
            intent.identifier.as_deref().unwrap_or("")
        );
    }
    for spot in &report.spot_colorants {
        println!("Spot {} on {} pages", spot.name, spot.pages.len());
    }
    for page in &report.pages {
        let spaces = page
            .color_spaces_used
            .keys()
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "Page {}  {}  {} overprint draws",
            page.page_index + 1,
            spaces,
            page.overprint_ops
        );
        if let Some(ppi) = page.min_image_ppi {
            println!("  Minimum image resolution {ppi:.1} ppi");
        }
    }
    report_reproduction(
        report.reproduction.as_ref(),
        report.reproduction_unavailable.as_deref(),
    );
    Ok(())
}

fn report_reproduction(report: Option<&prepress::ReproductionReport>, unavailable: Option<&str>) {
    if let Some(reason) = unavailable {
        println!("Press prediction unavailable. {reason}");
    }
    if let Some(report) = report {
        println!(
            "Press prediction using {} on {} vector colours and {} images",
            report.backend,
            report.unique_vector_colors_tested,
            report.image_shifts.len()
        );
        for shift in report.vector_shifts.iter().take(5) {
            println!(
                "  {:.2} Delta E00  {}  page {}  object {} {}",
                shift.delta_e00,
                shift.source_space,
                shift.first_seen.page,
                shift.first_seen.obj_ref.number,
                shift.first_seen.obj_ref.generation
            );
        }
        for limitation in &report.limitations {
            println!("  {limitation}");
        }
    }
}

fn inspect(file: &str) -> Result<()> {
    let data = load(file)?;
    let p = Profile::parse(&data, &Limits::default())?;
    println!(
        "ICC v{} {} {} PCS {} SHA256 {}",
        p.version,
        signature(p.class),
        signature(p.space),
        signature(p.pcs),
        p.hash()
    );
    if let Some(value) = p.description()? {
        println!("Description {value:?}");
    }
    if let Some(value) = p.copyright()? {
        println!("Copyright {value:?}");
    }
    if let Some(value) = p.media_white_point()? {
        println!("Media white XYZ {value:?}");
    }
    if let Some(value) = p.chromatic_adaptation()? {
        println!("Chromatic adaptation {value:?}");
    }
    if let Some(colorants) = p.colorants()? {
        for colorant in colorants {
            let end = colorant.name.iter().position(|&b| b == 0).unwrap_or(32);
            let name = String::from_utf8_lossy(&colorant.name[..end]);
            println!("Colorant {name:?} {:?}", colorant.pcs);
        }
    }
    for (tag, bytes) in p.tags() {
        println!(
            "{} {} {} bytes",
            signature(tag),
            String::from_utf8_lossy(&bytes[..4]),
            bytes.len()
        );
    }
    Ok(())
}

fn signature(s: Signature) -> String {
    String::from_utf8_lossy(&s).escape_debug().to_string()
}

pub(crate) fn mox() -> Result<&'static dyn ColorManagementModule> {
    #[cfg(feature = "oracle-mox")]
    {
        Ok(&exprim::cmm::Mox)
    }
    #[cfg(not(feature = "oracle-mox"))]
    {
        Err("moxcms requires a build with --features oracle-mox".into())
    }
}

pub(crate) fn little_cms() -> Result<&'static dyn ColorManagementModule> {
    #[cfg(feature = "oracle-lcms")]
    {
        Ok(&exprim::cmm::LittleCms)
    }
    #[cfg(not(feature = "oracle-lcms"))]
    {
        Err("Little CMS requires a build with --features oracle-lcms".into())
    }
}

fn intent(name: &str) -> Result<Intent> {
    match name {
        "relative" => Ok(Intent::RelativeColorimetric),
        "absolute" => Ok(Intent::AbsoluteColorimetric),
        "saturation" => Ok(Intent::Saturation),
        "perceptual" => Ok(Intent::Perceptual),
        _ => Err(format!("unknown rendering intent {name:?}").into()),
    }
}

struct DiffArgs<'a> {
    selected_intent: Option<Intent>,
    backend: Option<&'a str>,
    comparison: Option<Option<&'a str>>,
    levels: Option<usize>,
    details: bool,
    neutrals: bool,
    bpc: bool,
}

fn parse_diff_args<'a>(mut args: &[&'a str]) -> Result<DiffArgs<'a>> {
    let mut parsed = DiffArgs {
        selected_intent: None,
        backend: None,
        comparison: None,
        levels: None,
        details: false,
        neutrals: false,
        bpc: false,
    };
    while let Some((&arg, rest)) = args.split_first() {
        args = rest;
        match (arg, rest) {
            ("--intent", [value, tail @ ..]) if parsed.selected_intent.is_none() => {
                parsed.selected_intent = Some(intent(value)?);
                args = tail;
            }
            ("--backend", [value, tail @ ..]) if parsed.backend.is_none() => {
                parsed.backend = Some(*value);
                args = tail;
            }
            ("--oracle", _) if parsed.comparison.is_none() => parsed.comparison = Some(None),
            ("--levels", [value, tail @ ..]) if parsed.levels.is_none() => {
                parsed.levels = Some(value.parse::<usize>()?);
                args = tail;
            }
            ("--json", _) if !parsed.details => parsed.details = true,
            ("--neutral-focus", _) if !parsed.neutrals => parsed.neutrals = true,
            ("--bpc", _) if !parsed.bpc => parsed.bpc = true,
            (path, _) if !path.starts_with("--") && parsed.comparison.is_none() => {
                parsed.comparison = Some(Some(path));
            }
            _ => return Err(format!("invalid diff argument {arg:?}\n{USAGE}").into()),
        }
    }
    Ok(parsed)
}

fn build_diff_grid(space: Signature, levels: usize, neutrals: bool) -> Result<(Vec<u16>, usize)> {
    let dimensions = channels(space)?;
    if !(2..=33).contains(&levels) || (neutrals && space != *b"RGB ") {
        return Err("grid levels must be in 2..=33 and neutral focus requires RGB".into());
    }
    let base_count = levels.pow(dimensions as u32);
    let mut grid = Vec::with_capacity(base_count * dimensions);
    for mut index in 0..base_count {
        for _ in 0..dimensions {
            grid.push(((index % levels) * 65535 / (levels - 1)) as u16);
            index /= levels;
        }
    }
    if neutrals {
        // Preserve the base grid's ordinal and densely sample neutrals with
        // small signed channel perturbations, particularly below 25% RGB.
        for n in (0..=1024).map(|i| (i * 65535 / 1024) as u16) {
            let d = if n <= 16383 { 32 } else { 128 };
            grid.extend([n; 3]);
            for channel in 0..3 {
                let mut lighter = [n; 3];
                lighter[channel] = n.saturating_add(d);
                grid.extend(lighter);
                let mut darker = [n; 3];
                darker[channel] = n.saturating_sub(d);
                grid.extend(darker);
            }
        }
    }
    Ok((grid, dimensions))
}

#[allow(clippy::too_many_arguments)]
fn run_diff_chain(
    source: &Profile<'_>,
    dst: &Profile<'_>,
    pcs_profile: &Profile<'_>,
    engine: &dyn ColorManagementModule,
    grid: &[u16],
    pixels: usize,
    options: Options<'_>,
    details: bool,
) -> Result<(Vec<u16>, Vec<u16>, exprim::cmm::Provenance)> {
    let transform = engine.compile(source, dst, options)?;
    let mut devices = vec![0; pixels * channels(dst.space)?];
    transform.apply(grid, &mut devices)?;
    if !details {
        println!("{:?}", transform.provenance);
    }
    let labs = if dst.bytes() == pcs_profile.bytes() {
        devices.clone()
    } else {
        let to_lab = engine.compile(
            dst,
            pcs_profile,
            Options {
                intent: Intent::RelativeColorimetric,
                ..Default::default()
            },
        )?;
        let mut labs = vec![0; pixels * 3];
        to_lab.apply(&devices, &mut labs)?;
        if !details {
            println!("{:?}", to_lab.provenance);
        }
        labs
    };
    Ok((devices, labs, transform.provenance))
}

#[allow(clippy::too_many_arguments)]
fn print_diff_json(
    source: &Profile<'_>,
    first: &Profile<'_>,
    second: &Profile<'_>,
    pcs_profile: &Profile<'_>,
    second_engine: &dyn ColorManagementModule,
    grid: &[u16],
    dimensions: usize,
    levels: usize,
    neutrals: bool,
    options: Options<'_>,
    first_device: &[u16],
    second_device: &[u16],
    first_lab: &[u16],
    second_lab: &[u16],
    first_provenance: &exprim::cmm::Provenance,
    second_provenance: &exprim::cmm::Provenance,
    device_max: Option<u16>,
    distances: &[f64],
    stats: &exprim::cie::raster::Statistics,
) -> Result<()> {
    let pixels = grid.len() / dimensions;
    let first_channels = channels(first.space)?;
    let second_channels = channels(second.space)?;
    let mut indices: Vec<_> = (0..pixels).collect();
    indices.sort_unstable_by(|&a, &b| distances[b].total_cmp(&distances[a]).then(a.cmp(&b)));
    indices.truncate(10);
    let same_press = first.hash() == second.hash() && first.bytes() != pcs_profile.bytes();
    let shared_readback = if same_press {
        Some(second_engine.compile(
            second,
            pcs_profile,
            Options {
                intent: Intent::RelativeColorimetric,
                ..Options::default()
            },
        )?)
    } else {
        None
    };
    let mut top = Vec::new();
    for index in indices {
        let a = &first_device[index * first_channels..(index + 1) * first_channels];
        let b = &second_device[index * second_channels..(index + 1) * second_channels];
        let lhs = first_lab.as_chunks::<3>().0[index];
        let rhs = second_lab.as_chunks::<3>().0[index];
        let isolated = if let Some(readback) = &shared_readback {
            let mut shared = [0; 3];
            readback.apply(a, &mut shared)?;
            serde_json::json!({
                "first_device_read_by_second_lab": exprim::gamut::lab16(shared)?.components(),
                "forward_stage_delta_e00": exprim::cie::metrics::delta_e_2000(exprim::gamut::lab16(shared)?, exprim::gamut::lab16(rhs)?, [1.; 3])?,
                "readback_stage_delta_e00": exprim::cie::metrics::delta_e_2000(exprim::gamut::lab16(lhs)?, exprim::gamut::lab16(shared)?, [1.; 3])?,
            })
        } else {
            serde_json::Value::Null
        };
        top.push(serde_json::json!({
            "sample": index,
            "source_u16": &grid[index * dimensions..(index + 1) * dimensions],
            "first_device_u16": a,
            "second_device_u16": b,
            "first_lab": exprim::gamut::lab16(lhs)?.components(),
            "second_lab": exprim::gamut::lab16(rhs)?.components(),
            "delta_e00": distances[index],
            "isolated_stages": isolated,
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "samples": pixels,
            "levels": levels,
            "neutral_focus": neutrals,
            "source_sha256": source.hash(),
            "first_destination_sha256": first.hash(),
            "second_destination_sha256": second.hash(),
            "first_backend": first_provenance.backend,
            "second_backend": second_provenance.backend,
            "intent": format!("{:?}", options.intent),
            "bpc": options.bpc,
            "max_device_difference_u16": device_max,
            "mean_delta_e00": stats.mean,
            "p99_delta_e00": stats.p99,
            "max_delta_e00": stats.maximum,
            "top": top,
        }))?
    );
    Ok(())
}

fn diff(src: &str, dst: &str, args: &[&str]) -> Result<()> {
    let parsed = parse_diff_args(args)?;
    let first_engine: &dyn ColorManagementModule = match parsed.backend {
        None | Some("native") => &Native,
        Some(name) => resolve_backend(name)?,
    };
    let (second, second_engine) = match parsed.comparison.flatten() {
        Some(path) => (path, first_engine),
        None if parsed.backend != Some("lcms") => (dst, little_cms()?),
        None => return Err("provide a second destination when selecting --backend lcms".into()),
    };

    let blobs = [load(src)?, load(dst)?, load(second)?, builtin("lab")?];
    let limits = Limits::default();
    let source = Profile::parse(&blobs[0], &limits)?;
    let first = Profile::parse(&blobs[1], &limits)?;
    let second = Profile::parse(&blobs[2], &limits)?;
    let pcs_profile = Profile::parse(&blobs[3], &limits)?;

    let levels = parsed.levels.unwrap_or(5);
    let (grid, dimensions) = build_diff_grid(source.space, levels, parsed.neutrals)?;
    let pixels = grid.len() / dimensions;
    let options = Options {
        intent: parsed
            .selected_intent
            .unwrap_or(Intent::RelativeColorimetric),
        bpc: parsed.bpc,
        ..Default::default()
    };

    let (first_device, first_lab, first_provenance) = run_diff_chain(
        &source,
        &first,
        &pcs_profile,
        first_engine,
        &grid,
        pixels,
        options,
        parsed.details,
    )?;
    let (second_device, second_lab, second_provenance) = run_diff_chain(
        &source,
        &second,
        &pcs_profile,
        second_engine,
        &grid,
        pixels,
        options,
        parsed.details,
    )?;
    let device_max = (first.space == second.space).then(|| {
        first_device
            .iter()
            .zip(&second_device)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0)
    });
    if let Some(max) = device_max.filter(|_| !parsed.details) {
        println!("max device difference {max}/65535");
    }
    let distances = exprim::gamut::distances(&first_lab, &second_lab)?;
    let stats = summarize(
        distances.iter().copied().map(Ok),
        pixels,
        1,
        1.,
        Quantiles::Exact,
    )?;
    if parsed.details {
        return print_diff_json(
            &source,
            &first,
            &second,
            &pcs_profile,
            second_engine,
            &grid,
            dimensions,
            levels,
            parsed.neutrals,
            options,
            &first_device,
            &second_device,
            &first_lab,
            &second_lab,
            &first_provenance,
            &second_provenance,
            device_max,
            &distances,
            &stats,
        );
    }
    println!(
        "grid {pixels} mean {:.6} p99 {:.6} max {:.6} at sample {}",
        stats.mean, stats.p99, stats.maximum, stats.position.0
    );
    Ok(())
}
