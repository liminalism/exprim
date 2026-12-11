//! External separation runner: renders one PDF page through a caller-supplied
//! Ghostscript `tiffsep`, decodes the plates, and stages the published output.

use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs,
    io::Read,
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use exprim_core::{
    document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext},
    print_ir::inspect_page_print_metadata,
    source::FileReadAtSource,
};

use crate::{Cancellation, InspectLimits};

use super::{
    CompositeInfo, GS_VERSION_TIMEOUT, MAX_SEPARATION_PIXELS, PROCESS_PLATES, PlateEntry,
    PlateKind, SEPARATION_SCHEMA_VERSION, SeparationError, SeparationReport, TAC_FILE,
    ValidatedPaths, check_cancellation, failed, file_digest, publish_staged, tac_summary,
    tiff_io::{dimensions, write_tac},
    verify_source, write_report_json,
};

const RENDERER_NAME: &str = "ghostscript-tiffsep";
const COMPOSITE_FILE: &str = "composite.tif";

/// Maximum bytes retained from each subprocess pipe (`stdout` and `stderr`).
/// Excess output is drained and discarded so a verbose child can never fill
/// the OS pipe buffer and deadlock.
const MAX_CAPTURE_BYTES: usize = 64 * 1024;

/// Whether `render` must re-hash `paths.input` before invoking Ghostscript.
pub(crate) enum SourceDigestCheck<'a> {
    Verify(&'a str),
    Preverified(&'a str),
}

struct BoundedOutput {
    status: ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// Drop guard guaranteeing a spawned child is killed and reaped on early return or unwind.
struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        match self.child.as_mut() {
            Some(child) => child.try_wait(),
            None => Ok(None),
        }
    }

    fn disarm(&mut self) {
        self.child = None;
    }

    fn terminate_and_reap(&mut self) {
        if let Some(mut child) = self.child.take() {
            // Ignore InvalidInput (already exited).
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.terminate_and_reap();
    }
}

/// Render one page with Ghostscript and publish the staged directory.
pub(crate) fn render(
    paths: &ValidatedPaths,
    executable: &Path,
    page: NonZeroU32,
    dpi: NonZeroU32,
    source_check: SourceDigestCheck<'_>,
    cancellation: &Cancellation,
    timeout: Option<Duration>,
) -> Result<SeparationReport, SeparationError> {
    check_cancellation(cancellation)?;

    let gs = fs::canonicalize(executable)
        .map_err(|err| failed(format!("cannot open {}: {err}", executable.display())))?;
    if !gs.is_file() {
        return Err(SeparationError::InvalidArgument(format!(
            "{} is not an executable file",
            gs.display()
        )));
    }

    validate_page_budget(&paths.input, page, dpi, cancellation)?;
    check_cancellation(cancellation)?;

    let version = gs_version(&gs, cancellation, timeout)?;
    let digest = match source_check {
        SourceDigestCheck::Verify(expected_source) => {
            let actual = file_digest(&paths.input)?;
            verify_source(expected_source, &actual)?;
            actual
        }
        SourceDigestCheck::Preverified(expected_source) => expected_source.to_owned(),
    };
    check_cancellation(cancellation)?;

    let staging = tempfile::Builder::new()
        .prefix(".separate-")
        .tempdir_in(&paths.parent)
        .map_err(failed)?;
    let staged = staging.path();
    let render_path = staged.join("render.tif");

    let mut command = Command::new(&gs);
    command
        .arg("-dSAFER")
        .arg("-dBATCH")
        .arg("-dNOPAUSE")
        .arg("-dUseCropBox")
        .arg("-dTIFFDateTime=false")
        .arg("-sDEVICE=tiffsep")
        .arg(format!("-r{}", dpi.get()))
        .arg(format!("-dFirstPage={}", page.get()))
        .arg(format!("-dLastPage={}", page.get()));
    let mut output_argument = OsString::from("-sOutputFile=");
    output_argument.push(&render_path);
    command.arg(output_argument).arg(&paths.input);

    let result = run_command_cancellable(&mut command, cancellation, timeout)?;
    let stderr = String::from_utf8_lossy(&result.stderr);
    if !result.status.success() {
        return Err(failed(format!(
            "Ghostscript failed with {}: {}",
            result.status,
            bounded(&stderr)
        )));
    }
    check_cancellation(cancellation)?;

    let (composite, mut plates) = collect_plates(staged)?;
    let mut process_paths = Vec::with_capacity(PROCESS_PLATES.len());
    for name in PROCESS_PLATES {
        let path = plates
            .get(name)
            .ok_or_else(|| failed(format!("Ghostscript omitted the {name} process separation")))?;
        process_paths.push(path.as_path());
    }
    let process_paths: [&Path; 4] = process_paths
        .try_into()
        .map_err(|_| failed("process plate count mismatch"))?;

    let (render_width, render_height) = dimensions(&composite)?;
    if u64::from(render_width) * u64::from(render_height) > MAX_SEPARATION_PIXELS {
        return Err(SeparationError::Limit(
            "rendered composite exceeds the raster budget".into(),
        ));
    }

    let (tac_width, tac_height, max_units) =
        write_tac(process_paths, &staged.join(TAC_FILE), cancellation)?;
    if (tac_width, tac_height) != (render_width, render_height) {
        return Err(failed(
            "separation plates do not match the composite raster",
        ));
    }

    let mut plate_entries = Vec::with_capacity(plates.len());
    for name in PROCESS_PLATES {
        let path = plates
            .remove(name)
            .ok_or_else(|| failed(format!("Ghostscript omitted the {name} process separation")))?;
        plate_entries.push(plate_entry(name.to_owned(), PlateKind::Process, &path)?);
    }
    for (name, path) in plates {
        plate_entries.push(plate_entry(name, PlateKind::Spot, &path)?);
    }

    let warnings: Vec<_> = stderr
        .lines()
        .map(str::trim)
        .filter(|line| line.to_ascii_lowercase().contains("substitut"))
        .map(str::to_owned)
        .collect();

    let report = SeparationReport {
        schema_version: SEPARATION_SCHEMA_VERSION,
        renderer: RENDERER_NAME.to_owned(),
        renderer_version: version,
        source_sha256: digest,
        page: page.get(),
        dpi: dpi.get(),
        width: render_width,
        height: render_height,
        composite: Some(CompositeInfo {
            file: COMPOSITE_FILE.to_owned(),
            provenance: "ghostscript-tiffsep-alternate-colours".to_owned(),
            note: "Ghostscript renders spot inks with alternate colours in the composite"
                .to_owned(),
        }),
        plates: plate_entries,
        tac: tac_summary(max_units),
        warnings,
    };
    write_report_json(staged, &report)?;
    check_cancellation(cancellation)?;
    publish_staged(staging, &paths.output)?;
    Ok(report)
}

fn validate_page_budget(
    input: &Path,
    page: NonZeroU32,
    dpi: NonZeroU32,
    cancellation: &Cancellation,
) -> Result<(), SeparationError> {
    let limits = InspectLimits::default();
    let source = Arc::new(FileReadAtSource::open(input).map_err(failed)?);
    let document = DocumentSnapshot::open(
        source,
        DocumentLimits {
            max_pages: limits.max_pages,
            ..DocumentLimits::default()
        },
    )
    .map_err(failed)?;

    let index = page.get() - 1;
    if index >= document.page_count() {
        return Err(SeparationError::InvalidArgument(format!(
            "page {} is outside 1..={}",
            page.get(),
            document.page_count()
        )));
    }
    let page_index = PageIndex(index);
    let page_ref = document.page(page_index).map_err(failed)?;
    let mut context = ParseContext::new();
    context.set_cancellation_flag(cancellation.flag());
    let metadata =
        inspect_page_print_metadata(&document, page_index, &mut context).map_err(|err| {
            if context.is_cancelled() {
                SeparationError::Cancelled
            } else {
                failed(err)
            }
        })?;

    let user_unit = metadata.user_unit;
    if !(user_unit.is_finite() && user_unit > 0.0) {
        return Err(failed("page UserUnit is not a positive finite number"));
    }
    let crop = page_ref.crop_box;
    let (x0, x1) = ordered(crop[0], crop[2]);
    let (y0, y1) = ordered(crop[1], crop[3]);
    let width_pt = (x1 - x0) * user_unit;
    let height_pt = (y1 - y0) * user_unit;
    if !(width_pt.is_finite() && height_pt.is_finite() && width_pt > 0.0 && height_pt > 0.0) {
        return Err(failed("page CropBox is empty"));
    }
    let dpi_f = f64::from(dpi.get());
    let width = raster_dimension(width_pt, dpi_f)?;
    let height = raster_dimension(height_pt, dpi_f)?;
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_SEPARATION_PIXELS {
        return Err(SeparationError::Limit(format!(
            "requested raster {width}x{height} exceeds the {MAX_SEPARATION_PIXELS} pixel budget"
        )));
    }
    Ok(())
}

fn plate_entry(name: String, kind: PlateKind, path: &Path) -> Result<PlateEntry, SeparationError> {
    let file = path
        .file_name()
        .and_then(|leaf| leaf.to_str())
        .ok_or_else(|| failed("separation plate filename is not UTF-8"))?
        .to_owned();
    Ok(PlateEntry { name, kind, file })
}

fn ordered(a: f64, b: f64) -> (f64, f64) {
    if a <= b { (a, b) } else { (b, a) }
}

fn raster_dimension(points: f64, dpi: f64) -> Result<u32, SeparationError> {
    let value = (points * dpi / 72.0).ceil();
    if !(value.is_finite() && value >= 1.0 && value <= f64::from(u32::MAX)) {
        return Err(failed("page dimensions do not produce a valid raster"));
    }
    Ok(value as u32)
}

fn gs_version(
    gs: &Path,
    cancellation: &Cancellation,
    timeout: Option<Duration>,
) -> Result<String, SeparationError> {
    let mut command = Command::new(gs);
    command.arg("--version");
    let version_timeout = Some(match timeout {
        Some(limit) => limit.min(GS_VERSION_TIMEOUT),
        None => GS_VERSION_TIMEOUT,
    });
    let output = run_command_cancellable(&mut command, cancellation, version_timeout)?;
    if !output.status.success() {
        return Err(failed(format!("{} --version failed", gs.display())));
    }
    let version = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if version.is_empty() {
        return Err(failed("Ghostscript reported no version"));
    }
    Ok(version)
}

fn run_command_cancellable(
    command: &mut Command,
    cancellation: &Cancellation,
    timeout: Option<Duration>,
) -> Result<BoundedOutput, SeparationError> {
    check_cancellation(cancellation)?;

    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = command.spawn().map_err(failed)?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let mut guard = ChildGuard::new(child);

    let stdout_handle = match stdout_pipe {
        Some(pipe) => Some(spawn_pipe_drain(pipe).map_err(failed)?),
        None => None,
    };
    let stderr_handle = match stderr_pipe {
        Some(pipe) => Some(spawn_pipe_drain(pipe).map_err(failed)?),
        None => None,
    };

    let started = Instant::now();
    loop {
        if let Some(status) = guard.try_wait().map_err(failed)? {
            guard.disarm();
            let stdout = join_drain(stdout_handle);
            let stderr = join_drain(stderr_handle);
            return Ok(BoundedOutput {
                status,
                stdout,
                stderr,
            });
        }
        if cancellation.is_cancelled() {
            guard.terminate_and_reap();
            let _ = join_drain(stdout_handle);
            let _ = join_drain(stderr_handle);
            return Err(SeparationError::Cancelled);
        }
        let elapsed = started.elapsed();
        if let Some(limit) = timeout
            && elapsed >= limit
        {
            guard.terminate_and_reap();
            let _ = join_drain(stdout_handle);
            let _ = join_drain(stderr_handle);
            return Err(SeparationError::TimedOut { timeout: limit });
        }
        let mut sleep_for = poll_interval(elapsed);
        if let Some(limit) = timeout {
            let remaining = limit.saturating_sub(elapsed);
            if remaining.is_zero() {
                continue;
            }
            sleep_for = sleep_for.min(remaining);
        }
        thread::sleep(sleep_for);
    }
}

fn spawn_pipe_drain<R: Read + Send + 'static>(
    mut reader: R,
) -> std::io::Result<thread::JoinHandle<Vec<u8>>> {
    thread::Builder::new()
        .name("gs-pipe-drain".into())
        .spawn(move || {
            let mut captured = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(read) => {
                        if captured.len() < MAX_CAPTURE_BYTES {
                            let remaining = MAX_CAPTURE_BYTES - captured.len();
                            let take = read.min(remaining);
                            captured.extend_from_slice(&buf[..take]);
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            captured
        })
}

fn join_drain(handle: Option<thread::JoinHandle<Vec<u8>>>) -> Vec<u8> {
    handle.and_then(|join| join.join().ok()).unwrap_or_default()
}

fn poll_interval(elapsed: Duration) -> Duration {
    if elapsed < Duration::from_millis(200) {
        Duration::from_millis(10)
    } else if elapsed < Duration::from_secs(2) {
        Duration::from_millis(25)
    } else {
        Duration::from_millis(50)
    }
}

fn bounded(text: &str) -> String {
    const LIMIT: usize = 2000;
    let text = text.trim();
    match text.char_indices().nth(LIMIT) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_owned(),
    }
}

/// Rename Ghostscript's `<base>.tif` and `<base>(<Name>).tif` outputs into
/// stable local leaves, refusing anything unexpected.
fn collect_plates(staged: &Path) -> Result<(PathBuf, BTreeMap<String, PathBuf>), SeparationError> {
    let composite = staged.join(COMPOSITE_FILE);
    let mut entries = Vec::new();
    for entry in fs::read_dir(staged).map_err(failed)? {
        let entry = entry.map_err(failed)?;
        entries.push(entry.path());
    }
    let mut plates = BTreeMap::new();
    for path in entries {
        if !path.is_file() {
            return Err(failed(format!(
                "Ghostscript emitted a nonregular entry {}",
                path.display()
            )));
        }
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| failed("Ghostscript emitted a non-UTF-8 filename"))?
            .to_owned();
        if file_name == "render.tif" {
            if composite.symlink_metadata().is_ok() {
                return Err(failed(format!(
                    "duplicate composite TIFF {}",
                    composite.display()
                )));
            }
            fs::rename(&path, &composite).map_err(failed)?;
            continue;
        }
        let name = file_name
            .strip_prefix("render(")
            .and_then(|rest| rest.strip_suffix(").tif"))
            .ok_or_else(|| failed(format!("unexpected Ghostscript output {file_name:?}")))?;
        if name.is_empty() || name == "." || name == ".." {
            return Err(failed(format!("invalid separation name {name:?}")));
        }
        if name.contains(['/', '\\']) {
            return Err(failed(format!(
                "separation name {name:?} is not a local leaf"
            )));
        }
        let leaf = format!("{name}.tif");
        let destination = staged.join(&leaf);
        if destination.symlink_metadata().is_ok() {
            return Err(failed(format!(
                "separation {name:?} would overwrite {leaf}"
            )));
        }
        if plates
            .insert(name.to_owned(), destination.clone())
            .is_some()
        {
            return Err(failed(format!("duplicate separation {name:?}")));
        }
        fs::rename(&path, destination).map_err(failed)?;
    }
    if !composite.is_file() {
        return Err(failed("Ghostscript emitted no composite TIFF"));
    }
    Ok((composite, plates))
}
