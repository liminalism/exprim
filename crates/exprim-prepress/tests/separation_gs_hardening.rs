#![cfg(feature = "separation")]

//! Deterministic hardening tests for Ghostscript zero-copy input reuse,
//! per-document immutable snapshot caching, mid-flight cancellation,
//! subprocess timeout reaping, and bounded pipe draining.

use std::{
    fs::{self, File},
    io::BufWriter,
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use exprim_core::test_support::builder::PdfBuilder;
use exprim_prepress::{
    Cancellation, Error, InspectLimits, PrintDocument,
    plate_proof::{MAX_PLATE_PROOF_PIXELS, PlateSet},
    separation::{Backend, BackendChoice, SeparationError, SeparationRequest, separate},
};
use tiff::encoder::{TiffEncoder, colortype::Gray8};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const MOCK_GS_SOURCE: &str = r#"
use std::{
    collections::HashMap,
    env,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    process,
    thread,
    time::Duration,
};

fn read_config(exe: &Path) -> HashMap<String, String> {
    let cfg_path = exe.with_extension("cfg");
    let mut map = HashMap::new();
    if let Ok(text) = fs::read_to_string(cfg_path) {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                map.insert(k.trim().to_owned(), v.trim().to_owned());
            }
        }
    }
    map
}

fn write_pid(cfg: &HashMap<String, String>) {
    if let Some(pid_path) = cfg.get("pid_file") {
        let _ = fs::write(pid_path, process::id().to_string());
    }
}

fn main() {
    let Ok(exe) = env::current_exe() else {
        process::exit(90);
    };
    let cfg = read_config(&exe);
    let args: Vec<String> = env::args().skip(1).collect();

    if args.len() == 1 && args[0] == "--version" {
        if let Some(ms_str) = cfg.get("version_sleep_ms") {
            if let Ok(ms) = ms_str.parse::<u64>() {
                write_pid(&cfg);
                thread::sleep(Duration::from_millis(ms));
            }
        }
        println!("10.08.0-mock");
        return;
    }

    if let Some(log_path) = cfg.get("record_input") {
        if let Some(input) = args.last() {
            if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log_path) {
                let _ = writeln!(file, "{input}");
            }
        }
    }

    if let Some(ms_str) = cfg.get("sleep_ms") {
        if let Ok(ms) = ms_str.parse::<u64>() {
            write_pid(&cfg);
            thread::sleep(Duration::from_millis(ms));
        }
    }

    if let Some(bytes_str) = cfg.get("flood_bytes") {
        if let Ok(total) = bytes_str.parse::<usize>() {
            let chunk = vec![b'E'; 8192];
            let mut out = io::stdout().lock();
            let mut err = io::stderr().lock();
            let mut written = 0usize;
            while written < total {
                let take = chunk.len().min(total - written);
                let _ = out.write_all(&chunk[..take]);
                let _ = err.write_all(&chunk[..take]);
                written += take;
            }
            let _ = out.flush();
            let _ = err.flush();
            process::exit(1);
        }
    }

    let Some(output_arg) = args.iter().find_map(|arg| arg.strip_prefix("-sOutputFile=")) else {
        let _ = writeln!(io::stderr(), "missing -sOutputFile=");
        process::exit(2);
    };
    let Some(template_tiff) = cfg.get("template_tiff") else {
        let _ = writeln!(io::stderr(), "missing template_tiff in mock config");
        process::exit(3);
    };

    let render_path = PathBuf::from(output_arg);
    let Some(parent) = render_path.parent() else {
        process::exit(4);
    };
    for name in [
        "render.tif",
        "render(Cyan).tif",
        "render(Magenta).tif",
        "render(Yellow).tif",
        "render(Black).tif",
    ] {
        if fs::copy(template_tiff, parent.join(name)).is_err() {
            process::exit(5);
        }
    }
}
"#;

static MOCK_GS_BINARY: OnceLock<Result<PathBuf, String>> = OnceLock::new();

fn mock_gs_template_binary() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let result = MOCK_GS_BINARY.get_or_init(|| {
        let exe_dir = std::env::current_exe()
            .map_err(|err| err.to_string())?
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| "test executable has no parent directory".to_owned())?;
        let pid = std::process::id();
        let src_path = exe_dir.join(format!("mock-gs-helper-{pid}.rs"));
        let bin_path = exe_dir.join(format!(
            "mock-gs-helper-{pid}{}",
            std::env::consts::EXE_SUFFIX
        ));
        fs::write(&src_path, MOCK_GS_SOURCE).map_err(|err| err.to_string())?;
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let output = Command::new(rustc)
            .arg("--edition=2024")
            .arg("-O")
            .arg(&src_path)
            .arg("-o")
            .arg(&bin_path)
            .output()
            .map_err(|err| format!("failed to spawn rustc: {err}"))?;
        let _ = fs::remove_file(&src_path);
        if !output.status.success() {
            return Err(format!(
                "rustc failed to compile mock gs: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(bin_path)
    });
    match result {
        Ok(path) => Ok(path.clone()),
        Err(message) => Err(message.clone().into()),
    }
}

fn spawn_mock_gs_instance(dir: &Path, config: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let template = mock_gs_template_binary()?;
    let exe = dir.join(format!("mock-gs{}", std::env::consts::EXE_SUFFIX));
    fs::copy(&template, &exe)?;
    fs::write(exe.with_extension("cfg"), config)?;
    Ok(exe)
}

fn write_gray8_tiff(path: &Path, width: u32, height: u32, fill: u8) -> TestResult {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let mut encoder = TiffEncoder::new(&mut writer)?;
    let data = vec![fill; (width as usize) * (height as usize)];
    encoder.write_image::<Gray8>(width, height, &data)?;
    Ok(())
}

fn two_page_pdf() -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", b"1 0 0 0 k 2 2 10 10 re f");
    pdf.add_object(
        5,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 6 0 R >>",
    );
    pdf.add_stream(6, "", b"0 1 0 0 k 4 4 10 10 re f");
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn nz(value: u32) -> Result<NonZeroU32, Box<dyn std::error::Error>> {
    NonZeroU32::new(value).ok_or_else(|| "expected non-zero u32".into())
}

fn read_logged_paths(log_path: &Path) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(log_path)?;
    Ok(text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(PathBuf::from)
        .collect())
}

fn has_staging_leftovers(parent: &Path) -> Result<bool, Box<dyn std::error::Error>> {
    for entry in fs::read_dir(parent)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(".separate-"))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn wait_for_pid_file(
    pid_path: &Path,
    deadline: Duration,
) -> Result<u32, Box<dyn std::error::Error>> {
    let started = Instant::now();
    while started.elapsed() < deadline {
        if let Ok(text) = fs::read_to_string(pid_path) {
            let trimmed = text.trim();
            if let Ok(pid) = trimmed.parse::<u32>() {
                return Ok(pid);
            }
        }
        thread::sleep(Duration::from_millis(5));
    }
    Err(format!("timed out waiting for pid file {}", pid_path.display()).into())
}

fn process_is_alive(pid: u32) -> Result<bool, Box<dyn std::error::Error>> {
    #[cfg(windows)]
    {
        let output = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let needle = format!(",\"{pid}\",");
        Ok(stdout.contains(&needle))
    }
    #[cfg(unix)]
    {
        let status = Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()?;
        Ok(status.success())
    }
}

#[test]
fn ghostscript_zero_copy_file_reuse_from_open_file() -> TestResult {
    let dir = tempfile::tempdir()?;
    let pdf_path = dir.path().join("catalogue.pdf");
    fs::write(&pdf_path, two_page_pdf())?;
    let canonical_pdf = fs::canonicalize(&pdf_path)?;

    let template_tiff = dir.path().join("plate.tif");
    write_gray8_tiff(&template_tiff, 20, 20, 255)?;
    let log_path = dir.path().join("invocations.log");
    let mock_gs = spawn_mock_gs_instance(
        dir.path(),
        &format!(
            "record_input={}\ntemplate_tiff={}\n",
            log_path.display(),
            template_tiff.display()
        ),
    )?;

    let doc = PrintDocument::open_file(&pdf_path, InspectLimits::default())?;
    assert_eq!(doc.source_path(), Some(canonical_pdf.as_path()));

    let cancel = Cancellation::default();
    let plates = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::GhostscriptOnly {
            executable: mock_gs,
        },
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;

    assert_eq!(plates.backend, Backend::Ghostscript);
    assert_eq!(plates.source.sha256, doc.source().sha256);
    assert_eq!(plates.dimensions(), [20, 20]);

    let logged = read_logged_paths(&log_path)?;
    assert_eq!(logged.len(), 1);
    assert_eq!(
        logged[0], canonical_pdf,
        "expected Ghostscript to receive canonical original file directly without temp copy"
    );
    Ok(())
}

#[test]
fn ghostscript_modified_and_deleted_file_falls_back_to_cached_snapshot() -> TestResult {
    let dir = tempfile::tempdir()?;
    let pdf_path = dir.path().join("mutable.pdf");
    let original_bytes = two_page_pdf();
    fs::write(&pdf_path, &original_bytes)?;
    let canonical_pdf = fs::canonicalize(&pdf_path)?;

    let template_tiff = dir.path().join("plate.tif");
    write_gray8_tiff(&template_tiff, 20, 20, 255)?;
    let log_path = dir.path().join("invocations.log");
    let mock_gs = spawn_mock_gs_instance(
        dir.path(),
        &format!(
            "record_input={}\ntemplate_tiff={}\n",
            log_path.display(),
            template_tiff.display()
        ),
    )?;

    let doc = PrintDocument::open_file(&pdf_path, InspectLimits::default())?;
    // Mutate the file on disk after opening; PrintDocument must never render mutated bytes.
    fs::write(&pdf_path, b"%PDF-1.4\nmutated bytes\n")?;

    let cancel = Cancellation::default();
    let choice = BackendChoice::GhostscriptOnly {
        executable: mock_gs,
    };
    let page1 = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &choice,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    // Delete the file completely before page 2.
    fs::remove_file(&pdf_path)?;
    let page2 = PlateSet::load_page(
        &doc,
        nz(2)?,
        nz(72)?,
        &choice,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;

    assert_eq!(page1.source.sha256, doc.source().sha256);
    assert_eq!(page2.source.sha256, doc.source().sha256);

    let logged = read_logged_paths(&log_path)?;
    assert_eq!(logged.len(), 2);
    assert_ne!(logged[0], canonical_pdf);
    assert_eq!(
        logged[0], logged[1],
        "fallback snapshot must be written once and reused across pages"
    );
    assert_eq!(fs::read(&logged[0])?, original_bytes);

    let snapshot_path = logged[0].clone();
    drop(doc);
    assert!(
        !snapshot_path.exists(),
        "cached snapshot must be removed when PrintDocument drops"
    );
    Ok(())
}

#[test]
fn ghostscript_in_memory_snapshot_reused_and_cleaned_on_drop() -> TestResult {
    let dir = tempfile::tempdir()?;
    let template_tiff = dir.path().join("plate.tif");
    write_gray8_tiff(&template_tiff, 20, 20, 255)?;
    let log_path = dir.path().join("invocations.log");
    let mock_gs = spawn_mock_gs_instance(
        dir.path(),
        &format!(
            "record_input={}\ntemplate_tiff={}\n",
            log_path.display(),
            template_tiff.display()
        ),
    )?;

    let doc = PrintDocument::open(Arc::from(two_page_pdf()), InspectLimits::default())?;
    assert!(doc.source_path().is_none());

    let cancel = Cancellation::default();
    let choice = BackendChoice::GhostscriptOnly {
        executable: mock_gs,
    };
    let _p1 = PlateSet::load_page(
        &doc,
        nz(1)?,
        nz(72)?,
        &choice,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;
    let _p2 = PlateSet::load_page(
        &doc,
        nz(2)?,
        nz(72)?,
        &choice,
        MAX_PLATE_PROOF_PIXELS,
        &cancel,
    )?;

    let logged = read_logged_paths(&log_path)?;
    assert_eq!(logged.len(), 2);
    assert_eq!(
        logged[0], logged[1],
        "in-memory PrintDocument must materialize and reuse a single temp PDF snapshot"
    );
    assert!(logged[0].is_file());

    let snapshot_path = logged[0].clone();
    drop(doc);
    assert!(
        !snapshot_path.exists(),
        "in-memory snapshot temp file must be cleaned up when PrintDocument drops"
    );
    Ok(())
}

#[test]
fn ghostscript_mid_flight_cancellation_terminates_and_reaps_child() -> TestResult {
    let dir = tempfile::tempdir()?;
    let pdf_path = dir.path().join("page.pdf");
    fs::write(&pdf_path, two_page_pdf())?;
    let output_dir = dir.path().join("plates");
    let pid_file = dir.path().join("child.pid");

    let mock_gs = spawn_mock_gs_instance(
        dir.path(),
        &format!("sleep_ms=30000\npid_file={}\n", pid_file.display()),
    )?;

    let flag = Arc::new(AtomicBool::new(false));
    let cancel = Cancellation::new(Arc::clone(&flag));

    let pid_file_for_thread = pid_file.clone();
    let flag_for_thread = Arc::clone(&flag);
    let cancel_trigger = thread::spawn(move || -> Result<Instant, String> {
        let _pid = wait_for_pid_file(&pid_file_for_thread, Duration::from_secs(5))
            .map_err(|err| err.to_string())?;
        thread::sleep(Duration::from_millis(50));
        let tripped_at = Instant::now();
        flag_for_thread.store(true, Ordering::Relaxed);
        Ok(tripped_at)
    });

    let request = SeparationRequest::new(
        &pdf_path,
        &output_dir,
        1,
        72,
        BackendChoice::GhostscriptOnly {
            executable: mock_gs,
        },
    )
    .with_cancellation(cancel)
    .with_timeout(Some(Duration::from_secs(30)));

    let result = separate(&request);
    let tripped_at = cancel_trigger
        .join()
        .map_err(|_| "cancel trigger thread panicked")??;
    let cancel_latency = tripped_at.elapsed();

    assert!(
        matches!(result, Err(SeparationError::Cancelled)),
        "expected Cancelled, got {result:?}"
    );
    assert!(
        cancel_latency < Duration::from_millis(800),
        "cancellation took {cancel_latency:?}, expected < 800 ms"
    );
    assert!(!output_dir.exists());
    assert!(!has_staging_leftovers(dir.path())?);

    let pid: u32 = fs::read_to_string(&pid_file)?.trim().parse()?;
    assert!(
        !process_is_alive(pid)?,
        "cancelled child process {pid} should be terminated and reaped"
    );
    Ok(())
}

#[test]
fn ghostscript_timeout_expires_and_reaps_child() -> TestResult {
    let dir = tempfile::tempdir()?;
    let pdf_path = dir.path().join("page.pdf");
    fs::write(&pdf_path, two_page_pdf())?;
    let output_dir = dir.path().join("plates");
    let pid_file = dir.path().join("child.pid");

    let mock_gs = spawn_mock_gs_instance(
        dir.path(),
        &format!("sleep_ms=30000\npid_file={}\n", pid_file.display()),
    )?;

    let limit = Duration::from_millis(150);
    let request = SeparationRequest::new(
        &pdf_path,
        &output_dir,
        1,
        72,
        BackendChoice::GhostscriptOnly {
            executable: mock_gs.clone(),
        },
    )
    .with_timeout(Some(limit));

    let started = Instant::now();
    let result = separate(&request);
    let elapsed = started.elapsed();

    assert!(
        matches!(result, Err(SeparationError::TimedOut { timeout }) if timeout == limit),
        "expected TimedOut({limit:?}), got {result:?}"
    );
    assert!(
        elapsed < Duration::from_millis(2000),
        "timeout took {elapsed:?}, expected prompt termination"
    );
    assert!(!output_dir.exists());
    assert!(!has_staging_leftovers(dir.path())?);

    let pid: u32 = fs::read_to_string(&pid_file)?.trim().parse()?;
    assert!(
        !process_is_alive(pid)?,
        "timed-out child process {pid} should be terminated and reaped"
    );

    // Also verify PlateSet::load_page_with_timeout forwards timeout and maps to Error::Limit.
    let doc = PrintDocument::open_file(&pdf_path, InspectLimits::default())?;
    let plate_err = PlateSet::load_page_with_timeout(
        &doc,
        nz(1)?,
        nz(72)?,
        &BackendChoice::GhostscriptOnly {
            executable: mock_gs,
        },
        MAX_PLATE_PROOF_PIXELS,
        Some(limit),
        &Cancellation::default(),
    );
    match plate_err {
        Err(Error::Limit(message)) => {
            assert!(
                message.contains("timed out"),
                "expected timeout diagnostic, got: {message}"
            );
        }
        other => return Err(format!("expected Error::Limit on timeout, got {other:?}").into()),
    }
    Ok(())
}

#[test]
fn ghostscript_high_volume_stderr_does_not_deadlock() -> TestResult {
    let dir = tempfile::tempdir()?;
    let pdf_path = dir.path().join("page.pdf");
    fs::write(&pdf_path, two_page_pdf())?;
    let output_dir = dir.path().join("plates");

    // 1 MiB to both stdout and stderr before exiting with code 1.
    let mock_gs = spawn_mock_gs_instance(dir.path(), "flood_bytes=1048576\n")?;

    let request = SeparationRequest::new(
        &pdf_path,
        &output_dir,
        1,
        72,
        BackendChoice::GhostscriptOnly {
            executable: mock_gs,
        },
    )
    .with_timeout(Some(Duration::from_secs(10)));

    let result = separate(&request);
    match result {
        Err(SeparationError::Failed(message)) => {
            assert!(
                message.chars().count() <= 2100,
                "error message was not bounded: {} chars",
                message.chars().count()
            );
            assert!(
                message.contains("..."),
                "expected truncated stderr indicator in: {message}"
            );
        }
        other => return Err(format!("expected Failed with bounded stderr, got {other:?}").into()),
    }
    assert!(!output_dir.exists());
    assert!(!has_staging_leftovers(dir.path())?);
    Ok(())
}

#[test]
fn ghostscript_version_probe_respects_timeout_and_cancellation() -> TestResult {
    let dir = tempfile::tempdir()?;
    let pdf_path = dir.path().join("page.pdf");
    fs::write(&pdf_path, two_page_pdf())?;
    let output_dir = dir.path().join("plates");
    let pid_file = dir.path().join("version.pid");

    let mock_gs = spawn_mock_gs_instance(
        dir.path(),
        &format!("version_sleep_ms=30000\npid_file={}\n", pid_file.display()),
    )?;

    // 1. Timeout during `--version`.
    let limit = Duration::from_millis(150);
    let request = SeparationRequest::new(
        &pdf_path,
        &output_dir,
        1,
        72,
        BackendChoice::GhostscriptOnly {
            executable: mock_gs.clone(),
        },
    )
    .with_timeout(Some(limit));
    let timed_out = separate(&request);
    assert!(
        matches!(timed_out, Err(SeparationError::TimedOut { timeout }) if timeout == limit),
        "expected TimedOut during version probe, got {timed_out:?}"
    );
    let pid: u32 = fs::read_to_string(&pid_file)?.trim().parse()?;
    assert!(!process_is_alive(pid)?);
    let _ = fs::remove_file(&pid_file);

    // 2. Mid-flight cancellation during `--version`.
    let flag = Arc::new(AtomicBool::new(false));
    let cancel = Cancellation::new(Arc::clone(&flag));
    let pid_file_for_thread = pid_file.clone();
    let flag_for_thread = Arc::clone(&flag);
    let trigger = thread::spawn(move || -> Result<(), String> {
        let _ = wait_for_pid_file(&pid_file_for_thread, Duration::from_secs(5))
            .map_err(|err| err.to_string())?;
        thread::sleep(Duration::from_millis(40));
        flag_for_thread.store(true, Ordering::Relaxed);
        Ok(())
    });
    let cancel_req = SeparationRequest::new(
        &pdf_path,
        &output_dir,
        1,
        72,
        BackendChoice::GhostscriptOnly {
            executable: mock_gs,
        },
    )
    .with_cancellation(cancel)
    .with_timeout(Some(Duration::from_secs(30)));
    let cancelled = separate(&cancel_req);
    trigger.join().map_err(|_| "trigger thread panicked")??;
    assert!(
        matches!(cancelled, Err(SeparationError::Cancelled)),
        "expected Cancelled during version probe, got {cancelled:?}"
    );
    let pid2: u32 = fs::read_to_string(&pid_file)?.trim().parse()?;
    assert!(!process_is_alive(pid2)?);
    Ok(())
}

#[test]
fn open_file_validates_regular_file_and_cancellation() -> TestResult {
    let dir = tempfile::tempdir()?;
    // Directory is rejected as non-regular.
    let dir_err = PrintDocument::open_file(dir.path(), InspectLimits::default());
    assert!(matches!(dir_err, Err(Error::Document(_))));

    // Missing file is rejected.
    let missing_err =
        PrintDocument::open_file(dir.path().join("missing.pdf"), InspectLimits::default());
    assert!(matches!(missing_err, Err(Error::Document(_))));

    // Pre-cancelled limits return Cancelled before opening.
    let pdf_path = dir.path().join("valid.pdf");
    fs::write(&pdf_path, two_page_pdf())?;
    let limits = InspectLimits {
        cancellation: Some(Arc::new(AtomicBool::new(true))),
        ..InspectLimits::default()
    };
    let cancelled = PrintDocument::open_file(&pdf_path, limits);
    assert!(matches!(cancelled, Err(Error::Cancelled)));
    Ok(())
}
