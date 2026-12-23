//! `exprim print` CLI shape, against the in-tree hello_world fixture.
//!
//! Everything here is `--dry-run` or `--to-file`: no test may touch a real
//! print queue.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;
use std::process::Command;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../chaos-tests/tests/fixtures/hello_world.pdf")
}

fn bin() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_exprim"));
    cmd.env_remove("RUST_LOG");
    cmd
}

fn json(args: &[&str]) -> serde_json::Value {
    let output = bin()
        .arg("print")
        .arg(fixture())
        .args(args)
        .arg("--json")
        .output()
        .expect("run exprim print");
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_str(&String::from_utf8_lossy(&output.stdout)).expect("json")
}

/// Whether the platform spools PDF natively — the same rule `--dry-run` uses
/// for its assumed device.
const NATIVE_PDF_SPOOL: bool = cfg!(any(target_os = "linux", target_os = "macos"));

#[test]
fn dry_run_reports_the_route_without_spooling() {
    let value = json(&["--dry-run"]);
    assert_eq!(value["schema"], "exprim.agent/v1");
    assert_eq!(value["status"], "ok");
    assert!(value["document"].as_str().unwrap().ends_with(".pdf"));

    let data = &value["data"];
    assert_eq!(data["unit"], "points");
    assert_eq!(data["dry_run"], true);
    assert_eq!(data["page_count"], 1);
    assert_eq!(data["selected_pages"], serde_json::json!([1]));
    assert_eq!(data["device"]["source"], "assumed");
    assert_eq!(data["device"]["accepts_pdf"], NATIVE_PDF_SPOOL);
    assert_eq!(data["options"]["paper"]["name"], "a4");
    assert_eq!(data["options"]["scaling"], "shrink");
    assert_eq!(data["options"]["n_up"], "1");
    assert!(data["compose"]["dpi"].as_f64().unwrap() > 0.0);

    if NATIVE_PDF_SPOOL {
        // A plain 1-up job on a queue that takes PDF needs no composition, so
        // there is no imposition plan to report.
        assert_eq!(data["route"], "pass_through");
        assert_eq!(data["sheets"], serde_json::json!([]));
        assert!(data["sheet_count"].is_null());
    } else {
        assert_eq!(data["route"], "composed");
    }
}

#[cfg(windows)]
#[test]
fn windows_dry_run_uses_one_orientation_without_contacting_the_named_queue() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.pdf");
    std::fs::write(&path, exprim::test_support::builder::multipage_classic(2)).unwrap();
    let output = bin()
        .arg("print")
        .arg(path)
        .args([
            "--dry-run",
            "--scaling",
            "fit",
            "--printer",
            "nonexistent-preview-only-queue",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let data = &value["data"];
    assert_eq!(data["device"]["source"], "assumed");
    let sheets = data["sheets"].as_array().unwrap();
    assert_eq!(sheets.len(), 2);
    assert!(
        sheets
            .iter()
            .all(|sheet| sheet["bounds"] == sheets[0]["bounds"])
    );
}

#[test]
fn queried_file_preview_plans_without_submitting() {
    let dir = tempfile::tempdir().unwrap();
    let value = json(&[
        "--dry-run",
        "--query-device",
        "--to-file",
        dir.path().to_str().unwrap(),
        "--n-up",
        "2",
    ]);
    assert_eq!(value["data"]["device"]["source"], "queried");
    assert_eq!(value["data"]["sheet_count"], 1);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

/// Require each of `keys` in `value` to be a rectangle of four numeric edges.
fn assert_rects(value: &serde_json::Value, keys: &[&str]) {
    for key in keys {
        for edge in ["x0", "y0", "x1", "y1"] {
            assert!(value[key][edge].is_number(), "{key}.{edge}");
        }
    }
}

#[test]
fn dry_run_n_up_reports_every_placement() {
    let data = json(&["--dry-run", "--n-up", "2", "--margin-mm", "10"])["data"].clone();
    assert_eq!(data["route"], "composed");
    assert_eq!(data["options"]["n_up"], "2");
    assert_eq!(data["sheet_count"], 1);
    assert_eq!(data["paper_sheets"], 1);
    assert_eq!(data["total_sides"], 1);
    assert_eq!(data["copies_applied_by"], "spooler");

    let sheets = data["sheets"].as_array().expect("sheets");
    assert_eq!(sheets.len(), 1);
    let sheet = &sheets[0];
    assert_eq!(sheet["index"], 0);
    assert_eq!(sheet["side"], "front");
    assert_eq!(sheet["landscape"], false);
    assert!(sheet["raster"]["width"].as_u64().unwrap() > 0);
    assert_eq!(sheet["raster"]["channels"], 3);
    assert_rects(sheet, &["bounds", "imageable"]);
    // The imageable area is inset by the greater of the user and hardware
    // margins, so it is strictly inside the sheet.
    assert!(sheet["imageable"]["x0"].as_f64().unwrap() > sheet["bounds"]["x0"].as_f64().unwrap());

    let placements = sheet["placements"].as_array().expect("placements");
    assert_eq!(
        placements.len(),
        1,
        "one source page fills one of two cells"
    );
    let placement = &placements[0];
    assert_eq!(placement["source_page"], 1);
    assert_eq!(placement["source_page_index"], 0);
    assert!(placement["scale_x"].as_f64().unwrap() > 0.0);
    assert!(placement["scale_y"].as_f64().unwrap() > 0.0);
    assert_eq!(placement["translate"].as_array().unwrap().len(), 2);
    for key in ["a", "b", "c", "d", "e", "f"] {
        assert!(placement["transform"][key].is_number(), "transform.{key}");
    }
    assert_rects(placement, &["cell", "content", "painted"]);
    // A shrink-to-fit page never overflows its cell, so nothing is clipped.
    assert_eq!(placement["content"], placement["painted"]);
}

#[test]
fn duplex_counts_sides_and_sheets_of_paper_separately() {
    let data = json(&[
        "--dry-run",
        "--n-up",
        "2",
        "--duplex",
        "long",
        "--copies",
        "3",
    ])["data"]
        .clone();
    // One source page, two-up, duplex: one side carries it, the back is
    // blank, and three copies triple the sides the printer will produce.
    assert_eq!(data["sheet_count"], 2);
    assert_eq!(data["paper_sheets"], 1);
    assert_eq!(data["total_sides"], 6);
    assert_eq!(data["copies_applied_by"], "spooler");
    assert_eq!(data["sheets"].as_array().unwrap().len(), 2);
    assert_eq!(data["sheets"][1]["side"], "back");
}

#[test]
fn a_binding_margin_mirrors_onto_the_back_side() {
    // The whole point of a per-edge margin: duplex flips the sheet, so the
    // binding margin has to move to the opposite edge on the back or the
    // gutter lands in the middle of every other page. Uniform margins hide
    // this completely, which is why the CLI has to be able to ask for an
    // asymmetric one.
    let edge = |sheet: &serde_json::Value, name: &str| -> f64 {
        let bounds = &sheet["bounds"];
        let imageable = &sheet["imageable"];
        let value = |v: &serde_json::Value, key: &str| v[key].as_f64().unwrap_or_default();
        match name {
            "left" => value(imageable, "x0"),
            "right" => value(bounds, "x1") - value(imageable, "x1"),
            "bottom" => value(imageable, "y0"),
            _ => value(bounds, "y1") - value(imageable, "y1"),
        }
    };

    // The binding axis is a property of the sheet, not of the option name:
    // long-edge binding mirrors left/right on a portrait sheet and top/bottom
    // on a landscape one. Pin the orientation so the axis is unambiguous.
    let long = json(&[
        "--dry-run",
        "--orientation",
        "portrait",
        "--duplex",
        "long",
        "--margin",
        "36",
        "--margin-left",
        "90",
    ])["data"]
        .clone();
    let sheets = long["sheets"].as_array().expect("sheets");
    assert_eq!(sheets.len(), 2);
    assert!((edge(&sheets[0], "left") - 90.0).abs() < 1e-6);
    assert!((edge(&sheets[0], "right") - 36.0).abs() < 1e-6);
    assert!((edge(&sheets[1], "left") - 36.0).abs() < 1e-6);
    assert!((edge(&sheets[1], "right") - 90.0).abs() < 1e-6);

    // Short-edge binding flips about the other axis, so it moves top and
    // bottom instead.
    let short = json(&[
        "--dry-run",
        "--orientation",
        "portrait",
        "--duplex",
        "short",
        "--margin",
        "36",
        "--margin-top",
        "90",
    ])["data"]
        .clone();
    let sheets = short["sheets"].as_array().expect("sheets");
    assert!((edge(&sheets[0], "top") - 90.0).abs() < 1e-6);
    assert!((edge(&sheets[1], "bottom") - 90.0).abs() < 1e-6);
    assert!((edge(&sheets[1], "top") - 36.0).abs() < 1e-6);
}

#[test]
fn dry_run_echoes_the_options_it_parsed() {
    let data = json(&[
        "--dry-run",
        "--paper",
        "letter",
        "--orientation",
        "landscape",
        "--scaling",
        "50%",
        "--duplex",
        "long",
        "--copies",
        "3",
        "--no-collate",
        "--reverse",
        "--source-box",
        "trim",
        "--gray",
        "--dpi",
        "600",
    ])["data"]
        .clone();
    let options = &data["options"];
    assert_eq!(options["paper"]["name"], "letter");
    assert_eq!(options["paper"]["width_pt"], 612.0);
    assert_eq!(options["orientation"], "landscape");
    assert_eq!(options["scaling"], "50%");
    assert_eq!(options["duplex"], "long");
    assert_eq!(options["copies"], 3);
    assert_eq!(options["collate"], false);
    assert_eq!(options["reverse"], true);
    assert_eq!(options["source_box"], "trim");
    assert_eq!(options["grayscale"], true);
    assert_eq!(data["compose"]["dpi"], 600.0);
    assert_eq!(data["compose"]["grayscale"], true);
    assert_eq!(data["sheets"][0]["raster"]["channels"], 1);
    // A non-crop source box and a scale factor both change page geometry.
    assert_eq!(data["route"], "composed");
}

#[test]
fn to_file_spools_through_the_file_backend() {
    let dir = tempfile::tempdir().expect("tempdir");
    let output = bin()
        .arg("print")
        .arg(fixture())
        .args(["--to-file", &dir.path().display().to_string(), "--json"])
        .output()
        .expect("run exprim print --to-file");
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&output.stdout)).expect("json");
    let data = &value["data"];
    assert_eq!(data["dry_run"], false);
    assert_eq!(data["backend"], "file");
    assert_eq!(data["route"], "pass_through");
    assert_eq!(data["printer"], "file");
    assert!(data["job_id"].as_str().unwrap().starts_with("file-"));
    assert_eq!(data["spooled_to"], dir.path().display().to_string());

    let written: Vec<_> = std::fs::read_dir(dir.path())
        .expect("read spool dir")
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(written, vec!["document-0001.pdf".to_owned()]);
}

#[test]
fn list_printers_enumerates_the_file_backend() {
    let dir = tempfile::tempdir().expect("tempdir");
    let output = bin()
        .args(["print", "--list-printers", "--to-file"])
        .arg(dir.path())
        .arg("--json")
        .output()
        .expect("run exprim print --list-printers");
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&output.stdout)).expect("json");
    let data = &value["data"];
    assert_eq!(data["backend"], "file");
    assert_eq!(data["default"], "file");
    let printers = data["printers"].as_array().expect("printers");
    assert_eq!(printers.len(), 1);
    assert_eq!(printers[0]["id"], "file");
    assert_eq!(printers[0]["is_default"], true);
}

#[test]
fn bad_options_fail_the_command() {
    for args in [
        vec!["--scaling", "bigger"],
        vec!["--scaling", "50"],
        vec!["--n-up", "3"],
        vec!["--paper", "nonsense"],
        vec!["--copies", "0"],
        vec!["--pages", "9-12"],
    ] {
        let output = bin()
            .arg("print")
            .arg(fixture())
            .args(&args)
            .args(["--dry-run", "--json"])
            .output()
            .expect("run exprim print");
        assert!(!output.status.success(), "{args:?} should have failed");
    }
}

fn pdf_with_broken_image(include_square: bool) -> Vec<u8> {
    let mut pdf = exprim::test_support::builder::PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
         /Resources << /XObject << /Bad 5 0 R >> >> /Contents 4 0 R >>",
    );
    let content = if include_square {
        "0 g 5 5 20 20 re f\nq 50 0 0 50 30 30 cm /Bad Do Q\n"
    } else {
        "q 100 0 0 100 0 0 cm /Bad Do Q\n"
    };
    pdf.add_stream(4, "", content.as_bytes());
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 \
         /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode",
        b"not a jpeg",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

#[test]
fn print_warns_on_dropped_image_and_refuses_blank_sheet() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Partial loss: page still paints a square, so the composed print succeeds
    // with a warning naming the dropped image.
    let partial = dir.path().join("partial.pdf");
    std::fs::write(&partial, pdf_with_broken_image(true)).expect("write partial");
    let spool_ok = dir.path().join("spool-ok");
    let output = bin()
        .arg("print")
        .arg(&partial)
        .args(["--n-up", "2", "--dpi", "72", "--to-file"])
        .arg(&spool_ok)
        .arg("--json")
        .output()
        .expect("run exprim print");
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&output.stdout)).expect("json");
    let warnings = value["warnings"].as_array().expect("warnings");
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("1 image(s)")),
        "expected dropped-image warning in {value}"
    );

    // Blank by loss: the only image failed, so the print job fails rather than
    // spooling a blank sheet.
    let blank = dir.path().join("blank.pdf");
    std::fs::write(&blank, pdf_with_broken_image(false)).expect("write blank");
    let spool_fail = dir.path().join("spool-fail");
    let output = bin()
        .arg("print")
        .arg(&blank)
        .args(["--n-up", "2", "--dpi", "72", "--to-file"])
        .arg(&spool_fail)
        .arg("--json")
        .output()
        .expect("run exprim print");
    assert!(
        !output.status.success(),
        "blank-by-loss sheet should have failed, stdout={}",
        String::from_utf8_lossy(&output.stdout)
    );
}
