//! Text the page does not show: a box, an image or an annotation drawn over
//! text that is still in the text layer. pdf_check lists it with its box and
//! pdf_text warns on the page; paint beside text, translucent paint, text
//! markup and a scan's invisible OCR layer stay silent.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use exprim::test_support::builder::{self, PdfBuilder};
use serde_json::{Value, json};

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).expect("write fixture");
    path
}

/// The `pdf_check` and `pdf_text` results for page 1 of `path`, as JSON.
fn check_and_text(path: &Path) -> (Value, Value) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_exprim"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn exprim mcp");
    {
        let mut stdin = child.stdin.take().expect("MCP stdin");
        let path = path.to_str().expect("utf-8 path");
        for (id, name) in ["pdf_check", "pdf_text"].iter().enumerate() {
            let request = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": {
                    "path": path, "pages": "1", "response_format": "json"
                } }
            });
            serde_json::to_writer(&mut stdin, &request).expect("serialize request");
            stdin.write_all(b"\n").expect("write request delimiter");
        }
    }
    let output = child.wait_with_output().expect("wait for MCP server");
    let results: Vec<Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).expect("JSON-RPC response"))
        .map(|response| response["result"]["structuredContent"].clone())
        .collect();
    assert_eq!(
        results.len(),
        2,
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    (results[0].clone(), results[1].clone())
}

/// The findings of `check` with one of the hidden-text codes.
fn hidden_findings(check: &Value) -> Vec<Value> {
    check["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .filter(|finding| {
            matches!(
                finding["code"].as_str(),
                Some("text-covered" | "annotation-covers-text" | "text-under-page-image")
            )
        })
        .cloned()
        .collect()
}

fn page_warnings(text: &Value) -> Vec<String> {
    text["pages"][0]["warnings"]
        .as_array()
        .map(|warnings| {
            warnings
                .iter()
                .map(|warning| warning.as_str().unwrap_or_default().to_owned())
                .collect()
        })
        .unwrap_or_default()
}

fn assert_box_near(finding: &Value, expected: [f64; 4]) {
    let found = &finding["boxes"][0];
    for (index, want) in expected.iter().enumerate() {
        let got = found[index].as_f64().expect("a box");
        assert!((got - want).abs() < 0.5, "box {found} is not {expected:?}");
    }
}

#[test]
fn a_white_box_over_text_is_text_covered_with_its_box_and_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "white.pdf", &builder::white_rect_replacement());
    let (check, text) = check_and_text(&path);

    let found = hidden_findings(&check);
    assert_eq!(found.len(), 1, "{check}");
    let finding = &found[0];
    assert_eq!(finding["code"], "text-covered");
    assert_eq!(finding["severity"], "warning");
    assert_eq!(finding["pages"], "1");
    assert_box_near(finding, [70.0, 705.0, 265.0, 735.0]);
    let message = finding["message"].as_str().unwrap();
    assert!(message.contains("an opaque fill"), "{message}");
    assert!(message.contains("Cumulative GPA: 2"), "{message}");
    assert!(message.contains("3.84"), "{message}");

    // The covered text is still returned, under a warning that names it.
    assert!(
        text["pages"][0]["data"]["text"]
            .as_str()
            .unwrap()
            .contains("2.84")
    );
    let warnings = page_warnings(&text);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].starts_with("text not visible on the page:"),
        "{warnings:?}"
    );
    assert!(warnings[0].contains("Cumulative GPA: 2"), "{warnings:?}");
}

#[test]
fn an_image_patch_and_a_box_in_a_form_cover_text_too() {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes, what) in [
        (
            "image.pdf",
            builder::image_patch_over_text(),
            "an opaque image",
        ),
        (
            "form.pdf",
            builder::form_rect_replacement(),
            "an opaque fill",
        ),
    ] {
        let path = write(dir.path(), name, &bytes);
        let (check, text) = check_and_text(&path);
        let found = hidden_findings(&check);
        assert_eq!(found.len(), 1, "{name}: {check}");
        assert_eq!(found[0]["code"], "text-covered", "{name}");
        let message = found[0]["message"].as_str().unwrap();
        assert!(message.contains(what), "{name}: {message}");
        assert!(message.contains("Cumulative GPA: 2"), "{name}: {message}");
        assert_eq!(page_warnings(&text).len(), 1, "{name}");
    }
}

#[test]
fn paint_beside_text_translucent_paint_and_plain_text_are_silent() {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in [
        ("plain.pdf", builder::gpa_text_page()),
        ("elsewhere.pdf", builder::grey_rect_elsewhere()),
        ("translucent.pdf", builder::translucent_rect_over_text()),
    ] {
        let path = write(dir.path(), name, &bytes);
        let (check, text) = check_and_text(&path);
        assert!(hidden_findings(&check).is_empty(), "{name}: {check}");
        assert!(page_warnings(&text).is_empty(), "{name}: {text}");
    }
}

#[test]
fn an_annotation_over_text_is_reported_and_a_redaction_warns() {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes, subtype, severity) in [
        (
            "freetext.pdf",
            builder::freetext_overlay(),
            "FreeText",
            "note",
        ),
        ("stamp.pdf", builder::stamp_image_overlay(), "Stamp", "note"),
        ("redact.pdf", builder::redact_overlay(), "Redact", "warning"),
    ] {
        let path = write(dir.path(), name, &bytes);
        let (check, text) = check_and_text(&path);
        let found = hidden_findings(&check);
        assert_eq!(found.len(), 1, "{name}: {check}");
        assert_eq!(found[0]["code"], "annotation-covers-text", "{name}");
        assert_eq!(found[0]["severity"], severity, "{name}");
        let message = found[0]["message"].as_str().unwrap();
        assert!(
            message.contains(&format!("a {subtype} annotation")),
            "{name}: {message}"
        );
        assert!(
            message.contains("Cumulative GPA: 2.84"),
            "{name}: {message}"
        );
        assert_eq!(page_warnings(&text).len(), 1, "{name}: {text}");
    }
}

#[test]
fn text_markup_widgets_and_annotations_beside_text_are_silent() {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in [
        ("highlight.pdf", builder::highlight_over_text()),
        ("widget.pdf", builder::widget_over_text()),
        ("freetext-elsewhere.pdf", builder::freetext_elsewhere()),
    ] {
        let path = write(dir.path(), name, &bytes);
        let (check, text) = check_and_text(&path);
        assert!(hidden_findings(&check).is_empty(), "{name}: {check}");
        assert!(page_warnings(&text).is_empty(), "{name}: {text}");
    }
}

#[test]
fn a_scans_invisible_ocr_layer_is_not_covered_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "scan.pdf", &builder::raster_scan(1, true));
    let (check, text) = check_and_text(&path);
    assert!(hidden_findings(&check).is_empty(), "{check}");
    assert!(page_warnings(&text).is_empty(), "{text}");
}

/// A scan whose OCR text is drawn in a visible mode and the page image over
/// it, as some OCR tools write it.
fn scan_over_visible_text() -> Vec<u8> {
    let mut builder = PdfBuilder::new();
    builder.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
    builder.add_object(
        2,
        "<</Type/Pages/Kids[3 0 R]/Count 1/MediaBox[0 0 612 792]>>",
    );
    builder.add_object(
        3,
        "<</Type/Page/Parent 2 0 R/Contents 4 0 R/Resources<</XObject<</Im 5 0 R>>/Font<</F1 6 0 R>>>>>>",
    );
    builder.add_stream(
        4,
        "",
        b"BT /F1 12 Tf 72 720 Td (scanned line one) Tj 0 -14 Td (scanned line two) Tj ET\n\
          q 612 0 0 792 0 0 cm /Im Do Q",
    );
    builder.add_stream(
        5,
        "/Type/XObject/Subtype/Image/Width 8/Height 8/BitsPerComponent 8/ColorSpace/DeviceGray",
        &[0xee; 64],
    );
    builder.add_object(6, "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>");
    builder.finish_classic_xref("/Root 1 0 R");
    builder.into_bytes()
}

#[test]
fn a_page_image_over_its_own_text_is_a_note_not_hidden_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "scan-over-text.pdf", &scan_over_visible_text());
    let (check, text) = check_and_text(&path);
    let found = hidden_findings(&check);
    assert_eq!(found.len(), 1, "{check}");
    assert_eq!(found[0]["code"], "text-under-page-image");
    assert_eq!(found[0]["severity"], "note");
    assert!(page_warnings(&text).is_empty(), "{text}");
}
