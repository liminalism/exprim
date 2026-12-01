//! The GPU vision tools through the MCP server: pdf_layout, pdf_text
//! layout="regions" and dewarp.
//!
//! The schema and failure tests run everywhere. The tests that need the
//! models and a GPU run them when they are there (the models are found as
//! the server finds them: `EXPRIM_MODELS_DIR`, `models/` beside the binary,
//! or the Lege checkout this crate was built against) and otherwise print
//! why they were skipped and pass.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../chaos-tests/tests/fixtures/hello_world.pdf")
}

/// Run the MCP server over `calls` (tool name, arguments) and return each
/// call's result. `models_dir` overrides where it looks for models.
fn call_tools(models_dir: Option<&Path>, calls: &[(&str, Value)]) -> Vec<Value> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_exprim"));
    command
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    match models_dir {
        Some(dir) => command.env("EXPRIM_MODELS_DIR", dir),
        None => command.env_remove("EXPRIM_MODELS_DIR"),
    };
    let mut child = command.spawn().expect("spawn exprim mcp");
    {
        let mut stdin = child.stdin.take().expect("MCP stdin");
        for (id, (name, arguments)) in calls.iter().enumerate() {
            let message = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            });
            serde_json::to_writer(&mut stdin, &message).expect("serialize request");
            stdin.write_all(b"\n").expect("write request delimiter");
        }
    }
    let output = child.wait_with_output().expect("wait for MCP server");
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| {
            let response: Value = serde_json::from_str(line).expect("valid JSON-RPC response");
            response["result"].clone()
        })
        .collect()
}

fn text_of(result: &Value) -> &str {
    result["content"][0]["text"].as_str().unwrap_or_default()
}

/// When `result` failed because the GPU or the models are missing, say so
/// and return true: the caller skips the rest of its test.
fn unavailable(result: &Value, test: &str) -> bool {
    let text = text_of(result);
    if result["isError"] == true && text.contains("unavailable") {
        eprintln!("skipping {test}: {text}");
        return true;
    }
    false
}

#[test]
fn the_vision_tool_and_parameters_are_described() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_exprim"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn exprim mcp");
    {
        let mut stdin = child.stdin.take().expect("MCP stdin");
        stdin
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}\n")
            .expect("write");
    }
    let output = child.wait_with_output().expect("wait");
    let response: Value = serde_json::from_slice(&output.stdout).expect("JSON");
    let tools = response["result"]["tools"].as_array().expect("tools");
    let tool = |name: &str| {
        tools
            .iter()
            .find(|tool| tool["name"] == name)
            .unwrap_or_else(|| panic!("no tool {name}"))
    };

    let layout = tool("pdf_layout");
    let properties = &layout["inputSchema"]["properties"];
    for key in [
        "path",
        "pages",
        "min_confidence",
        "draw",
        "max_edge",
        "password",
    ] {
        assert!(properties.get(key).is_some(), "pdf_layout lacks {key}");
    }
    assert_eq!(layout["annotations"]["readOnlyHint"], true);
    let description = layout["description"].as_str().unwrap();
    // The labels the model emits are named, and the classes it lacks are
    // said to come out as text rather than promised.
    for label in [
        "running-header",
        "page-number",
        "footnote",
        "caption",
        "table",
    ] {
        assert!(description.contains(label), "{label}");
    }
    assert!(description.contains("come out as text"));

    let text = &tool("pdf_text")["inputSchema"]["properties"];
    assert!(
        text["layout"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("regions"))
    );
    assert!(text["dewarp"]["oneOf"].is_array());
    let render = &tool("pdf_render")["inputSchema"]["properties"];
    assert_eq!(render["dewarp"]["type"], "boolean");
}

#[test]
fn missing_models_are_a_clear_tool_error_and_the_server_goes_on() {
    let empty = tempfile::tempdir().expect("temp dir");
    let results = call_tools(
        Some(empty.path()),
        &[
            ("pdf_layout", json!({ "path": fixture() })),
            (
                "pdf_text",
                json!({ "path": fixture(), "layout": "regions" }),
            ),
            ("pdf_render", json!({ "path": fixture(), "dewarp": true })),
            (
                "pdf_text",
                json!({ "path": fixture(), "ocr": "always", "dewarp": true }),
            ),
            ("pdf_inspect", json!({ "path": fixture() })),
        ],
    );
    assert_eq!(results.len(), 5);
    for (result, what) in results[..4]
        .iter()
        .zip(["layout", "layout", "dewarp", "dewarp"])
    {
        assert_eq!(result["isError"], true, "{result}");
        let text = text_of(result);
        assert!(text.contains(&format!("{what} unavailable")), "{text}");
        assert!(text.contains("EXPRIM_MODELS_DIR"), "{text}");
    }
    assert_eq!(results[4]["isError"], false, "{}", results[4]);
}

#[test]
fn dewarp_auto_skips_a_page_with_a_text_layer_and_needs_no_model() {
    let empty = tempfile::tempdir().expect("temp dir");
    let results = call_tools(
        Some(empty.path()),
        &[
            (
                "pdf_text",
                json!({ "path": fixture(), "ocr": "auto", "dewarp": "auto" }),
            ),
            (
                "pdf_text",
                json!({ "path": fixture(), "dewarp": "sideways" }),
            ),
        ],
    );
    assert_eq!(results[0]["isError"], false, "{}", results[0]);
    assert!(text_of(&results[0]).contains("Hello, world!"));
    assert!(!text_of(&results[0]).contains("dewarp"));
    assert_eq!(results[1]["isError"], true);
    assert!(text_of(&results[1]).contains("unknown dewarp mode"));
}

#[test]
fn layout_finds_the_text_of_a_page_on_the_gpu() {
    let results = call_tools(
        None,
        &[
            (
                "pdf_layout",
                json!({ "path": fixture(), "response_format": "json" }),
            ),
            (
                "pdf_layout",
                json!({ "path": fixture(), "draw": true, "max_edge": 400 }),
            ),
        ],
    );
    if unavailable(&results[0], "layout_finds_the_text_of_a_page_on_the_gpu") {
        return;
    }
    let value = &results[0]["structuredContent"];
    assert_eq!(value["model"]["file"], "layout-rfdetr-s.onnx");
    assert!(value["init_ms"].as_f64().is_some(), "first call loads");
    let page = &value["pages"][0];
    let regions = page["regions"].as_array().expect("regions");
    let greeting = regions
        .iter()
        .find(|region| {
            region["text_start"]
                .as_str()
                .is_some_and(|text| text.contains("Hello"))
        })
        .unwrap_or_else(|| panic!("no region holds the greeting: {regions:?}"));
    assert!(["text", "heading"].contains(&greeting["label"].as_str().unwrap()));
    let bbox: Vec<f64> = serde_json::from_value(greeting["bbox"].clone()).unwrap();
    assert!(bbox[0] < bbox[2] && bbox[1] < bbox[3], "{bbox:?}");

    // The second call reuses the loaded model and returns the drawn page.
    let drawn = &results[1];
    assert_eq!(drawn["isError"], false, "{drawn}");
    assert!(!text_of(drawn).contains("loaded on this call"));
    assert_eq!(drawn["content"][1]["type"], "image");
}

#[test]
fn regions_layout_reads_the_page_under_its_labels() {
    let results = call_tools(
        None,
        &[(
            "pdf_text",
            json!({ "path": fixture(), "layout": "regions", "response_format": "json" }),
        )],
    );
    if unavailable(
        &results[0],
        "regions_layout_reads_the_page_under_its_labels",
    ) {
        return;
    }
    let data = &results[0]["structuredContent"]["pages"][0]["data"];
    assert_eq!(data["layout"], "regions");
    let regions = data["regions"].as_array().expect("regions");
    let all: String = regions
        .iter()
        .map(|region| region["text"].as_str().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(all.contains("Hello, world!"), "{all}");
    assert!(all.contains("Goodbye, world!"), "{all}");
    for region in regions {
        assert!(region["label"].is_string() && region["furniture"].is_boolean());
    }
}

#[test]
fn dewarp_returns_a_flat_page_as_rendered() {
    let results = call_tools(
        None,
        &[(
            "pdf_render",
            json!({ "path": fixture(), "dewarp": true, "response_format": "json" }),
        )],
    );
    if unavailable(&results[0], "dewarp_returns_a_flat_page_as_rendered") {
        return;
    }
    let page = &results[0]["structuredContent"]["pages"][0];
    assert_eq!(page["dewarped"], false, "{page}");
    assert_eq!(page["images"].as_array().map(Vec::len), Some(1));
    assert_eq!(results[0]["content"][1]["type"], "image");
}
