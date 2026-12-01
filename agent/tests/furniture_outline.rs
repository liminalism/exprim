//! Running furniture and the inferred outline, through the real tool path.
//!
//! The document is a small synthetic book: a running head, an alternating
//! folio and a "Page n" foot on every page, a title page, and three chapters
//! set in larger bold type. Nothing about it is a private document.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use exprim_agent::{Bounds, SnapshotCache};
use serde_json::{Value, json};

const PAGES: usize = 30;
const HEAD: &str = "THE ART OF TESTING";
const WORDS: [&str; 12] = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima",
];

/// Pages (one-based) on which a chapter starts, and its title.
fn chapter_at(page: usize) -> Option<&'static str> {
    match page {
        2 => Some("Chapter 1 The Beginning"),
        12 => Some("Chapter 2 The Middle"),
        22 => Some("Chapter 3 The End"),
        _ => None,
    }
}

fn text(x: f64, y: f64, font: &str, size: f64, string: &str) -> String {
    format!("BT /{font} {size} Tf {x} {y} Td ({string}) Tj ET\n")
}

fn page_stream(page: usize) -> String {
    let mut out = String::new();
    if page > 1 {
        out.push_str(&text(220.0, 765.0, "F1", 9.0, HEAD));
        let folio_x = if page.is_multiple_of(2) { 500.0 } else { 80.0 };
        out.push_str(&text(folio_x, 765.0, "F1", 9.0, &page.to_string()));
        out.push_str(&text(270.0, 30.0, "F1", 9.0, &format!("Page {page}")));
    }
    let mut y = 690.0;
    if page == 1 {
        out.push_str(&text(150.0, 600.0, "F2", 30.0, "A Treatise on Testing"));
        y = 520.0;
    }
    if let Some(title) = chapter_at(page) {
        out.push_str(&text(72.0, y, "F2", 20.0, title));
        y -= 50.0;
    }
    for line in 0..18 {
        let a = WORDS[(page + line) % WORDS.len()];
        let b = WORDS[(page * 3 + line * 5) % WORDS.len()];
        let body = format!("Line {line} of page {page} says {a} and then {b} and goes on a while");
        out.push_str(&text(72.0, y, "F1", 11.0, &body));
        y -= 14.0;
    }
    out
}

/// A minimal valid PDF of [`PAGES`] pages in Helvetica and Helvetica-Bold.
fn book() -> Vec<u8> {
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        String::new(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".into(),
    ];
    let mut kids = Vec::new();
    for page in 1..=PAGES {
        let stream = page_stream(page);
        let content = objects.len() + 2;
        kids.push(format!("{} 0 R", objects.len() + 1));
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R \
             /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>"
        ));
        objects.push(format!(
            "<< /Length {} >>\nstream\n{stream}endstream",
            stream.len()
        ));
    }
    objects[1] = format!(
        "<< /Type /Pages /Kids [{}] /Count {PAGES} >>",
        kids.join(" ")
    );
    let mut bytes = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(bytes.len());
        bytes.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", index + 1).as_bytes());
    }
    let xref = bytes.len();
    bytes.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        bytes.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    bytes.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    bytes
}

fn write_book(dir: &Path) -> PathBuf {
    let path = dir.join("book.pdf");
    std::fs::write(&path, book()).expect("write book");
    path
}

/// Call tools on one `exprim mcp` process and return each tool result.
fn call_tools(calls: &[(&str, Value)]) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_exprim"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn exprim mcp");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        for (id, (name, arguments)) in calls.iter().enumerate() {
            let request = json!({
                "jsonrpc": "2.0", "id": id + 1, "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            });
            writeln!(stdin, "{request}").expect("write request");
        }
    }
    let output = child.wait_with_output().expect("server output");
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).expect("json response")["result"].clone())
        .collect()
}

fn reply_text(result: &Value) -> String {
    result["content"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

#[test]
fn furniture_is_kept_marked_or_omitted_on_request() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_book(dir.path());
    let path = path.to_str().unwrap();
    let page = |furniture: Option<&str>, layout: &str| {
        let mut arguments = json!({ "path": path, "pages": "7", "layout": layout });
        if let Some(mode) = furniture {
            arguments["furniture"] = json!(mode);
        }
        arguments
    };
    let results = call_tools(&[
        ("pdf_text", page(None, "plain")),
        ("pdf_text", page(Some("keep"), "plain")),
        ("pdf_text", page(Some("omit"), "plain")),
        ("pdf_text", page(Some("mark"), "plain")),
        ("pdf_text", page(Some("omit"), "blocks")),
        ("pdf_text", page(Some("mark"), "blocks")),
        ("pdf_text", page(Some("omit"), "physical")),
        ("pdf_text", page(Some("omit"), "words")),
    ]);

    // Default and explicit keep are the page as it is, head and foot included.
    let kept = reply_text(&results[0]);
    assert_eq!(kept, reply_text(&results[1]));
    assert!(kept.contains(HEAD) && kept.contains("Page 7"), "{kept}");

    let omitted = reply_text(&results[2]);
    assert!(!omitted.contains(HEAD), "{omitted}");
    assert!(!omitted.contains("Page 7"), "{omitted}");
    assert!(omitted.contains("Line 0 of page 7"), "{omitted}");
    assert!(omitted.contains("Line 17 of page 7"), "{omitted}");
    assert!(
        omitted.contains("left out: running head, page number, running foot"),
        "{omitted}"
    );
    assert!(
        !omitted.contains("\n\n\n"),
        "no blank lines left behind: {omitted:?}"
    );

    let marked = reply_text(&results[3]);
    assert!(
        marked.contains(&format!("[running head] {HEAD}")),
        "{marked}"
    );
    assert!(marked.contains("[page number] 7"), "{marked}");
    assert!(marked.contains("[running foot] Page 7"), "{marked}");
    let body_at = marked.find("Line 0 of page 7").expect("body");
    assert!(
        marked.find("[running head]").unwrap() < body_at,
        "head comes first"
    );
    assert!(
        marked.find("[running foot]").unwrap() > body_at,
        "foot comes last"
    );

    for blocks in [&results[4], &results[5]] {
        assert!(reply_text(blocks).contains("Line 0 of page 7"));
    }
    assert!(!reply_text(&results[4]).contains(HEAD));
    assert!(reply_text(&results[5]).contains(&format!("[running head] {HEAD}")));
    assert!(!reply_text(&results[6]).contains("Page 7"));
    let words = reply_text(&results[7]);
    assert!(
        words.contains("page 7") || words.contains("Line"),
        "{words}"
    );
}

#[test]
fn furniture_is_reported_in_the_structured_result() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_book(dir.path());
    let results = call_tools(&[(
        "pdf_text",
        json!({
            "path": path, "pages": "8", "furniture": "omit", "layout": "blocks",
            "response_format": "json"
        }),
    )]);
    let structured = &results[0]["structuredContent"];
    assert_eq!(structured["furniture_mode"], "omit");
    let data = &structured["pages"][0]["data"];
    let roles: Vec<&str> = data["furniture"]
        .as_array()
        .expect("furniture list")
        .iter()
        .map(|hit| hit["role"].as_str().unwrap())
        .collect();
    assert!(
        roles.contains(&"header") && roles.contains(&"footer"),
        "{roles:?}"
    );
    assert!(roles.contains(&"page_number"), "{roles:?}");
    let block_texts: Vec<&str> = data["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|block| block["text"].as_str().unwrap())
        .collect();
    assert!(
        block_texts.iter().all(|block| !block.contains(HEAD)),
        "{block_texts:?}"
    );
}

#[test]
fn bad_furniture_requests_are_tool_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_book(dir.path());
    let results = call_tools(&[
        ("pdf_text", json!({ "path": path, "furniture": "drop" })),
        (
            "pdf_text",
            json!({ "path": path, "furniture": "omit", "layout": "chars" }),
        ),
        (
            "pdf_inspect",
            json!({ "path": path, "outline": "sometimes" }),
        ),
    ]);
    for result in &results {
        assert_eq!(result["isError"], true, "{result}");
    }
    assert!(reply_text(&results[0]).contains("keep, mark or omit"));
    assert!(reply_text(&results[1]).contains("furniture applies to"));
}

#[test]
fn the_map_names_the_running_head_instead_of_using_it_as_the_first_line() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_book(dir.path());
    let results = call_tools(&[
        ("pdf_map", json!({ "path": path, "pages": "5-6" })),
        (
            "pdf_map",
            json!({ "path": path, "pages": "5", "response_format": "json" }),
        ),
    ]);
    let text = reply_text(&results[0]);
    let line = text
        .lines()
        .find(|line| line.starts_with("p.5 "))
        .expect("page 5");
    assert!(line.contains("| Line 0 of page 5"), "{line}");
    assert!(line.contains(&format!("[running head: {HEAD}]")), "{line}");
    let page = &results[1]["structuredContent"]["pages"][0];
    assert_eq!(page["running_head"], HEAD);
    assert_eq!(page["folio"], "5");
}

#[test]
fn a_document_without_bookmarks_gets_a_labelled_inferred_outline() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_book(dir.path());
    let results = call_tools(&[
        (
            "pdf_inspect",
            json!({ "path": path, "response_format": "json" }),
        ),
        ("pdf_inspect", json!({ "path": path })),
        (
            "pdf_inspect",
            json!({ "path": path, "outline": "bookmarks", "response_format": "json" }),
        ),
    ]);
    let inspect = &results[0]["structuredContent"];
    assert_eq!(inspect["outline_item_count"], 0);
    let inferred = inspect["inferred_outline"]
        .as_array()
        .expect("inferred outline");
    let found: Vec<(String, u64)> = inferred
        .iter()
        .map(|item| {
            (
                item["title"].as_str().unwrap().to_owned(),
                item["page"].as_u64().unwrap(),
            )
        })
        .collect();
    for (title, page) in [
        ("Chapter 1 The Beginning", 2),
        ("Chapter 2 The Middle", 12),
        ("Chapter 3 The End", 22),
    ] {
        assert!(
            found.contains(&(title.to_owned(), page)),
            "{title}: {found:?}"
        );
    }
    // No running head or folio became a heading.
    assert!(
        found
            .iter()
            .all(|(title, _)| !title.contains("TESTING") || title.starts_with("A Treatise")),
        "{found:?}"
    );
    assert!(
        inspect["inferred_outline_note"]
            .as_str()
            .unwrap()
            .contains("INFERRED")
    );
    assert_eq!(inspect["suggested_title"], "A Treatise on Testing");

    let text = reply_text(&results[1]);
    assert!(
        text.contains("inferred_outline: the document has no bookmarks"),
        "{text}"
    );
    assert!(text.contains("Chapter 2 The Middle (p.12)"), "{text}");

    // bookmarks never infers.
    assert!(
        results[2]["structuredContent"]
            .get("inferred_outline")
            .is_none()
    );
}

#[test]
fn derived_analysis_is_computed_once_per_cached_document() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_book(dir.path());
    let bounds = Bounds::default();
    let mut cache = SnapshotCache::new(2, 0);

    let (identity, snapshot) = cache.get_or_open(&path, None).unwrap();
    let derived = cache.derived(&identity);
    let first = derived.outline(&snapshot, &bounds);
    assert!(first.items.len() >= 3, "{:?}", first.items);
    let furniture = derived.furniture(&snapshot, &bounds);
    assert!(!furniture.is_empty());

    // The same cached document hands back the same analysis, not a new one.
    let (identity_again, snapshot_again) = cache.get_or_open(&path, None).unwrap();
    assert!(Arc::ptr_eq(&snapshot, &snapshot_again));
    let derived_again = cache.derived(&identity_again);
    assert!(Arc::ptr_eq(
        &first,
        &derived_again.outline(&snapshot_again, &bounds)
    ));
    assert!(Arc::ptr_eq(
        &furniture,
        &derived_again.furniture(&snapshot_again, &bounds)
    ));

    // A changed file is a new document with its own analysis.
    let mut longer = book();
    longer.extend_from_slice(b"\n% appended\n");
    std::fs::write(&path, longer).unwrap();
    let (identity_new, snapshot_new) = cache.get_or_open(&path, None).unwrap();
    assert!(!Arc::ptr_eq(&snapshot, &snapshot_new));
    let derived_new = cache.derived(&identity_new);
    assert!(!Arc::ptr_eq(
        &furniture,
        &derived_new.furniture(&snapshot_new, &bounds)
    ));
}
