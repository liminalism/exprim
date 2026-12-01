//! The services keep an opened document across tool calls: a damaged file is
//! repaired once, not once per call.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use exprim_agent::SnapshotCache;
use serde_json::{Value, json};

fn fixture_bytes() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../chaos-tests/tests/fixtures/hello_world.pdf");
    std::fs::read(path).expect("fixture")
}

/// A valid small PDF whose `startxref` points at the wrong place, so opening
/// it rebuilds the cross-reference table by a full object scan.
fn broken_xref_bytes() -> Vec<u8> {
    let mut bytes = fixture_bytes();
    let at = bytes
        .windows(9)
        .rposition(|window| window == b"startxref")
        .expect("startxref");
    let digits = at + b"startxref\n".len();
    bytes[digits..digits + 3].copy_from_slice(b"999");
    bytes
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).expect("write pdf");
    path
}

/// One `exprim serve` process, driven request by request.
struct Service {
    child: std::process::Child,
    lines: std::io::Lines<BufReader<std::process::ChildStdout>>,
    next_id: u64,
}

impl Service {
    fn start() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_exprim"))
            .args(["serve", "--stdio"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn serve");
        let stdout = child.stdout.take().expect("stdout");
        Self {
            child,
            lines: BufReader::new(stdout).lines(),
            next_id: 0,
        }
    }

    fn call(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let request = json!({ "id": self.next_id, "method": method, "params": params });
        let stdin = self.child.stdin.as_mut().expect("stdin");
        writeln!(stdin, "{request}").expect("write request");
        stdin.flush().expect("flush");
        let line = self.lines.next().expect("response").expect("read response");
        serde_json::from_str(&line).expect("json response")
    }

    fn opens(&mut self) -> u64 {
        let reply = self.call("ping", json!({}));
        reply["result"]["cache_opens"]
            .as_u64()
            .expect("cache_opens")
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}

#[test]
fn broken_xref_is_repaired_once_across_tool_calls() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "broken.pdf", &broken_xref_bytes());
    let path = path.to_str().unwrap();
    let mut service = Service::start();

    let first = service.call("pdf_inspect", json!({ "path": path }));
    assert!(first["error"].is_null(), "{first}");
    assert_eq!(first["result"]["open"]["status"], "recovered", "{first}");
    assert_eq!(service.opens(), 1);

    // Every other tool answers from the same opened document.
    for (method, params) in [
        ("pdf_text", json!({ "path": path })),
        ("pdf_search", json!({ "path": path, "query": "Hello" })),
        ("pdf_map", json!({ "path": path })),
        ("pdf_check", json!({ "path": path })),
        ("pdf_inspect", json!({ "path": path })),
    ] {
        let reply = service.call(method, params);
        assert!(reply["error"].is_null(), "{method}: {reply}");
    }
    assert_eq!(service.opens(), 1, "the file was opened again");
}

#[test]
fn a_changed_file_is_reopened_not_served_stale() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "broken.pdf", &broken_xref_bytes());
    let text = path.to_str().unwrap();
    let mut service = Service::start();

    service.call("pdf_text", json!({ "path": text }));
    service.call("pdf_text", json!({ "path": text }));
    assert_eq!(service.opens(), 1);

    // Longer file: the length stamp differs.
    let mut longer = broken_xref_bytes();
    longer.extend_from_slice(b"\n% appended\n");
    write(dir.path(), "broken.pdf", &longer);
    service.call("pdf_text", json!({ "path": text }));
    assert_eq!(service.opens(), 2);

    // Same length, newer modification time: only the time stamp differs.
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_modified(SystemTime::now() + Duration::from_secs(3600))
        .unwrap();
    drop(file);
    service.call("pdf_text", json!({ "path": text }));
    assert_eq!(service.opens(), 3);
}

#[test]
fn cache_hands_back_the_same_snapshot_and_remembers_failures() {
    let dir = tempfile::tempdir().unwrap();
    let broken = write(dir.path(), "broken.pdf", &broken_xref_bytes());
    let garbage = write(dir.path(), "garbage.pdf", b"this is not a pdf at all");
    let mut cache = SnapshotCache::new(4, 0);

    let (_, first) = cache.get_or_open(&broken, None).unwrap();
    let (_, second) = cache.get_or_open(&broken, None).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(cache.opens(), 1);

    let one = format!("{:#}", cache.get_or_open(&garbage, None).unwrap_err());
    let again = format!("{:#}", cache.get_or_open(&garbage, None).unwrap_err());
    assert_eq!(one, again);
    assert_eq!(cache.opens(), 2, "a failed open was repeated");
    assert_eq!(cache.held_bytes(), broken_xref_bytes().len() as u64);
}

#[test]
fn cache_is_bounded_by_count_and_by_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = broken_xref_bytes();
    let files: Vec<PathBuf> = (0..3)
        .map(|n| write(dir.path(), &format!("f{n}.pdf"), &bytes))
        .collect();

    // Count: two entries at most, the least recently used goes first.
    let mut cache = SnapshotCache::new(2, 0);
    for file in &files {
        cache.get_or_open(file, None).unwrap();
    }
    assert_eq!(cache.len(), 2);
    cache.get_or_open(&files[2], None).unwrap();
    assert_eq!(cache.opens(), 3, "the newest entry stays cached");
    cache.get_or_open(&files[0], None).unwrap();
    assert_eq!(cache.opens(), 4, "the oldest entry was evicted");

    // Bytes: room for one and a half files holds one, and a file larger than
    // the whole budget is still served, alone.
    let budget = bytes.len() as u64 * 3 / 2;
    let mut cache = SnapshotCache::with_byte_budget(8, 0, budget);
    for file in &files {
        cache.get_or_open(file, None).unwrap();
    }
    assert_eq!(cache.len(), 1);
    assert!(cache.held_bytes() <= budget);
    let mut tiny = SnapshotCache::with_byte_budget(8, 0, 1);
    tiny.get_or_open(&files[0], None).unwrap();
    tiny.get_or_open(&files[0], None).unwrap();
    assert_eq!((tiny.len(), tiny.opens()), (1, 1));
}

#[test]
fn cache_debug_output_hides_the_password() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "a.pdf", &fixture_bytes());
    let mut cache = SnapshotCache::new(4, 0);
    // The password is wrong for an unencrypted file, which opens anyway; the
    // point is only what the entry keeps and prints.
    cache.get_or_open(&path, Some("hunter2-secret")).unwrap();
    assert!(!format!("{cache:?}").contains("hunter2-secret"));
}
