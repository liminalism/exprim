//! `pdfr render` must not pass off a page that lost all its content.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;
use std::process::{Command, Output};

/// A one-page PDF drawing `content`; `/Im` is an image that is not a JPEG.
fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<</Type/Catalog/Pages 2 0 R>>".to_owned(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".to_owned(),
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 50 50]\
         /Resources<</XObject<</Im 5 0 R>>>>/Contents 4 0 R>>"
            .to_owned(),
        format!("<</Length {}>>stream\n{content}\nendstream", content.len()),
        "<</Type/XObject/Subtype/Image/Width 8/Height 8/ColorSpace/DeviceGray\
         /BitsPerComponent 8/Filter/DCTDecode/Length 10>>stream\nnot a jpeg\nendstream"
            .to_owned(),
    ];
    let mut out = "%PDF-1.7\n".to_owned();
    let mut offsets = Vec::new();
    for (number, body) in (1..).zip(&objects) {
        offsets.push(out.len());
        out += &format!("{number} 0 obj\n{body}\nendobj\n");
    }
    let xref = out.len();
    out += "xref\n0 6\n0000000000 65535 f \n";
    for offset in offsets {
        out += &format!("{offset:010} 00000 n \n");
    }
    out += &format!("trailer<</Size 6/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF\n");
    out.into_bytes()
}

fn render(dir: &Path, name: &str, content: &str) -> Output {
    let input = dir.join(format!("{name}.pdf"));
    std::fs::write(&input, pdf(content)).unwrap();
    Command::new(env!("CARGO_BIN_EXE_pdfr"))
        .arg("render")
        .arg(&input)
        .arg("0")
        .arg(dir.join(format!("{name}.ppm")))
        .output()
        .unwrap()
}

#[test]
fn only_a_page_blank_by_loss_fails() {
    let dir = std::env::temp_dir().join(format!("pdfr-render-losses-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let image = "q 50 0 0 50 0 0 cm /Im Do Q";

    let blank = render(&dir, "blank", image);
    let stderr = String::from_utf8_lossy(&blank.stderr);
    assert!(!blank.status.success(), "{stderr}");
    assert!(stderr.contains("came out blank"), "{stderr}");
    assert!(
        dir.join("blank.ppm").exists(),
        "the raster is still written"
    );

    let partial = render(&dir, "partial", &format!("0 g 5 5 9 9 re f {image}"));
    let stderr = String::from_utf8_lossy(&partial.stderr);
    assert!(partial.status.success(), "{stderr}");
    assert!(stderr.contains("1 image(s)"), "{stderr}");

    let empty = render(&dir, "empty", "");
    assert!(empty.status.success(), "an empty page is not a lost page");
    assert!(empty.stderr.is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}
