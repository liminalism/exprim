mod common;

use std::{
    fs::File,
    io::BufReader,
    path::Path,
    process::{Command, Output},
};

use serde_json::Value;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn execute(args: &[&str]) -> Result<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_exprim"))
        .args(args)
        .output()?)
}

fn json(output: Output) -> Result<Value> {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn path(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| "invalid test path".into())
}

#[test]
fn heatmap_locates_a_single_difference_and_keeps_numeric_samples() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let first = scratch.path().join("first.png");
    let second = scratch.path().join("second.png");
    let heat = scratch.path().join("heat.png");
    let values = scratch.path().join("values.png");
    for (filename, pixels) in [
        (&first, [255, 255, 255, 0, 0, 0]),
        (&second, [255, 255, 255, 255, 255, 255]),
    ] {
        let mut encoder = png::Encoder::new(File::create(filename)?, 2, 1);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&pixels)?;
        writer.finish()?;
    }
    let report = json(execute(&[
        "heatmap",
        path(&first)?,
        path(&second)?,
        path(&heat)?,
        "--values",
        path(&values)?,
    ])?)?;
    assert_eq!(report["statistics"]["worst_xy"], serde_json::json!([1, 0]));
    assert_eq!(report["statistics"]["warning_fraction"], 0.5);
    let mut reader = png::Decoder::new(BufReader::new(File::open(&values)?)).read_info()?;
    let mut bytes = [0; 4];
    let frame = reader.next_frame(&mut bytes)?;
    assert_eq!(frame.bit_depth, png::BitDepth::Sixteen);
    assert_eq!(&bytes[..2], &[0, 0]);
    assert!(u16::from_be_bytes([bytes[2], bytes[3]]) > 9900);
    Ok(())
}

#[test]
#[ignore = "needs hash-pinned coated and uncoated ICC profiles"]
fn proof_compares_absolute_media_white_black_and_relative_preview() -> Result<()> {
    use exprim::test_support::builder::PdfBuilder;
    let scratch = tempfile::tempdir()?;
    let input = scratch.path().join("patches.pdf");
    let root = common::reference_data_dir().ok_or("reference-data directory not found")?;
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 24] /Resources << >> /Contents 4 0 R >>",
    );
    pdf.add_stream(
        4,
        "",
        b"1 1 1 rg 0 0 24 24 re f 0 0 0 rg 24 0 24 24 re f 0 0 1 rg 48 0 24 24 re f",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    std::fs::write(&input, pdf.into_bytes())?;
    let mut paper_whites = Vec::new();
    for profile in ["PSOcoated_v3.icc", "PSOuncoated_v3_FOGRA52.icc"] {
        let press = root.join(profile);
        let mut anchors = Vec::new();
        for mode in ["paper", "relative"] {
            let out = scratch.path().join(format!("{profile}-{mode}"));
            let result = execute(&[
                "proof",
                path(&input)?,
                path(&press)?,
                path(&out)?,
                "--mode",
                mode,
                "--dpi",
                "72",
            ])?;
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let report: Value = serde_json::from_slice(&std::fs::read(out.join("proof.json"))?)?;
            assert_eq!(report["preview"], "approximate_exprim_srgb");
            assert_eq!(report["width"], 72);
            assert_eq!(report["height"], 24);
            assert!(out.join("delta-e-values.png").exists());
            let white = report["source_white_display_rgb16"]
                .as_array()
                .ok_or("missing white")?;
            let black = report["source_black_display_rgb16"]
                .as_array()
                .ok_or("missing black")?;
            assert!(white.iter().zip(black).all(|(w, b)| {
                w.as_u64()
                    .zip(b.as_u64())
                    .is_some_and(|(w, b)| w > b + 20_000)
            }));
            let mut reader = png::Decoder::new(BufReader::new(File::open(out.join("proof.png"))?))
                .read_info()?;
            assert!(reader.info().icc_profile.is_some());
            let mut bytes = vec![0; 72 * 24 * 3];
            reader.next_frame(&mut bytes)?;
            for (offset, expected) in [(0, white), (24 * 3, black)] {
                for (channel, value) in expected.iter().enumerate() {
                    assert_eq!(
                        u64::from(bytes[offset + channel]),
                        (value.as_u64().ok_or("invalid anchor")? + 128) / 257
                    );
                }
            }
            anchors.push(white.to_vec());
        }
        assert_ne!(anchors[0], anchors[1]);
        paper_whites.push(anchors.remove(0));
    }
    assert_ne!(paper_whites[0], paper_whites[1]);
    Ok(())
}
