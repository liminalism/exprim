mod common;

use std::{fs, path::Path, process::Command};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
#[ignore = "requires PSOcoated_v3.icc and PSOuncoated_v3_FOGRA52.icc in EXPRIM_REFERENCE_DATA"]
fn command_builds_and_applies_one_press_bound_table() -> Result<()> {
    let fixtures = common::reference_data_dir().ok_or("reference-data directory not found")?;
    let coated = fixtures.join("PSOcoated_v3.icc");
    let uncoated = fixtures.join("PSOuncoated_v3_FOGRA52.icc");
    let temp = tempfile::tempdir()?;
    let artifact = temp.path().join("coated.ink");
    let cli = env!("CARGO_BIN_EXE_exprim");
    let build = || {
        Command::new(cli)
            .args(["ink", "build"])
            .arg(&coated)
            .arg(&artifact)
            .args(["--tac", "240", "--levels", "9"])
            .output()
    };
    let built = build()?;
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let before = fs::read(&artifact)?;
    assert!(!build()?.status.success());
    assert_eq!(fs::read(&artifact)?, before);

    let apply = |profile: &Path, recipe: [&str; 4]| {
        Command::new(cli)
            .args(["ink", "apply"])
            .arg(profile)
            .arg(&artifact)
            .args(recipe)
            .output()
    };
    let feasible = apply(&coated, ["100", "100", "100", "65000"])?;
    assert!(
        feasible.status.success(),
        "{}",
        String::from_utf8_lossy(&feasible.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<[u16; 4]>(&feasible.stdout)?,
        [100, 100, 100, 65_000]
    );
    let excessive = apply(&coated, ["65535", "65535", "65535", "40000"])?;
    assert!(
        excessive.status.success(),
        "{}",
        String::from_utf8_lossy(&excessive.stderr)
    );
    let ink = serde_json::from_slice::<[u16; 4]>(&excessive.stdout)?;
    assert_eq!(ink[3], 40_000);
    assert!(ink.into_iter().map(u32::from).sum::<u32>() <= 157_284);
    assert!(!apply(&uncoated, ["0", "0", "0", "0"])?.status.success());
    assert!(!apply(&coated, ["65536", "0", "0", "0"])?.status.success());
    Ok(())
}
