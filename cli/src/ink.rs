//! Command-line handoff of a fixed-K ink artifact.
//!
//! `build` measures a press profile through the production CMM (`exprim::cmm::Native`)
//! and publishes the versioned artifact without overwriting an existing file.
//! `apply` reloads an artifact bound to the same press profile and evaluates a
//! CMYK recipe without any colour transform.

use std::{
    collections::BTreeSet,
    fs::File,
    io::{Read, Write},
    path::Path,
};

use exprim::{
    icc::{Limits, Profile},
    ink::{InkLimit, InkTable},
};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::{Result, load};

/// Header, the largest supported grid, and the trailing digest.
const MAX_ARTIFACT_BYTES: usize = 48 + 8 * 17usize.pow(4) + 32;

pub(crate) const HELP: &str =
    "usage: exprim ink build PRESS_ICC NEW_ARTIFACT --tac PERCENT [--levels N]
       exprim ink apply PRESS_ICC ARTIFACT C M Y K
       exprim ink link ICC_DEVICE_LINK C M Y K
Ink options: --tac 100..400 (required for build), --levels 2..17 (default 9).
PRESS_ICC must be a CMYK output (prtr) profile. apply prints a JSON array of
four 16-bit codes.";

pub(crate) fn run(args: &[&str]) -> Result<u8> {
    match args {
        [] | ["--help"] | ["-h"] => {
            println!("{HELP}");
            Ok(0)
        }
        ["build", "--help"] | ["build", "-h"] => {
            println!("{HELP}");
            Ok(0)
        }
        ["apply", "--help"] | ["apply", "-h"] => {
            println!("{HELP}");
            Ok(0)
        }
        ["link", path, c, m, y, k] => {
            link(path, [channel(c)?, channel(m)?, channel(y)?, channel(k)?])?;
            Ok(0)
        }
        ["build", press, artifact, rest @ ..] => {
            build(press, artifact, rest)?;
            Ok(0)
        }
        ["apply", press, artifact, c, m, y, k, rest @ ..] => {
            apply(press, artifact, [c, m, y, k], rest)?;
            Ok(0)
        }
        _ => Err(HELP.into()),
    }
}

fn build(press: &str, artifact: &str, mut args: &[&str]) -> Result<()> {
    let mut tac = None;
    let mut levels = None;
    let mut seen = BTreeSet::new();
    while let Some((&flag, rest)) = args.split_first() {
        if !seen.insert(flag) {
            return Err(format!("duplicate ink argument {flag:?}").into());
        }
        match (flag, rest) {
            ("--tac", [value, tail @ ..]) => {
                tac = Some(value.parse::<u32>()?);
                args = tail;
            }
            ("--levels", [value, tail @ ..]) => {
                levels = Some(value.parse::<u8>()?);
                args = tail;
            }
            _ => return Err(format!("invalid ink build argument {flag:?}\n{HELP}").into()),
        }
    }
    let tac = tac.ok_or_else(|| format!("ink build requires --tac PERCENT\n{HELP}"))?;
    let limit = limit(tac)?;
    let levels = levels.unwrap_or(9);

    let press_bytes = load(press)?;
    let profile = press_profile(&press_bytes)?;
    let press_sha256 = digest(&press_bytes);
    let destination = Path::new(artifact);
    if destination.symlink_metadata().is_ok() {
        return Err(format!("{} already exists", destination.display()).into());
    }

    let table = build_table(&profile, limit, levels)?;
    let bytes = table.to_artifact(press_sha256);
    publish(destination, &bytes)
}

fn apply(press: &str, artifact: &str, recipe: [&str; 4], rest: &[&str]) -> Result<()> {
    if let Some(flag) = rest.first() {
        return Err(format!("invalid ink apply argument {flag:?}\n{HELP}").into());
    }
    let cmyk = [
        channel(recipe[0])?,
        channel(recipe[1])?,
        channel(recipe[2])?,
        channel(recipe[3])?,
    ];
    let press_bytes = load(press)?;
    press_profile(&press_bytes)?;
    let press_sha256 = digest(&press_bytes);

    let artifact_bytes = read_artifact(artifact)?;
    let table = InkTable::from_artifact(&artifact_bytes, press_sha256)?;
    println!("{}", serde_json::to_string(&table.evaluate(cmyk))?);
    Ok(())
}

fn channel(text: &str) -> Result<u16> {
    text.parse::<u16>()
        .map_err(|_| format!("invalid 16-bit channel {text:?}").into())
}

fn limit(tac: u32) -> Result<InkLimit> {
    if !(100..=400).contains(&tac) {
        return Err("TAC must be an integer percent from 100 to 400".into());
    }
    Ok(InkLimit::new(tac * 65_535 / 100)?)
}

fn press_profile(bytes: &[u8]) -> Result<Profile<'_>> {
    let profile = Profile::parse(bytes, &Limits::default())?;
    if profile.class != *b"prtr" || profile.space != *b"CMYK" {
        return Err("ink requires a validated CMYK output (prtr) ICC profile".into());
    }
    Ok(profile)
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut hash = [0_u8; 32];
    hash.copy_from_slice(&Sha256::digest(bytes));
    hash
}

fn read_artifact(path: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_ARTIFACT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_ARTIFACT_BYTES {
        return Err("ink artifact exceeds the maximum file length".into());
    }
    Ok(bytes)
}

fn publish(destination: &Path, bytes: &[u8]) -> Result<()> {
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Err(format!("{} is not a directory", parent.display()).into());
    }
    let mut staged = NamedTempFile::new_in(parent)?;
    staged.write_all(bytes)?;
    staged.flush()?;
    staged
        .persist_noclobber(destination)
        .map_err(|error| format!("cannot publish {}: {}", destination.display(), error.error))?;
    Ok(())
}

fn build_table(profile: &Profile<'_>, limit: InkLimit, levels: u8) -> Result<InkTable> {
    use exprim::cmm::{Intent, Options, production_backend};
    use exprim::ink::InkError;

    let lab_bytes = crate::builtin("lab")?;
    let lab = Profile::parse(&lab_bytes, &Limits::default())?;
    let transform = production_backend().compile(
        profile,
        &lab,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        },
    )?;
    Ok(InkTable::build(limit, levels, |cmyk| {
        let mut measured = [0_u16; 3];
        transform
            .apply(&cmyk, &mut measured)
            .map_err(|_| InkError::Readback)?;
        exprim::gamut::lab16(measured).map_err(|_| InkError::Readback)
    })?)
}

fn link(path: &str, sample: [u16; 4]) -> Result<()> {
    let bytes = load(path)?;
    let profile = Profile::parse(&bytes, &Limits::default())?;
    let link = exprim::cmm::CmykDeviceLink::compile(&profile)?;
    let mut row = [sample];
    link.apply(&mut row);
    println!("{}", serde_json::to_string(&row[0])?);
    Ok(())
}
