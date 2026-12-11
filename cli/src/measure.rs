use exprim::measure::{Conditions, MAX_CGATS_BYTES, MEDIA_WEDGE_2016, Tolerances, Verdict};
use std::{fs::File, io::Read};

use crate::Result;

fn text(path: &str, limit: usize) -> Result<String> {
    let mut value = String::new();
    File::open(path)?
        .take(limit as u64 + 1)
        .read_to_string(&mut value)?;
    if value.len() > limit {
        return Err("measurement input exceeds its byte budget".into());
    }
    Ok(value)
}

pub(crate) fn compare(reference: &str, sample: &str, args: &[&str]) -> Result<u8> {
    let flags = crate::proof::flags(
        args,
        &[
            "--tolerances",
            "--reference-conditions",
            "--sample-conditions",
        ],
        &[],
    )?;
    let mut reference = exprim::measure::parse(&text(reference, MAX_CGATS_BYTES)?)?;
    let mut sample = exprim::measure::parse(&text(sample, MAX_CGATS_BYTES)?)?;
    for (chart, flag) in [
        (&mut reference, "--reference-conditions"),
        (&mut sample, "--sample-conditions"),
    ] {
        if let Some(path) = flags.get(flag) {
            let conditions: Conditions = toml::from_str(&text(path, 65536)?)?;
            chart.conditions.supplement(conditions)?;
        }
    }
    let preset = tolerances(flags.get("--tolerances").copied())?;
    let report = exprim::measure::compare(&reference, &sample, preset.as_ref())?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(exit_code(report.verdict))
}

/// Compare a profile's absolute Lab predictions with measured characterization
/// data. The predicted chart is identified as such in the resulting report.
pub(crate) fn compare_profile(reference: &str, press: &str, args: &[&str]) -> Result<u8> {
    use exprim::cmm::{ColorManagementModule, Intent, Options, production_backend};
    use exprim::icc::{Limits, Profile};
    let flags = crate::proof::flags(
        args,
        &["--reference-conditions", "--tolerances", "--backend"],
        &[],
    )?;
    let mut reference = exprim::measure::parse(&text(reference, MAX_CGATS_BYTES)?)?;
    if let Some(path) = flags.get("--reference-conditions") {
        reference
            .conditions
            .supplement(toml::from_str(&text(path, 65536)?)?)?;
    }
    let bytes = crate::load(press)?;
    let lab_bytes = crate::builtin("lab")?;
    let limits = Limits::default();
    let press = Profile::parse(&bytes, &limits)?;
    let lab = Profile::parse(&lab_bytes, &limits)?;
    if press.space != *b"CMYK" {
        return Err("measurement reference requires a CMYK profile".into());
    }
    let engine: &dyn ColorManagementModule = match flags.get("--backend").copied() {
        None => production_backend(),
        Some(name) => crate::resolve_backend(name)?,
    };
    let transform = engine.compile(
        &press,
        &lab,
        Options {
            intent: Intent::AbsoluteColorimetric,
            ..Options::default()
        },
    )?;
    let mut device = Vec::new();
    for patch in reference.patches.values() {
        let cmyk = patch
            .cmyk
            .ok_or("CMYK recipes are required to predict reference patches")?;
        device.extend(cmyk.map(|ink| (ink * 65535. / 100.).round() as u16));
    }
    let mut encoded = vec![0; reference.patches.len() * 3];
    transform.apply(&device, &mut encoded)?;
    let mut predicted = exprim::measure::Chart {
        conditions: reference.conditions.clone(),
        metadata: Default::default(),
        patches: reference.patches.clone(),
    };
    for (patch, &lab) in predicted
        .patches
        .values_mut()
        .zip(encoded.as_chunks::<3>().0)
    {
        patch.lab = exprim::gamut::lab16(lab)?.components();
    }
    let preset = tolerances(flags.get("--tolerances").copied())?;
    let report = exprim::measure::compare(&reference, &predicted, preset.as_ref())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "sample_kind": "ICC profile predictions",
            "conditions_source": "reference measurements",
            "profile_sha256": press.hash(),
            "backend": transform.provenance.backend,
            "intent": "absolute",
            "comparison": report,
        }))?
    );
    Ok(exit_code(report.verdict))
}

fn tolerances(spec: Option<&str>) -> Result<Option<Tolerances>> {
    Ok(match spec {
        Some("iso12647-7-2016") => Some(Tolerances::from_toml(MEDIA_WEDGE_2016)?),
        Some(path) => Some(Tolerances::from_toml(&text(path, 65536)?)?),
        None => None,
    })
}

fn exit_code(verdict: Verdict) -> u8 {
    match verdict {
        Verdict::Fail | Verdict::Incomplete => 2,
        Verdict::Compared | Verdict::Pass => 0,
    }
}
