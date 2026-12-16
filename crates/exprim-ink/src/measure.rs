//! Compare CGATS Lab measurements with explicit, compatible conditions.

use std::collections::{BTreeMap, BTreeSet};

use exprim_color::cie::{
    IccD50, Lab,
    metrics::delta_e_2000,
    raster::{Quantiles, summarize},
};
use serde::{Deserialize, Serialize};

pub const MAX_CGATS_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("CGATS line {line}: {message}")]
    Cgats { line: usize, message: &'static str },
    #[error("measurement conditions are missing: {0}")]
    MissingCondition(&'static str),
    #[error("measurement conditions disagree: {0}")]
    Incompatible(&'static str),
    #[error("measurement patch sets differ or their CMYK recipes disagree at {0}")]
    Patches(String),
    #[error("invalid tolerance profile: {0}")]
    Tolerance(&'static str),
    #[error(transparent)]
    Toml(#[from] toml::de::Error),
    #[error(transparent)]
    Color(#[from] exprim_color::cie::Error),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum Mode {
    M0,
    M1,
    M2,
    M3,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Conditions {
    pub mode: Option<Mode>,
    pub illuminant: Option<String>,
    pub observer: Option<String>,
    pub backing: Option<String>,
}

impl Conditions {
    /// Add explicitly supplied metadata to fill gaps in exported CGATS files.
    /// Conflicts are errors, including conflicts inside an instrument export.
    pub fn supplement(&mut self, mut supplied: Self) -> Result<(), Error> {
        for s in [
            &mut supplied.illuminant,
            &mut supplied.observer,
            &mut supplied.backing,
        ]
        .into_iter()
        .flatten()
        {
            *s = normalized(s);
        }
        let mut combined = self.clone();
        merge(&mut combined.mode, supplied.mode, "measurement mode")?;
        merge(&mut combined.illuminant, supplied.illuminant, "illuminant")?;
        merge(&mut combined.observer, supplied.observer, "observer")?;
        merge(&mut combined.backing, supplied.backing, "backing")?;
        *self = combined;
        Ok(())
    }

    fn check_complete(&self) -> Result<(), Error> {
        if self.mode.is_none() {
            return Err(Error::MissingCondition("measurement mode"));
        }
        for (name, value) in [
            ("illuminant", &self.illuminant),
            ("observer", &self.observer),
            ("backing", &self.backing),
        ] {
            if value
                .as_deref()
                .is_none_or(|v| matches!(v, "" | "UNKNOWN" | "UNSPECIFIED"))
            {
                return Err(Error::MissingCondition(name));
            }
        }
        if !matches!(self.observer.as_deref(), Some("2" | "10")) {
            return Err(Error::MissingCondition("2° or 10° standard observer"));
        }
        Ok(())
    }
}

fn merge<T: PartialEq>(
    current: &mut Option<T>,
    incoming: Option<T>,
    name: &'static str,
) -> Result<(), Error> {
    if let Some(value) = incoming {
        if current.as_ref().is_some_and(|old| *old != value) {
            return Err(Error::Incompatible(name));
        }
        *current = Some(value);
    }
    Ok(())
}

fn normalized(s: &str) -> String {
    match s.trim().to_ascii_uppercase().as_str() {
        "2 DEGREE" | "2_DEGREE" | "2°" => "2".into(),
        "10 DEGREE" | "10_DEGREE" | "10°" => "10".into(),
        "WHITE BACKING" | "WHITE_BACKING" => "WHITE".into(),
        "BLACK BACKING" | "BLACK_BACKING" => "BLACK".into(),
        text => text.into(),
    }
}

#[derive(Clone, Debug)]
pub struct Patch {
    pub lab: [f64; 3],
    pub cmyk: Option<[f64; 4]>,
    pub composed_gray: bool,
}

#[derive(Debug)]
pub struct Chart {
    pub conditions: Conditions,
    pub metadata: BTreeMap<String, Vec<String>>,
    pub patches: BTreeMap<String, Patch>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    Header,
    Format,
    AfterFormat,
    Data,
    End,
}

/// Read a single tabular CGATS chart with SAMPLE_ID, LAB_L, LAB_A and LAB_B.
/// Extra columns and header metadata are accepted. CMYK recipes and an optional
/// PATCH_CLASS column are used to identify paper, primaries and composed grays.
pub fn parse(input: &str) -> Result<Chart, Error> {
    if input.len() > MAX_CGATS_BYTES {
        return Err(bad(0, "file exceeds byte budget"));
    }
    let mut chart = Chart {
        conditions: Conditions::default(),
        metadata: BTreeMap::new(),
        patches: BTreeMap::new(),
    };
    let mut section = Section::Header;
    let mut columns = Vec::new();
    let mut layout = None;
    let mut signature_seen = false;
    for (index, line) in input.trim_start_matches('\u{feff}').lines().enumerate() {
        let number = index + 1;
        if line.len() > 65_536 {
            return Err(bad(number, "line exceeds byte budget"));
        }
        let row = tokens(line, number)?;
        if row.is_empty() {
            continue;
        }
        let first = row[0].as_str();
        match (section, first, row.len()) {
            (Section::Header, "BEGIN_DATA_FORMAT", 1) => section = Section::Format,
            (Section::Format, "END_DATA_FORMAT", 1) => {
                layout = Some(Layout::new(&columns, number)?);
                section = Section::AfterFormat;
            }
            (Section::Format, _, _) => {
                if columns.len() + row.len() > 256 {
                    return Err(bad(number, "too many columns"));
                }
                columns.extend(row);
            }
            (Section::AfterFormat, "BEGIN_DATA", 1) => section = Section::Data,
            (Section::Data, "END_DATA", 1) => section = Section::End,
            (Section::Data, _, _) => {
                if row.len() != columns.len() || chart.patches.len() >= 100_000 {
                    return Err(bad(number, "invalid field or patch count"));
                }
                let (id, patch) = layout
                    .as_ref()
                    .ok_or_else(|| bad(number, "missing layout"))?
                    .patch(&row, number)?;
                if chart.patches.insert(id.to_owned(), patch).is_some() {
                    return Err(bad(number, "duplicate SAMPLE_ID"));
                }
            }
            (Section::Header, _, 1) if !signature_seen => signature_seen = true,
            (Section::Header | Section::AfterFormat, "KEYWORD", 2) => (),
            (Section::Header | Section::AfterFormat, _, 2..) => {
                let value = row[1..].join(" ");
                chart
                    .metadata
                    .entry(first.into())
                    .or_default()
                    .push(value.clone());
                let mut declared = Conditions::default();
                match first {
                    "MEASUREMENT_CONDITION" | "MEASUREMENT_MODE" => {
                        declared.mode = Some(
                            parse_mode(&value)
                                .ok_or_else(|| bad(number, "expected M0, M1, M2 or M3"))?,
                        )
                    }
                    "FILTER" => declared.mode = parse_mode(&value),
                    "ILLUMINANT" | "ILLUMINATION_NAME" => declared.illuminant = Some(value),
                    "OBSERVER" | "OBSERVER_ANGLE" => declared.observer = Some(value),
                    "BACKING" | "MEASUREMENT_BACKING" | "SAMPLE_BACKING" => {
                        declared.backing = Some(value)
                    }
                    "INSTRUMENTATION" => {
                        let description = normalized(&value);
                        match (
                            description.contains("WHITE BACKING"),
                            description.contains("BLACK BACKING"),
                        ) {
                            (true, false) => declared.backing = Some("WHITE".into()),
                            (false, true) => declared.backing = Some("BLACK".into()),
                            _ => (),
                        }
                    }
                    _ => (),
                }
                chart.conditions.supplement(declared)?;
            }
            _ => return Err(bad(number, "unexpected CGATS section")),
        }
    }
    if section != Section::End || chart.patches.is_empty() {
        return Err(bad(0, "missing or empty data table"));
    }
    for (field, actual) in [
        ("NUMBER_OF_FIELDS", columns.len()),
        ("NUMBER_OF_SETS", chart.patches.len()),
    ] {
        if chart.metadata.get(field).is_some_and(|entries| {
            entries
                .iter()
                .any(|value| value.parse::<usize>().ok() != Some(actual))
        }) {
            return Err(bad(0, "declared table size disagrees with data"));
        }
    }
    Ok(chart)
}

fn bad(line: usize, message: &'static str) -> Error {
    Error::Cgats { line, message }
}

fn parse_mode(value: &str) -> Option<Mode> {
    match normalized(value).as_str() {
        "M0" => Some(Mode::M0),
        "M1" => Some(Mode::M1),
        "M2" => Some(Mode::M2),
        "M3" => Some(Mode::M3),
        _ => None,
    }
}

fn tokens(line: &str, number: usize) -> Result<Vec<String>, Error> {
    let mut fields = Vec::new();
    let mut input = line.trim_start();
    while !input.is_empty() && !input.starts_with('#') {
        if let Some(quoted) = input.strip_prefix('"') {
            let (value, rest) = quoted
                .split_once('"')
                .ok_or_else(|| bad(number, "unterminated quoted field"))?;
            if rest
                .chars()
                .next()
                .is_some_and(|c| !c.is_whitespace() && c != '#')
            {
                return Err(bad(number, "expected whitespace after quoted field"));
            }
            fields.push(value.into());
            input = rest.trim_start();
        } else {
            let end = input
                .find(|c: char| c.is_whitespace() || c == '#')
                .unwrap_or(input.len());
            fields.push(input[..end].into());
            input = input[end..].trim_start();
        }
    }
    Ok(fields)
}

struct Layout {
    id: usize,
    lab: [usize; 3],
    cmyk: Option<[usize; 4]>,
    class: Option<usize>,
}

impl Layout {
    fn new(columns: &[String], line: usize) -> Result<Self, Error> {
        if columns.iter().collect::<BTreeSet<_>>().len() != columns.len() {
            return Err(bad(line, "duplicate column"));
        }
        let at = |field| columns.iter().position(|name| name == field);
        let req = |field| at(field).ok_or_else(|| bad(line, "missing SAMPLE_ID or Lab column"));
        let cmyk = match [at("CMYK_C"), at("CMYK_M"), at("CMYK_Y"), at("CMYK_K")] {
            [Some(c), Some(m), Some(y), Some(k)] => Some([c, m, y, k]),
            [None, None, None, None] => None,
            _ => return Err(bad(line, "incomplete CMYK columns")),
        };
        Ok(Self {
            id: req("SAMPLE_ID")?,
            lab: [req("LAB_L")?, req("LAB_A")?, req("LAB_B")?],
            cmyk,
            class: at("PATCH_CLASS"),
        })
    }

    fn patch<'a>(&self, row: &'a [String], line: usize) -> Result<(&'a str, Patch), Error> {
        let n = |i: usize| {
            row[i]
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| bad(line, "invalid numeric field"))
        };
        let [l, a, b] = self.lab;
        let lab = [n(l)?, n(a)?, n(b)?];
        if !(0.0..=100.0).contains(&lab[0])
            || lab[1..].iter().any(|v| v.abs() > 250.)
            || row[self.id].is_empty()
        {
            return Err(bad(line, "invalid Lab value or empty patch ID"));
        }
        let cmyk = if let Some([c, m, y, k]) = self.cmyk {
            let device = [n(c)?, n(m)?, n(y)?, n(k)?];
            if device.iter().any(|x| !(0.0..=100.0).contains(x)) {
                return Err(bad(line, "CMYK values must be percentages"));
            }
            Some(device)
        } else {
            None
        };
        Ok((
            &row[self.id],
            Patch {
                lab,
                cmyk,
                composed_gray: self
                    .class
                    .is_some_and(|i| row[i].eq_ignore_ascii_case("COMPOSED_GRAY")),
            },
        ))
    }
}

pub const MEDIA_WEDGE_2016: &str = include_str!("../profiles/iso-12647-7-2016-media-wedge.toml");

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Tolerances {
    pub schema_version: u32,
    pub id: String,
    pub source: String,
    pub mean_delta_e00: Option<f64>,
    pub max_delta_e00: Option<f64>,
    pub p95_delta_e00: Option<f64>,
    pub paper_delta_e00: Option<f64>,
    pub primary_delta_e00: Option<f64>,
    pub cmy_delta_h_ab: Option<f64>,
    pub gray_mean_delta_ch: Option<f64>,
    pub gray_max_delta_ch: Option<f64>,
    pub required_conditions: Option<Conditions>,
    #[serde(default)]
    pub gray_cmyk_recipes: Vec<[u8; 4]>,
}

impl Tolerances {
    pub fn from_toml(input: &str) -> Result<Self, Error> {
        if input.len() > 65536 {
            return Err(Error::Tolerance("profile too large"));
        }
        let profile: Self = toml::from_str(input)?;
        profile.validate()?;
        Ok(profile)
    }

    fn validate(&self) -> Result<(), Error> {
        if self.schema_version != 1 || self.id.trim().is_empty() || self.source.trim().is_empty() {
            return Err(Error::Tolerance(
                "unsupported schema or empty profile metadata",
            ));
        }
        let limits = [
            self.mean_delta_e00,
            self.max_delta_e00,
            self.p95_delta_e00,
            self.paper_delta_e00,
            self.primary_delta_e00,
            self.cmy_delta_h_ab,
            self.gray_mean_delta_ch,
            self.gray_max_delta_ch,
        ];
        if limits.iter().all(Option::is_none)
            || limits
                .into_iter()
                .flatten()
                .any(|n| !n.is_finite() || n < 0.)
        {
            return Err(Error::Tolerance("expected finite nonnegative limits"));
        }
        if self.gray_cmyk_recipes.iter().flatten().any(|&n| n > 100)
            || self.gray_cmyk_recipes.iter().collect::<BTreeSet<_>>().len()
                != self.gray_cmyk_recipes.len()
        {
            return Err(Error::Tolerance(
                "expected unique percentage CMYK gray recipes",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct Comparison {
    pub schema_version: u32,
    pub conditions: Conditions,
    pub tolerance_set: Option<String>,
    pub tolerance_source: Option<String>,
    pub mean_delta_e00: f64,
    pub p95_delta_e00: f64,
    pub max_delta_e00: f64,
    pub patches: Vec<PatchResult>,
    pub checks: Vec<Check>,
    pub verdict: Verdict,
}

#[derive(Debug, Serialize)]
pub struct PatchResult {
    pub id: String,
    pub reference_lab: [f64; 3],
    pub measured_lab: [f64; 3],
    pub delta_e00: f64,
}

#[derive(Debug, Serialize)]
pub struct Check {
    pub metric: &'static str,
    pub actual: Option<f64>,
    pub limit: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    Fail,
    Incomplete,
    Compared,
}

pub fn compare(
    reference: &Chart,
    measured: &Chart,
    profile: Option<&Tolerances>,
) -> Result<Comparison, Error> {
    reference.conditions.check_complete()?;
    measured.conditions.check_complete()?;
    for (name, same) in [
        (
            "measurement mode",
            reference.conditions.mode == measured.conditions.mode,
        ),
        (
            "illuminant",
            reference.conditions.illuminant == measured.conditions.illuminant,
        ),
        (
            "observer",
            reference.conditions.observer == measured.conditions.observer,
        ),
        (
            "backing",
            reference.conditions.backing == measured.conditions.backing,
        ),
    ] {
        if !same {
            return Err(Error::Incompatible(name));
        }
    }
    if let Some(profile) = profile {
        profile.validate()?;
        if let Some(required) = &profile.required_conditions {
            let mut actual = reference.conditions.clone();
            actual.supplement(required.clone())?;
        }
    }
    let mut patches = Vec::new();
    let mut paper: Option<f64> = None;
    // Require all four primary patches when a primary rule is enabled.
    let mut primary: [Option<f64>; 4] = [None; 4];
    let mut cmy_hue: [Option<f64>; 3] = [None; 3];
    let mut gray = Vec::new();
    let gray_recipes = profile.map_or(&[][..], |profile| profile.gray_cmyk_recipes.as_slice());
    let mut gray_seen = BTreeSet::new();
    for (id, target) in &reference.patches {
        let sample = measured
            .patches
            .get(id)
            .ok_or_else(|| Error::Patches(id.clone()))?;
        if target
            .cmyk
            .zip(sample.cmyk)
            .is_some_and(|(a, b)| a.iter().zip(b).any(|(a, b)| (a - b).abs() > 1e-6))
        {
            return Err(Error::Patches(id.clone()));
        }
        let [l, a, b] = target.lab;
        let [ml, ma, mb] = sample.lab;
        // CIEDE2000 uses Lab coordinates directly. Declared illuminants and
        // observers were matched before the shared equation is evaluated.
        let delta = delta_e_2000(Lab::<IccD50>::new(l, a, b)?, Lab::new(ml, ma, mb)?, [1.; 3])?;
        if target.cmyk == Some([0.; 4]) {
            max_into(&mut paper, delta);
        }
        if let Some(ink) = target.cmyk.and_then(solid_primary) {
            max_into(&mut primary[ink], delta);
            if let Some(hue) = cmy_hue.get_mut(ink) {
                max_into(hue, delta_h_ab(a, b, ma, mb));
            }
        }
        let recipe = target.cmyk.and_then(|values| {
            gray_recipes
                .iter()
                .find(|recipe| recipe.map(f64::from) == values)
        });
        if let Some(recipe) = recipe {
            gray_seen.insert(*recipe);
        }
        if recipe.is_some() || (gray_recipes.is_empty() && target.composed_gray) {
            gray.push((a - ma).hypot(b - mb));
        }
        patches.push(PatchResult {
            id: id.clone(),
            reference_lab: target.lab,
            measured_lab: sample.lab,
            delta_e00: delta,
        });
    }
    if measured.patches.len() != patches.len() {
        let extra = measured
            .patches
            .keys()
            .find(|key| !reference.patches.contains_key(*key))
            .cloned()
            .unwrap_or_default();
        return Err(Error::Patches(extra));
    }
    let stats = summarize(
        patches.iter().map(|p| Ok(p.delta_e00)),
        patches.len(),
        1,
        0.,
        Quantiles::Exact,
    )?;
    let mut checks = Vec::new();
    if let Some(profile) = profile {
        let primary_max = complete_max(primary);
        let hue_max = complete_max(cmy_hue);
        let gray_max = if gray_seen.len() == gray_recipes.len() {
            gray.iter().copied().reduce(f64::max)
        } else {
            None
        };
        let gray_mean = gray_max.map(|_| gray.iter().sum::<f64>() / gray.len() as f64);
        for (metric, actual, limit) in [
            ("mean_delta_e00", Some(stats.mean), profile.mean_delta_e00),
            ("max_delta_e00", Some(stats.maximum), profile.max_delta_e00),
            ("p95_delta_e00", Some(stats.p95), profile.p95_delta_e00),
            ("paper_delta_e00", paper, profile.paper_delta_e00),
            ("primary_delta_e00", primary_max, profile.primary_delta_e00),
            ("cmy_delta_h_ab", hue_max, profile.cmy_delta_h_ab),
            ("gray_mean_delta_ch", gray_mean, profile.gray_mean_delta_ch),
            ("gray_max_delta_ch", gray_max, profile.gray_max_delta_ch),
        ] {
            if let Some(limit) = limit {
                checks.push(Check {
                    metric,
                    actual,
                    limit,
                });
            }
        }
    }
    let verdict = if checks
        .iter()
        .any(|x| x.actual.is_some_and(|value| value > x.limit))
    {
        Verdict::Fail
    } else if checks.iter().any(|x| x.actual.is_none()) {
        Verdict::Incomplete
    } else if profile.is_none() {
        Verdict::Compared
    } else {
        Verdict::Pass
    };
    Ok(Comparison {
        schema_version: 1,
        conditions: reference.conditions.clone(),
        tolerance_set: profile.map(|p| p.id.clone()),
        tolerance_source: profile.map(|p| p.source.clone()),
        mean_delta_e00: stats.mean,
        p95_delta_e00: stats.p95,
        max_delta_e00: stats.maximum,
        patches,
        checks,
        verdict,
    })
}

fn max_into(best: &mut Option<f64>, n: f64) {
    *best = Some(best.map_or(n, |prior| prior.max(n)));
}

fn complete_max<const N: usize>(values: [Option<f64>; N]) -> Option<f64> {
    values
        .into_iter()
        .try_fold(0.0_f64, |best, value| value.map(|n| best.max(n)))
}

fn solid_primary(inks: [f64; 4]) -> Option<usize> {
    let ink = inks.iter().position(|&n| n == 100.)?;
    inks.iter()
        .enumerate()
        .all(|(i, &n)| i == ink || n == 0.)
        .then_some(ink)
}

fn delta_h_ab(a: f64, b: f64, ma: f64, mb: f64) -> f64 {
    let dc = a.hypot(b) - ma.hypot(mb);
    ((a - ma).powi(2) + (b - mb).powi(2) - dc.powi(2))
        .max(0.)
        .sqrt()
}
