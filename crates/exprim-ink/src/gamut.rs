//! Press round trips and bounded search in ICC device coordinates.

use exprim_color::cie::{IccD50, Lab, metrics::delta_e_2000};
use exprim_color::cmm::{ColorManagementModule, Intent, Options, Provenance, Transform, channels};
use exprim_color::icc::Profile;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Cmm(#[from] exprim_color::cmm::Error),
    #[error(transparent)]
    Color(#[from] exprim_color::cie::Error),
    #[error("invalid gamut search or raster input")]
    Input,
}

/// Decode the full-range ICC v4 Lab sample format used by both backends.
pub fn lab16([l, a, b]: [u16; 3]) -> Result<Lab<IccD50>, exprim_color::cie::Error> {
    Lab::new(
        f64::from(l) * 100. / 65535.,
        f64::from(a) / 257. - 128.,
        f64::from(b) / 257. - 128.,
    )
}

pub fn distances(reference: &[u16], predicted: &[u16]) -> Result<Vec<f64>, Error> {
    if reference.len() != predicted.len() || !reference.len().is_multiple_of(3) {
        return Err(Error::Input);
    }
    reference
        .as_chunks::<3>()
        .0
        .iter()
        .zip(predicted.as_chunks::<3>().0)
        .map(|(&a, &b)| Ok(delta_e_2000(lab16(a)?, lab16(b)?, [1.; 3])?))
        .collect()
}

/// The chosen rendering intent maps source samples into press device values.
/// A media-relative readback compares Lab colours under the same paper reference.
pub struct RoundTrip {
    reference: Transform,
    to_press: Transform,
    readback: Transform,
    source_channels: usize,
    press_channels: usize,
}

impl core::fmt::Debug for RoundTrip {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RoundTrip")
            .field("reference", &self.reference.provenance)
            .field("to_press", &self.to_press.provenance)
            .field("readback", &self.readback.provenance)
            .field("source_channels", &self.source_channels)
            .field("press_channels", &self.press_channels)
            .finish()
    }
}

#[derive(Debug)]
pub struct Assessment {
    pub device: Vec<u16>,
    pub source_lab: Vec<u16>,
    pub press_lab: Vec<u16>,
    pub delta_e00: Vec<f64>,
}

impl RoundTrip {
    pub fn compile(
        cmm: &dyn ColorManagementModule,
        source: &Profile<'_>,
        press: &Profile<'_>,
        lab: &Profile<'_>,
        options: Options<'_>,
    ) -> Result<Self, Error> {
        let relative = Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        };
        Ok(Self {
            reference: cmm.compile(source, lab, relative)?,
            to_press: cmm.compile(source, press, options)?,
            readback: cmm.compile(press, lab, relative)?,
            source_channels: channels(source.space)?,
            press_channels: channels(press.space)?,
        })
    }

    pub fn assess(&self, source: &[u16]) -> Result<Assessment, Error> {
        if !source.len().is_multiple_of(self.source_channels) {
            return Err(Error::Input);
        }
        let n = source.len() / self.source_channels;
        let mut device = vec![0; n.checked_mul(self.press_channels).ok_or(Error::Input)?];
        let len = n.checked_mul(3).ok_or(Error::Input)?;
        let mut source_lab = vec![0; len];
        let mut press_lab = vec![0; len];
        self.reference.apply(source, &mut source_lab)?;
        self.to_press.apply(source, &mut device)?;
        self.readback.apply(&device, &mut press_lab)?;
        let delta_e00 = distances(&source_lab, &press_lab)?;
        Ok(Assessment {
            device,
            source_lab,
            press_lab,
            delta_e00,
        })
    }

    pub fn stages(&self) -> [&Provenance; 3] {
        [
            &self.reference.provenance,
            &self.to_press.provenance,
            &self.readback.provenance,
        ]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SearchLimits {
    pub levels: u8,
    pub starts: usize,
    pub refinements: u8,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            levels: 9,
            starts: 8,
            refinements: 10,
        }
    }
}

#[derive(Debug)]
pub struct Nearest {
    pub device: Vec<u16>,
    pub lab_d50: [f64; 3],
    /// Achievable upper bound on the minimum, at the returned device values.
    pub delta_e00: f64,
    pub evaluations: usize,
}

/// Search a device profile's media-relative gamut, including its boundary.
/// A coarse full-domain grid seeds bounded multi-start refinement. The result
/// is an achievable sample, and the search makes no global optimality claim.
pub fn nearest(
    cmm: &dyn ColorManagementModule,
    press: &Profile<'_>,
    pcs: &Profile<'_>,
    target: Lab<IccD50>,
    limits: SearchLimits,
) -> Result<Nearest, Error> {
    let dimensions = channels(press.space)?;
    let levels = usize::from(limits.levels);
    if !(2..=17).contains(&levels) || !(1..=32).contains(&limits.starts) || limits.refinements > 16
    {
        return Err(Error::Input);
    }
    let transform = cmm.compile(
        press,
        pcs,
        Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        },
    )?;
    let evaluate = |inputs: &[u16]| -> Result<Vec<_>, Error> {
        let mut labs = vec![0; 3 * (inputs.len() / dimensions)];
        transform.apply(inputs, &mut labs)?;
        labs.as_chunks::<3>()
            .0
            .iter()
            .zip(inputs.chunks_exact(dimensions))
            .map(|(&encoded, device)| {
                let lab = lab16(encoded)?;
                Ok(Nearest {
                    device: device.to_vec(),
                    lab_d50: lab.components(),
                    delta_e00: delta_e_2000(target, lab, [1.; 3])?,
                    evaluations: 0,
                })
            })
            .collect()
    };
    let count = levels.pow(dimensions as u32);
    let mut grid = Vec::with_capacity(count * dimensions);
    for mut index in 0..count {
        for _ in 0..dimensions {
            grid.push(((index % levels) * 65535 / (levels - 1)) as u16);
            index /= levels;
        }
    }
    let order = |a: &Nearest, b: &Nearest| {
        a.delta_e00
            .total_cmp(&b.delta_e00)
            .then(a.device.cmp(&b.device))
    };
    let mut seeds = evaluate(&grid)?;
    seeds.sort_unstable_by(order);
    seeds.truncate(limits.starts);
    let mut evaluated = count;
    for seed in &mut seeds {
        let mut step = (65535 / (levels - 1)) as i32;
        for _ in 0..limits.refinements {
            step = (step / 2).max(1);
            let neighbors = neighborhood(&seed.device, step);
            evaluated += neighbors.len() / dimensions;
            if let Some(candidate) = evaluate(&neighbors)?.into_iter().min_by(order)
                && order(&candidate, seed).is_lt()
            {
                *seed = candidate;
            }
        }
    }
    let mut best = seeds.into_iter().min_by(order).ok_or(Error::Input)?;
    best.evaluations = evaluated;
    Ok(best)
}

fn neighborhood(device: &[u16], step: i32) -> Vec<u16> {
    let count = 3usize.pow(device.len() as u32);
    let mut neighbors = Vec::with_capacity(count * device.len());
    for mut index in 0..count {
        for &coordinate in device {
            let offset = (index % 3) as i32 - 1;
            neighbors.push((i32::from(coordinate) + offset * step).clamp(0, 65535) as u16);
            index /= 3;
        }
    }
    neighbors
}
