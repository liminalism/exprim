use super::Error;

#[derive(Debug, Clone, Copy)]
pub struct Statistics {
    pub mean: f64,
    pub p95: f64,
    pub p99: f64,
    pub maximum: f64,
    pub position: (usize, usize),
    pub fraction_above: f64,
}

/// Histogram quantiles report the upper edge of 0.1-wide bins. The overflow
/// bin (differences >= 200) reports the observed maximum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantiles {
    Exact,
    Histogram,
}

pub fn summarize(
    values: impl IntoIterator<Item = Result<f64, Error>>,
    width: usize,
    height: usize,
    threshold: f64,
    method: Quantiles,
) -> Result<Statistics, Error> {
    let n = width
        .checked_mul(height)
        .filter(|n| *n > 0)
        .ok_or(Error::InvalidRaster)?;
    if !threshold.is_finite() {
        return Err(Error::NonFinite);
    }
    let mut samples = Vec::new();
    let mut bins = [0usize; 2001];
    let mut count = 0;
    let mut mean = 0.;
    let mut above = 0;
    let mut maximum = 0.;
    let mut index = 0;
    for sample in values {
        let v = sample?;
        if count >= n || !v.is_finite() || v < 0. {
            return Err(Error::InvalidRaster);
        }
        if v > maximum {
            maximum = v;
            index = count
        }
        count += 1;
        mean += (v - mean) / count as f64;
        above += usize::from(v > threshold);
        match method {
            Quantiles::Exact => {
                samples.try_reserve(1).map_err(|_| Error::InvalidRaster)?;
                samples.push(v)
            }
            Quantiles::Histogram => bins[((v * 10.) as usize).min(2000)] += 1,
        }
    }
    if count != n {
        return Err(Error::InvalidRaster);
    }
    samples.sort_unstable_by(f64::total_cmp);
    Ok(Statistics {
        mean,
        p95: percentile_value(&samples, &bins, n, maximum, 95),
        p99: percentile_value(&samples, &bins, n, maximum, 99),
        maximum,
        position: (index % width, index / width),
        fraction_above: above as f64 / n as f64,
    })
}

fn percentile_value(samples: &[f64], bins: &[usize; 2001], n: usize, maximum: f64, p: u128) -> f64 {
    let rank = (p * n as u128).div_ceil(100) as usize;
    if !samples.is_empty() {
        return samples[rank - 1];
    }
    let mut total = 0;
    for (i, c) in bins.iter().enumerate() {
        total += c;
        if total < rank {
            continue;
        }
        if i == 2000 {
            return maximum;
        }
        return maximum.min((i + 1) as f64 / 10.);
    }
    maximum
}

/// Compare opaque display rasters with encoded sRGB channels. Alpha is ignored.
pub fn compare_rgba_bgra(
    ours: &[u8],
    reference: &[u8],
    width: usize,
    height: usize,
    threshold: f64,
) -> Result<Statistics, Error> {
    let len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or(Error::InvalidRaster)?;
    if ours.len() != len || reference.len() != len {
        return Err(Error::InvalidRaster);
    }
    let distances = ours
        .as_chunks::<4>()
        .0
        .iter()
        .zip(reference.as_chunks::<4>().0.iter())
        .map(|(a, b)| {
            let a = [a[0], a[1], a[2]];
            let b = [b[2], b[1], b[0]];
            if a == b {
                return Ok(0.);
            }
            super::metrics::delta_e_2000(super::srgb8_lab(a)?, super::srgb8_lab(b)?, [1.; 3])
        });
    summarize(
        distances,
        width,
        height,
        threshold,
        if len <= 4 * 65536 {
            Quantiles::Exact
        } else {
            Quantiles::Histogram
        },
    )
}
