//! Bounded TIFF decoding and grayscale PNG publication for plate separations.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

use tiff::{
    ColorType,
    decoder::{Decoder, DecodingResult},
    tags::Tag,
};

use crate::Cancellation;

use super::{MAX_SEPARATION_PIXELS, MAX_STRIP_BYTES, SeparationError, check_cancellation, failed};

/// Read a TIFF's declared raster dimensions without decoding its strips.
pub(crate) fn dimensions(path: &Path) -> Result<(u32, u32), SeparationError> {
    let file = File::open(path).map_err(failed)?;
    let mut decoder = Decoder::new(BufReader::new(file)).map_err(failed)?;
    decoder.dimensions().map_err(failed)
}

/// Read one grayscale TIFF plate (8-bit or 16-bit) into normalized 16-bit ink
/// coverage (`0 = paper`, `65535 = full ink`), bounded by pixel and strip
/// budgets.
pub(crate) fn read_plate_u16(
    path: &Path,
    expected_width: u32,
    expected_height: u32,
    max_pixels: usize,
) -> Result<Vec<u16>, SeparationError> {
    if expected_width == 0 || expected_height == 0 {
        return Err(SeparationError::InvalidArgument(
            "plate dimensions must be non-zero".into(),
        ));
    }
    let total_pixels = usize::try_from(expected_width)
        .ok()
        .and_then(|across| across.checked_mul(usize::try_from(expected_height).ok()?))
        .ok_or_else(|| SeparationError::Limit("plate dimensions overflow memory".into()))?;
    let pixel_limit = max_pixels.min(usize::try_from(MAX_SEPARATION_PIXELS).unwrap_or(usize::MAX));
    if total_pixels > pixel_limit {
        return Err(SeparationError::Limit(format!(
            "{} is {expected_width}x{expected_height}, exceeding the {pixel_limit} pixel budget",
            path.display()
        )));
    }

    let file = File::open(path).map_err(failed)?;
    let mut decoder = Decoder::new(BufReader::new(file)).map_err(failed)?;
    let (width, height) = decoder.dimensions().map_err(failed)?;
    if (width, height) != (expected_width, expected_height) {
        return Err(failed(format!(
            "{} is {width}x{height}, expected {expected_width}x{expected_height}",
            path.display()
        )));
    }

    #[derive(Clone, Copy)]
    enum PlateDepth {
        Gray8,
        Gray16,
    }

    let depth = match decoder.colortype().map_err(failed)? {
        ColorType::Gray(8) => PlateDepth::Gray8,
        ColorType::Gray(16) => PlateDepth::Gray16,
        _ => {
            return Err(failed(format!(
                "{} is not an 8-bit or 16-bit grayscale plate",
                path.display()
            )));
        }
    };
    let bytes_per_sample = match depth {
        PlateDepth::Gray8 => 1usize,
        PlateDepth::Gray16 => 2usize,
    };

    let rows_per_strip = rows_per_strip(&mut decoder, path)?;
    let strip_count = decoder.strip_count().map_err(failed)?;
    if strip_count == 0
        || u64::from(strip_count) != u64::from(height).div_ceil(u64::from(rows_per_strip))
    {
        return Err(failed(format!(
            "{} has inconsistent strip layout",
            path.display()
        )));
    }

    let mut ink = Vec::with_capacity(total_pixels);
    for strip in 0..strip_count {
        let first_row = strip
            .checked_mul(rows_per_strip)
            .ok_or_else(|| SeparationError::Limit("TIFF strip row overflow".into()))?;
        let rows = rows_per_strip.min(height.saturating_sub(first_row));
        let expected_samples = usize::try_from(u64::from(rows) * u64::from(width))
            .map_err(|_| SeparationError::Limit("TIFF strip does not fit in memory".into()))?;
        let expected_bytes = expected_samples
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| SeparationError::Limit("TIFF strip does not fit in memory".into()))?;
        if expected_bytes > MAX_STRIP_BYTES {
            return Err(SeparationError::Limit(format!(
                "TIFF strip of {expected_bytes} bytes exceeds the {MAX_STRIP_BYTES} byte budget"
            )));
        }

        match (depth, decoder.read_chunk(strip).map_err(failed)?) {
            (PlateDepth::Gray8, DecodingResult::U8(data)) => {
                if data.len() != expected_samples {
                    return Err(failed(format!(
                        "{} strip {strip} has {} samples, expected {expected_samples}",
                        path.display(),
                        data.len()
                    )));
                }
                ink.extend(data.into_iter().map(|sample| u16::from(255 - sample) * 257));
            }
            (PlateDepth::Gray16, DecodingResult::U16(data)) => {
                if data.len() != expected_samples {
                    return Err(failed(format!(
                        "{} strip {strip} has {} samples, expected {expected_samples}",
                        path.display(),
                        data.len()
                    )));
                }
                ink.extend(data.into_iter().map(|sample| u16::MAX - sample));
            }
            _ => {
                return Err(failed(format!(
                    "{} strip {strip} sample format did not match header",
                    path.display()
                )));
            }
        }
    }

    if ink.len() != total_pixels {
        return Err(failed(format!(
            "{} decoded {} pixels, expected {total_pixels}",
            path.display(),
            ink.len()
        )));
    }
    Ok(ink)
}

struct Plate {
    path: PathBuf,
    decoder: Decoder<BufReader<File>>,
    width: u32,
    height: u32,
    rows_per_strip: u32,
    strip_count: u32,
}

/// Stream four Gray8 TIFF plates into a 16-bit grayscale PNG of total area
/// coverage in hundredths of a percent. Returns the raster dimensions and the
/// largest coverage sample.
pub(crate) fn write_tac(
    paths: [&Path; 4],
    out: &Path,
    cancellation: &Cancellation,
) -> Result<(u32, u32, u16), SeparationError> {
    check_cancellation(cancellation)?;

    let mut plates = Vec::with_capacity(paths.len());
    for path in paths {
        let file = File::open(path).map_err(failed)?;
        let mut decoder = Decoder::new(BufReader::new(file)).map_err(failed)?;
        let (width, height) = decoder.dimensions().map_err(failed)?;
        if width == 0 || height == 0 {
            return Err(failed(format!("{} has an empty raster", path.display())));
        }
        let pixels = u64::from(width) * u64::from(height);
        if pixels > MAX_SEPARATION_PIXELS {
            return Err(SeparationError::Limit(format!(
                "{} is {width}x{height}, exceeding the {MAX_SEPARATION_PIXELS} pixel budget",
                path.display()
            )));
        }
        if decoder.colortype().map_err(failed)? != ColorType::Gray(8) {
            return Err(failed(format!(
                "{} is not an 8-bit grayscale plate",
                path.display()
            )));
        }
        let rows_per_strip = rows_per_strip(&mut decoder, path)?;
        let strip_count = decoder.strip_count().map_err(failed)?;
        if strip_count == 0
            || u64::from(strip_count) != u64::from(height).div_ceil(u64::from(rows_per_strip))
        {
            return Err(failed(format!(
                "{} has inconsistent strip layout",
                path.display()
            )));
        }
        plates.push(Plate {
            path: path.to_path_buf(),
            decoder,
            width,
            height,
            rows_per_strip,
            strip_count,
        });
    }

    let (first, rest) = plates
        .split_first()
        .ok_or_else(|| failed("total area coverage requires four plates"))?;
    for plate in rest {
        if plate.width != first.width
            || plate.height != first.height
            || plate.rows_per_strip != first.rows_per_strip
            || plate.strip_count != first.strip_count
        {
            return Err(failed(format!(
                "{} does not match {} in raster or strip layout",
                plate.path.display(),
                first.path.display()
            )));
        }
    }
    let width = first.width;
    let height = first.height;
    let rows_per_strip = first.rows_per_strip;
    let strip_count = first.strip_count;

    let file = File::options()
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(failed)?;
    let mut tac_writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(&mut tac_writer, width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder
        .add_text_chunk(
            "Description".into(),
            "Process total area coverage in hundredths of a percent".into(),
        )
        .map_err(failed)?;
    let mut writer = encoder.write_header().map_err(failed)?;
    let mut max_units = 0u16;
    {
        let mut stream = writer.stream_writer().map_err(failed)?;
        let mut samples = Vec::with_capacity(4);
        let mut row = Vec::new();
        for strip in 0..strip_count {
            check_cancellation(cancellation)?;
            let first_row = strip
                .checked_mul(rows_per_strip)
                .ok_or_else(|| SeparationError::Limit("TIFF strip row overflow".into()))?;
            let rows = rows_per_strip.min(height.saturating_sub(first_row));
            let expected = usize::try_from(u64::from(rows) * u64::from(width))
                .map_err(|_| SeparationError::Limit("TIFF strip does not fit in memory".into()))?;
            if expected > MAX_STRIP_BYTES {
                return Err(SeparationError::Limit(format!(
                    "TIFF strip of {expected} bytes exceeds the {MAX_STRIP_BYTES} byte budget"
                )));
            }
            samples.clear();
            for plate in &mut plates {
                let data = match plate.decoder.read_chunk(strip).map_err(failed)? {
                    DecodingResult::U8(data) => data,
                    _ => {
                        return Err(failed(format!(
                            "{} did not decode as 8-bit grayscale",
                            plate.path.display()
                        )));
                    }
                };
                if data.len() != expected {
                    return Err(failed(format!(
                        "{} strip {strip} has {} samples, expected {expected}",
                        plate.path.display(),
                        data.len()
                    )));
                }
                samples.push(data);
            }
            row.clear();
            row.reserve(
                expected.checked_mul(2).ok_or_else(|| {
                    SeparationError::Limit("TAC row does not fit in memory".into())
                })?,
            );
            for pixel in 0..expected {
                let ink: u32 = samples
                    .iter()
                    .map(|plane| 255 - u32::from(plane[pixel]))
                    .sum();
                let units = ((20_000 * ink + 255) / 510) as u16;
                max_units = max_units.max(units);
                row.extend_from_slice(&units.to_be_bytes());
            }
            stream.write_all(&row).map_err(failed)?;
        }
        stream.finish().map_err(failed)?;
    }
    writer.finish().map_err(failed)?;
    tac_writer.flush().map_err(failed)?;
    tac_writer.get_ref().sync_all().map_err(failed)?;
    Ok((width, height, max_units))
}

fn rows_per_strip(
    decoder: &mut Decoder<BufReader<File>>,
    path: &Path,
) -> Result<u32, SeparationError> {
    let rows = decoder
        .get_tag_unsigned::<u32>(Tag::RowsPerStrip)
        .map_err(failed)?;
    if rows == 0 {
        return Err(failed(format!(
            "{} declares zero RowsPerStrip",
            path.display()
        )));
    }
    Ok(rows)
}
