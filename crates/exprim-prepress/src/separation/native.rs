//! Native separation runner: prepares `NativePagePlates` (`PreparedPlates`) for
//! one page, streams bounded strips into per-plate 16-bit grayscale TIFFs plus
//! a process TAC PNG, and publishes the staged directory only after every
//! artifact is complete.

use std::{
    fs::File,
    io::{BufWriter, Write},
    num::{NonZeroU32, NonZeroUsize},
    path::Path,
};

use tiff::{
    encoder::{Rational, TiffEncoder, colortype::Gray16},
    tags::ResolutionUnit,
};

use crate::{Cancellation, InspectLimits, PlateStrip, PreparedPlates, PrintDocument};

use super::{
    MAX_SEPARATION_PIXELS, MAX_STRIP_BYTES, PROCESS_PLATES, PlateEntry, PlateKind,
    SEPARATION_SCHEMA_VERSION, SeparationError, SeparationReport, TAC_FILE, TacSummary,
    ValidatedPaths, check_cancellation, failed, publish_staged, tac_summary, verify_source,
    write_report_json,
};

/// Bound on simultaneously open plate files.
const MAX_PLATES: usize = 32;
/// Bound on the staged output's total sample bytes.
const MAX_STAGING_BYTES: u64 = 1 << 30;
/// Machine-readable renderer label emitted into `separations.json`.
const RENDERER_NAME: &str = "native-rectangle-plates";

/// Prepare one page natively and publish the staged directory.
pub(crate) fn render(
    paths: &ValidatedPaths,
    page: NonZeroU32,
    dpi: NonZeroU32,
    expected_source: &str,
    cancellation: &Cancellation,
) -> Result<SeparationReport, SeparationError> {
    check_cancellation(cancellation)?;

    let limits = InspectLimits {
        cancellation: cancellation.flag(),
        ..InspectLimits::default()
    };
    let file = File::open(&paths.input).map_err(failed)?;
    let document = PrintDocument::from_reader(file, limits)?;
    verify_source(expected_source, &document.source().sha256)?;

    let plates = document.prepare_plates(page, dpi)?;
    let names = plates.plate_names();
    if names.len() > MAX_PLATES {
        return Err(SeparationError::Limit(format!(
            "page needs {} plates, over the {MAX_PLATES} limit",
            names.len()
        )));
    }
    let [width, height] = plates.dimensions();
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_SEPARATION_PIXELS {
        return Err(SeparationError::Limit(format!(
            "requested raster {width}x{height} exceeds the {MAX_SEPARATION_PIXELS} pixel budget"
        )));
    }
    staging_budget(width, height, names.len())?;

    let staging = tempfile::Builder::new()
        .prefix(".separate-native-")
        .tempdir_in(&paths.parent)
        .map_err(failed)?;
    let (tac, plate_entries) = write_outputs(
        &plates,
        staging.path(),
        width,
        height,
        dpi.get(),
        cancellation,
    )?;

    let report = SeparationReport {
        schema_version: SEPARATION_SCHEMA_VERSION,
        renderer: RENDERER_NAME.to_owned(),
        renderer_version: env!("CARGO_PKG_VERSION").to_owned(),
        source_sha256: document.source().sha256.clone(),
        page: page.get(),
        dpi: dpi.get(),
        width,
        height,
        composite: None,
        plates: plate_entries,
        tac,
        warnings: Vec::new(),
    };
    write_report_json(staging.path(), &report)?;
    check_cancellation(cancellation)?;
    publish_staged(staging, &paths.output)?;
    Ok(report)
}

fn staging_budget(width: u32, height: u32, plates: usize) -> Result<(), SeparationError> {
    let planes = u64::try_from(plates + 1)
        .map_err(|_| SeparationError::Limit("plate count overflow".into()))?;
    let bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(2 * planes))
        .ok_or_else(|| SeparationError::Limit("staged size overflow".into()))?;
    if bytes > MAX_STAGING_BYTES {
        return Err(SeparationError::Limit(format!(
            "staged output of {bytes} bytes exceeds the {MAX_STAGING_BYTES} byte budget"
        )));
    }
    Ok(())
}

fn write_outputs(
    plates: &PreparedPlates<'_>,
    staged: &Path,
    width: u32,
    height: u32,
    dpi: u32,
    cancellation: &Cancellation,
) -> Result<(TacSummary, Vec<PlateEntry>), SeparationError> {
    let names = plates.plate_names();
    let plane_count = names.len();
    let rows = strip_rows(width, plane_count, height)?;

    let mut files = Vec::with_capacity(plane_count);
    for index in 0..plane_count {
        let file = File::options()
            .write(true)
            .create_new(true)
            .open(staged.join(format!("{index}.tif")))
            .map_err(failed)?;
        files.push(BufWriter::new(file));
    }
    let mut encoders: Vec<TiffEncoder<&mut BufWriter<File>>> = files
        .iter_mut()
        .map(|writer| TiffEncoder::new(writer).map_err(failed))
        .collect::<Result<_, _>>()?;
    let mut images = Vec::with_capacity(plane_count);
    for encoder in &mut encoders {
        let mut image = encoder.new_image::<Gray16>(width, height).map_err(failed)?;
        image.resolution(ResolutionUnit::Inch, Rational { n: dpi, d: 1 });
        image.rows_per_strip(rows).map_err(failed)?;
        images.push(image);
    }

    let tac_path = staged.join(TAC_FILE);
    let mut tac_writer = BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(&tac_path)
            .map_err(failed)?,
    );
    let mut encoder = png::Encoder::new(&mut tac_writer, width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder
        .add_text_chunk(
            "Description".into(),
            "Process total area coverage in hundredths of a percent".into(),
        )
        .map_err(failed)?;
    let mut tac_image = encoder.write_header().map_err(failed)?;
    let mut tac_stream = tac_image.stream_writer().map_err(failed)?;

    let scratch_cap = usize::try_from(width)
        .ok()
        .and_then(|across| across.checked_mul(usize::try_from(rows).ok()?))
        .ok_or_else(|| SeparationError::Limit("plate strip does not fit in memory".into()))?;
    let mut scratch = Vec::with_capacity(scratch_cap);
    let mut max_units = 0u16;
    let mut start = 0u32;
    while start < height {
        check_cancellation(cancellation)?;
        let band = rows.min(height - start);

        // One strip render feeds every plate encoder and the TAC accumulation.
        let strip = plates.render_strip(start, band, NonZeroUsize::new(MAX_STRIP_BYTES))?;
        for (index, image) in images.iter_mut().enumerate() {
            let plane = strip
                .plane(index)
                .ok_or_else(|| failed("rendered strip omitted a plate plane"))?;
            // Stored samples are ink coverage measured from white, matching
            // the external runner's plate TIFFs: 0 is full ink.
            scratch.clear();
            scratch.extend(plane.iter().map(|ink| u16::MAX - ink));
            image.write_strip(&scratch).map_err(failed)?;
        }
        write_tac_rows(&strip, width, band, &mut tac_stream, &mut max_units)?;
        start += band;
    }

    tac_stream.finish().map_err(failed)?;
    tac_image.finish().map_err(failed)?;
    tac_writer.flush().map_err(failed)?;
    tac_writer.get_ref().sync_all().map_err(failed)?;
    for image in images {
        image.finish().map_err(failed)?;
    }
    drop(encoders);
    for writer in &mut files {
        writer.flush().map_err(failed)?;
        writer.get_ref().sync_all().map_err(failed)?;
    }

    let entries = names
        .iter()
        .enumerate()
        .map(|(index, name)| PlateEntry {
            name: name.clone(),
            kind: if index < PROCESS_PLATES.len() {
                PlateKind::Process
            } else {
                PlateKind::Spot
            },
            file: format!("{index}.tif"),
        })
        .collect();
    Ok((tac_summary(max_units), entries))
}

fn strip_rows(width: u32, planes: usize, height: u32) -> Result<u32, SeparationError> {
    let planes =
        u64::try_from(planes).map_err(|_| SeparationError::Limit("plane count overflow".into()))?;
    let row_bytes = u64::from(width)
        .checked_mul(planes)
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(|| SeparationError::Limit("strip row size overflow".into()))?;
    let max_strip = MAX_STRIP_BYTES as u64;
    if row_bytes == 0 || row_bytes > max_strip {
        return Err(SeparationError::Limit(format!(
            "one strip row of {row_bytes} bytes exceeds the {max_strip} byte budget"
        )));
    }
    Ok((max_strip / row_bytes).min(u64::from(height)).max(1) as u32)
}

fn write_tac_rows(
    strip: &PlateStrip,
    width: u32,
    rows: u32,
    out: &mut impl Write,
    max_units: &mut u16,
) -> Result<(), SeparationError> {
    let across =
        usize::try_from(width).map_err(|_| SeparationError::Limit("TAC width overflow".into()))?;
    let row_count = usize::try_from(rows)
        .map_err(|_| SeparationError::Limit("TAC row count overflow".into()))?;
    let expected = across
        .checked_mul(row_count)
        .ok_or_else(|| SeparationError::Limit("TAC strip overflow".into()))?;

    let mut process = [&[][..]; PROCESS_PLATES.len()];
    for (index, slot) in process.iter_mut().enumerate() {
        let plane = strip
            .plane(index)
            .ok_or_else(|| failed("rendered strip omitted a process plane"))?;
        if plane.len() < expected {
            return Err(failed("rendered strip process plane is truncated"));
        }
        *slot = plane;
    }

    let mut row = Vec::with_capacity(
        across
            .checked_mul(2)
            .ok_or_else(|| SeparationError::Limit("TAC row buffer overflow".into()))?,
    );
    for y in 0..row_count {
        let start = y * across;
        row.clear();
        for x in 0..across {
            let index = start + x;
            let sum: u64 = process.iter().map(|plane| u64::from(plane[index])).sum();
            let units = u16::try_from((10_000 * sum + 65_535 / 2) / 65_535)
                .map_err(|_| failed("TAC sample overflows 16 bits"))?;
            *max_units = (*max_units).max(units);
            row.extend_from_slice(&units.to_be_bytes());
        }
        out.write_all(&row).map_err(failed)?;
    }
    Ok(())
}
