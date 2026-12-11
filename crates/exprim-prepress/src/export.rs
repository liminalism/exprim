//! Multipage background export worker.
//!
//! [`ExportWorker`] owns a [`ProofSession`] and exports pages one at a time,
//! recording the peak resident bytes and the wall-clock latency of each page.
//! A worker owns everything it touches, so it can be moved onto a background
//! thread while the caller keeps the cancellation token and joins on a channel.

use serde::Serialize;
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use crate::proof::ProofImage;
use crate::proof_session::ProofSession;
use crate::{Cancellation, Error};

/// One page to export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExportJob {
    /// One-based page number.
    pub page: NonZeroU32,
}

impl ExportJob {
    pub fn new(page: NonZeroU32) -> Self {
        Self { page }
    }
}

/// What one exported page cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExportMetrics {
    pub page: u32,
    pub dpi: u32,
    pub width: u32,
    pub height: u32,
    /// Bytes in the finished RGB8 surface.
    pub output_bytes: usize,
    /// Peak bytes live at once: rendered surface, finished surface and the
    /// session's reusable scratch buffers.
    pub peak_bytes: usize,
    /// Wall-clock time to render and convert the page.
    pub elapsed_micros: u64,
}

impl ExportMetrics {
    pub fn elapsed(&self) -> Duration {
        Duration::from_micros(self.elapsed_micros)
    }

    fn of(image: &ProofImage, scratch: usize) -> Self {
        let output_bytes = image.rgb8.len();
        Self {
            page: image.page,
            dpi: image.dpi,
            width: image.width,
            height: image.height,
            output_bytes,
            // The render surface and the finished surface are both live while
            // the page converts, on top of the session's scratch buffers.
            peak_bytes: output_bytes.saturating_mul(2).saturating_add(scratch),
            elapsed_micros: 0,
        }
    }
}

/// A finished export: the proof plus what it cost.
#[derive(Debug, Clone)]
pub struct ExportOutcome {
    pub image: ProofImage,
    pub metrics: ExportMetrics,
}

/// Summary of a whole batch.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct ExportReport {
    /// One entry per exported page, in job order.
    pub pages: Vec<ExportMetrics>,
    /// Jobs skipped because the token was already set when they were reached.
    pub skipped: usize,
    /// Sum of every page's elapsed time.
    pub total_micros: u64,
    /// Largest peak of any one page.
    pub peak_bytes: usize,
}

/// Exports pages through one cached session.
#[derive(Debug)]
pub struct ExportWorker<'a> {
    session: ProofSession<'a>,
}

impl<'a> ExportWorker<'a> {
    pub fn new(session: ProofSession<'a>) -> Self {
        Self { session }
    }

    /// Export one page, measuring its memory and latency.
    pub fn export(
        &mut self,
        job: ExportJob,
        cancellation: &Cancellation,
    ) -> Result<ExportOutcome, Error> {
        let started = Instant::now();
        let image = self.session.proof_page(job.page, cancellation)?;
        let elapsed = started.elapsed();
        let mut metrics = ExportMetrics::of(&image, self.session.scratch_bytes());
        metrics.elapsed_micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        Ok(ExportOutcome { image, metrics })
    }

    /// Export every job, never stopping early.
    ///
    /// Jobs reached after the token is set are skipped and counted, so a
    /// cancelled batch still reports the pages that finished. The per-job
    /// results are returned in job order.
    pub fn export_all(
        &mut self,
        jobs: &[ExportJob],
        cancellation: &Cancellation,
    ) -> (Vec<Result<ExportOutcome, Error>>, ExportReport) {
        let mut results = Vec::with_capacity(jobs.len());
        let mut report = ExportReport::default();
        for job in jobs {
            if cancellation.is_cancelled() {
                report.skipped += 1;
                results.push(Err(Error::Cancelled));
                continue;
            }
            match self.export(*job, cancellation) {
                Ok(outcome) => {
                    let metrics = outcome.metrics;
                    report.total_micros += metrics.elapsed_micros;
                    report.peak_bytes = report.peak_bytes.max(metrics.peak_bytes);
                    report.pages.push(metrics);
                    results.push(Ok(outcome));
                }
                Err(error) => results.push(Err(error)),
            }
        }
        (results, report)
    }
}
