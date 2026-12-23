//! Off-thread proof and plate rendering.
//!
//! The window owns a [`Worker`]: a single render thread plus a bounded request
//! queue. The UI thread submits at most [`MAX_PENDING`] requests, never renders
//! itself, and collects finished work with [`Worker::poll`] once per frame.
//!
//! Every request carries a generation copied from the worker at submit time. A
//! page or profile change calls [`Worker::invalidate`], which bumps the
//! generation, cancels the running request's token and drops stale results on
//! arrival, so a slow render can never repaint a view it no longer describes.
//!
//! Expensive PDF plate separation happens once per page via
//! [`JobKind::LoadPlates`]. Subsequent plate toggles, view switches, and
//! display-profile updates re-composite in memory from the cached
//! `Arc<PlateSet>` via [`JobKind::RenderPlates`] without re-running separation.
//!
//! Proofs and plate visualizations are requested from `exprim` at full
//! 16-bit (`ProofFormat::Rgb16`) precision and retained alongside their
//! attached display ICC profile bytes; conversion to the 8-bit `XRGB8`
//! LiminalKit presentation bitmap happens once at upload.

use crate::review::Preview;
use exprim::{
    plates::{
        MAX_PLATE_PROOF_PIXELS, PlateMask, PlateProofBuffer, PlateProofProvenance,
        PlateProofSession, PlateSet, PlateViewMode, render_plate_without_press_buffer,
    },
    prepress::{Cancellation, Error as PrepressError, PrintDocument},
    proof::{ProofConfig, ProofFormat, ProofIntent, ProofMode, ProofPixels, ProofSession, f16},
    separation::BackendChoice,
};
use std::{
    num::NonZeroU32,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
};

/// Most requests waiting for the render thread before submissions are refused.
pub const MAX_PENDING: usize = 2;

/// Full-precision display buffer and attached display ICC profile retained
/// alongside the 8-bit presentation bitmap.
#[derive(Debug, Clone)]
pub struct RetainedDisplayBuffer {
    pub width: u32,
    pub height: u32,
    pub format: ProofFormat,
    pub pixels: ProofPixels,
    pub display_icc: Arc<[u8]>,
}

/// What a background request should produce.
#[derive(Debug, Clone)]
pub enum JobKind {
    FastProof {
        dpi: NonZeroU32,
    },
    LoadPlates {
        dpi: NonZeroU32,
        backend: BackendChoice,
        view: PlateViewMode,
        tac_limit_percent: u16,
    },
    RenderPlates {
        plates: Arc<PlateSet>,
        mask: PlateMask,
        view: PlateViewMode,
        tac_limit_percent: u16,
    },
}

/// The profiles a request renders with, snapshotted at submit time.
#[derive(Debug, Clone)]
pub struct Profiles {
    pub press: Option<Arc<[u8]>>,
    pub display: Arc<[u8]>,
}

/// A completed render, already detached from the document view that asked.
#[derive(Debug)]
pub enum Outcome {
    FastProof {
        preview: Preview,
        buffer: RetainedDisplayBuffer,
        caption: String,
    },
    PlatesLoaded {
        plates: Arc<PlateSet>,
        preview: Preview,
        buffer: RetainedDisplayBuffer,
        provenance: PlateProofProvenance,
        view: PlateViewMode,
    },
    PlatesRendered {
        preview: Preview,
        buffer: RetainedDisplayBuffer,
        provenance: PlateProofProvenance,
        view: PlateViewMode,
    },
    Cancelled,
    Failed(String),
}

/// Why a render could not be queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Busy {
    /// [`MAX_PENDING`] requests are already queued or running.
    Full,
    /// The render thread is gone.
    Stopped,
}

impl Busy {
    pub fn message(self) -> String {
        match self {
            Self::Full => {
                format!("Still rendering; at most {MAX_PENDING} previews can be pending")
            }
            Self::Stopped => "The render worker stopped".into(),
        }
    }
}

/// One queued render.
struct Job {
    generation: u64,
    kind: JobKind,
    page: NonZeroU32,
    profiles: Profiles,
    cancellation: Cancellation,
}

/// A finished render tagged with the generation that requested it.
struct Done {
    generation: u64,
    outcome: Outcome,
}

/// Single render thread with a bounded, cancellable request queue.
pub struct Worker {
    jobs: Sender<Job>,
    done: Receiver<Done>,
    cancellation: Arc<AtomicBool>,
    generation: u64,
    pending: usize,
}

impl Worker {
    /// Start the render thread for `document`.
    pub fn spawn(document: Arc<PrintDocument>) -> std::io::Result<Self> {
        let (jobs, received) = mpsc::channel::<Job>();
        let (finished, done) = mpsc::channel::<Done>();
        std::thread::Builder::new()
            .name("exprim-review-render".into())
            .spawn(move || run(&document, &received, &finished))?;
        Ok(Self {
            jobs,
            done,
            cancellation: Arc::new(AtomicBool::new(false)),
            generation: 0,
            pending: 0,
        })
    }

    /// Queue one render, or report why it cannot be queued.
    pub fn submit(
        &mut self,
        kind: JobKind,
        page: NonZeroU32,
        profiles: Profiles,
    ) -> Result<(), Busy> {
        if self.pending >= MAX_PENDING {
            return Err(Busy::Full);
        }
        let job = Job {
            generation: self.generation,
            kind,
            page,
            profiles,
            cancellation: Cancellation::new(Arc::clone(&self.cancellation)),
        };
        self.jobs.send(job).map_err(|_| Busy::Stopped)?;
        self.pending += 1;
        Ok(())
    }

    /// Cancel outstanding work and stop accepting its results.
    ///
    /// Queued requests keep their old token, so they observe the cancellation;
    /// later submissions get a fresh token.
    pub fn invalidate(&mut self) {
        self.cancellation.store(true, Ordering::Relaxed);
        self.cancellation = Arc::new(AtomicBool::new(false));
        self.generation += 1;
    }

    /// Take one finished render for the current generation, if any.
    pub fn poll(&mut self) -> Option<Outcome> {
        loop {
            let done = self.done.try_recv().ok()?;
            self.pending = self.pending.saturating_sub(1);
            if done.generation == self.generation {
                return Some(done.outcome);
            }
        }
    }

    /// Requests queued or running right now.
    #[cfg(test)]
    pub fn pending(&self) -> usize {
        self.pending
    }

    /// Block until every queued render has finished, keeping current results.
    #[cfg(test)]
    pub fn wait(&mut self) -> Vec<Outcome> {
        let mut kept = Vec::new();
        while self.pending > 0 {
            let Ok(done) = self.done.recv() else {
                self.pending = 0;
                break;
            };
            self.pending -= 1;
            if done.generation == self.generation {
                kept.push(done.outcome);
            }
        }
        kept
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.cancellation.store(true, Ordering::Relaxed);
    }
}

/// The render thread: one request at a time, stopping when the queue closes.
fn run(document: &PrintDocument, jobs: &Receiver<Job>, done: &Sender<Done>) {
    while let Ok(job) = jobs.recv() {
        let generation = job.generation;
        let outcome = render(document, job);
        let finished = Done {
            generation,
            outcome,
        };
        if done.send(finished).is_err() {
            return;
        }
    }
}

fn render(document: &PrintDocument, job: Job) -> Outcome {
    if job.cancellation.is_cancelled() {
        return Outcome::Cancelled;
    }
    match job.kind {
        JobKind::FastProof { dpi } => {
            fast_proof(document, job.page, dpi, &job.profiles, &job.cancellation)
        }
        JobKind::LoadPlates {
            dpi,
            backend,
            view,
            tac_limit_percent,
        } => load_plates(
            document,
            job.page,
            dpi,
            &backend,
            view,
            tac_limit_percent,
            &job.profiles,
            &job.cancellation,
        ),
        JobKind::RenderPlates {
            plates,
            mask,
            view,
            tac_limit_percent,
        } => render_plates(
            &plates,
            &mask,
            view,
            tac_limit_percent,
            &job.profiles,
            &job.cancellation,
        ),
    }
}

fn fast_proof(
    document: &PrintDocument,
    page: NonZeroU32,
    dpi: NonZeroU32,
    profiles: &Profiles,
    cancellation: &Cancellation,
) -> Outcome {
    let Some(press) = profiles.press.as_deref() else {
        return Outcome::Failed("Choose a press ICC with --press to preview a proof".into());
    };
    let config = ProofConfig::new(ProofMode::Paper, ProofIntent::Relative, false, dpi)
        .with_format(ProofFormat::Rgb16);
    let mut session = match ProofSession::new(document, config, press, Some(&profiles.display)) {
        Ok(session) => session,
        Err(error) => return failure(cancellation, error),
    };
    let (proof, report) = match session.proof_page_buffer_with_report(page, cancellation) {
        Ok(proof) => proof,
        Err(error) => return failure(cancellation, error),
    };
    let press_id = proof
        .provenance
        .press_sha256
        .get(..12)
        .unwrap_or(&proof.provenance.press_sha256);
    let display_id = proof
        .provenance
        .display_sha256
        .get(..12)
        .unwrap_or(&proof.provenance.display_sha256);
    let mut caption = format!(
        "{} · press {press_id} · display {display_id} · {} → 8-bit surface",
        proof.provenance.backend,
        proof.format().as_str()
    );
    if report.has_dropped_content() {
        let limit = if report.limit_reached { " (limit)" } else { "" };
        caption.push_str(&format!(
            " · warning: {} image(s), {} op(s) dropped{limit}",
            report.dropped_images, report.dropped_operations
        ));
    }
    let preview = pixels_to_preview(proof.width, proof.height, &proof.pixels);
    let buffer = RetainedDisplayBuffer {
        width: proof.width,
        height: proof.height,
        format: proof.format(),
        pixels: proof.pixels,
        display_icc: proof.display_icc,
    };
    Outcome::FastProof {
        preview,
        buffer,
        caption,
    }
}

#[allow(clippy::too_many_arguments)]
fn load_plates(
    document: &PrintDocument,
    page: NonZeroU32,
    dpi: NonZeroU32,
    backend: &BackendChoice,
    view: PlateViewMode,
    tac_limit_percent: u16,
    profiles: &Profiles,
    cancellation: &Cancellation,
) -> Outcome {
    let plates = match PlateSet::load_page(
        document,
        page,
        dpi,
        backend,
        MAX_PLATE_PROOF_PIXELS,
        cancellation,
    ) {
        Ok(plates) => Arc::new(plates),
        Err(error) => return failure(cancellation, error),
    };
    let effective_view = normalize_view(view, plates.plates.len());
    let mask = plates.full_mask();
    let rendered = match render_plates_buffer(
        &plates,
        &mask,
        effective_view,
        tac_limit_percent,
        profiles,
        cancellation,
    ) {
        Ok(rendered) => rendered,
        Err(error) => return failure(cancellation, error),
    };
    let preview = pixels_to_preview(rendered.width, rendered.height, &rendered.pixels);
    let buffer = RetainedDisplayBuffer {
        width: rendered.width,
        height: rendered.height,
        format: rendered.format(),
        pixels: rendered.pixels,
        display_icc: rendered.display_icc,
    };
    Outcome::PlatesLoaded {
        plates,
        preview,
        buffer,
        provenance: rendered.provenance,
        view: effective_view,
    }
}

fn render_plates(
    plates: &PlateSet,
    mask: &PlateMask,
    view: PlateViewMode,
    tac_limit_percent: u16,
    profiles: &Profiles,
    cancellation: &Cancellation,
) -> Outcome {
    let effective_view = normalize_view(view, plates.plates.len());
    let rendered = match render_plates_buffer(
        plates,
        mask,
        effective_view,
        tac_limit_percent,
        profiles,
        cancellation,
    ) {
        Ok(rendered) => rendered,
        Err(error) => return failure(cancellation, error),
    };
    let preview = pixels_to_preview(rendered.width, rendered.height, &rendered.pixels);
    let buffer = RetainedDisplayBuffer {
        width: rendered.width,
        height: rendered.height,
        format: rendered.format(),
        pixels: rendered.pixels,
        display_icc: rendered.display_icc,
    };
    Outcome::PlatesRendered {
        preview,
        buffer,
        provenance: rendered.provenance,
        view: effective_view,
    }
}

fn render_plates_buffer(
    plates: &PlateSet,
    mask: &PlateMask,
    view: PlateViewMode,
    tac_limit_percent: u16,
    profiles: &Profiles,
    cancellation: &Cancellation,
) -> Result<PlateProofBuffer, PrepressError> {
    if let Some(press) = profiles.press.as_deref() {
        let session = PlateProofSession::new(press, Some(&profiles.display), ProofMode::Relative)?;
        return session.render_buffer(
            plates,
            mask,
            view,
            tac_limit_percent,
            ProofFormat::Rgb16,
            cancellation,
        );
    }
    match view {
        PlateViewMode::SinglePlate { .. } | PlateViewMode::ProcessTac { .. } => {
            render_plate_without_press_buffer(plates, view, ProofFormat::Rgb16, cancellation)
        }
        PlateViewMode::PressSimulation | PlateViewMode::DisplayGamutWarning { .. } => {
            Err(PrepressError::Document(
                "Choose a press ICC with --press or drop a press ICC for plate simulation".into(),
            ))
        }
    }
}

fn normalize_view(view: PlateViewMode, plate_count: usize) -> PlateViewMode {
    match view {
        PlateViewMode::SinglePlate { index } if plate_count > 0 => PlateViewMode::SinglePlate {
            index: index % plate_count,
        },
        other => other,
    }
}

/// Convert packed proof pixels into the 8-bit XRGB8 bitmap expected by
/// LiminalKit, performing a single clean rounding step at presentation upload.
pub(crate) fn pixels_to_preview(width: u32, height: u32, pixels: &ProofPixels) -> Preview {
    match pixels {
        ProofPixels::Rgb8(rgb8) => rgb8_to_preview(width, height, rgb8),
        ProofPixels::Rgb16(rgb16) => rgb16_to_preview(width, height, rgb16),
        ProofPixels::RgbF16(rgb_f16) => {
            let xrgb = rgb_f16
                .as_chunks::<3>()
                .0
                .iter()
                .map(|rgb| {
                    let r = f16_to_u8(rgb[0]);
                    let g = f16_to_u8(rgb[1]);
                    let b = f16_to_u8(rgb[2]);
                    u32::from_be_bytes([255, r, g, b])
                })
                .collect();
            Preview {
                width,
                height,
                pixels: xrgb,
            }
        }
    }
}

/// Convert packed RGB16 pixels into the XRGB8 bitmap expected by LiminalKit.
pub(crate) fn rgb16_to_preview(width: u32, height: u32, rgb16: &[u16]) -> Preview {
    let pixels = rgb16
        .as_chunks::<3>()
        .0
        .iter()
        .map(|rgb| {
            let r = ((u32::from(rgb[0]) + 128) / 257) as u8;
            let g = ((u32::from(rgb[1]) + 128) / 257) as u8;
            let b = ((u32::from(rgb[2]) + 128) / 257) as u8;
            u32::from_be_bytes([255, r, g, b])
        })
        .collect();
    Preview {
        width,
        height,
        pixels,
    }
}

/// Convert packed RGB8 pixels into the XRGB8 bitmap expected by LiminalKit.
pub(crate) fn rgb8_to_preview(width: u32, height: u32, rgb8: &[u8]) -> Preview {
    let pixels = rgb8
        .as_chunks::<3>()
        .0
        .iter()
        .map(|rgb| u32::from_be_bytes([255, rgb[0], rgb[1], rgb[2]]))
        .collect();
    Preview {
        width,
        height,
        pixels,
    }
}

fn f16_to_u8(bits: u16) -> u8 {
    let value = f16::f16_bits_to_f32(bits);
    if !value.is_finite() {
        return 0;
    }
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// A cancelled render is not a failure; anything else keeps its message.
fn failure(cancellation: &Cancellation, error: PrepressError) -> Outcome {
    if cancellation.is_cancelled() || matches!(error, PrepressError::Cancelled) {
        Outcome::Cancelled
    } else {
        Outcome::Failed(error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn worker_state_moves_between_threads() {
        assert_send::<Worker>();
        assert_send::<JobKind>();
        assert_send::<Outcome>();
        assert_send::<Profiles>();
        assert_send::<RetainedDisplayBuffer>();
    }

    #[test]
    fn rgb8_converts_to_xrgb_preview() {
        let preview = rgb8_to_preview(3, 1, &[255, 255, 255, 0, 0, 0, 0x12, 0x34, 0x56]);
        assert_eq!((preview.width, preview.height), (3, 1));
        assert_eq!(preview.pixels, vec![0xffffffff, 0xff000000, 0xff123456]);
    }

    #[test]
    fn rgb16_converts_to_xrgb_preview() {
        let preview = rgb16_to_preview(
            3,
            1,
            &[
                65_535,
                65_535,
                65_535,
                0,
                0,
                0,
                0x12 * 257,
                0x34 * 257,
                0x56 * 257,
            ],
        );
        assert_eq!((preview.width, preview.height), (3, 1));
        assert_eq!(preview.pixels, vec![0xffffffff, 0xff000000, 0xff123456]);
    }
}
