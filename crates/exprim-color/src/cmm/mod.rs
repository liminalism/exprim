//! Stage-compiled color management transforms, built-in ICC v4 profiles,
//! CMYK device links, and optional differential test oracles.

mod bpc;
mod builtin;
mod chad;
mod device_link;
#[cfg(feature = "oracle-lcms")]
mod lcms;
#[cfg(feature = "oracle-mox")]
mod mox;
mod native;

pub use builtin::builtin;
pub use device_link::CmykDeviceLink;
#[cfg(feature = "oracle-lcms")]
pub use lcms::LittleCms;
#[cfg(feature = "oracle-mox")]
pub use mox::Mox;
pub use native::Native;

use crate::icc::{Profile, Signature};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Intent {
    Perceptual,
    #[default]
    RelativeColorimetric,
    Saturation,
    AbsoluteColorimetric,
}

#[derive(Debug)]
pub enum Error {
    Unsupported(String),
    Backend(String),
    SampleLength,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

pub(super) fn backend(e: impl std::fmt::Display) -> Error {
    Error::Backend(e.to_string())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options<'a> {
    pub intent: Intent,
    pub bpc: bool,
    pub preserve_black: bool,
    pub proof: Option<&'a [u8]>,
}

#[derive(Debug)]
pub struct Provenance {
    pub backend: String,
    pub input_hash: String,
    pub output_hash: String,
    pub intent: Intent,
    pub bpc: bool,
    pub interpolation: &'static str,
    pub precision: &'static str,
}

type Run = dyn Fn(&[u16], &mut [u16]) -> Result<(), Error> + Send + Sync;

pub struct Transform {
    run: Box<Run>,
    input: usize,
    output: usize,
    pub provenance: Provenance,
}

impl std::fmt::Debug for Transform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Transform")
            .field("input", &self.input)
            .field("output", &self.output)
            .field("provenance", &self.provenance)
            .finish_non_exhaustive()
    }
}

impl Transform {
    pub fn apply(&self, src: &[u16], dst: &mut [u16]) -> Result<(), Error> {
        if !src.len().is_multiple_of(self.input)
            || !dst.len().is_multiple_of(self.output)
            || src.len() / self.input != dst.len() / self.output
            || src.len() / self.input > u32::MAX as usize
        {
            return Err(Error::SampleLength);
        }
        if src.is_empty() {
            return Ok(());
        }
        (self.run)(src, dst)
    }
}

pub trait ColorManagementModule {
    fn compile(&self, a: &Profile<'_>, b: &Profile<'_>, o: Options<'_>)
    -> Result<Transform, Error>;
}

pub fn production_backend() -> &'static dyn ColorManagementModule {
    &Native
}

pub fn channels(s: Signature) -> Result<usize, Error> {
    match &s {
        b"RGB " | b"Lab " => Ok(3),
        b"CMYK" => Ok(4),
        b"GRAY" => Ok(1),
        _ => Err(Error::Unsupported(format!(
            "device space {}",
            String::from_utf8_lossy(&s)
        ))),
    }
}

pub(super) fn check(a: &Profile<'_>, b: &Profile<'_>, o: Options<'_>) -> Result<(), Error> {
    for p in [a, b] {
        if !matches!(&p.class, b"scnr" | b"mntr" | b"prtr" | b"spac" | b"abst") {
            return Err(Error::Unsupported(format!(
                "profile class {}",
                String::from_utf8_lossy(&p.class)
            )));
        }
        channels(p.space)?;
    }
    for (active, name) in [
        (o.proof.is_some(), "proofing profile"),
        (o.preserve_black, "black preservation"),
    ] {
        if active {
            return Err(Error::Unsupported(name.into()));
        }
    }
    Ok(())
}

pub(super) fn provenance(
    a: &Profile<'_>,
    b: &Profile<'_>,
    o: Options<'_>,
    backend: String,
    interpolation: &'static str,
) -> Provenance {
    Provenance {
        backend,
        input_hash: a.hash(),
        output_hash: b.hash(),
        intent: o.intent,
        bpc: o.bpc,
        interpolation,
        precision: "16-bit samples",
    }
}
