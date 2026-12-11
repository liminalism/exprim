use super::{
    Error,
    native::{Pipeline, compile_cmyk_device_link},
};
use crate::icc::Profile;

/// A compiled CMYK-to-CMYK ICC device link. Its tables define the black
/// generation strategy. Select the link for the job's printing conditions.
#[derive(Debug)]
pub struct CmykDeviceLink {
    pipeline: Pipeline,
    sha256: String,
}

impl CmykDeviceLink {
    pub fn compile(profile: &Profile<'_>) -> Result<Self, Error> {
        let pipeline = compile_cmyk_device_link(profile)?;
        Ok(Self {
            pipeline,
            sha256: profile.hash(),
        })
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Transform a complete strip in place. Channel order is C, M, Y, K.
    pub fn apply(&self, strip: &mut [[u16; 4]]) {
        self.pipeline.apply_in_place_u16_4(strip);
    }
}
