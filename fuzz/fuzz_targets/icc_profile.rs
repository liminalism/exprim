#![no_main]

use exprim::cmm::{ColorManagementModule, Intent, Native, Options};
use exprim::icc::{DeviceTransform, Limits, LutIntent, LutStage, LutTag, Profile, Signature};
use libfuzzer_sys::fuzz_target;

fn exercise_stage(stage: &LutStage<'_>) {
    match stage {
        LutStage::Curves(curves) => {
            for curve in curves {
                let _ = curve.eval_inv(curve.eval(0.42));
            }
        }
        LutStage::Matrix(matrix) => {
            let _ = matrix.apply([0.2, 0.5, 0.8]);
        }
        LutStage::Clut(clut) => {
            let mut buf = [0.0; 15];
            let _ = clut.read_vertex(0, &mut buf);
        }
    }
}

fn exercise_transform(transform: DeviceTransform<'_>, input_space: Signature) {
    match transform {
        DeviceTransform::Lut { lut, .. } => {
            for stage in lut.stages(input_space) {
                exercise_stage(&stage);
            }
        }
        DeviceTransform::MatrixTrc(shaper) => {
            let fwd = shaper.eval_forward([0.5, 0.5, 0.5]);
            if let Some(inv) = shaper.inverse_matrix() {
                let _ = shaper.eval_reverse(&inv, fwd);
            }
        }
        DeviceTransform::GrayTrc(gray) => {
            let _ = gray.eval_reverse_y(gray.eval_forward_y(0.5));
        }
    }
}

fn exercise_native_compile(profile: &Profile<'_>, limits: &Limits) {
    let Ok(srgb_bytes) = exprim::cmm::builtin("srgb") else {
        return;
    };
    let Ok(srgb) = Profile::parse(&srgb_bytes, limits) else {
        return;
    };
    for intent in [
        Intent::Perceptual,
        Intent::RelativeColorimetric,
        Intent::Saturation,
        Intent::AbsoluteColorimetric,
    ] {
        let opts = Options {
            intent,
            bpc: true,
            ..Options::default()
        };
        if let Ok(tr) = Native.compile(profile, &srgb, opts) {
            let src = [32768u16; 4];
            let mut dst = [0u16; 3];
            let ch = exprim::cmm::channels(profile.space).unwrap_or(0);
            if let Some(input) = src.get(..ch) {
                let _ = tr.apply(input, &mut dst);
            }
        }
        if let Ok(tr) = Native.compile(&srgb, profile, opts) {
            let src = [32768u16; 3];
            let mut dst = [0u16; 4];
            let ch = exprim::cmm::channels(profile.space).unwrap_or(0);
            if let Some(output) = dst.get_mut(..ch) {
                let _ = tr.apply(&src, output);
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let limits = Limits {
        bytes: 4 << 20,
        tags: 256,
        clut_entries: 65_536,
        named_colors: 4_096,
    };
    if let Ok(lut) = LutTag::parse(data, &limits) {
        for stage in lut.stages(*b"XYZ ") {
            exercise_stage(&stage);
        }
    }
    if let Ok(profile) = Profile::parse(data, &limits) {
        let _ = profile.description();
        let _ = profile.copyright();
        let _ = profile.media_white_point();
        let _ = profile.chromatic_adaptation();
        let _ = profile.colorants();
        let _ = profile.named_colors();
        let _ = profile.matrix_trc();
        let _ = profile.gray_trc();
        for intent in [
            LutIntent::Perceptual,
            LutIntent::RelativeColorimetric,
            LutIntent::Saturation,
            LutIntent::AbsoluteColorimetric,
        ] {
            if let Ok(Some(transform)) = profile.select_a2b(intent) {
                exercise_transform(transform, profile.space);
            }
            if let Ok(Some(transform)) = profile.select_b2a(intent) {
                exercise_transform(transform, profile.pcs);
            }
        }
        exercise_native_compile(&profile, &limits);
    }
});
