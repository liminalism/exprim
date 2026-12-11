use super::{Error, backend, chad};
use crate::cie::{self, IccD50, WhitePoint};
use crate::icc::Signature;

const D65_X: f64 = 0.3127;
const D65_Y: f64 = 0.3290;

/// Build deterministic, self-contained ICC v4.3 bytes for `"srgb"`, `"p3"`, or `"lab"`.
pub fn builtin(name: &str) -> Result<Vec<u8>, Error> {
    match name {
        "srgb" => build_rgb_profile(
            "sRGB",
            (0.64, 0.33),
            (0.30, 0.60),
            (0.15, 0.06),
            (D65_X, D65_Y),
        ),
        "p3" => build_rgb_profile(
            "Display P3",
            (0.680, 0.320),
            (0.265, 0.690),
            (0.150, 0.060),
            (D65_X, D65_Y),
        ),
        "lab" => Ok(build_lab_profile()),
        _ => Err(Error::Unsupported(name.into())),
    }
}

fn xy_to_xyz(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn build_rgb_profile(
    description: &str,
    red_xy: (f64, f64),
    green_xy: (f64, f64),
    blue_xy: (f64, f64),
    white_xy: (f64, f64),
) -> Result<Vec<u8>, Error> {
    let white = xy_to_xyz(white_xy.0, white_xy.1);
    let r = xy_to_xyz(red_xy.0, red_xy.1);
    let g = xy_to_xyz(green_xy.0, green_xy.1);
    let b = xy_to_xyz(blue_xy.0, blue_xy.1);

    let primaries = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let inv_primaries = chad::invert_mat3(&primaries)
        .ok_or_else(|| Error::Backend("singular built-in RGB primary matrix".into()))?;
    let scale = chad::mul_mat3_vec3(&inv_primaries, white);

    let m_unadapted = [
        [r[0] * scale[0], g[0] * scale[1], b[0] * scale[2]],
        [r[1] * scale[0], g[1] * scale[1], b[1] * scale[2]],
        [r[2] * scale[0], g[2] * scale[1], b[2] * scale[2]],
    ];

    let m_chad = cie::bradford_matrix(white, IccD50::XYZ).map_err(backend)?;
    let m_d50 = chad::mul_mat3(&m_chad, &m_unadapted);

    let r_xyz = [m_d50[0][0], m_d50[1][0], m_d50[2][0]];
    let g_xyz = [m_d50[0][1], m_d50[1][1], m_d50[2][1]];
    let b_xyz = [m_d50[0][2], m_d50[1][2], m_d50[2][2]];

    let desc_tag = encode_mluc(description);
    let cprt_tag = encode_mluc("Public Domain");
    let wtpt_tag = encode_xyz(IccD50::XYZ);
    let chad_tag = encode_sf32_mat3(m_chad);
    let r_tag = encode_xyz(r_xyz);
    let g_tag = encode_xyz(g_xyz);
    let b_tag = encode_xyz(b_xyz);
    // IEC 61966-2-1 sRGB parametric TRC (Type 3).
    let trc_tag = encode_para_type3(2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045);

    let mut builder = ProfileBuilder::new(*b"mntr", *b"RGB ", *b"XYZ ");
    builder.add_tag(*b"desc", desc_tag);
    builder.add_tag(*b"cprt", cprt_tag);
    builder.add_tag(*b"wtpt", wtpt_tag);
    builder.add_tag(*b"chad", chad_tag);
    builder.add_tag(*b"rXYZ", r_tag);
    builder.add_tag(*b"gXYZ", g_tag);
    builder.add_tag(*b"bXYZ", b_tag);
    let trc_id = builder.add_tag(*b"rTRC", trc_tag);
    builder.add_alias(*b"gTRC", trc_id);
    builder.add_alias(*b"bTRC", trc_id);
    Ok(builder.finish())
}

fn build_lab_profile() -> Vec<u8> {
    let desc_tag = encode_mluc("CIE Lab");
    let cprt_tag = encode_mluc("Public Domain");
    let wtpt_tag = encode_xyz(IccD50::XYZ);
    let a2b0_tag = encode_identity_mab_or_mba(*b"mAB ");
    let b2a0_tag = encode_identity_mab_or_mba(*b"mBA ");

    let mut builder = ProfileBuilder::new(*b"spac", *b"Lab ", *b"Lab ");
    builder.add_tag(*b"desc", desc_tag);
    builder.add_tag(*b"cprt", cprt_tag);
    builder.add_tag(*b"wtpt", wtpt_tag);
    builder.add_tag(*b"A2B0", a2b0_tag);
    builder.add_tag(*b"B2A0", b2a0_tag);
    builder.finish()
}

fn encode_s15_fixed_16(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn encode_xyz(xyz: [f64; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(b"XYZ ");
    out.extend_from_slice(&[0u8; 4]);
    for c in xyz {
        out.extend_from_slice(&encode_s15_fixed_16(c));
    }
    out
}

fn encode_sf32_mat3(m: [[f64; 3]; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(b"sf32");
    out.extend_from_slice(&[0u8; 4]);
    for row in m {
        for v in row {
            out.extend_from_slice(&encode_s15_fixed_16(v));
        }
    }
    out
}

fn encode_para_type3(g: f64, a: f64, b: f64, c: f64, d: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(b"para");
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&3u16.to_be_bytes());
    out.extend_from_slice(&[0u8; 2]);
    for v in [g, a, b, c, d] {
        out.extend_from_slice(&encode_s15_fixed_16(v));
    }
    out
}

fn encode_mluc(text: &str) -> Vec<u8> {
    let mut utf16 = Vec::with_capacity(text.len() * 2);
    for unit in text.encode_utf16() {
        utf16.extend_from_slice(&unit.to_be_bytes());
    }
    let mut out = Vec::with_capacity(28 + utf16.len());
    out.extend_from_slice(b"mluc");
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&1u32.to_be_bytes()); // record count
    out.extend_from_slice(&12u32.to_be_bytes()); // record size
    out.extend_from_slice(b"enUS");
    out.extend_from_slice(&(utf16.len() as u32).to_be_bytes());
    out.extend_from_slice(&28u32.to_be_bytes());
    out.extend_from_slice(&utf16);
    out
}

fn encode_identity_mab_or_mba(sig: Signature) -> Vec<u8> {
    let mut out = Vec::with_capacity(68);
    out.extend_from_slice(&sig);
    out.extend_from_slice(&[0u8; 4]); // reserved
    out.push(3); // input channels
    out.push(3); // output channels
    out.extend_from_slice(&[0u8; 2]); // reserved
    out.extend_from_slice(&32u32.to_be_bytes()); // B-curves offset
    out.extend_from_slice(&0u32.to_be_bytes()); // matrix offset
    out.extend_from_slice(&0u32.to_be_bytes()); // M-curves offset
    out.extend_from_slice(&0u32.to_be_bytes()); // CLUT offset
    out.extend_from_slice(&0u32.to_be_bytes()); // A-curves offset
    // Three 12-byte identity `curv` tags (each already 4-byte aligned).
    for _ in 0..3 {
        out.extend_from_slice(b"curv");
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&0u32.to_be_bytes());
    }
    out
}

struct ProfileBuilder {
    class: Signature,
    space: Signature,
    pcs: Signature,
    payloads: Vec<Vec<u8>>,
    entries: Vec<(Signature, usize)>,
}

impl ProfileBuilder {
    fn new(class: Signature, space: Signature, pcs: Signature) -> Self {
        Self {
            class,
            space,
            pcs,
            payloads: Vec::new(),
            entries: Vec::new(),
        }
    }

    fn add_tag(&mut self, sig: Signature, payload: Vec<u8>) -> usize {
        let id = self.payloads.len();
        self.payloads.push(payload);
        self.entries.push((sig, id));
        id
    }

    fn add_alias(&mut self, sig: Signature, payload_id: usize) {
        self.entries.push((sig, payload_id));
    }

    fn finish(self) -> Vec<u8> {
        let tag_count = self.entries.len();
        let data_start = 128 + 4 + tag_count * 12;

        let mut offsets = Vec::with_capacity(self.payloads.len());
        let mut cursor = data_start;
        for payload in &self.payloads {
            offsets.push((cursor, payload.len()));
            cursor += payload.len().next_multiple_of(4);
        }
        let total_size = cursor;

        let mut out = vec![0u8; total_size];
        // Header (128 bytes)
        out[0..4].copy_from_slice(&(total_size as u32).to_be_bytes());
        // Version 4.3.0.0
        out[8..12].copy_from_slice(&[4, 0x30, 0, 0]);
        out[12..16].copy_from_slice(&self.class);
        out[16..20].copy_from_slice(&self.space);
        out[20..24].copy_from_slice(&self.pcs);
        // Fixed deterministic creation timestamp: 2000-01-01 00:00:00
        out[24..26].copy_from_slice(&2000u16.to_be_bytes());
        out[26..28].copy_from_slice(&1u16.to_be_bytes());
        out[28..30].copy_from_slice(&1u16.to_be_bytes());
        out[36..40].copy_from_slice(b"acsp");
        // PCS illuminant = ICC D50
        out[68..72].copy_from_slice(&encode_s15_fixed_16(IccD50::XYZ[0]));
        out[72..76].copy_from_slice(&encode_s15_fixed_16(IccD50::XYZ[1]));
        out[76..80].copy_from_slice(&encode_s15_fixed_16(IccD50::XYZ[2]));

        // Tag directory
        out[128..132].copy_from_slice(&(tag_count as u32).to_be_bytes());
        for (i, &(sig, payload_id)) in self.entries.iter().enumerate() {
            let row = 132 + i * 12;
            let (off, len) = offsets[payload_id];
            out[row..row + 4].copy_from_slice(&sig);
            out[row + 4..row + 8].copy_from_slice(&(off as u32).to_be_bytes());
            out[row + 8..row + 12].copy_from_slice(&(len as u32).to_be_bytes());
        }

        // Tag payloads
        for (payload, &(off, len)) in self.payloads.iter().zip(&offsets) {
            out[off..off + len].copy_from_slice(payload);
        }

        out
    }
}
