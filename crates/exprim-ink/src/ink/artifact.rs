//! Versioned on-disk representation of an ink table (`CPINKTAB` v1 and v2).
//!
//! The artifact is a project-native recipe: a header binding the press
//! profile identity, the node grid, and a SHA-256 over every preceding byte.
//! Version 1 encodes strict fixed-K tables with a 48-byte header. Version 2
//! extends the header to 64 bytes with policy (`FixedK` or `PureKAnchorGcr`)
//! and 4D Laplacian smoothness metadata. It is not an ICC device link.

use sha2::{Digest, Sha256};

use super::{BlackPolicy, InkLimit, InkTable, SmoothnessConfig, axis_value, is_pure_k, total};

const MAGIC: [u8; 8] = *b"CPINKTAB";
const VERSION_V1: u16 = 1;
const VERSION_V2: u16 = 2;
const HEADER_LEN_V1: usize = 48;
const HEADER_LEN_V2: usize = 64;
const DIGEST_LEN: usize = 32;
const NODE_LEN: usize = 8;

const POLICY_TAG_FIXED_K: u8 = 0;
const POLICY_TAG_PURE_K_GCR: u8 = 1;

/// A malformed, unsupported, or misbound ink artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InkArtifactError {
    /// The byte length does not match the header or the encoded grid.
    InvalidLength,
    /// The leading magic is not `CPINKTAB`.
    InvalidMagic,
    /// The version field is not supported.
    UnsupportedVersion,
    /// A reserved header byte is not zero.
    ReservedByte,
    /// The lattice levels are outside the supported range.
    InvalidLevels,
    /// The TAC limit is outside the supported range.
    InvalidLimit,
    /// The v2 black policy header fields are malformed or out of range.
    InvalidPolicy,
    /// The v2 smoothness metadata fields are malformed or out of range.
    InvalidSmoothness,
    /// The embedded press profile hash differs from the expected one.
    PressMismatch,
    /// The trailing SHA-256 does not match the preceding bytes.
    ChecksumMismatch,
    /// A decoded node violates the table's TAC, feasible-identity, pure-K, or policy invariants.
    InvalidNode,
}

impl core::fmt::Display for InkArtifactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidLength => f.write_str("ink artifact has an invalid length"),
            Self::InvalidMagic => f.write_str("ink artifact has a bad magic"),
            Self::UnsupportedVersion => f.write_str("ink artifact version is unsupported"),
            Self::ReservedByte => f.write_str("ink artifact reserved byte is nonzero"),
            Self::InvalidLevels => f.write_str("ink artifact levels outside 2..=17"),
            Self::InvalidLimit => f.write_str("ink artifact ink limit outside 65535..=262140"),
            Self::InvalidPolicy => f.write_str("ink artifact black policy header is invalid"),
            Self::InvalidSmoothness => f.write_str("ink artifact smoothness header is invalid"),
            Self::PressMismatch => f.write_str("ink artifact press profile hash mismatch"),
            Self::ChecksumMismatch => f.write_str("ink artifact checksum mismatch"),
            Self::InvalidNode => f.write_str("ink artifact node violates table invariants"),
        }
    }
}

impl std::error::Error for InkArtifactError {}

impl InkTable {
    /// Serialize this table, binding it to the press profile's SHA-256.
    ///
    /// Emits `CPINKTAB` v1 when the table uses `BlackPolicy::FixedK` with zero
    /// smoothness metadata (byte-identical to v1), and `CPINKTAB` v2 otherwise.
    pub fn to_artifact(&self, press_sha256: [u8; 32]) -> Vec<u8> {
        if self.policy == BlackPolicy::FixedK && self.smoothness.is_default_zero() {
            self.to_artifact_v1(press_sha256)
        } else {
            self.to_artifact_v2(press_sha256)
        }
    }

    /// Serialize this table explicitly in `CPINKTAB` v2 format (64-byte header),
    /// binding it to the press profile's SHA-256.
    pub fn to_artifact_v2(&self, press_sha256: [u8; 32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN_V2 + self.nodes.len() * NODE_LEN + DIGEST_LEN);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION_V2.to_be_bytes());
        out.push(self.levels);
        let (policy_tag, max_k, flags, gcr_strength) = match self.policy {
            BlackPolicy::FixedK => (POLICY_TAG_FIXED_K, 0_u16, 0_u8, 0.0_f32),
            BlackPolicy::PureKAnchorGcr {
                max_k,
                monotonic_k,
                gcr_strength,
            } => (
                POLICY_TAG_PURE_K_GCR,
                max_k,
                u8::from(monotonic_k),
                if gcr_strength == 0.0 {
                    0.0
                } else {
                    gcr_strength
                },
            ),
        };
        let weight = if self.smoothness.weight == 0.0 {
            0.0_f32
        } else {
            self.smoothness.weight
        };
        out.push(policy_tag);
        out.extend_from_slice(&self.limit.total().to_be_bytes());
        out.extend_from_slice(&press_sha256);
        out.extend_from_slice(&max_k.to_be_bytes());
        out.push(flags);
        out.push(self.smoothness.passes);
        out.extend_from_slice(&gcr_strength.to_be_bytes());
        out.extend_from_slice(&weight.to_be_bytes());
        out.extend_from_slice(&[0_u8; 4]);
        for node in &self.nodes {
            for channel in node {
                out.extend_from_slice(&channel.to_be_bytes());
            }
        }
        let digest = Sha256::digest(&out);
        out.extend_from_slice(&digest);
        out
    }

    fn to_artifact_v1(&self, press_sha256: [u8; 32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN_V1 + self.nodes.len() * NODE_LEN + DIGEST_LEN);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION_V1.to_be_bytes());
        out.push(self.levels);
        out.push(0);
        out.extend_from_slice(&self.limit.total().to_be_bytes());
        out.extend_from_slice(&press_sha256);
        for node in &self.nodes {
            for channel in node {
                out.extend_from_slice(&channel.to_be_bytes());
            }
        }
        let digest = Sha256::digest(&out);
        out.extend_from_slice(&digest);
        out
    }

    /// Parse a `CPINKTAB` v1 or v2 artifact, requiring the caller's expected press
    /// profile hash.
    ///
    /// The header, exact length, and checksum are validated before the node
    /// table is allocated.
    pub fn from_artifact(
        bytes: &[u8],
        expected_press_sha256: [u8; 32],
    ) -> Result<Self, InkArtifactError> {
        if bytes.len() < HEADER_LEN_V1 + DIGEST_LEN {
            return Err(InkArtifactError::InvalidLength);
        }
        if bytes[..MAGIC.len()] != MAGIC {
            return Err(InkArtifactError::InvalidMagic);
        }
        let version = u16::from_be_bytes([bytes[8], bytes[9]]);
        match version {
            VERSION_V1 => Self::from_artifact_v1(bytes, expected_press_sha256),
            VERSION_V2 => Self::from_artifact_v2(bytes, expected_press_sha256),
            _ => Err(InkArtifactError::UnsupportedVersion),
        }
    }

    fn from_artifact_v1(
        bytes: &[u8],
        expected_press_sha256: [u8; 32],
    ) -> Result<Self, InkArtifactError> {
        let levels = bytes[10];
        if bytes[11] != 0 {
            return Err(InkArtifactError::ReservedByte);
        }
        if !(2..=17).contains(&levels) {
            return Err(InkArtifactError::InvalidLevels);
        }
        let limit_u32 = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let limit = InkLimit::new(limit_u32).map_err(|_| InkArtifactError::InvalidLimit)?;
        if bytes[16..HEADER_LEN_V1] != expected_press_sha256 {
            return Err(InkArtifactError::PressMismatch);
        }
        let count = usize::from(levels).pow(4);
        let expected_len = HEADER_LEN_V1 + count * NODE_LEN + DIGEST_LEN;
        if bytes.len() != expected_len {
            return Err(InkArtifactError::InvalidLength);
        }
        let (body, digest) = bytes.split_at(expected_len - DIGEST_LEN);
        if Sha256::digest(body).as_slice() != digest {
            return Err(InkArtifactError::ChecksumMismatch);
        }

        let cap = limit.total();
        let mut nodes = Vec::with_capacity(count);
        for index in 0..count {
            let offset = HEADER_LEN_V1 + index * NODE_LEN;
            let node = decode_node(bytes, offset);
            let source = source_for_index(index, levels);
            let source_total = total(source);
            if node[3] != source[3] || total(node) > cap || (source_total <= cap && node != source)
            {
                return Err(InkArtifactError::InvalidNode);
            }
            nodes.push(node);
        }
        Ok(Self {
            levels,
            limit,
            policy: BlackPolicy::FixedK,
            smoothness: SmoothnessConfig::default(),
            nodes,
        })
    }

    fn from_artifact_v2(
        bytes: &[u8],
        expected_press_sha256: [u8; 32],
    ) -> Result<Self, InkArtifactError> {
        if bytes.len() < HEADER_LEN_V2 + DIGEST_LEN {
            return Err(InkArtifactError::InvalidLength);
        }
        let levels = bytes[10];
        if !(2..=17).contains(&levels) {
            return Err(InkArtifactError::InvalidLevels);
        }
        let policy_tag = bytes[11];
        let limit_u32 = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let limit = InkLimit::new(limit_u32).map_err(|_| InkArtifactError::InvalidLimit)?;
        if bytes[16..48] != expected_press_sha256 {
            return Err(InkArtifactError::PressMismatch);
        }

        let max_k = u16::from_be_bytes([bytes[48], bytes[49]]);
        let flags = bytes[50];
        let smoothness_passes = bytes[51];
        let gcr_strength_bytes = [bytes[52], bytes[53], bytes[54], bytes[55]];
        let smoothness_weight_bytes = [bytes[56], bytes[57], bytes[58], bytes[59]];
        if bytes[60..64] != [0_u8; 4] {
            return Err(InkArtifactError::ReservedByte);
        }
        if flags & !1 != 0 {
            return Err(InkArtifactError::InvalidPolicy);
        }

        let policy = match policy_tag {
            POLICY_TAG_FIXED_K => {
                if max_k != 0 || flags != 0 || gcr_strength_bytes != [0_u8; 4] {
                    return Err(InkArtifactError::InvalidPolicy);
                }
                BlackPolicy::FixedK
            }
            POLICY_TAG_PURE_K_GCR => {
                let gcr_strength = f32::from_be_bytes(gcr_strength_bytes);
                if max_k == 0
                    || !gcr_strength.is_finite()
                    || gcr_strength.is_sign_negative()
                    || gcr_strength > 1.0
                {
                    return Err(InkArtifactError::InvalidPolicy);
                }
                BlackPolicy::PureKAnchorGcr {
                    max_k,
                    monotonic_k: (flags & 1) != 0,
                    gcr_strength,
                }
            }
            _ => return Err(InkArtifactError::InvalidPolicy),
        };

        let smoothness_weight = f32::from_be_bytes(smoothness_weight_bytes);
        if smoothness_passes > SmoothnessConfig::MAX_PASSES
            || !smoothness_weight.is_finite()
            || smoothness_weight.is_sign_negative()
        {
            return Err(InkArtifactError::InvalidSmoothness);
        }
        let smoothness = SmoothnessConfig {
            weight: smoothness_weight,
            passes: smoothness_passes,
        };

        let count = usize::from(levels).pow(4);
        let expected_len = HEADER_LEN_V2 + count * NODE_LEN + DIGEST_LEN;
        if bytes.len() != expected_len {
            return Err(InkArtifactError::InvalidLength);
        }
        let (body, digest) = bytes.split_at(expected_len - DIGEST_LEN);
        if Sha256::digest(body).as_slice() != digest {
            return Err(InkArtifactError::ChecksumMismatch);
        }

        let cap = limit.total();
        let mut nodes = Vec::with_capacity(count);
        for index in 0..count {
            let offset = HEADER_LEN_V2 + index * NODE_LEN;
            let node = decode_node(bytes, offset);
            let source = source_for_index(index, levels);
            if total(node) > cap {
                return Err(InkArtifactError::InvalidNode);
            }
            if is_pure_k(source) || total(source) <= cap {
                if node != source {
                    return Err(InkArtifactError::InvalidNode);
                }
            } else {
                let (k_min, k_max) = policy.k_bounds_for_source(source[3]);
                if node[3] < k_min || node[3] > k_max {
                    return Err(InkArtifactError::InvalidNode);
                }
            }
            nodes.push(node);
        }

        Ok(Self {
            levels,
            limit,
            policy,
            smoothness,
            nodes,
        })
    }
}

fn decode_node(bytes: &[u8], offset: usize) -> [u16; 4] {
    [
        u16::from_be_bytes([bytes[offset], bytes[offset + 1]]),
        u16::from_be_bytes([bytes[offset + 2], bytes[offset + 3]]),
        u16::from_be_bytes([bytes[offset + 4], bytes[offset + 5]]),
        u16::from_be_bytes([bytes[offset + 6], bytes[offset + 7]]),
    ]
}

fn source_for_index(index: usize, levels: u8) -> [u16; 4] {
    let span = usize::from(levels);
    let k = index % span;
    let rest = index / span;
    let y = rest % span;
    let rest = rest / span;
    let m = rest % span;
    let c = rest / span;
    [
        axis_value(c, levels),
        axis_value(m, levels),
        axis_value(y, levels),
        axis_value(k, levels),
    ]
}
