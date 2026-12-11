use exprim_color::cie::{IccD50, Lab};
use exprim_ink::ink::{
    BlackPolicy, InkArtifactError, InkBuildOptions, InkError, InkLimit, InkTable, SmoothnessConfig,
};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
fn fixed_k_artifact_reloads_identically_and_binds_the_press() -> Result<()> {
    let cap = 157_284;
    let profile = [0x91; 32];
    let table = InkTable::build(InkLimit::new(cap)?, 3, |_| {
        Lab::new(50.0, 0.0, 0.0).map_err(|_| InkError::Readback)
    })?;
    let artifact = table.to_artifact(profile);
    assert_eq!(artifact.len(), 48 + 3usize.pow(4) * 8 + 32);
    assert_eq!(&artifact[..16], b"CPINKTAB\0\x01\x03\0\0\x02\x66\x64");
    assert_eq!(&artifact[16..48], &profile);
    assert_eq!(&artifact[48..56], &[0; 8]);
    assert_eq!(artifact, table.to_artifact(profile));
    let loaded = InkTable::from_artifact(&artifact, profile)?;
    for k in 0..=u16::MAX {
        let source = [u16::MAX, u16::MAX, 26_214, k];
        let output = loaded.evaluate(source);
        assert_eq!(output, table.evaluate(source));
        assert_eq!(output[3], k);
        assert!(output.into_iter().map(u32::from).sum::<u32>() <= cap);
    }
    assert_eq!(
        loaded.evaluate([26_214, 65_535, 65_535, 0]),
        [26_214, 65_535, 65_535, 0]
    );
    assert!(InkTable::from_artifact(&artifact, [0x92; 32]).is_err());
    assert!(InkTable::from_artifact(&artifact[..artifact.len() - 1], profile).is_err());
    for index in [0, 9, 10, 11, 47, 49, artifact.len() - 1] {
        let mut changed = artifact.clone();
        changed[index] ^= 1;
        assert!(
            InkTable::from_artifact(&changed, profile).is_err(),
            "byte {index}"
        );
    }

    // Reauthenticate corrupt payloads so the structural checks are exercised.
    // Grid node 0 is feasible paper and must remain four zero samples.
    let checksum_offset = artifact.len() - 32;
    for (index, bytes) in [
        (48, &[0, 1][..]),
        (54, &[0, 1][..]),
        (48 + 80 * 8, &[255, 255, 255, 255][..]),
    ] {
        let mut changed = artifact.clone();
        changed[index..index + bytes.len()].copy_from_slice(bytes);
        let digest = Sha256::digest(&changed[..checksum_offset]);
        changed[checksum_offset..].copy_from_slice(&digest);
        assert!(
            InkTable::from_artifact(&changed, profile).is_err(),
            "node byte {index}"
        );
    }
    Ok(())
}

fn resign(bytes: &mut [u8]) {
    let checksum_offset = bytes.len() - 32;
    let digest = Sha256::digest(&bytes[..checksum_offset]);
    bytes[checksum_offset..].copy_from_slice(&digest);
}

fn dark_k_readback(cmyk: [u16; 4]) -> std::result::Result<Lab<IccD50>, InkError> {
    let c = f64::from(cmyk[0]) / 65535.0;
    let m = f64::from(cmyk[1]) / 65535.0;
    let y = f64::from(cmyk[2]) / 65535.0;
    let k = f64::from(cmyk[3]) / 65535.0;
    let darkness = (0.25 * c + 0.25 * m + 0.25 * y + 0.85 * k).min(1.0);
    Lab::new(100.0 - 90.0 * darkness, 30.0 * (m - c), 30.0 * (y - c))
        .map_err(|_| InkError::Readback)
}

#[test]
fn v2_pure_k_gcr_artifact_round_trips_and_rejects_tampering() -> Result<()> {
    let cap = 157_284;
    let profile = [0x42; 32];
    let policy = BlackPolicy::PureKAnchorGcr {
        max_k: 62_258,
        monotonic_k: true,
        gcr_strength: 0.25,
    };
    let smoothness = SmoothnessConfig::new(2.0, 2)?;
    let table = InkTable::build_with_options(
        InkLimit::new(cap)?,
        3,
        InkBuildOptions { policy, smoothness },
        dark_k_readback,
    )?;

    let artifact = table.to_artifact(profile);
    assert_eq!(artifact.len(), 64 + 3usize.pow(4) * 8 + 32);
    assert_eq!(&artifact[..12], b"CPINKTAB\0\x02\x03\x01");
    assert_eq!(&artifact[16..48], &profile);
    assert_eq!(&artifact[60..64], &[0; 4]);
    assert_eq!(artifact, table.to_artifact(profile));
    assert_eq!(artifact, table.to_artifact_v2(profile));

    let loaded = InkTable::from_artifact(&artifact, profile)?;
    assert_eq!(loaded.policy(), policy);
    assert_eq!(loaded.smoothness(), smoothness);
    assert_eq!(loaded.levels(), 3);
    assert_eq!(loaded.limit(), InkLimit::new(cap)?);
    assert_eq!(loaded.nodes(), table.nodes());

    // Pure-K anchor and violating samples match identically after reload.
    for k in [0_u16, 1, 16_384, 32_768, 62_258, 65_535] {
        assert_eq!(loaded.evaluate([0, 0, 0, k]), [0, 0, 0, k]);
    }
    for sample in [
        [65_535, 65_535, 65_535, 0],
        [50_000, 60_000, 55_000, 10_000],
        [26_214, 65_535, 65_535, 0],
    ] {
        assert_eq!(loaded.evaluate(sample), table.evaluate(sample));
    }

    // Wrong press hash and truncated length fail.
    assert_eq!(
        InkTable::from_artifact(&artifact, [0x43; 32]).err(),
        Some(InkArtifactError::PressMismatch)
    );
    assert_eq!(
        InkTable::from_artifact(&artifact[..artifact.len() - 1], profile).err(),
        Some(InkArtifactError::InvalidLength)
    );

    // Single-bit mutations fail checksum or header validation.
    for index in [0, 9, 10, 11, 48, 50, 51, 52, 56, 60, 65, artifact.len() - 1] {
        let mut changed = artifact.clone();
        changed[index] ^= 1;
        assert!(
            InkTable::from_artifact(&changed, profile).is_err(),
            "bit flip at byte {index}"
        );
    }

    // Re-signed malformed v2 header fields must be rejected with exact typed errors.
    let neg_zero = (-0.0_f32).to_be_bytes();
    let over_one = 1.5_f32.to_be_bytes();
    let nan_bytes = f32::NAN.to_be_bytes();
    let neg_one = (-1.0_f32).to_be_bytes();
    let inf_bytes = f32::INFINITY.to_be_bytes();
    let header_cases: Vec<(usize, &[u8], InkArtifactError)> = vec![
        (11, &[2], InkArtifactError::InvalidPolicy),
        (48, &[0, 0], InkArtifactError::InvalidPolicy), // max_k == 0 for PureKAnchorGcr
        (50, &[2], InkArtifactError::InvalidPolicy),    // reserved flag bit set
        (52, &neg_zero, InkArtifactError::InvalidPolicy),
        (52, &over_one, InkArtifactError::InvalidPolicy),
        (52, &nan_bytes, InkArtifactError::InvalidPolicy),
        (51, &[9], InkArtifactError::InvalidSmoothness),
        (56, &neg_one, InkArtifactError::InvalidSmoothness),
        (56, &inf_bytes, InkArtifactError::InvalidSmoothness),
        (63, &[1], InkArtifactError::ReservedByte),
    ];
    for (offset, patch, expected) in header_cases {
        let mut changed = artifact.clone();
        changed[offset..offset + patch.len()].copy_from_slice(patch);
        resign(&mut changed);
        assert_eq!(
            InkTable::from_artifact(&changed, profile).err(),
            Some(expected),
            "header tamper at offset {offset}"
        );
    }

    // Re-signed invalid v2 nodes must fail InvalidNode.
    // Pure-K node at (0, 0, 0, 2) -> index 2 -> byte offset 64 + 2*8 = 80.
    // Violating node at (2, 2, 2, 1) -> index ((2*3+2)*3+2)*3 + 1 = 79 -> byte offset 64 + 79*8.
    let pure_k_offset = 64 + 2 * 8;
    let violating_k1_offset = 64 + 79 * 8;
    let node_cases: Vec<(usize, [u16; 4])> = vec![
        (pure_k_offset, [1, 0, 0, 65_535]), // contaminated pure-K anchor
        (64, [1, 0, 0, 0]),                 // mutated feasible paper node
        (violating_k1_offset, [65_535; 4]), // exceeds TAC cap
        (violating_k1_offset, [0, 0, 0, 10_000]), // violates monotonic_k (source K = 32767)
        (violating_k1_offset, [0, 0, 0, 65_000]), // violates max_k = 62_258
    ];
    for (offset, bad_node) in node_cases {
        let mut changed = artifact.clone();
        for (ch, val) in bad_node.into_iter().enumerate() {
            changed[offset + ch * 2..offset + ch * 2 + 2].copy_from_slice(&val.to_be_bytes());
        }
        resign(&mut changed);
        assert_eq!(
            InkTable::from_artifact(&changed, profile).err(),
            Some(InkArtifactError::InvalidNode),
            "node tamper at offset {offset} with {bad_node:?}"
        );
    }

    Ok(())
}

#[test]
fn explicit_v2_fixed_k_artifact_round_trips_and_enforces_fixed_k() -> Result<()> {
    let cap = 157_284;
    let profile = [0x11; 32];
    let table = InkTable::build(InkLimit::new(cap)?, 3, dark_k_readback)?;
    // Default to_artifact stays v1 for unregularized FixedK.
    assert_eq!(
        u16::from_be_bytes([table.to_artifact(profile)[8], table.to_artifact(profile)[9]]),
        1
    );
    let v2 = table.to_artifact_v2(profile);
    assert_eq!(&v2[..12], b"CPINKTAB\0\x02\x03\x00");
    let loaded = InkTable::from_artifact(&v2, profile)?;
    assert_eq!(loaded.policy(), BlackPolicy::FixedK);
    assert_eq!(loaded.smoothness(), SmoothnessConfig::default());
    assert_eq!(loaded.nodes(), table.nodes());

    // Nonzero max_k under policy_tag=0 (FixedK) must fail InvalidPolicy.
    let mut bad_hdr = v2.clone();
    bad_hdr[49] = 1;
    resign(&mut bad_hdr);
    assert_eq!(
        InkTable::from_artifact(&bad_hdr, profile).err(),
        Some(InkArtifactError::InvalidPolicy)
    );

    // Changing K on a violating FixedK node must fail InvalidNode.
    let violating_offset = 64 + 78 * 8; // (2, 2, 2, 0), source K = 0
    let mut bad_node = v2;
    bad_node[violating_offset + 6..violating_offset + 8].copy_from_slice(&1_u16.to_be_bytes());
    resign(&mut bad_node);
    assert_eq!(
        InkTable::from_artifact(&bad_node, profile).err(),
        Some(InkArtifactError::InvalidNode)
    );
    Ok(())
}
