use exprim_color::icc::{Error, LabEncoding, Limits, NamedColorTable, Profile, Signature};

fn write_u32(buf: &mut [u8], offset: usize, value: u32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn fixed_name(text: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = text.as_bytes();
    let len = bytes.len().min(31);
    out[..len].copy_from_slice(&bytes[..len]);
    out
}

fn build_ncl2_tag(
    vendor_flags: u32,
    device_coords: u32,
    prefix: &str,
    suffix: &str,
    entries: &[(&str, [u16; 3], &[u16])],
) -> Vec<u8> {
    let mut tag = Vec::new();
    tag.extend_from_slice(b"ncl2");
    tag.extend_from_slice(&[0u8; 4]); // reserved
    tag.extend_from_slice(&vendor_flags.to_be_bytes());
    tag.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    tag.extend_from_slice(&device_coords.to_be_bytes());
    tag.extend_from_slice(&fixed_name(prefix));
    tag.extend_from_slice(&fixed_name(suffix));
    for &(root, pcs, device) in entries {
        tag.extend_from_slice(&fixed_name(root));
        for ch in pcs {
            tag.extend_from_slice(&ch.to_be_bytes());
        }
        for &dev in device {
            tag.extend_from_slice(&dev.to_be_bytes());
        }
    }
    tag
}

fn build_nmcl_profile(version: u8, pcs: Signature, tags: &[(Signature, &[u8])]) -> Vec<u8> {
    let table_end = 132 + tags.len() * 12;
    let mut payload = Vec::new();
    let mut directory = Vec::with_capacity(tags.len());
    for &(sig, data) in tags {
        let offset = payload.len();
        payload.extend_from_slice(data);
        payload.resize(payload.len().next_multiple_of(4), 0);
        directory.push((sig, offset, data.len()));
    }
    let mut bytes = vec![0u8; table_end];
    bytes[8] = version;
    bytes[12..16].copy_from_slice(b"nmcl");
    bytes[16..20].copy_from_slice(b"CMYK");
    bytes[20..24].copy_from_slice(&pcs);
    bytes[36..40].copy_from_slice(b"acsp");
    write_u32(&mut bytes, 0, (table_end + payload.len()) as u32);
    write_u32(&mut bytes, 128, directory.len() as u32);
    for (row, (sig, offset, len)) in bytes[132..]
        .as_chunks_mut::<12>()
        .0
        .iter_mut()
        .zip(directory)
    {
        row[..4].copy_from_slice(&sig);
        write_u32(row, 4, (table_end + offset) as u32);
        write_u32(row, 8, len as u32);
    }
    bytes.extend_from_slice(&payload);
    bytes
}

#[test]
fn decodes_v4_lab_ncl2_with_prefix_suffix_and_device_coords() -> Result<(), Error> {
    for device_coords in [0usize, 4, 15] {
        let dev_a: Vec<u16> = (0..device_coords)
            .map(|i| ((i + 1) * 4000) as u16)
            .collect();
        let dev_b: Vec<u16> = (0..device_coords)
            .map(|i| (65_535 - i * 2000) as u16)
            .collect();

        // v4 Lab16 encoding: L* = 100 * u / 65535, a*/b* = u / 257 - 128.
        // Entry 0: L*=50 (32768), a*=0 (32896 = 0x8080), b*=-50 (78 * 257 = 20046).
        // Entry 1: L*=100 (65535), a*=127 (65535), b*=-128 (0).
        let tag = build_ncl2_tag(
            0x0102_0304,
            device_coords as u32,
            "PANTONE ",
            " C",
            &[
                ("Reflex Blue", [32_768, 32_896, 20_046], &dev_a),
                ("White Ref", [65_535, 65_535, 0], &dev_b),
            ],
        );
        let profile_bytes = build_nmcl_profile(4, *b"Lab ", &[(*b"ncl2", &tag)]);
        let parsed = Profile::parse(&profile_bytes, &Limits::default())?;
        let table = parsed.named_colors()?.ok_or(Error::Directory)?;

        assert_eq!(table.vendor_flags, 0x0102_0304);
        assert_eq!(table.device_coords as usize, device_coords);
        assert_eq!(table.len(), 2);
        assert!(!table.is_empty());
        assert_eq!(table.prefix_str(), "PANTONE ");
        assert_eq!(table.suffix_str(), " C");
        assert_eq!(table.lab_encoding(), Some(LabEncoding::V4FullRange));

        let entries: Vec<_> = table.iter().collect();
        assert_eq!(entries.len(), 2);
        assert_eq!(table.get(2), None);

        assert_eq!(table.full_name(&entries[0]), "PANTONE Reflex Blue C");
        assert_eq!(entries[0].root_name_str(), "Reflex Blue");
        assert_eq!(entries[0].device_slice(), dev_a.as_slice());
        assert_eq!(table.pcs_xyz(&entries[0]), None);
        let lab0 = table.pcs_lab(&entries[0]).ok_or(Error::Payload(*b"ncl2"))?;
        assert!((lab0[0] - 50.0).abs() < 0.01, "L*={}", lab0[0]);
        assert!((lab0[1] - 0.0).abs() < 1e-9, "a*={}", lab0[1]);
        assert!((lab0[2] - (-50.0)).abs() < 1e-9, "b*={}", lab0[2]);

        assert_eq!(table.full_name(&entries[1]), "PANTONE White Ref C");
        assert_eq!(entries[1].device_slice(), dev_b.as_slice());
        let lab1 = table.pcs_lab(&entries[1]).ok_or(Error::Payload(*b"ncl2"))?;
        assert!((lab1[0] - 100.0).abs() < 1e-9);
        assert!((lab1[1] - 127.0).abs() < 1e-9);
        assert!((lab1[2] - (-128.0)).abs() < 1e-9);
    }
    Ok(())
}

#[test]
fn decodes_v2_lab_ncl2_with_legacy_ff00_scaling() -> Result<(), Error> {
    // ICC v2 Lab16 encoding: L* = 100 * u / 65280, a*/b* = u / 256 - 128.
    // L*=100 -> 0xFF00 (65280); a*=0 -> 0x8000 (32768); b*=-64 -> 64 * 256 = 16384.
    let tag = build_ncl2_tag(0, 0, "", "", &[("V2 Cyan", [0xFF00, 0x8000, 16_384], &[])]);
    let profile_bytes = build_nmcl_profile(2, *b"Lab ", &[(*b"ncl2", &tag)]);
    let parsed = Profile::parse(&profile_bytes, &Limits::default())?;
    let table = parsed.named_colors()?.ok_or(Error::Directory)?;

    assert_eq!(table.lab_encoding(), Some(LabEncoding::V2Lut16));
    let entry = table.get(0).ok_or(Error::Directory)?;
    assert_eq!(table.full_name(&entry), "V2 Cyan");
    let lab = table.pcs_lab(&entry).ok_or(Error::Payload(*b"ncl2"))?;
    assert!((lab[0] - 100.0).abs() < 1e-9, "v2 L*={}", lab[0]);
    assert!((lab[1] - 0.0).abs() < 1e-9, "v2 a*={}", lab[1]);
    assert!((lab[2] - (-64.0)).abs() < 1e-9, "v2 b*={}", lab[2]);
    Ok(())
}

#[test]
fn decodes_v4_xyz_ncl2_with_u1fixed15_scaling() -> Result<(), Error> {
    // u1Fixed15: D50 white approx [0.9642, 1.0, 0.8249] * 32768 = [31595, 32768, 27030].
    let tag = build_ncl2_tag(
        0,
        4,
        "Spot ",
        "",
        &[("Paper White", [31_595, 32_768, 27_030], &[0, 0, 0, 0])],
    );
    let profile_bytes = build_nmcl_profile(4, *b"XYZ ", &[(*b"ncl2", &tag)]);
    let parsed = Profile::parse(&profile_bytes, &Limits::default())?;
    let table = parsed.named_colors()?.ok_or(Error::Directory)?;

    assert_eq!(table.lab_encoding(), None);
    let entry = table.get(0).ok_or(Error::Directory)?;
    assert_eq!(table.full_name(&entry), "Spot Paper White");
    assert_eq!(table.pcs_lab(&entry), None);
    let xyz = table.pcs_xyz(&entry).ok_or(Error::Payload(*b"ncl2"))?;
    assert!((xyz[0] - 31_595.0 / 32_768.0).abs() < 1e-12);
    assert!((xyz[1] - 1.0).abs() < 1e-12);
    assert!((xyz[2] - 27_030.0 / 32_768.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn empty_ncl2_table_and_missing_tag_succeed() -> Result<(), Error> {
    let empty_tag = build_ncl2_tag(0, 0, "PRE ", " SUF", &[]);
    let with_empty = build_nmcl_profile(4, *b"Lab ", &[(*b"ncl2", &empty_tag)]);
    let parsed = Profile::parse(&with_empty, &Limits::default())?;
    let table = parsed.named_colors()?.ok_or(Error::Directory)?;
    assert!(table.is_empty());
    assert_eq!(table.len(), 0);
    assert_eq!(table.get(0), None);
    assert_eq!(table.iter().count(), 0);

    let without_ncl2 =
        build_nmcl_profile(4, *b"Lab ", &[(*b"desc", b"desc\0\0\0\0\0\0\0\x03Hi\0")]);
    let parsed_no_tag = Profile::parse(&without_ncl2, &Limits::default())?;
    assert_eq!(parsed_no_tag.named_colors()?, None);
    Ok(())
}

#[test]
fn rejects_invalid_device_coords_limits_truncation_and_overflow() {
    // 1. device_coords = 16 -> Error::Payload(*b"ncl2")
    let mut bad_coords = build_ncl2_tag(0, 0, "", "", &[]);
    write_u32(&mut bad_coords, 16, 16);
    let data = build_nmcl_profile(4, *b"Lab ", &[(*b"ncl2", &bad_coords)]);
    assert_eq!(
        Profile::parse(&data, &Limits::default()).err(),
        Some(Error::Payload(*b"ncl2"))
    );

    // 2. count > limits.named_colors -> Error::Limit
    let two_entries = build_ncl2_tag(
        0,
        0,
        "",
        "",
        &[("One", [0, 0, 0], &[]), ("Two", [1, 2, 3], &[])],
    );
    let data = build_nmcl_profile(4, *b"Lab ", &[(*b"ncl2", &two_entries)]);
    let tight = Limits {
        named_colors: 1,
        ..Limits::default()
    };
    assert_eq!(Profile::parse(&data, &tight).err(), Some(Error::Limit));

    // 3. Truncated header (< 84 bytes) -> Error::Truncated
    let short_header = &two_entries[..83];
    let data = build_nmcl_profile(4, *b"Lab ", &[(*b"ncl2", short_header)]);
    assert_eq!(
        Profile::parse(&data, &Limits::default()).err(),
        Some(Error::Truncated)
    );

    // 4. Truncated entry buffer -> Error::Truncated
    let short_entries = &two_entries[..two_entries.len() - 1];
    let data = build_nmcl_profile(4, *b"Lab ", &[(*b"ncl2", short_entries)]);
    assert_eq!(
        Profile::parse(&data, &Limits::default()).err(),
        Some(Error::Truncated)
    );

    // 5. count * stride overflow / astronomical count -> Error::Limit or Error::Truncated
    let mut huge_count = build_ncl2_tag(0, 15, "", "", &[]);
    write_u32(&mut huge_count, 12, u32::MAX);
    let max_limits = Limits {
        named_colors: usize::MAX,
        ..Limits::default()
    };
    let err = NamedColorTable::parse(&huge_count, *b"Lab ", 4, &max_limits).err();
    assert!(
        matches!(err, Some(Error::Limit | Error::Truncated)),
        "expected Limit or Truncated for u32::MAX count, got {err:?}"
    );
    // Under default limits, u32::MAX must fail with Error::Limit.
    assert_eq!(
        NamedColorTable::parse(&huge_count, *b"Lab ", 4, &Limits::default()).err(),
        Some(Error::Limit)
    );

    // 6. Wrong type signature inside an ncl2 directory entry -> Error::Payload(*b"ncl2")
    let mut wrong_type = build_ncl2_tag(0, 0, "", "", &[]);
    wrong_type[..4].copy_from_slice(b"xxxx");
    let data = build_nmcl_profile(4, *b"Lab ", &[(*b"ncl2", &wrong_type)]);
    // Profile::parse ignores unknown type signatures during validate(),
    // then named_colors() strictly requires type *b"ncl2".
    if let Ok(parsed) = Profile::parse(&data, &Limits::default()) {
        assert_eq!(parsed.named_colors().err(), Some(Error::Payload(*b"ncl2")));
    }
}

fn exercise_named_color_table(table: &NamedColorTable<'_>) {
    let _ = table.prefix_str();
    let _ = table.suffix_str();
    for entry in table.iter() {
        let _ = table.full_name(&entry);
        let _ = table.pcs_lab(&entry);
        let _ = table.pcs_xyz(&entry);
        assert!(entry.device_slice().len() <= 15);
    }
}

#[test]
fn deterministic_truncations_and_single_bit_mutations_do_not_panic() {
    let tag = build_ncl2_tag(
        0xDEAD_BEEF,
        4,
        "PANTONE ",
        " C",
        &[
            (
                "Reflex Blue",
                [14_000, 39_000, 16_000],
                &[65_535, 47_185, 0, 3_932],
            ),
            ("485", [32_000, 50_000, 44_000], &[0, 62_258, 65_535, 0]),
        ],
    );
    let data = build_nmcl_profile(4, *b"Lab ", &[(*b"ncl2", &tag)]);
    let limits = Limits::default();

    for end in 0..data.len() {
        assert!(Profile::parse(&data[..end], &limits).is_err());
    }

    for index in 0..data.len() {
        for bit in 0..8 {
            let mut mutated = data.clone();
            mutated[index] ^= 1 << bit;
            if let Ok(parsed) = Profile::parse(&mutated, &limits)
                && let Ok(Some(table)) = parsed.named_colors()
            {
                exercise_named_color_table(&table);
            }
        }
    }
}
