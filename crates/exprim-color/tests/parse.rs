use exprim_color::icc::{Error, Limits, Profile, Signature};

fn write_word(buf: &mut [u8], offset: usize, n: usize) {
    buf[offset..offset + 4].copy_from_slice(&(n as u32).to_be_bytes());
}

fn profile(tags: &[(Signature, usize, usize)], payload: &[u8]) -> Vec<u8> {
    let table_end = 132 + tags.len() * 12;
    let mut bytes = vec![0; table_end];
    bytes[8] = 4;
    bytes[12..24].copy_from_slice(b"mntrRGB XYZ ");
    bytes[36..40].copy_from_slice(b"acsp");
    write_word(&mut bytes, 0, table_end + payload.len());
    write_word(&mut bytes, 128, tags.len());
    for (row, (sig, offset, len)) in bytes[132..].as_chunks_mut::<12>().0.iter_mut().zip(tags) {
        row[..4].copy_from_slice(sig);
        write_word(row, 4, table_end + offset);
        write_word(row, 8, *len);
    }
    bytes.extend_from_slice(payload);
    bytes
}

#[test]
fn exact_tag_alias_is_allowed_and_partial_overlap_is_rejected() -> Result<(), Error> {
    let tags = [(*b"rTRC", 0, 12), (*b"gTRC", 0, 12)];
    let data = profile(&tags, b"curv\0\0\0\0\0\0\0\0");
    let parsed = Profile::parse(&data, &Limits::default())?;
    assert_eq!(parsed.tags().count(), 2);
    assert!(std::ptr::eq(
        parsed.tag(*b"rTRC").ok_or(Error::Directory)?,
        parsed.tag(*b"gTRC").ok_or(Error::Directory)?,
    ));

    for conflicting in [(*b"gTRC", 0, 8), (*b"gTRC", 4, 8)] {
        let data = profile(&[tags[0], conflicting], b"curv\0\0\0\0\0\0\0\0");
        assert_eq!(
            Profile::parse(&data, &Limits::default()).err(),
            Some(Error::Overlap)
        );
    }
    Ok(())
}

fn mab() -> Vec<u8> {
    let mut tag = vec![0; 112];
    tag[..4].copy_from_slice(b"mAB ");
    tag[8..10].copy_from_slice(&[3, 3]);
    // B and A share three identity curves, with the CLUT stored after them.
    write_word(&mut tag, 12, 32);
    write_word(&mut tag, 24, 68);
    write_word(&mut tag, 28, 32);
    for offset in [32, 44, 56] {
        tag[offset..offset + 4].copy_from_slice(b"curv");
    }
    tag[68..71].copy_from_slice(&[2, 2, 2]);
    tag[84] = 1;
    tag
}

#[test]
fn lut_elements_are_bounded_and_only_equal_curve_sets_alias() -> Result<(), Error> {
    let mut tag = mab();
    let data = profile(&[(*b"A2B0", 0, tag.len())], &tag);
    Profile::parse(&data, &Limits::default())?;
    let limits = Limits {
        clut_entries: 23,
        ..Limits::default()
    };
    assert_eq!(Profile::parse(&data, &limits).err(), Some(Error::Limit));

    write_word(&mut tag, 24, 32);
    let data = profile(&[(*b"A2B0", 0, tag.len())], &tag);
    assert_eq!(
        Profile::parse(&data, &Limits::default()).err(),
        Some(Error::Payload(*b"mAB "))
    );
    Ok(())
}

#[test]
fn metadata_is_typed() -> Result<(), Error> {
    let mut tags = Vec::new();
    let mut bytes = Vec::new();
    let mut add = |sig, data: &[u8]| {
        tags.push((sig, bytes.len(), data.len()));
        bytes.extend_from_slice(data);
        bytes.resize(bytes.len().next_multiple_of(4), 0);
    };
    add(*b"wtpt", b"XYZ \0\0\0\0\0\x01\0\0\0\x01\x80\0\0\0\x80\0");
    add(*b"desc", b"desc\0\0\0\0\0\0\0\x05Test\0");
    add(
        *b"cprt",
        b"mluc\0\0\0\0\0\0\0\x01\0\0\0\x0cenUS\0\0\0\x04\0\0\0\x1c\0H\0i",
    );
    let mut colorant = [0; 50];
    colorant[..4].copy_from_slice(b"clrt");
    write_word(&mut colorant, 8, 1);
    colorant[12] = b'K';
    colorant[44..50].copy_from_slice(&[0, 1, 0, 2, 0, 3]);
    add(*b"clrt", &colorant);
    let data = profile(&tags, &bytes);
    let parsed = Profile::parse(&data, &Limits::default())?;
    assert_eq!(parsed.media_white_point()?, Some([1., 1.5, 0.5]));
    assert_eq!(parsed.description()?.as_deref(), Some("Test"));
    assert_eq!(parsed.copyright()?.as_deref(), Some("Hi"));
    let colorants = parsed.colorants()?.ok_or(Error::Directory)?;
    assert_eq!(colorants[0].name[0], b'K');
    assert_eq!(colorants[0].pcs, [1, 2, 3]);
    Ok(())
}

fn exercise_parsed_profile(parsed: &Profile<'_>) {
    let _ = parsed.description();
    let _ = parsed.copyright();
    let _ = parsed.media_white_point();
    let _ = parsed.chromatic_adaptation();
    let _ = parsed.colorants();
    for (_, tag) in parsed.tags() {
        assert!(tag.len() >= 8);
    }
}

#[test]
fn deterministic_byte_mutations_do_not_panic() {
    let tag = mab();
    let data = profile(&[(*b"A2B0", 0, tag.len())], &tag);
    let limits = Limits::default();
    for end in 0..data.len() {
        assert!(Profile::parse(&data[..end], &limits).is_err());
    }
    for index in 0..data.len() {
        for bit in 0..8 {
            let mut mutated = data.clone();
            mutated[index] ^= 1 << bit;
            if let Ok(parsed) = Profile::parse(&mutated, &limits) {
                exercise_parsed_profile(&parsed);
            }
        }
    }
}

#[test]
fn empty_mluc_returns_none() -> Result<(), Error> {
    let empty_mluc = b"mluc\0\0\0\0\0\0\0\0\0\0\0\x0c";
    let data = profile(
        &[
            (*b"desc", 0, empty_mluc.len()),
            (*b"cprt", 0, empty_mluc.len()),
        ],
        empty_mluc,
    );
    let parsed = Profile::parse(&data, &Limits::default())?;
    assert_eq!(parsed.description()?, None);
    assert_eq!(parsed.copyright()?, None);
    Ok(())
}

#[test]
fn xyz_tag_enforces_single_triplet_length() -> Result<(), Error> {
    // Two XYZ triplets (8 + 24 = 32 bytes): valid for generic XYZ array tags,
    // rejected by single-triplet xyz_tag / media_white_point accessors.
    let mut multi_xyz = [0u8; 32];
    multi_xyz[..4].copy_from_slice(b"XYZ ");
    let data = profile(
        &[
            (*b"wtpt", 0, multi_xyz.len()),
            (*b"rXYZ", 0, multi_xyz.len()),
        ],
        &multi_xyz,
    );
    let parsed = Profile::parse(&data, &Limits::default())?;
    assert_eq!(parsed.media_white_point(), Err(Error::Payload(*b"wtpt")));
    assert_eq!(parsed.xyz_tag(*b"rXYZ"), Err(Error::Payload(*b"rXYZ")));
    Ok(())
}
