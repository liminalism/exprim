use exprim_ink::measure::{Error, MEDIA_WEDGE_2016, Tolerances, Verdict, compare, parse};

const CHART: &str = r#"CGATS.17
FILTER "M1"
WEIGHTING_FUNCTION "ILLUMINANT, D50"
WEIGHTING_FUNCTION "OBSERVER, 2 degree"
ILLUMINATION_NAME "D50"
OBSERVER_ANGLE "2 degree"
INSTRUMENTATION "45/0, white backing"
NUMBER_OF_FIELDS 8
BEGIN_DATA_FORMAT
SAMPLE_ID CMYK_C CMYK_M CMYK_Y CMYK_K LAB_L LAB_A LAB_B
END_DATA_FORMAT
NUMBER_OF_SETS 11
BEGIN_DATA
"Paper # white" 0 0 0 0 95 0 -3
C 100 0 0 0 50 -30 -50
M 0 100 0 0 45 60 -1
Y 0 0 100 0 90 -2 90
K 0 0 0 100 15 1 0
G1 10 6 6 0 90 0 -3
G2 20 12 12 0 80 0 -2
G3 40 27 27 0 70 0 -1
G4 60 45 45 0 55 0 0
G5 80 65 65 0 40 0 1
G6 100 85 85 0 30 0 2
END_DATA
"#;

#[test]
fn measurement_gates_cover_sets_conditions_and_paper_error()
-> Result<(), Box<dyn std::error::Error>> {
    let tolerance = Tolerances::from_toml(MEDIA_WEDGE_2016)?;
    let reference = parse(CHART)?;
    assert_eq!(reference.metadata["WEIGHTING_FUNCTION"].len(), 2);
    let clean = compare(&reference, &reference, Some(&tolerance))?;
    assert_eq!(clean.verdict, Verdict::Pass);
    assert_eq!(clean.max_delta_e00, 0.);
    let paper = parse(&CHART.replace("95 0 -3", "87 0 -3"))?;
    let changed = compare(&reference, &paper, Some(&tolerance))?;
    assert_eq!(changed.verdict, Verdict::Fail);
    assert!(
        changed
            .patches
            .iter()
            .filter(|row| row.delta_e00 > 0.)
            .all(|row| row.id == "Paper # white")
    );
    let missing = parse(
        &CHART
            .replace("NUMBER_OF_SETS 11", "NUMBER_OF_SETS 10")
            .replace("G6 100 85 85 0 30 0 2\n", ""),
    )?;
    assert_eq!(
        compare(&missing, &missing, Some(&tolerance))?.verdict,
        Verdict::Incomplete
    );
    assert!(matches!(
        compare(&reference, &missing, None),
        Err(Error::Patches(_))
    ));
    let different = parse(&CHART.replace("\"M1\"", "\"M2\""))?;
    assert!(matches!(
        compare(&reference, &different, None),
        Err(Error::Incompatible("measurement mode"))
    ));
    assert!(matches!(
        compare(&different, &different, Some(&tolerance)),
        Err(Error::Incompatible("measurement mode"))
    ));
    let unknown = parse(&CHART.replace("INSTRUMENTATION \"45/0, white backing\"", ""))?;
    assert!(matches!(
        compare(&reference, &unknown, None),
        Err(Error::MissingCondition("backing"))
    ));
    assert!(parse(&CHART.replace("G6 100", "G1 100")).is_err());
    Ok(())
}
