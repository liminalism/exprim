#![forbid(unsafe_code)]

mod review;
mod window;
mod worker;

use review::{Options, Review};
use std::{error::Error, ffi::OsString, num::NonZeroU32, path::PathBuf};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MIN_DPI: u32 = 36;
const MAX_DPI: u32 = 300;

const USAGE: &str = "exprim-review PDF [--rules TOML] [--press ICC] [--display ICC] [--gs EXECUTABLE] [--dpi 36..300] [--export NEW_JSON] [--headless]
The review opens on the first page. Cycle digital, offset, or custom rules, and inspect plates, press simulation, TAC, and display gamut.
Supply --press for soft proofing, --gs for Ghostscript separation fallback, and --dpi for preview resolution (default 72). Display defaults to sRGB.";

fn parse_dpi(raw: OsString) -> Result<NonZeroU32> {
    let text = raw
        .to_str()
        .ok_or("dpi must be an integer between 36 and 300")?;
    let value: u32 = text.parse().map_err(|_| {
        format!("invalid dpi {text:?}; expected an integer in {MIN_DPI}..={MAX_DPI}")
    })?;
    if !(MIN_DPI..=MAX_DPI).contains(&value) {
        return Err(format!("dpi {value} is out of range ({MIN_DPI}..={MAX_DPI})").into());
    }
    NonZeroU32::new(value).ok_or_else(|| "dpi must be non-zero".into())
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next().ok_or(USAGE)?;
    if first == "--help" || first == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let path = PathBuf::from(first);
    let mut options = Options::new(&path);
    let mut headless = false;
    while let Some(key) = args.next() {
        let mut next_os = || args.next().ok_or("missing option value");
        match key.to_str() {
            Some("--rules") => options.rules = Some(PathBuf::from(next_os()?)),
            Some("--press") => options.press = Some(PathBuf::from(next_os()?)),
            Some("--display") => options.display = Some(PathBuf::from(next_os()?)),
            Some("--gs") => options.gs = Some(PathBuf::from(next_os()?)),
            Some("--dpi") => options.dpi = parse_dpi(next_os()?)?,
            Some("--export") => options.output = PathBuf::from(next_os()?),
            Some("--headless") => headless = true,
            _ => return Err(format!("unknown option {:?}\n{USAGE}", key).into()),
        }
    }
    let review = Review::open(&path, options)?;
    if headless {
        review.save()?;
        println!("{}", review.status);
        return Ok(());
    }
    window::show(review)
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_dpi_accepts_bounds_and_rejects_out_of_range() {
        assert_eq!(
            parse_dpi(OsString::from("36")).map(NonZeroU32::get).ok(),
            Some(36)
        );
        assert_eq!(
            parse_dpi(OsString::from("72")).map(NonZeroU32::get).ok(),
            Some(72)
        );
        assert_eq!(
            parse_dpi(OsString::from("300")).map(NonZeroU32::get).ok(),
            Some(300)
        );
        assert!(parse_dpi(OsString::from("35")).is_err());
        assert!(parse_dpi(OsString::from("301")).is_err());
        assert!(parse_dpi(OsString::from("abc")).is_err());
    }
}
