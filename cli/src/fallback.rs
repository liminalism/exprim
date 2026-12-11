//! Thin CLI entry points over [`exprim::separation`].
//!
//! All separation orchestration, validation, atomic staging and typed fallback
//! live in `exprim::separation`; this module re-exports those types for host
//! callers and parses the `separate`, `separate-native` and `separate-auto`
//! command-line flags.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

pub use exprim::separation::{
    Backend, BackendChoice, FallbackReason, SeparationError, SeparationOutcome, SeparationRequest,
    separate,
};

const DEFAULT_PAGE: u32 = 1;
const DEFAULT_DPI: u32 = 144;

fn parse_args(
    command: &str,
    allow_gs: bool,
    mut args: &[&str],
) -> crate::Result<(Option<PathBuf>, u32, u32)> {
    let mut executable = None;
    let mut page = DEFAULT_PAGE;
    let mut dpi = DEFAULT_DPI;
    let mut seen = BTreeSet::new();
    while let Some((&flag, rest)) = args.split_first() {
        if !seen.insert(flag) {
            return Err(format!("duplicate {command} argument {flag:?}").into());
        }
        match (flag, rest) {
            ("--gs", [value, tail @ ..]) if allow_gs => {
                executable = Some(PathBuf::from(*value));
                args = tail;
            }
            ("--page", [value, tail @ ..]) => {
                page = value.parse()?;
                args = tail;
            }
            ("--dpi", [value, tail @ ..]) => {
                dpi = value.parse()?;
                args = tail;
            }
            _ => return Err(format!("invalid {command} argument {flag:?}").into()),
        }
    }
    Ok((executable, page, dpi))
}

/// `separate` command line: `PDF NEW_OUTPUT_DIR --gs EXECUTABLE [--page N] [--dpi N]`.
pub(crate) fn run_ghostscript(
    input: &str,
    output: &str,
    args: &[&str],
) -> crate::Result<SeparationOutcome> {
    let (executable, page, dpi) = parse_args("separate", true, args)?;
    let executable = executable.ok_or("separate requires --gs EXECUTABLE")?;
    Ok(separate(&SeparationRequest::new(
        Path::new(input),
        Path::new(output),
        page,
        dpi,
        BackendChoice::GhostscriptOnly { executable },
    ))?)
}

/// `separate-native` command line: `PDF NEW_OUTPUT_DIR [--page N] [--dpi N]`.
pub(crate) fn run_native(
    input: &str,
    output: &str,
    args: &[&str],
) -> crate::Result<SeparationOutcome> {
    let (_, page, dpi) = parse_args("separate-native", false, args)?;
    Ok(separate(&SeparationRequest::new(
        Path::new(input),
        Path::new(output),
        page,
        dpi,
        BackendChoice::NativeOnly,
    ))?)
}

/// `separate-auto` command line: `PDF NEW_OUTPUT_DIR --gs EXECUTABLE [--page N] [--dpi N]`.
pub(crate) fn run_auto(
    input: &str,
    output: &str,
    args: &[&str],
) -> crate::Result<SeparationOutcome> {
    let (executable, page, dpi) = parse_args("separate-auto", true, args)?;
    let executable = executable.ok_or("separate-auto requires --gs EXECUTABLE")?;
    Ok(separate(&SeparationRequest::new(
        Path::new(input),
        Path::new(output),
        page,
        dpi,
        BackendChoice::NativeThenGhostscript { executable },
    ))?)
}
