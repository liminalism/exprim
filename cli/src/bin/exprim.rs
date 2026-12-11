fn main() -> std::process::ExitCode {
    match exprim_cli::run() {
        Ok(code) => code.into(),
        Err(err) => {
            eprintln!("{err}");
            std::process::ExitCode::FAILURE
        }
    }
}
