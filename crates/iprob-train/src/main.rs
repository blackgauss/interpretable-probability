//! The thin JSON shell for `iprob-train`; the library does the actual work.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        eprintln!("usage: iprob-train <file.json>");
        return ExitCode::FAILURE;
    }
    let text = match std::fs::read_to_string(&args[0]) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("cannot read {}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let input: serde_json::Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("cannot parse {}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match serde_json::to_string(&iprob_train::answer_file(&input)) {
        Ok(answer) => {
            println!("{answer}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("cannot print the answer: {error}");
            ExitCode::FAILURE
        }
    }
}
