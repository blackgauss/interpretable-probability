//! `iprob`: reads a case file (JSON) and prints the answer (JSON). Nothing
//! else. The format is fixed in `docs/iprob-json.md`.
//!
//!     cargo run --release --quiet -p iprob -- <file.json>
//!
//! `<file.json>` holds either one case object or an array of case objects; the
//! output has the same shape, the answers in the same order. Exit code 0 on
//! success, non-zero only if the file could not be read or parsed. A case that
//! cannot be answered is still an object, with `"ok": false`. Diagnostics go to
//! stderr; stdout carries the JSON and nothing else.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        eprintln!("usage: iprob <file.json>");
        return ExitCode::FAILURE;
    }
    let text = match std::fs::read_to_string(&args[0]) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot read {}: {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let input: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("cannot parse {}: {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let answer = iprob::answer_file(&input);
    match serde_json::to_string(&answer) {
        Ok(s) => {
            println!("{s}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("cannot print the answer: {e}");
            ExitCode::FAILURE
        }
    }
}
