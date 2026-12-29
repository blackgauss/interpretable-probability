//! "`seed` — u64, only for `engine: "sample"`. Same seed and same `samples`
//! must give the same answer, bit for bit."
//!
//! One process runs over a batch of cases, so the claim is about the
//! program and not about a function: two runs of `iprob` over the same file must
//! produce the same bytes, and neither the machine's thread count nor an explicit
//! `RAYON_NUM_THREADS` may change them. The sampling engine shards `n` draws over
//! a fixed number of chunks determined by `n` alone and seeds chunk `c` with
//! `(seed, c)`, which is what makes that true; `case.rs`'s
//! `the_same_seed_gives_the_same_answer_bit_for_bit` covers the same claim inside
//! one process, including a three-thread pool built by hand.

use std::process::Command;

/// Three sampled cases — an expectation, a mean and covariance, an event mass —
/// at a size that finishes fast but is not so small that a changed draw would go
/// unnoticed.
///
/// "Fast" is profile-dependent, and this test runs the program four times: 3·10⁶
/// draws take 4.5 s in a debug build against 0.4 s in a release one, so the whole
/// file cost 9 s of a 47 s debug suite. The count is therefore scaled by the
/// profile — which is well defined here, because the test harness and the binary
/// it runs are built in the same profile, so `cfg!` picks the count that binary
/// was built with. Every run inside one profile uses the same count, which is all
/// the byte-identity claims need.
fn cases() -> Vec<u8> {
    let n: u32 = if cfg!(debug_assertions) { 300_000 } else { 3_000_000 };
    format!(
        "[
  {{\"id\": \"a\", \"kind\": \"expectation\", \"engine\": \"sample\",
   \"samples\": {n}, \"seed\": 7,
   \"measure\": [\"1/4\", \"1/4\", \"1/4\", \"1/4\"], \"f\": [\"0\", \"1\", \"2\", \"3\"]}},
  {{\"id\": \"b\", \"kind\": \"moments\", \"engine\": \"sample\",
   \"samples\": {n}, \"seed\": 7,
   \"measure\": [\"1/2\", \"1/2\"], \"X\": [[\"0\", \"1\"], [\"1\", \"0\"]]}},
  {{\"id\": \"c\", \"kind\": \"event_mass\", \"engine\": \"sample\",
   \"samples\": {n}, \"seed\": 7,
   \"measure\": [\"1/3\", \"1/3\", \"1/3\"], \"event\": [0, 2]}}
]"
    )
    .into_bytes()
}

fn run(set_threads: Option<u32>) -> Vec<u8> {
    // One file per call, not one file per test. The two tests share a process and
    // run concurrently by default, so a single shared path let one truncate it
    // while the other test's child process was reading it: observed as
    // `iprob exited exit status: 1: cannot parse
    // /tmp/iprob-determinism.json: EOF while parsing a value at line 1 column
    // 0`, three times in sixty runs, before this. The counter is per process, and
    // the two tests are threads of one, so the names cannot collide.
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let input = dir.join(format!("iprob-determinism-{n}.json"));
    std::fs::write(&input, cases()).expect("write the case file");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_iprob"));
    cmd.arg(&input);
    if let Some(k) = set_threads {
        cmd.env("RAYON_NUM_THREADS", k.to_string());
    }
    let out = cmd.output().expect("run iprob");
    let _ = std::fs::remove_file(&input);
    assert!(
        out.status.success(),
        "iprob exited {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

#[test]
fn two_runs_of_the_program_are_byte_identical() {
    let a = run(None);
    let b = run(None);
    assert_eq!(a, b, "two runs of the same file must give the same bytes");

    // and the answer is a sampled one: three objects, in order, each with an
    // interval. A run that silently answered differently would fail here too.
    let v: Vec<serde_json::Value> = serde_json::from_slice(&a).expect("the answer is JSON");
    assert_eq!(v.len(), 3, "one answer per case, in order");
    for (i, answer) in v.iter().enumerate() {
        assert_eq!(answer["ok"], true, "case {i}: {answer}");
        assert_eq!(answer["engine"], "sample", "case {i}: {answer}");
        assert!(
            answer["stderr"].as_f64().is_some_and(|e| e > 0.0),
            "case {i}: a sampled answer carries its standard error, got {answer}"
        );
    }
    assert_eq!(v[0]["id"], "a");
    assert_eq!(v[2]["kind"], "event_mass");
}

#[test]
fn the_thread_count_does_not_change_the_answer() {
    let full = run(None);
    // a pool smaller than the machine's, and one larger than any case needs: the
    // chunk count is determined by `samples` alone, so neither may move a draw
    let three = run(Some(3));
    assert_eq!(full, three, "RAYON_NUM_THREADS=3 changed the answer");
    let one = run(Some(1));
    assert_eq!(full, one, "RAYON_NUM_THREADS=1 changed the answer");
}
