//! How much fits on an ordinary computer: time and peak memory per model, and
//! how sampling speeds up with threads.
//!
//!     cargo bench -p iprob-train --bench laptop
//!
//! Each line is its own process, so its memory is its own; one that takes too
//! long is stopped and reported. Memory includes the request, and is only read
//! on Linux.

use iprob::{rat_int, sample_stats, Measure};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const LIMIT: Duration = Duration::from_secs(10);
const JOB: &str = "IPROB_BENCH_JOB";
const DRAWS: u64 = 500_000_000;

/// (model, items, columns or states)
const JOBS: [(&str, usize, usize); 14] = [
    ("linear_regression", 1_000, 10),
    ("linear_regression", 10_000, 10),
    ("linear_regression", 1_000, 50),
    ("ridge", 1_000, 10),
    ("ridge", 10_000, 10),
    ("ridge", 1_000, 50),
    ("naive_bayes", 10_000, 20),
    ("naive_bayes", 100_000, 20),
    ("markov_chain", 1_000, 20),
    ("markov_chain", 10_000, 50),
    ("decision_tree", 10_000, 10),
    ("decision_tree", 100_000, 10),
    ("sampling, 1 thread", 1, 8),
    ("sampling, all threads", 0, 8),
];

/// Values with two decimals, like measurements.
fn number(r: &mut ChaCha8Rng) -> Value {
    json!(format!("{}/100", r.random_range(-10_000..10_000)))
}

fn request(model: &str, n: usize, d: usize) -> Value {
    let r = &mut ChaCha8Rng::seed_from_u64(7);
    let (params, data) = match model {
        "markov_chain" => {
            let walk = |r: &mut ChaCha8Rng| (0..30).map(|_| r.random_range(0..d)).collect::<Vec<_>>();
            let walks: Vec<_> = (0..n).map(|_| walk(r)).collect();
            (json!({"states": d, "alpha": "1"}), json!({"sequences": walks}))
        }
        "naive_bayes" => {
            let y: Vec<usize> = (0..n).map(|_| r.random_range(0..4)).collect();
            let row = |r: &mut ChaCha8Rng, c| (0..d).map(|_| (c + r.random_range(0..3)) % 5).collect::<Vec<usize>>();
            let x: Vec<_> = y.iter().map(|&c| row(r, c)).collect();
            (json!({"classes": 4, "levels": vec![5; d], "alpha": "1"}), json!({"x": x, "y": y}))
        }
        _ => {
            let x: Vec<Vec<Value>> = (0..n).map(|_| (0..d).map(|_| number(r)).collect()).collect();
            let y: Vec<Value> = (0..n).map(|_| number(r)).collect();
            let params = match model {
                "ridge" => json!({"lambdas": ["0", "1/10", "1", "10"]}),
                "decision_tree" => json!({"max_depth": 8, "min_leaf": 5}),
                _ => json!({}),
            };
            (params, json!({"x": x, "y": y}))
        }
    };
    json!({"id": "bench", "model": model, "params": params, "data": data,
           "split": {"seed": 1, "validation": "1/10", "test": "1/10"}})
}

/// Peak memory of this process in MB, where the system says.
fn peak_memory() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024)
}

fn work((model, n, d): (&str, usize, usize)) {
    let (start, extra) = if model.starts_with("sampling") {
        let mu = Measure::normalized(&(1..=d as i64).map(rat_int).collect::<Vec<_>>()).unwrap();
        let start = Instant::now();
        assert_eq!(sample_stats(&mu, DRAWS, 7, |i| i as f64).count, DRAWS);
        let rate = DRAWS as f64 / start.elapsed().as_secs_f64() / 1e6;
        (start.elapsed(), format!("{rate:.0} million draws/s"))
    } else {
        let request = request(model, n, d);
        let start = Instant::now();
        let answer = iprob_train::answer_file(&request);
        assert_eq!(answer["ok"], true, "{}", answer["note"]);
        (start.elapsed(), format!("{n} x {d}"))
    };
    let memory = peak_memory().map_or("-".into(), |m| format!("{m} MB"));
    println!("{model:<22} {extra:<24} {:>8.3} s {memory:>9}", start.as_secs_f64());
}

fn main() {
    if let Ok(job) = std::env::var(JOB) {
        return work(JOBS[job.parse::<usize>().unwrap()]);
    }
    println!("{:<22} {:<24} {:>10} {:>9}", "", "size", "time", "memory");
    for (i, (model, n, d)) in JOBS.iter().enumerate() {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.env(JOB, i.to_string()).stdout(Stdio::inherit());
        if model.starts_with("sampling") && *n > 0 {
            command.env("RAYON_NUM_THREADS", n.to_string());
        }
        let mut child = command.spawn().unwrap();
        let start = Instant::now();
        while child.try_wait().unwrap().is_none() {
            if start.elapsed() > LIMIT {
                child.kill().unwrap();
                child.wait().unwrap();
                println!("{model:<22} {:<24} {:>10}", format!("{n} x {d}"), "over 10 s");
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
