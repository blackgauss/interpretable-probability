//! Reproducible scaling study. See docs/learning/nn-scaling-results.md.
use iprob::{rat_f64, rat_int, Case, Network};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;
fn rss() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}
fn fixture(n: usize, d: usize) -> (Vec<Case>, u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(817);
    let mut hash = 0xcbf29ce484222325_u64;
    let rows = (0..n + 512)
        .map(|_| {
            let x: Vec<i64> = (0..d).map(|_| rng.random_range(-4..=4)).collect();
            let a = (x[0] + x[1]).max(0);
            let b = (x[2] - x[3]).max(0);
            let c = x[4];
            let e = x[5];
            let y = [a + b, a - b, a + c, b + e, a - e, b - c, c + e, c - e];
            for z in x.iter().chain(&y) {
                hash = (hash ^ (*z as u8 as u64)).wrapping_mul(0x100000001b3);
            }
            (
                x.into_iter().map(rat_int).collect(),
                y.into_iter().map(rat_int).collect(),
            )
        })
        .collect();
    (rows, hash)
}
fn main() -> iprob::Result<()> {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().collect();
    let tag = &args[1];
    let seed = args[2].parse().unwrap();
    let (n, d, h) = match tag.as_str() {
        "half" => (2048, 16, vec![8]),
        "noise" | "dependent" | "conflict" => (512, 16, vec![8]),
        "tiny" => (128, 16, vec![4]),
        "small" => (512, 16, vec![8]),
        "shared" => (4096, 16, vec![8]),
        "deep" => (4096, 16, vec![6, 8]),
        "medium" => (4096, 16, vec![32, 8]),
        "large" => (4096, 256, vec![64, 16]),
        _ => panic!(),
    };
    let (mut rows, mut hash) = fixture(n, d);
    match tag.as_str() {
        "noise" => {
            let mut rng = ChaCha8Rng::seed_from_u64(987);
            for (_, targets) in &mut rows {
                for y in targets {
                    *y = rat_int(rng.random_range(-4..=4));
                }
            }
        }
        "dependent" => {
            for (x, _) in &mut rows {
                x[15] = x[0].clone();
                x[14] = rat_int(3);
            }
        }
        "conflict" => {
            assert_eq!(rows.len() % 2, 0);
            for pair in rows.chunks_mut(2) {
                pair[1].0 = pair[0].0.clone();
            }
        }
        _ => {}
    }
    if matches!(tag.as_str(), "noise" | "dependent" | "conflict") {
        hash = rows
            .iter()
            .flat_map(|(x, y)| x.iter().chain(y))
            .fold(0xcbf29ce484222325_u64, |h, z| {
                (h ^ (rat_f64(z) as i64 as u8 as u64)).wrapping_mul(0x100000001b3)
            });
    }
    let (train, rest) = rows.split_at(n);
    let (val, test) = rest.split_at(256);
    let names: Vec<_> = (0..d).map(|i| format!("x{i}")).collect();
    let from: Vec<_> = names.iter().map(String::as_str).collect();
    let to = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let mean: Vec<_> = (0..8)
        .map(|j| train.iter().map(|r| rat_f64(&r.1[j])).sum::<f64>() / n as f64)
        .collect();
    let control = |s: &[Case]| {
        s.iter()
            .flat_map(|r| r.1.iter().zip(&mean))
            .map(|(v, m)| (rat_f64(v) - m).powi(2))
            .sum::<f64>()
            / s.len() as f64
    };
    let data = rss();
    let setup = start.elapsed().as_secs_f64();
    if let Some(mode) = args.get(3) {
        use iprob::network::{Export, Training};
        let bits = args.get(4).map_or(16, |s| s.parse().unwrap());
        let epochs = args.get(5).map_or(100, |s| s.parse().unwrap());
        let config = Training {
            seed,
            epochs,
            batch: 64,
            rate: 0.003,
            ..Default::default()
        };
        let fit = config.fit(
            &from,
            &to,
            if mode == "linear" { &[] } else { &h },
            train,
            val,
        )?;
        let search = start.elapsed().as_secs_f64() - setup;
        let peak = rss();
        let refit = mode == "refit";
        let model = fit.export(
            train,
            Export {
                bits,
                refit,
                ..Default::default()
            },
        )?;
        let export = start.elapsed().as_secs_f64() - setup - search;
        let validation = rat_f64(&model.network.error(val)?);
        let total = start.elapsed().as_secs_f64();
        let held = rat_f64(&model.network.error(test)?);
        if mode == "oracle" {
            assert_eq!(model.network.error(train)?, model.error);
        }
        let loss = fit.error(test)?;
        let valid = fit.error(val)?;
        let num_train = fit.error(train)?;
        let coeff = model
            .network
            .layers()
            .iter()
            .flat_map(|(w, b)| w.iter().flatten().chain(b))
            .map(|v| v.numer().bits().max(v.denom().bits()))
            .max()
            .unwrap();
        let bytes = serde_json::to_vec(
            &model
                .network
                .layers()
                .iter()
                .map(|(w, b)| {
                    w.iter()
                        .zip(b)
                        .map(|(row, offset)| {
                            row.iter()
                                .chain([offset])
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .len();
        println!("{tag},{seed},{hash:016x},{mode},{bits},{epochs},{setup},{search},{export},{total},{data},{peak},{},{},{},{},{},{},{},{num_train},{valid},{loss},{},{validation},{held},{coeff},{bytes},{},{},{}",rss(),fit.workspace_bytes,fit.data_bytes,fit.epoch,control(val),control(test),model.error,rat_f64(&model.error),model.max_bits,model.changed_signs,model.max_drift);
        return Ok(());
    }
    let model = Network::learn(&from, &to, &h, train, 1, seed)?;
    let fit = start.elapsed().as_secs_f64() - setup;
    let validation = rat_f64(&model.network.error(val)?);
    let total = start.elapsed().as_secs_f64();
    let held = rat_f64(&model.network.error(test)?);
    println!(
        "{tag},{seed},{hash:016x},{setup},{fit},{total},{data},{},{},{},{validation},{held},{}",
        rss(),
        control(val),
        control(test),
        model.error
    );
    Ok(())
}
