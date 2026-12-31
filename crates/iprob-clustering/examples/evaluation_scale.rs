//! Separate sparse discovery, cached comparison, and opt-in cross-validation.
use iprob_clustering::{Cluster, Config, Evaluation};
use iprob_learning::representation::compare;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use std::time::Instant;
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let n = args[1].parse::<usize>().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(71);
    let x: Vec<_> = (0..n).map(|_| vec![rng.random(), rng.random()]).collect();
    let t = Instant::now();
    let row = match args[2].as_str() {
        "cached" => {
            let m = Cluster::fit(x, None, Config::default())?;
            let fit_s = t.elapsed().as_secs_f64();
            let timer = Instant::now();
            let scores = m
                .candidates()
                .iter()
                .map(|c| compare(&c.labels, m.assignments(), None).map(|v| (&c.name, v)))
                .collect::<Result<Vec<_>, _>>()?;
            let compare_s = timer.elapsed().as_secs_f64();
            let timer = Instant::now();
            let bytes = serde_json::to_vec(&scores).unwrap().len();
            let report_s = timer.elapsed().as_secs_f64();
            let cells: u64 = scores
                .iter()
                .map(|(_, v)| v["joint_groups"].as_u64().unwrap())
                .sum();
            assert_eq!(m.selected().groups, 1);
            assert_eq!(
                cells as usize,
                m.candidates().iter().map(|c| c.groups).sum::<usize>()
            );
            json!({"fit_s":fit_s,"compare_s":compare_s,"report_s":report_s,"bytes":bytes,"checks":m.geometry().checks,"edges":m.geometry().edges.len(),"choices":scores.len(),"labels":n*scores.len(),"observed_cells":cells})
        }
        "product" => {
            // Two staggered pair partitions, with a quadratic formal product.
            let a: Vec<_> = (0..n).map(|i| i / 2).collect();
            let b: Vec<_> = (0..n).map(|i| (i + 1) % n / 2).collect();
            let timer = Instant::now();
            let out = compare(&a, &b, None)?;
            let compare_s = timer.elapsed().as_secs_f64();
            assert_eq!(out["joint_groups"], n);
            assert_eq!(out["disagreement"], format!("1/{}", n / 2));
            json!({"observed_cells":n,"implicit_cells":(n as u64/2).pow(2),"compare_s":compare_s})
        }
        "cv" => {
            let options = Evaluation::default();
            let work = (n as u64) * (n as u64) / 5 * 8;
            let budget = options.budget as u64;
            let result = Cluster::fit_evaluated(x, None, Config::default(), options);
            let elapsed = t.elapsed().as_secs_f64();
            match result {
                Ok(m) => {
                    let report = m.report().unwrap();
                    assert_eq!(report["kernel_work"], work);
                    let timer = Instant::now();
                    let bytes = serde_json::to_vec(report).unwrap().len();
                    json!({"cv_s":elapsed,"report_s":timer.elapsed().as_secs_f64(),"bytes":bytes,"work":work,"budget":budget,"status":"ok"})
                }
                Err(e) if work > budget && e.contains("budget") => {
                    json!({"refusal_s":elapsed,"work":work,"budget":budget,"status":"refused"})
                }
                Err(e) => return Err(e),
            }
        }
        _ => return Err("use cached, product or cv".into()),
    };
    println!("{row}");
    Ok(())
}
