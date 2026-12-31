//! Blinded anonymous binary tree sweep. Run from an empty output directory.
use iprob_structure::{
    evidence::Evidence,
    search::{discover, screen},
    *,
};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use std::{collections::BTreeSet, fs, time::Instant};
type R = Result<(), Box<dyn std::error::Error>>;
fn canonical(
    groups: &Block,
    edges: &[(usize, usize)],
) -> (BTreeSet<Vec<usize>>, BTreeSet<[Vec<usize>; 2]>) {
    let mut g = groups.clone();
    for v in &mut g {
        v.sort()
    }
    let e = edges
        .iter()
        .map(|&(a, b)| {
            let mut p = [g[a].clone(), g[b].clone()];
            p.sort();
            p
        })
        .collect();
    (g.into_iter().collect(), e)
}
fn main() -> R {
    let args = std::env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<Vec<usize>, _>>()?;
    let [d, n, seed, reps] = args[..] else {
        return Err("width rows seed reps".into());
    };
    if d > 1024 {
        assert!(Evidence::new(vec![vec![0; d.min(1025)]], vec![1], vec![1], 0).is_err());
        println!("{}", json!({"width":d,"refused":"width"}));
        return Ok(());
    }
    if d < 4 || d % 4 != 0 || n > 100000 || n * d > 16_777_216 || reps > 10 {
        return Err("input budget".into());
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed as u64);
    let mut perm: Vec<_> = (0..d).collect();
    perm.shuffle(&mut rng);
    let flip: Vec<usize> = (0..d).map(|_| rng.random_range(0..2)).collect();
    let strengths: Vec<f64> = (0..d).map(|_| rng.random_range(0.72..0.90)).collect();
    let edges: Vec<_> = (1..d / 4).map(|j| ((j - 1) / 2, j)).collect();
    let truth = canonical(&perm.chunks(4).map(|g| g.to_vec()).collect(), &edges);
    let mut make = |n: usize, start: usize| {
        let rows = (0..n)
            .map(|_| {
                let mut h = vec![0; d / 4];
                h[0] = rng.random_range(0..2);
                for &(a, b) in &edges {
                    h[b] = h[a] ^ usize::from(rng.random_bool(0.2));
                }
                let mut x = vec![0; d];
                for j in 0..d {
                    x[perm[j]] =
                        h[j / 4] ^ flip[j] ^ usize::from(rng.random_bool((1. - strengths[j]) / 2.));
                }
                x
            })
            .collect();
        Evidence::new(rows, (start..start + n).collect(), vec![1; n], 256)
    };
    let train = make(n, 0)?;
    let val = make(500, n)?;
    let mut test = None;
    for rep in 0..reps {
        let start = Instant::now();
        let (bank, counts) = screen(&train);
        let proposed = start.elapsed().as_secs_f64();
        let (model, trace) = discover(&train, &val, bank, seed as u64, None)?;
        let fit = start.elapsed().as_secs_f64();
        let packet = model.packet();
        let path = format!("w{d}-n{n}-s{seed}");
        let bytes = serde_json::to_vec(&packet)?;
        if rep == 0 {
            fs::write(format!("{path}.model"), &bytes)?
        } else {
            assert_eq!(bytes, fs::read(format!("{path}.model"))?)
        }
        if test.is_none() {
            test = Some(make(500, n + 500)?)
        }
        let te = test.as_ref().unwrap();
        train.disjoint(te)?;
        val.disjoint(te)?;
        let nll = -mean(&model.predict_logs(te)?) / d as f64;
        let scored = start.elapsed().as_secs_f64();
        let proof = iprob_compiler::certify(&packet)?;
        let proof_bytes = serde_json::to_vec(&proof)?;
        if rep == 0 {
            fs::write(format!("{path}.proof"), &proof_bytes)?
        }
        iprob_compiler::verify(&packet, &proof)?;
        println!(
            "{}",
            json!({"width":d,"n":n,"seed":seed,"rep":rep,"winner":model.spec.label,"hidden":model.spec.groups.len(),"correct":canonical(&model.spec.groups,&model.spec.edges)==truth,"nll":nll,"propose":proposed,"fit":fit,"scored":scored,"total":start.elapsed().as_secs_f64(),"proof_bytes":proof_bytes.len(),"trace":trace,"counts":counts})
        );
    }
    Ok(())
}
