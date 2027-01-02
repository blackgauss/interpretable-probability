//! A finite, persistent velocity choice and a Gaussian random walk.
use iprob::{rat_f64, rat_int as r, Counts, Gauss, Mixed, Space};
use iprob_models::{category::Program, Budget, Model, Res};
use std::{fs, io::Read};

fn world(horizon: usize) -> Res<Program<Mixed>> {
    if !(1..=100).contains(&horizon) {
        return Err("expected 1 to 100 steps".into());
    }
    let mode = Space::new("direction", &["west", "east"])?;
    let mut fitted = Model::new();
    fitted.add(
        "direction",
        &[],
        &Counts::drawn(&mode, &[3, 2])?.frequencies()?,
        "earlier trips",
    )?;
    let mut p = fitted.mixed_program(&["direction"])?;
    let direction = p.node("direction")?;
    let mut position = p.push(
        "origin",
        &[],
        Mixed::from(&Gauss::state(&["position"], &[r(0)], &[vec![r(1)]])?),
    )?;
    let motion = |dx| {
        Gauss::new(
            &["position"],
            &["position"],
            &[vec![r(1)]],
            &[r(dx)],
            &[vec![r(1)]],
        )
    };
    let transition = Mixed::switch(&mode, &[motion(-1)?, motion(1)?])?;
    for t in 1..=horizon {
        position = p.push(
            &format!("move{t}"),
            &[direction, position],
            transition.clone(),
        )?;
    }
    let observed = p.push(
        "detector",
        &[position],
        Mixed::from(&Gauss::new(
            &["position"],
            &["reading"],
            &[vec![r(1)]],
            &[r(0)],
            &[vec![r(4)]],
        )?),
    )?;
    p.select(&[direction, position, observed])
}
fn main() -> Res<()> {
    let program = world(4)?;
    let b = Budget::default();
    let c = program.compile(b)?;
    let seen = [("reading", r(3))];
    let targets = ["position"];
    let args: Vec<_> = std::env::args().skip(1).collect();
    let record = match args.as_slice() {
        [] => c.posterior_proof(&seen, &targets)?,
        [mode, file] if mode == "write" => {
            let v = c.posterior_proof(&seen, &targets)?;
            fs::write(file, serde_json::to_vec(&v)?)?;
            v
        }
        [mode, file] if mode == "verify" => {
            let mut data = vec![];
            fs::File::open(file)?
                .take((128 << 20) + 1)
                .read_to_end(&mut data)?;
            if data.len() > 128 << 20 {
                return Err("oversized proof".into());
            }
            serde_json::from_slice(&data)?
        }
        _ => return Err("expected [write|verify FILE]".into()),
    };
    let answer = program.verify_posterior(b, &seen, &targets, &record)?;
    for part in &answer.components {
        let g = &part.conditional;
        println!(
            "{} weight [{}, {}], position mean {}, variance {}",
            answer.points.label(part.point),
            rat_f64(&part.mass.low),
            rat_f64(&part.mass.high),
            g.shift()[0],
            g.noise()[0][0]
        );
        let prior = if part.point == 0 { -4 } else { 4 };
        assert_eq!(g.shift()[0], r(prior) + r(5) * r(3 - prior) / r(9));
        assert_eq!(g.noise()[0][0], r(20) / r(9));
    }
    assert!(answer.probabilities[1].low > r(9) / r(10));
    println!(
        "{} active mechanisms, at most {} mixture branches",
        c.metrics().active.len(),
        c.metrics().branch_bound
    );
    Ok(())
}
#[test]
fn posterior() -> Res<()> {
    let p = world(4)?;
    let b = Budget::default();
    let plan = p.compile(b)?;
    let seen = [("reading", r(3))];
    let targets = ["position"];
    let mut proof = plan.posterior_proof(&seen, &targets)?;
    let a = p.verify_posterior(b, &seen, &targets, &proof)?;
    assert_eq!(a.probabilities, plan.run()?.which(&seen)?);
    assert!(a.probabilities[1].low > r(9) / r(10));
    assert!(p
        .verify_posterior(b, &[("reading", r(2))], &targets, &proof)
        .is_err());
    proof["claim"]["answer"]["components"][0][1] = serde_json::Value::Null;
    assert!(p.verify_posterior(b, &seen, &targets, &proof).is_err());
    Ok(())
}
