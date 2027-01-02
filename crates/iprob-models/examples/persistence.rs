//! A context-dependent persistent choice between noisy sources.
use iprob::{rat_int as r, Arrow, Space};
use iprob_models::{Budget, Model, Query, Res};
fn experiment(horizon: usize, persistent: bool) -> Res<Model> {
    if !(1..=16).contains(&horizon) {
        return Err("choose 1..16 readings".into());
    }
    let b = Space::numbered("bit", 2)?;
    let mut m = Model::new();
    m.add("context", &[], &Arrow::uniform(&b)?, "given prior")?;
    let choose = Arrow::new(
        &b,
        &b,
        &[
            vec![r(2) / r(3), r(1) / r(3)],
            vec![r(1) / r(3), r(2) / r(3)],
        ],
    )?;
    let retain = Arrow::identity(&b)?;
    let mut step = Model::new();
    step.input(&b)?;
    for (name, k) in [("quiet", 1), ("active", 4)] {
        step.add(
            name,
            &[],
            &Arrow::state(&b, &[r(5 - k) / r(5), r(k) / r(5)])?,
            "supplied success rate",
        )?;
    }
    step.switch("reading", "bit", "quiet", "active")?;
    step.expose("y", "reading")?;
    for i in 0..horizon {
        let state = format!("state{i}");
        if i == 0 || !persistent {
            m.add(&state, &["context"], &choose, "contextual choice")?
        } else {
            m.add(&state, &[&format!("state{}", i - 1)], &retain, "same state")?
        }
        m.include(&format!("t{i}"), &step, &[("bit", &state)])?;
    }
    Ok(m)
}
fn main() -> Res<()> {
    let b = Budget::default();
    for shared in [true, false] {
        let m = experiment(3, shared)?;
        let first = m.output("t0.y")?;
        let next = m.output("t1.y")?;
        let mut cache = iprob_compiler::Cache::default();
        for report in ["1", "0"] {
            let q = Query::new(&["state0", next], &[("context", "0"), (first, report)]);
            let (law, _) = m.run_cached(&q, b, &mut cache)?;
            assert_eq!(m.direct(&q, b)?, law);
            let posterior = &law[2] + &law[3];
            let prediction = &law[1] + &law[3];
            println!(
                "persistent={shared}, first={report}, P(active)={posterior}, P(next)={prediction}"
            );
            if report == "1" {
                assert_eq!(posterior, r(2) / r(3));
                assert_eq!(prediction, if shared { r(3) / r(5) } else { r(2) / r(5) });
            }
        }
        assert_eq!((cache.plan_hits, cache.shape_hits), (1, 1));
    }
    Ok(())
}
#[test]
fn persistent_choice() -> Res<()> {
    assert!(experiment(17, true).is_err());
    main()
}
