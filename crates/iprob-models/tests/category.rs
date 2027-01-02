use iprob::{rat_int as r, Arrow, Gauss, Mixed, Space};
use iprob_models::{
    category::{Family, Markov, Ports, Program},
    Budget, Model, Query, Res,
};

fn fork<A: Markov>(prior: &A, channel: &A) -> Res<A> {
    let shared = prior.then(&A::copy(&channel.source())?)?;
    shared.then(&channel.beside(channel)?)
}
fn check<A: Family + std::fmt::Debug>(prior: A, channel: A) -> Res<()>
where
    A::Object: Ports,
{
    let a = Program::lift("source", vec![], prior.clone())?;
    let b = Program::lift("measure", vec![channel.source()], channel.clone())?;
    let program = fork(&a, &b)?;
    let budget = Budget::default();
    let bound = program.compile(budget)?;
    assert_eq!(bound.run()?, fork(&prior, &channel)?);
    assert_eq!(program.verify(budget, &bound.proof()?)?, bound.run()?);
    let graph = a.then(&b.graph()?)?;
    assert_eq!(
        graph.compile(budget)?.run()?,
        prior.then(&channel.graph()?)?
    );
    let discard = Program::<A>::discard(&graph.target())?;
    assert_eq!(
        graph
            .then(&discard)?
            .compile(budget)?
            .metrics()
            .active
            .len(),
        0
    );
    Ok(())
}
#[test]
fn one_translation_three_families() -> Res<()> {
    let x = Space::numbered("x", 2)?;
    let prior = Arrow::uniform(&x)?;
    let law = Arrow::identity(&x)?;
    check(prior.clone(), law.clone())?;
    let state = Gauss::state(&["x"], &[r(0)], &[vec![r(1)]])?;
    let read = Gauss::new(&["x"], &["value"], &[vec![r(3)]], &[r(0)], &[vec![r(1)]])?;
    check(state.clone(), read.clone())?;
    check(
        Mixed::from(&prior),
        Mixed::switch(&x, &[state.clone(), state])?,
    )?;
    let a = Program::lift("start", vec![], prior)?;
    let f = Program::lift("read", vec![x], law)?;
    let p = fork(&a, &f)?;
    let m = Model::from_program(&p, "fork")?;
    let q = Query::new(&[m.output("out0")?, m.output("out1")?], &[]);
    let b = Budget::default();
    let joint = m.compile(&q, b)?.run()?.0;
    assert_eq!(joint, p.compile(b)?.run()?.at(0));
    assert_eq!(joint, vec![r(1) / r(2), r(0), r(0), r(1) / r(2)]);
    Ok(())
}

#[test]
fn unordered_geometry_and_exact_conditioning() -> Res<()> {
    let b = Budget::default();
    let source = Gauss::state(
        &["size", "other"],
        &[r(2), r(3)],
        &[vec![r(4), r(2)], vec![r(2), r(3)]],
    )?;
    let read = Gauss::new(&["size"], &["hand"], &[vec![r(2)]], &[r(0)], &[vec![r(1)]])?;
    let spare = Gauss::state(&["spare"], &[r(0)], &[vec![r(1)]])?;
    let p = Program::named(
        &[],
        &[read.clone(), spare, source.clone()],
        &["hand", "other"],
    )?;
    let c = p.compile(b)?;
    assert!(!c.metrics().active.contains(&"block1".to_string()));
    let direct = source.onward(&read)?.only(&["hand", "other"])?;
    assert_eq!(c.run()?, direct);
    let observed = [("hand", r(5))];
    let targets = ["other"];
    let mut proof = c.given_proof(&observed, &targets)?;
    assert_eq!(
        p.verify_given(b, &observed, &targets, &proof)?,
        direct.given(&observed, &targets)?
    );
    assert!(p
        .verify_given(b, &[("hand", r(6))], &targets, &proof)
        .is_err());
    assert!(p
        .verify_given(
            Budget {
                operations: 400000,
                ..b
            },
            &observed,
            &targets,
            &proof
        )
        .is_err());
    proof["schedule"][0]["node"] = serde_json::json!(10);
    assert!(p.verify_given(b, &observed, &targets, &proof).is_err());
    assert!(Program::named(&[], &[read], &["hand"]).is_err());
    assert!(Program::named(&[], &[Gauss::identity(&["loop"])?], &[]).is_err());
    assert!(Program::named(&[], &[source.clone(), source], &[]).is_err());
    Ok(())
}
#[test]
fn equality_and_singular_evidence() -> Res<()> {
    let prior = Gauss::state(&["x"], &[r(0)], &[vec![r(1)]])?;
    let dup = prior
        .then(&Gauss::copy(&["x"])?)?
        .renamed(&[], &["x", "y"])?;
    let separate = prior.beside(&prior)?.renamed(&[], &["x", "y"])?;
    let diff = Gauss::new(
        &["x", "y"],
        &["d"],
        &[vec![r(1), r(-1)]],
        &[r(0)],
        &[vec![r(0)]],
    )?;
    let shared = dup.onward(&diff)?;
    let separate = separate.onward(&diff)?;
    assert_eq!(shared.given(&[("d", r(0))], &["x"])?.noise()[0][0], r(1));
    assert_eq!(
        separate.given(&[("d", r(0))], &["x"])?.noise()[0][0],
        r(1) / r(2)
    );
    assert!(shared.given(&[("d", r(1))], &["x"]).is_err());
    let mixed = Program::lift("shared", vec![], Mixed::from(&shared))?;
    assert!(mixed
        .compile(Budget::default())?
        .posterior(&[("d", r(0))], &["x"])
        .is_err());
    Ok(())
}
#[test]
fn bounded_frontiers() -> Res<()> {
    let b = Budget::default();
    let mut p = Program::closed();
    let mut x = p.push("origin", &[], Gauss::state(&["x"], &[r(0)], &[vec![r(1)]])?)?;
    let increment = Gauss::new(&["x"], &["x"], &[vec![r(1)]], &[r(1)], &[vec![r(1)]])?;
    for i in 0..512 {
        x = p.push(&format!("move{i}"), &[x], increment.clone())?
    }
    let q = p.select(&[x])?;
    let c = q.compile(b)?;
    assert_eq!(c.metrics().peak_coordinates, 1);
    assert_eq!(c.run()?.shift(), [r(512)]);
    assert_eq!(q.verify(b, &c.proof()?)?.noise()[0][0], r(513));
    let bit = Space::numbered("z", 2)?;
    let initial = Arrow::uniform(&bit)?;
    let mut choices = Program::closed();
    let mut z = choices.push("origin", &[], Mixed::from(&initial))?;
    let flip = Mixed::from(&Arrow::new(
        &bit,
        &bit,
        &[
            vec![r(1) / r(3), r(2) / r(3)],
            vec![r(2) / r(3), r(1) / r(3)],
        ],
    )?);
    let mut all = vec![];
    for i in 0..100 {
        z = choices.push(&format!("flip{i}"), &[z], flip.clone())?;
        all.push(z);
    }
    let emission = Mixed::switch(
        &bit,
        &[
            Gauss::state(&["x"], &[r(-1)], &[vec![r(1)]])?,
            Gauss::state(&["x"], &[r(1)], &[vec![r(1)]])?,
        ],
    )?;
    let y = choices.push("emit", &[z], emission)?;
    let local = choices.select(&[z, y])?;
    let plan = local.compile(b)?;
    assert_eq!(plan.run()?.arrow()?, initial);
    assert!(plan.metrics().branch_bound <= 4);
    assert!(choices.select(&all)?.compile(b).is_err());
    Ok(())
}

#[test]
fn independent_switches_that_really_expand_are_refused() -> Res<()> {
    use iprob::Part;
    let unit = Space::unit();
    let mut p = Program::closed();
    let mut x = p.push(
        "origin",
        &[],
        Mixed::from(&Gauss::state(&["x"], &[r(0)], &[vec![r(1)]])?),
    )?;
    let choice = |i| -> Res<Part> {
        Ok(Part {
            to: 0,
            chance: r(1) / r(2),
            numbers: Gauss::new(&["x"], &["x"], &[vec![r(2)]], &[r(i)], &[vec![r(0)]])?,
        })
    };
    let law = Mixed::new(
        &unit,
        &["x"],
        &unit,
        &["x"],
        &[vec![choice(0)?, choice(1)?]],
    )?;
    let start = x;
    for i in 0..30 {
        x = p.push(&format!("choice{i}"), &[x], law.clone())?
    }
    assert!(p.select(&[x])?.compile(Budget::default()).is_err());
    let query = p.select(&[start])?;
    let c = query.compile(Budget::default())?;
    assert_eq!(c.metrics().active, ["origin"]);
    assert_eq!(c.run()?.rows()[0].len(), 1);
    Ok(())
}

#[test]
fn posterior_preserves_multiple_explanations_for_one_label() -> Res<()> {
    let mode = Space::numbered("kind", 2)?;
    let mut p = Program::closed();
    let k = p.push("kind", &[], Mixed::from(&Arrow::uniform(&mode)?))?;
    let law = |mean| Gauss::state(&["value"], &[r(mean)], &[vec![r(1)]]);
    let v = p.push("value", &[k], Mixed::switch(&mode, &[law(2)?, law(-2)?])?)?;
    let y = p.push(
        "y",
        &[v],
        Mixed::from(&Gauss::new(
            &["value"],
            &["y"],
            &[vec![r(1)]],
            &[r(0)],
            &[vec![r(1)]],
        )?),
    )?;
    let q = p.select(&[v, y])?;
    let posterior = q
        .compile(Budget::default())?
        .posterior(&[("y", r(0))], &["value"])?;
    assert_eq!(posterior.probabilities.len(), 1);
    assert_eq!(posterior.components.len(), 2);
    let mut means = vec![];
    for part in posterior.components {
        assert!(part.mass.low <= r(1) / r(2) && part.mass.high >= r(1) / r(2));
        means.push(part.conditional.shift()[0].clone());
    }
    means.sort();
    assert_eq!(means, vec![r(-1), r(1)]);
    Ok(())
}
