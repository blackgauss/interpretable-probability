use iprob::{rat_int as r, Arrow, Rational as Q, Space};
use iprob_models::{Budget, Model, Query, Res};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
fn pair(n: i64, d: i64) -> Vec<Q> {
    vec![r(d - n) / r(d), r(n) / r(d)]
}
fn bit() -> Space {
    Space::numbered("bit", 2).unwrap()
}
fn law(m: &Model, t: &[&str], e: &[(&str, &str)]) -> Res<Vec<Q>> {
    let q = Query::new(t, e);
    let b = Budget::default();
    let native = m.direct(&q, b)?;
    assert_eq!(m.compile(&q, b)?.run()?.0, native);
    Ok(native)
}
fn sensor() -> Res<Arrow> {
    Ok(Arrow::new(&bit(), &bit(), &[pair(1, 5), pair(4, 5)])?)
}
#[test]
fn dependence() -> Res<()> {
    let mut m = Model::new();
    let s = bit();
    for h in ["h", "fresh"] {
        m.add(h, &[], &Arrow::state(&s, &pair(1, 3))?, "same parameter")?
    }
    for n in ["a", "b"] {
        m.add(n, &["h"], &Arrow::identity(&s)?, "copy")?
    }
    let same = law(&m, &["a", "b"], &[])?;
    let fresh = law(&m, &["a", "fresh"], &[])?;
    assert_eq!(&same[0] + &same[3], r(1));
    assert_eq!(same[3], r(1) / r(3));
    assert_eq!(&fresh[0] + &fresh[3], r(5) / r(9));
    assert_eq!(fresh[3], r(1) / r(9));
    for n in ["y", "z"] {
        m.add(n, &["h"], &sensor()?, "noisy")?
    }
    let y = law(&m, &["y"], &[])?;
    assert_eq!(y, pair(2, 5));
    assert_eq!(sensor()?.at(0), pair(1, 5));
    assert_eq!(law(&m, &["y", "z"], &[])?[3], r(6) / r(25));
    assert_eq!(&y[1] * &y[1], r(4) / r(25));
    Ok(())
}
#[test]
fn duplicated_reports() -> Res<()> {
    let mut m = Model::new();
    m.add("h", &[], &Arrow::uniform(&bit())?, "fair")?;
    for n in ["x", "y"] {
        m.add(n, &["h"], &sensor()?, "independent errors given h")?
    }
    m.add("copy", &["x"], &Arrow::identity(&bit())?, "same report")?;
    m.add(
        "null",
        &["h"],
        &Arrow::new(&bit(), &bit(), &[pair(1, 2), pair(1, 2)])?,
        "uninformative",
    )?;
    let x = ("x", "1");
    let y = ("y", "1");
    for (e, answer) in [
        (vec![x], pair(4, 5)),
        (vec![x, y], pair(16, 17)),
        (vec![y, x], pair(16, 17)),
        (vec![x, ("y", "0")], pair(1, 2)),
        (vec![x, ("copy", "1")], pair(4, 5)),
        (vec![("null", "1")], pair(1, 2)),
    ] {
        assert_eq!(law(&m, &["h"], &e)?, answer);
    }
    let q = Query::new(&["h"], &[x, ("copy", "0")]);
    let b = Budget::default();
    assert!(m.direct(&q, b).is_err());
    assert!(m.compile(&q, b)?.run().is_err());
    Ok(())
}
#[test]
fn exhaustive_random_oracle() -> Res<()> {
    let mut rng = ChaCha8Rng::seed_from_u64(177);
    let s = bit();
    for _ in 0..24 {
        let mut m = Model::new();
        let mut oracle = vec![r(1); 64];
        let names = ["a", "b", "c", "d", "e", "f"];
        for (i, n) in names.iter().enumerate() {
            let p: Vec<_> = (0..i).filter(|_| rng.random_bool(0.55)).take(3).collect();
            let source = p.iter().fold(Space::unit(), |t, _| t.times(&s));
            let rows: Vec<_> = (0..source.size())
                .map(|_| pair(rng.random_range(1..10), 10))
                .collect();
            m.add(
                n,
                &p.iter().map(|&j| names[j]).collect::<Vec<_>>(),
                &Arrow::new(&source, &s, &rows)?,
                "seed 177",
            )?;
            for (k, v) in oracle.iter_mut().enumerate() {
                let idx = p.iter().fold(0, |z, &j| 2 * z + ((k >> j) & 1));
                *v *= &rows[idx][(k >> i) & 1];
            }
        }
        let mut expected = vec![r(0); 4];
        for (k, v) in oracle.into_iter().enumerate() {
            if k & 8 != 0 {
                expected[2 * ((k >> 5) & 1) + (k & 1)] += v
            }
        }
        let total: Q = expected.iter().sum();
        for x in &mut expected {
            *x /= &total
        }
        assert_eq!(law(&m, &["f", "a"], &[("d", "1")])?, expected);
    }
    Ok(())
}
#[test]
fn reassociate_rename_and_flatten() -> Res<()> {
    let s = bit();
    let a = sensor()?;
    let flip = Arrow::function(&s, &s, |i| 1 - i)?;
    let prior = Arrow::state(&s, &pair(1, 3))?;
    let expected = prior.then(&a.then(&flip)?)?;
    assert_eq!(prior.then(&a)?.then(&flip)?.at(0), expected.at(0));
    let mut part = Model::new();
    part.input(&s)?;
    part.add("y", &["bit"], &a, "channel")?;
    part.add("result", &["y"], &flip, "flip")?;
    part.expose("out", "result")?;
    let mut m = Model::new();
    m.add("start", &[], &prior, "prior")?;
    m.include("inner", &part, &[("bit", "start")])?;
    m.add("flat", &["start"], &a.then(&flip)?, "collapsed")?;
    for name in [m.output("inner.out")?, "flat"] {
        assert_eq!(law(&m, &[name], &[])?, expected.at(0))
    }
    let single = Query::new(&["start"], &[]);
    let mut standalone = Model::new();
    standalone.add("start", &[], &prior, "prior")?;
    let b = Budget::default();
    assert!(iprob_compiler::certify(&standalone.packet()?).is_err());
    let proof = standalone.compile(&single, b)?.proof()?;
    assert_eq!(
        standalone.verify(&single, b, &proof)?,
        law(&m, &["start"], &[])?
    );
    Ok(())
}
