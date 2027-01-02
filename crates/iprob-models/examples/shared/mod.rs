//! Disjoint-stage binary learners. No model-selection call sees test labels.
use iprob::{rat_f64, rat_int as r, Counts, Rational as Q, Space};
use iprob_data::{Dataset, Order};
use iprob_learning::{Config, Model, Task};
use iprob_models::{
    learning::{check_stages, fit_head, select},
    Res,
};
use std::collections::BTreeMap;

pub struct Sample {
    pub day: usize,
    pub key: usize,
    pub features: Vec<Q>,
    pub y: usize,
    pub reference: Option<(Q, Q)>,
}
fn settings(depth: usize) -> Config {
    Config {
        max_depth: depth,
        prior_weight: 2,
        ..Default::default()
    }
}
fn column<T: Clone>(v: &[T], ids: &[usize]) -> Vec<T> {
    ids.iter().map(|&i| v[i].clone()).collect()
}
fn report(name: &str, ids: &[usize], p: &[Q], d: &[Sample]) {
    let (mut b, mut l) = (0., 0.);
    let mut bins = [0.; 10];
    for &i in ids {
        let q = rat_f64(&p[i]);
        let y = d[i].y as f64;
        b += (q - y).powi(2);
        bins[((10. * q) as usize).min(9)] += q - y;
        let prob = if y == 1. { q } else { 1. - q };
        l -= prob.clamp(1e-9, 1. - 1e-9).ln();
    }
    let n = ids.len() as f64;
    println!(
        "{name} n={} brier={:.6} log={:.6} calibration={:.6}",
        ids.len(),
        b / n,
        l / n,
        bins.iter().map(|x| x.abs()).sum::<f64>() / n
    )
}
pub fn experiment(d: &[Sample], sizes: [usize; 4]) -> Res<()> {
    let [a, b, c, v] = sizes;
    let dates: Vec<_> = d.iter().map(|r| r.day).collect();
    let table = Dataset::new(
        vec!["day".into()],
        dates.iter().map(|i| vec![i.to_string()]).collect(),
    )?;
    let split = table.split(Order::Time("day"), a + b + c, v)?;
    let stages = [
        split.train[..a].to_vec(),
        split.train[a..a + b].to_vec(),
        split.train[a + b..].to_vec(),
        split.validation,
        split.test,
    ];
    check_stages(&stages, &dates, &dates)?;
    let [initial, stack, deeper, val, test] = &stages;
    let weights = table.view(initial)?.weights(None)?;
    let labels: Vec<_> = d.iter().map(|x| r(x.y as i64)).collect();
    let mut count = BTreeMap::new();
    for &i in initial {
        count.entry(d[i].key).or_insert([1u64; 2])[d[i].y] += 2;
    }
    let mut rates = BTreeMap::new();
    let outcome = Space::numbered("outcome", 2)?;
    for (key, counts) in count {
        rates.insert(
            key,
            Counts::drawn(&outcome, &counts)?.frequencies()?.at(0)[1].clone(),
        );
    }
    let first: Vec<_> = d
        .iter()
        .map(|s| rates.get(&s.key).cloned().unwrap_or(r(1) / r(2)))
        .collect();
    let tree = |flat: bool| -> Res<Vec<Q>> {
        let x: Vec<_> = d
            .iter()
            .map(|s| {
                let mut x = s.features.clone();
                if flat {
                    x.push(r(s.key as i64));
                }
                x
            })
            .collect();
        let m = Model::fit_weighted(
            (0..x[0].len()).map(|i| format!("f{i}")).collect(),
            &column(&x, initial),
            &column(&labels, initial),
            Some(&weights),
            None,
            Task::Classification(2),
            settings(4),
        )?;
        x.iter().map(|row| Ok(m.predict(row)?[1].clone())).collect()
    };
    let second = tree(false)?;
    let flat = tree(true)?;
    let mut average = vec![];
    let mut route = vec![];
    let mut soft = vec![];
    let mut hard = vec![];
    for (p, q) in first.iter().zip(&second) {
        average.push((p + q) / r(2));
        let confidence = |p: &Q| p.clone().max(r(1) - p);
        route.push(if confidence(p) >= confidence(q) { p } else { q }.clone());
        soft.push(vec![p.clone(), q.clone()]);
        hard.push(
            vec![p, q]
                .into_iter()
                .map(|u| r(i64::from(u * r(2) > r(1))))
                .collect(),
        );
    }
    let head = |x: &[Vec<Q>], ids: &[usize]| -> Res<(Vec<Q>, Model)> {
        let m = fit_head(
            (0..x[0].len()).map(|i| format!("p{i}")).collect(),
            &column(x, ids),
            &column(&labels, ids),
            Some(&table.view(ids)?.weights(None)?),
            settings(3),
        )?;
        let predictions = x
            .iter()
            .map(|row| Ok(m.predict(row)?[1].clone()))
            .collect::<Res<Vec<_>>>()?;
        Ok((predictions, m))
    };
    let (h, _) = head(&hard, stack)?;
    let (s, first_head) = head(&soft, stack)?;
    for (row, p) in soft.iter_mut().zip(&s) {
        row.push(p.clone());
    }
    let (deep, last_head) = head(&soft, deeper)?;
    let constant = column(&labels, initial).iter().sum::<Q>() / r(a as i64);
    let candidates = [
        ("constant", vec![constant; d.len()]),
        ("counts", first),
        ("tree", second),
        ("flat", flat),
        ("average", average),
        ("route", route),
        ("hard", h),
        ("soft", s),
        ("deeper", deep),
    ];
    let predictions: Vec<_> = candidates.iter().map(|(_, p)| column(p, val)).collect();
    let borrowed: Vec<_> = candidates
        .iter()
        .zip(&predictions)
        .map(|((n, _), p)| (*n, p.as_slice()))
        .collect();
    let selection = select(
        &borrowed,
        &column(&labels, val),
        Some(&table.view(val)?.weights(None)?),
        &(r(1) / r(500)),
    )?;
    let (chosen, p) = &candidates[selection.chosen];
    println!(
        "selected {chosen} validation={:?}",
        selection
            .scores
            .iter()
            .map(|(name, q, why)| (name, rat_f64(q), why))
            .collect::<Vec<_>>()
    );
    for (name, v) in &candidates {
        report(name, test, v, d);
    }
    report("selected", test, p, d);
    let i = test[0];
    println!(
        "row {} views {:?}, selected {chosen} p={} observed {}",
        i, soft[i], p[i], d[i].y
    );
    if d[0].reference.is_some() {
        let opposite: Vec<_> = test
            .iter()
            .copied()
            .filter(|&i| r(d[i].key as i64) != d[i].features[0])
            .collect();
        for (name, f) in [("oracle", true), ("double", false)] {
            let probs: Vec<_> = d
                .iter()
                .map(|x| {
                    let v = x.reference.as_ref().unwrap();
                    if f { &v.0 } else { &v.1 }.clone()
                })
                .collect();
            report(name, test, &probs, d);
            report(&format!("{name}-conflict"), &opposite, &probs, d);
        }
    } else {
        worked_pair(&first_head, &last_head, &soft, &test[..2])?;
        for (j, block) in test.chunks(42).enumerate() {
            report(&format!("block{j}"), block, p, d);
        }
    }
    Ok(())
}

// Freeze the two calibration stages on the first two held-out feature
// vectors. The feature p2 is the first tree's probability, never its draw.
// Check that feature itself and the resulting forecast in separate queries.
fn worked_pair(first: &Model, last: &Model, features: &[Vec<Q>], ids: &[usize]) -> Res<()> {
    use iprob_models::{adapters, Budget, Model as Graph, Query};
    let row = Space::new("day", &["earlier", "later"])?;
    let mut graph = Graph::new();
    graph.input(&row)?;
    for (name, tree) in [("stack", first), ("deeper", last)] {
        let mut support = vec![];
        let mut wiring = vec![];
        for (j, feature) in tree.names().iter().enumerate() {
            support.push((
                Space::new(feature, &["earlier", "later"])?,
                ids.iter().map(|&i| features[i][j].clone()).collect(),
            ));
            wiring.push((feature.as_str(), "day"));
        }
        let m = adapters::classifier(tree, &support)?;
        graph.include(name, &m, &wiring)?;
        graph.expose(name, &format!("{name}.{}", m.output("prediction")?))?;
    }
    let frozen = Graph::load(&graph.save()?)?;
    for (&i, label) in ids.iter().zip(["earlier", "later"]) {
        let g = frozen.bind(&[("day", label)])?;
        for (name, expected) in [
            ("stack", features[i][2].clone()),
            ("deeper", last.predict(&features[i])?[1].clone()),
        ] {
            let q = Query::new(&[frozen.output(name)?], &[]);
            let budget = Budget::default();
            let plan = g.compile(&q, budget)?;
            let (law, _) = plan.run()?;
            assert_eq!(g.verify(&q, budget, &plan.proof()?)?, law);
            assert_eq!(law[1], expected);
            println!("checked {label} {name}: p={expected}");
        }
    }
    Ok(())
}
