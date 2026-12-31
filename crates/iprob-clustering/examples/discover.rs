//! Combine an unsupervised partition with a separately trained classifier.
use iprob::{rat_int as r, Space};
use iprob_clustering::{Cluster, Config};
use iprob_learning::{Config as Learning, Model, Task};

fn main() -> Result<(), String> {
    let rows: Vec<_> = (0..12).map(|i| vec![r(i % 6 + 100 * (i / 6))]).collect();
    let points = rows.iter().map(|x| vec![iprob::rat_f64(&x[0])]).collect();
    let weights = (1..=12).map(|i| r(i) / r(3)).collect();
    let mut fit = Cluster::fit(
        points,
        Some(weights),
        Config {
            k: 3,
            ..Config::default()
        },
    )?;
    assert_eq!(fit.masses(), [r(7), r(19)]);
    assert!(fit.filtration(0)?.increasing());
    let space = Space::numbered("observations", rows.len()).map_err(|e| e.to_string())?;

    // The classifier sees other rows. Its predicted laws supply a question
    // about the groups. The predictions never enter the geometry search.
    let train: Vec<_> = (0..40).map(|i| vec![r(10 + i * 2)]).collect();
    let labels: Vec<_> = (0..40).map(|i| r(i / 20)).collect();
    let model = Model::fit(
        vec!["x".into()],
        &train,
        &labels,
        None,
        Task::Classification(2),
        Learning {
            max_depth: 1,
            ..Learning::default()
        },
    )?;
    let leaves = model.information(&space, &rows)?;
    let common = fit.compose(&leaves, false)?;
    assert_eq!(common.groups(), 2);
    let laws = rows
        .iter()
        .map(|x| model.predict(x))
        .collect::<Result<Vec<_>, _>>()?;
    let payoff = [vec![r(1), r(0)], vec![r(0), r(1)]];
    let gain = fit.evaluate(&laws, &payoff)?.gain;
    println!(
        "{} shared groups, gain {gain} under classifier laws",
        common.groups()
    );
    assert!(gain > r(0));
    let choice = fit.selected().name.clone();
    fit.simplify("trivial")?;
    assert_eq!(fit.evaluate(&laws, &payoff)?.gain, r(0));
    fit.select(&choice)?;
    assert_eq!(fit.predict(&[vec![101.5]])?, [1]);
    Ok(())
}
