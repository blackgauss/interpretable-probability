//! Compare different observations on one finite population. See decisions.md.
#[path = "support/geometry.rs"]
mod geometry;

use geometry::components;
use iprob::{Information, Space};
use iprob_learning::{evaluation::evaluate, Config, Model, Task};
use iprob_train::rat_usize as r;

fn main() -> Result<(), String> {
    let x = [0, 1, 10, 11, 20, 21];
    let space = Space::numbered("row", x.len()).unwrap();
    let points = x.map(|i| [i as f64, 0.]);
    let geometric = components(&space, &points, 1);
    let tree = Model::fit(
        vec!["x".into()],
        &[vec![r(0)], vec![r(22)]],
        &[r(0), r(1)],
        None,
        Task::Classification(2),
        Config {
            max_depth: 1,
            min_leaf: 1,
            ..Config::default()
        },
    )?;
    let split = tree.information(&space, &x.map(|i| vec![r(i)]))?;
    let weights = [1, 2, 2, 1, 1, 2].map(r);
    let accuracy = [vec![r(1), r(0)], vec![r(0), r(1)]];
    let parts = [
        ("trivial", Information::nothing(&space)),
        ("tree", split),
        ("neighbors", geometric),
    ];
    for (case, ys) in [("signal", [0, 0, 1, 1, 0, 0]), ("null", [0; 6])] {
        let laws = ys.map(|y| vec![r(1 - y), r(y)]);
        for (name, part) in &parts {
            let decision = evaluate(part, &laws, Some(&weights), &accuracy)?;
            let report = decision.explanation();
            let masses = report["groups"]
                .as_array()
                .unwrap()
                .iter()
                .map(|g| g["mass"].as_str().unwrap())
                .collect::<Vec<_>>();
            println!("{case} {name} groups={} masses={masses:?} value={} gain={} brier_reduction={} joint_cells={}",part.groups(),report["value"],decision.gain,decision.brier_reduction,2*part.groups());
            let expected = if case == "signal" && *name == "neighbors" {
                r(1) / r(3)
            } else {
                r(0)
            };
            assert_eq!(decision.gain, expected);
        }
    }
    Ok(())
}
