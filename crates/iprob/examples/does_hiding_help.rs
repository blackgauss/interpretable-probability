//! Does something that nobody sees help to predict, or does it only fit this sample better?
//!
//! ```bash
//! cargo run --release --example does_hiding_help
//! ```

use iprob::{rat_f64, Counts, Diagram, HiddenClass, ModelClass, Rational, Result, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Print how far some classes are from the counts, and how well they do on a new draw.
fn show(variables: &[Space], counts: &[u64], classes: &[(&str, ModelClass)], groups: &[usize]) -> Result<()> {
    let seen = &Counts::drawn(&variables.iter().fold(Space::unit(), |all, v| all.times(v)), counts)?;
    let (data, half) = (seen.frequencies()?, Rational::new(1.into(), 2.into()));
    println!("{:<30}  {:>10}  {:>9}  {:>8}", "", "parameters", "distance", "new draw");
    for (name, class) in classes {
        let (gap, unseen) = (class.gap(&data)?.total().value(), class.unseen(seen, &half)?.value());
        println!("{name:<30}  {:>10}  {gap:>9.4}  {unseen:>8.4}", class.parameters());
    }
    for &n in groups {
        let class = HiddenClass::mixture(&Space::numbered("group", n)?, variables)?;
        let (gap, unseen) = (class.gap(&data, 10, 1)?.bits.value(), class.unseen(seen, &half, 10, 1)?);
        println!("{:<30}  {:>10}  {gap:>9.4}  {unseen:>8.4}", format!("{n} hidden groups"), class.class().parameters());
    }
    Ok(())
}

fn main() -> Result<()> {
    println!("Made up: 300 patients, five signs, and two diseases that nobody knows of\n");
    let yes = |p: i64| vec![Rational::new(p.into(), 100.into()), Rational::new((100 - p).into(), 100.into())];
    let two = |name| Space::new(name, &["yes", "no"]);
    let names = ["fever", "cough", "rash", "headache", "nausea"];
    let mut truth = Diagram::new().with(&two("disease")?, &[], &[yes(30)])?;
    for (name, (a, b)) in names.iter().zip([(90, 20), (80, 10), (70, 30), (60, 20), (20, 50)]) {
        truth = truth.with(&two(name)?, &["disease"], &[yes(a), yes(b)])?;
    }
    let signs = truth.joint(&names)?;
    let chances: Vec<f64> = signs.at(0).iter().map(rat_f64).collect();
    let g = &mut ChaCha8Rng::seed_from_u64(1);
    let mut patients = vec![0; chances.len()];
    for _ in 0..300 {
        let mut u = g.random::<f64>();
        patients[chances.iter().position(|p| { u -= p; u < 0.0 }).unwrap_or(0)] += 1;
    }
    let linked = |all: bool| {
        names.iter().enumerate().try_fold(ModelClass::new(), |class, (k, name)| {
            class.with(&two(name)?, if all { &names[..k] } else { &[] })
        })
    };
    let spaces = names.iter().map(|n| two(n)).collect::<Result<Vec<_>>>()?;
    show(&spaces, &patients, &[("no links", linked(false)?), ("all links", linked(true)?)], &[2, 3])?;

    println!("\nReal: the admissions of the example `berkeley`\n");
    let sex = Space::new("sex", &["man", "woman"])?;
    let department = Space::new("department", &["A", "B", "C", "D", "E", "F"])?;
    let admission = Space::new("admission", &["yes", "no"])?;
    #[rustfmt::skip]
    let people = [
        512, 313,  353, 207,  120, 205,  138, 279,  53, 138,  22, 351, // men, from A to F
         89,  19,   17,   8,  202, 391,  131, 244,  94, 299,  24, 317, // women
    ];
    let shape = |department_from: &[&str], admission_from: &[&str]| {
        ModelClass::new().with(&sex, &[])?.with(&department, department_from)?.with(&admission, admission_from)
    };
    let classes = [
        ("no links", shape(&[], &[])?),
        ("sex -> department -> admission", shape(&["sex"], &["department"])?),
        ("all links", shape(&["sex"], &["sex", "department"])?),
    ];
    show(&[sex.clone(), department.clone(), admission.clone()], &people, &classes, &[2, 3, 4])?;

    println!("\nThe distances of hidden groups are upper limits: a search found them.");
    Ok(())
}
