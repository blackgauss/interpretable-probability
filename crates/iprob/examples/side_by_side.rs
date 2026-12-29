//! Different kinds of models, asked the same questions about the same table.
//!
//! ```bash
//! cargo run --release --example side_by_side
//! ```

use iprob::{check, rat_f64, rat_int, unseen, Arrow, Counts, HiddenClass, Logistic, ModelClass, Rational, Result, Space};

fn main() -> Result<()> {
    // For whom a treatment worked, from the example `kidney_stones`, given the size of the
    // stones and the treatment.
    let stones = Space::new("stones", &["small", "large"])?;
    let treatment = Space::new("treatment", &["A", "B"])?;
    let result = Space::new("result", &["worked", "failed"])?;
    let patients = [[81, 6], [234, 36], [192, 71], [55, 25]]; // small with A and B, then large
    let seen = Counts::new(&stones.times(&treatment), &result, &patients.map(|row| row.to_vec()))?;

    let none = rat_int(0); // no extra counts, as nothing here is rare
    let shape = |from: &[&str]| {
        ModelClass::new().with(&stones, &[])?.with(&treatment, &["stones"])?.with(&result, from)
    };
    let shapes = [shape(&[])?, shape(&["treatment"])?, shape(&["stones"])?, shape(&["stones", "treatment"])?];
    let two = HiddenClass::mixture(&Space::numbered("group", 2)?, &[stones.clone(), treatment.clone(), result.clone()])?;

    // A model is any function from counts to an arrow, so it takes a few lines to add one:
    // only the small stones that got treatment A are different from the others.
    let one_exception = |counts: &Counts| {
        let rate = |rows: &[usize]| {
            let sum = |y: usize| rows.iter().map(|&x| counts.rows()[x][y]).sum::<u64>();
            let yes = Rational::new(sum(0).into(), (sum(0) + sum(1)).into());
            vec![yes.clone(), rat_int(1) - yes]
        };
        let others = rate(&[1, 2, 3]);
        Arrow::new(counts.source(), counts.target(), &[rate(&[0]), others.clone(), others.clone(), others])
    };

    type Learn<'a> = Box<dyn Fn(&Counts) -> Result<Arrow> + Sync + 'a>;
    let models: Vec<(&str, Learn)> = vec![
        ("diagram: nothing matters", Box::new(|c| shapes[0].predict(c, &none))),
        ("diagram: treatment", Box::new(|c| shapes[1].predict(c, &none))),
        ("diagram: size", Box::new(|c| shapes[2].predict(c, &none))),
        ("diagram: size and treatment", Box::new(|c| shapes[3].predict(c, &none))),
        ("weights: size + treatment", Box::new(|c| Logistic::predict(c, 0.0))),
        ("2 hidden groups", Box::new(|c| two.predict(c, &none, 10, 1))),
        ("own: small with A stand out", Box::new(one_exception)),
    ];
    println!("{:<28}  {:>8}  {:>6}  {:>11}", "", "misfit", "luck", "new patient");
    for (name, learn) in &models {
        let found = check(learn, &seen, 999, 1)?;
        println!("{name:<28}  {:>8.5}  {:>6.3}  {:>11.5}", found.misfit.value(), rat_f64(&found.luck), unseen(learn, &seen)?.value());
    }

    println!("\nWhere a model with only the treatment fails, and how often luck gives as much:\n");
    print!("{}", check(&models[1].1, &seen, 999, 1)?.describe());
    Ok(())
}
