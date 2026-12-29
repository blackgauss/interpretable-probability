//! Different kinds of models, asked the same questions about the same table.
//!
//! ```bash
//! cargo run --release --example side_by_side
//! ```

use iprob::{check, rat_f64, rat_int, unseen, Arrow, Counts, HiddenClass, Logistic, ModelClass, Rational, Result, Space};

fn main() -> Result<()> {
    // Who was admitted, from the example `berkeley`, given sex and department.
    let sex = Space::new("sex", &["man", "woman"])?;
    let department = Space::new("department", &["A", "B", "C", "D", "E", "F"])?;
    let admission = Space::new("admission", &["yes", "no"])?;
    #[rustfmt::skip]
    let people = [
        [512, 313], [353, 207], [120, 205], [138, 279], [53, 138], [22, 351], // men, from A to F
        [ 89,  19], [ 17,   8], [202, 391], [131, 244], [94, 299], [24, 317], // women
    ];
    let seen = Counts::new(&sex.times(&department), &admission, &people.map(|row| row.to_vec()))?;

    let half = Rational::new(1.into(), 2.into());
    let shape = |from: &[&str]| {
        ModelClass::new().with(&sex, &[])?.with(&department, &["sex"])?.with(&admission, from)
    };
    let (by_department, by_both) = (shape(&["department"])?, shape(&["sex", "department"])?);
    let groups = |n| HiddenClass::mixture(&Space::numbered("group", n)?, &[sex.clone(), department.clone(), admission.clone()]);
    let (two, four) = (groups(2)?, groups(4)?);

    // A model is any function from counts to an arrow, so it takes a few lines to add one:
    // only women who apply to department A are different from the others there.
    let one_exception = |counts: &Counts| {
        let rate = |rows: &[usize]| {
            let sum = |y: usize| rows.iter().map(|&x| counts.rows()[x][y]).sum::<u64>();
            let yes = (rat_int(sum(0) as i64) + &half) / rat_int(sum(0) as i64 + sum(1) as i64 + 1);
            vec![yes.clone(), rat_int(1) - yes]
        };
        let row = |x: usize| if x % 6 == 0 { rate(&[x]) } else { rate(&[x % 6, x % 6 + 6]) };
        Arrow::new(counts.source(), counts.target(), &(0..12).map(row).collect::<Vec<_>>())
    };

    type Learn<'a> = Box<dyn Fn(&Counts) -> Result<Arrow> + Sync + 'a>;
    let models: Vec<(&str, Learn)> = vec![
        ("diagram: department only", Box::new(|c| by_department.predict(c, &half))),
        ("diagram: sex and department", Box::new(|c| by_both.predict(c, &half))),
        ("weights: sex + department", Box::new(|c| Logistic::predict(c, 0.0))),
        ("2 hidden groups", Box::new(|c| two.predict(c, &half, 5, 1))),
        ("4 hidden groups", Box::new(|c| four.predict(c, &half, 5, 1))),
        ("own: sex matters in A only", Box::new(one_exception)),
    ];
    println!("{:<28}  {:>8}  {:>6}  {:>10}", "", "misfit", "luck", "new person");
    for (name, learn) in &models {
        let found = check(learn, &seen, 399, 1)?;
        println!("{name:<28}  {:>8.5}  {:>6.3}  {:>10.5}", found.misfit.value(), rat_f64(&found.luck), unseen(learn, &seen)?.value());
    }
    println!("\nThe last one was made up after looking at the table, which flatters it.");

    println!("\nWhere the weights fail, and how often luck gives as much:\n");
    print!("{}", check(&models[2].1, &seen, 399, 1)?.describe());
    Ok(())
}
