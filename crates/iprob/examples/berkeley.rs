//! One real table through every question: what a model can say, which version of it is
//! nearest, how far off that is and where, whether that is luck, and how well it predicts.
//!
//! The 4,526 people who applied to the six largest graduate departments at Berkeley for
//! the fall of 1973, by sex, department and whether they were admitted. Published by
//! Bickel, Hammel and O'Connell, "Sex Bias in Graduate Admissions: Data from Berkeley",
//! Science 187 (1975).
//!
//! ```bash
//! cargo run --release --example berkeley
//! ```

use iprob::{fisher, rat_f64, Counts, Independence, ModelClass, Rational, Result, Space};

fn main() -> Result<()> {
    let sex = Space::new("sex", &["man", "woman"])?;
    let department = Space::new("department", &["A", "B", "C", "D", "E", "F"])?;
    let admission = Space::new("admission", &["yes", "no"])?;
    #[rustfmt::skip]
    let people = [
        512, 313,  353, 207,  120, 205,  138, 279,  53, 138,  22, 351, // men, from A to F
         89,  19,   17,   8,  202, 391,  131, 244,  94, 299,  24, 317, // women
    ];
    let seen = Counts::drawn(&sex.times(&department).times(&admission), &people)?;
    let (half, miss) = (Rational::new(1.into(), 2.into()), Rational::new(1.into(), 20.into()));
    let percent = |x: &Rational| 100.0 * rat_f64(x);

    println!("1. Only sex and admission, as if sex made no difference\n");
    let blind = ModelClass::new().with(&sex, &[])?.with(&admission, &[])?;
    let linked = ModelClass::new().with(&sex, &[])?.with(&admission, &["sex"])?;
    let rates = linked.fit(&seen.frequencies()?)?.conditional(&["sex"], &["admission"])?.arrow;
    println!("Admitted: {:.1}% of the men, {:.1}% of the women", percent(&rates.at(0)[0]), percent(&rates.at(1)[0]));
    println!("{}", blind.test(&seen, 9_999, 1)?.describe());

    println!("2. With the department: three shapes\n");
    let shape = |department_from: &[&str], admission_from: &[&str]| {
        ModelClass::new().with(&sex, &[])?.with(&department, department_from)?.with(&admission, admission_from)
    };
    let shapes = [
        ("nothing depends on sex", shape(&[], &["department"])?),
        ("sex -> department -> admission", shape(&["sex"], &["department"])?),
        ("and sex -> admission", shape(&["sex"], &["sex", "department"])?),
    ];
    for (name, class) in &shapes {
        let test = class.test(&seen, 9_999, 1)?;
        println!("{name}: {}  ruled out: {}", test.describe(), test.ruled_out(&miss).len());
        println!("  a person it has not seen takes {:.4}\n", class.unseen(&seen, &half)?);
    }

    println!("3. Where the direct link is\n");
    println!("{:>10}  {:>5}  {:>5}  {:>7}  {:>8}", "department", "men", "women", "bits", "luck");
    let claim = Independence { a: "admission".into(), b: "sex".into(), given: vec!["department".into()] };
    for (case, bits) in claim.cases(&seen.frequencies()?)? {
        let d = department.point(&case[0])?;
        let row = |s: usize| people[(s * department.size() + d) * 2..][..2].to_vec();
        let here = Counts::new(&sex, &admission, &[row(0), row(1)])?;
        let rates = here.frequencies()?;
        let luck = rat_f64(&fisher(&here)?);
        println!("{:>10}  {:>4.0}%  {:>4.0}%  {:>7.4}  {luck:>8.5}", case[0], percent(&rates.at(0)[0]), percent(&rates.at(1)[0]), bits.value());
    }

    println!("\n4. If the full model were the truth, how many people would it take to predict better?\n");
    let truth = shapes[2].1.fit(&seen.frequencies()?)?.joint(&["sex", "department", "admission"])?;
    println!("{:>7}  {:>15}  {:>9}", "people", "department only", "all links");
    for n in [300, 1000, 3000, 10_000] {
        let short = |class: &ModelClass| Ok(class.shortfall(&truth, n, &half)?.total());
        println!("{n:>7}  {:>15.5}  {:>9.5}", short(&shapes[1].1)?, short(&shapes[2].1)?);
    }
    Ok(())
}
