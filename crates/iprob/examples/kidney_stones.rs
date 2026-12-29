//! One real table through every question: what a model can say, which version of it is
//! nearest, how far off that is and where, whether that is luck, and how well it predicts.
//!
//! 700 patients with kidney stones, by the size of the stones, the treatment and whether it
//! worked. Treatment A is open surgery, and B is done through a small puncture. Published by
//! Charig, Webb, Payne and Wickham, "Comparison of treatment of renal calculi", British
//! Medical Journal 292 (1986), and split like this by Julious and Mullee, "Confounding and
//! Simpson's paradox", BMJ 309 (1994).
//!
//! ```bash
//! cargo run --release --example kidney_stones
//! ```

use iprob::{adjust, adjusted_effect, rat_f64, rat_int, Counts, Independence, ModelClass, Rational, Result, Space};

fn main() -> Result<()> {
    let stones = Space::new("stones", &["small", "large"])?;
    let treatment = Space::new("treatment", &["A", "B"])?;
    let result = Space::new("result", &["worked", "failed"])?;
    #[rustfmt::skip]
    let patients = [
         81,  6,  234, 36, // small stones: A, B
        192, 71,   55, 25, // large stones
    ];
    let seen = Counts::drawn(&stones.times(&treatment).times(&result), &patients)?;
    let data = seen.frequencies()?;
    let (half, miss) = (Rational::new(1.into(), 2.into()), Rational::new(1.into(), 20.into()));
    let percent = |x: &Rational| 100.0 * rat_f64(x);

    println!("1. Only treatment and result, as if the treatment made no difference\n");
    let blind = ModelClass::new().with(&treatment, &[])?.with(&result, &[])?;
    let linked = ModelClass::new().with(&treatment, &[])?.with(&result, &["treatment"])?;
    let rates = linked.fit(&data)?.conditional(&["treatment"], &["result"])?.arrow;
    println!("It worked for {:.1}% with A and {:.1}% with B", percent(&rates.at(0)[0]), percent(&rates.at(1)[0]));
    println!("{}", blind.test(&seen, 9_999, 1)?.describe());

    println!("2. With the size of the stones: three shapes\n");
    let shape = |treatment_from: &[&str], result_from: &[&str]| {
        ModelClass::new().with(&stones, &[])?.with(&treatment, treatment_from)?.with(&result, result_from)
    };
    let shapes = [
        ("the size does not matter", shape(&[], &["treatment"])?),
        ("treatment <- stones -> result", shape(&["stones"], &["stones"])?),
        ("and treatment -> result", shape(&["stones"], &["stones", "treatment"])?),
    ];
    for (name, class) in &shapes {
        let test = class.test(&seen, 9_999, 1)?;
        println!("{name}: {}  ruled out: {}", test.describe(), test.ruled_out(&miss).len());
        println!("  a patient it has not seen takes {:.4}\n", class.unseen(&seen, &half)?);
    }

    println!("3. Treatment A against B, for stones of the same size\n");
    let full = shapes[2].1.fit(&data)?;
    let claim = Independence { a: "result".into(), b: "treatment".into(), given: vec!["stones".into()] };
    println!("{:>6}  {:>5}  {:>5}  {:>7}", "stones", "A", "B", "bits");
    for (case, bits) in claim.cases(&data)? {
        let rate = |t| Ok(percent(&full.given(&[("stones", &case[0]), ("treatment", t)], &["result"])?.at(0)[0]));
        println!("{:>6}  {:>4.1}%  {:>4.1}%  {:>7.4}", case[0], rate("A")?, rate("B")?, bits.value());
    }

    println!("\n4. If all of these patients had been given the same treatment\n");
    let all = |t| Ok(percent(&adjust(&data, "treatment", t, "result", &["stones"])?.at(0)[0]));
    println!("It would have worked for {:.1}% with A and {:.1}% with B,", all("A")?, all("B")?);
    let effect = [vec![rat_int(1), rat_int(0)], vec![rat_int(-1), rat_int(0)]];
    let range = adjusted_effect(&seen, "treatment", "result", &["stones"], &effect, &miss)?;
    println!("if the size is all that decided who got what and also mattered for the result.");
    println!("For people like them, A is between {:+.1} and {:+.1} points better.", percent(&range.low), percent(&range.high));

    println!("\n5. If the full model were the truth, how many patients would it take to predict better?\n");
    let truth = full.joint(&["stones", "treatment", "result"])?;
    println!("{:>8}  {:>9}  {:>9}", "patients", "size only", "all links");
    for n in [100, 300, 700, 1000, 3000] {
        let short = |class: &ModelClass| Ok(class.shortfall(&truth, n, &half)?.total());
        println!("{n:>8}  {:>9.5}  {:>9.5}", short(&shapes[1].1)?, short(&shapes[2].1)?);
    }
    Ok(())
}
