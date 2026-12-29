//! Patients come with a fever, a cough or a rash. Nobody knows that there are two
//! diseases behind it. Can the records show that, and can they be sure?
//!
//!     cargo run --release --example hidden_groups

use iprob::{rat_f64, rat_int, Diagram, HiddenClass, Meaning, Rational, Space};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let split = |p: Rational| vec![p.clone(), r(1, 1) - p];
    let disease = Space::new("disease", &["A", "B"])?;
    let sign = |name| Space::new(name, &["yes", "no"]);
    let (fever, cough, rash) = (sign("fever")?, sign("cough")?, sign("rash")?);

    let two = Diagram::new()
        .with(&disease, &[], &[split(r(3, 10))])?
        .with(&fever, &["disease"], &[r(9, 10), r(1, 5)].map(split))?
        .with(&cough, &["disease"], &[r(4, 5), r(1, 10)].map(split))?;
    let truth = two.with(&rash, &["disease"], &[r(7, 10), r(3, 10)].map(split))?;

    // 10,000 patients, in exactly the shares that they should have
    let joint = truth.joint(&["fever", "cough", "rash"])?;
    let mut patients = vec![];
    for (i, p) in joint.at(0).iter().enumerate() {
        let times = usize::try_from((p * rat_int(10_000)).to_integer()).expect("not negative");
        patients.extend(vec![vec![i / 4, i / 2 % 2, i % 2]; times]);
    }

    let percent = |p: &Rational| format!("{:.1}%", 100.0 * rat_f64(p));
    let show = |model: &Diagram, signs: &[&str]| -> iprob::Result<()> {
        for (k, name) in ["A", "B"].iter().enumerate() {
            print!("  disease {name}: {:>5} of patients", percent(&model.joint(&["disease"])?.at(0)[k]));
            for s in signs {
                print!(", {s} {}", percent(&model.conditional(&["disease"], &[s])?.arrow.at(k)[0]));
            }
            println!();
        }
        Ok(())
    };

    println!("Learned from three signs, without ever seeing a disease:\n");
    let class = HiddenClass::mixture(&disease, &[fever.clone(), cough.clone(), rash])?;
    let learned = class.learn(&patients, 5, 1)?;
    show(&learned.model, &["fever", "cough", "rash"])?;
    println!("\n  Fit {:.6}; no model of any kind can pass {:.6}.", learned.score, learned.ceiling);
    let unique = class.meaning(&learned.model, "disease")? == Meaning::Unique;
    println!("  Any two-disease model with the same chances is this one, up to names: {unique}.");
    let sick = learned.model.given(&[("fever", "yes"), ("cough", "yes")], &["disease"])?;
    println!("  Someone with fever and cough has disease A with chance {}.\n", percent(&sick.at(0)[0]));

    println!("With fever and cough alone, the truth is:\n");
    show(&two, &["fever", "cough"])?;
    let class = HiddenClass::mixture(&disease, &[fever, cough])?;
    if let Meaning::Twin(twin) = class.meaning(&two, "disease")? {
        println!("\nand this story fits just as well:\n");
        show(&twin, &["fever", "cough"])?;
        let same = two.joint(&["fever", "cough"])? == twin.joint(&["fever", "cough"])?;
        println!("\n  Exactly the same chances for every patient record: {same}.");
    }
    Ok(())
}
