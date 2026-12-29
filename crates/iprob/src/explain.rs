//! Conditional probabilities and means that show their working.
//!
//! Conditioning on an event does three things: it rules out the outcomes that
//! do not fit, rescales the rest so they add to 1, and averages over them. An
//! [`Explanation`] keeps each of those steps, exactly.
//!
//! ```rust
//! use iprob::{explain, rat_int, Measure, Rational};
//!
//! // A fair die shows an even number. How likely is it a six?
//! let die = Measure::normalized(&vec![rat_int(1); 6]).unwrap();
//! let why = explain(&die, &die.indicator(&[5]), &[1, 3, 5]).unwrap();
//! assert_eq!(why.answer, Rational::new(1.into(), 3.into()));
//! assert_eq!(why.ruled_out, vec![0, 2, 4]);
//! println!("{}", why.describe(|i| format!("rolled {}", i + 1)));
//! ```

use crate::{rat_f64, rat_zero, Error, Measure, Rational, Result};

/// What one remaining outcome contributes to the answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Term {
    /// The outcome's index in the space.
    pub outcome: usize,
    /// Its weight before anything was known.
    pub before: Rational,
    /// Its probability given what is known: `before / known_mass`.
    pub after: Rational,
    /// The value of the variable there; for a probability, 1 or 0.
    pub value: Rational,
    /// What it adds to the answer: `after * value`.
    pub adds: Rational,
}

/// A conditional mean, and every step that led to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Explanation {
    /// The outcomes that fit what is known, in the order of the space.
    pub terms: Vec<Term>,
    /// The outcomes that do not.
    pub ruled_out: Vec<usize>,
    /// The mass of what is known, by which the remaining weights are divided.
    pub known_mass: Rational,
    /// The sum of every term's `adds`.
    pub answer: Rational,
}

/// `E[f | known]`, with its working. For a conditional probability `P(A | known)`,
/// pass `mu.indicator(&a)` as `f`.
///
/// Unlike [`crate::conditional_expectation`], which answers 0 on an atom of mass
/// 0, this refuses to condition on something that cannot happen.
pub fn explain(mu: &Measure, f: &[Rational], known: &[usize]) -> Result<Explanation> {
    if f.len() != mu.n() {
        return Err(Error::SizeMismatch { got: f.len(), want: mu.n() });
    }
    let mut fits = vec![false; mu.n()];
    for &i in known {
        // Naming an outcome twice still means it once.
        *fits.get_mut(i).ok_or(Error::IndexOutOfBounds(i))? = true;
    }
    let (kept, ruled_out): (Vec<usize>, Vec<usize>) = (0..mu.n()).partition(|&i| fits[i]);
    let known_mass = mu.mass_of(&kept);
    if known_mass == rat_zero() {
        return Err(Error::Malformed(
            "what is known has probability 0, so nothing follows from it".into(),
        ));
    }
    let terms: Vec<Term> = kept
        .into_iter()
        .map(|i| {
            let before = mu.weights()[i].clone();
            let after = &before / &known_mass;
            let adds = &after * &f[i];
            Term { outcome: i, before, after, value: f[i].clone(), adds }
        })
        .collect();
    let answer = terms.iter().map(|t| &t.adds).sum();
    Ok(Explanation { terms, ruled_out, known_mass, answer })
}

impl Explanation {
    /// The working as plain text. `name` says what each outcome is called.
    pub fn describe(&self, name: impl Fn(usize) -> String) -> String {
        let total = self.terms.len() + self.ruled_out.len();
        let mut out = format!(
            "{} of {total} outcomes fit what is known; together they weigh {}.\n",
            self.terms.len(),
            self.known_mass
        );
        if !self.ruled_out.is_empty() {
            let names: Vec<String> = self.ruled_out.iter().map(|&i| name(i)).collect();
            out += &format!("Ruled out: {}.\n", names.join("; "));
        }
        out.push('\n');
        let mut rows = vec![["outcome", "before", "now", "value", "adds"].map(String::from).to_vec()];
        rows.extend(self.terms.iter().map(|t| {
            let numbers = [&t.before, &t.after, &t.value, &t.adds].map(|r| r.to_string());
            std::iter::once(name(t.outcome)).chain(numbers).collect()
        }));
        out += &table(&rows);
        out += &format!("\nAnswer: {}, about {:.4}.\n", self.answer, rat_f64(&self.answer));
        out
    }
}

/// Rows of equal length in aligned columns, the first to the left.
pub(crate) fn table(rows: &[Vec<String>]) -> String {
    let width = |k: usize| rows.iter().map(|r| r[k].chars().count()).max().unwrap_or(0);
    let mut out = String::new();
    for row in rows {
        let cell = |(k, c): (usize, &String)| {
            let w = width(k);
            if k == 0 { format!("{c:<w$}") } else { format!("{c:>w$}") }
        };
        let cells: Vec<String> = row.iter().enumerate().map(cell).collect();
        out += &format!("  {}\n", cells.join("  "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{conditional_expectation, rat_int, rat_one, AtomSpace};
    use rand::{Rng, SeedableRng};

    #[test]
    fn it_agrees_with_conditional_expectation_and_its_steps_add_up() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let mut checked = 0;
        for _ in 0..300 {
            let n = rng.random_range(2..12);
            let weights: Vec<Rational> = (0..n).map(|_| rat_int(rng.random_range(0..9))).collect();
            let Ok(mu) = Measure::normalized(&weights) else { continue };
            let f: Vec<Rational> = (0..n)
                .map(|_| rat_int(rng.random_range(-9..9)) / rat_int(rng.random_range(1..7)))
                .collect();
            let (known, rest): (Vec<usize>, Vec<usize>) = (0..n).partition(|_| rng.random());
            if known.is_empty() || rest.is_empty() || mu.mass_of(&known) == rat_zero() {
                continue;
            }
            let why = explain(&mu, &f, &known).unwrap();
            let g = AtomSpace::new(&[known, rest.clone()]).unwrap();
            assert_eq!(why.answer, conditional_expectation(&mu, &f, &g).unwrap()[0]);
            assert_eq!(why.ruled_out, rest);
            assert_eq!(why.terms.iter().map(|t| &t.after).sum::<Rational>(), rat_one());
            assert_eq!(why.terms.iter().map(|t| &t.before).sum::<Rational>(), why.known_mass);
            checked += 1;
        }
        assert!(checked > 200, "only {checked} spaces were checked");
    }

    #[test]
    fn it_refuses_what_it_cannot_explain() {
        let mu = Measure::new(&[rat_one(), rat_zero()]).unwrap();
        let f = [rat_one(), rat_one()];
        assert!(matches!(explain(&mu, &f, &[1]), Err(Error::Malformed(_))));
        assert!(matches!(explain(&mu, &f, &[]), Err(Error::Malformed(_))));
        assert_eq!(explain(&mu, &f, &[2]), Err(Error::IndexOutOfBounds(2)));
        assert_eq!(explain(&mu, &f[..1], &[0]), Err(Error::SizeMismatch { got: 1, want: 2 }));
    }

    #[test]
    fn naming_an_outcome_twice_counts_it_once() {
        let mu = Measure::normalized(&vec![rat_int(1); 4]).unwrap();
        let f: Vec<Rational> = (0..4).map(rat_int).collect();
        assert_eq!(explain(&mu, &f, &[3, 0, 3]), explain(&mu, &f, &[0, 3]));
    }
}
