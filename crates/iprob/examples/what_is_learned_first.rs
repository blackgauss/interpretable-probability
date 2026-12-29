//! What does a network learn first about many variables at once: what is simple, or what is
//! strong? And once it tells two cases apart, does it keep doing so?
//!
//! The truth is written down here, so it is known exactly: eight yes/no variables, with a
//! strong and a weak pattern of one variable, of two and of three. A small network for each
//! variable predicts it from the ones before, and together they give a chance to each of
//! the 256 cases. Training uses ordinary decimals. The measuring is exact.
//!
//! `cargo run --release --example what_is_learned_first`

use iprob::{rat_f64, Arrow, Information, Quantity, Rational, Result, Space, Span};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const N: usize = 8;
/// The variables in each pattern. Each case has the chance (1 + the sum of strength times
/// pattern) / 256, with strengths in hundredths, as in [`Setting::strength`].
const PLANTED: [(&str, &[usize]); 6] = [
    ("one, strong", &[1]),
    ("one, weak", &[4]),
    ("two, strong", &[6, 7]),
    ("two, weak", &[0, 3]),
    ("three, strong", &[0, 1, 2]),
    ("three, weak", &[3, 4, 5]),
];

#[derive(Clone, Copy)]
struct Setting {
    name: &'static str,
    hidden: usize,
    rate: f64,
    tanh: bool,
    /// Whether the network starts out giving every case the same chance.
    blank: bool,
    /// How many cases are drawn to learn from. `None` is the truth itself.
    cases: Option<u32>,
    strength: [i64; 6],
}

const STEPS: usize = 3000;
const STARTS: u64 = 20;
/// Two cases are told apart if their chances differ by this share of 1/256.
const APART: f64 = 0.1;

/// One layer of units, then one number: how likely "yes" is, on the scale of log odds.
struct Net {
    /// For each unit: a weight for each input, then a constant.
    into: Vec<Vec<f64>>,
    out: Vec<f64>,
    plus: f64,
}

impl Net {
    fn new(inputs: usize, s: &Setting, g: &mut ChaCha8Rng) -> Self {
        let size = 1.0 / (inputs.max(1) as f64).sqrt();
        let into = (0..s.hidden).map(|_| (0..=inputs).map(|_| g.random_range(-size..size)).collect()).collect();
        let last = if s.blank { 0.0 } else { 1.0 / (s.hidden as f64).sqrt() };
        Self { into, out: (0..s.hidden).map(|_| last * g.random_range(-1.0..1.0)).collect(), plus: 0.0 }
    }

    fn units(&self, x: &[f64], tanh: bool) -> Vec<f64> {
        let one = |w: &Vec<f64>| w.iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + w[x.len()];
        self.into.iter().map(|w| if tanh { one(w).tanh() } else { one(w).max(0.0) }).collect()
    }

    fn yes(&self, units: &[f64]) -> f64 {
        1.0 / (1.0 + (-self.plus - self.out.iter().zip(units).map(|(v, u)| v * u).sum::<f64>()).exp())
    }

    /// One step downhill, on all cases at once. `cases` has the inputs, how often they
    /// occur, and how often they occur with a "yes".
    fn step(&mut self, cases: &[(Vec<f64>, f64, f64)], s: &Setting) {
        let mut into = vec![vec![0.0; self.into[0].len()]; self.into.len()];
        let (mut out, mut plus) = (vec![0.0; self.out.len()], 0.0);
        for (x, often, yes) in cases {
            let units = self.units(x, s.tanh);
            let wrong = often * self.yes(&units) - yes;
            plus += wrong;
            for (h, u) in units.iter().enumerate() {
                out[h] += wrong * u;
                let slope = if s.tanh { 1.0 - u * u } else { (*u > 0.0) as u8 as f64 };
                let back = wrong * self.out[h] * slope;
                into[h].iter_mut().zip(x.iter().chain([&1.0])).for_each(|(d, x)| *d += back * x);
            }
        }
        self.plus -= s.rate * plus;
        self.out.iter_mut().zip(out).for_each(|(v, d)| *v -= s.rate * d);
        for (w, d) in self.into.iter_mut().zip(into) {
            w.iter_mut().zip(d).for_each(|(w, d)| *w -= s.rate * d);
        }
    }
}

/// When to look: often at first, then less and less often.
fn looks() -> Vec<usize> {
    let next = |last: &usize| (*last < STEPS).then(|| (last * 6 / 5).max(last + 1).min(STEPS));
    std::iter::successors(Some(0), next).collect()
}

fn value(case: usize, variable: usize) -> usize {
    case >> (N - 1 - variable) & 1
}

/// Train from one random start. For each look, 256 times the chance of every case.
fn train(truth: &[f64], s: &Setting, seed: u64) -> Vec<Vec<f64>> {
    let g = &mut ChaCha8Rng::seed_from_u64(seed);
    let data: Vec<f64> = match s.cases {
        None => truth.iter().map(|t| t / 256.0).collect(),
        Some(n) => {
            let mut seen = vec![0.0; 256];
            for _ in 0..n {
                let mut left = g.random_range(0.0..256.0);
                let hit = truth.iter().position(|t| {
                    left -= t;
                    left < 0.0
                });
                seen[hit.unwrap_or(255)] += 1.0 / n as f64;
            }
            seen
        }
    };
    // Which variables come first is drawn anew each time, so that it favours no pattern.
    let mut order: Vec<usize> = (0..N).collect();
    order.shuffle(g);
    let before = |case: usize, k: usize| order[..k].iter().fold(0, |c, &v| 2 * c + value(case, v));
    let mut nets: Vec<_> = (0..N)
        .map(|k| {
            let sign = |c: usize, j: usize| if c >> (k - 1 - j) & 1 == 0 { 1.0 } else { -1.0 };
            let mut cases: Vec<_> = (0..1 << k).map(|c| ((0..k).map(|j| sign(c, j)).collect::<Vec<f64>>(), 0.0, 0.0)).collect();
            for (i, p) in data.iter().enumerate() {
                let case = &mut cases[before(i, k)];
                case.1 += p;
                case.2 += p * value(i, order[k]) as f64;
            }
            (Net::new(k, s, g), cases)
        })
        .collect();
    let mut done = 0;
    looks()
        .into_iter()
        .map(|at| {
            for _ in done..at {
                nets.iter_mut().for_each(|(net, cases)| net.step(cases, s));
            }
            done = at;
            let yes: Vec<Vec<f64>> =
                nets.iter().map(|(net, cases)| cases.iter().map(|(x, ..)| net.yes(&net.units(x, s.tanh))).collect()).collect();
            let chance = |i: usize, k: usize| {
                let yes = yes[k][before(i, k)];
                if value(i, order[k]) == 1 { yes } else { 1.0 - yes }
            };
            (0..256).map(|i| 256.0 * (0..N).map(|k| chance(i, k)).product::<f64>()).collect()
        })
        .collect()
}

/// 256 times the amount of every pattern. The variables of a pattern are the 1s in its number.
fn amounts(values: &[i64]) -> Vec<i64> {
    let mut v = values.to_vec();
    for b in (0..N).map(|b| 1 << b) {
        for i in (0..v.len()).filter(|i| i & b == 0) {
            (v[i], v[i | b]) = (v[i] + v[i | b], v[i] - v[i | b]);
        }
    }
    v
}

/// What is seen at one look.
struct Look {
    /// How much of each planted pattern is there: 1 is right.
    learned: Vec<f64>,
    /// The mean square of what is there in patterns that were not planted.
    invented: f64,
    /// How many groups of cases have a chance of their own, to within [`APART`].
    groups: usize,
    /// Of the pairs of cases that are equally likely in truth, the share told apart.
    wrongly: f64,
    /// Of the other pairs, the share told apart.
    rightly: f64,
    /// The mean square error.
    error: f64,
}

struct Lesson<'a> {
    space: &'a Space,
    truth: Quantity<'a>,
    /// 256 times the amount of each pattern, in hundredths.
    found: Vec<i64>,
}

impl<'a> Lesson<'a> {
    /// Write down the truth, and check that the measuring finds it: what was planted, and
    /// nothing else.
    fn new(space: &'a Space, fair: &Arrow, strength: &[i64; 6]) -> Result<Self> {
        let sign = |i: usize, of: &[usize]| if of.iter().filter(|&&v| value(i, v) == 1).count() % 2 == 0 { 1 } else { -1 };
        let hundredths: Vec<i64> =
            (0..256).map(|i| 100 + PLANTED.iter().zip(strength).map(|((_, of), n)| n * sign(i, of)).sum::<i64>()).collect();
        let truth = Quantity::new(space, |i| Rational::new(hundredths[i].into(), 100.into()));
        let found = amounts(&hundredths);
        assert!(PLANTED.iter().zip(strength).all(|((_, of), n)| found[mask(of)] == 256 * n));
        assert_eq!(found.iter().filter(|a| **a != 0).count(), 1 + PLANTED.len());
        // The quick way to add up all patterns agrees with the library.
        for p in Span::patterns(space, 3)?.quantities() {
            let m: usize = (0..N).map(|b| 1 << b).filter(|&i| p.values()[i] != p.values()[0]).sum();
            assert_eq!(truth.times(p)?.mean(fair)?, Rational::new(found[m].into(), 25_600.into()));
        }
        Ok(Self { space, truth, found })
    }

    fn look(&self, belief: &[f64]) -> Look {
        // Decimals become whole millionths, and from here on everything is exact.
        let belief: Vec<i64> = belief.iter().map(|b| (b * 1e6).round() as i64).collect();
        let has = amounts(&belief);
        let square = |m: usize| ((has[m] - self.found[m] * 10_000) as f64 / 256e6).powi(2);
        let told = Information::by(self.space, |i| (belief[i] as f64 / 1e6 / APART).round() as i64);
        let (mut pairs, mut apart) = ([0.0; 2], [0.0; 2]);
        for i in 0..256 {
            for j in 0..i {
                let differ = (self.truth.values()[i] != self.truth.values()[j]) as usize;
                pairs[differ] += 1.0;
                apart[differ] += ((belief[i] - belief[j]).abs() as f64 > APART * 1e6) as u8 as f64;
            }
        }
        Look {
            learned: PLANTED.iter().map(|(_, of)| has[mask(of)] as f64 / (self.found[mask(of)] * 10_000) as f64).collect(),
            invented: (1..256).filter(|&m| self.found[m] == 0).map(square).sum(),
            groups: told.groups(),
            wrongly: apart[0] / pairs[0],
            rightly: apart[1] / pairs[1],
            error: (1..256).map(square).sum(),
        }
    }
}

fn mask(of: &[usize]) -> usize {
    of.iter().map(|&v| 1 << (N - 1 - v)).sum()
}

fn middle(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

fn main() -> Result<()> {
    let names: Vec<String> = (0..N).map(|v| format!("x{v}")).collect();
    let space = names.iter().try_fold(Space::unit(), |s, n| Ok::<_, iprob::Error>(s.times(&Space::numbered(n, 2)?)))?;
    let fair = Arrow::uniform(&space)?;
    let usual = Setting { name: "16 units", hidden: 16, rate: 0.5, tanh: false, blank: true, cases: None, strength: [22, 11, 22, 11, 22, 11] };
    let settings = [
        usual,
        Setting { name: "4 units", hidden: 4, ..usual },
        Setting { name: "64 units", hidden: 64, ..usual },
        Setting { name: "smooth units", tanh: true, ..usual },
        Setting { name: "random start", blank: false, ..usual },
        Setting { name: "smaller steps", rate: 0.1, ..usual },
        Setting { name: "5000 cases", cases: Some(5000), ..usual },
        Setting { name: "strong threes", strength: [5, 5, 5, 5, 39, 39], ..usual },
    ];
    let at = looks();
    let mut summary = vec![];
    for (k, s) in settings.iter().enumerate() {
        let lesson = Lesson::new(&space, &fair, &s.strength)?;
        let truth: Vec<f64> = lesson.truth.values().iter().map(rat_f64).collect();
        let runs: Vec<Vec<Look>> = (0..STARTS)
            .into_par_iter()
            .map(|seed| train(&truth, s, seed).iter().map(|b| lesson.look(b)).collect())
            .collect();
        let mid = |t: usize, f: &dyn Fn(&Look) -> f64| middle(runs.iter().map(|r| f(&r[t])).collect());
        if k == 0 {
            println!("How much of each pattern is learned, in the middle one of {STARTS} random starts:\n");
            println!("          one           two           three");
            println!("  step    strong weak   strong weak   strong weak   invented  groups  wrongly  rightly  error");
            for (t, step) in at.iter().enumerate().filter(|(t, _)| t % 3 == 0 || t + 1 == at.len()) {
                let l: Vec<f64> = (0..6).map(|p| mid(t, &|l| l.learned[p])).collect();
                println!(
                    "  {step:<6}  {:<6.2} {:<6.2} {:<6.2} {:<6.2} {:<6.2} {:<6.2} {:<8.4}  {:<6}  {:<7.2}  {:<7.2}  {:.4}",
                    l[0], l[1], l[2], l[3], l[4], l[5], mid(t, &|l| l.invented), mid(t, &|l| l.groups as f64),
                    mid(t, &|l| l.wrongly), mid(t, &|l| l.rightly), mid(t, &|l| l.error)
                );
            }
        }
        // The step at which half of a pattern is there, for each start.
        let half = |r: &Vec<Look>, p: usize| r.iter().position(|l| l.learned[p] >= 0.5).map_or(f64::INFINITY, |t| at[t] as f64);
        let mut line = format!("  {:<14}", s.name);
        for p in 0..6 {
            let m = middle(runs.iter().map(|r| half(r, p)).collect());
            line += &if m.is_finite() { format!(" {m:<6.0}") } else { " never ".into() };
        }
        let first = runs.iter().filter(|r| half(r, 3) < half(r, 4)).count();
        let most = middle(runs.iter().map(|r| r.iter().map(|l| l.wrongly).fold(0.0, f64::max)).collect());
        line += &format!("  {first:>2} of {STARTS}    {most:.2} -> {:.2}", mid(at.len() - 1, &|l| l.wrongly));
        summary.push(line);
    }
    println!("\nThe step at which half of a pattern is learned, in the middle start. Then in how many");
    println!("starts the weak pair came before the strong three, and the share of equal cases that");
    println!("were told apart, at most and at the end:\n");
    println!("                 one           two           three         weak two");
    println!("                 strong weak   strong weak   strong weak   before     wrongly");
    summary.iter().for_each(|line| println!("{line}"));
    Ok(())
}
