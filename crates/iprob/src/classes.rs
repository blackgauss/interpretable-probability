//! Classes of models: a shape, with every choice of arrows.
//!
//! A [`ModelClass`] says which variables there are and what each is made from, but
//! not how. Choosing the arrows gives one model of the class, a [`Diagram`], and
//! [`ModelClass::fit`] chooses them from data. Two classes can then be compared as
//! wholes: whether one can say everything the other can, and whether two shapes
//! that look different are the same class.
//!
//! ```rust
//! use iprob::{Containment, ModelClass, Space};
//! let two = |name| Space::numbered(name, 2).unwrap();
//! let (a, b, c) = (two("a"), two("b"), two("c"));
//! let class = |edges: [&[&str]; 3], order: [&Space; 3]| {
//!     order.into_iter().zip(edges).fold(ModelClass::new(), |m, (s, e)| m.with(s, e).unwrap())
//! };
//! let chain = class([&[], &["a"], &["b"]], [&a, &b, &c]); // a -> b -> c
//! let fork = class([&[], &["b"], &["b"]], [&b, &a, &c]); // a <- b -> c
//! let meet = class([&[], &[], &["a", "c"]], [&a, &c, &b]); // a -> b <- c
//!
//! assert!(chain.equivalent(&fork).unwrap()); // looking cannot tell these apart
//! assert!(!chain.equivalent(&meet).unwrap());
//! let Containment::No { broken, .. } = chain.contains(&meet).unwrap() else { panic!() };
//! assert_eq!(broken.to_string(), "c and a are independent given b");
//! ```
//!
//! All variables here are seen, and an arrow may be anything. Classes with hidden
//! variables, or with arrows that share parameters, are not covered.

use crate::causal::{conditional, Diagram};
use crate::{rat_zero, Arrow, Error, Rational, Result, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;
use std::fmt;

/// All models of one shape.
#[derive(Debug, Clone, Default)]
pub struct ModelClass {
    /// One member of the class, for its shape.
    shape: Diagram,
}

/// Two variables that tell nothing about each other once some others are known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Independence {
    /// One variable.
    pub a: String,
    /// The other.
    pub b: String,
    /// What is known.
    pub given: Vec<String>,
}

impl fmt::Display for Independence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} and {} are independent", self.a, self.b)?;
        if !self.given.is_empty() {
            write!(f, " given {}", self.given.join(" and "))?;
        }
        Ok(())
    }
}

impl Independence {
    /// Whether it holds in a model, exactly.
    pub fn holds(&self, model: &Diagram) -> Result<bool> {
        let given: Vec<&str> = self.given.iter().map(String::as_str).collect();
        let of = |names: &[&str]| model.conditional(&given, names).map(|c| c.arrow);
        let (a, b) = (of(&[&self.a])?, of(&[&self.b])?);
        let both = of(&[&self.a, &self.b])?;
        // Where the known values are impossible, nothing is claimed.
        let known = model.joint(&given)?;
        let n = b.target().size();
        Ok((0..known.target().size()).filter(|&k| known.at(0)[k] != rat_zero()).all(|k| {
            both.at(k).iter().enumerate().all(|(i, p)| *p == &a.at(k)[i / n] * &b.at(k)[i % n])
        }))
    }
}

/// Whether one class can say everything another can.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Containment {
    /// It can, and [`ModelClass::express`] translates any model of the other class
    /// without changing its distribution.
    Yes,
    /// It cannot.
    No {
        /// Something true of every model in the first class.
        broken: Independence,
        /// A model of the other class in which it is false.
        witness: Diagram,
    },
}

impl ModelClass {
    /// The class without variables.
    pub fn new() -> Self {
        Self::default()
    }

    /// The class with one more variable, made from `causes`, which must be there
    /// already. It needs at least two values.
    pub fn with(&self, space: &Space, causes: &[&str]) -> Result<Self> {
        if space.size() < 2 {
            return Err(Error::Malformed(format!("`{}` has one value, so it is not a variable", space.name())));
        }
        let mut cases = 1usize;
        for name in causes {
            let found = self.shape.variables.iter().find(|v| v.space.name() == *name);
            let found = found.ok_or_else(|| Error::Malformed(format!("there is no variable `{name}`")))?;
            cases = cases.saturating_mul(found.space.size());
        }
        if cases.saturating_mul(space.size()) > crate::arrow::MAX_ENTRIES {
            return Err(Error::Malformed(format!("the table of `{}` would be too large", space.name())));
        }
        let even = Arrow::uniform(space)?.at(0).to_vec();
        Ok(Self { shape: self.shape.with(space, causes, &vec![even; cases])? })
    }

    /// The class of all models with the shape of this one.
    pub fn of(model: &Diagram) -> Result<Self> {
        model.causes().iter().zip(&model.variables).try_fold(Self::new(), |class, ((_, causes), v)| {
            class.with(&v.space, &causes.iter().map(String::as_str).collect::<Vec<_>>())
        })
    }

    /// The variables and what each is made from, in order.
    pub fn causes(&self) -> Vec<(String, Vec<String>)> {
        self.shape.causes()
    }

    /// How many numbers have to be chosen to pick a model.
    pub fn parameters(&self) -> usize {
        self.shape.variables.iter().map(|v| v.arrow.source().size() * (v.space.size() - 1)).sum()
    }

    /// What every model of the class has in common: each variable is independent
    /// of the earlier ones it is not made from, given those it is. Everything else
    /// that they share follows from these.
    pub fn independences(&self) -> Vec<Independence> {
        let mut out = vec![];
        for (at, v) in self.shape.variables.iter().enumerate() {
            let name = |i: usize| self.shape.variables[i].space.name();
            let given: Vec<String> = v.causes.iter().map(|&c| name(c)).collect();
            out.extend((0..at).filter(|u| !v.causes.contains(u)).map(|u| Independence {
                a: v.space.name(),
                b: name(u),
                given: given.clone(),
            }));
        }
        out
    }

    /// Make each variable by `given`, which answers "this variable, given those".
    fn choose(&self, given: impl Fn(&[&str], &str) -> Result<Arrow>) -> Result<Diagram> {
        let causes = self.causes();
        self.shape.variables.iter().zip(&causes).try_fold(Diagram::new(), |model, (v, (name, causes))| {
            let causes: Vec<&str> = causes.iter().map(String::as_str).collect();
            let arrow = given(&causes, name)?;
            if arrow.target() != &v.space || arrow.source() != v.arrow.source() {
                return Err(Error::Malformed(format!("`{name}` or its causes have other values here")));
            }
            model.with(&v.space, &causes, arrow.kernel().rows())
        })
    }

    /// The model of this class that fits a distribution best: the one under which
    /// data with these frequencies are most likely. Each variable is simply read
    /// off given its causes. If the class can express the distribution, the model
    /// has exactly that distribution.
    pub fn fit(&self, data: &Arrow) -> Result<Diagram> {
        data.measure()?; // a distribution, not an arrow from somewhere
        let space = data.target();
        self.choose(|causes, name| {
            let picks: Vec<usize> =
                causes.iter().copied().chain([name]).map(|n| space.factor(n)).collect::<Result<_>>()?;
            let part = |picks: &[usize]| Arrow::wires(space, picks).map(|w| w.target().clone());
            let joint = data.then(&Arrow::wires(space, &picks)?)?;
            let (known, target) = (part(&picks[..causes.len()])?, part(&picks[causes.len()..])?);
            Ok(conditional(joint.at(0), &known, &target)?.arrow)
        })
    }

    /// The model of this class closest to a model of another shape, as in
    /// [`ModelClass::fit`]. If this class contains the other, nothing is lost.
    pub fn express(&self, model: &Diagram) -> Result<Diagram> {
        self.choose(|causes, name| Ok(model.conditional(causes, &[name])?.arrow))
    }

    /// The variables in order of name, for comparing two classes.
    fn alike(&self, other: &ModelClass) -> Result<()> {
        let spaces = |m: &ModelClass| {
            let mut all: Vec<Space> = m.shape.variables.iter().map(|v| v.space.clone()).collect();
            all.sort_by_key(Space::name);
            all
        };
        if spaces(self) != spaces(other) {
            return Err(Error::Malformed("the classes are about different variables".into()));
        }
        Ok(())
    }

    /// Whether every distribution that `other` can produce, this class can too.
    ///
    /// It can exactly when the shape of `other` guarantees everything that the
    /// models of this class have in common. Otherwise the answer comes with a model
    /// that breaks one of those rules, found by trying numbers.
    pub fn contains(&self, other: &ModelClass) -> Result<Containment> {
        self.alike(other)?;
        for rule in self.independences() {
            let given: Vec<&str> = rule.given.iter().map(String::as_str).collect();
            if !other.shape.separated(&rule.a, &rule.b, &given)? {
                let witness = other.breaking(&rule)?;
                return Ok(Containment::No { broken: rule, witness });
            }
        }
        Ok(Containment::Yes)
    }

    /// A model of this class in which the rule is false. Nearly all of them are,
    /// if the shape does not guarantee it.
    fn breaking(&self, rule: &Independence) -> Result<Diagram> {
        for seed in 0..100 {
            let g = &mut ChaCha8Rng::seed_from_u64(seed);
            let model = self.any(g)?;
            if !rule.holds(&model)? {
                return Ok(model);
            }
        }
        Err(Error::Malformed(format!("found no model in which it is false that {rule}")))
    }

    /// A model with small arbitrary numbers, none of them 0.
    fn any(&self, g: &mut ChaCha8Rng) -> Result<Diagram> {
        self.shape.variables.iter().try_fold(Diagram::new(), |model, v| {
            let causes: Vec<String> = v.causes.iter().map(|&c| self.shape.variables[c].space.name()).collect();
            let rows: Vec<Vec<Rational>> = (0..v.arrow.source().size())
                .map(|_| {
                    let weights: Vec<i64> = (0..v.space.size()).map(|_| g.random_range(1..5)).collect();
                    let total: i64 = weights.iter().sum();
                    weights.into_iter().map(|w| Rational::new(w.into(), total.into())).collect()
                })
                .collect();
            model.with(&v.space, &causes.iter().map(String::as_str).collect::<Vec<_>>(), &rows)
        })
    }

    /// Whether two shapes are the same class, so that looking, however long, cannot
    /// tell them apart. Setting a variable still can: see [`Diagram::set`]. It is so exactly when they join the same variables and
    /// have the same places where two causes that are not joined themselves meet
    /// (Verma and Pearl).
    pub fn equivalent(&self, other: &ModelClass) -> Result<bool> {
        self.alike(other)?;
        Ok(self.pattern() == other.pattern())
    }

    /// Which variables are joined, and which unjoined causes meet where.
    fn pattern(&self) -> (BTreeSet<[String; 2]>, BTreeSet<[String; 3]>) {
        let pair = |a: &String, b: &String| if a < b { [a.clone(), b.clone()] } else { [b.clone(), a.clone()] };
        let causes = self.causes();
        let joined: BTreeSet<_> = causes.iter().flat_map(|(v, c)| c.iter().map(|u| pair(u, v))).collect();
        let mut meets = BTreeSet::new();
        for (v, causes) in &causes {
            for (i, a) in causes.iter().enumerate() {
                for [a, b] in causes[..i].iter().map(|b| pair(a, b)).filter(|p| !joined.contains(p)) {
                    meets.insert([a, b, v.clone()]);
                }
            }
        }
        (joined, meets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{random, rng};
    use crate::rat_f64;

    const NAMES: [&str; 5] = ["a", "b", "c", "d", "e"];

    fn space(v: usize) -> Space {
        Space::numbered(NAMES[v], 2 + v % 2).unwrap()
    }

    /// The class with these causes, given in any order, or nothing if they go round.
    fn class(causes: &[Vec<usize>]) -> Option<ModelClass> {
        let mut out = ModelClass::new();
        let mut done: Vec<usize> = vec![];
        while done.len() < causes.len() {
            let v = (0..causes.len()).find(|v| !done.contains(v) && causes[*v].iter().all(|c| done.contains(c)))?;
            let names: Vec<&str> = causes[v].iter().map(|&c| NAMES[c]).collect();
            out = out.with(&space(v), &names).unwrap();
            done.push(v);
        }
        Some(out)
    }

    /// Every shape on `n` variables.
    fn every(n: usize) -> Vec<ModelClass> {
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|a| (0..a).map(move |b| (a, b))).collect();
        (0..3usize.pow(pairs.len() as u32))
            .filter_map(|mut code| {
                let mut causes = vec![vec![]; n];
                for &(a, b) in &pairs {
                    match code % 3 {
                        1 => causes[a].push(b),
                        2 => causes[b].push(a),
                        _ => {}
                    }
                    code /= 3;
                }
                class(&causes)
            })
            .collect()
    }

    /// Both answers of `contains` can be checked; do so.
    fn checked(big: &ModelClass, small: &ModelClass, g: &mut ChaCha8Rng) -> bool {
        let n = small.causes().len();
        let same = |x: &Diagram, y: &Diagram| x.joint(&NAMES[..n]).unwrap() == y.joint(&NAMES[..n]).unwrap();
        match big.contains(small).unwrap() {
            Containment::Yes => {
                let model = small.any(g).unwrap();
                assert!(same(&big.express(&model).unwrap(), &model), "{:?} in {:?}", small.causes(), big.causes());
                true
            }
            Containment::No { broken, witness } => {
                assert_eq!(witness.causes(), small.causes());
                assert!(!broken.holds(&witness).unwrap());
                assert!(broken.holds(&big.any(g).unwrap()).unwrap());
                assert!(!same(&big.express(&witness).unwrap(), &witness));
                false
            }
        }
    }

    #[test]
    fn on_three_variables_every_pair_of_classes_is_compared_with_proof() {
        let g = &mut rng(20);
        let all = every(3);
        assert_eq!(all.len(), 25);
        for x in &all {
            for y in &all {
                let both = checked(x, y, g) && checked(y, x, g);
                assert_eq!(both, x.equivalent(y).unwrap(), "{:?} and {:?}", x.causes(), y.causes());
                if both {
                    assert_eq!(x.parameters(), y.parameters());
                }
            }
        }
    }

    /// The numbers of shapes and of classes are known: 25 and 11 for three
    /// variables, 543 and 185 for four.
    #[test]
    fn the_shapes_fall_into_the_known_number_of_classes() {
        for (n, shapes, classes) in [(1, 1, 1), (2, 3, 2), (3, 25, 11), (4, 543, 185)] {
            let all = every(n);
            assert_eq!(all.len(), shapes);
            let mut different: Vec<ModelClass> = vec![];
            for m in all {
                if !different.iter().any(|d| d.equivalent(&m).unwrap()) {
                    different.push(m);
                }
            }
            assert_eq!(different.len(), classes, "{n} variables");
        }
    }

    #[test]
    fn larger_classes_are_compared_with_proof_too() {
        let g = &mut rng(21);
        let four = every(4);
        let (mut yes, mut no) = (0, 0);
        for round in 0..150 {
            let x = &four[g.random_range(0..four.len())];
            let mut y = four[g.random_range(0..four.len())].clone();
            if round % 2 == 0 {
                // take some causes away, which can only shrink the class
                y = x.causes().iter().fold(ModelClass::new(), |m, (v, causes)| {
                    let kept: Vec<&str> = causes.iter().map(String::as_str).filter(|_| g.random_range(0..3) > 0).collect();
                    m.with(&space(NAMES.iter().position(|n| n == v).unwrap()), &kept).unwrap()
                });
                assert!(checked(x, &y, g));
            }
            let both = checked(x, &y, g) & checked(&y, x, g);
            assert_eq!(both, x.equivalent(&y).unwrap());
            if both { yes += 1 } else { no += 1 }
        }
        assert!(yes > 10 && no > 50, "{yes} the same, {no} not");
    }

    /// The fitted model makes the data likelier than any other of its class.
    #[test]
    fn fitting_finds_the_likeliest_model() {
        let g = &mut rng(22);
        let four = every(4);
        for _ in 0..60 {
            let m = &four[g.random_range(0..four.len())];
            let all = (0..4).fold(Space::unit(), |s, v| s.times(&space(v)));
            let data = random(g, &Space::unit(), &all);
            let score = |model: &Diagram| -> f64 {
                let q = model.joint(&NAMES[..4]).unwrap();
                let terms = data.at(0).iter().zip(q.at(0)).filter(|(p, _)| **p != rat_zero());
                terms.map(|(p, q)| rat_f64(p) * rat_f64(q).ln()).sum()
            };
            let best = m.fit(&data).unwrap();
            for _ in 0..10 {
                assert!(score(&m.any(g).unwrap()) <= score(&best) + 1e-12);
            }
            // fitting again changes nothing, as for a projection
            let again = m.fit(&best.joint(&NAMES[..4]).unwrap()).unwrap();
            assert_eq!(again.joint(&NAMES[..4]).unwrap(), best.joint(&NAMES[..4]).unwrap());
        }
    }

    /// The same class, and yet setting a variable gives different answers.
    #[test]
    fn setting_a_variable_separates_equivalent_shapes() {
        let forwards = class(&[vec![], vec![0]]).unwrap();
        let backwards = class(&[vec![1], vec![]]).unwrap();
        assert!(forwards.equivalent(&backwards).unwrap());
        let one = forwards.any(&mut rng(23)).unwrap();
        let other = backwards.express(&one).unwrap();
        assert_eq!(one.joint(&["a", "b"]).unwrap(), other.joint(&["a", "b"]).unwrap());
        let b_if = |m: &Diagram| m.set("a", "0").unwrap().joint(&["b"]).unwrap();
        assert_ne!(b_if(&one), b_if(&other));
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let (a, b) = (space(0), space(1));
        let m = ModelClass::new().with(&a, &[]).unwrap().with(&b, &["a"]).unwrap();
        assert_eq!(m.parameters(), 1 + 2 * 2);
        assert!(m.with(&Space::numbered("one", 1).unwrap(), &[]).is_err());
        assert!(m.with(&a, &[]).is_err());
        assert!(m.with(&space(2), &["z"]).is_err());
        assert!(m.with(&space(2), &["a", "a"]).is_err());
        let other = ModelClass::new().with(&a, &[]).unwrap();
        assert!(m.contains(&other).is_err() && m.equivalent(&other).is_err());
        let wider = Space::numbered("b", 5).unwrap();
        let data = Arrow::uniform(&a.times(&wider)).unwrap();
        assert!(m.fit(&data).unwrap_err().to_string().contains("other values"));
        assert!(m.fit(&Arrow::uniform(&a).unwrap()).is_err());
        assert!(ModelClass::of(&m.any(&mut rng(1)).unwrap()).unwrap().equivalent(&m).unwrap());
        assert!(ModelClass::new().contains(&ModelClass::new()).unwrap() == Containment::Yes);
    }
}
