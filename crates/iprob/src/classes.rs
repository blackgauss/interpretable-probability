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
//! One arrow can also be used in many places, with [`ModelClass::with_same`]. Then
//! there is one rule to learn, from all those places at once, and it can be carried
//! to a class with more of them. A Markov chain is [`ModelClass::chain`].
//!
//! All variables here are seen, and an arrow may be anything. For variables that
//! nobody sees, hide them with [`ModelClass::hide`].

use crate::bits::share;
use crate::causal::{conditional, Diagram};
use crate::{rat_int, rat_zero, Arrow, Counts, Error, Rational, Result, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;
use std::fmt;

/// All models of one shape.
#[derive(Debug, Clone, Default)]
pub struct ModelClass {
    /// One member of the class, for its shape.
    pub(crate) shape: Diagram,
    /// For each variable, the first one that is made by the same arrow.
    pub(crate) same: Vec<usize>,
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

/// Something that is true of every model in a class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rule {
    /// Two variables are independent once some others are known.
    Independent(Independence),
    /// One variable depends on some others just as another does on its own.
    Same {
        /// A variable, and those that it is looked at given.
        first: (String, Vec<String>),
        /// The other, given as many, which play the same parts in this order.
        second: (String, Vec<String>),
    },
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let given = |(what, from): &(String, Vec<String>)| match from.is_empty() {
            true => what.clone(),
            false => format!("{what} given {}", from.join(" and ")),
        };
        match self {
            Rule::Independent(i) => i.fmt(f),
            Rule::Same { first, second } => write!(f, "{} behaves as {}", given(second), given(first)),
        }
    }
}

impl Rule {
    /// Whether it holds in a model, exactly.
    pub fn holds(&self, model: &Diagram) -> Result<bool> {
        let given = |(what, from): &(String, Vec<String>)| {
            model.conditional(&from.iter().map(String::as_str).collect::<Vec<_>>(), &[what])
        };
        match self {
            Rule::Independent(i) => i.holds(model),
            Rule::Same { first, second } => {
                let (x, y) = (given(first)?, given(second)?);
                // Where the known values are impossible, nothing is claimed.
                let seen = |k: &usize| !x.impossible.contains(k) && !y.impossible.contains(k);
                Ok(x.arrow.source().size() == y.arrow.source().size()
                    && (0..x.arrow.source().size()).filter(seen).all(|k| x.arrow.at(k) == y.arrow.at(k)))
            }
        }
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
        broken: Rule,
        /// A model of the other class in which it is false.
        witness: Diagram,
    },
    /// Not known. No model of the other class was found that this one cannot
    /// express, but nothing rules one out either. This is to be expected only when
    /// arrows are shared.
    Unsettled,
}

impl ModelClass {
    /// The class without variables.
    pub fn new() -> Self {
        Self::default()
    }

    /// The class with one more variable, made from `causes`, which must be there
    /// already. It needs at least two values.
    pub fn with(&self, space: &Space, causes: &[&str]) -> Result<Self> {
        let mut out = self.clone();
        out.push(space, causes)?;
        Ok(out)
    }

    /// Append as in [`ModelClass::with`] without repeatedly copying earlier tables.
    pub fn push(&mut self, space: &Space, causes: &[&str]) -> Result<()> {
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
        self.shape.push(space, causes, &vec![even; cases])?;
        self.same.push(self.same.len());
        Ok(())
    }

    /// The class with one more variable, made by the same arrow as the variable
    /// `like`. The causes stand in the same order as those of `like`, and each has
    /// the same values as its counterpart.
    pub fn with_same(&self, space: &Space, causes: &[&str], like: &str) -> Result<Self> {
        let mut out = self.with(space, causes)?;
        let of = |class: &ModelClass, name: &str| class.shape.variables.iter().position(|v| v.space.name() == name);
        let like_at = of(self, like).ok_or_else(|| Error::Malformed(format!("there is no variable `{like}`")))?;
        let values = |at: usize| -> Vec<Vec<String>> {
            let variables = &out.shape.variables;
            let parts = variables[at].causes.iter().copied().chain([at]);
            parts.map(|v| &variables[v].space).map(|s| (0..s.size()).map(|i| s.label(i)).collect()).collect()
        };
        let new = self.same.len();
        if values(like_at) != values(new) {
            return Err(Error::Malformed(format!(
                "`{}` and `{like}`, or their causes, have different values, so one arrow cannot make both",
                space.name()
            )));
        }
        out.same[new] = self.same[like_at];
        Ok(out)
    }

    /// Markov chains: `length` variables with the values of `state`, called after it
    /// with numbers from 1. Each is made from the one before, always by the same
    /// arrow.
    pub fn chain(state: &Space, length: usize) -> Result<Self> {
        if state.factors() != 1 {
            return Err(Error::Malformed("the state of a chain has one factor".into()));
        }
        let labels: Vec<String> = (0..state.size()).map(|i| state.label(i)).collect();
        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
        let name = |k: usize| format!("{} {k}", state.name());
        (1..=length).try_fold(Self::new(), |class, k| {
            let step = Space::new(&name(k), &labels)?;
            match k {
                1 => class.with(&step, &[]),
                2 => class.with(&step, &[&name(1)]),
                _ => class.with_same(&step, &[&name(k - 1)], &name(2)),
            }
        })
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

    /// How many numbers have to be chosen to pick a model. A shared arrow counts
    /// once.
    pub fn parameters(&self) -> usize {
        let first = self.shape.variables.iter().enumerate().filter(|(at, _)| self.same[*at] == *at);
        first.map(|(_, v)| v.arrow.source().size() * (v.space.size() - 1)).sum()
    }

    /// Each variable is independent of the earlier ones it is not made from, given
    /// those it is. This is true of every model of the class.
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

    /// What every model of the class has in common: its [`independences`], and which
    /// variables are made alike. A distribution belongs to the class exactly when it
    /// obeys these.
    ///
    /// [`independences`]: ModelClass::independences
    pub fn rules(&self) -> Vec<Rule> {
        let causes = self.causes();
        let shared = self.same.iter().enumerate().filter(|(at, first)| at != *first);
        let same = shared.map(|(at, &first)| Rule::Same { first: causes[first].clone(), second: causes[at].clone() });
        self.independences().into_iter().map(Rule::Independent).chain(same).collect()
    }

    /// The model with these rows for each variable.
    pub(crate) fn make(&self, rows: impl Fn(usize) -> Result<Vec<Vec<Rational>>>) -> Result<Diagram> {
        let mut model = Diagram::new();
        for (at, (_, causes)) in self.causes().iter().enumerate() {
            let causes: Vec<&str> = causes.iter().map(String::as_str).collect();
            model.push(&self.shape.variables[at].space, &causes, &rows(at)?)?;
        }
        Ok(model)
    }

    /// The likeliest model, given how often each variable had each value with each
    /// value of its causes. Places with the same arrow are added up. Where the
    /// causes never had some value, the row is the variable's overall distribution.
    fn likeliest(&self, mut often: Vec<Vec<Rational>>) -> Result<Diagram> {
        for at in 0..often.len() {
            if self.same[at] != at {
                let more = std::mem::take(&mut often[at]);
                often[self.same[at]].iter_mut().zip(more).for_each(|(o, m)| *o += m);
            }
        }
        let made = |at: usize| {
            let (v, often) = (&self.shape.variables[at], &often[at]);
            let total: Rational = often.iter().sum();
            if total == rat_zero() {
                return Err(Error::Malformed(format!("nothing shows how `{}` is made", v.space.name())));
            }
            let shares: Vec<Rational> = often.iter().map(|o| o / &total).collect();
            Ok(Some(conditional(&shares, v.arrow.source(), &v.space)?.arrow.kernel().rows().to_vec()))
        };
        let own = |at: usize| if self.same[at] == at { made(at) } else { Ok(None) };
        let rows: Vec<_> = (0..self.same.len()).map(own).collect::<Result<_>>()?;
        self.make(|at| Ok(rows[self.same[at]].clone().expect("the first of its kind")))
    }

    /// The model of this class that fits a distribution best: the one under which
    /// data with these frequencies are most likely. Each variable is simply read
    /// off given its causes, on average over the places where an arrow is shared. If
    /// the class can express the distribution, the model has exactly that
    /// distribution.
    pub fn fit(&self, data: &Arrow) -> Result<Diagram> {
        data.measure()?; // a distribution, not an arrow from somewhere
        let space = data.target();
        let causes = self.causes();
        let often = causes.iter().zip(&self.shape.variables).map(|((name, causes), v)| {
            let picks: Vec<usize> =
                causes.iter().chain([name]).map(|n| space.factor(n)).collect::<Result<_>>()?;
            if space.pick(&picks) != v.arrow.source().times(&v.space) {
                return Err(Error::Malformed(format!("`{name}` or its causes have other values here")));
            }
            Ok(share(data.at(0), space, &picks))
        });
        self.likeliest(often.collect::<Result<_>>()?)
    }

    /// The model of this class closest to a model of another shape, as in
    /// [`ModelClass::fit`]. If this class contains the other, nothing is lost.
    pub fn express(&self, model: &Diagram) -> Result<Diagram> {
        let causes = self.causes();
        let often = causes.iter().zip(&self.shape.variables).map(|((name, causes), v)| {
            let names: Vec<&str> = causes.iter().chain([name]).map(String::as_str).collect();
            let joint = model.joint(&names)?;
            if *joint.target() != v.arrow.source().times(&v.space) {
                return Err(Error::Malformed(format!("`{name}` or its causes have other values here")));
            }
            Ok(joint.at(0).to_vec())
        });
        self.likeliest(often.collect::<Result<_>>()?)
    }

    /// The likeliest model given cases one by one. A case lists the values of the
    /// variables, as numbers from 0, in the order of the class. It may stop early, as
    /// a short sequence does.
    ///
    /// `extra` is added to every count, so with more than 0 nothing is held to be
    /// impossible. A row that still has no counts is uniform.
    pub fn learn(&self, cases: &[Vec<usize>], extra: &Rational) -> Result<Diagram> {
        self.learn_from(cases.iter().map(|case| (case, 1)), extra)
    }

    /// Fit complete observations with positive integer multiplicities. Unlike a dense
    /// [`Counts`], only supplied rows contribute to storage. Reject overflowing counts.
    pub fn learn_weighted(&self, rows: &[Vec<usize>], weights: &[u64], extra: &Rational) -> Result<Diagram> {
        if rows.is_empty() || rows.len() != weights.len() || weights.contains(&0)
            || rows.iter().any(|row| row.len() != self.shape.variables.len())
        {
            return Err(Error::Malformed("expected complete rows and positive multiplicities".into()));
        }
        self.learn_from(rows.iter().zip(weights.iter().copied()), extra)
    }

    /// [`ModelClass::learn`] from counts, which is faster if many cases are alike. They
    /// are draws from one population ([`Counts::drawn`]) of the variables of this class,
    /// in any order. Others that were counted with them are left out.
    pub fn learn_counts(&self, counts: &Counts, extra: &Rational) -> Result<Diagram> {
        let variables: Vec<&Space> = self.shape.variables.iter().map(|v| &v.space).collect();
        self.learn_from(counts.cases(&variables)?.iter().map(|(case, often)| (case, *often)), extra)
    }

    fn learn_from<'a>(&self, cases: impl Iterator<Item = (&'a Vec<usize>, u64)>, extra: &Rational) -> Result<Diagram> {
        if *extra < rat_zero() {
            return Err(Error::Malformed("the extra counts must not be negative".into()));
        }
        let variables = &self.shape.variables;
        let mut counts: Vec<Vec<u64>> = (0..variables.len())
            .map(|at| if self.same[at] == at { vec![0; variables[at].arrow.source().size() * variables[at].space.size()] } else { vec![] })
            .collect();
        for (case, often) in cases {
            let fits = case.len() <= variables.len() && case.iter().zip(variables).all(|(&x, v)| x < v.space.size());
            if !fits {
                return Err(Error::Malformed(format!("the case {case:?} does not fit the variables")));
            }
            for (at, &value) in case.iter().enumerate() {
                let v = &variables[at];
                let row = v.causes.iter().fold(0, |k, &c| k * variables[c].space.size() + case[c]);
                let count = &mut counts[self.same[at]][row * v.space.size() + value];
                *count = count.checked_add(often).ok_or_else(|| Error::Malformed("count exceeds u64".into()))?;
            }
        }
        let rows: Vec<Vec<Vec<Rational>>> = counts
            .iter()
            .zip(variables)
            .map(|(counts, v)| {
                let row = |row: &[u64]| {
                    let row: Vec<Rational> = row.iter().map(|&c| Rational::from_integer(c.into()) + extra).collect();
                    let total: Rational = row.iter().sum();
                    if total == rat_zero() {
                        return vec![rat_int(1) / rat_int(row.len() as i64); row.len()];
                    }
                    row.iter().map(|c| c / &total).collect()
                };
                counts.chunks(v.space.size()).map(row).collect()
            })
            .collect();
        self.make(|at| Ok(rows[self.same[at]].clone()))
    }

    /// The model of this class that uses the arrows of another: what was learned on
    /// short sequences, say, applied to long ones. Each variable takes the arrow of
    /// the variable with the same name, or of the first one that shares its arrow.
    pub fn carry(&self, learned: &Diagram) -> Result<Diagram> {
        self.make(|at| {
            let v = &self.shape.variables[self.same[at]];
            let found = learned.variables.iter().find(|l| l.space == v.space && l.arrow.source() == v.arrow.source());
            let found = found.ok_or_else(|| {
                Error::Malformed(format!("no arrow to `{}` from the same causes was learned", v.space.name()))
            })?;
            Ok(found.arrow.kernel().rows().to_vec())
        })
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
    /// It can exactly when every model of `other` obeys the [`ModelClass::rules`] of
    /// this class. If the shape of `other` guarantees them, the answer is yes.
    /// Otherwise, models of `other` with arbitrary numbers are tried, and one that
    /// breaks a rule proves that the answer is no. Without shared arrows nearly every
    /// one does.
    pub fn contains(&self, other: &ModelClass) -> Result<Containment> {
        self.alike(other)?;
        let mut open = vec![];
        for rule in self.rules() {
            if !other.guarantees(&rule)? {
                open.push(rule);
            }
        }
        if open.is_empty() {
            return Ok(Containment::Yes);
        }
        for seed in 0..20 {
            let witness = other.any(&mut ChaCha8Rng::seed_from_u64(seed))?;
            for broken in &open {
                if !broken.holds(&witness)? {
                    return Ok(Containment::No { broken: broken.clone(), witness });
                }
            }
        }
        Ok(Containment::Unsettled)
    }

    /// Whether the shape and the shared arrows of this class make a rule true,
    /// whatever the numbers. `false` means that they do not show it.
    fn guarantees(&self, rule: &Rule) -> Result<bool> {
        match rule {
            Rule::Independent(i) => {
                let given: Vec<&str> = i.given.iter().map(String::as_str).collect();
                self.shape.separated(&i.a, &i.b, &given)
            }
            Rule::Same { first, second } => {
                let (first, second) = (self.arrow_of(first)?, self.arrow_of(second)?);
                Ok(first.is_some() && first == second)
            }
        }
    }

    /// Which arrow says how a variable depends on those in `from`, and which of them
    /// it uses for each of its causes. There is one if `from` has all causes of the
    /// variable, and the others in it add nothing.
    fn arrow_of(&self, (what, from): &(String, Vec<String>)) -> Result<Option<(usize, Vec<usize>)>> {
        let all = self.causes();
        let at = all.iter().position(|(name, _)| name == what).expect("the same variables");
        let causes = &all[at].1;
        let places: Option<Vec<usize>> = causes.iter().map(|c| from.iter().position(|f| f == c)).collect();
        let given: Vec<&str> = causes.iter().map(String::as_str).collect();
        for other in from.iter().filter(|f| !causes.contains(f)) {
            if !self.shape.separated(what, other, &given)? {
                return Ok(None);
            }
        }
        Ok(places.map(|p| (self.same[at], p)))
    }

    /// A model with small arbitrary numbers, none of them 0.
    fn any(&self, g: &mut ChaCha8Rng) -> Result<Diagram> {
        let rows: Vec<Vec<Vec<Rational>>> = self
            .shape
            .variables
            .iter()
            .map(|v| {
                let row = |_| {
                    let weights: Vec<i64> = (0..v.space.size()).map(|_| g.random_range(1..5)).collect();
                    let total: i64 = weights.iter().sum();
                    weights.into_iter().map(|w| Rational::new(w.into(), total.into())).collect()
                };
                (0..v.arrow.source().size()).map(row).collect()
            })
            .collect();
        self.make(|at| Ok(rows[self.same[at]].clone()))
    }

    /// Whether two shapes are the same class, so that looking, however long, cannot
    /// tell them apart. Setting a variable still can: see [`Diagram::set`]. It is so exactly when they join the same variables and
    /// have the same places where two causes that are not joined themselves meet
    /// (Verma and Pearl).
    ///
    /// If arrows are shared, that is not enough, and each class must contain the
    /// other. It is an error if that cannot be settled.
    pub fn equivalent(&self, other: &ModelClass) -> Result<bool> {
        self.alike(other)?;
        let shares = |m: &ModelClass| m.same.iter().enumerate().any(|(at, &first)| at != first);
        if shares(self) || shares(other) {
            return match (self.contains(other)?, other.contains(self)?) {
                (Containment::No { .. }, _) | (_, Containment::No { .. }) => Ok(false),
                (Containment::Yes, Containment::Yes) => Ok(true),
                _ => Err(Error::Malformed("whether these are the same class is not settled".into())),
            };
        }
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
            Containment::Unsettled => panic!("{:?} in {:?}", small.causes(), big.causes()),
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

    /// Shapes on variables with two values each, some made by the same arrow.
    fn sharing(g: &mut ChaCha8Rng, n: usize) -> ModelClass {
        let two = |v: usize| Space::numbered(NAMES[v], 2).unwrap();
        let mut order: Vec<usize> = (0..n).collect();
        (0..n).for_each(|i| order.swap(i, g.random_range(i..n)));
        let mut out = ModelClass::new();
        for at in 0..n {
            let causes: Vec<&str> = order[..at].iter().filter(|_| g.random_range(0..5) < 2).map(|&c| NAMES[c]).collect();
            let like = order[..at].iter().map(|&v| NAMES[v]).find(|like| {
                out.with_same(&two(order[at]), &causes, like).is_ok() && g.random_range(0..4) > 0
            });
            out = match like {
                Some(like) => out.with_same(&two(order[at]), &causes, like).unwrap(),
                None => out.with(&two(order[at]), &causes).unwrap(),
            };
        }
        out
    }

    #[test]
    fn classes_with_shared_arrows_are_compared_with_proof() {
        let g = &mut rng(24);
        let (mut yes, mut no, mut open) = (0, 0, 0);
        for _ in 0..600 {
            let (x, y) = (sharing(g, 3), sharing(g, 3));
            if x.contains(&y).unwrap() == Containment::Unsettled {
                open += 1;
                continue;
            }
            if checked(&x, &y, g) { yes += 1 } else { no += 1 }
        }
        assert!(yes > 30 && no > 100 && open * 20 < yes + no, "{yes} yes, {no} no, {open} open");
    }

    /// A distribution is in the class exactly when it obeys the rules, and then
    /// fitting gives it back.
    #[test]
    fn the_rules_are_all_that_a_class_demands() {
        let g = &mut rng(25);
        let (mut inside, mut outside) = (0, 0);
        for _ in 0..200 {
            let (x, y) = (sharing(g, 4), sharing(g, 4));
            let model = y.any(g).unwrap();
            let obeys = x.rules().iter().all(|r| r.holds(&model).unwrap());
            let back = x.fit(&model.joint(&NAMES[..4]).unwrap()).unwrap();
            assert_eq!(back.joint(&NAMES[..4]).unwrap(), x.express(&model).unwrap().joint(&NAMES[..4]).unwrap());
            assert_eq!(obeys, back.joint(&NAMES[..4]).unwrap() == model.joint(&NAMES[..4]).unwrap());
            if obeys { inside += 1 } else { outside += 1 }
        }
        assert!(inside > 5 && outside > 50, "{inside} inside, {outside} outside");
    }

    #[test]
    fn the_shared_fit_is_the_likeliest() {
        let g = &mut rng(26);
        for _ in 0..60 {
            let m = sharing(g, 4);
            let all = (0..4).fold(Space::unit(), |s, v| s.times(&Space::numbered(NAMES[v], 2).unwrap()));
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
        }
    }

    /// Learning from full cases is fitting their frequencies.
    #[test]
    fn learning_case_by_case_is_fitting_the_frequencies() {
        let g = &mut rng(27);
        for _ in 0..40 {
            let m = sharing(g, 4);
            let cases: Vec<Vec<usize>> =
                (0..300).map(|_| (0..4).map(|_| g.random_range(0..2)).collect()).collect();
            let names: Vec<String> = m.causes().into_iter().map(|c| c.0).collect();
            let all = names.iter().fold(Space::unit(), |s, n| s.times(&Space::numbered(n, 2).unwrap()));
            let mut often = vec![0; 16];
            cases.iter().for_each(|c| often[c.iter().fold(0, |k, x| k * 2 + x)] += 1);
            let data = crate::Counts::drawn(&all, &often).unwrap().frequencies().unwrap();
            assert_eq!(m.learn(&cases, &rat_zero()).unwrap(), m.fit(&data).unwrap());
        }
    }

    #[test]
    fn a_rule_learned_on_short_chains_works_on_long_ones() {
        let state = Space::numbered("s", 2).unwrap();
        let chain = |n| ModelClass::chain(&state, n).unwrap();
        assert_eq!(chain(3).parameters(), 1 + 2);
        assert_eq!(chain(30).parameters(), 1 + 2);
        // 0 to 0 three times and 0 to 1 twice, so 3/5; 1 always goes back
        let cases = [vec![0, 0, 0, 1], vec![0, 1, 0], vec![1, 0, 0], vec![0]];
        let short = chain(4).learn(&cases, &rat_zero()).unwrap();
        let long = chain(20).carry(&short).unwrap();
        let mut p = Rational::new(3.into(), 4.into());
        for k in 1..=20 {
            assert_eq!(long.joint(&[&format!("s {k}")]).unwrap().at(0)[0], p);
            p = &p * Rational::new(3.into(), 5.into()) + (rat_int(1) - &p);
        }
        assert!(chain(4).learn(&[vec![0; 5]], &rat_zero()).is_err());
        assert!(chain(4).learn(&[vec![2]], &rat_zero()).is_err());
        assert!(chain(4).learn(&[], &rat_int(-1)).is_err());
        assert!(chain(2).carry(&chain(1).learn(&[], &rat_zero()).unwrap()).is_err());
        let half = Rational::new(1.into(), 2.into());
        assert_eq!(chain(2).learn(&[], &rat_zero()).unwrap().joint(&["s 2"]).unwrap().at(0)[0], half);
    }

    /// Without sharing, both directions of a chain are the same class. One rule for
    /// all steps tells them apart, from three variables on.
    #[test]
    fn a_shared_rule_gives_time_a_direction() {
        let s = |v: usize| Space::numbered(NAMES[v], 2).unwrap();
        let chain = |order: Vec<usize>, shared: bool| {
            order.windows(2).enumerate().fold(ModelClass::new().with(&s(order[0]), &[]).unwrap(), |m, (i, w)| {
                let causes = [NAMES[w[0]]];
                match shared && i > 0 {
                    true => m.with_same(&s(w[1]), &causes, NAMES[order[1]]).unwrap(),
                    false => m.with(&s(w[1]), &causes).unwrap(),
                }
            })
        };
        for n in 2..=4 {
            let (forwards, backwards) = ((0..n).collect::<Vec<_>>(), (0..n).rev().collect::<Vec<_>>());
            assert!(chain(forwards.clone(), false).equivalent(&chain(backwards.clone(), false)).unwrap());
            let same = chain(forwards.clone(), true).equivalent(&chain(backwards, true)).unwrap();
            assert_eq!(same, n == 2);
            assert!(chain(forwards.clone(), false).contains(&chain(forwards, true)).unwrap() == Containment::Yes);
        }
    }

    /// Two pairs made alike, told in either direction. These are the same class, but
    /// that takes Bayes' rule, not only the shapes, so it is left open.
    #[test]
    fn what_the_shapes_do_not_show_is_left_open() {
        let s = |v: usize| Space::numbered(NAMES[v], 2).unwrap();
        let pairs = |x: [usize; 2], y: [usize; 2]| {
            let first = ModelClass::new().with(&s(x[0]), &[]).unwrap().with(&s(x[1]), &[NAMES[x[0]]]).unwrap();
            let second = first.with_same(&s(y[0]), &[], NAMES[x[0]]).unwrap();
            second.with_same(&s(y[1]), &[NAMES[y[0]]], NAMES[x[1]]).unwrap()
        };
        let (there, back) = (pairs([0, 1], [2, 3]), pairs([1, 0], [3, 2]));
        assert_eq!(there.contains(&back).unwrap(), Containment::Unsettled);
        assert!(there.equivalent(&back).unwrap_err().to_string().contains("not settled"));
        let model = back.any(&mut rng(28)).unwrap();
        let again = there.express(&model).unwrap();
        assert_eq!(again.joint(&NAMES[..4]).unwrap(), model.joint(&NAMES[..4]).unwrap());
    }

    #[test]
    fn only_arrows_between_the_same_values_can_be_shared() {
        let m = ModelClass::new().with(&space(0), &[]).unwrap().with(&space(1), &["a"]).unwrap();
        let c = Space::numbered("c", 3).unwrap();
        assert!(m.with_same(&c, &["a"], "b").is_ok());
        assert!(m.with_same(&c, &["b"], "b").unwrap_err().to_string().contains("different values"));
        assert!(m.with_same(&c, &[], "b").is_err() && m.with_same(&c, &["a"], "a").is_err());
        assert!(m.with_same(&c, &["a"], "z").is_err());
        assert!(m.with_same(&Space::new("c", &["x", "y", "z"]).unwrap(), &["a"], "b").is_err());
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

    /// A million numbers is the limit for an arrow. Ten variables have 1,024 points, and
    /// nothing here needs a table of all points by all points.
    #[test]
    fn ten_variables_are_not_too_many() {
        let names: Vec<String> = (0..10).map(|k| format!("v{k}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let spaces: Vec<Space> = names.iter().map(|n| Space::numbered(n, 2).unwrap()).collect();
        let all = spaces[1..].iter().fold(spaces[0].clone(), |a, b| a.times(b));
        let counts = Counts::drawn(&all, &(0..1024).map(|i| 1 + i * 7919 % 23).collect::<Vec<u64>>()).unwrap();
        let data = counts.frequencies().unwrap();
        let full = (0..10).fold(ModelClass::new(), |c, k| c.with(&spaces[k], &names[..k]).unwrap());
        assert_eq!(full.fit(&data).unwrap(), full.learn_counts(&counts, &rat_int(0)).unwrap());
        assert!(full.gap(&data).unwrap().total().is_zero());
        assert_eq!(full.shortfall(&data, 50, &rat_int(1)).unwrap().shape, crate::Bits::default());
        let pairs = crate::HiddenClass::mixture(&Space::numbered("group", 2).unwrap(), &spaces).unwrap();
        assert!(pairs.gap(&data, 1, 1).unwrap().bits.value() > 0.0);
        let by = &names[..8];
        assert!(crate::adjust(&data, "v8", "1", "v9", by).is_ok());
        assert!(crate::adjusted_effect(&counts, "v8", "v9", by, &[vec![rat_int(0); 2], vec![rat_int(0); 2]], &crate::arrow::tests::r(1, 20)).is_ok());
    }
}
