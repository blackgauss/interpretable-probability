//! Information: which points of a space can be told apart.
//!
//! [`Information`] puts the points into groups. Points in different groups can be told
//! apart, points in the same group cannot. (This is a σ-algebra on a finite space, and the
//! groups are its atoms.) It says nothing about chances, so it can be worked out once and
//! used with any distribution.
//!
//! | the question | the call |
//! |---|---|
//! | Does this tell at least as much as that? | [`Information::tells`] |
//! | What do they tell together? | [`Information::with`] |
//! | What do both tell, each on its own? | [`Information::shared`] |
//! | Does it settle the value of a quantity? | [`Information::settles`] |
//! | What is the best guess from it? | [`crate::given()`] |
//!
//! It is one number per point. Conditioning on it goes through the points once and never
//! builds a table of an arrow, so it also works where that table would be too large.
//!
//! ```rust
//! use iprob::{Information, Space};
//! let die = |name| Space::new(name, &["1", "2", "3", "4", "5", "6"]).unwrap();
//! let both = die("first").times(&die("second"));
//! let (a, b) = (|i: usize| i as i64 / 6, |i: usize| i as i64 % 6);
//!
//! let total = Information::by(&both, |i| a(i) + b(i));
//! let gap = Information::by(&both, |i| a(i) - b(i));
//! assert_eq!(total.with(&gap).unwrap(), Information::everything(&both));
//! // on their own, both tell whether the total is even, and that is all they share
//! assert_eq!(total.shared(&gap).unwrap(), Information::by(&both, |i| (a(i) + b(i)) % 2));
//! ```

use std::collections::BTreeMap;

use crate::arrow::same_space;
use crate::given::View;
use crate::{rat_zero, Arrow, AtomSpace, Error, Rational, Result, Space, Values};

/// Which points of a space can be told apart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Information<'a> {
    space: &'a Space,
    /// The group of each point. Groups are numbered as they first appear, so two of these
    /// are equal exactly when they tell the same.
    group: Vec<usize>,
    groups: usize,
}

impl<'a> Information<'a> {
    /// What you know when you know `key(i)` for the point `i`, and nothing else.
    pub fn by<K: Ord>(space: &'a Space, key: impl FnMut(usize) -> K) -> Self {
        let mut names = BTreeMap::new();
        let group = (0..space.size())
            .map(key)
            .map(|k| {
                let next = names.len();
                *names.entry(k).or_insert(next)
            })
            .collect();
        Self { space, group, groups: names.len() }
    }

    /// No two points can be told apart.
    pub fn nothing(space: &'a Space) -> Self {
        Self::by(space, |_| ())
    }

    /// All points can be told apart.
    pub fn everything(space: &'a Space) -> Self {
        Self::by(space, |i| i)
    }

    /// Knowing the factors with these names.
    pub fn factors(space: &'a Space, names: &[&str]) -> Result<Self> {
        let picks = names.iter().map(|n| space.factor(n)).collect::<Result<Vec<_>>>()?;
        Ok(Self::by(space, |i| {
            let at = space.split(i);
            picks.iter().map(|&k| at[k]).collect::<Vec<_>>()
        }))
    }

    /// Knowing the value of a quantity.
    pub fn value(space: &'a Space, of: &(impl Values + ?Sized)) -> Result<Self> {
        let values = of.on(space)?;
        Ok(Self::by(space, |i| &values[i]))
    }

    /// Knowing where a function sends the point. An arrow with chance in it is refused,
    /// because what it shows is not decided by the point.
    pub fn after(function: &'a Arrow) -> Result<Self> {
        if !function.is_function() {
            return Err(Error::Malformed("only an arrow without chance groups the points".into()));
        }
        Ok(Self::by(function.source(), |x| function.at(x).iter().position(|p| *p != rat_zero())))
    }

    /// The groups of a partition.
    pub fn of_atoms(space: &'a Space, atoms: &AtomSpace) -> Result<Self> {
        if atoms.n() != space.size() {
            return Err(Error::SizeMismatch { got: atoms.n(), want: space.size() });
        }
        let mut group = vec![0; atoms.n()];
        for (k, atom) in atoms.atoms().iter().enumerate() {
            atom.iter().for_each(|&i| group[i] = k);
        }
        Ok(Self::by(space, |i| group[i]))
    }

    /// The groups as a partition.
    pub fn atoms(&self) -> AtomSpace {
        crate::classification(&self.group)
    }

    /// The space it is about.
    pub fn space(&self) -> &'a Space {
        self.space
    }

    /// How many groups there are.
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// The group of each point.
    pub fn group(&self) -> &[usize] {
        &self.group
    }

    fn same(&self, other: &Information) -> Result<()> {
        same_space(other.space, self.space, "the information is about something else")
    }

    /// Whether this tells at least as much as `other`: points that `other` can tell apart,
    /// this can too.
    pub fn tells(&self, other: &Information) -> Result<bool> {
        self.same(other)?;
        Ok(self.decides(&other.group))
    }

    /// Whether it settles the value of a quantity: the same number throughout each group.
    pub fn settles(&self, quantity: &(impl Values + ?Sized)) -> Result<bool> {
        Ok(self.decides(quantity.on(self.space)?))
    }

    fn decides<T: PartialEq>(&self, values: &[T]) -> bool {
        let mut first = vec![None; self.groups];
        self.group.iter().zip(values).all(|(&g, v)| *first[g].get_or_insert(v) == v)
    }

    /// What the two tell together.
    pub fn with(&self, other: &Information) -> Result<Self> {
        self.same(other)?;
        Ok(Self::by(self.space, |i| (self.group[i], other.group[i])))
    }

    /// What each of the two tells on its own. This is about certainty: two quantities that
    /// usually agree can still share nothing.
    pub fn shared(&self, other: &Information) -> Result<Self> {
        self.same(other)?;
        // Join the groups of the one to the groups of the other that they overlap. `up`
        // leads from each group to one that stands for all it is joined to.
        let mut up: Vec<usize> = (0..self.groups + other.groups).collect();
        fn top(up: &mut [usize], mut k: usize) -> usize {
            while up[k] != k {
                up[k] = up[up[k]];
                k = up[k];
            }
            k
        }
        for (&a, &b) in self.group.iter().zip(&other.group) {
            let (a, b) = (top(&mut up, a), top(&mut up, self.groups + b));
            up[a] = b;
        }
        Ok(Self::by(self.space, |i| top(&mut up, self.group[i])))
    }

    /// The groups as a space, each named after the points in it.
    pub fn shows(&self) -> Space {
        let mut members = vec![(String::new(), 0usize); self.groups];
        for (i, &g) in self.group.iter().enumerate() {
            let (label, count) = &mut members[g];
            if *count < 3 {
                *label += if *count == 0 { "" } else { " | " };
                *label += &self.space.label(i);
            }
            *count += 1;
        }
        let labels: Vec<String> = members
            .into_iter()
            .map(|(label, count)| if count > 3 { format!("{label} | {} more", count - 3) } else { label })
            .collect();
        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
        // odd labels in the space itself could make two groups look alike
        let name = format!("{} seen", self.space.name());
        Space::new(&name, &labels).or_else(|_| Space::numbered(&name, self.groups)).expect("a space has a point")
    }

    /// The function that sends each point to its group.
    pub fn arrow(&self) -> Result<Arrow> {
        Arrow::function(self.space, &self.shows(), |i| self.group[i])
    }
}

impl View for Information<'_> {
    fn look(&self, state: &Arrow, f: &[Rational]) -> Result<(Arrow, Vec<Rational>)> {
        same_space(state.target(), self.space, "the information is about something else")?;
        let mut chances = vec![rat_zero(); self.groups];
        let mut sums = vec![rat_zero(); self.groups];
        for ((&g, p), v) in self.group.iter().zip(state.at(0)).zip(f) {
            chances[g] += p;
            sums[g] += p * v;
        }
        let mean: Rational = sums.iter().sum();
        let means = sums.into_iter().zip(&chances).map(|(s, p)| if *p == rat_zero() { mean.clone() } else { s / p });
        let means = means.collect();
        Ok((Arrow::state(&self.shows(), &chances)?, means))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng, space};
    use crate::{given, rat_int, Quantity};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn any<'a>(g: &mut ChaCha8Rng, space: &'a Space) -> Information<'a> {
        let most = g.random_range(1..=space.size());
        Information::by(space, |_| g.random_range(0..most))
    }

    /// All ways to group four points, so the laws below are checked in full.
    fn all(space: &Space) -> Vec<Information<'_>> {
        let mut out: Vec<Information> = vec![];
        for code in 0..256usize {
            let one = Information::by(space, |i| code >> (2 * i) & 3);
            if !out.contains(&one) {
                out.push(one);
            }
        }
        out
    }

    #[test]
    fn together_is_the_least_that_tells_both_and_shared_the_most_that_both_tell() {
        let four = Space::numbered("four", 4).unwrap();
        let all = all(&four);
        assert_eq!(all.len(), 15); // the number of partitions of four things
        for a in &all {
            for b in &all {
                let (with, shared) = (a.with(b).unwrap(), a.shared(b).unwrap());
                assert_eq!((&with, &shared), (&b.with(a).unwrap(), &b.shared(a).unwrap()));
                assert_eq!(a.tells(b).unwrap() && b.tells(a).unwrap(), a == b);
                for c in &all {
                    let tells = |x: &Information, y: &Information| x.tells(y).unwrap();
                    assert_eq!(tells(c, &with), tells(c, a) && tells(c, b));
                    assert_eq!(tells(&shared, c), tells(a, c) && tells(b, c));
                }
            }
        }
    }

    /// The events that information settles are a σ-algebra, and it can be got back from them.
    #[test]
    fn it_is_the_same_as_the_events_it_settles() {
        let four = Space::numbered("four", 4).unwrap();
        let events: Vec<Quantity> = (0..16).map(|code| Quantity::event(&four, |i| code >> i & 1 == 1)).collect();
        for a in &all(&four) {
            let settled: Vec<&Quantity> = events.iter().filter(|e| a.settles(*e).unwrap()).collect();
            assert_eq!(settled.len(), 1 << a.groups());
            for x in &settled {
                assert!(settled.contains(&&x.not().unwrap()));
                assert!(settled.iter().all(|y| settled.contains(&&x.or(y).unwrap())));
            }
            let back = settled.iter().fold(Information::nothing(&four), |all, e| {
                all.with(&Information::value(&four, *e).unwrap()).unwrap()
            });
            assert_eq!(back, *a);
            // what both settle is what the shared information settles
            for b in &all(&four) {
                let shared = a.shared(b).unwrap();
                assert!(events.iter().all(|e| {
                    shared.settles(e).unwrap() == (a.settles(e).unwrap() && b.settles(e).unwrap())
                }));
            }
        }
    }

    #[test]
    fn conditioning_on_it_is_conditioning_on_its_arrow() {
        let g = &mut rng(84);
        let mut never = 0;
        for _ in 0..80 {
            let s = space(g, "s");
            let state = random(g, &Space::unit(), &s);
            let f = Quantity::new(&s, |_| r(g.random_range(-9..10), g.random_range(1..4)));
            let info = any(g, &s);
            let (quick, slow) = (given(&state, &info, &f).unwrap(), given(&state, &info.arrow().unwrap(), &f).unwrap());
            assert_eq!(quick, slow);
            never += (0..info.groups()).filter(|&y| quick.at(y).is_none()).count();
            // settled quantities come back as they are, and less information explains less
            assert!(given(&state, &Information::value(&s, &f).unwrap(), &f).unwrap().left_over() == rat_zero());
            let less = info.shared(&any(g, &s)).unwrap();
            assert!(given(&state, &less, &f).unwrap().explained() <= quick.explained());
        }
        assert!(never > 5, "only {never} groups were never shown");
    }

    #[test]
    fn all_ways_to_say_the_same_agree() {
        let g = &mut rng(85);
        for _ in 0..40 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            let both = a.times(&b);
            let first = Information::factors(&both, &["a"]).unwrap();
            let forget = Arrow::wires(&both, &[0]).unwrap();
            assert_eq!(Information::after(&forget).unwrap(), first);
            assert_eq!(Information::by(&both, |i| i / b.size()), first);
            let second = Information::factors(&both, &["b"]).unwrap();
            assert_eq!(first.with(&second).unwrap(), Information::everything(&both));
            assert_eq!(first.shared(&second).unwrap(), Information::nothing(&both));
            assert_eq!(Information::factors(&both, &[]).unwrap(), Information::nothing(&both));
            // and the partitions agree on which is finer
            let (x, y) = (any(g, &both), any(g, &both));
            assert_eq!(Information::of_atoms(&both, &x.atoms()).unwrap(), x);
            for (x, y) in [(&x, &y), (&x.with(&y).unwrap(), &y)] {
                assert_eq!(x.tells(y).unwrap(), y.atoms().refine(&x.atoms()));
            }
        }
    }

    /// The arrow for this would have 400 million numbers.
    #[test]
    fn it_needs_no_table() {
        let n = 20_000;
        let many = Space::numbered("case", n).unwrap();
        let state = Arrow::uniform(&many).unwrap();
        let f = Quantity::new(&many, |i| rat_int(i as i64 % 7));
        let all = Information::everything(&many);
        assert!(all.arrow().is_err());
        assert_eq!(given(&state, &all, &f).unwrap().left_over(), rat_zero());
        let week = Information::by(&many, |i| i % 7);
        let found = given(&state, &week, &f).unwrap();
        assert!((0..7).all(|d| found.at(d) == Some(&rat_int(d as i64))));
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let (coin, side) = (Space::numbered("coin", 2).unwrap(), Space::numbered("side", 2).unwrap());
        let (a, b) = (Information::everything(&coin), Information::everything(&side));
        assert!(a.tells(&b).is_err() && a.with(&b).is_err() && a.shared(&b).is_err());
        assert!(a.settles(&Quantity::event(&side, |i| i == 0)).is_err());
        assert!(given(&Arrow::uniform(&side).unwrap(), &a, &[r(1, 1), r(0, 1)]).is_err());
        assert!(given(&Arrow::identity(&coin).unwrap(), &a, &[r(1, 1), r(0, 1)]).is_err());
        assert!(Information::factors(&coin, &["side"]).is_err());
        assert!(Information::of_atoms(&coin, &AtomSpace::new(&[vec![0, 1, 2]]).unwrap()).is_err());
        let noisy = Arrow::new(&coin, &side, &[vec![r(1, 2), r(1, 2)], vec![r(0, 1), r(1, 1)]]).unwrap();
        assert!(Information::after(&noisy).is_err());
        // two groups that would be called the same get numbers instead
        let odd = Space::new("odd", &["a", "b", "a | b"]).unwrap();
        assert_eq!(Information::by(&odd, |i| i / 2).shows().label(1), "1");
    }
}
