//! Explaining a quantity: the nearest one that is simple enough.
//!
//! Choose which quantities are allowed, and [`nearest`] finds the one that misses `f` by the
//! least in mean square. Only the choice differs between things with different names:
//!
//! | what is allowed | the nearest is |
//! |---|---|
//! | [`Span::of`] nothing | the mean |
//! | what some [`Information`] settles | the conditional expectation |
//! | [`Span::of`] some quantities, times numbers and added up | the regression on them |
//! | [`Span::patterns`], sums of functions of a few factors each | main effects, then pairs, and so on |
//!
//! [`steps`] allows more and more, and says what each step adds. [`effects`] looks at several
//! choices side by side. Both cut `f` into parts that add up to it. The *sizes* of the parts
//! add up to the variance only if no two parts overlap, and [`Split`] says whether they do.
//! [`overlap`] answers that for all quantities at once.
//!
//! ```rust
//! use iprob::{nearest, rat_int, steps, Arrow, Quantity, Space, Span};
//! let switch = |name| Space::new(name, &["off", "on"]).unwrap();
//! let both = switch("hall").times(&switch("stairs"));
//! let fair = Arrow::uniform(&both).unwrap();
//!
//! // Either switch changes the light. Neither on its own says anything about it.
//! let light = Quantity::event(&both, |i| i == 1 || i == 2);
//! let (single, pairs) = (Span::patterns(&both, 1).unwrap(), Span::patterns(&both, 2).unwrap());
//! assert_eq!(nearest(&fair, &single, &light).unwrap().explained(), &rat_int(0));
//! let split = steps(&fair, &[&single, &pairs], &light).unwrap();
//! assert_eq!(*split.size(1), split.variance()); // it is all in the pair
//! ```

use crate::arrow::{same_space, MAX_ENTRIES};
use crate::explain::table;
use crate::given::View;
use crate::{rat_int, rat_zero, Arrow, Error, Information, Quantity, Rational, Result, Space, Values};

/// A choice of allowed quantities: [`Information`], for all that it settles, or a [`Span`].
/// The constants are always among them, and so are sums and multiples.
pub trait Family {
    /// The allowed quantity nearest to `f`, which has a number for each point of the space.
    /// At a point that never occurs, any number would do.
    fn project(&self, state: &Arrow, f: &[Rational]) -> Result<Vec<Rational>>;

    /// Quantities from which all others are made, as multiples and sums.
    fn makers(&self) -> Result<Vec<Quantity<'_>>>;
}

impl Family for Information<'_> {
    fn project(&self, state: &Arrow, f: &[Rational]) -> Result<Vec<Rational>> {
        let means = self.look(state, f)?.1;
        Ok(self.group().iter().map(|&g| means[g].clone()).collect())
    }

    fn makers(&self) -> Result<Vec<Quantity<'_>>> {
        small(self.space(), self.groups())?;
        Ok((0..self.groups()).map(|g| Quantity::event(self.space(), |i| self.group()[i] == g)).collect())
    }
}

fn small(space: &Space, makers: usize) -> Result<()> {
    if space.size().saturating_mul(makers) > MAX_ENTRIES {
        return Err(Error::Malformed(format!(
            "{makers} quantities on {} points have more than {MAX_ENTRIES} numbers",
            space.size()
        )));
    }
    Ok(())
}

/// All quantities that are made from a few by multiplying them with numbers and adding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span<'a> {
    space: &'a Space,
    /// The first is 1 everywhere.
    makers: Vec<Quantity<'a>>,
}

impl<'a> Span<'a> {
    /// Everything made from `quantities` and a constant. With none, only the constants.
    pub fn of(space: &'a Space, quantities: &[Quantity<'a>]) -> Result<Self> {
        small(space, quantities.len() + 1)?;
        for q in quantities {
            q.on(space)?;
        }
        let one = Quantity::event(space, |_| true);
        Ok(Self { space, makers: std::iter::once(one).chain(quantities.iter().cloned()).collect() })
    }

    /// Sums of functions that each look at no more than `most` factors of the space. With 1
    /// these are the effects of single factors, with 2 there are pairs as well, and with all
    /// the factors it is everything.
    ///
    /// For factors with two points, each pattern is 1 or -1, by whether an even or an odd
    /// number of its factors are at their second point.
    pub fn patterns(space: &'a Space, most: usize) -> Result<Self> {
        let sizes: Vec<usize> = (0..space.factors()).map(|k| space.only(k).size()).collect();
        // how many patterns there are with each number of factors
        let mut count = vec![1usize];
        for n in &sizes {
            count.push(0);
            for k in (1..count.len()).rev() {
                count[k] = count[k].saturating_add(count[k - 1].saturating_mul(n - 1));
            }
        }
        small(space, count.iter().take(most.saturating_add(1)).fold(0, |a, &b| a.saturating_add(b)))?;
        // A pattern picks a contrast for some factors: contrast `c` sets point `c` against
        // the points before it. 0 leaves the factor out.
        let mut picks = vec![vec![]];
        for n in &sizes {
            picks = picks
                .iter()
                .flat_map(|p: &Vec<usize>| (0..*n).map(|c| [&p[..], &[c]].concat()))
                .filter(|p| used(p) <= most)
                .collect();
        }
        picks.sort_by_key(|p| used(p));
        let contrast = |c: usize, at: usize| match at.cmp(&c) {
            _ if c == 0 => 1,
            std::cmp::Ordering::Less => 1,
            std::cmp::Ordering::Equal => -(c as i64),
            std::cmp::Ordering::Greater => 0,
        };
        let points: Vec<Vec<usize>> = (0..space.size()).map(|i| space.split(i)).collect();
        let value = |p: &[usize], i: usize| p.iter().zip(&points[i]).map(|(&c, &at)| rat_int(contrast(c, at))).product();
        Ok(Self { space, makers: picks.iter().map(|p| Quantity::new(space, |i| value(p, i))).collect() })
    }

    /// What everything is made from, starting with the constant 1.
    pub fn quantities(&self) -> &[Quantity<'a>] {
        &self.makers
    }

    /// How much of each of [`Span::quantities`] is in the nearest quantity to `f`. One that
    /// can be made from those before it, wherever `state` can land, gets 0.
    pub fn weights(&self, state: &Arrow, f: &(impl Values + ?Sized)) -> Result<Vec<Rational>> {
        same_space(state.target(), self.space, "these quantities are about something else")?;
        self.solve(state, f.on(self.space)?)
    }

    fn solve(&self, state: &Arrow, f: &[Rational]) -> Result<Vec<Rational>> {
        let mu = state.measure()?;
        let n = self.makers.len();
        // What is left over must not go together with any of the quantities. That is one
        // equation for each.
        let mut rows = vec![vec![rat_zero(); n + 1]; n];
        for i in 0..n {
            let weighed: Vec<Rational> = mu.weights().iter().zip(self.makers[i].values()).map(|(p, v)| p * v).collect();
            let with = |g: &[Rational]| -> Rational {
                weighed.iter().zip(g).filter(|(w, v)| **w != rat_zero() && **v != rat_zero()).map(|(w, v)| w * v).sum()
            };
            for j in i..n {
                rows[i][j] = with(self.makers[j].values());
                rows[j][i] = rows[i][j].clone();
            }
            rows[i][n] = with(f);
        }
        let mut used = vec![false; n];
        for c in 0..n {
            // What is still on the diagonal is the square of what is new in this one.
            if rows[c][c] == rat_zero() {
                continue;
            }
            used[c] = true;
            let pivot = rows[c][c].clone();
            rows[c].iter_mut().for_each(|v| *v /= &pivot);
            let row = rows[c].clone();
            for (_, other) in rows.iter_mut().enumerate().filter(|(i, r)| *i != c && r[c] != rat_zero()) {
                let factor = other[c].clone();
                let changed = other.iter_mut().zip(&row).filter(|(_, r)| **r != rat_zero());
                changed.for_each(|(v, r)| *v -= &factor * r);
            }
        }
        Ok(rows.iter().zip(used).map(|(row, used)| if used { row[n].clone() } else { rat_zero() }).collect())
    }
}

/// How many factors a pattern looks at.
fn used(picks: &[usize]) -> usize {
    picks.iter().filter(|c| **c > 0).count()
}

impl Family for Span<'_> {
    fn project(&self, state: &Arrow, f: &[Rational]) -> Result<Vec<Rational>> {
        let weights = self.weights(state, f)?;
        let mut out = vec![rat_zero(); self.space.size()];
        for (w, q) in weights.iter().zip(&self.makers).filter(|(w, _)| **w != rat_zero()) {
            out.iter_mut().zip(q.values()).for_each(|(o, v)| *o += w * v);
        }
        Ok(out)
    }

    fn makers(&self) -> Result<Vec<Quantity<'_>>> {
        Ok(self.makers.clone())
    }
}

/// What [`nearest`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nearest<'a> {
    quantity: Quantity<'a>,
    explained: Rational,
    left_over: Rational,
}

/// The allowed quantity that misses `f` by the least in mean square, under the distribution
/// `state`.
pub fn nearest<'a>(state: &'a Arrow, allowed: &(impl Family + ?Sized), f: &(impl Values + ?Sized)) -> Result<Nearest<'a>> {
    let mu = state.measure()?;
    let f = f.on(state.target())?;
    let quantity = Quantity::from_vec(state.target(), allowed.project(state, f)?);
    let mean = mu.expectation(f);
    let square = |v: &[Rational]| mu.expectation(&v.iter().map(|v| v * v).collect::<Vec<_>>());
    let explained = square(quantity.values()) - &mean * &mean;
    let left_over = square(f) - &mean * &mean - &explained;
    Ok(Nearest { quantity, explained, left_over })
}

impl<'a> Nearest<'a> {
    /// The nearest quantity itself. At a point that never occurs, its value means nothing.
    pub fn quantity(&self) -> &Quantity<'a> {
        &self.quantity
    }

    /// Its variance: how much of the variance of `f` it accounts for.
    pub fn explained(&self) -> &Rational {
        &self.explained
    }

    /// The mean square by which it misses. Together with [`Nearest::explained`] it is the
    /// variance of `f`.
    pub fn left_over(&self) -> &Rational {
        &self.left_over
    }
}

/// A quantity cut into its mean and parts that add up to the rest of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split<'a> {
    mean: Rational,
    /// The last is what nothing explains. Each has mean 0.
    parts: Vec<Quantity<'a>>,
    /// The mean of the product of each two parts.
    products: Vec<Vec<Rational>>,
}

/// Allow more and more, and see what each step adds: the nearest quantity in each family,
/// less the one before. If each family holds the one before it, no parts overlap.
pub fn steps<'a>(state: &'a Arrow, allowed: &[&dyn Family], f: &(impl Values + ?Sized)) -> Result<Split<'a>> {
    split(state, allowed, f, true)
}

/// What each family explains on its own, side by side. The last part is what is left after
/// taking all of them away, which is less than nothing explains if they overlap.
pub fn effects<'a>(state: &'a Arrow, allowed: &[&dyn Family], f: &(impl Values + ?Sized)) -> Result<Split<'a>> {
    split(state, allowed, f, false)
}

fn split<'a>(state: &'a Arrow, allowed: &[&dyn Family], f: &(impl Values + ?Sized), in_turn: bool) -> Result<Split<'a>> {
    let (mu, space) = (state.measure()?, state.target());
    let f = f.on(space)?;
    let mean = mu.expectation(f);
    let mut before = Quantity::new(space, |_| mean.clone());
    let mut rest = Quantity::of(space, f)?.minus(&before)?;
    let mut parts = vec![];
    for family in allowed {
        let found = Quantity::from_vec(space, family.project(state, f)?);
        let part = found.minus(&before)?;
        rest = rest.minus(&part)?;
        parts.push(part);
        if in_turn {
            before = found;
        }
    }
    parts.push(Quantity::from_vec(space, rest.values().to_vec()));
    let product = |a: &Quantity, b: &Quantity| Ok(mu.expectation(a.times(b)?.values()));
    let products = parts.iter().map(|a| parts.iter().map(|b| product(a, b)).collect()).collect::<Result<_>>()?;
    Ok(Split { mean, parts, products })
}

impl<'a> Split<'a> {
    /// The mean of the quantity.
    pub fn mean(&self) -> &Rational {
        &self.mean
    }

    /// One part for each family, in order, and then what is left. With the mean they add up
    /// to the quantity.
    pub fn parts(&self) -> &[Quantity<'a>] {
        &self.parts
    }

    /// The size of a part: its variance.
    ///
    /// # Panics
    ///
    /// When there is no such part.
    pub fn size(&self, part: usize) -> &Rational {
        &self.products[part][part]
    }

    /// The variance of the quantity.
    pub fn variance(&self) -> Rational {
        self.products.iter().flatten().sum()
    }

    /// The pairs of parts that overlap, with their covariance. If there are none, the sizes
    /// add up to the variance.
    pub fn overlaps(&self) -> Vec<(usize, usize, &Rational)> {
        let pairs = (0..self.parts.len()).flat_map(|j| (0..j).map(move |i| (i, j)));
        pairs.map(|(i, j)| (i, j, &self.products[i][j])).filter(|(_, _, v)| **v != rat_zero()).collect()
    }

    /// The sizes as a table, as plain text. `names` are for the parts before the last.
    pub fn describe(&self, names: &[&str]) -> String {
        let variance = self.variance();
        let name = |k: usize| match names.get(k) {
            _ if k + 1 == self.parts.len() => "left over".into(),
            Some(name) => name.to_string(),
            None => format!("part {}", k + 1),
        };
        let mut rows = vec![vec!["part".into(), "size".into(), "share".into()]];
        rows.extend((0..self.parts.len()).map(|k| {
            let share = if variance == rat_zero() { "-".into() } else { (self.size(k) / &variance).to_string() };
            vec![name(k), self.size(k).to_string(), share]
        }));
        let mut out = format!("{}\nVariance: {variance}.", table(&rows));
        let overlaps = self.overlaps();
        if !overlaps.is_empty() {
            let pairs: Vec<String> = overlaps.iter().map(|(i, j, _)| format!("{} and {}", name(*i), name(*j))).collect();
            out += &format!(" The sizes do not add up to it, because these overlap: {}.", pairs.join("; "));
        }
        out + "\n"
    }
}

/// Whether the effects of two families can overlap, for any quantity at all. `None` if they
/// never do. Otherwise a quantity of the second family that the first partly explains.
///
/// For two pieces of [`Information`], `None` means that they are independent.
pub fn overlap<'b>(state: &Arrow, first: &dyn Family, second: &'b dyn Family) -> Result<Option<Quantity<'b>>> {
    let mu = state.measure()?;
    for q in second.makers()? {
        let mean = mu.expectation(q.on(state.target())?);
        let found = first.project(state, q.values())?;
        if mu.weights().iter().zip(&found).any(|(p, v)| *p != rat_zero() && *v != mean) {
            return Ok(Some(q));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng, space};
    use crate::{best_linear_predictor, given, rat_abs, rat_one};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn any<'a>(g: &mut ChaCha8Rng, space: &'a Space) -> Quantity<'a> {
        Quantity::new(space, |_| r(g.random_range(-4..5), g.random_range(1..4)))
    }

    fn info<'a>(g: &mut ChaCha8Rng, space: &'a Space) -> Information<'a> {
        Information::by(space, |_| g.random_range(0..3))
    }

    fn cube() -> Space {
        ["a", "b", "c"].iter().fold(Space::unit(), |s, n| s.times(&Space::numbered(n, 2).unwrap()))
    }

    /// Whether two quantities are the same wherever the state can land.
    fn alike(state: &Arrow, a: &Quantity, b: &Quantity) -> bool {
        let gap = a.minus(b).unwrap().map(rat_abs);
        gap.mean(state).unwrap() == rat_zero()
    }

    #[test]
    fn nothing_allowed_is_nearer() {
        let g = &mut rng(91);
        let mut repeats = 0;
        for _ in 0..60 {
            let s = space(g, "s").times(&space(g, "t"));
            let state = random(g, &Space::unit(), &s);
            let (f, x, y) = (any(g, &s), any(g, &s), any(g, &s));
            // the third says nothing new, so there are many right weights
            let span = Span::of(&s, &[x.clone(), y.clone(), x.plus(&y).unwrap()]).unwrap();
            repeats += (span.weights(&state, &f).unwrap()[3] == rat_zero()) as usize;
            let (seen, line) = (info(g, &s), span);
            for family in [&seen as &dyn Family, &line] {
                let found = nearest(&state, family, &f).unwrap();
                let miss = |q: &Quantity| {
                    let gap = f.minus(q).unwrap();
                    gap.times(&gap).unwrap().mean(&state).unwrap()
                };
                assert_eq!(*found.left_over(), miss(found.quantity()));
                // it is allowed, and what is left goes together with nothing allowed
                assert!(alike(&state, nearest(&state, family, found.quantity()).unwrap().quantity(), found.quantity()));
                let left = f.minus(found.quantity()).unwrap();
                for q in family.makers().unwrap() {
                    assert_eq!(left.times(&q).unwrap().mean(&state).unwrap(), rat_zero());
                    let by = r(g.random_range(-3..4), 2);
                    let other = found.quantity().plus(&q.map(|v| v * &by)).unwrap();
                    assert!(miss(&other) >= *found.left_over());
                }
            }
        }
        assert_eq!(repeats, 60);
    }

    #[test]
    fn conditioning_and_regression_are_cases_of_it() {
        let g = &mut rng(92);
        let mut lines = 0;
        for _ in 0..90 {
            let s = space(g, "s").times(&space(g, "t"));
            let state = random(g, &Space::unit(), &s);
            let (f, x, y) = (any(g, &s), any(g, &s), any(g, &s));
            let seen = info(g, &s);
            let (found, want) = (nearest(&state, &seen, &f).unwrap(), given(&state, &seen, &f).unwrap());
            assert_eq!((found.explained(), found.left_over()), (&want.explained(), &want.left_over()));
            assert!((0..s.size()).all(|i| want.at(seen.group()[i]).is_none_or(|m| *m == found.quantity().values()[i])));

            let xs = [x.values().to_vec(), y.values().to_vec()];
            if let Ok(line) = best_linear_predictor(&state.measure().unwrap(), f.values(), &xs) {
                let weights = Span::of(&s, &[x, y]).unwrap().weights(&state, &f).unwrap();
                assert_eq!((&weights[0], &weights[1..]), (&line.alpha, &line.beta[..]));
                lines += 1;
            }
            let none = nearest(&state, &Span::of(&s, &[]).unwrap(), &f).unwrap();
            assert_eq!((none.explained(), &none.quantity().values()[0]), (&rat_zero(), &f.mean(&state).unwrap()));
        }
        assert!(lines > 30, "only {lines} regressions had one answer");
    }

    #[test]
    fn patterns_hold_exactly_the_sums_of_functions_of_so_many_factors() {
        let g = &mut rng(93);
        for _ in 0..12 {
            let s = ["a", "b", "c"].iter().fold(Space::unit(), |s, n| s.times(&Space::numbered(n, g.random_range(1..4)).unwrap()));
            let fair = Arrow::uniform(&s).unwrap();
            let by = [(0, vec![vec![]]), (1, vec![vec!["a"], vec!["b"], vec!["c"]]), (2, vec![vec!["a", "b"], vec!["a", "c"], vec!["b", "c"]])];
            for (most, sets) in by {
                let span = Span::patterns(&s, most).unwrap();
                // each is new, and is one of the functions it should be
                for (k, q) in span.quantities().iter().enumerate() {
                    let weights = span.weights(&fair, q).unwrap();
                    assert!(weights.iter().enumerate().all(|(j, w)| *w == rat_int((j == k) as i64)));
                    assert!(sets.iter().any(|names| Information::factors(&s, names).unwrap().settles(q).unwrap()));
                }
                // and all of those functions are there
                for names in sets {
                    for q in Information::factors(&s, &names).unwrap().makers().unwrap() {
                        assert_eq!(*nearest(&fair, &span, &q).unwrap().left_over(), rat_zero());
                    }
                }
            }
            assert_eq!(Span::patterns(&s, 3).unwrap().quantities().len(), s.size());
            assert_eq!(Span::patterns(&s, 9).unwrap(), Span::patterns(&s, 3).unwrap());
        }
    }

    /// Pairs of three switches settle everything as information, but as patterns they do not
    /// hold the product of all three.
    #[test]
    fn patterns_are_not_information() {
        let s = cube();
        let fair = Arrow::uniform(&s).unwrap();
        let pairs = Span::patterns(&s, 2).unwrap();
        let known = pairs.quantities().iter().fold(Information::nothing(&s), |all, q| {
            all.with(&Information::value(&s, q).unwrap()).unwrap()
        });
        assert_eq!(known, Information::everything(&s));
        let odd = Quantity::event(&s, |i| i.count_ones() % 2 == 1);
        assert_eq!(*nearest(&fair, &pairs, &odd).unwrap().explained(), rat_zero());
        assert_eq!(*nearest(&fair, &known, &odd).unwrap().left_over(), rat_zero());
    }

    #[test]
    fn steps_that_hold_each_other_never_overlap() {
        let g = &mut rng(94);
        for _ in 0..40 {
            let s = cube();
            let state = random(g, &Space::unit(), &s);
            let f = any(g, &s);
            let spans: Vec<Span> = (1..4).map(|k| Span::patterns(&s, k).unwrap()).collect();
            let (some, more) = (info(g, &s), info(g, &s));
            let more = some.with(&more).unwrap();
            let chains: [Vec<&dyn Family>; 2] = [spans.iter().map(|s| s as &dyn Family).collect(), vec![&some, &more]];
            for chain in chains {
                let split = steps(&state, &chain, &f).unwrap();
                assert_eq!(split.overlaps(), []);
                let sizes: Rational = (0..split.parts().len()).map(|k| split.size(k)).sum();
                let gap = f.map(|v| v - split.mean());
                assert_eq!(sizes, gap.times(&gap).unwrap().mean(&state).unwrap());
                assert_eq!(sizes, split.variance());
                let whole = split.parts().iter().fold(gap.map(|_| split.mean().clone()), |sum, p| sum.plus(p).unwrap());
                assert_eq!(whole, f);
                assert_eq!(split.size(chain.len()), nearest(&state, *chain.last().unwrap(), &f).unwrap().left_over());
            }
        }
    }

    /// Effects side by side can overlap exactly when the two are not independent.
    #[test]
    fn effects_overlap_unless_independent() {
        let g = &mut rng(95);
        let (mut apart, mut tangled) = (0, 0);
        for round in 0..60 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            let s = a.times(&b);
            let state = match round % 2 {
                0 => random(g, &Space::unit(), &a).beside(&random(g, &Space::unit(), &b)).unwrap(),
                _ => random(g, &Space::unit(), &s),
            };
            let (x, y) = (Information::factors(&s, &["a"]).unwrap(), Information::factors(&s, &["b"]).unwrap());
            let (p, q) = (state.then(&Arrow::wires(&s, &[0]).unwrap()).unwrap(), state.then(&Arrow::wires(&s, &[1]).unwrap()).unwrap());
            let independent = p.beside(&q).unwrap().at(0) == state.at(0);
            match overlap(&state, &x, &y).unwrap() {
                None => {
                    assert!(independent);
                    let f = any(g, &s);
                    let split = effects(&state, &[&x, &y], &f).unwrap();
                    assert!(split.overlaps().is_empty());
                    apart += 1;
                }
                Some(q) => {
                    assert!(!independent && y.settles(&q).unwrap());
                    // that quantity is explained by both, so its parts are more than it
                    let split = effects(&state, &[&x, &y], &q).unwrap();
                    assert!(!split.overlaps().is_empty());
                    assert!(split.size(0) + split.size(1) > split.variance());
                    assert!(split.describe(&["a", "b"]).contains("a and b"));
                    tangled += 1;
                }
            }
        }
        assert!(apart >= 30 && tangled > 10, "{apart} independent, {tangled} not");
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let (coin, side) = (Space::numbered("coin", 2).unwrap(), Space::numbered("side", 2).unwrap());
        let toss = Arrow::uniform(&coin).unwrap();
        let (x, y) = (Quantity::event(&coin, |i| i == 0), Quantity::event(&side, |i| i == 0));
        let (mine, other) = (Span::of(&coin, &[]).unwrap(), Span::of(&side, &[y.clone()]).unwrap());
        assert!(Span::of(&coin, &[y.clone()]).is_err());
        assert!(nearest(&toss, &other, &x).is_err() && nearest(&toss, &mine, &y).is_err());
        assert!(nearest(&toss, &Information::everything(&side), &x).is_err());
        assert!(nearest(&Arrow::identity(&coin).unwrap(), &mine, &x).is_err());
        assert!(steps(&toss, &[&mine, &other], &x).is_err() && effects(&toss, &[&other], &x).is_err());
        assert!(overlap(&toss, &mine, &other).is_err() && overlap(&toss, &other, &mine).is_err());
        let many = (0..15).fold(Space::unit(), |s, i| s.times(&Space::numbered(&i.to_string(), 2).unwrap()));
        assert!(Span::patterns(&many, 1).is_ok() && Span::patterns(&many, 2).is_err());
        assert!(Span::patterns(&many, usize::MAX).is_err());
        let still = effects(&toss, &[&mine], &x.map(|_| rat_one())).unwrap();
        assert!(still.variance() == rat_zero() && still.describe(&[]).contains("part 1"));
    }
}
