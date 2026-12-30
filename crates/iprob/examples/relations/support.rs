//! Which outputs can follow an input, without working out how likely they are.
//!
//! A row of chances is read as the places where it is above 0. That is all that is kept, so the
//! results here are sets and never chances. Two ways to get somewhere make it possible once.
//!
//! Most of what one may want has no function here, because it is one line without it:
//!
//! | wanted | how |
//! |---|---|
//! | backwards | [`reached`] with predecessors: a scan of the column, or `Relation::into` if there is an index |
//! | the pairs that two arrows side by side can reach | each of `positive(a.at(i))` with each of `positive(b.at(j))` |
//! | exactly t steps | [`reached`] t times; for no steps it is the start itself |
//! | any number of steps | add what is [`reached`] to the start until nothing is new |
//! | one step or more | the same, but starting from what is [`reached`] first |
//!
//! Outside its tests this file uses nothing but `iprob` and the number types, and gives back `iprob::Result`. So
//! another example can include the same file.

use iprob::{Arrow, Error, Rational, Result};
use std::collections::BTreeSet;

/// Whether it is above 0. This is exact, however small it is. The denominator is never 0, so the two
/// signs are equal only then. No zero is made to compare with.
fn above(p: &Rational) -> bool {
    p.numer().sign() == p.denom().sign()
}

/// The places of a row that are above 0, going up. A row of chances has nothing below 0. In other
/// rows a number below 0 is left out too, so this must not be used to skip terms of a sum there.
pub fn positive(row: &[Rational]) -> impl Iterator<Item = usize> + Clone + '_ {
    row.iter().enumerate().filter(|(_, p)| above(p)).map(|(k, _)| k)
}

/// Where one more step can lead from any of these places. `next` gives the successors of a place,
/// which can be none. With predecessors instead it goes backwards.
pub fn reached<I: IntoIterator<Item = usize>>(from: impl IntoIterator<Item = usize>, next: impl Fn(usize) -> I) -> BTreeSet<usize> {
    from.into_iter().flat_map(next).collect()
}

/// The first arrow has to end on the space where the next one starts: the same names, and the
/// same labels in the same order. An equal number of points is not enough.
fn meet(first: &Arrow, next: &Arrow) -> Result<()> {
    if first.target() == next.source() {
        return Ok(());
    }
    Err(Error::Malformed(format!("`{}` is not the space `{}`, or its points differ", first.target().name(), next.source().name())))
}

/// For each input the outputs that are possible after both arrows.
pub fn composed(first: &Arrow, next: &Arrow) -> Result<Vec<BTreeSet<usize>>> {
    meet(first, next)?;
    Ok((0..first.source().size()).map(|x| reached(positive(first.at(x)), |h| positive(next.at(h)))).collect())
}

/// Every place in between by which `y` can follow `x`. If there is none, each place that `x`
/// leads to was looked at, so `y` cannot follow.
pub fn between(first: &Arrow, next: &Arrow, x: usize, y: usize) -> Result<Vec<usize>> {
    meet(first, next)?;
    if x >= first.source().size() || y >= next.target().size() {
        return Err(Error::IndexOutOfBounds(if x >= first.source().size() { x } else { y }));
    }
    Ok(positive(first.at(x)).filter(|&h| above(&next.at(h)[y])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use iprob::{rat_int, Space};
    use iprob_symmetry::Relation;

    /// Any relation of `n` by `m`, by number. The bit `i * m + j` says whether `i` leads to `j`, so
    /// these are all of them, also those with empty rows.
    fn step(bits: usize, m: usize) -> impl Fn(usize) -> Vec<usize> + Copy {
        move |i| (0..m).filter(|j| bits >> (i * m + j) & 1 == 1).collect()
    }

    fn all(points: usize, next: impl Fn(usize) -> Vec<usize>) -> Vec<BTreeSet<usize>> {
        (0..points).map(|i| next(i).into_iter().collect()).collect()
    }

    /// An arrow for each relation without an empty row. The chances in a row are not equal.
    fn arrows(from: &Space, to: &Space) -> Vec<Arrow> {
        let (n, m) = (from.size(), to.size());
        let row = |to: Vec<usize>| -> Vec<Rational> {
            let total: usize = to.iter().map(|j| j + 1).sum();
            (0..m).map(|j| if to.contains(&j) { Rational::new((j + 1).into(), total.into()) } else { rat_int(0) }).collect()
        };
        let full = (0..1 << (n * m)).filter(|&bits| (0..n).all(|i| !step(bits, m)(i).is_empty()));
        full.map(|bits| Arrow::new(from, to, &(0..n).map(|i| row(step(bits, m)(i))).collect::<Vec<_>>()).unwrap()).collect()
    }

    /// The places that are not 0, found by comparing and not by a sign.
    fn support(table: &Arrow) -> Vec<BTreeSet<usize>> {
        table.kernel().rows().iter().map(|row| (0..row.len()).filter(|&k| row[k] != rat_int(0)).collect()).collect()
    }

    fn numbered<const N: usize>(all: [(&str, usize); N]) -> [Space; N] {
        all.map(|(name, n)| Space::numbered(name, n).unwrap())
    }

    #[test]
    fn a_number_counts_if_it_is_above_zero() {
        let tiny = Rational::new(1.into(), num_bigint::BigInt::from(10).pow(400));
        assert_eq!(iprob::rat_f64(&tiny), 0.0);
        let row = [rat_int(0), tiny.clone(), rat_int(1) - tiny, rat_int(-1)];
        assert_eq!(positive(&row).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(positive(&[]).count(), 0);
        // signs that nobody has moved to the numerator yet
        let raw = [(-1, -2), (1, -2), (0, -2), (1, 2)].map(|(a, b): (i64, i64)| Rational::new_raw(a.into(), b.into()));
        assert_eq!(positive(&raw).collect::<Vec<_>>(), [0, 3]);
    }

    /// All 49 by 27 pairs of supports that arrows of these sizes can have.
    #[test]
    fn following_edges_gives_the_support_of_the_composition() {
        let [x, h, y] = numbered([("x", 2), ("h", 3), ("y", 2)]);
        let (firsts, nexts) = (arrows(&x, &h), arrows(&h, &y));
        assert_eq!([firsts.len(), nexts.len()], [49, 27]);
        for (a, b) in firsts.iter().flat_map(|a| nexts.iter().map(move |b| (a, b))) {
            let want = support(&a.then(b).unwrap());
            assert_eq!(composed(a, b).unwrap(), want);
            for (i, j) in (0..2).flat_map(|i| (0..2).map(move |j| (i, j))) {
                let ways: Vec<usize> = (0..3).filter(|&k| &a.at(i)[k] * &b.at(k)[j] != rat_int(0)).collect();
                assert_eq!(between(a, b, i, j).unwrap(), ways);
                assert_eq!(ways.is_empty(), !want[i].contains(&j));
            }
        }
        let (a, b) = (&firsts[0], &nexts[0]);
        assert_eq!(between(a, b, 2, 0), Err(Error::IndexOutOfBounds(2)));
        assert_eq!(between(a, b, 0, 5), Err(Error::IndexOutOfBounds(5)));
    }

    /// Doing nothing is a step from each point to itself.
    #[test]
    fn doing_nothing_changes_nothing() {
        for bits in 0..64 {
            let next = step(bits, 3);
            assert_eq!(all(2, |i| reached([i], next).into_iter().collect()), all(2, next));
            assert_eq!(all(2, |i| reached(next(i), |k| [k]).into_iter().collect()), all(2, next));
        }
        let [x, h] = numbered([("x", 2), ("h", 3)]);
        for a in arrows(&x, &h) {
            assert_eq!(composed(&Arrow::identity(&x).unwrap(), &a).unwrap(), support(&a));
            assert_eq!(composed(&a, &Arrow::identity(&h).unwrap()).unwrap(), support(&a));
        }
    }

    /// Three steps, with the first two or the last two put together before. All 16 x 64 x 64 ways.
    #[test]
    fn it_does_not_matter_which_steps_are_put_together() {
        for (r, s) in (0..16).flat_map(|r| (0..64).map(move |s| (r, s))) {
            let (r, s) = (step(r, 2), step(s, 3));
            let first: Vec<_> = (0..2).map(|i| reached(r(i), s)).collect();
            for t in (0..64).map(|t| step(t, 2)) {
                let last: Vec<_> = (0..2).map(|k| reached(s(k), t)).collect();
                for i in 0..2 {
                    assert_eq!(reached(first[i].iter().copied(), t), reached(r(i), |k| last[k].iter().copied()));
                }
            }
        }
    }

    /// Backwards the last step comes first. All 64 by 64 pairs, with empty rows and columns.
    #[test]
    fn going_back_turns_the_order_around() {
        let graph = |bits, n, m| {
            let edges = (0..n).flat_map(|i| step(bits, m)(i).into_iter().map(move |j| (i, n + j, ())));
            Relation::new(&(0..n + m).map(|k| k >= n).collect::<Vec<_>>(), edges).unwrap()
        };
        let column = |bits: usize, n: usize, m: usize| move |j: usize| (0..n).filter(move |&i| step(bits, m)(i).contains(&j));
        for (r, s) in (0..64).flat_map(|r| (0..64).map(move |s| (r, s))) {
            let forward: Vec<_> = (0..2).map(|i| reached(step(r, 3)(i), step(s, 2))).collect();
            let back: Vec<_> = (0..2).map(|j| reached(column(s, 3, 2)(j), column(r, 2, 3))).collect();
            for (i, j) in (0..2).flat_map(|i| (0..2).map(move |j| (i, j))) {
                assert_eq!(forward[i].contains(&j), back[j].contains(&i));
            }
        }
        // Going back over the first step first is wrong. With 2 points everywhere it can be tried.
        let wrong = |r, s| (0..2).any(|j| reached(column(r, 2, 2)(j), column(s, 2, 2)) != reached(column(s, 2, 2)(j), column(r, 2, 2)));
        assert!((0..16).any(|r| (0..16).any(|s| wrong(r, s))));
        // `Relation::into` has the same predecessors in a list
        for bits in 0..64 {
            let graph = &graph(bits, 2, 3);
            for j in 0..3 {
                assert!(graph.into(2 + j).iter().map(|e| e.0).eq(column(bits, 2, 3)(j)));
            }
        }
    }

    /// Side by side, the possible pairs are all pairs of what is possible on each side. They are
    /// made one by one, and in the order in which `Arrow::beside` numbers them.
    #[test]
    fn side_by_side_every_pair_is_possible() {
        let [a, b, c, d] = numbered([("a", 2), ("b", 2), ("c", 2), ("d", 3)]);
        let more = &arrows(&b, &a)[2]; // the first point leads to both, the second one to one
        for (f, g) in arrows(&a, &b).iter().flat_map(|f| arrows(&c, &d).into_iter().map(move |g| (f, g))) {
            let pairs = |k: usize| positive(f.at(k / 2)).flat_map(|i| positive(g.at(k % 2)).map(move |j| i * 3 + j)).collect::<Vec<_>>();
            let both = f.beside(&g).unwrap();
            for (k, want) in support(&both).into_iter().enumerate() {
                assert!(pairs(k).into_iter().eq(want));
            }
            // side by side and then one step more is the same as one step more on each side
            let on = more.beside(&Arrow::identity(&d).unwrap()).unwrap();
            assert_eq!(composed(&both, &on).unwrap(), support(&f.then(more).unwrap().beside(&g).unwrap()));
        }
        // One coin copied is not two coins: the pairs of what each side can be are too many.
        let copied = Arrow::uniform(&a).unwrap().then(&Arrow::copy(&a).unwrap()).unwrap();
        let sides = [0, 1].map(|k| composed(&copied, &Arrow::wires(copied.target(), &[k]).unwrap()).unwrap()[0].len());
        assert_eq!((sides, positive(copied.at(0)).count()), ([2, 2], 2));
    }

    #[test]
    fn spaces_have_to_be_the_same_and_not_only_as_large() {
        let space = |name, labels: [&str; 2]| Space::new(name, &labels).unwrap();
        let (h, y) = (space("h", ["no", "yes"]), space("y", ["low", "high"]));
        let sure = |to: &Space| Arrow::state(to, &[rat_int(0), rat_int(1)]).unwrap();
        let onward = |from: &Space| Arrow::function(from, &y, |k| k).unwrap();
        let first = sure(&h);
        assert_eq!((composed(&first, &onward(&h)).unwrap(), between(&first, &onward(&h), 0, 1).unwrap()), (vec![[1].into()], vec![1]));
        // another name, the same labels in another order, and another label
        for other in [space("g", ["no", "yes"]), space("h", ["yes", "no"]), space("h", ["no", "y"])] {
            let next = onward(&other);
            assert!(composed(&first, &next).is_err() && between(&first, &next, 0, 0).is_err() && first.then(&next).is_err());
        }
        // a pair is not the pair the other way round, though both have four points
        let (hy, yh) = (h.times(&y), y.times(&h));
        assert_eq!(hy.size(), yh.size());
        let pair = Arrow::function(&Space::unit(), &hy, |_| hy.point("no, high").unwrap()).unwrap();
        let swap = Arrow::wires(&hy, &[1, 0]).unwrap();
        assert!(composed(&pair, &Arrow::identity(&yh).unwrap()).is_err());
        let swapped = &composed(&pair, &swap).unwrap()[0];
        assert_eq!(swapped.iter().map(|&k| swap.target().label(k)).collect::<Vec<_>>(), ["high, no"]);
    }

    /// No steps, exactly so many, one or more, and any number are different questions. On a ring the
    /// place itself comes back. On a line it does not, and after the end nothing is left.
    #[test]
    fn how_many_steps_are_allowed_makes_a_difference() {
        let steps = |t: usize, next: &dyn Fn(usize) -> Vec<usize>| (0..t).fold(BTreeSet::from([0]), |at, _| reached(at, next)).into_iter().collect::<Vec<_>>();
        let ring = |k: usize| vec![(k + 1) % 3];
        let line = |k: usize| if k < 2 { vec![k + 1] } else { vec![] };
        assert_eq!([0, 1, 2, 3, 4].map(|t| steps(t, &ring)), [vec![0], vec![1], vec![2], vec![0], vec![1]]);
        assert_eq!([0, 1, 2, 3, 4].map(|t| steps(t, &line)), [vec![0], vec![1], vec![2], vec![], vec![]]);
        let any = |from: BTreeSet<usize>, next: &dyn Fn(usize) -> Vec<usize>| (0..3).fold(from, |seen, _| &seen | &reached(seen.iter().copied(), next));
        for (next, more) in [(&ring as &dyn Fn(usize) -> Vec<usize>, vec![0, 1, 2]), (&line, vec![1, 2])] {
            assert!(any([0].into(), next).into_iter().eq([0, 1, 2]));
            assert!(any(reached([0], next), next).into_iter().eq(more));
        }
    }
}
