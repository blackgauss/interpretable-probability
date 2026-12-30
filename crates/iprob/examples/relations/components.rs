//! Points that are joined, as information: what can still be told apart.
//!
//! At one threshold every edge up to that length joins its two points. A larger threshold joins
//! more, so it tells less. Turned around, from the largest threshold down, the levels are a
//! filtration. Edges of equal length belong to one threshold: between them there is no level.
//!
//! Joined is not reached. Joining forgets which way an edge goes. Points in different groups can
//! never lead to each other, but for two points in one group nothing follows.
//!
//! The groups come from [`Partition::joining`]. The other ways here are only there to be compared
//! with it. None of them keeps the trees of the package a second time.

use crate::bench::{cases, Case};
use crate::compiler::{Use, Work};
use crate::plan::{refuse, Code, Limits, Outcome};
use crate::require;
use crate::support::{positive, reached};
use iprob::{conditional_expectation, martingale_test, rat_int, rat_zero, Arrow, Filtration, Information, Rational, Space};
use iprob_symmetry::quotient::compose;
use iprob_symmetry::Partition;
use std::collections::BTreeSet;

type Pair = (usize, usize);

/// The ways to find the groups of a graph. The first one is what the others are compared with.
///
/// | way | what it is |
/// |---|---|
/// | `joining` | `Partition::joining` on all edges |
/// | `relabel` | the group of each point in a list. A merge goes through all points, as in `learn_geometry` |
/// | `smaller` | the same list, but a merge goes only through the points of the smaller group |
/// | `joining, levels` | `joining` from the start for each of ten thresholds |
/// | `onwards, levels` | `joining` on the groups of the threshold before, and then `compose` |
/// | `relabel, levels` | one sweep, and a partition at each threshold |
/// | `smaller, levels` | one sweep, and a partition at each threshold |
///
/// For `levels` the edges are taken in the order in which they are given, a tenth at a time. All
/// levels are made, and the last one is the answer. Sorting edges is not part of any way.
///
/// In the counts, `visited` is how many edges were looked at. `scanned` is how many times the
/// group of a point was read or changed, also to make a partition. The steps inside `joining` are
/// not in there, as the package does not tell them.
pub const WAYS: [&str; 7] = ["joining", "relabel", "smaller", "joining, levels", "onwards, levels", "relabel, levels", "smaller, levels"];

const LEVELS: usize = 10;

/// Get ready to group `points` points by these undirected edges. A use gives the group of each
/// point, with the groups numbered as they first appear.
pub fn prepare<'a>(way: &str, points: usize, edges: &'a [Pair]) -> Outcome<Use<'a, Vec<usize>>> {
    let Some(&way) = WAYS.iter().find(|w| **w == way) else {
        return refuse(Code::Malformed, format!("there is no way `{way}`"));
    };
    let (kind, parts) = way.split_once(',').map_or((way, 1), |(kind, _)| (kind, LEVELS));
    let limits = Limits::default();
    if points.saturating_mul(size_of::<usize>() * (parts + 4)) > limits.bytes {
        return refuse(Code::TooLarge, format!("{parts} partitions of {points} points are over the limit"));
    }
    let merges = edges.len().min(points);
    if kind == "relabel" && points.saturating_mul(merges) > limits.operations {
        return refuse(Code::TooLong, format!("{merges} merges could each go through {points} points"));
    }
    let batches: Vec<&[Pair]> = edges.chunks(edges.len().div_ceil(parts).max(1)).collect();
    Ok(Box::new(move |work| {
        let last = levels(kind, points, &batches, work)?.pop();
        Ok(last.unwrap_or_else(|| Partition::by(points, |i| i)).ids().to_vec())
    }))
}

/// Edges with their lengths, as one batch for each length, going up.
pub fn batches(mut edges: Vec<(f64, usize, usize)>) -> Outcome<Vec<(f64, Vec<Pair>)>> {
    if edges.iter().any(|e| !e.0.is_finite()) {
        return refuse(Code::Malformed, "a length is not a number");
    }
    edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    Ok(edges.chunk_by(|a, b| a.0 == b.0).map(|same| (same[0].0, same.iter().map(|&(_, i, j)| (i, j)).collect())).collect())
}

/// The partition after each batch of edges, together with all batches before it.
pub fn levels(kind: &str, points: usize, batches: &[&[Pair]], work: &mut Work) -> Outcome<Vec<Partition>> {
    let mut out: Vec<Partition> = Vec::with_capacity(batches.len());
    match kind {
        "joining" => {
            for k in 1..=batches.len() {
                let edges = batches[..k].iter().copied().flatten().copied();
                work.visited += batches[..k].iter().map(|b| b.len() as u64).sum::<u64>();
                work.scanned += points as u64;
                out.push(Partition::joining(points, edges)?);
            }
        }
        "onwards" => {
            let mut now = Partition::by(points, |i| i);
            for batch in batches {
                in_range(points, batch)?;
                let groups = now.ids();
                let next = Partition::joining(now.blocks(), batch.iter().map(|&(i, j)| (groups[i], groups[j])))?;
                now = compose(&now, &next)?;
                work.visited += batch.len() as u64;
                work.scanned += points as u64;
                out.push(now.clone());
            }
        }
        "relabel" | "smaller" => sweep(points, batches, kind == "relabel", work, |group| out.push(Partition::by(points, |i| group[i])))?,
        _ => return refuse(Code::Malformed, format!("there is no way `{kind}`")),
    }
    Ok(out)
}

fn in_range(points: usize, edges: &[Pair]) -> Outcome<()> {
    match edges.iter().flat_map(|&(i, j)| [i, j]).find(|&i| i >= points) {
        Some(point) => Err(iprob_symmetry::Error::NoSuchPoint { point, points }.into()),
        None => Ok(()),
    }
}

/// One pass over the edges that keeps the group of every point. `visit` sees them after each
/// batch. With `all` a merge goes through all points, and otherwise through the smaller group.
fn sweep(points: usize, batches: &[&[Pair]], all: bool, work: &mut Work, mut visit: impl FnMut(&[usize])) -> Outcome<()> {
    let mut group: Vec<usize> = (0..points).collect();
    let mut size = vec![1; points];
    // The points of a group in a ring. Exchanging one entry of each makes two rings one.
    let mut ring = group.clone();
    for batch in batches {
        in_range(points, batch)?;
        work.visited += batch.len() as u64;
        for &(i, j) in *batch {
            let (mut a, mut b, mut from) = (group[i], group[j], j);
            if a == b {
                continue;
            }
            if all {
                group.iter_mut().filter(|g| **g == b).for_each(|g| *g = a);
                work.scanned += points as u64;
            } else {
                if size[a] < size[b] {
                    (a, b, from) = (b, a, i);
                }
                let mut k = from;
                loop {
                    group[k] = a;
                    k = ring[k];
                    if k == from {
                        break;
                    }
                }
                ring.swap(i, j);
                work.scanned += size[b] as u64;
            }
            size[a] += size[b];
        }
        work.scanned += points as u64;
        visit(&group);
    }
    Ok(())
}

/// The groups that stay unchanged over the widest range of lengths, if at least two of them have a
/// tenth of all points and such groups together have nine tenths. This is the rule of
/// `learn_geometry`, read from the levels alone: they have the sizes and the ranges.
fn widest(points: usize, lengths: &[f64], levels: &[Partition]) -> Option<Partition> {
    let (mut now, mut start, mut width, mut best) = (Partition::by(points, |i| i), 0., 0., None);
    for (&end, next) in lengths.iter().zip(levels).filter(|(_, next)| next.blocks() < points) {
        if *next == now {
            continue;
        }
        let large: Vec<usize> = now.members().iter().map(Vec::len).filter(|n| 10 * n >= points).collect();
        if end - start > width && large.len() >= 2 && 10 * large.iter().sum::<usize>() >= 9 * points {
            (width, best) = (end - start, Some(now));
        }
        (now, start) = (next.clone(), end);
    }
    best
}

/// A stand-in for the private `sweep` of `learn_geometry`, with its steps and its order. Gives
/// what it shows on the way, and what it chooses.
fn example(points: usize, edges: &[(f64, usize, usize)]) -> (Vec<Partition>, Option<Partition>) {
    let by = |id: &[usize]| Partition::by(points, |i| id[i]);
    let mut edges = edges.to_vec();
    edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut id: Vec<usize> = (0..points).collect();
    let mut sizes = vec![1; points];
    let (mut seen, mut start, mut width, mut best) = (vec![], 0., 0., None);
    for (end, i, j) in edges {
        let (a, b) = (id[i], id[j]);
        if a == b {
            continue;
        }
        if end > start {
            seen.push(by(&id));
        }
        let large = sizes.iter().copied().filter(|&v| 10 * v >= points);
        if end - start > width && large.clone().count() >= 2 && large.sum::<usize>() * 10 >= 9 * points {
            width = end - start;
            best = Some(by(&id));
        }
        id.iter_mut().filter(|x| **x == b).for_each(|x| *x = a);
        sizes[a] += sizes[b];
        sizes[b] = 0;
        start = end;
    }
    seen.push(by(&id));
    (seen, best)
}

/// Compare with slower ways on small cases, and say in a few words what was compared.
pub fn check() -> Outcome<String> {
    let graphs = one_threshold()?;
    let (orders, audits) = many_thresholds()?;
    let (joined, apart) = directions()?;
    let pilots = pilot_cases()?;
    Ok(format!(
        "{graphs} graphs of 5 points are what two-point pieces share; {orders} ways to give 6 edges a length are filtrations, \
         with {audits} martingale checks; in the 64 directed graphs of 3 points {joined} ordered pairs are joined, and {apart} of them cannot be followed; {pilots} pilot graphs"
    ))
}

/// Every graph of five points, with what is left if each edge alone hides one difference.
fn one_threshold() -> Outcome<usize> {
    let space = Space::numbered("p", 5)?;
    let pairs: Vec<Pair> = (0..5).flat_map(|j| (0..j).map(move |i| (i, j))).collect();
    for mask in 0..1usize << pairs.len() {
        let mut edges: Vec<Pair> = pairs.iter().enumerate().filter(|(k, _)| mask >> k & 1 == 1).map(|(_, &e)| e).collect();
        let blocks = Partition::joining(5, edges.iter().copied())?;
        let known = Information::by(&space, |i| blocks.ids()[i]);
        let mut shared = Information::everything(&space);
        for &(i, j) in &edges {
            shared = shared.shared(&Information::by(&space, |k| if k == j { i } else { k }))?;
        }
        require(known == shared, "joining gives what all two-point pieces share")?;
        let look = known.arrow()?;
        require(look.target() == &known.shows() && known.shows().size() == blocks.blocks(), "there is one name for each group")?;
        require((0..5).all(|i| look.at(i)[blocks.ids()[i]] == rat_int(1)), "the arrow sends a point to its group")?;
        // neither the order of the edges nor their direction matters
        for turned in [false, true] {
            if turned {
                edges.reverse();
                edges.iter_mut().for_each(|e| *e = (e.1, e.0));
            }
            for way in WAYS {
                require(prepare(way, 5, &edges)?(&mut Work::default())? == blocks.ids(), way)?;
            }
        }
    }
    Ok(1 << pairs.len())
}

/// All ways to give the six edges of four points one of three lengths. 0 is a length too.
/// Either the later range is the wider one, or the earlier.
fn many_thresholds() -> Outcome<(usize, usize)> {
    let space = Space::numbered("p", 4)?;
    let pairs: Vec<Pair> = (0..4).flat_map(|j| (0..j).map(move |i| (i, j))).collect();
    let mut audits = 0;
    for code in 0..2 * 729usize {
        let choice = [[0., 1., 3.], [0., 2., 3.]][code / 729];
        let edges: Vec<(f64, usize, usize)> = pairs.iter().enumerate().map(|(k, &(i, j))| (choice[code / 3usize.pow(k as u32) % 3], i, j)).collect();
        let sorted = batches(edges.clone())?;
        let (lengths, parts): (Vec<f64>, Vec<&[Pair]>) = sorted.iter().map(|(t, b)| (*t, &b[..])).unzip();
        let found = levels("joining", 4, &parts, &mut Work::default())?;
        for kind in ["onwards", "relabel", "smaller"] {
            require(levels(kind, 4, &parts, &mut Work::default())? == found, kind)?;
        }
        let (mut seen, chosen) = example(4, &edges);
        require(widest(4, &lengths, &found) == chosen, "the widest range is that of the example")?;
        // The example shows the single points too, unless two of them are at the same place.
        let single = Partition::by(4, |i| i);
        if seen[0] == single {
            seen.remove(0);
        }
        let mut distinct = found.clone();
        distinct.dedup();
        require(seen == distinct, "the levels are those of the example")?;

        let mut all = vec![single];
        all.extend(distinct);
        let known: Vec<Information> = all.iter().map(|p| Information::by(&space, |i| p.ids()[i])).collect();
        for two in known.windows(2) {
            require(two[0].tells(&two[1])? && !two[1].tells(&two[0])?, "a larger threshold tells less")?;
        }
        let up: Vec<_> = known.iter().map(|k| k.atoms().atoms().to_vec()).collect();
        let down: Vec<_> = up.iter().rev().cloned().collect();
        let (up, down) = (Filtration::new(&up)?, Filtration::new(&down)?);
        require(down.increasing() && !up.increasing(), "only from the largest threshold down it is a filtration")?;
        for labels in 0..16usize {
            let labels: Vec<Rational> = (0..4).map(|i| rat_int((labels >> i & 1) as i64)).collect();
            require(audit(&space, &down, &labels)?, "the means are a martingale and their gains add up")?;
            // Upwards it can only hold if the first and the last level have the same means.
            let same = labels.iter().all(|y| *y == labels[0]);
            require(audit(&space, &up, &labels)? == same, "in the wrong order the means are no martingale")?;
            audits += 1;
        }
    }
    Ok((2 * 729, audits))
}

/// The checks of `audit` in `learn_geometry`, by the same calls: the mean label of each group is a
/// martingale, and what the squared error loses at each step is the squared change of the means.
/// It holds for any labels, so it says that the levels are nested and not that they are good.
fn audit(space: &Space, levels: &Filtration, labels: &[Rational]) -> Outcome<bool> {
    let chances = Arrow::uniform(space)?.measure()?;
    let mut process: Vec<Vec<Rational>> = vec![];
    let mut fits = true;
    for atoms in levels.steps() {
        let means = conditional_expectation(&chances, labels, atoms)?;
        process.push((0..labels.len()).map(|i| means[atoms.atom_of(i)].clone()).collect());
    }
    let apart = |a: &[Rational], b: &[Rational]| chances.expectation(&a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).collect::<Vec<_>>());
    for two in process.windows(2) {
        fits &= apart(&two[0], labels) == apart(&two[1], labels) + apart(&two[0], &two[1]);
    }
    Ok(fits & martingale_test(&chances, &process, levels)?.is_martingale)
}

/// Every place that can be reached in any number of steps, also none.
fn onwards(step: &Arrow, from: usize) -> BTreeSet<usize> {
    let mut seen = BTreeSet::from([from]);
    loop {
        let more: BTreeSet<usize> = &seen | &reached(seen.iter().copied(), |x| positive(step.at(x)));
        if more.len() == seen.len() {
            return seen;
        }
        seen = more;
    }
}

/// A walk that takes each of these edges with the same chance, and stays where there is none.
fn walk(space: &Space, edges: &[Pair]) -> iprob::Result<Arrow> {
    let row = |x: usize| {
        let mut row = vec![rat_zero(); space.size()];
        let to: Vec<usize> = edges.iter().filter(|e| e.0 == x).map(|e| e.1).collect();
        to.iter().for_each(|&y| row[y] = Rational::new(1.into(), to.len().into()));
        if to.is_empty() {
            row[x] = rat_int(1);
        }
        row
    };
    Arrow::new(space, space, &(0..space.size()).map(row).collect::<Vec<_>>())
}

/// Every directed graph of three points. Gives how many ordered pairs of two points are joined,
/// and how many of those cannot be followed.
fn directions() -> Outcome<(usize, usize)> {
    let space = Space::numbered("s", 3)?;
    let arcs: Vec<Pair> = (0..9).map(|k| (k / 3, k % 3)).filter(|(i, j)| i != j).collect();
    let (mut joined, mut apart) = (0, 0);
    for mask in 0..64usize {
        let edges: Vec<Pair> = arcs.iter().enumerate().filter(|(k, _)| mask >> k & 1 == 1).map(|(_, &e)| e).collect();
        let blocks = Partition::joining(3, edges.iter().copied())?;
        let step = walk(&space, &edges)?;
        // What does hold: no step leaves a group, so the group is known for sure at every time.
        let look = Information::by(&space, |i| blocks.ids()[i]).arrow()?;
        require(step.then(&look)? == look, "a step stays in its group")?;
        let both_ways = edges.iter().all(|&(i, j)| edges.contains(&(j, i)));
        for &(i, j) in &arcs {
            let (together, follows) = (blocks.ids()[i] == blocks.ids()[j], onwards(&step, i).contains(&j));
            require(together || !follows, "what can be followed is joined")?;
            require(!both_ways || together == follows, "with every edge both ways, joined is the same as reached")?;
            joined += usize::from(together);
            apart += usize::from(together && !follows);
        }
    }
    Ok((joined, apart))
}

/// The graphs of the pilot, at every threshold. At size 8 all of them are one chain.
fn pilot_cases() -> Outcome<usize> {
    let mut count = 0;
    for id in cases(true)? {
        let case = Case::read(&id)?;
        if case.family != "parts" {
            continue;
        }
        let edges = case.edges()?;
        let parts: Vec<&[Pair]> = edges.chunks(1).collect();
        let want = levels("joining", case.size, &parts, &mut Work::default())?;
        for kind in ["onwards", "relabel", "smaller"] {
            require(levels(kind, case.size, &parts, &mut Work::default())? == want, &id)?;
        }
        for way in WAYS {
            require(prepare(way, case.size, &edges)?(&mut Work::default())? == want[want.len() - 1].ids(), &id)?;
        }
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_agrees_with_the_slower_ways() {
        println!("{}", check().unwrap());
    }

    /// The ends of a chain are joined, but seven steps apart. A point without edges stays alone.
    #[test]
    fn a_long_chain_is_one_group_and_a_lonely_point_another() {
        let edges: Vec<Pair> = (1..7).map(|k| (k - 1, k)).collect();
        for way in WAYS {
            assert_eq!(prepare(way, 8, &edges).unwrap()(&mut Work::default()).unwrap(), [0, 0, 0, 0, 0, 0, 0, 1], "{way}");
            assert_eq!(prepare(way, 3, &[]).unwrap()(&mut Work::default()).unwrap(), [0, 1, 2], "{way}");
        }
        let space = Space::numbered("p", 8).unwrap();
        let step = walk(&space, &edges).unwrap();
        assert_eq!((onwards(&step, 0).len(), onwards(&step, 6).len(), onwards(&step, 7).len()), (7, 1, 1));
        assert!(!reached([0], |x| positive(step.at(x))).contains(&6));
    }

    /// 0 leads to 1 and to 2. All three are joined, and no walk goes from 1 to 2.
    #[test]
    fn the_ends_of_a_fork_are_joined_and_do_not_follow_each_other() {
        let space = Space::numbered("s", 3).unwrap();
        let fork = [(0, 1), (0, 2)];
        let step = walk(&space, &fork).unwrap();
        assert_eq!(Partition::joining(3, fork).unwrap().blocks(), 1);
        assert_eq!([0, 1, 2].map(|x| onwards(&step, x).len()), [3, 1, 1]);
        // Turned around, the groups are the same and what can follow is not.
        let back = walk(&space, &fork.map(|(a, b)| (b, a))).unwrap();
        assert_eq!([0, 1, 2].map(|x| onwards(&back, x).len()), [1, 2, 2]);
    }

    /// A level between two edges of equal length would depend on which of them comes first.
    #[test]
    fn a_tie_is_one_threshold() {
        let first = |edge: Pair| Partition::joining(3, [edge]).unwrap();
        assert!(!first((0, 1)).refines(&first((1, 2))).unwrap() && !first((1, 2)).refines(&first((0, 1))).unwrap());
        let tied = batches(vec![(2., 1, 2), (0., 0, 0), (2., 0, 1), (-0., 1, 1)]).unwrap();
        assert_eq!(tied.iter().map(|(t, b)| (*t, b.len())).collect::<Vec<_>>(), [(0., 2), (2., 2)]);
        assert!(batches(vec![(f64::NAN, 0, 1)]).is_err());
    }

    #[test]
    fn what_makes_no_sense_or_is_too_much_is_refused() {
        for way in WAYS {
            assert_eq!(prepare(way, 2, &[(0, 2)]).unwrap()(&mut Work::default()).unwrap_err().code, Code::Malformed, "{way}");
            assert_eq!(prepare(way, usize::MAX, &[]).err().unwrap().code, Code::TooLarge, "{way}");
        }
        // Only the size of this is looked at. No graph is made.
        let edges = [(0, 0); 201];
        assert_eq!(prepare("relabel", 1_000_000, &edges).err().unwrap().code, Code::TooLong);
        assert_eq!(prepare("other", 2, &[]).err().unwrap().code, Code::Malformed);
    }

    /// Merges that start at one end cost most if all points are looked at. The list of the smaller
    /// group keeps the work at one point for each merge.
    #[test]
    fn the_smaller_group_is_less_work() {
        let edges: Vec<Pair> = (1..8).map(|k| (k - 1, k)).collect();
        let work = |way| {
            let mut work = Work::default();
            prepare(way, 8, &edges).unwrap()(&mut work).unwrap();
            (work.visited, work.scanned)
        };
        assert_eq!([work("joining"), work("relabel"), work("smaller")], [(7, 8), (7, 7 * 8 + 8), (7, 7 + 8)]);
        assert_eq!([work("joining, levels"), work("onwards, levels")], [(28, 56), (7, 56)]);
    }
}
