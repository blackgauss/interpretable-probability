//! One small table and the blocks of its wires: what the inputs have to tell apart, and the smaller
//! table. Nothing here knows where the table is in a model.
//!
//! For a table `K` from some wires to some wires, with a map to blocks for each wire, the smaller
//! table `K'` has to give the same total for every block of outputs, from every point of the inputs:
//! `sum of K(x, y) over y in block j = K'(blocks of x, j)`. So `K; q_out = q_in; K'`. As the maps have
//! no chance in them this is also right where a wire is read twice: a copy of the block is the block
//! of the copy.
//!
//! | here | two callers | nearest operation | what that lacks |
//! |---|---|---|---|
//! | [`together`] | [`totals`], [`reduce`] | `Partition::by` | the blocks of several wires side by side. It is one expression over it |
//! | [`totals`] | [`needs`], [`reduce`] | `quotient::lump` | other blocks for the outputs than for the inputs. It gives what `Arrow::then` gives with a function, without making that table |
//! | [`added_up`] | [`totals`], `compile::Kept::push` | `quotient::sum_rows` | one row and not a list of them. For that it needs a table with one number in each row |
//! | [`needs`] | `hierarchy::discover`, `refine::stable` | `Information::by` | one input of several, for every value of the others |
//! | [`reduce`] | `hierarchy::rebuild` for new maps and, through `compile::reuse`, for old ones | `quotient::factor` | the totals first, and both chances in the witness |
//! | [`both`] | `refine::stable`, `hierarchy::discover` | `Information::with` | an owned map. It is one expression over `Partition::by` |

use crate::plan::{refuse, Code, Outcome};
use crate::work::Work;
use iprob::{rat_zero, Arrow, Rational};
use iprob_symmetry::quotient::{factor, Factored};
use iprob_symmetry::Partition;
use std::borrow::Cow;

/// All points in one block: nothing is asked of the wire.
pub fn nothing(points: usize) -> Partition {
    Partition::by(points, |_| 0)
}

/// Every point on its own.
pub fn everything(points: usize) -> Partition {
    Partition::by(points, |x| x)
}

pub fn is_everything(map: &Partition) -> bool {
    map.blocks() == map.points()
}

/// What two maps of one wire tell apart together.
pub fn both(a: &Partition, b: &Partition) -> Partition {
    Partition::by(a.points(), |x| (a.ids()[x], b.ids()[x]))
}

/// The map of some wires side by side, the last varying fastest. Blocks are numbered as they first
/// appear, and that is again the order in which the last wire varies fastest.
pub fn together(maps: &[&Partition], work: &mut Work) -> Outcome<Partition> {
    let points = work.table(maps.iter().map(|m| m.points()))?;
    let next = |all: Vec<usize>, m: &&Partition| all.iter().flat_map(|b| m.ids().iter().map(move |id| b * m.blocks() + id)).collect();
    let ids = maps.iter().fold(vec![0], next);
    Ok(Partition::by(points, |x| ids[x]))
}

/// The rows of a table, with the chances of each block of outputs added up.
pub fn totals<'a>(table: &'a Arrow, out: &[&Partition], work: &mut Work) -> Outcome<Cow<'a, [Vec<Rational>]>> {
    if out.iter().all(|m| is_everything(m)) {
        return Ok(Cow::Borrowed(table.kernel().rows()));
    }
    let blocks = together(out, work)?;
    if blocks.points() != table.target().size() {
        return refuse(Code::Malformed, "the maps are for a table with other outputs");
    }
    work.table([table.source().size(), blocks.blocks()])?;
    work.read(table.source().size(), table.target().size())?;
    Ok(Cow::Owned(table.kernel().rows().iter().map(|row| added_up(row, &blocks)).collect()))
}

/// One row, with the chances of each block added up.
pub fn added_up(row: &[Rational], blocks: &Partition) -> Vec<Rational> {
    let zero = rat_zero();
    let mut sums = vec![zero.clone(); blocks.blocks()];
    for (p, &b) in row.iter().zip(blocks.ids()).filter(|(p, _)| **p != zero) {
        if sums[b] == zero {
            sums[b] = p.clone();
        } else {
            sums[b] += p;
        }
    }
    sums
}

/// For each input, which of its values lead to different rows for some value of the others. These are
/// the coarsest maps, one for each input, for which [`reduce`] is exact: two values that are together
/// need equal rows whatever the others are, and if that holds for each input it holds for all at once.
/// `rows` is what [`totals`] gives and `sizes` are those of the inputs.
pub fn needs(rows: &[Vec<Rational>], sizes: &[usize], work: &mut Work) -> Outcome<Vec<Partition>> {
    sizes.iter().try_for_each(|_| work.read(rows.len(), rows.first().map_or(0, Vec::len)))?;
    let one = |k: usize| {
        let (before, after) = (sizes[..k].iter().product::<usize>(), sizes[k + 1..].iter().product::<usize>());
        Partition::by(sizes[k], |v| (0..before).flat_map(|a| (0..after).map(move |b| &rows[(a * sizes[k] + v) * after + b])).collect::<Vec<_>>())
    };
    Ok((0..sizes.len()).map(one).collect())
}

/// Two points of the inputs whose blocks are the same, and a block of outputs with another chance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Differs {
    pub points: [usize; 2],
    pub block: usize,
    pub chances: [Rational; 2],
}

/// The smaller table, with the blocks in the order of [`together`], or where it is not exact.
pub fn reduce(table: &Arrow, inputs: &[&Partition], out: &[&Partition], work: &mut Work) -> Outcome<Result<Vec<Vec<Rational>>, Differs>> {
    let rows = totals(table, out, work)?;
    work.read(rows.len(), rows.first().map_or(0, Vec::len))?;
    Ok(match factor(&rows, &together(inputs, work)?)? {
        Factored::Exact(small) => Ok(small),
        Factored::Differs(w) => Err(Differs { points: w.points, block: w.output, chances: w.points.map(|x| rows[x][w.output].clone()) }),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::work::Caps;
    use iprob::Space;
    use iprob_symmetry::quotient::lump;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    /// All partitions of a few points.
    pub fn partitions(points: usize) -> Vec<Partition> {
        let more = |ids: Vec<usize>| {
            let next = ids.iter().max().map_or(0, |b| b + 1);
            (0..=next).map(move |b| [&ids[..], &[b]].concat())
        };
        let all = (0..points).fold(vec![vec![]], |all, _| all.into_iter().flat_map(more).collect::<Vec<Vec<usize>>>());
        all.iter().map(|ids| Partition::by(points, |x| ids[x])).collect()
    }

    /// The numbers of [`together`] are those of the blocks written side by side.
    #[test]
    fn blocks_side_by_side_keep_their_order() {
        let mut work = Work::new(Caps::default());
        for a in &partitions(3) {
            for b in &partitions(4) {
                let ids = together(&[a, b], &mut work).unwrap();
                for x in 0..12 {
                    assert_eq!(ids.ids()[x], a.ids()[x / 4] * b.blocks() + b.ids()[x % 4]);
                }
            }
        }
    }

    /// `needs` gives the coarsest pair of maps, by trying all pairs. With one input and the same map
    /// on both sides, `reduce` is `lump`.
    #[test]
    fn the_maps_are_the_coarsest_and_reduce_is_lump() {
        let mut work = Work::new(Caps::default());
        let [two, three] = [2, 3].map(|n| Space::numbered(&format!("s{n}"), n).unwrap());
        for code in 0..64usize {
            let row = |k: usize| if code >> k & 1 == 0 { vec![r(1, 2), r(1, 2)] } else { vec![r(1, 3), r(2, 3)] };
            let table = Arrow::new(&two.times(&three), &Space::numbered("y", 2).unwrap(), &(0..6).map(row).collect::<Vec<_>>()).unwrap();
            let out = everything(2);
            let found = needs(&totals(&table, &[&out], &mut work).unwrap(), &[2, 3], &mut work).unwrap();
            for a in &partitions(2) {
                for b in &partitions(3) {
                    let exact = reduce(&table, &[a, b], &[&out], &mut work).unwrap().is_ok();
                    assert_eq!(exact, a.refines(&found[0]).unwrap() && b.refines(&found[1]).unwrap());
                }
            }
        }
        let step = Arrow::new(&three, &three, &[vec![r(1, 2), r(1, 4), r(1, 4)], vec![r(1, 2), r(1, 2), r(0, 1)], vec![r(1, 3), r(1, 3), r(1, 3)]]).unwrap();
        for map in &partitions(3) {
            match (reduce(&step, &[map], &[map], &mut work).unwrap(), lump(step.kernel().rows(), map).unwrap()) {
                (Ok(a), Factored::Exact(b)) => assert_eq!(a, b),
                (Err(a), Factored::Differs(b)) => assert_eq!((a.points, a.block), (b.points, b.output)),
                other => panic!("{other:?}"),
            }
        }
    }

    /// Rows of small whole numbers over their sum. `kinds` rows are made, and each row is one of them.
    fn random(g: &mut ChaCha8Rng, high: usize, wide: usize, kinds: usize) -> Vec<Vec<Rational>> {
        let row = |g: &mut ChaCha8Rng| {
            let mut row: Vec<i64> = (0..wide).map(|_| g.random_range(0..4)).collect();
            row[g.random_range(0..wide)] += 1;
            let all = row.iter().sum();
            row.into_iter().map(|n| r(n, all)).collect::<Vec<_>>()
        };
        let some: Vec<_> = (0..kinds).map(|_| row(g)).collect();
        (0..high).map(|_| some[g.random_range(0..kinds)].clone()).collect()
    }

    fn table(from: &[usize], to: usize, rows: &[Vec<Rational>]) -> Arrow {
        let space = |k: usize, n: usize| Space::numbered(&format!("w{k}"), n).unwrap();
        let from = from.iter().enumerate().fold(Space::unit(), |s, (k, &n)| s.times(&space(k, n)));
        Arrow::new(&from, &space(9, to), rows).unwrap()
    }

    /// `totals` gives what the library gives for the table and then the map as a function.
    #[test]
    fn totals_are_the_table_and_then_the_map() {
        let (mut g, mut work) = (ChaCha8Rng::seed_from_u64(904), Work::new(Caps::default()));
        for _ in 0..20 {
            let k = table(&[3], 5, &random(&mut g, 3, 5, 3));
            for map in &partitions(5) {
                let to = Arrow::function(k.target(), &Space::numbered("b", map.blocks()).unwrap(), |y| map.ids()[y]).unwrap();
                assert_eq!(*totals(&k, &[map], &mut work).unwrap(), *k.then(&to).unwrap().kernel().rows());
            }
        }
        assert!(totals(&table(&[2], 3, &random(&mut g, 2, 3, 2)), &[&nothing(4)], &mut work).is_err());
    }

    /// A gate with chance in it and two inputs, against all pairs of maps. What an input needs is settled by its rows
    /// for every value of the other one: a value that differs for a single one of them is found.
    #[test]
    fn a_gate_is_compared_for_every_value_of_the_other_input() {
        let (mut g, mut work) = (ChaCha8Rng::seed_from_u64(905), Work::new(Caps::default()));
        let mut merged = 0;
        for round in 0..60 {
            // from a smaller gate, so that there is something to find
            let small = random(&mut g, 4, 3, 4);
            let (a, b) = ([0, 1, 0, g.random_range(0..2)], [0, g.random_range(0..2), 1]);
            let mut rows: Vec<_> = (0..12).map(|x| small[a[x / 3] * 2 + b[x % 3]].clone()).collect();
            if round % 3 == 0 {
                rows[g.random_range(0..12)] = random(&mut g, 1, 3, 1).remove(0);
            }
            let k = table(&[4, 3], 3, &rows);
            let out = Partition::by(3, |y| if round % 2 == 0 { y } else { y / 2 });
            let found = needs(&totals(&k, &[&out], &mut work).unwrap(), &[4, 3], &mut work).unwrap();
            for a in &partitions(4) {
                for b in &partitions(3) {
                    let done = reduce(&k, &[a, b], &[&out], &mut work).unwrap();
                    assert_eq!(done.is_ok(), a.refines(&found[0]).unwrap() && b.refines(&found[1]).unwrap());
                    if let Err(why) = done {
                        let pair = together(&[a, b], &mut work).unwrap();
                        assert_eq!(pair.ids()[why.points[0]], pair.ids()[why.points[1]]);
                        let chance = |x: usize| (0..3).filter(|&y| out.ids()[y] == why.block).map(|y| k.at(x)[y].clone()).sum::<Rational>();
                        assert_eq!(why.chances, why.points.map(chance));
                        assert_ne!(why.chances[0], why.chances[1]);
                    }
                }
            }
            merged += usize::from(!found.iter().all(is_everything));
        }
        assert!(merged > 20, "{merged}");
        // the values 0 and 1 of the first input differ only if the second is 2
        let rows: Vec<_> = (0..6).map(|x| if x == 5 { vec![r(1, 2), r(1, 2)] } else { vec![r(1, 1), r(0, 1)] }).collect();
        assert_eq!(needs(&rows, &[2, 3], &mut work).unwrap(), [everything(2), Partition::by(3, |v| v / 2)]);
    }

    /// Two tables one after the other, with other spaces and maps at every place. Going back from the end finds the coarsest
    /// maps, by trying all of them, and the smaller tables carry every start to the same end.
    #[test]
    fn each_place_of_a_chain_has_its_own_map() {
        let (mut g, mut work) = (ChaCha8Rng::seed_from_u64(906), Work::new(Caps::default()));
        let mut merged = 0;
        for round in 0..40 {
            let (first, second) = (table(&[5], 4, &random(&mut g, 5, 4, 3)), table(&[4], 3, &random(&mut g, 4, 3, 2 + round % 2)));
            let end = Partition::by(3, |z| z / 2);
            let middle = needs(&totals(&second, &[&end], &mut work).unwrap(), &[4], &mut work).unwrap().remove(0);
            let start = needs(&totals(&first, &[&middle], &mut work).unwrap(), &[5], &mut work).unwrap().remove(0);
            for a in &partitions(5) {
                for b in &partitions(4) {
                    let exact = reduce(&first, &[a], &[b], &mut work).unwrap().is_ok() && reduce(&second, &[b], &[&end], &mut work).unwrap().is_ok();
                    // whatever is exact is at least as fine as what was found, at both places
                    assert!(!exact || a.refines(&start).unwrap() && b.refines(&middle).unwrap());
                }
            }
            let one = reduce(&first, &[&start], &[&middle], &mut work).unwrap().unwrap();
            let two = reduce(&second, &[&middle], &[&end], &mut work).unwrap().unwrap();
            let small = table(&[start.blocks()], middle.blocks(), &one).then(&Arrow::new(&Space::numbered("w9", middle.blocks()).unwrap(), &Space::numbered("end", 2).unwrap(), &two).unwrap()).unwrap();
            for x in 0..5 {
                let whole: Vec<Rational> = (0..3).map(|z| (0..4).map(|y| &first.at(x)[y] * &second.at(y)[z]).sum()).collect();
                assert_eq!(small.at(start.ids()[x]), [&whole[0] + &whole[1], whole[2].clone()]);
            }
            merged += usize::from(start.blocks() < 5 && middle.blocks() < 4 && start.blocks() != middle.blocks());
        }
        assert!(merged > 5, "{merged}");
    }

    /// Equal means are not equal laws, so 0 or 2 with a half each is not the same as 1 for sure.
    #[test]
    fn an_equal_mean_is_not_enough() {
        let rows = [vec![r(1, 2), r(0, 1), r(1, 2)], vec![r(0, 1), r(1, 1), r(0, 1)]];
        let mean = |row: &[Rational]| &row[1] + &row[2] * r(2, 1);
        assert_eq!(mean(&rows[0]), mean(&rows[1]));
        assert_eq!(needs(&rows, &[2], &mut Work::new(Caps::default())).unwrap(), [everything(2)]);
    }

    /// A table is refused before it is made, and a long loop before it starts.
    #[test]
    fn a_table_over_the_limit_is_refused_first() {
        let mut work = Work::new(Caps { cells: 1_000, numbers: 100, ..Caps::default() });
        let map = everything(100);
        assert_eq!(together(&[&map, &map], &mut work).unwrap_err().code, Code::TooLarge);
        assert_eq!(together(&[&map; 40], &mut work).unwrap_err().code, Code::TooLarge);
        let k = table(&[11], 10, &vec![vec![r(1, 10); 10]; 11]);
        assert_eq!(totals(&k, &[&nothing(10)], &mut work).unwrap_err().code, Code::TooLong);
        assert_eq!(work.stages.values().map(|c| c.largest_table).max(), Some(Some(11)));
    }
}
