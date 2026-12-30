//! Maps that forget which point it was within a block, and checks of what they may forget.
//!
//! The map itself is a [`Partition`]: it sends a point to the number of its block. For orbits on
//! explicit points use [`crate::PermutationGroup::orbits_on`]. Rows of many values are too many to
//! list, so there the block is given by a key, worked out from one row at a time:
//!
//! | what may be exchanged | the key |
//! |---|---|
//! | all bits of a block, in every way | [`BlockCounts`] |
//! | whole parts of a tree with each other | [`Nested`] |
//! | anything else | refused as [`Error::Unsupported`], unless the points can be listed |
//!
//! Two rows get the same key exactly if some allowed exchange leads from one to the other. So a key
//! is enough for every function that these exchanges leave alone, and says nothing about others.
//!
//! Whether a given table depends on the block alone is a different question. [`factor`] and
//! [`lump`] answer it by looking at every row, whatever the blocks came from.
//!
//! ```rust
//! use iprob_symmetry::{quotient::BlockCounts, Error, Permutation, PermutationGroup};
//! // Any two of the first three places can be exchanged.
//! let swap = |i, j| Permutation::from_cycles(4, &[&[i, j]]);
//! let counts = BlockCounts::of(&PermutationGroup::new(4, vec![swap(0, 1)?, swap(1, 2)?])?)?;
//! assert_eq!(counts.key(&[true, false, true, false])?, [2, 0]);
//! // Turning a ring is less than that. 1100 and 1010 have equal counts, but no turn connects them.
//! let turn = PermutationGroup::new(4, vec![Permutation::from_cycles(4, &[&[0, 1, 2, 3]])?])?;
//! assert!(matches!(BlockCounts::of(&turn), Err(Error::Unsupported(_))));
//! # Ok::<(), Error>(())
//! ```

use crate::{same_size, Error, Partition, Permutation, PermutationGroup, Relation, Result};
use std::ops::Add;

/// How many bits are on in each block of places. This forgets nothing that matters only if the
/// bits of a block can be exchanged in every way, so it needs a proof of that.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCounts {
    blocks: Partition,
}

impl BlockCounts {
    /// `relation` has one point for each bit. Each pair in `swaps` must be a symmetry of it when
    /// all other bits stay, and the pairs must connect every block.
    ///
    /// If the relation has other points too, such as the rows of a table, check its symmetries
    /// there, take what they do to the bits, and use [`BlockCounts::of`].
    pub fn certified(relation: &Relation, blocks: &Partition, swaps: &[(usize, usize)]) -> Result<Self> {
        let places = relation.degree();
        same_size(blocks.points(), places)?;
        if !Partition::joining(places, swaps.iter().copied())?.refines(blocks)? {
            return Err(Error::Inconsistent("a swap leaves its block"));
        }
        let swaps = swaps.iter().map(|&(i, j)| Permutation::from_cycles(places, &[&[i, j]])).collect::<Result<Vec<_>>>()?;
        swaps.iter().try_for_each(|p| relation.check(p))?;
        let counts = Self::of(&PermutationGroup::new(places, swaps)?)?;
        if counts.blocks != *blocks {
            return Err(Error::Unsupported("the swaps do not connect every block"));
        }
        Ok(counts)
    }

    /// The counts for a group of exchanges of places, with its orbits as blocks. The generators
    /// that only swap two places must connect every orbit: then the group holds all exchanges
    /// within the orbits. Other groups are refused, also if they are as large as that in fact.
    ///
    /// This trusts the caller that the exchanges are allowed. [`crate::SearchResult::group`] holds
    /// checked ones.
    pub fn of(group: &PermutationGroup) -> Result<Self> {
        let swaps = group.generators().iter().filter_map(|p| {
            let mut moved = (0..p.degree()).filter(|&i| p.image(i) != i);
            let pair = (moved.next()?, moved.next()?);
            moved.next().is_none().then_some(pair)
        });
        let blocks = Partition::joining(group.degree(), swaps)?;
        if blocks != group.orbits() {
            return Err(Error::Unsupported("no swaps of two places connect this orbit, so counts may forget too much"));
        }
        Ok(Self { blocks })
    }

    pub fn blocks(&self) -> &Partition {
        &self.blocks
    }

    /// The count of each block for one row, in the order of the blocks.
    pub fn key(&self, row: &[bool]) -> Result<Vec<u32>> {
        same_size(row.len(), self.blocks.points())?;
        let mut counts = vec![0; self.blocks.blocks()];
        self.blocks.ids().iter().zip(row).for_each(|(&b, &on)| counts[b] += u32::from(on));
        Ok(counts)
    }
}

/// Places as the leaves of a tree, with a claim at each inner node about its parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tree {
    Place(usize),
    /// The parts stay where they are.
    Ordered(Vec<Tree>),
    /// Any two parts can be exchanged as wholes, leaf for leaf in the order written, while all
    /// other places stay. The parts must have the same shape.
    Unordered(Vec<Tree>),
}

impl Tree {
    /// The places from left to right.
    pub fn places(&self) -> Vec<usize> {
        match self {
            Self::Place(i) => vec![*i],
            Self::Ordered(parts) | Self::Unordered(parts) => parts.iter().flat_map(Self::places).collect(),
        }
    }

    fn same_shape(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Place(_), Self::Place(_)) => true,
            (Self::Ordered(a), Self::Ordered(b)) | (Self::Unordered(a), Self::Unordered(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.same_shape(b))
            }
            _ => false,
        }
    }

    /// The exchanges that prove the claims of this tree: at each unordered node, every part with
    /// the next one. Together they make all exchanges that the tree allows. The leaves must be
    /// the places `0..n`, each of them once.
    pub fn swaps(&self) -> Result<Vec<Permutation>> {
        let places = self.places();
        Permutation::new(places.clone())?;
        let mut out = vec![];
        self.add_swaps(places.len(), &mut out)?;
        Ok(out)
    }

    fn add_swaps(&self, degree: usize, out: &mut Vec<Permutation>) -> Result<()> {
        let (Self::Ordered(parts) | Self::Unordered(parts)) = self else { return Ok(()) };
        if matches!(self, Self::Unordered(_)) {
            for pair in parts.windows(2) {
                if !pair[0].same_shape(&pair[1]) {
                    return Err(Error::Unsupported("unordered parts of different shapes"));
                }
                let mut images: Vec<usize> = (0..degree).collect();
                for (i, j) in pair[0].places().into_iter().zip(pair[1].places()) {
                    images.swap(i, j);
                }
                out.push(Permutation::new(images)?);
            }
        }
        parts.iter().try_for_each(|part| part.add_swaps(degree, out))
    }

    fn sorted<T: Clone + Ord>(&self, row: &[T]) -> Vec<T> {
        match self {
            Self::Place(i) => vec![row[*i].clone()],
            Self::Ordered(parts) => parts.iter().flat_map(|part| part.sorted(row)).collect(),
            Self::Unordered(parts) => {
                let mut keys: Vec<Vec<T>> = parts.iter().map(|part| part.sorted(row)).collect();
                keys.sort_unstable();
                keys.concat()
            }
        }
    }
}

/// Keys for exchanges within exchanges: the parts of a node have no order, and neither have the
/// parts of those. Every exchange has to be proved on its own. That two pairs can be swapped
/// together does not show that one of them can.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nested {
    tree: Tree,
    places: usize,
}

impl Nested {
    /// `relation` has one point for each place. Each of [`Tree::swaps`] must be a symmetry of it.
    pub fn certified(relation: &Relation, tree: Tree) -> Result<Self> {
        let swaps = tree.swaps()?;
        swaps.iter().try_for_each(|p| relation.check(p))?;
        let places = tree.places().len();
        same_size(places, relation.degree())?;
        Ok(Self { tree, places })
    }

    /// Each of [`Tree::swaps`] must be a generator of the group. It is not looked for among what
    /// the generators make, so a refusal does not say that it is not there.
    ///
    /// This is for places that are only some points of a larger relation, such as the inputs of a
    /// program: check the symmetries there, and give what they do to the inputs. This trusts the
    /// caller that they were checked.
    pub fn of(group: &PermutationGroup, tree: Tree) -> Result<Self> {
        let swaps = tree.swaps()?;
        let places = tree.places().len();
        same_size(places, group.degree())?;
        if !swaps.iter().all(|p| p.is_identity() || group.generators().contains(p)) {
            return Err(Error::Unsupported("the tree needs a swap that is not among the generators"));
        }
        Ok(Self { tree, places })
    }

    pub fn tree(&self) -> &Tree {
        &self.tree
    }

    /// The values of one row in the order of the leaves, after sorting the parts of every unordered
    /// node, inner ones first. It is as long as the row, and nothing larger is ever made.
    pub fn key<T: Clone + Ord>(&self, row: &[T]) -> Result<Vec<T>> {
        same_size(row.len(), self.places)?;
        Ok(self.tree.sorted(row))
    }
}

/// The blocks of `second` are made of blocks of `first`. This sends a point through both. The
/// blocks of the result have the numbers they have in `second`.
pub fn compose(first: &Partition, second: &Partition) -> Result<Partition> {
    same_size(second.points(), first.blocks())?;
    Ok(Partition::by(first.points(), |i| second.ids()[first.ids()[i]]))
}

/// Two points of one block and an output where they differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Witness {
    pub points: [usize; 2],
    pub output: usize,
}

/// Whether a table depends on the block alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Factored<T> {
    /// One row for each block. Going to the block and then through this gives the whole table.
    Exact(Vec<Vec<T>>),
    Differs(Witness),
}

fn same_lengths<T>(rows: &[Vec<T>], blocks: &Partition) -> Result<()> {
    same_size(rows.len(), blocks.points())?;
    rows.iter().try_for_each(|row| same_size(row.len(), rows[0].len()))
}

/// Compare every row with the first one of its block. Values are compared with `==`, so this is
/// exact for exact numbers only.
pub fn factor<T: Clone + PartialEq>(rows: &[Vec<T>], blocks: &Partition) -> Result<Factored<T>> {
    same_lengths(rows, blocks)?;
    // Blocks are numbered as they first appear, so a new one is always the next.
    let mut first: Vec<usize> = vec![];
    for (i, &b) in blocks.ids().iter().enumerate() {
        if b == first.len() {
            first.push(i);
        }
        if let Some(output) = rows[i].iter().zip(&rows[first[b]]).position(|(x, y)| x != y) {
            return Ok(Factored::Differs(Witness { points: [first[b], i], output }));
        }
    }
    Ok(Factored::Exact(first.into_iter().map(|i| rows[i].clone()).collect()))
}

/// The same for the transitions of a chain, where the states that are gone to are put in blocks
/// too. It compares the total for each block and not single entries. For a [`Witness`] the
/// output is a block.
///
/// If this is exact, then from every start, taking steps and then looking at the block is the same
/// as looking at the block and then taking steps of the smaller chain. If it differs, that fails
/// for some start. It can still hold for a particular one.
pub fn lump<T: Clone + PartialEq + Add<Output = T>>(rows: &[Vec<T>], blocks: &Partition) -> Result<Factored<T>> {
    same_lengths(rows, blocks)?;
    rows.iter().try_for_each(|row| same_size(row.len(), rows.len()))?;
    let totals: Vec<Vec<T>> = rows.iter().map(|row| totals(row, blocks, |a, b| a + b)).collect();
    factor(&totals, blocks)
}

/// Add up the rows of each block, such as counts of what was seen. This adds with `+`, so integers
/// must be small enough not to overflow.
pub fn sum_rows<T: Clone + Add<Output = T>>(rows: &[Vec<T>], blocks: &Partition) -> Result<Vec<Vec<T>>> {
    same_lengths(rows, blocks)?;
    Ok(totals(rows, blocks, |a, b| a.into_iter().zip(b).map(|(a, b)| a + b).collect()))
}

/// The total of each block. No zero is needed, as every block has a point.
fn totals<T: Clone>(values: &[T], blocks: &Partition, add: impl Fn(T, T) -> T) -> Vec<T> {
    let mut out: Vec<Option<T>> = vec![None; blocks.blocks()];
    for (value, &b) in values.iter().zip(blocks.ids()) {
        out[b] = Some(match out[b].take() {
            Some(sum) => add(sum, value.clone()),
            None => value.clone(),
        });
    }
    out.into_iter().map(|sum| sum.expect("a block has a point")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use Tree::{Ordered, Place, Unordered};

    /// All partitions of a few points.
    fn partitions(points: usize) -> Vec<Partition> {
        let mut out = vec![vec![]];
        for _ in 0..points {
            out = out
                .into_iter()
                .flat_map(|ids: Vec<usize>| {
                    let next = ids.iter().max().map_or(0, |m| m + 1);
                    (0..=next).map(move |b| [&ids[..], &[b]].concat())
                })
                .collect();
        }
        out.iter().map(|ids| Partition::by(points, |i| ids[i])).collect()
    }

    /// The bits of a row, the first place highest.
    fn bits(places: usize, x: usize) -> Vec<bool> {
        (0..places).rev().map(|k| x >> k & 1 == 1).collect()
    }

    fn act(p: &Permutation, x: usize) -> usize {
        p.apply(&bits(p.degree(), x)).unwrap().iter().fold(0, |n, &bit| 2 * n + usize::from(bit))
    }

    /// The orbits on all rows of bits, by moving every row. This is the reference for the keys.
    fn orbits(group: &PermutationGroup) -> Partition {
        group.orbits_on(1 << group.degree(), act).unwrap()
    }

    fn group(places: usize, swaps: &[(usize, usize)]) -> PermutationGroup {
        PermutationGroup::new(places, swaps.iter().map(|&(i, j)| Permutation::from_cycles(places, &[&[i, j]]).unwrap()).collect()).unwrap()
    }

    /// A column with the value of a function on each row of bits.
    fn table(places: usize, f: impl Fn(&[bool]) -> bool) -> Vec<Vec<bool>> {
        (0..1 << places).map(|x| vec![f(&bits(places, x))]).collect()
    }

    fn parts(range: std::ops::Range<usize>) -> Tree {
        let n = range.len();
        if n == 1 {
            return Place(range.start);
        }
        let middle = range.start + n / 2;
        Unordered(vec![parts(range.start..middle), parts(middle..range.end)])
    }

    #[test]
    fn counts_are_the_orbits_of_rows_for_all_partitions_of_places() {
        let every = partitions(4);
        assert_eq!(every.len(), 15);
        for blocks in every {
            // Points of one color with no edges, so the colors say what can be exchanged.
            let relation = Relation::new(blocks.ids(), Vec::<(usize, usize, u8)>::new()).unwrap();
            let swaps: Vec<_> = blocks.members().iter().flat_map(|m| m.windows(2).map(|w| (w[0], w[1])).collect::<Vec<_>>()).collect();
            let counts = BlockCounts::certified(&relation, &blocks, &swaps).unwrap();
            assert_eq!(counts.blocks(), &blocks);
            assert_eq!(Partition::by(16, |x| counts.key(&bits(4, x)).unwrap()), orbits(&group(4, &swaps)));
            // One swap less leaves a block in two.
            if let Some((_, fewer)) = swaps.split_last() {
                assert!(matches!(BlockCounts::certified(&relation, &blocks, fewer), Err(Error::Unsupported(_))));
            }
        }
    }

    #[test]
    fn counts_are_never_accepted_for_less_than_all_exchanges() {
        // Up to three generators among all permutations of four places.
        let digits = |code: usize| (0..4).map(|k| code >> (2 * k) & 3).collect::<Vec<_>>();
        let every: Vec<Permutation> = (0..256).filter_map(|code| Permutation::new(digits(code)).ok()).collect();
        assert_eq!(every.len(), 24);
        let (mut accepted, mut refused) = (0, 0);
        for i in 0..24 {
            for j in 0..=i {
                for k in 0..=j {
                    let group = PermutationGroup::new(4, [i, j, k].map(|k| every[k].clone()).to_vec()).unwrap();
                    match BlockCounts::of(&group) {
                        Ok(counts) => {
                            accepted += 1;
                            assert_eq!(Partition::by(16, |x| counts.key(&bits(4, x)).unwrap()), orbits(&group));
                        }
                        Err(why) => {
                            refused += 1;
                            assert!(matches!(why, Error::Unsupported(_)));
                        }
                    }
                }
            }
        }
        assert!(accepted > 50 && refused > 50, "{accepted} {refused}");
    }

    #[test]
    fn counts_need_checked_swaps() {
        // 0 and 1 are alike. 2 has another color, and 3 has a loop.
        let relation = Relation::new(&[0, 0, 1, 0], [(3, 3, "loop")]).unwrap();
        let two = Partition::by(4, |i| i.max(1));
        assert_eq!(BlockCounts::certified(&relation, &two, &[(0, 1)]).unwrap().key(&[true, true, false, true]).unwrap(), [2, 0, 1]);
        let refused = |blocks: &Partition, swaps: &[(usize, usize)]| BlockCounts::certified(&relation, blocks, swaps).unwrap_err();
        assert!(matches!(refused(&Partition::by(4, |i| i == 3), &[(0, 1), (1, 2)]), Error::NotPreserved(_)));
        assert!(matches!(refused(&Partition::by(4, |i| i == 2), &[(0, 1), (1, 3)]), Error::NotPreserved(_)));
        assert!(matches!(refused(&two, &[]), Error::Unsupported(_)));
        assert!(matches!(refused(&Partition::by(4, |i| i), &[(0, 1)]), Error::Inconsistent(_)));
        assert!(matches!(refused(&two, &[(0, 0)]), Error::NotAPermutation(0)));
        assert!(matches!(refused(&two, &[(0, 4)]), Error::NoSuchPoint { point: 4, points: 4 }));
        assert!(matches!(refused(&Partition::by(3, |i| i), &[]), Error::SizeMismatch { got: 3, want: 4 }));
        let counts = BlockCounts::of(&group(2, &[(0, 1)])).unwrap();
        assert!(counts.key(&[true]).is_err() && counts.key(&[true; 3]).is_err());
    }

    #[test]
    fn a_ring_needs_more_than_counts() {
        let ring = Relation::new(&[0; 4], (0..4).map(|i| (i, (i + 1) % 4, "next"))).unwrap();
        let turn = Permutation::from_cycles(4, &[&[0, 1, 2, 3]]).unwrap();
        assert!(ring.check(&turn).is_ok());
        let turns = PermutationGroup::new(4, vec![turn]).unwrap();
        // One orbit of places would suggest one count for all. Both ways to ask for it are refused.
        assert_eq!(turns.orbits().blocks(), 1);
        assert!(matches!(BlockCounts::of(&turns), Err(Error::Unsupported(_))));
        let swaps = [(0, 1), (1, 2), (2, 3)];
        assert!(matches!(BlockCounts::certified(&ring, &turns.orbits(), &swaps), Err(Error::NotPreserved(_))));
        // The rows can be listed here, so their orbits can be had directly.
        let by_turning = orbits(&turns);
        let by_count = Partition::by(16, |x| x.count_ones());
        assert_eq!((by_turning.blocks(), by_count.blocks()), (6, 5));
        assert!(by_turning.refines(&by_count).unwrap());
        assert_eq!(by_count.ids()[0b1100], by_count.ids()[0b1010]);
        assert_ne!(by_turning.ids()[0b1100], by_turning.ids()[0b1010]);
        // Turning does not change whether two neighbours are on, but the count does not tell it.
        let neighbours = table(4, |x| (0..4).any(|i| x[i] && x[(i + 1) % 4]));
        let Factored::Exact(small) = factor(&neighbours, &by_turning).unwrap() else { panic!() };
        assert_eq!(small.len(), 6);
        assert_eq!(factor(&neighbours, &by_count).unwrap(), Factored::Differs(Witness { points: [0b0011, 0b0101], output: 0 }));
    }

    #[test]
    fn unknown_large_groups_are_refused_and_known_ones_need_no_list() {
        let n = 500;
        let turn = Permutation::new((0..n).map(|i| (i + 1) % n).collect()).unwrap();
        let swap = Permutation::from_cycles(n, &[&[0, 1]]).unwrap();
        // These two make every exchange. That is not worked out, so it is refused and not guessed.
        let hidden = PermutationGroup::new(n, vec![turn.clone(), swap]).unwrap();
        assert!(matches!(BlockCounts::of(&hidden), Err(Error::Unsupported(_))));
        // With swaps that connect all places, a further generator does no harm.
        let mut all = group(n, &(1..n).map(|i| (i - 1, i)).collect::<Vec<_>>()).generators().to_vec();
        all.push(turn);
        let counts = BlockCounts::of(&PermutationGroup::new(n, all).unwrap()).unwrap();
        assert_eq!(counts.key(&(0..n).map(|i| i % 5 == 0).collect::<Vec<_>>()).unwrap(), [100]);
        // Two swaps at once are not two swaps: 1010 and 1001 have equal counts in both pairs.
        let both = PermutationGroup::new(4, vec![Permutation::from_cycles(4, &[&[0, 1], &[2, 3]]).unwrap()]).unwrap();
        assert!(matches!(BlockCounts::of(&both), Err(Error::Unsupported(_))));
        assert_ne!(orbits(&both).ids()[0b1010], orbits(&both).ids()[0b1001]);
    }

    #[test]
    fn nested_keys_are_the_orbits_of_rows() {
        let trees = [
            (parts(0..8), 21), // 2, then 2*3/2 = 3, then 3*4/2 = 6, then 6*7/2 = 21
            (Ordered(vec![parts(0..4), parts(4..8)]), 36),
            (Unordered(vec![Ordered(vec![Place(3), Place(0)]), Ordered(vec![Place(1), Place(2)])]), 10),
            (Unordered(vec![Place(2), Place(0), Place(1)]), 4),
            (Unordered((0..3).map(|k| parts(2 * k..2 * k + 2)).collect()), 10),
            (Ordered(vec![Place(1), parts(2..4), Place(0)]), 12),
        ];
        for (tree, count) in trees {
            let places = tree.places().len();
            let group = PermutationGroup::new(places, tree.swaps().unwrap()).unwrap();
            let nested = Nested::of(&group, tree.clone()).unwrap();
            let keys = Partition::by(1 << places, |x| nested.key(&bits(places, x)).unwrap());
            assert_eq!(keys, orbits(&group), "{tree:?}");
            assert_eq!(keys.blocks(), count, "{tree:?}");
            assert_eq!(nested.tree(), &tree);
        }
        // Values other than bits, by hand.
        let nested = Nested::of(&PermutationGroup::new(4, parts(0..4).swaps().unwrap()).unwrap(), parts(0..4)).unwrap();
        assert_eq!(nested.key(&["d", "b", "c", "a"]).unwrap(), ["a", "c", "b", "d"]);
        assert!(nested.key(&["d", "b", "c"]).is_err());
    }

    #[test]
    fn nested_swaps_are_each_checked() {
        // Pairs (0,1) and (2,3): the color of an edge says whether both ends are in one pair.
        let pairs = |i: usize, j: usize| i / 2 == j / 2;
        let edges = |color: &dyn Fn(usize, usize) -> i32| {
            let all = (0..4).flat_map(|i| (0..4).map(move |j| (i, j))).filter(|(i, j)| i != j);
            Relation::new(&[0; 4], all.map(|(i, j)| (i, j, color(i, j))).collect::<Vec<_>>()).unwrap()
        };
        let even = edges(&|i, j| i32::from(pairs(i, j)));
        assert!(Nested::certified(&even, parts(0..4)).is_ok());
        // The same tree with the pairs mixed up, or with all four alike, is not allowed.
        let mixed = Unordered(vec![Unordered(vec![Place(0), Place(2)]), Unordered(vec![Place(1), Place(3)])]);
        assert!(matches!(Nested::certified(&even, mixed), Err(Error::NotPreserved(_))));
        assert!(matches!(Nested::certified(&even, Unordered((0..4).map(Place).collect())), Err(Error::NotPreserved(_))));
        // 0 belongs to 2 and 1 to 3. The two pairs can be swapped together, but not one alone.
        let tied = Relation::new(&[0, 0, 1, 1], [(0, 2, 0), (1, 3, 0)]).unwrap();
        assert!(tied.check(&Permutation::from_cycles(4, &[&[0, 1], &[2, 3]]).unwrap()).is_ok());
        assert!(matches!(Nested::certified(&tied, Ordered(vec![parts(0..2), parts(2..4)])), Err(Error::NotPreserved(_))));
        let together = Unordered(vec![Ordered(vec![Place(0), Place(2)]), Ordered(vec![Place(1), Place(3)])]);
        let nested = Nested::certified(&tied, together).unwrap();
        assert_ne!(nested.key(&[1, 0, 1, 0]).unwrap(), nested.key(&[1, 0, 0, 1]).unwrap());
        // Trees that are not trees of all places, or whose parts do not match.
        for bad in [Unordered(vec![Place(0), Place(0)]), Unordered(vec![Place(0), Place(2)])] {
            assert!(matches!(bad.swaps(), Err(Error::NotAPermutation(_))));
        }
        assert!(matches!(Nested::certified(&even, parts(0..2)), Err(Error::SizeMismatch { .. })));
        let uneven = Unordered(vec![Place(0), parts(1..3)]);
        assert!(matches!(uneven.swaps(), Err(Error::Unsupported(_))));
        let unlike = Unordered(vec![parts(0..2), Ordered(vec![Place(2), Place(3)])]);
        assert!(matches!(unlike.swaps(), Err(Error::Unsupported(_))));
        assert!(matches!(Nested::of(&group(4, &[(0, 1), (2, 3)]), parts(0..4)), Err(Error::Unsupported(_))));
    }

    #[test]
    fn a_program_can_prove_the_swaps_of_its_inputs() {
        // Inputs 0..4, their gates 4 and 5, and the root 6. All gates here treat both sides alike.
        let program = |gates: [&'static str; 3]| {
            let points = [&["input"; 4][..], &gates].concat();
            Relation::new(&points, [(0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)].map(|(i, j)| (i, j, ()))).unwrap()
        };
        let whole: [&[&[usize]]; 3] = [&[&[0, 2], &[1, 3], &[4, 5]], &[&[0, 1]], &[&[2, 3]]];
        let whole = whole.map(|cycles| Permutation::from_cycles(7, cycles).unwrap());
        let same = program(["and", "and", "or"]);
        assert!(whole.iter().all(|p| same.check(p).is_ok()));
        let on_inputs = whole.iter().map(|p| Permutation::new(p.images()[..4].to_vec()).unwrap()).collect();
        let nested = Nested::of(&PermutationGroup::new(4, on_inputs).unwrap(), parts(0..4)).unwrap();
        let keys = Partition::by(16, |x| nested.key(&bits(4, x)).unwrap());
        assert_eq!(keys.blocks(), 6);
        let Factored::Exact(small) = factor(&table(4, |x| x[0] && x[1] || x[2] && x[3]), &keys).unwrap() else { panic!() };
        assert_eq!(small.iter().filter(|row| row[0]).count(), 3);
        // With another gate the swap of the sides fails, in the graph and in the function.
        assert!(program(["and", "or", "or"]).check(&whole[0]).is_err());
        assert!(matches!(factor(&table(4, |x| x[0] && x[1] || x[2] || x[3]), &keys).unwrap(), Factored::Differs(_)));
    }

    #[test]
    fn wide_rows_have_keys_without_a_table() {
        // 1024 places would have 2^1024 rows.
        let n = 1024;
        let tree = parts(0..n);
        let swaps = tree.swaps().unwrap();
        assert_eq!(swaps.len(), n - 1);
        let nested = Nested::of(&PermutationGroup::new(n, swaps.clone()).unwrap(), tree).unwrap();
        let row: Vec<bool> = (0..n).map(|i| i * i % 7 < 3).collect();
        let key = nested.key(&row).unwrap();
        assert_eq!(key.iter().filter(|&&on| on).count(), row.iter().filter(|&&on| on).count());
        let moved = swaps.iter().step_by(3).fold(row, |row, p| p.apply(&row).unwrap());
        assert_eq!(nested.key(&moved).unwrap(), key);
        assert_eq!(nested.key(&key).unwrap(), key);
    }

    #[test]
    fn factoring_agrees_with_all_pairs_for_every_partition_of_six_points() {
        let every = partitions(6);
        assert_eq!(every.len(), 203);
        for code in 0..64 {
            // Two outputs, so that the place of the difference is tested too.
            let rows: Vec<Vec<i32>> = (0..6).map(|i| vec![7, code >> i & 1]).collect();
            for blocks in &every {
                let ids = blocks.ids();
                let holds = (0..6).all(|i| (0..6).all(|j| ids[i] != ids[j] || rows[i] == rows[j]));
                match factor(&rows, blocks).unwrap() {
                    Factored::Exact(small) => {
                        assert!(holds && small.len() == blocks.blocks());
                        assert!((0..6).all(|i| small[ids[i]] == rows[i]));
                    }
                    Factored::Differs(Witness { points: [i, j], output }) => {
                        assert!(!holds && i < j && ids[i] == ids[j] && output == 1);
                        assert_ne!(rows[i][output], rows[j][output]);
                    }
                }
            }
        }
    }

    #[test]
    fn an_exchange_can_change_a_function_whose_pairs_look_alike() {
        // Parity of the first three of four bits. Among rows with any two bits on, half are odd.
        let odd = table(4, |x| x[0] ^ x[1] ^ x[2]);
        for (i, j) in (0..4).flat_map(|j| (0..j).map(move |i| (i, j))) {
            let hit: Vec<usize> = (0..16).filter(|&x| bits(4, x)[i] && bits(4, x)[j]).collect();
            assert_eq!((hit.len(), hit.iter().filter(|&&x| odd[x][0]).count()), (4, 2));
        }
        let alike = |swaps: &[(usize, usize)]| factor(&odd, &orbits(&group(4, swaps))).unwrap();
        assert!(matches!(alike(&[(0, 1), (1, 2)]), Factored::Exact(small) if small.len() == 8));
        assert_eq!(alike(&[(2, 3)]), Factored::Differs(Witness { points: [0b0001, 0b0010], output: 0 }));
    }

    #[test]
    fn two_steps_are_one() {
        for first in partitions(5) {
            for second in partitions(first.blocks()) {
                let both = compose(&first, &second).unwrap();
                assert!(first.refines(&both).unwrap());
                assert!((0..5).all(|i| both.ids()[i] == second.ids()[first.ids()[i]]), "the numbers are those of `second`");
                // For every table of bits, both steps work out exactly if the one does.
                for code in 0..32 {
                    let rows: Vec<Vec<i32>> = (0..5).map(|i| vec![code >> i & 1]).collect();
                    let once = factor(&rows, &both).unwrap();
                    let twice = match factor(&rows, &first).unwrap() {
                        Factored::Exact(small) => factor(&small, &second).unwrap(),
                        no => no,
                    };
                    match (&once, &twice) {
                        (Factored::Exact(a), Factored::Exact(b)) => assert_eq!(a, b),
                        (Factored::Differs(_), Factored::Differs(_)) => (),
                        _ => panic!("{first:?} {second:?} {code}"),
                    }
                }
                let counts: Vec<Vec<u64>> = (0..5).map(|i| vec![1 << i, 100 + i]).collect();
                let steps = sum_rows(&sum_rows(&counts, &first).unwrap(), &second).unwrap();
                assert_eq!(steps, sum_rows(&counts, &both).unwrap());
            }
        }
        assert!(compose(&Partition::by(3, |i| i), &Partition::by(2, |i| i)).is_err());
    }

    fn step(start: &[u64], rows: &[Vec<u64>]) -> Vec<u64> {
        (0..rows[0].len()).map(|j| start.iter().zip(rows).map(|(s, row)| s * row[j]).sum()).collect()
    }

    fn project(state: &[u64], blocks: &Partition) -> Vec<u64> {
        blocks.members().iter().map(|m| m.iter().map(|&i| state[i]).sum()).collect()
    }

    #[test]
    fn a_lumped_chain_steps_like_the_whole_one() {
        // All chains on three states with chances 0, 1/3, 2/3 and 1, written in thirds.
        let row: Vec<Vec<u64>> = (0..4).flat_map(|a| (0..4 - a).map(move |b| vec![a, b, 3 - a - b])).collect();
        assert_eq!(row.len(), 10);
        let (mut exact, mut not_factored) = (0, 0);
        for code in 0..1000 {
            let rows = vec![row[code / 100].clone(), row[code / 10 % 10].clone(), row[code % 10].clone()];
            for blocks in partitions(3) {
                // The reference: one step from each state, and then the block.
                let start = |i: usize| (0..3).map(|j| u64::from(i == j)).collect::<Vec<_>>();
                let seen: Vec<Vec<u64>> = (0..3).map(|i| project(&step(&start(i), &rows), &blocks)).collect();
                let ids = blocks.ids();
                let holds = (0..3).all(|i| (0..3).all(|j| ids[i] != ids[j] || seen[i] == seen[j]));
                match lump(&rows, &blocks).unwrap() {
                    Factored::Exact(small) => {
                        assert!(holds);
                        exact += 1;
                        not_factored += usize::from(matches!(factor(&rows, &blocks).unwrap(), Factored::Differs(_)));
                        assert!(small.iter().all(|row| row.iter().sum::<u64>() == 3));
                        for start in [start(0), start(1), start(2), vec![1, 2, 4]] {
                            let (mut whole, mut part) = (start.clone(), project(&start, &blocks));
                            for _ in 0..5 {
                                (whole, part) = (step(&whole, &rows), step(&part, &small));
                                assert_eq!(project(&whole, &blocks), part);
                            }
                        }
                    }
                    Factored::Differs(Witness { points: [i, j], output }) => {
                        assert!(!holds && ids[i] == ids[j]);
                        assert_ne!(seen[i][output], seen[j][output]);
                    }
                }
            }
        }
        // Often the totals agree where the entries do not.
        assert!(exact > 2000 && not_factored > 100, "{exact} {not_factored}");
    }

    #[test]
    fn totals_decide_and_not_entries() {
        // States 0 and 1 go to different places, but to the pair {0, 1} equally often.
        let rows = vec![vec![3, 1, 2], vec![0, 4, 2], vec![5, 0, 1]];
        let pair = Partition::by(3, |i| i / 2);
        assert_eq!(factor(&rows, &pair).unwrap(), Factored::Differs(Witness { points: [0, 1], output: 0 }));
        assert_eq!(lump(&rows, &pair).unwrap(), Factored::Exact(vec![vec![4, 2], vec![5, 1]]));
        let other = Partition::by(3, |i| i.min(1));
        assert_eq!(lump(&rows, &other).unwrap(), Factored::Differs(Witness { points: [1, 2], output: 0 }));
    }

    #[test]
    fn tables_of_the_wrong_size_are_refused() {
        let two = Partition::by(2, |_| ());
        for rows in [vec![vec![1, 2]], vec![vec![1, 2], vec![1]]] {
            assert!(factor(&rows, &two).is_err() && lump(&rows, &two).is_err() && sum_rows(&rows, &two).is_err());
        }
        let wide = vec![vec![1, 2, 3], vec![1, 2, 3]];
        assert!(factor(&wide, &two).is_ok() && lump(&wide, &two).is_err());
        assert_eq!(sum_rows(&wide, &two).unwrap(), [[2, 4, 6]]);
        let none = Partition::by(0, |i| i);
        assert_eq!(factor::<i32>(&[], &none).unwrap(), Factored::Exact(vec![]));
        assert_eq!(lump::<i32>(&[], &none).unwrap(), Factored::Exact(vec![]));
    }
}
