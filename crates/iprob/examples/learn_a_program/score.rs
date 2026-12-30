//! How well a predictor does on rows, and how much room it takes. All models are scored here.

use crate::data::{used, Column, Rows, Teacher, Training};
use crate::program::Program;
use iprob::{Error, Result};
use serde::Serialize;

/// Something fitted that gives the chance that the answer is yes.
pub trait Predictor {
    fn chance(&self, row: &[bool]) -> Result<f64>;

    /// The chance for every row, in order. Worth replacing where it can be done faster.
    fn chances(&self, rows: &Rows) -> Result<Vec<f64>> {
        let mut row = vec![];
        let mut one = |r| {
            rows.read(r, &mut row);
            self.chance(&row)
        };
        (0..rows.count()).map(&mut one).collect()
    }

    /// The bytes needed to store it, from [`stored`].
    fn bytes(&self) -> usize;
}

/// A loss is only lower if it is lower by more than this. Equal losses can differ by rounding.
pub const TIE: f64 = 1e-12;

/// The lowest loss, or the first of those that are equal, with what it belongs to.
fn lowest<T>(losses: impl Iterator<Item = (f64, T)>) -> Option<(f64, T)> {
    losses.reduce(|best, next| if next.0 < best.0 - TIE { next } else { best })
}

/// The size of a model in the encoding that all models share: 2 bytes to refer to an input, a
/// node or a branch, 1 for the table of a gate, and 8 for a chance.
pub fn stored(references: usize, gates: usize, chances: usize) -> usize {
    2 * references + gates + 8 * chances
}

/// The chance of yes after `ones` times yes in `count` rows. An empty group gets 1/2.
pub fn rate(ones: usize, count: usize) -> f64 {
    (ones as f64 + 0.5) / (count as f64 + 1.0)
}

/// How often each answer came with each value of a yes/no result: `[value][answer]`.
pub type Tally = [[usize; 2]; 2];

/// Count the rows by `value`, a column as in [`Rows`], and answer.
pub fn tally(value: &[u64], rows: &Rows) -> Tally {
    debug_assert_eq!(value.len(), rows.answer().len());
    let (mut on, mut ones, mut both) = (0, 0, 0);
    for (v, a) in value.iter().zip(rows.answer()) {
        on += v.count_ones() as usize;
        ones += a.count_ones() as usize;
        both += (v & a).count_ones() as usize;
    }
    [[rows.count() + both - on - ones, ones - both], [on - both, both]]
}

/// The smoothed rate of yes for each value.
pub fn rates(t: &Tally) -> [f64; 2] {
    t.map(|[no, yes]| rate(yes, no + yes))
}

/// The mean log loss in bits when the chance of yes is `rates[value]`.
pub fn tally_loss(t: &Tally, rates: &[f64; 2]) -> f64 {
    let bits = |n: usize, p: f64| if n == 0 { 0.0 } else { -(n as f64) * p.log2() };
    let count: usize = t.iter().flatten().sum();
    t.iter().zip(rates).map(|([no, yes], &p)| bits(*no, 1.0 - p) + bits(*yes, p)).sum::<f64>() / count as f64
}

/// Means over rows.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Loss {
    /// Log loss, in bits.
    pub bits: f64,
    /// How often the likelier answer is wrong. A chance of exactly 1/2 counts as yes.
    pub error: f64,
}

pub fn loss(model: &impl Predictor, rows: &Rows) -> Result<Loss> {
    let chances = model.chances(rows)?;
    if chances.is_empty() || chances.len() != rows.count() {
        return Err(Error::SizeMismatch { got: chances.len(), want: rows.count().max(1) });
    }
    let (mut bits, mut wrong) = (0.0, 0);
    for (r, p) in chances.iter().enumerate() {
        let yes = crate::data::bit(rows.answer(), r);
        bits -= if yes { *p } else { 1.0 - p }.log2();
        wrong += usize::from((*p >= 0.5) != yes);
    }
    let count = rows.count() as f64;
    Ok(Loss { bits: bits / count, error: wrong as f64 / count })
}

/// The chance of yes in the training rows, whatever the inputs are.
pub struct Constant(f64);

impl Constant {
    pub fn fit(train: &Rows) -> Self {
        let ones = train.answer().iter().map(|w| w.count_ones() as usize).sum();
        Self(rate(ones, train.count()))
    }
}

impl Predictor for Constant {
    fn chance(&self, _: &[bool]) -> Result<f64> {
        Ok(self.0)
    }

    fn bytes(&self) -> usize {
        stored(0, 0, 1)
    }
}

/// One input, and the chance of yes for each of its values.
pub struct Single {
    pub input: usize,
    rates: [f64; 2],
}

impl Single {
    /// The input with the lowest training loss, or the first of those.
    pub fn fit(train: &Rows) -> Self {
        let tallies = train.inputs().iter().map(|column| tally(column, train));
        let losses = tallies.enumerate().map(|(input, t)| (tally_loss(&t, &rates(&t)), Self { input, rates: rates(&t) }));
        lowest(losses).expect("there are inputs").1
    }
}

impl Predictor for Single {
    fn chance(&self, row: &[bool]) -> Result<f64> {
        let on = row.get(self.input).ok_or(Error::IndexOutOfBounds(self.input))?;
        Ok(self.rates[usize::from(*on)])
    }

    fn bytes(&self) -> usize {
        stored(1, 0, 2)
    }
}

/// A decision tree: look at one input, then go on in the branch for its value.
pub enum Tree {
    Leaf(f64),
    Split { input: usize, branches: Box<[Tree; 2]> },
}

impl Tree {
    /// Split on the input after which the least is unknown about the answer, or the first of
    /// those, until the depth is used up, all answers are the same, or no input differs.
    pub fn fit(train: &Rows, depth: usize) -> Self {
        let all = (0..train.count().div_ceil(64)).map(|w| used(train.count(), w)).collect();
        Self::grow(train, all, depth)
    }

    /// The tree for the rows that are set in `here`.
    fn grow(train: &Rows, here: Column, depth: usize) -> Self {
        let count = |column: &[u64]| -> [usize; 2] {
            let (mut on, mut both) = (0, 0);
            for ((h, c), a) in here.iter().zip(column).zip(train.answer()) {
                on += (h & c).count_ones() as usize;
                both += (h & c & a).count_ones() as usize;
            }
            [on - both, both]
        };
        let [no, yes] = count(&here);
        let unknown = |input: usize| {
            let [n, y] = count(&train.inputs()[input]);
            let t = [[no - n, yes - y], [n, y]];
            let seen = t.map(|[n, y]| y as f64 / (n + y).max(1) as f64);
            (n + y > 0 && n + y < no + yes).then(|| (tally_loss(&t, &seen), input))
        };
        let best = if depth == 0 || no == 0 || yes == 0 {
            None
        } else {
            lowest((0..train.width()).filter_map(unknown))
        };
        let Some((_, input)) = best else { return Self::Leaf(rate(yes, no + yes)) };
        let part = |flip: u64| here.iter().zip(&train.inputs()[input]).map(|(h, c)| h & (c ^ flip)).collect();
        let branches = [part(u64::MAX), part(0)].map(|rows| Self::grow(train, rows, depth - 1));
        Self::Split { input, branches: Box::new(branches) }
    }

    /// The depth with the lowest validation loss, or the first of those, and its tree.
    pub fn choose(given: &Training, depths: &[usize]) -> Result<(usize, Self)> {
        let mut best: Option<(f64, usize, Self)> = None;
        for &depth in depths {
            let tree = Self::fit(given.train, depth);
            let bits = loss(&tree, given.validation)?.bits;
            if best.as_ref().is_none_or(|b| bits < b.0) {
                best = Some((bits, depth, tree));
            }
        }
        best.map(|(_, depth, tree)| (depth, tree)).ok_or(Error::Malformed("no depth to choose from".into()))
    }

    pub fn leaves(&self) -> usize {
        match self {
            Self::Leaf(_) => 1,
            Self::Split { branches, .. } => branches.iter().map(Self::leaves).sum(),
        }
    }
}

impl Predictor for Tree {
    fn chance(&self, row: &[bool]) -> Result<f64> {
        match self {
            Self::Leaf(chance) => Ok(*chance),
            Self::Split { input, branches } => {
                let on = row.get(*input).ok_or(Error::IndexOutOfBounds(*input))?;
                branches[usize::from(*on)].chance(row)
            }
        }
    }

    /// A split refers to its input and its two branches.
    fn bytes(&self) -> usize {
        stored(3 * (self.leaves() - 1), 0, self.leaves())
    }
}

/// The true wiring and gates, with root rates from the training rows. For reference only.
pub fn reference(teacher: &Teacher, train: &Rows) -> Result<Program> {
    let program = |rates| Program::new(teacher.wiring.clone(), teacher.gates.clone(), rates);
    let columns = program([0.5; 2])?.columns(train)?;
    program(rates(&tally(&columns[columns.len() - 1], train)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{bit, generate, Config, Task, Wiring};
    use crate::program::{apply, AND, LEFT, OR, XOR};

    struct By([f64; 2]);
    impl Predictor for By {
        fn chance(&self, row: &[bool]) -> Result<f64> {
            Ok(self.0[usize::from(row[0])])
        }
        fn bytes(&self) -> usize {
            0
        }
    }

    #[test]
    fn counting_agrees_with_scoring_row_by_row() {
        let (a, b) = (0x9d3c_5a17_0f2e_6b81, 0x2b7e_1516_28ae_d2a6);
        for count in [1usize, 63, 64, 65, 100, 128] {
            let cut = |c: [u64; 2]| (0..count.div_ceil(64)).map(|w| c[w] & used(count, w)).collect::<Vec<_>>();
            let rows = Rows::new(count, vec![cut([a, b])], cut([b, a])).unwrap();
            let t = tally(&rows.inputs()[0], &rows);
            assert_eq!(t.iter().flatten().sum::<usize>(), count);
            let by_row = loss(&By(rates(&t)), &rows).unwrap().bits;
            assert!((by_row - tally_loss(&t, &rates(&t))).abs() < 1e-12);
        }
        assert_eq!(rate(0, 0), 0.5);
        assert!(Rows::new(1, vec![vec![2]], vec![0]).is_err());
        assert!(Rows::new(65, vec![vec![0]], vec![0, 0]).is_err());
    }

    #[test]
    fn tables_and_trees_are_as_described() {
        let (l, r) = (0b1100, 0b1010);
        for gate in 0..16 {
            assert_eq!(apply(gate, l, r) & 15, u64::from(gate));
        }
        assert_eq!([AND, OR, XOR, LEFT].map(|g| apply(g, l, r) & 15), [l & r, l | r, l ^ r, l]);
        assert_eq!(Wiring::balanced(&[0, 1, 2, 3]).nodes, [[0, 1], [2, 3], [4, 5]]);
        assert_eq!(Wiring::balanced(&[2, 0, 1]).nodes, [[2, 0], [3, 1]]);
    }

    /// Rows from a list of inputs and answers.
    fn rows(list: &[(&[u8], u8)]) -> Rows {
        let column = |of: &dyn Fn(usize) -> u8| vec![(0..list.len()).map(|r| u64::from(of(r)) << r).sum()];
        let inputs = (0..list[0].0.len()).map(|i| column(&|r| list[r].0[i])).collect();
        Rows::new(list.len(), inputs, column(&|r| list[r].1)).unwrap()
    }

    #[test]
    fn losses_agree_with_a_sum_by_hand() {
        let four = rows(&[(&[0], 0), (&[0], 1), (&[1], 1), (&[1], 1)]);
        // Chances 1/4 and 1/2. The answers get 3/4, 1/4, 1/2 and 1/2.
        let got = loss(&By([0.25, 0.5]), &four).unwrap();
        assert!((got.bits - ((4.0f64 / 3.0).log2() + 2.0 + 1.0 + 1.0) / 4.0).abs() < 1e-12);
        assert_eq!(got.error, 0.25);
        // Three of four are yes, so the rate is 3.5 / 5.
        assert_eq!(Constant::fit(&four).chance(&[]).unwrap(), 0.7);
        assert_eq!(Single::fit(&four).rates, [0.5, 2.5 / 3.0]);
        assert!(loss(&By([0.5; 2]), &Rows::new(0, vec![vec![]], vec![]).unwrap()).is_err());
    }

    #[test]
    fn a_tree_splits_where_it_should() {
        // Yes if the second and the third input are on. The first is of no use.
        let list: Vec<([u8; 3], u8)> = (0..8).map(|i| ([i & 1, i >> 1 & 1, i >> 2 & 1], u8::from(i >= 6))).collect();
        let and = rows(&list.iter().map(|(x, y)| (&x[..], *y)).collect::<Vec<_>>());
        assert_eq!(Tree::fit(&and, 0).chance(&[true; 3]).unwrap(), 2.5 / 9.0);
        let tree = Tree::fit(&and, 8);
        let Tree::Split { input: 1, branches } = &tree else { panic!("the first of two equal inputs") };
        assert!(matches!(&**branches, [Tree::Leaf(_), Tree::Split { input: 2, .. }]));
        assert_eq!([[true, false, true], [true, true, false], [false, true, true]].map(|x| tree.chance(&x).unwrap()), [0.1, 0.5 / 3.0, 2.5 / 3.0]);
        // Two splits with 3 references each, and three chances.
        assert_eq!((tree.leaves(), tree.bytes()), (3, 2 * 6 + 3 * 8));
        assert!(tree.chance(&[true]).is_err());
        // Rows that no input tells apart cannot be split.
        assert_eq!(Tree::fit(&rows(&[(&[1], 0), (&[1], 1)]), 8).leaves(), 1);
    }

    #[test]
    fn the_first_of_equal_inputs_wins() {
        // Half of the answers are yes. One input is on for `a` of the no and `b` of the yes, the
        // other the opposite, so they say equally much. The sums for them are not always equal.
        for (a, b) in (0..=32).flat_map(|a| (0..=32).map(move |b| (a, b))).filter(|(a, b)| a != b) {
            let on = |no: u32, yes: u32| vec![((1u64 << no) - 1) | (((1u64 << yes) - 1) << 32)];
            let rows = Rows::new(64, vec![on(a, b), on(b, a)], vec![u64::MAX << 32]).unwrap();
            assert_eq!(Single::fit(&rows).input, 0);
            assert!(matches!(Tree::fit(&rows, 1), Tree::Split { input: 0, .. }));
        }
    }

    #[test]
    fn a_tree_agrees_with_counting_the_rows_like_it() {
        // At width 4 a tree of depth 8 looks at everything, so it has the rate of each row.
        let made = generate(&Config::new(Task::Noisy, 4, 1)).unwrap();
        let (train, tree) = (&made.splits.train, Tree::fit(&made.splits.train, 8));
        let all: Vec<Vec<bool>> = (0..train.count()).map(|r| (0..4).map(|i| bit(&train.inputs()[i], r)).collect()).collect();
        for row in &all[..64] {
            let like: Vec<usize> = (0..all.len()).filter(|&r| all[r] == *row).collect();
            let ones = like.iter().filter(|&&r| bit(train.answer(), r)).count();
            assert_eq!(tree.chance(row).unwrap(), rate(ones, like.len()));
        }
        assert_eq!(tree.leaves(), 16);
    }

    #[test]
    fn the_depth_is_chosen_on_other_rows() {
        let made = generate(&Config::new(Task::Random, 16, 2)).unwrap();
        let given = Training { wiring: &Wiring::balanced(&[0, 1]), train: &made.splits.train, validation: &made.splits.validation };
        let by = |depth, rows| loss(&Tree::fit(given.train, depth), rows).unwrap().bits;
        // On coin tosses a deep tree looks better on its own rows only.
        assert!(by(8, given.train) < by(2, given.train));
        assert_eq!(Tree::choose(&given, &[2, 4, 8]).unwrap().0, 2);
        assert!(Tree::choose(&given, &[]).is_err());
    }

    #[test]
    fn one_input_is_found_if_it_is_enough() {
        for seed in 0..5 {
            let made = generate(&Config::new(Task::Single, 32, seed)).unwrap();
            let train = &made.splits.train;
            let single = Single::fit(train);
            assert_eq!(train.inputs()[single.input], train.answer());
            assert!(loss(&single, &made.splits.validation).unwrap().bits < 0.001);
        }
    }
}
