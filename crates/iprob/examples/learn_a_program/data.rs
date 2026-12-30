//! The rows, the tree that connects the inputs, and the settings of a run.

use crate::program::{apply, Gate, AND, LEFT, OR, XOR};
use iprob::{Error, Result};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// One bit for each row: row `r` is bit `r % 64` of word `r / 64`, the lowest bit first.
/// There are `count.div_ceil(64)` words, and the unused bits of the last word are 0.
pub type Column = Vec<u64>;

/// The bits of word `word` that belong to one of `count` rows.
pub fn used(count: usize, word: usize) -> u64 {
    match count.saturating_sub(64 * word) {
        0 => 0,
        left @ 1..=63 => (1 << left) - 1,
        _ => u64::MAX,
    }
}

/// Rows of yes/no inputs, each with a yes/no answer, stored by column.
#[derive(Clone, Debug)]
pub struct Rows {
    count: usize,
    inputs: Vec<Column>,
    answer: Column,
}

impl Rows {
    /// Refuses columns of the wrong length, and bits that belong to no row.
    pub fn new(count: usize, inputs: Vec<Column>, answer: Column) -> Result<Self> {
        let words = count.div_ceil(64);
        for column in inputs.iter().chain([&answer]) {
            if column.len() != words {
                return Err(Error::SizeMismatch { got: column.len(), want: words });
            }
            if column.last().is_some_and(|last| last & !used(count, words - 1) != 0) {
                return Err(Error::Malformed("a bit is set after the last row".into()));
            }
        }
        Ok(Self { count, inputs, answer })
    }

    /// How many rows there are.
    pub fn count(&self) -> usize {
        self.count
    }

    /// How many inputs each row has.
    pub fn width(&self) -> usize {
        self.inputs.len()
    }

    /// The columns of the inputs, each with a bit for every row.
    pub fn inputs(&self) -> &[Column] {
        &self.inputs
    }

    pub fn answer(&self) -> &[u64] {
        &self.answer
    }

    /// Write the inputs of one row into `row`, which is cleared first.
    pub fn read(&self, r: usize, row: &mut Vec<bool>) {
        row.clear();
        row.extend(self.inputs.iter().map(|column| bit(column, r)));
    }
}

/// Row `r` of a column.
pub fn bit(column: &[u64], r: usize) -> bool {
    column[r / 64] >> (r % 64) & 1 == 1
}

/// Which two values meet at each node. With `d` inputs, the number `i < d` is input `i`, and
/// `d + k` is the result of node `k`. A node may only use inputs and earlier nodes, and the last
/// node is the root. This is plain data: `Program::new` is what checks it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Wiring {
    pub inputs: usize,
    /// The left and the right side of each node.
    pub nodes: Vec<[usize; 2]>,
}

impl Wiring {
    /// Neighbours meet in pairs, in the order given, then the pairs meet in pairs, up to the
    /// root. The nodes are numbered layer by layer. One left over goes up a layer unchanged.
    pub fn balanced(order: &[usize]) -> Self {
        let (inputs, mut layer, mut nodes) = (order.len(), order.to_vec(), vec![]);
        while layer.len() > 1 {
            let up = |pair: &[usize]| match *pair {
                [left, right] => {
                    nodes.push([left, right]);
                    inputs + nodes.len() - 1
                }
                _ => pair[0],
            };
            layer = layer.chunks(2).map(up).collect();
        }
        Self { inputs, nodes }
    }
}

/// All that a learner may see. It has no way to reach the test rows, or how the rows were made.
#[derive(Clone, Copy)]
pub struct Training<'a> {
    pub wiring: &'a Wiring,
    /// Gates and root rates are chosen on these rows alone.
    pub train: &'a Rows,
    /// Only for choosing between finished starts.
    pub validation: &'a Rows,
}

/// The rows of one run. Only the evaluator holds this.
pub struct Splits {
    pub train: Rows,
    pub validation: Rows,
    pub test: Rows,
}

/// How the answer depends on the inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    /// OR and AND in turn, on the tree that the learner is given.
    Aligned,
    /// The same, with a share of the answers flipped.
    Noisy,
    /// The same gates on a tree that pairs the inputs differently. The learner is not told.
    Shuffled,
    /// Whether an odd number of inputs is on.
    Parity,
    /// One input is the answer.
    Single,
    /// The answer is a coin toss.
    Random,
}

impl Task {
    pub const ALL: [Task; 6] = [Task::Aligned, Task::Noisy, Task::Shuffled, Task::Parity, Task::Single, Task::Random];
}

/// How long the search may go on.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Budget {
    /// Random starts, besides the greedy one.
    pub random_starts: usize,
    /// The most passes over the nodes for each start.
    pub passes: usize,
}

/// The settings of one run. The learner gets the budget only.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub task: Task,
    pub width: usize,
    pub seed: u64,
    pub train: usize,
    pub validation: usize,
    pub test: usize,
    /// The share of answers that is flipped, for [`Task::Noisy`].
    pub flips: f64,
    pub budget: Budget,
    /// The depths among which the decision tree is chosen, on the validation rows.
    pub depths: [usize; 3],
}

impl Config {
    pub fn new(task: Task, width: usize, seed: u64) -> Self {
        let flips = if task == Task::Noisy { 0.1 } else { 0.0 };
        let budget = Budget { random_starts: 7, passes: 10 };
        Self { task, width, seed, train: 4096, validation: 1024, test: 8192, flips, budget, depths: [2, 4, 8] }
    }
}

/// What random numbers are drawn for. Each has its own stream, so that a change in how many
/// one of them draws leaves the others as they were. A stream depends on the seed alone, so runs
/// with the same seed share input columns across tasks and widths, and are not independent.
#[derive(Clone, Copy, Debug)]
pub enum Stream {
    Train = 0,
    Validation = 1,
    Test = 2,
    Teacher = 3,
    Search = 4,
}

pub fn random(seed: u64, stream: Stream) -> ChaCha8Rng {
    let mut g = ChaCha8Rng::seed_from_u64(seed);
    g.set_stream(stream as u64);
    g
}

/// The program that gives the answers. Only the evaluator holds this.
#[derive(Clone, Debug, Serialize)]
pub struct Teacher {
    pub wiring: Wiring,
    pub gates: Vec<Gate>,
}

impl Teacher {
    /// The teacher of a task, or none if the answers are coin tosses.
    fn new(config: &Config) -> Option<Self> {
        let width = config.width;
        let mut g = random(config.seed, Stream::Teacher);
        let mut order: Vec<usize> = (0..width).collect();
        if config.task == Task::Shuffled {
            // Shuffle again if all pairs came out as neighbours: that is the tree of the learner.
            while order.chunks(2).all(|pair| pair[0] / 2 == pair[1] / 2) {
                order.shuffle(&mut g);
            }
        }
        let wiring = Wiring::balanced(&order);
        let gates = match config.task {
            Task::Random => return None,
            Task::Parity => vec![XOR; width - 1],
            Task::Single => {
                let it = g.random_range(0..width);
                // Follow the input up: a gate passes on its right side if the input is there.
                let mut holds: Vec<bool> = (0..width).map(|i| i == it).collect();
                let mut pass = |&[left, right]: &[usize; 2]| {
                    holds.push(holds[left] || holds[right]);
                    if holds[right] { RIGHT } else { LEFT }
                };
                wiring.nodes.iter().map(&mut pass).collect()
            }
            _ => {
                let layers = (1..).map(|k| width >> k).take_while(|&n| n > 0);
                layers.zip([OR, AND].into_iter().cycle()).flat_map(|(n, gate)| vec![gate; n]).collect()
            }
        };
        Some(Self { wiring, gates })
    }

    /// The answers for all rows at once.
    fn answers(&self, count: usize, inputs: &[Column]) -> Column {
        let mut values = inputs.to_vec();
        for (&[left, right], &gate) in self.wiring.nodes.iter().zip(&self.gates) {
            let both = values[left].iter().zip(&values[right]);
            values.push(both.enumerate().map(|(w, (&l, &r))| apply(gate, l, r) & used(count, w)).collect());
        }
        values.pop().expect("there is a root")
    }

    /// The exact chance of yes. The two sides of a node share no input, so they are independent.
    fn prevalence(&self) -> f64 {
        let mut on = vec![0.5; self.wiring.inputs];
        for (&[left, right], gate) in self.wiring.nodes.iter().zip(&self.gates) {
            let (l, r): (f64, f64) = (on[left], on[right]);
            let ways = [(1.0 - l) * (1.0 - r), (1.0 - l) * r, l * (1.0 - r), l * r];
            on.push((0..4).filter(|entry| gate >> entry & 1 == 1).map(|entry| ways[entry]).sum());
        }
        on[on.len() - 1]
    }
}

/// Passes on the right side and ignores the left one.
const RIGHT: Gate = 0b1010;

/// The rows of a run, and how they were made. Only the evaluator holds this.
pub struct Fixture {
    pub splits: Splits,
    pub teacher: Option<Teacher>,
    /// The exact chance of yes, flips included.
    pub prevalence: f64,
}

/// Make the rows of a run. The inputs are independent fair coins. Every split has its own stream.
pub fn generate(config: &Config) -> Result<Fixture> {
    let Config { width, seed, flips, .. } = *config;
    if width < 4 || !width.is_power_of_two() || !(0.0..=1.0).contains(&flips) {
        return Err(Error::Malformed(format!("no task has {width} inputs and a share of {flips} flipped")));
    }
    let teacher = Teacher::new(config);
    let split = |count: usize, stream| {
        let mut g = random(seed, stream);
        let mut coins = || -> Column { (0..count.div_ceil(64)).map(|w| g.random::<u64>() & used(count, w)).collect() };
        let inputs: Vec<Column> = (0..width).map(|_| coins()).collect();
        let mut answer = match &teacher {
            Some(teacher) => teacher.answers(count, &inputs),
            None => coins(),
        };
        if flips > 0.0 {
            (0..count).filter(|_| g.random_bool(flips)).for_each(|r| answer[r / 64] ^= 1 << (r % 64));
        }
        Rows::new(count, inputs, answer)
    };
    let splits = Splits {
        train: split(config.train, Stream::Train)?,
        validation: split(config.validation, Stream::Validation)?,
        test: split(config.test, Stream::Test)?,
    };
    let clean = teacher.as_ref().map_or(0.5, Teacher::prevalence);
    Ok(Fixture { splits, teacher, prevalence: clean * (1.0 - flips) + (1.0 - clean) * flips })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ones(column: &[u64]) -> usize {
        column.iter().map(|w| w.count_ones() as usize).sum()
    }

    fn share(rows: &Rows) -> f64 {
        ones(rows.answer()) as f64 / rows.count() as f64
    }

    #[test]
    fn rows_are_packed_lowest_bit_first() {
        let rows = Rows::new(66, vec![vec![1 << 63, 0b10], vec![0b101, 0]], vec![0, 0b11]).unwrap();
        let mut row = vec![true; 5];
        for (r, want) in [(0, [false, true]), (1, [false, false]), (2, [false, true]), (63, [true, false]), (65, [true, false])] {
            rows.read(r, &mut row);
            assert_eq!(row, want);
        }
        assert_eq!([bit(rows.answer(), 63), bit(rows.answer(), 64)], [false, true]);
        assert_eq!([used(66, 0), used(66, 1), used(66, 2), used(64, 0)], [u64::MAX, 0b11, 0, u64::MAX]);
        let odd = Config { train: 100, ..Config::new(Task::Parity, 8, 0) };
        assert_eq!(generate(&odd).unwrap().splits.train.answer()[1] >> 36, 0);
    }

    #[test]
    fn answers_follow_the_rule_of_the_task() {
        for width in [4, 8, 16, 32] {
            for task in Task::ALL {
                let made = generate(&Config::new(task, width, 3)).unwrap();
                let teacher = made.teacher.as_ref();
                let order: Vec<usize> = teacher.map_or(vec![], |t| t.wiring.nodes[..width / 2].concat());
                assert_eq!(order == (0..width).collect::<Vec<_>>(), !matches!(task, Task::Shuffled | Task::Random));
                let rows = &made.splits.train;
                let (mut row, mut same) = (vec![], vec![0; width]);
                let mut agree = 0;
                for r in 0..rows.count() {
                    rows.read(r, &mut row);
                    let answer = bit(rows.answer(), r);
                    // The same rule, one layer at a time.
                    let mut layer: Vec<bool> = order.iter().map(|&i| row[i]).collect();
                    let mut or = true;
                    while layer.len() > 1 {
                        layer = layer.chunks(2).map(|p| if or { p[0] || p[1] } else { p[0] && p[1] }).collect();
                        or = !or;
                    }
                    match task {
                        Task::Aligned | Task::Shuffled => assert_eq!(answer, layer[0]),
                        Task::Noisy => agree += usize::from(answer == layer[0]),
                        Task::Parity => assert_eq!(answer, row.iter().filter(|on| **on).count() % 2 == 1),
                        Task::Single => (0..width).for_each(|i| same[i] += usize::from(row[i] == answer)),
                        Task::Random => {}
                    }
                }
                match task {
                    Task::Noisy => assert!((agree as f64 / 4096.0 - 0.9).abs() < 0.02),
                    Task::Single => assert_eq!(same.iter().filter(|n| **n == 4096).count(), 1),
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn yes_is_as_common_as_it_should_be() {
        // One layer after the other: 3/4 after OR, then 9/16 after AND, and so on.
        let or = |p: f64| 1.0 - (1.0 - p).powi(2);
        let and = |p: f64| p * p;
        let four = and(or(0.5));
        assert_eq!(four, 0.5625);
        for (width, want) in [(4, four), (8, or(four)), (16, and(or(four))), (32, or(and(or(four))))] {
            for (task, want) in [(Task::Aligned, want), (Task::Shuffled, want), (Task::Noisy, 0.1 + 0.8 * want), (Task::Parity, 0.5), (Task::Single, 0.5), (Task::Random, 0.5)] {
                let made = generate(&Config::new(task, width, 7)).unwrap();
                assert!((made.prevalence - want).abs() < 1e-12);
                // Five standard errors at most.
                for rows in [&made.splits.train, &made.splits.validation, &made.splits.test] {
                    assert!((share(rows) - want).abs() < 2.5 / (rows.count() as f64).sqrt(), "{task:?} {width}");
                }
            }
        }
    }

    #[test]
    fn streams_do_not_touch_each_other() {
        let config = Config::new(Task::Shuffled, 16, 5);
        let (one, two) = (generate(&config).unwrap(), generate(&Config { train: 640, validation: 64, ..config.clone() }).unwrap());
        assert_eq!(one.splits.test.inputs(), two.splits.test.inputs());
        assert_eq!(one.splits.test.answer(), two.splits.test.answer());
        assert_eq!(one.teacher.unwrap().wiring, two.teacher.unwrap().wiring);
        assert_ne!(one.splits.train.inputs(), generate(&Config { seed: 6, ..config }).unwrap().splits.train.inputs());
        // Any two streams of any two seeds agree on about half of the bits.
        let streams = [Stream::Train, Stream::Validation, Stream::Test, Stream::Teacher, Stream::Search];
        let drawn: Vec<Column> = (0..20).flat_map(|seed| streams.map(|s| random(seed, s).random_iter().take(256).collect())).collect();
        for (i, a) in drawn.iter().enumerate() {
            for b in &drawn[..i] {
                let differ: u32 = a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum();
                assert!((f64::from(differ) / 16384.0 - 0.5).abs() < 0.03);
            }
        }
    }

    #[test]
    fn settings_survive_being_written_down() {
        let config = Config::new(Task::Noisy, 32, 19);
        let text = serde_json::to_string(&config).unwrap();
        let read: Config = serde_json::from_str(&text).unwrap();
        assert_eq!(serde_json::to_string(&read).unwrap(), text);
        assert!(generate(&Config { width: 6, ..config }).is_err());
    }
}
