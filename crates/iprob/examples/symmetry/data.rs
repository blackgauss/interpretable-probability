//! Rows for the prediction experiments. In `main.rs` this module is called `samples`, because
//! `data` is the file of `learn_a_program`.
//!
//! Each task is a rule for the answer. In the tasks with a tree the inputs meet in a shuffled
//! order, and [`Made::wiring`] is that tree.
//!
//! | task | answer | tree | does the pair profile suit it? |
//! |---|---|---|---|
//! | `shuffled` | OR and AND in turn, one gate for each layer | balanced | yes, by construction |
//! | `noisy` | the same, with 10% of the answers flipped | balanced | yes, by construction |
//! | `biased` | the same, but each input has its own chance of being on | balanced | not exactly |
//! | `mixed` | each gate drawn from the 8 that single out one of four cases | balanced | no: its gates are not symmetric |
//! | `xor_first` | like `shuffled`, but XOR in the first layer | balanced | only for the first layer |
//! | `masked` | like `shuffled`, but XOR in the first two layers | balanced | no: all profiles agree |
//! | `chain` | OR and AND in turn, one more input at each step | a chain | no: it is not balanced |
//! | `threshold` | at least half of the inputs are on | none | there is nothing to find |
//! | `parity` | an odd number of inputs is on | any would do | no: all profiles agree |
//! | `single` | one input | any would do | there is nothing to find |
//! | `random` | a coin toss | none | there is nothing to find |
//!
//! "By construction" is a warning. With fair inputs and one symmetric gate for each layer, the two
//! sides of a node can change places without changing the answer, so their profiles are equal
//! apart from chance. With OR and AND, those of other pairs differ. That is just what the proposal
//! in `learners.rs` looks for. Success on `shuffled` and `noisy` says that it finds what was
//! planted, and no more.
//!
//! In `xor_first` and `masked` the tree has the shape that the proposal takes for granted, and it
//! still cannot see all of it. In `xor_first` two inputs that are on only tell something if they
//! meet. That gives the pairs away, but all pairs then look alike, and nothing says which of them
//! meet. In `masked` the exact profiles are all equal: with any two inputs on, each group of four
//! is as likely odd as even. From rows, the groups of four of 8 inputs still come out in about 5%
//! of the seeds and not in 1 of 35, however many rows there are. The errors of the pairs are more
//! alike within a group of four, which a separate check confirmed. That is too little to use.
//!
//! Within a group of four of `masked` any pairs do equally well, so only the groups of four and
//! more count as a tree there. With 4 inputs `masked` is `parity`. In `mixed` too another tree can
//! sometimes give the same answers, so look at the gates as well as at the tree.
//!
//! # Random numbers
//!
//! `shuffled`, `noisy`, `parity`, `single` and `random` come from `learn_a_program::data::generate`,
//! which has not been changed. Its streams for the teacher (here the wiring), the training, the
//! validation and the test rows are used for the other tasks too. The chances of the inputs of
//! `biased` and the gates of `mixed` have one each. A stream depends on the seed alone. So the
//! tasks, widths and sizes of one seed share random numbers and are not separate evidence, but
//! seeds are.

use crate::data::{generate, random, used, Column, Config, Rows, Splits, Stream, Task, Teacher, Wiring};
use crate::program::{Gate, Program, AND, OR, XOR};
use crate::record::{refuse, Code, Outcome};
use rand::seq::IndexedRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

pub const TASKS: [&str; 11] =
    ["shuffled", "noisy", "biased", "mixed", "xor_first", "masked", "chain", "threshold", "parity", "single", "random"];

/// The share of the answers that is flipped in `noisy`.
pub const FLIPS: f64 = 0.1;

/// The chances of the inputs of `biased` are drawn evenly from here.
const CHANCES: std::ops::Range<f64> = 0.25..0.75;

/// Streams after those of `learn_a_program`, which are 0 to 4.
const CHANCE_STREAM: u64 = 5;
const GATE_STREAM: u64 = 6;

pub fn stream(seed: u64, stream: u64) -> ChaCha8Rng {
    let mut g = ChaCha8Rng::seed_from_u64(seed);
    g.set_stream(stream);
    g
}

/// The gates where one of the four cases has another output than the rest: AND and OR with any
/// side negated.
const ONE_CASE: [Gate; 8] = [0b0001, 0b0010, 0b0100, 0b1000, 0b0111, 0b1011, 0b1101, 0b1110];

/// All that decides the rows of a case.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub task: String,
    pub inputs: usize,
    pub seed: u64,
    pub train: usize,
    pub validation: usize,
    pub test: usize,
}

/// The rows, and what only the evaluator may see.
pub struct Made {
    pub splits: Splits,
    /// The true tree, if the task has one. It is only for the reference and for scoring what was
    /// recovered.
    pub wiring: Option<Wiring>,
}

impl Settings {
    fn check(&self) -> Outcome<()> {
        if !TASKS.contains(&self.task.as_str()) {
            return refuse(Code::Malformed, format!("there is no task `{}`", self.task));
        }
        if !self.inputs.is_power_of_two() || !(4..=32).contains(&self.inputs) {
            return refuse(Code::Malformed, format!("no task has {} inputs", self.inputs));
        }
        if [self.train, self.validation, self.test].iter().any(|n| !(1..=1 << 20).contains(n)) {
            return refuse(Code::Malformed, "each split needs a row, and at most 2^20 of them");
        }
        Ok(())
    }

    /// The settings of the old generator, if it knows the task.
    fn before(&self) -> Option<Config> {
        let task = match self.task.as_str() {
            "shuffled" | "noisy" => Task::Shuffled,
            "parity" => Task::Parity,
            "single" => Task::Single,
            "random" => Task::Random,
            _ => return None,
        };
        let flips = if self.task == "noisy" { FLIPS } else { 0.0 };
        let Settings { inputs: width, seed, train, validation, test, .. } = *self;
        Some(Config { train, validation, test, flips, ..Config::new(task, width, seed) })
    }

    /// The chance of being on, for each input.
    pub fn chances(&self) -> Vec<f64> {
        let mut g = stream(self.seed, CHANCE_STREAM);
        (0..self.inputs).map(|_| if self.task == "biased" { g.random_range(CHANCES) } else { 0.5 }).collect()
    }
}

/// The tree and the gates of a task, if it has them. `parity` gets a tree too, though any other
/// would do as well. Only for the evaluator: `learners::fit` has no way to ask for this.
pub fn rule(settings: &Settings) -> Outcome<Option<Teacher>> {
    settings.check()?;
    if ["threshold", "single", "random"].contains(&settings.task.as_str()) {
        return Ok(None);
    }
    // Without rows, the old generator only makes its teacher. A shuffled one if it is not parity.
    let task = if settings.task == "parity" { Task::Parity } else { Task::Shuffled };
    let empty = Config { train: 0, validation: 0, test: 0, ..Config::new(task, settings.inputs, settings.seed) };
    let Some(mut teacher) = generate(&empty)?.teacher else { return Ok(None) };
    let n = settings.inputs;
    match settings.task.as_str() {
        "xor_first" => teacher.gates[..n / 2].fill(XOR),
        "masked" => teacher.gates[..n / 2 + n / 4].fill(XOR),
        "chain" => {
            let order = teacher.wiring.nodes[..n / 2].concat();
            teacher.wiring.nodes = (1..n).map(|k| [if k == 1 { order[0] } else { n + k - 2 }, order[k]]).collect();
            teacher.gates = [OR, AND].into_iter().cycle().take(n - 1).collect();
        }
        "mixed" => {
            let mut g = stream(settings.seed, GATE_STREAM);
            teacher.gates = (1..n).map(|_| *ONE_CASE.choose(&mut g).expect("there are 8")).collect();
        }
        _ => {}
    }
    Ok(Some(teacher))
}

/// The value of the root of a tree for each row.
pub fn answers(rule: &Teacher, rows: &Rows) -> Outcome<Column> {
    let program = Program::new(rule.wiring.clone(), rule.gates.clone(), [0.0, 1.0])?;
    Ok(program.columns(rows)?.pop().expect("a program has a node"))
}

pub fn make(settings: &Settings) -> Outcome<Made> {
    settings.check()?;
    let rule = rule(settings)?;
    let any = settings.task == "parity" || settings.task == "masked" && settings.inputs == 4;
    let wiring = rule.as_ref().filter(|_| !any).map(|rule| rule.wiring.clone());
    if let Some(config) = settings.before() {
        return Ok(Made { splits: generate(&config)?.splits, wiring });
    }
    let chances = settings.chances();
    let split = |count: usize, stream| -> Outcome<Rows> {
        let mut g = random(settings.seed, stream);
        let mut column = |chance: f64| -> Column {
            if settings.task != "biased" {
                return (0..count.div_ceil(64)).map(|w| g.random::<u64>() & used(count, w)).collect();
            }
            let mut column = vec![0; count.div_ceil(64)];
            (0..count).filter(|_| g.random_bool(chance)).for_each(|r| column[r / 64] |= 1 << (r % 64));
            column
        };
        let inputs: Vec<Column> = chances.iter().map(|&chance| column(chance)).collect();
        let rows = Rows::new(count, inputs, vec![0; count.div_ceil(64)])?;
        let answer = match &rule {
            Some(rule) => answers(rule, &rows)?,
            None => at_least_half(&rows),
        };
        Ok(Rows::new(count, rows.inputs().to_vec(), answer)?)
    };
    let splits = Splits {
        train: split(settings.train, Stream::Train)?,
        validation: split(settings.validation, Stream::Validation)?,
        test: split(settings.test, Stream::Test)?,
    };
    Ok(Made { splits, wiring })
}

fn at_least_half(rows: &Rows) -> Column {
    let (mut row, mut answer) = (vec![], vec![0; rows.count().div_ceil(64)]);
    for r in 0..rows.count() {
        rows.read(r, &mut row);
        answer[r / 64] |= u64::from(2 * row.iter().filter(|on| **on).count() >= row.len()) << (r % 64);
    }
    answer
}

/// Every row there is, once, with the last input changing fastest. Refuses more than 16 inputs.
pub fn every_row(inputs: usize, answer: impl Fn(&[bool]) -> bool) -> Outcome<Rows> {
    if inputs > 16 {
        return refuse(Code::TooLarge, format!("a table of all rows of {inputs} inputs"));
    }
    let count = 1usize << inputs;
    let mut columns = vec![vec![0; count.div_ceil(64)]; inputs + 1];
    for r in 0..count {
        let mut row: Vec<bool> = (0..inputs).map(|i| r >> (inputs - 1 - i) & 1 == 1).collect();
        row.push(answer(&row));
        row.iter().zip(&mut columns).for_each(|(&on, column)| column[r / 64] |= u64::from(on) << (r % 64));
    }
    let last = columns.pop().expect("the answer");
    Ok(Rows::new(count, columns, last)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::bit;

    fn settings(task: &str, inputs: usize, seed: u64) -> Settings {
        Settings { task: task.into(), inputs, seed, train: 1000, validation: 300, test: 500 }
    }

    /// The answer worked out on the row itself, from the order in which the inputs meet.
    fn directly(task: &str, order: &[usize], row: &[bool]) -> Option<bool> {
        let on = row.iter().filter(|on| **on).count();
        let mut layer: Vec<bool> = order.iter().map(|&i| row[i]).collect();
        match task {
            "threshold" => return Some(on >= row.len() - on),
            "parity" => return Some(on % 2 == 1),
            "chain" => {
                let step = |sum: bool, (k, &x): (usize, &bool)| if k % 2 == 1 { sum | x } else { sum & x };
                return Some(layer.iter().enumerate().skip(1).fold(layer[0], step));
            }
            "masked" if order.is_empty() => return Some(on % 2 == 1),
            "shuffled" | "biased" | "xor_first" | "masked" => {}
            _ => return None,
        }
        let mut or = true;
        for _ in 0..["xor_first", "masked"].iter().position(|t| *t == task).map_or(0, |k| k + 1) {
            layer = layer.chunks(2).map(|p| p[0] != p[1]).collect();
            or = !or;
        }
        while layer.len() > 1 {
            layer = layer.chunks(2).map(|p| if or { p[0] | p[1] } else { p[0] & p[1] }).collect();
            or = !or;
        }
        Some(layer[0])
    }

    #[test]
    fn answers_follow_the_rule_of_the_task() {
        for (task, inputs) in TASKS.iter().flat_map(|task| [4, 8].map(|n| (*task, n))) {
            let made = make(&settings(task, inputs, 900)).unwrap();
            let mut order: Vec<usize> = made.wiring.iter().flat_map(|w| w.nodes.concat()).filter(|&i| i < inputs).collect();
            let none = ["threshold", "parity", "single", "random"].contains(&task) || (task, inputs) == ("masked", 4);
            assert_eq!(order.is_empty(), none, "{task}");
            let mut row = vec![];
            for rows in [&made.splits.train, &made.splits.validation, &made.splits.test] {
                for r in 0..rows.count() {
                    rows.read(r, &mut row);
                    let answer = bit(rows.answer(), r);
                    assert_eq!(directly(task, &order, &row).unwrap_or(answer), answer, "{task} {inputs}");
                }
            }
            order.sort();
            assert!(order.is_empty() || order == (0..inputs).collect::<Vec<_>>());
        }
    }

    #[test]
    fn noise_and_chances_are_as_said() {
        let large = |task| Settings { train: 65536, ..settings(task, 8, 901) };
        let noisy = make(&large("noisy")).unwrap().splits.train;
        let clean = answers(&rule(&large("noisy")).unwrap().unwrap(), &noisy).unwrap();
        let flipped: u32 = clean.iter().zip(noisy.answer()).map(|(a, b)| (a ^ b).count_ones()).sum();
        assert!((f64::from(flipped) / 65536.0 - FLIPS).abs() < 0.006);
        let settings = large("biased");
        let chances = settings.chances();
        assert!(chances.iter().all(|p| CHANCES.contains(p)) && chances.windows(2).all(|p| p[0] != p[1]));
        for (column, chance) in make(&settings).unwrap().splits.train.inputs().iter().zip(chances) {
            let on: u32 = column.iter().map(|w| w.count_ones()).sum();
            assert!((f64::from(on) / 65536.0 - chance).abs() < 0.01);
        }
    }

    #[test]
    fn splits_and_wiring_do_not_touch_each_other() {
        for task in TASKS {
            let one = settings(task, 8, 902);
            let (a, b) = (make(&one).unwrap(), make(&Settings { test: 77, ..one.clone() }).unwrap());
            let c = make(&Settings { train: 128, ..one.clone() }).unwrap();
            let same = |a: &Rows, b: &Rows| a.inputs() == b.inputs() && a.answer() == b.answer();
            assert!(same(&a.splits.train, &b.splits.train) && same(&a.splits.validation, &b.splits.validation), "{task}");
            assert!(same(&a.splits.test, &c.splits.test) && same(&a.splits.validation, &c.splits.validation), "{task}");
            assert!(a.wiring == b.wiring && a.wiring == c.wiring);
            assert!(!same(&a.splits.train, &make(&Settings { seed: 903, ..one }).unwrap().splits.train));
        }
        assert!(make(&settings("other", 8, 0)).is_err() && make(&settings("mixed", 6, 0)).is_err());
        assert!(make(&Settings { test: 0, ..settings("mixed", 8, 0) }).is_err());
    }

    #[test]
    fn every_row_is_in_the_order_of_a_truth_table() {
        let rows = every_row(4, |row| row[0]).unwrap();
        assert_eq!((rows.inputs()[3][0], rows.inputs()[0][0], rows.answer()[0]), (0xaaaa, 0xff00, 0xff00));
        assert!(every_row(17, |_| true).is_err());
    }
}
