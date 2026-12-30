//! A program: a tree of gates, with a chance of the answer for each value of the root.

use crate::data::{bit, random, used, Column, Rows, Stream, Wiring};
use crate::score::{stored, Predictor};
use iprob::{Arrow, Error, Rational, Result, Space};
use rand::seq::SliceRandom;
use rand::Rng;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// The table of a gate. Bit `2 * left + right` is the output, the lowest bit first, so the
/// table is less than 16.
pub type Gate = u8;
pub const AND: Gate = 0b1000;
pub const OR: Gate = 0b1110;
pub const XOR: Gate = 0b0110;
/// Passes on the left side and ignores the right one.
pub const LEFT: Gate = 0b1100;

/// The gate on 64 rows at once. This also sets bits that belong to no row, if the gate turns
/// two zeros into a one: mask the last word with `data::used`.
pub fn apply(gate: Gate, left: u64, right: u64) -> u64 {
    let when = |entry: u32, rows: u64| if gate >> entry & 1 == 1 { rows } else { 0 };
    when(0, !left & !right) | when(1, !left & right) | when(2, left & !right) | when(3, left & right)
}

/// Can only be made by [`Program::new`], so its parts always fit together.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Program {
    wiring: Wiring,
    /// One for each node, in the same order.
    gates: Vec<Gate>,
    /// The chance of yes if the root is 0, and if it is 1.
    rates: [f64; 2],
}

impl Program {
    /// Refuses a program without nodes, a node that uses itself, a later one or nothing that
    /// exists, a missing or extra gate, a table over 15, and a rate outside 0 to 1.
    pub fn new(wiring: Wiring, gates: Vec<Gate>, rates: [f64; 2]) -> Result<Self> {
        let bad = |what: String| Err(Error::Malformed(what));
        if wiring.nodes.is_empty() {
            return bad("a program needs a node".into());
        }
        if gates.len() != wiring.nodes.len() {
            return Err(Error::SizeMismatch { got: gates.len(), want: wiring.nodes.len() });
        }
        for (k, sides) in wiring.nodes.iter().enumerate() {
            // Subtract instead of adding, which could overflow.
            let known = |i: usize| i.checked_sub(wiring.inputs).is_none_or(|node| node < k);
            if let Some(i) = sides.iter().find(|&&i| !known(i)) {
                return bad(format!("node {k} uses {i}, which is not an input or an earlier node"));
            }
        }
        if let Some(gate) = gates.iter().find(|&&gate| gate > 15) {
            return bad(format!("a gate has 4 entries, so its table is at most 15, not {gate}"));
        }
        if let Some(rate) = rates.iter().find(|rate| !(0.0..=1.0).contains(*rate)) {
            return bad(format!("{rate} is not a chance"));
        }
        Ok(Self { wiring, gates, rates })
    }

    /// The value of the root for one row. Refuses a row of the wrong length.
    pub fn root(&self, row: &[bool]) -> Result<bool> {
        let mut values = Vec::with_capacity(self.gates.len());
        self.run(row, &mut values)?;
        Ok(values[values.len() - 1])
    }

    /// Write the value of every node for one row into `values`, which is cleared first, and
    /// return how many gates were visited. The inputs are read where they are, so `values` is
    /// all the room this takes.
    fn run(&self, row: &[bool], values: &mut Vec<bool>) -> Result<usize> {
        let inputs = self.wiring.inputs;
        if row.len() != inputs {
            return Err(Error::SizeMismatch { got: row.len(), want: inputs });
        }
        values.clear();
        let mut visits = 0;
        for (gate, sides) in self.gates.iter().zip(&self.wiring.nodes) {
            let [left, right] = sides.map(|i| if i < inputs { row[i] } else { values[i - inputs] });
            values.push(gate >> (2 * u8::from(left) + u8::from(right)) & 1 == 1);
            visits += 1;
        }
        Ok(visits)
    }

    /// The value of every node, in order, for all rows at once. Refuses rows of the wrong width.
    /// Bits that belong to no row are 0. The root is the last column.
    pub fn columns(&self, rows: &Rows) -> Result<Vec<Column>> {
        let inputs = self.wiring.inputs;
        if rows.width() != inputs {
            return Err(Error::SizeMismatch { got: rows.width(), want: inputs });
        }
        let mut done: Vec<Column> = Vec::with_capacity(self.gates.len());
        for (&gate, sides) in self.gates.iter().zip(&self.wiring.nodes) {
            let [left, right] = sides.map(|i| if i < inputs { &rows.inputs()[i] } else { &done[i - inputs] });
            let mut column: Column = left.iter().zip(right).map(|(&l, &r)| apply(gate, l, r)).collect();
            if let Some(last) = column.last_mut() {
                *last &= used(rows.count(), left.len() - 1);
            }
            done.push(column);
        }
        Ok(done)
    }
}

impl Predictor for Program {
    fn chance(&self, row: &[bool]) -> Result<f64> {
        Ok(self.rates[usize::from(self.root(row)?)])
    }

    fn chances(&self, rows: &Rows) -> Result<Vec<f64>> {
        let columns = self.columns(rows)?;
        let root = &columns[columns.len() - 1];
        Ok((0..rows.count()).map(|r| self.rates[usize::from(bit(root, r))]).collect())
    }

    fn bytes(&self) -> usize {
        stored(2 * self.gates.len(), self.gates.len(), 2)
    }
}

/// The rule that the search has to find: OR on the first layer, then AND and OR in turn.
fn or_and(width: usize) -> Result<Program> {
    let (mut gates, mut layer, mut gate) = (vec![], width, OR);
    while layer > 1 {
        gates.extend(vec![gate; layer / 2]);
        layer = layer.div_ceil(2);
        gate = if gate == OR { AND } else { OR };
    }
    Program::new(Wiring::balanced(&(0..width).collect::<Vec<_>>()), gates, [0.125, 0.75])
}

/// The same rule worked out on the row itself, without a program.
fn or_and_directly(row: &[bool]) -> bool {
    let (mut layer, mut or) = (row.to_vec(), true);
    while layer.len() > 1 {
        let meet = |pair: &[bool]| if or { pair.contains(&true) } else { !pair.contains(&false) };
        layer = layer.chunks(2).map(meet).collect();
        or = !or;
    }
    layer[0]
}

/// Every row there is, in the order of the points of a product of spaces: the last input
/// changes fastest. For small widths only.
fn every_row(width: usize) -> Result<Rows> {
    let count = 1usize << width;
    let column = |i: usize| {
        let mut column = vec![0; count.div_ceil(64)];
        (0..count).filter(|r| r >> (width - 1 - i) & 1 == 1).for_each(|r| column[r / 64] |= 1 << (r % 64));
        column
    };
    Rows::new(count, (0..width).map(column).collect(), vec![0; count.div_ceil(64)])
}

/// The program as dense tables, made without the evaluators: an arrow from all the inputs to
/// each node, and last one to the answer. Each gate is an arrow, and the two sides of a node
/// stand beside each other before it. An input used twice is copied by the wires at the start.
fn dense(program: &Program) -> Result<Vec<Arrow>> {
    let value = Space::numbered("value", 2)?;
    let pair = value.times(&value);
    let all = (0..program.wiring.inputs).fold(Space::unit(), |all, _| all.times(&value));
    // For each input and node, an arrow from the inputs it uses, and which ones those are.
    let mut parts = vec![];
    for i in 0..program.wiring.inputs {
        parts.push((Arrow::identity(&value)?, vec![i]));
    }
    for (gate, [left, right]) in program.gates.iter().zip(&program.wiring.nodes) {
        let gate = Arrow::function(&pair, &value, |x| usize::from(gate >> x & 1))?;
        let ((left, from), (right, and)) = (&parts[*left], &parts[*right]);
        parts.push((left.beside(right)?.then(&gate)?, [&from[..], and].concat()));
    }
    let nodes = parts[program.wiring.inputs..].iter();
    let mut out = nodes.map(|(arrow, from)| Arrow::wires(&all, from)?.then(arrow)).collect::<Result<Vec<_>>>()?;
    let row = |p: f64| {
        let p = Rational::from_float(p).expect("a chance is finite");
        vec![Rational::from_integer(1.into()) - &p, p]
    };
    out.push(out[out.len() - 1].then(&Arrow::new(&value, &value, &program.rates.map(row))?)?);
    Ok(out)
}

/// Every node and the answer, on every row there is: one row at a time, 64 rows at a time, and
/// from the dense tables.
fn agrees(program: &Program) -> Result<()> {
    let rows = every_row(program.wiring.inputs)?;
    let (tables, columns, chances) = (dense(program)?, program.columns(&rows)?, program.chances(&rows)?);
    let (answer, nodes) = tables.split_last().expect("a program has a node");
    let one = |yes: bool| Rational::from_integer(i64::from(yes).into());
    let (mut row, mut values) = (vec![], vec![]);
    for r in 0..rows.count() {
        rows.read(r, &mut row);
        program.run(&row, &mut values)?;
        let same = nodes.len() == values.len()
            && columns.len() == values.len()
            && (0..values.len()).all(|k| bit(&columns[k], r) == values[k] && nodes[k].at(r)[1] == one(values[k]))
            && program.root(&row)? == values[values.len() - 1]
            && program.chance(&row)? == chances[r]
            && Rational::from_float(chances[r]).as_ref() == Some(&answer.at(r)[1]);
        if !same {
            return Err(Error::Malformed(format!("the evaluators and the tables differ on {row:?} for {program:?}")));
        }
    }
    Ok(())
}

/// Compare the evaluators with a dense table and with direct evaluation, on small widths.
/// An error says which check failed.
pub fn check() -> Result<()> {
    (2..=8usize).into_par_iter().try_for_each(|width| {
        let rule = or_and(width)?;
        agrees(&rule)?;
        let (rows, mut row) = (every_row(width)?, vec![]);
        for r in 0..rows.count() {
            rows.read(r, &mut row);
            if rule.root(&row)? != or_and_directly(&row) {
                return Err(Error::Malformed(format!("the program and the rule differ on {row:?}")));
            }
        }
        let mut g = random(width as u64, Stream::Search);
        let rates = [0.375, 0.9375];
        let mut order: Vec<usize> = (0..width).collect();
        for gate in 0..16 {
            // The same gate everywhere, which includes both constants, then a mix.
            let wiring = Wiring::balanced(&order);
            agrees(&Program::new(wiring.clone(), vec![gate; width - 1], rates)?)?;
            order.shuffle(&mut g);
            agrees(&Program::new(wiring, (1..width).map(|_| g.random_range(0..16)).collect(), rates)?)?;
            // Sides drawn at random, so that inputs and nodes are used again. `uses` counts the
            // inputs below each one with repeats, and 8 of those keep the tables small.
            let (mut uses, mut nodes) = (vec![1; width], vec![]);
            while nodes.len() < width {
                let sides = [0; 2].map(|_| g.random_range(0..uses.len()));
                let below = uses[sides[0]] + uses[sides[1]];
                if below <= 8 {
                    uses.push(below);
                    nodes.push(sides);
                }
            }
            let gates = nodes.iter().map(|_| g.random_range(0..16)).collect();
            agrees(&Program::new(Wiring { inputs: width, nodes }, gates, rates)?)?;
        }
        Ok(())
    })
}

/// Time evaluation alone at large widths. One JSON object for each width.
///
/// The rows come in blocks that are dropped after use, so the memory does not grow with their
/// number. Making them is timed on its own. An error means that a bound was broken or that an
/// answer was wrong.
pub fn scale() -> Result<Vec<Value>> {
    const BLOCK: usize = 1024;
    const BLOCKS: usize = 64;
    let one = |width: usize| {
        let program = or_and(width)?;
        let mut g = random(0, Stream::Test);
        let [mut making, mut by_row, mut by_word] = [Duration::ZERO; 3];
        let (mut fewest, mut most, mut room, mut yes) = (usize::MAX, 0, 0, 0);
        let mut values = Vec::with_capacity(program.gates.len());
        for _ in 0..BLOCKS {
            let start = Instant::now();
            let inputs = (0..width).map(|_| (0..BLOCK / 64).map(|_| g.random()).collect()).collect();
            let block = Rows::new(BLOCK, inputs, vec![0; BLOCK / 64])?;
            let mut rows = vec![vec![]; BLOCK];
            rows.iter_mut().enumerate().for_each(|(r, row)| block.read(r, row));
            making += start.elapsed();

            let mut roots = Vec::with_capacity(BLOCK);
            let start = Instant::now();
            for row in &rows {
                let visits = program.run(row, &mut values)?;
                (fewest, most) = (fewest.min(visits), most.max(visits));
                roots.push(values[values.len() - 1]);
            }
            by_row += start.elapsed();
            // What was set aside, which is at least what was filled.
            room = room.max(values.capacity());

            let start = Instant::now();
            let columns = program.columns(&block)?;
            by_word += start.elapsed();
            for (r, row) in rows.iter().enumerate() {
                let want = or_and_directly(row);
                if roots[r] != want || bit(&columns[columns.len() - 1], r) != want {
                    return Err(Error::Malformed(format!("a wrong answer at width {width}")));
                }
                yes += usize::from(want);
            }
        }
        if (fewest, most) != (width - 1, width - 1) || room > 2 * width {
            let what = format!("width {width}: {fewest} to {most} visits and {room} entries for a row");
            return Err(Error::Malformed(what));
        }
        let rows = BLOCK * BLOCKS;
        let each = |time: Duration| time.as_secs_f64() * 1e9 / rows as f64;
        Ok(json!({
            "width": width,
            "seed": 0,
            "rows": rows,
            "rows_in_a_block": BLOCK,
            "share_yes": yes as f64 / rows as f64,
            "gate_visits_per_row": most,
            "peak_scratch_entries_per_row": room,
            "scratch_entry": "one bool, 1 byte",
            "stored_bytes": program.bytes(),
            "making_rows_seconds": making.as_secs_f64(),
            "row_by_row_seconds": by_row.as_secs_f64(),
            "row_by_row_ns_per_row": each(by_row),
            "64_rows_at_once_seconds": by_word.as_secs_f64(),
            "64_rows_at_once_ns_per_row": each(by_word),
            "64_rows_at_once_scratch_bits_per_row": program.gates.len(),
        }))
    };
    [32, 128, 512, 1024].into_iter().map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_programs_agree_with_dense_tables_and_the_rule() {
        check().unwrap();
    }

    #[test]
    fn the_rule_is_the_formula_written_out() {
        let (four, eight) = (or_and(4).unwrap(), or_and(8).unwrap());
        for x in 0..256 {
            let v: Vec<bool> = (0..8).map(|i| x >> i & 1 == 1).collect();
            let half = |v: &[bool]| (v[0] || v[1]) && (v[2] || v[3]);
            assert_eq!(four.root(&v[..4]).unwrap(), half(&v[..4]));
            assert_eq!(eight.root(&v).unwrap(), half(&v[..4]) || half(&v[4..]));
        }
    }

    #[test]
    fn constants_and_inputs_used_twice() {
        let on = |gate: Gate, sides: [usize; 2]| {
            let program = Program::new(Wiring { inputs: 2, nodes: vec![sides] }, vec![gate], [0.0, 1.0]).unwrap();
            [[false, false], [false, true], [true, false], [true, true]].map(|row| program.root(&row).unwrap())
        };
        assert_eq!(on(0, [0, 1]), [false; 4]);
        assert_eq!(on(15, [0, 1]), [true; 4]);
        assert_eq!(on(XOR, [1, 1]), [false; 4]);
        assert_eq!(on(AND, [1, 1]), [false, true, false, true]);
        assert_eq!(on(LEFT, [1, 0]), [false, true, false, true]);
    }

    #[test]
    fn many_rows_with_a_short_last_word() {
        let program = or_and(32).unwrap();
        let mut g = random(1, Stream::Test);
        for count in [0usize, 1, 63, 64, 65, 1000] {
            let mut column = || (0..count.div_ceil(64)).map(|w| g.random::<u64>() & used(count, w)).collect::<Column>();
            let rows = Rows::new(count, (0..32).map(|_| column()).collect(), column()).unwrap();
            // NAND everywhere sets the bits after the last row, unless they are masked.
            let nand = Program::new(program.wiring.clone(), vec![0b0111; 31], [0.0, 1.0]).unwrap();
            for column in nand.columns(&rows).unwrap() {
                assert!(column.last().is_none_or(|last| last & !used(count, column.len() - 1) == 0));
            }
            let (columns, chances) = (program.columns(&rows).unwrap(), program.chances(&rows).unwrap());
            assert_eq!(chances.len(), count);
            let mut row = vec![];
            for r in 0..count {
                rows.read(r, &mut row);
                let want = or_and_directly(&row);
                assert_eq!((program.root(&row).unwrap(), bit(&columns[30], r)), (want, want));
                assert_eq!(chances[r], program.rates[usize::from(want)]);
            }
        }
    }

    #[test]
    fn bad_programs_and_rows_are_refused() {
        let make = |inputs, nodes: &[[usize; 2]], gates: &[Gate], rates| {
            Program::new(Wiring { inputs, nodes: nodes.to_vec() }, gates.to_vec(), rates)
        };
        let half = [0.5; 2];
        assert!(make(2, &[[0, 1], [2, 0]], &[AND, OR], [0.0, 1.0]).is_ok());
        assert!(make(2, &[], &[], half).is_err());
        assert!(make(0, &[[0, 0]], &[AND], half).is_err());
        assert!(make(2, &[[0, 2]], &[AND], half).is_err(), "uses itself");
        assert!(make(2, &[[3, 0], [0, 1]], &[AND, AND], half).is_err(), "uses a later node");
        assert!(make(2, &[[0, usize::MAX]], &[AND], half).is_err());
        assert!(make(2, &[[0, 1]], &[], half).is_err());
        assert!(make(2, &[[0, 1]], &[AND, AND], half).is_err());
        assert!(make(2, &[[0, 1]], &[16], half).is_err());
        for rate in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(make(2, &[[0, 1]], &[AND], [0.5, rate]).is_err());
            assert!(make(2, &[[0, 1]], &[AND], [rate, 0.5]).is_err());
        }
        let program = or_and(4).unwrap();
        for width in [0, 3, 5] {
            let row = vec![true; width];
            assert!(program.root(&row).is_err() && program.chance(&row).is_err());
            let rows = Rows::new(1, vec![vec![1]; width], vec![0]).unwrap();
            assert!(program.columns(&rows).is_err() && program.chances(&rows).is_err());
        }
    }
}
