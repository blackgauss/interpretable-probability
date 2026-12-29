//! Linear equations, and linear programs in exact fractions, small enough to write out in full.

use crate::{rat_int, rat_zero, Rational};

/// Some `x` with `a x = b`, if there is one, and how many of the rows of `a` are
/// independent. Unknowns that are not settled are 0.
pub(crate) fn solve(a: &[Vec<Rational>], b: &[Vec<Rational>], wide: usize) -> Option<(Vec<Vec<Rational>>, usize)> {
    let n = a.first().map_or(0, Vec::len);
    let mut rows: Vec<Vec<Rational>> = a.iter().zip(b).map(|(a, b)| [a.as_slice(), b].concat()).collect();
    let mut leads = vec![];
    for c in 0..n {
        let top = leads.len();
        let Some(p) = (top..rows.len()).find(|&i| rows[i][c] != rat_zero()) else { continue };
        rows.swap(top, p);
        let lead = rows[top][c].clone();
        rows[top].iter_mut().for_each(|x| *x /= &lead);
        let line = rows[top].clone();
        for row in rows.iter_mut().enumerate().filter(|(i, _)| *i != top).map(|(_, r)| r) {
            let by = row[c].clone();
            if by != rat_zero() {
                let changed = row.iter_mut().zip(&line).filter(|(_, l)| **l != rat_zero());
                changed.for_each(|(x, l)| *x -= &by * l);
            }
        }
        leads.push(c);
    }
    if rows[leads.len()..].iter().any(|r| r[n..].iter().any(|x| *x != rat_zero())) {
        return None;
    }
    let mut x = vec![vec![rat_zero(); wide]; n];
    leads.iter().zip(&rows).for_each(|(&c, row)| x[c] = row[n..].to_vec());
    Some((x, leads.len()))
}

/// Solve `a x = b` in decimals for a symmetric `a`, of which the lower half is given, and
/// is written over. Nothing if `a` is not positive definite: what is new in each unknown must
/// be more than the share `least` of its own entry.
pub(crate) fn solve_decimals(a: &mut [f64], b: &[f64], least: f64) -> Option<Vec<f64>> {
    let m = b.len();
    for i in 0..m {
        let own = a[i * m + i];
        for j in 0..=i {
            let (above, line) = a.split_at_mut(i * m);
            let of = if j < i { &above[j * m..j * m + j] } else { &[] };
            let known: f64 = match j < i {
                true => line[..j].iter().zip(of).map(|(x, y)| x * y).sum(),
                false => line[..j].iter().map(|x| x * x).sum(),
            };
            let left = line[j] - known;
            if j < i {
                line[j] = left / above[j * m + j];
            } else if left > least * own {
                line[j] = left.sqrt();
            } else {
                return None;
            }
        }
    }
    let mut x = b.to_vec();
    for i in 0..m {
        let known: f64 = (0..i).map(|j| a[i * m + j] * x[j]).sum();
        x[i] = (x[i] - known) / a[i * m + i];
    }
    for i in (0..m).rev() {
        let known: f64 = (i + 1..m).map(|j| a[j * m + i] * x[j]).sum();
        x[i] = (x[i] - known) / a[i * m + i];
    }
    Some(x)
}

/// The answer to "make `c x` as small as possible, with `a x = b` and `x >= 0`".
/// Either way it comes with a proof.
#[derive(Debug)]
pub(crate) enum Solution {
    /// The best `x`. The multipliers `m` prove it: `m a <= c` and `m b = c x`.
    Best { x: Vec<Rational>, multipliers: Vec<Rational> },
    /// There is no such `x`, because `m a <= 0` while `m b > 0`.
    Impossible { multipliers: Vec<Rational> },
}

struct Tableau {
    rows: Vec<Vec<Rational>>,
    /// The unknown that each row determines.
    basis: Vec<usize>,
    /// What each unknown would still add to the cost, then minus the cost.
    cost: Vec<Rational>,
}

impl Tableau {
    fn pivot(&mut self, leave: usize, enter: usize) {
        let pivot = self.rows[leave][enter].clone();
        self.rows[leave].iter_mut().for_each(|v| *v /= &pivot);
        let row = self.rows[leave].clone();
        let others = self.rows.iter_mut().enumerate().filter(|(i, _)| *i != leave).map(|(_, r)| r);
        for other in others.chain(std::iter::once(&mut self.cost)) {
            let factor = other[enter].clone();
            if factor != rat_zero() {
                let changed = other.iter_mut().zip(&row).filter(|(_, r)| **r != rat_zero());
                changed.for_each(|(v, r)| *v -= &factor * r);
            }
        }
        self.basis[leave] = enter;
    }

    /// Lower the cost using the first `n` unknowns. Taking the first candidate
    /// each time (Bland's rule) means it always ends.
    fn descend(&mut self, n: usize) {
        while let Some(enter) = (0..n).find(|&j| self.cost[j] < rat_zero()) {
            let last = self.cost.len() - 1;
            let ratio = |i: usize| &self.rows[i][last] / &self.rows[i][enter];
            let leave = (0..self.rows.len())
                .filter(|&i| self.rows[i][enter] > rat_zero())
                .min_by(|&i, &k| ratio(i).cmp(&ratio(k)).then(self.basis[i].cmp(&self.basis[k])))
                .expect("the cost has a lower limit");
            self.pivot(leave, enter);
        }
    }
}

/// Solve the program. Needs `b >= 0`, and a cost that cannot fall for ever, as
/// when the unknowns are probabilities.
pub(crate) fn minimise(a: Vec<Vec<Rational>>, b: &[Rational], c: &[Rational]) -> Solution {
    let (m, n) = (a.len(), c.len());
    // One extra unknown per equation takes up what is missing. First make their
    // total 0, then minimise the real cost without them. Their columns also
    // record the multipliers.
    let mut rows = a;
    for (i, (row, b)) in rows.iter_mut().zip(b).enumerate() {
        row.extend((0..m).map(|k| rat_int((k == i) as i64)));
        row.push(b.clone());
    }
    let extra = |j: usize| rat_int((n..n + m).contains(&j) as i64);
    let cost = (0..=n + m).map(|j| extra(j) - rows.iter().map(|r| &r[j]).sum::<Rational>()).collect();
    let mut t = Tableau { rows, basis: (n..n + m).collect(), cost };
    t.descend(n);
    if t.cost[n + m] < rat_zero() {
        return Solution::Impossible { multipliers: (n..n + m).map(|j| rat_int(1) - &t.cost[j]).collect() };
    }
    // An extra unknown can still stand in a row, at 0. Swap it for a real one, or
    // drop the row, which then says nothing the others do not.
    for i in (0..m).rev().filter(|&i| t.basis[i] >= n).collect::<Vec<_>>() {
        match (0..n).find(|&j| t.rows[i][j] != rat_zero()) {
            Some(j) => t.pivot(i, j),
            None => {
                t.rows.remove(i);
                t.basis.remove(i);
            }
        }
    }
    t.cost = c.iter().cloned().chain((0..=m).map(|_| rat_zero())).collect();
    for i in 0..t.rows.len() {
        let factor = t.cost[t.basis[i]].clone();
        t.cost.iter_mut().zip(&t.rows[i]).for_each(|(v, r)| *v -= &factor * r);
    }
    t.descend(n);
    let mut x = vec![rat_zero(); n];
    for (row, &j) in t.rows.iter().zip(&t.basis) {
        x[j] = row[n + m].clone();
    }
    Solution::Best { x, multipliers: (n..n + m).map(|j| -&t.cost[j]).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::rng;
    use rand::Rng;

    /// Both answers carry a proof, so checking the proof checks the answer.
    #[test]
    fn every_answer_is_proved() {
        let g = &mut rng(8);
        let (mut best, mut impossible) = (0, 0);
        for round in 0..400 {
            let (m, n) = (g.random_range(1..5), g.random_range(1..7));
            let mut a: Vec<Vec<Rational>> =
                (0..m).map(|_| (0..n).map(|_| rat_int(g.random_range(-3..4))).collect()).collect();
            let mut b: Vec<Rational> = (0..m).map(|_| rat_int(g.random_range(0..4))).collect();
            if round % 3 == 0 {
                a.push(a[0].clone()); // the same equation twice
                b.push(b[0].clone());
            }
            // the unknowns add to 1, so the cost has a limit
            a.push(vec![rat_int(1); n]);
            b.push(rat_int(1));
            let c: Vec<Rational> = (0..n).map(|_| rat_int(g.random_range(-4..5))).collect();
            let dot = |u: &[Rational], v: &[Rational]| u.iter().zip(v).map(|(u, v)| u * v).sum::<Rational>();
            let column = |j: usize| a.iter().map(|row| row[j].clone()).collect::<Vec<_>>();
            match minimise(a.clone(), &b, &c) {
                Solution::Best { x, multipliers } => {
                    assert!(x.iter().all(|v| *v >= rat_zero()));
                    assert!(a.iter().zip(&b).all(|(row, b)| dot(row, &x) == *b));
                    assert!((0..n).all(|j| dot(&multipliers, &column(j)) <= c[j]));
                    assert_eq!(dot(&multipliers, &b), dot(&c, &x));
                    best += 1;
                }
                Solution::Impossible { multipliers } => {
                    assert!((0..n).all(|j| dot(&multipliers, &column(j)) <= rat_zero()));
                    assert!(dot(&multipliers, &b) > rat_zero());
                    impossible += 1;
                }
            }
        }
        assert!(best > 40 && impossible > 40, "{best} solved, {impossible} impossible");
    }
}
