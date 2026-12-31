//! Immutable binary fold. A change of weights, transform, sources or rows
//! constructs a fresh cache. Frequencies do not introduce new sources.
use super::{Mat, Rows};
use iprob::{Counts, Space};
use std::collections::{BTreeMap, BTreeSet};
type R<T> = Result<T, String>;
#[derive(Clone, Debug)]
pub struct Witness {
    pub cells: Vec<u64>,
    pub mass: u64,
    pub sources: usize,
    /// Mean product of signs 2x-1.
    pub sign: f64,
    /// Cluster sandwich SE assuming independent sources.
    pub se: Option<f64>,
}
impl Witness {
    pub fn counts(&self) -> iprob::Result<Counts> {
        Counts::drawn(&Space::numbered("pattern", self.cells.len())?, &self.cells)
    }
}
pub struct Evidence {
    pub(crate) rows: Rows,
    pub(crate) ids: Vec<usize>,
    pub(crate) weights: Vec<u64>,
    cache: BTreeMap<Vec<usize>, Witness>,
    limit: usize,
    hits: usize,
}
impl Evidence {
    pub fn new(rows: Rows, ids: Vec<usize>, weights: Vec<u64>, limit: usize) -> R<Self> {
        let d = rows.first().ok_or("empty data")?.len();
        if !(2..=1024).contains(&d)
            || rows.len() > 100000
            || rows.len() * d > 16_777_216
            || rows.len() != ids.len()
            || ids.len() != weights.len()
            || limit > 65536
            || rows
                .iter()
                .any(|r| r.len() != d || r.iter().any(|&x| x > 1))
            || weights.contains(&0)
            || weights.iter().map(|&w| w as u128).sum::<u128>() > 1 << 53
        {
            return Err("invalid binary fold, multiplicities or size budget".into());
        }
        Ok(Self {
            rows,
            ids,
            weights,
            cache: BTreeMap::new(),
            limit,
            hits: 0,
        })
    }
    pub fn from_view(
        view: &iprob_data::View<'_>,
        fields: &[&str],
        source: &str,
        weight: Option<&str>,
    ) -> R<Self> {
        if fields.len() > 1024
            || view.ids().len() > 100000
            || view.ids().len() * fields.len() > 16_777_216
            || fields.contains(&source)
            || weight.is_some_and(|s| s == source || fields.contains(&s))
            || fields.iter().collect::<BTreeSet<_>>().len() != fields.len()
        {
            return Err("invalid fields or size budget".into());
        }
        let mut rows = vec![vec![]; view.ids().len()];
        for &name in fields {
            for (row, x) in rows.iter_mut().zip(view.observable(name)?) {
                row.push(x.parse().map_err(|_| "expected binary field")?);
            }
        }
        let ids = view
            .observable(source)?
            .into_iter()
            .map(|s| s.parse().map_err(|_| "expected integer source"))
            .collect::<Result<_, _>>()?;
        let weights = view
            .weights(weight)?
            .into_iter()
            .map(|q| {
                q.to_string()
                    .parse()
                    .map_err(|_| "expected positive integer frequency")
            })
            .collect::<Result<_, _>>()?;
        Self::new(rows, ids, weights, 256)
    }
    pub fn rows(&self) -> &Rows {
        &self.rows
    }
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }
    pub fn weights(&self) -> &[u64] {
        &self.weights
    }
    pub fn disjoint(&self, other: &Self) -> R<()> {
        let ids: BTreeSet<_> = self.ids.iter().collect();
        if self.rows[0].len() != other.rows[0].len() || other.ids.iter().any(|s| ids.contains(s)) {
            return Err("incompatible width or overlapping sources".into());
        }
        Ok(())
    }
    pub fn cache_stats(&self) -> (usize, usize) {
        (self.cache.len(), self.hits)
    }
    pub fn witness(&mut self, cols: &[usize]) -> R<Witness> {
        if cols.is_empty()
            || cols.len() > 4
            || cols.iter().any(|&i| i >= self.rows[0].len())
            || cols.iter().collect::<BTreeSet<_>>().len() != cols.len()
        {
            return Err("expected one to four distinct columns".into());
        }
        if let Some(w) = self.cache.get(cols) {
            self.hits += 1;
            return Ok(w.clone());
        }
        let mut cells = vec![0; 1 << cols.len()];
        let mut sums = BTreeMap::new();
        for ((row, &id), &w) in self.rows.iter().zip(&self.ids).zip(&self.weights) {
            let i = cols.iter().fold(0usize, |v, &j| v * 2 + row[j]);
            cells[i] += w;
            let (s, n) = sums.entry(id).or_insert((0i64, 0u64));
            *s += if (cols.len() - i.count_ones() as usize).is_multiple_of(2) {
                w as i64
            } else {
                -(w as i64)
            };
            *n += w;
        }
        let mass = cells.iter().sum::<u64>();
        let sign = sums.values().map(|a| a.0).sum::<i64>() as f64 / mass as f64;
        let n = sums.len() as f64;
        let se = (n > 1.).then(|| {
            (sums
                .values()
                .map(|&(s, w)| (s as f64 - sign * w as f64).powi(2))
                .sum::<f64>()
                * n
                / (n - 1.))
                .sqrt()
                / mass as f64
        });
        let w = Witness {
            cells,
            mass,
            sources: sums.len(),
            sign,
            se,
        };
        if self.cache.len() < self.limit {
            self.cache.insert(cols.to_vec(), w.clone());
        }
        Ok(w)
    }
    pub fn pairs(&self) -> (Mat, Mat) {
        pairs(&self.rows, &self.weights)
    }
}
pub(crate) fn pairs(x: &Rows, weights: &[u64]) -> (Mat, Mat) {
    let d = x[0].len();
    let total = weights.iter().sum::<u64>();
    let n = total as f64;
    let mut ones = vec![0u64; d];
    let mut bits = vec![vec![0u64; x.len().div_ceil(64)]; d];
    for (i, (row, &w)) in x.iter().zip(weights).enumerate() {
        for (j, &b) in row.iter().enumerate() {
            if b == 1 {
                ones[j] += w;
                bits[j][i / 64] |= 1u64 << (i % 64);
            }
        }
    }
    let unit = weights.iter().all(|&w| w == 1);
    let mut corr = vec![vec![0.; d]; d];
    let mut mi = corr.clone();
    for i in 0..d {
        for j in 0..i {
            let both: u64 = if unit {
                bits[i]
                    .iter()
                    .zip(&bits[j])
                    .map(|(x, y)| (x & y).count_ones() as u64)
                    .sum()
            } else {
                x.iter()
                    .zip(weights)
                    .filter(|(r, _)| r[i] & r[j] == 1)
                    .map(|(_, w)| *w)
                    .sum()
            };
            let t = [
                total - ones[i] - (ones[j] - both),
                ones[j] - both,
                ones[i] - both,
                both,
            ]
            .map(|v| v as f64);
            let a = t[2] + t[3];
            let b = t[1] + t[3];
            let r = (n * t[3] - a * b) / (a * b * (n - a) * (n - b)).sqrt().max(1.);
            let mut m = 0.;
            for (k, &v) in t.iter().enumerate() {
                if v > 0. {
                    m += v / n * (n * v / ((v + t[k ^ 1]) * (v + t[k ^ 2]))).ln();
                }
            }
            corr[i][j] = r;
            corr[j][i] = r;
            mi[i][j] = m;
            mi[j][i] = m;
        }
    }
    (corr, mi)
}
