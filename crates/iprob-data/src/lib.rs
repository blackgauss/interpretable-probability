#![doc = include_str!("../README.md")]
use iprob::{rat_int as r, Rational as Q};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
type Result<T> = std::result::Result<T, String>;
pub fn number(s: &str) -> Result<Q> {
    let err = || format!("invalid numeric value {s:?}");
    let s = s.trim();
    if s.contains('/') {
        return s.parse().map_err(|_| err());
    }
    let (a, e) = s.split_once(['e', 'E']).unwrap_or((s, "0"));
    let exp = e.parse::<i32>().map_err(|_| err())?;
    let (b, f) = a.split_once('.').unwrap_or((a, ""));
    if exp.unsigned_abs() > 4096 || f.len() > 4096 || !f.bytes().all(|c| c.is_ascii_digit()) {
        return Err(err());
    }
    let n = format!("{b}{f}").parse::<Q>().map_err(|_| err())?;
    Ok(n * r(10).pow(exp - f.len() as i32))
}

#[derive(Debug, Clone)]
pub struct Dataset {
    names: Vec<String>,
    rows: Vec<Vec<String>>,
}
fn unique(names: &[String]) -> Result<()> {
    if names.is_empty()
        || names.iter().any(|k| k.is_empty())
        || names.iter().collect::<BTreeSet<_>>().len() != names.len()
    {
        Err("expected unique nonempty column names".into())
    } else {
        Ok(())
    }
}
impl Dataset {
    pub fn new(names: Vec<String>, rows: Vec<Vec<String>>) -> Result<Self> {
        unique(&names)?;
        if rows.iter().any(|row| row.len() != names.len()) {
            return Err("row width mismatch".into());
        }
        Ok(Self { names, rows })
    }
    pub fn from_csv(text: &str) -> Result<Self> {
        let mut reader = csv::Reader::from_reader(text.as_bytes());
        let names = reader
            .headers()
            .map_err(|e| e.to_string())?
            .iter()
            .map(str::to_owned)
            .collect();
        let rows = reader
            .records()
            .map(|record| {
                record
                    .map(|row| row.iter().map(str::to_owned).collect())
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<_>>()?;
        Self::new(names, rows)
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    pub fn row(&self, i: usize) -> &[String] {
        &self.rows[i]
    }
    pub fn column(&self, name: &str) -> Result<usize> {
        self.names
            .iter()
            .position(|k| k == name)
            .ok_or_else(|| format!("unknown column {name}"))
    }
    fn check(&self, ids: &[usize]) -> Result<()> {
        if ids.iter().any(|&i| i >= self.len()) {
            return Err("row outside dataset".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Encoder {
    fields: Vec<(String, Option<Vec<String>>, bool)>,
    names: Vec<String>,
}
impl Encoder {
    pub fn uses(&self, name: &str) -> bool {
        self.fields.iter().any(|(n, _, _)| n == name)
    }
    fn labels(&self) -> Result<Vec<String>> {
        let mut out = vec![];
        unique(&self.fields.iter().map(|v| v.0.clone()).collect::<Vec<_>>())?;
        for (name, categories, missing) in &self.fields {
            if let Some(levels) = categories {
                unique(levels)?;
                if !levels.windows(2).all(|p| p[0] < p[1]) {
                    return Err("invalid levels".into());
                }
                for v in levels {
                    out.push(format!("{name}={v}"))
                }
            } else {
                out.push(name.clone())
            }
            if *missing {
                out.push(format!("{name} [missing]"))
            }
        }
        unique(&out)?;
        Ok(out)
    }
    pub fn validate(&self) -> Result<()> {
        if self.labels()? != self.names {
            return Err("invalid encoded names".into());
        }
        Ok(())
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn fit(data: &Dataset, train: &[usize], features: &[String]) -> Result<Self> {
        if train.is_empty() {
            return Err("no training rows".into());
        }
        data.check(train)?;
        let mut fields = vec![];
        for name in features {
            let j = data.column(name)?;
            let values = train.iter().map(|&i| data.row(i)[j].as_str());
            let missing = values.clone().any(str::is_empty);
            let nonempty = values.filter(|s| !s.is_empty());
            let categories = if nonempty.clone().all(|s| number(s).is_ok()) {
                None
            } else {
                Some(
                    nonempty
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                )
            };
            fields.push((name.clone(), categories, missing));
        }
        let mut enc = Self {
            fields,
            names: vec![],
        };
        enc.names = enc.labels()?;
        Ok(enc)
    }
    pub fn transform(&self, data: &Dataset, ids: &[usize]) -> Result<Vec<Vec<Q>>> {
        self.validate()?;
        data.check(ids)?;
        let cols = self
            .fields
            .iter()
            .map(|(n, _, _)| data.column(n))
            .collect::<Result<Vec<_>>>()?;
        ids.iter()
            .map(|&i| {
                let mut out = Vec::with_capacity(self.names.len());
                for ((_, levels, missing), &j) in self.fields.iter().zip(&cols) {
                    let v = &data.row(i)[j];
                    if v.is_empty() && !*missing {
                        return Err(format!("unexpected missing value in {}", data.names[j]));
                    }
                    if let Some(cats) = levels {
                        out.extend(cats.iter().map(|s| r((s == v) as i64)))
                    } else {
                        out.push(if v.is_empty() { r(0) } else { number(v)? })
                    }
                    if *missing {
                        out.push(r(v.is_empty() as i64))
                    }
                }
                Ok(out)
            })
            .collect()
    }
}

use iprob::{Counts, Information, Measure, Quantity, Space};
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;

/// Indexed observations in the caller's order. No table cells are copied.
pub struct View<'a> {
    data: &'a Dataset,
    ids: &'a [usize],
    space: Space,
}
/// Group boundaries and equal timestamps are indivisible.
pub enum Order<'a> {
    Shuffle(u64),
    Group { column: &'a str, seed: u64 },
    Time(&'a str),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
    pub test: Vec<usize>,
}

impl Dataset {
    pub fn view<'a>(&'a self, ids: &'a [usize]) -> Result<View<'a>> {
        self.check(ids)?;
        let space = Space::numbered("observation", ids.len()).map_err(|e| e.to_string())?;
        Ok(View {
            data: self,
            ids,
            space,
        })
    }

    /// Counts refer to blocks (rows, groups, or distinct times), not percentages.
    pub fn split(&self, order: Order<'_>, train: usize, validation: usize) -> Result<Split> {
        fn shuffle<T>(items: &mut [T], seed: u64) {
            items.shuffle(&mut ChaCha8Rng::seed_from_u64(seed))
        }
        let blocks = match order {
            Order::Shuffle(seed) => {
                let mut ids: Vec<_> = (0..self.len()).collect();
                shuffle(&mut ids, seed);
                if train == 0 || train.saturating_add(validation) >= ids.len() {
                    return Err("split needs training and test rows".into());
                }
                let test = ids.split_off(train + validation);
                return Ok(Split {
                    test,
                    validation: ids.split_off(train),
                    train: ids,
                });
            }
            Order::Group { column, seed } => {
                let j = self.column(column)?;
                let mut groups = BTreeMap::new();
                for (i, row) in self.rows.iter().enumerate() {
                    if row[j].is_empty() {
                        return Err("missing group identifier".into());
                    }
                    groups.entry(&row[j]).or_insert_with(Vec::new).push(i)
                }
                let mut blocks: Vec<_> = groups.into_values().collect();
                shuffle(&mut blocks, seed);
                blocks
            }
            Order::Time(name) => {
                let j = self.column(name)?;
                let mut groups = BTreeMap::new();
                for (i, row) in self.rows.iter().enumerate() {
                    groups
                        .entry(number(&row[j])?)
                        .or_insert_with(Vec::new)
                        .push(i)
                }
                groups.into_values().collect()
            }
        };
        Self::split_blocks(blocks, train, validation)
    }

    fn split_blocks(mut blocks: Vec<Vec<usize>>, train: usize, validation: usize) -> Result<Split> {
        if train == 0 || train.saturating_add(validation) >= blocks.len() {
            return Err("split needs training and test blocks".into());
        }
        let test = blocks
            .split_off(train + validation)
            .into_iter()
            .flatten()
            .collect();
        Ok(Split {
            test,
            validation: blocks.split_off(train).into_iter().flatten().collect(),
            train: blocks.into_iter().flatten().collect(),
        })
    }
}

impl View<'_> {
    pub fn ids(&self) -> &[usize] {
        self.ids
    }
    pub fn space(&self) -> &Space {
        &self.space
    }
    pub fn observable(&self, name: &str) -> Result<Vec<&str>> {
        let j = self.data.column(name)?;
        Ok(self
            .ids
            .iter()
            .map(|&i| self.data.row(i)[j].as_str())
            .collect())
    }
    /// Group by original cell text, including empty fields.
    pub fn information(&self, name: &str) -> Result<Information<'_>> {
        let j = self.data.column(name)?;
        Ok(Information::by(&self.space, |i| {
            &self.data.row(self.ids[i])[j]
        }))
    }
    pub fn quantity(&self, name: &str) -> Result<Quantity<'_>> {
        let v = self
            .observable(name)?
            .into_iter()
            .map(number)
            .collect::<Result<Vec<Q>>>()?;
        let mut it = v.into_iter();
        Ok(Quantity::new(&self.space, |_| it.next().unwrap()))
    }
    /// Raw nonnegative masses in view order, including repeated IDs. At least one must be positive.
    pub fn weights(&self, weight: Option<&str>) -> Result<Vec<Q>> {
        let weights = match weight {
            Some(name) => self
                .observable(name)?
                .into_iter()
                .map(number)
                .collect::<Result<Vec<_>>>()?,
            None => vec![r(1); self.ids.len()],
        };
        if weights.iter().any(|w| w < &r(0)) {
            return Err("negative weight".into());
        }
        if !weights.iter().any(|w| w > &r(0)) {
            return Err("zero total weight".into());
        }
        Ok(weights)
    }
    /// Total before normalization, in the same units as the supplied weights.
    pub fn mass(&self, weight: Option<&str>) -> Result<Q> {
        Ok(self.weights(weight)?.into_iter().sum())
    }
    /// Normalize the given nonnegative weight column, or weight each row equally.
    pub fn measure(&self, weight: Option<&str>) -> Result<Measure> {
        let weights = self.weights(weight)?;
        Measure::normalized(&weights).map_err(|e| e.to_string())
    }
    /// Row frequencies, not probability weights. Cell budget checks precede allocation.
    pub fn counts(&self, source: &str, target: &str, max_cells: usize) -> Result<Counts> {
        let x = self.information(source)?;
        let y = self.information(target)?;
        if x.groups().saturating_mul(y.groups()) > max_cells {
            return Err("contingency table exceeds budget".into());
        }
        let mut rows = vec![vec![0; y.groups()]; x.groups()];
        for (&a, &b) in x.group().iter().zip(y.group()) {
            rows[a][b] += 1
        }
        Counts::new(&x.shows(), &y.shows(), &rows).map_err(|e| e.to_string())
    }
}

mod split;
pub use split::{SplitReport, SplitSize, WindowStats};

/// A row and source field where the encoder applied a fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Diagnostic {
    pub row: usize,
    pub field: String,
    pub value: String,
    pub kind: &'static str,
    pub fallback: &'static str,
}

enum Encoded<'a> {
    Numeric,
    Level(&'a str),
    Missing,
}
impl Encoder {
    /// Report novel and missing cells in row order. Strict mode rejects novel levels.
    /// Missing cells are allowed only when seen during fitting.
    pub fn diagnostics(
        &self,
        data: &Dataset,
        ids: &[usize],
        strict: bool,
    ) -> Result<Vec<Diagnostic>> {
        self.validate()?;
        data.check(ids)?;
        let columns = self
            .fields
            .iter()
            .map(|(name, _, _)| data.column(name))
            .collect::<Result<Vec<_>>>()?;
        let mut diagnostics = vec![];
        for &row in ids {
            for ((name, levels, missing), &j) in self.fields.iter().zip(&columns) {
                let value = &data.row(row)[j];
                let (kind, fallback) = if value.is_empty() {
                    if !missing {
                        return Err(format!("unexpected missing value in {name} at row {row}"));
                    }
                    ("missing", "zero placeholder and missing indicator")
                } else if levels
                    .as_ref()
                    .is_some_and(|v| v.binary_search(value).is_err())
                {
                    if strict {
                        return Err(format!("unseen category {value:?} in {name} at row {row}"));
                    }
                    ("unseen", "all category indicators zero")
                } else {
                    continue;
                };
                diagnostics.push(Diagnostic {
                    row,
                    field: name.clone(),
                    value: value.clone(),
                    kind,
                    fallback,
                })
            }
        }
        Ok(diagnostics)
    }
    fn encoded(&self, mut index: usize) -> Option<(&str, Encoded<'_>)> {
        for (name, levels, missing) in &self.fields {
            let width = levels.as_ref().map_or(1, Vec::len);
            if index < width {
                return Some((
                    name,
                    levels
                        .as_ref()
                        .map_or(Encoded::Numeric, |v| Encoded::Level(&v[index])),
                ));
            }
            index -= width;
            if *missing {
                if index == 0 {
                    return Some((name, Encoded::Missing));
                }
                index -= 1
            }
        }
        None
    }
    /// Original column behind one encoded feature.
    pub fn source(&self, index: usize) -> Option<&str> {
        self.encoded(index).map(|(name, _)| name)
    }

    /// State the exact branch condition. Left is <=, right is >.
    pub fn predicate(&self, index: usize, threshold: &Q, left: bool) -> Result<String> {
        let (name, field) = self
            .encoded(index)
            .ok_or("encoded feature outside schema")?;
        let token = |s: &str| {
            if s != "missing" && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                s.to_owned()
            } else {
                format!("{s:?}")
            }
        };
        let label = token(name);
        let numeric =
            |label: String| format!("{label} {} {threshold}", if left { "<=" } else { ">" });
        if matches!(field, Encoded::Numeric) {
            return Ok(numeric(label));
        }
        if threshold < &r(0) || threshold >= &r(1) {
            return Ok(numeric(format!(
                "{:?}",
                self.names
                    .get(index)
                    .ok_or("encoded feature outside schema")?
            )));
        }
        let negation = if left { "not " } else { "" };
        Ok(match field {
            Encoded::Numeric => numeric(label),
            Encoded::Level(v) => format!("{label} is {negation}{}", token(v)),
            Encoded::Missing => format!("{label} is {negation}missing"),
        })
    }
}
