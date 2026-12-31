use super::*;

/// Train and validation block counts, shares or numeric chronological cut points.
/// For boundaries, the first cut starts validation (or test if the second is absent).
#[derive(Debug, Clone)]
pub enum SplitSize {
    Counts(usize, usize),
    Shares(Q, Q),
    Boundaries(Q, Option<Q>),
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct WindowStats {
    pub rows: usize,
    pub groups: Option<usize>,
    /// Exact mass as rational text.
    pub mass: String,
    /// Inclusive observed minimum and maximum, or None without timestamps or rows.
    pub period: Option<[String; 2]>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SplitReport {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
    pub test: Vec<usize>,
    pub excluded: Vec<usize>,
    pub exclusion_reason: Option<&'static str>,
    pub stats: BTreeMap<&'static str, WindowStats>,
}

impl Dataset {
    /// Count or take fractional shares of rows, groups or distinct numeric times.
    /// With both keys, reserve times first, then retain each group only in its earliest window.
    /// Weights describe the realized split, never the cut points.
    pub fn split_report(
        &self,
        group: Option<&str>,
        time: Option<&str>,
        seed: u64,
        size: SplitSize,
        weight: Option<&str>,
    ) -> Result<SplitReport> {
        let group = group.map(|s| self.column(s)).transpose()?;
        if let Some(j) = group {
            if self.rows.iter().any(|row| row[j].is_empty()) {
                return Err("missing group identifier".into());
            }
        }
        let times = time
            .map(|name| {
                let j = self.column(name)?;
                self.rows
                    .iter()
                    .map(|row| number(&row[j]).map_err(|e| format!("time column {name}: {e}")))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let timed = times.as_ref().map(|t| {
            let mut blocks = BTreeMap::new();
            for (i, v) in t.iter().enumerate() {
                blocks.entry(v).or_insert_with(Vec::new).push(i);
            }
            blocks
        });
        let blocks = || {
            if let Some(t) = &timed {
                t.len()
            } else if let Some(j) = group {
                self.rows
                    .iter()
                    .map(|row| &row[j])
                    .collect::<BTreeSet<_>>()
                    .len()
            } else {
                self.len()
            }
        };
        let (train, validation) = match size {
            SplitSize::Counts(a, b) => (a, b),
            SplitSize::Shares(a, b) => {
                if a <= r(0) || b < r(0) || &a + &b >= r(1) {
                    return Err("expected positive train share, nonnegative validation share and positive test remainder".into());
                }
                let n = r(i64::try_from(blocks()).map_err(|_| "too many blocks")?);
                let count = |v: Q| -> Result<usize> {
                    let positive = v > r(0);
                    let k = usize::try_from((v * &n).to_integer())
                        .map_err(|_| "block count overflow")?;
                    if positive && k == 0 {
                        return Err("positive share rounds down to zero blocks".into());
                    }
                    Ok(k)
                };
                (count(a)?, count(b)?)
            }
            SplitSize::Boundaries(a, b) => {
                let distinct = timed
                    .as_ref()
                    .ok_or("time boundaries require a time column")?;

                let n = distinct.range::<&Q, _>(..&a).count();
                let k = if let Some(b) = b {
                    if b <= a {
                        return Err("time boundaries must increase".into());
                    }
                    let k = distinct.range::<&Q, _>(&a..&b).count();
                    if k == 0 {
                        return Err("empty validation window".into());
                    }
                    k
                } else {
                    0
                };
                (n, k)
            }
        };
        let mut s = if let Some(t) = timed {
            Self::split_blocks(t.into_values().collect(), train, validation)?
        } else {
            let order = group.map_or(Order::Shuffle(seed), |j| Order::Group {
                column: &self.names[j],
                seed,
            });
            self.split(order, train, validation)?
        };
        let mut excluded = Vec::new();
        if let (Some(j), Some(_)) = (group, time) {
            let mut first = BTreeMap::new();
            for (window, ids) in [&mut s.train, &mut s.validation, &mut s.test]
                .into_iter()
                .enumerate()
            {
                ids.retain(|&i| {
                    let keep = *first.entry(&self.rows[i][j]).or_insert(window) == window;
                    if !keep {
                        excluded.push(i)
                    }
                    keep
                });
            }
        }
        let weight = weight.map(|name| self.column(name)).transpose()?;
        let mut stats = BTreeMap::new();
        for (name, ids) in [
            ("train", &s.train),
            ("validation", &s.validation),
            ("test", &s.test),
            ("excluded", &excluded),
        ] {
            let required = name != "excluded" && (name != "validation" || validation > 0);
            if required && ids.is_empty() {
                return Err(format!(
                    "empty {name} window after excluding returning groups"
                ));
            }
            let mass = if let Some(j) = weight {
                let mut m = r(0);
                for &i in ids {
                    let w =
                        number(&self.rows[i][j]).map_err(|e| format!("weight at row {i}: {e}"))?;
                    if w < r(0) {
                        return Err(format!("negative weight at row {i}"));
                    }
                    m += w;
                }
                m
            } else {
                r(i64::try_from(ids.len()).map_err(|_| "too many rows")?)
            };
            if required && mass == r(0) {
                return Err(format!("zero total weight in {name} window"));
            }
            let groups = group.map(|j| {
                ids.iter()
                    .map(|&i| &self.rows[i][j])
                    .collect::<BTreeSet<_>>()
                    .len()
            });
            let period = times
                .as_ref()
                .and_then(|t| Some([t[*ids.first()?].to_string(), t[*ids.last()?].to_string()]));
            stats.insert(
                name,
                WindowStats {
                    rows: ids.len(),
                    groups,
                    period,
                    mass: mass.to_string(),
                },
            );
        }
        Ok(SplitReport {
            train: s.train,
            validation: s.validation,
            test: s.test,
            exclusion_reason: (!excluded.is_empty())
                .then_some("group observed in an earlier window"),
            excluded,
            stats,
        })
    }
}
