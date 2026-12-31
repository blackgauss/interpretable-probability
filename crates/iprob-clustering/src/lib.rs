//! Sparse, inspectable proposals for finite empirical partitions.
#![doc = include_str!("../README.md")]
pub mod geometry;
mod inspect;
pub use inspect::components;
mod archive;
mod density;
mod validation;
pub use validation::Evaluation;
mod ridge;
mod search;
use geometry::{Edge, Geometry};
use iprob::{rat_int as r, Information, Measure, Rational as Q, Space};
pub use search::Merge;
use serde::{Deserialize, Serialize};
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub k: usize,
    pub scales: usize,
    pub max_checks: usize,
    pub ridge: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            k: 16,
            scales: 8,
            max_checks: 80_000_000,
            ridge: true,
        }
    }
}
impl Config {
    fn minimum(&self, n: usize) -> usize {
        n.div_ceil(20).max(2)
    }
    fn check(&self, n: usize) -> Result<()> {
        if n < 2 || !(2..=32).contains(&self.scales) || n.saturating_mul(self.scales) > 1_000_000 {
            return Err("need >=2 rows, 2..32 scales and at most a million row-scale pairs".into());
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub name: String,
    pub labels: Vec<usize>,
    pub groups: usize,
    pub score: f64,
    pub boundary: f64,
    pub margin: f64,
    pub diversity: f64,
    pub weight: String,
    pub family: Option<usize>,
    pub cut: Option<f64>,
}
impl Candidate {
    fn one(n: usize) -> Self {
        Self {
            name: "trivial".into(),
            labels: vec![0; n],
            groups: 1,
            score: 0.,
            boundary: 0.,
            margin: 0.,
            diversity: 0.,
            weight: String::new(),
            family: None,
            cut: None,
        }
    }
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Family {
    pub name: String,
    pub joins: Vec<Merge>,
}
#[derive(Debug)]
pub struct Cluster {
    points: Vec<Vec<f64>>,
    geometry: Geometry,
    cfg: Config,
    weights: Vec<Q>,
    candidates: Vec<Candidate>,
    families: Vec<Family>,
    chosen: usize,
    decision: String,
    distances: Option<Vec<Vec<f64>>>,
    evaluated: Option<validation::Record>,
    updates: Vec<(usize, usize, bool, String)>,
}
impl Cluster {
    pub fn fit(points: Vec<Vec<f64>>, weights: Option<Vec<Q>>, config: Config) -> Result<Self> {
        let n = points.len();
        config.check(n)?;
        let geometry = geometry::build(&points, config.k.min(n - 1), config.max_checks)?;
        Self::assemble(points, geometry, weights, config)
    }
    fn assemble(
        points: Vec<Vec<f64>>,
        geometry: Geometry,
        weights: Option<Vec<Q>>,
        cfg: Config,
    ) -> Result<Self> {
        let n = geometry.radii.len();
        let weights = weights.unwrap_or_else(|| vec![r(1); n]);
        if weights.len() != n || weights.iter().any(|w| w <= &r(0)) {
            return Err("expected positive mass per point".into());
        }
        let mass = if weights.iter().all(|v| v == &weights[0]) {
            vec![1. / n as f64; n]
        } else {
            Measure::normalized(&weights)
                .map_err(|e| e.to_string())?
                .weights()
                .iter()
                .map(iprob::rat_f64)
                .collect()
        };
        let (mut candidates, families) = search::discover(&points, &geometry, &cfg, &mass);
        let mut counts = std::collections::BTreeMap::new();
        for c in &candidates {
            *counts.entry(&c.labels).or_insert(0i64) += 1
        }

        let raw: Vec<_> = candidates
            .iter()
            .map(|c| r((1e9 * (12. * c.score).exp()).round() as i64) / r(counts[&c.labels]))
            .collect();
        let m = Measure::normalized(&raw).map_err(|e| e.to_string())?;
        let mut chosen = 0;
        for (i, q) in m.weights().iter().enumerate() {
            candidates[i].weight = q.to_string();
            if candidates[i].score > candidates[chosen].score {
                chosen = i
            }
        }
        Ok(Self {
            points,
            geometry,
            cfg,
            weights,
            candidates,
            families,
            chosen,
            distances: None,
            decision: String::new(),
            evaluated: None,
            updates: vec![],
        })
    }
    pub fn assignments(&self) -> &[usize] {
        &self.selected().labels
    }
    pub fn selected(&self) -> &Candidate {
        &self.candidates[self.chosen]
    }
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }
    pub fn status(&self) -> &str {
        if !self.decision.is_empty() {
            return &self.decision;
        }
        if self.chosen == 0 {
            "unsupported"
        } else if self
            .candidates
            .iter()
            .any(|c| c.labels != self.selected().labels && c.score >= self.selected().score - 0.04)
        {
            "ambiguous"
        } else {
            "split"
        }
    }
    pub fn information<'a>(&self, space: &'a Space) -> Result<Information<'a>> {
        if space.size() != self.assignments().len() {
            return Err("population mismatch".into());
        }
        Ok(Information::by(space, |i| self.assignments()[i]))
    }
    pub fn predict(&self, queries: &[Vec<f64>]) -> Result<Vec<usize>> {
        if self.points.is_empty() {
            return Err("precomputed distances have no coordinate extension".into());
        }
        Ok(self
            .route(queries)?
            .iter()
            .map(|&(i, _)| self.assignments()[i])
            .collect())
    }
}
impl Cluster {
    pub fn families(&self) -> &[Family] {
        &self.families
    }
    pub fn minimum(&self) -> usize {
        self.cfg.minimum(self.weights.len())
    }
}
