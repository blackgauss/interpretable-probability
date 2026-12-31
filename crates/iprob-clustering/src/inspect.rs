use super::*;
use iprob::Filtration;
use iprob_symmetry::{Partition, Relation};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Weak connectivity of a supplied relation. Edge orientation and color
/// are discarded explicitly. Isolated vertices remain singletons.
pub fn components<'a>(space: &'a Space, graph: &Relation) -> Result<Information<'a>> {
    let n = space.size();
    if graph.degree() != n {
        return Err("relation size mismatch".into());
    }
    let pairs = (0..n).flat_map(|i| graph.from(i).iter().map(move |&(j, _)| (i, j)));
    let p = Partition::joining(n, pairs).map_err(|e| e.to_string())?;
    Ok(Information::by(space, |i| p.ids()[i]))
}

impl Cluster {
    /// Fit from symmetric dissimilarities. No coordinate extension is implied.
    pub fn from_distances(
        dist: Vec<Vec<f64>>,
        weights: Option<Vec<Q>>,
        config: Config,
    ) -> Result<Self> {
        let n = dist.len();
        config.check(n)?;
        let geometry = geometry::from_distances(&dist, config.k.min(n - 1), config.max_checks)?;
        let mut m = Self::assemble(vec![], geometry, weights, config)?;
        m.distances = Some(dist);
        Ok(m)
    }
    pub fn weights(&self) -> &[Q] {
        &self.weights
    }
    pub fn measure(&self) -> Measure {
        Measure::normalized(&self.weights).expect("validated weights")
    }
    /// Combine a supplied partition with the selected one using native
    /// refinement or their common information. Row order must agree.
    pub fn compose<'a>(&self, other: &Information<'a>, refine: bool) -> Result<Information<'a>> {
        let a = self.information(other.space())?;
        if refine {
            a.with(other)
        } else {
            a.shared(other)
        }
        .map_err(|e| e.to_string())
    }
    /// A chain per expert. Different expert families need not be nested.
    pub fn filtration(&self, family: usize) -> Result<Filtration> {
        if family >= self.families.len() {
            return Err("unknown family".into());
        }
        let s = Space::numbered("row", self.weights.len()).map_err(|e| e.to_string())?;
        let steps = self
            .candidates
            .iter()
            .filter(|c| c.family == Some(family) || c.family.is_none())
            .map(|c| {
                Information::by(&s, |i| c.labels[i])
                    .atoms()
                    .atoms()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        Filtration::new(&steps).map_err(|e| e.to_string())
    }
    /// Revisit any retained candidate without rebuilding a graph.
    pub fn select(&mut self, name: &str) -> Result<()> {
        self.chosen = self
            .candidates
            .iter()
            .position(|c| c.name == name)
            .ok_or("unknown candidate")?;
        self.decision = "manual".into();
        Ok(())
    }
    pub fn simplify(&mut self, name: &str) -> Result<()> {
        let s = Space::numbered("row", self.weights.len()).map_err(|e| e.to_string())?;
        let c = self
            .candidates
            .iter()
            .find(|c| c.name == name)
            .ok_or("unknown candidate")?;
        if !self
            .information(&s)?
            .tells(&Information::by(&s, |i| c.labels[i]))
            .map_err(|e| e.to_string())?
        {
            return Err("requested candidate is not coarser".into());
        }
        self.select(name)
    }
    /// Normalized heuristic weights. They are not calibrated probabilities.
    pub fn competition(&self) -> Measure {
        Measure::new(
            &self
                .candidates
                .iter()
                .map(|c| c.weight.parse().unwrap())
                .collect::<Vec<Q>>(),
        )
        .unwrap()
    }
    pub fn group_counts(&self) -> BTreeMap<usize, Q> {
        let mut out = BTreeMap::new();
        for (c, q) in self.candidates.iter().zip(self.competition().weights()) {
            *out.entry(c.groups).or_insert_with(|| r(0)) += q;
        }
        out
    }
    pub fn together(&self, i: usize, j: usize) -> Result<Q> {
        if i.max(j) >= self.weights.len() {
            return Err("point outside fitted population".into());
        }
        Ok(self.competition().mass_of(
            &self
                .candidates
                .iter()
                .enumerate()
                .filter_map(|(t, c)| (c.labels[i] == c.labels[j]).then_some(t))
                .collect::<Vec<_>>(),
        ))
    }
    /// Condition the heuristic competition on an externally supplied pair
    /// judgement with symmetric error probability 1-reliability.
    pub fn observe_pair(&mut self, i: usize, j: usize, same: bool, reliability: Q) -> Result<()> {
        if i.max(j) >= self.weights.len()
            || i == j
            || reliability <= r(1) / r(2)
            || reliability > r(1)
            || self.updates.len() >= 256
        {
            return Err(
                "need two distinct valid rows, reliability in (1/2,1], at most 256 observations"
                    .into(),
            );
        }
        let raw: Vec<_> = self
            .candidates
            .iter()
            .zip(self.competition().weights())
            .map(|(c, q)| {
                if (c.labels[i] == c.labels[j]) == same {
                    q * &reliability
                } else {
                    q * (r(1) - &reliability)
                }
            })
            .collect();
        let m = Measure::normalized(&raw).map_err(|_| "no candidate supports this evidence")?;
        let mut totals = BTreeMap::new();
        for (c, q) in self.candidates.iter_mut().zip(m.weights()) {
            c.weight = q.to_string();
        }
        for (c, q) in self.candidates.iter().zip(m.weights()) {
            *totals.entry(&c.labels).or_insert_with(|| r(0)) += q;
        }
        let mut best = 0;
        for (i, c) in self.candidates.iter().enumerate() {
            if totals[&c.labels] > totals[&self.candidates[best].labels] {
                best = i
            }
        }
        self.chosen = best;
        self.decision = "updated".into();
        self.updates.push((i, j, same, reliability.to_string()));
        Ok(())
    }
    /// Evaluate a cluster observation against supplied class laws.
    pub fn evaluate(
        &self,
        laws: &[Vec<Q>],
        utility: &[Vec<Q>],
    ) -> Result<iprob_learning::evaluation::Decision> {
        let s = Space::numbered("row", self.weights.len()).map_err(|e| e.to_string())?;
        iprob_learning::evaluation::evaluate(
            &self.information(&s)?,
            laws,
            Some(&self.weights),
            utility,
        )
    }
    /// Exact mass of each selected block, in the input units.
    pub fn masses(&self) -> Vec<Q> {
        let mut totals = vec![r(0); self.selected().groups];
        for (&g, w) in self.assignments().iter().zip(&self.weights) {
            totals[g] += w
        }
        totals
    }
    /// Conditional means of numeric inputs (floating-point geometry).
    pub fn centers(&self) -> Vec<Vec<f64>> {
        let totals = self.masses();
        let mut out = vec![vec![0.; self.points.first().map_or(0, Vec::len)]; totals.len()];
        for ((row, &g), w) in self
            .evaluated
            .as_ref()
            .map_or(&self.points, |e| &e.raw)
            .iter()
            .zip(self.assignments())
            .zip(&self.weights)
        {
            let p = iprob::rat_f64(&(w / &totals[g]));
            for (x, &v) in out[g].iter_mut().zip(row) {
                *x += p * v
            }
        }
        out
    }
    /// Expected fraction of peer mass for which the selected co-assignment
    /// differs from a candidate. No cross-candidate label matching required.
    pub fn disagreement(&self, i: usize) -> Result<Q> {
        if i >= self.weights.len() {
            return Err("unknown point".into());
        }
        let selected = self.assignments();
        let mut value = r(0);
        for (c, p) in self.candidates.iter().zip(self.competition().weights()) {
            let changed: Q = (0..selected.len())
                .filter(|&j| (selected[i] == selected[j]) != (c.labels[i] == c.labels[j]))
                .map(|j| &self.weights[j])
                .sum();
            value += changed * p;
        }
        Ok(value / self.weights.iter().sum::<Q>())
    }
    pub fn explain(&self, i: usize) -> Result<Value> {
        let disagreement = self.disagreement(i)?;
        let g = self.assignments()[i];
        let edges: Vec<_> = self
            .geometry
            .edges
            .iter()
            .filter(|e| e.a == i || e.b == i)
            .collect();
        let alternatives: Vec<_> = self
            .candidates
            .iter()
            .map(|c| json!({"name":c.name,"block":c.labels[i],"weight":c.weight}))
            .collect();
        Ok(
            json!({"row":i,"block":g,"mass":self.weights[i].to_string(),"block_mass":self.masses()[g].to_string(),
            "peer_disagreement":disagreement.to_string(),"neighbors":edges,"alternatives":alternatives,
            "radius":self.geometry.radii[i],"axis":self.geometry.tangents.get(i)}),
        )
    }
    /// A path in the selected spanning forest, or the joins that were
    /// removed along that path. The trivial observation asserts no path.
    pub fn explain_pair(&self, i: usize, j: usize) -> Result<Value> {
        let support = self.together(i, j)?;
        let c = self.selected();
        let mut out = json!({"rows":[i,j],"same":c.labels[i]==c.labels[j],"together":support.to_string(),"selected":c.name,
            "different_answers":self.candidates.iter().filter(|p|(p.labels[i]==p.labels[j])!=(c.labels[i]==c.labels[j])).map(|p|&p.name).collect::<Vec<_>>()});
        let Some(index) = c.family else {
            out["reason"] = json!("One block was selected. This does not imply a connecting path.");
            return Ok(out);
        };
        let joins = &self.families[index].joins;
        let mut adj = vec![vec![]; self.weights.len()];
        for (t, m) in joins.iter().enumerate() {
            let e = self.geometry.edges[m.edge];
            adj[e.a].push((e.b, t));
            adj[e.b].push((e.a, t));
        }
        let mut prev = vec![None; adj.len()];
        let mut stack = vec![i];
        prev[i] = Some((i, 0));
        while let Some(u) = stack.pop() {
            if u == j {
                break;
            }
            for &(v, t) in &adj[u] {
                if prev[v].is_none() {
                    prev[v] = Some((u, t));
                    stack.push(v)
                }
            }
        }
        if prev[j].is_none() {
            out["reason"] = json!("No path exists in the cached neighborhood graph.");
            return Ok(out);
        }
        let mut v = j;
        let mut path = vec![];
        let mut length = 0.;
        while v != i {
            let (u, t) = prev[v].unwrap();
            let m = &joins[t];
            let edge = self.geometry.edges[m.edge];
            length += edge.distance;
            path.push(json!({"from":u,"to":v,"edge":edge,"cost":m.cost,
                "removed":!search::retained(m,self.minimum(),c.cut)}));
            v = u;
        }
        path.reverse();
        out["path"] = json!(path);
        out["path_length"] = json!(length);
        out["cut"] = json!(c.cut);
        out["reason"] = json!(if c.labels[i] == c.labels[j] {
            "Every join on the path is retained."
        } else {
            "Restoring the removed joins on this path would connect the observations."
        });
        Ok(out)
    }
}

impl Cluster {
    /// Descriptive alignment with local covariance axes, not a test for a manifold.
    pub fn alignment(&self) -> Option<f64> {
        if self.geometry.tangents.is_empty() || self.points.is_empty() {
            return None;
        }
        let mut count = 0;
        let mut sum = 0.;
        for e in self
            .geometry
            .edges
            .iter()
            .filter(|e| e.rank <= 6 && e.distance > 0.)
        {
            for i in [e.a, e.b] {
                let proj = self.geometry.tangents[i]
                    .iter()
                    .zip(self.points[e.a].iter().zip(&self.points[e.b]))
                    .map(|(t, (x, y))| t * ((x - y) / e.distance))
                    .sum::<f64>();
                count += 1;
                sum += proj * proj;
            }
        }
        (count > 0).then(|| sum / count as f64)
    }
    pub fn summary(&self) -> Value {
        let counts: BTreeMap<_, _> = self
            .group_counts()
            .into_iter()
            .map(|(k, q)| (k, q.to_string()))
            .collect();
        let mut radii = self.geometry.radii.clone();
        radii.sort_unstable_by(f64::total_cmp);
        let typical = radii[radii.len() / 2];
        let sparse: Vec<_> = self
            .geometry
            .radii
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v > 3. * typical).then_some(i))
            .collect();
        let reason=match self.status(){
            "unsupported"=>"No proposed split beat the one-block score. A connected shape may still have structure.",
            "ambiguous"=>"Another partition is within 0.04 score units. Inspect alternatives.",
            "evaluated"=>"Experimental policy applied. See evaluation report for original choice and reasoning.",
            "manual"=>"The user selected a retained partition.",
            "updated"=>"External pair evidence changed the competition. Scores describe the original proposals.",
            _=>"A split beat the one-block score under the configured geometry."
        };
        json!({"status":self.status(),"reason":reason,"selected":self.selected().name,"groups":self.selected().groups,
            "mass":self.masses().iter().map(Q::to_string).collect::<Vec<_>>(),"centers":self.centers(),
            "group_weights":counts,"alignment":self.alignment(),"sparse_rows":sparse,"updates":self.updates,
            "score":self.selected().score,"support":"Heuristic weights on proposals, not calibrated probabilities."})
    }
}
