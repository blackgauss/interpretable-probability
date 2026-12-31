//! Store the input, choices and resulting decisions together. Rebuild the
//! sparse index on restore and reject any disagreement with saved assignments.
use super::*;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: String,
    config: Config,
    points: Vec<Vec<f64>>,
    distances: Option<Vec<Vec<f64>>>,
    masses: Vec<String>,
    updates: Vec<(usize, usize, bool, String)>,
    chosen: String,
    manual: bool,
    labels: Vec<usize>,
    competition: Vec<(String, String)>,
}
impl Cluster {
    /// The saved model contains observations. Keep it private. Loading
    /// requires rebuilding the deterministic geometry on compatible hardware.
    pub fn save(&self) -> Result<Vec<u8>> {
        let record = Archive {
            version: "iprob-clustering/1".into(),
            config: self.cfg.clone(),
            points: self.points.clone(),
            distances: self.distances.clone(),
            masses: self.weights.iter().map(Q::to_string).collect(),
            updates: self.updates.clone(),
            chosen: self.selected().name.clone(),
            manual: self.decision == "manual",
            labels: self.assignments().to_vec(),
            competition: self
                .candidates
                .iter()
                .map(|c| (c.name.clone(), c.weight.clone()))
                .collect(),
        };
        serde_json::to_vec(&record).map_err(|e| e.to_string())
    }
    pub fn load(bytes: &[u8]) -> Result<Self> {
        let record: Archive = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if record.version != "iprob-clustering/1" || record.updates.len() > 256 {
            return Err("invalid record version or update count".into());
        }
        let w = Some(
            record
                .masses
                .iter()
                .map(|s| iprob_data::number(s))
                .collect::<Result<_>>()?,
        );
        let mut result = if let Some(d) = record.distances {
            if !record.points.is_empty() {
                return Err("multiple sources".into());
            }
            Self::from_distances(d, w, record.config)?
        } else {
            Self::fit(record.points, w, record.config)?
        };
        for (i, j, s, p) in record.updates {
            result.observe_pair(i, j, s, iprob_data::number(&p)?)?
        }
        if record.manual {
            result.select(&record.chosen)?
        }
        if record.chosen != result.selected().name
            || record.labels != result.assignments()
            || !result
                .candidates
                .iter()
                .map(|c| (&c.name, &c.weight))
                .eq(record.competition.iter().map(|(n, w)| (n, w)))
        {
            return Err("saved assignments or competition disagree with replay".into());
        }
        Ok(result)
    }
}
