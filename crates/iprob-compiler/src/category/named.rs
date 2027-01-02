use super::{names, Gauss, Program, Res, MAX};
use std::collections::{BTreeMap, BTreeSet};

impl Program<Gauss> {
    /// Connect unordered affine mechanisms by coordinate name. Every output
    /// block is one joint draw, including any correlated noise within it.
    /// The input boundary retains the caller's order. Requested outputs can repeat.
    pub fn named(inputs: &[&str], mechanisms: &[Gauss], outputs: &[&str]) -> Res<Self> {
        if inputs.len() > iprob::gauss::WIDEST
            || outputs.len() > iprob::gauss::WIDEST
            || mechanisms.len() > MAX
        {
            return Err("named program size limit".into());
        }
        let mut p = Self::open(inputs.iter().map(|s| vec![s.to_string()]).collect())?;
        let mut made = BTreeMap::new();
        let mut defined = BTreeSet::new();
        for (i, &name) in inputs.iter().enumerate() {
            if name.is_empty() || !defined.insert(name) {
                return Err(format!("duplicate input {name}").into());
            }
            made.insert(name, i);
        }
        for g in mechanisms {
            if g.to().is_empty() {
                return Err("mechanism has no outputs".into());
            }
            for name in g.to() {
                if name.is_empty() || !defined.insert(name.as_str()) {
                    return Err(format!("duplicate producer {name}").into());
                }
            }
        }
        let mut pending = mechanisms.iter().enumerate().collect::<Vec<_>>();
        while !pending.is_empty() {
            let Some(i) = pending
                .iter()
                .position(|(_, g)| g.from().iter().all(|x| made.contains_key(x.as_str())))
            else {
                let missing = pending
                    .iter()
                    .flat_map(|(_, g)| g.from())
                    .find(|x| !made.contains_key(x.as_str()))
                    .ok_or("unresolved mechanism")?;
                return Err(format!("cyclic or missing input {missing}").into());
            };
            let (index, g) = pending.remove(i);
            let (parents, route) = p.route(&made, &names(g.from()))?;
            let group = p.push(&format!("block{index}"), &parents, route.then(g)?)?;
            for name in g.to() {
                made.insert(name, group);
            }
        }
        if outputs.is_empty() {
            return Ok(p);
        }
        let (parents, projection) = p.route(&made, outputs)?;
        let last = p.push("outputs", &parents, projection)?;
        p.select(&[last])
    }

    // Consume a correlated block once even if several of its coordinates
    // are read. Fold the projection into the consumer before scheduling.
    fn route(&self, made: &BTreeMap<&str, usize>, wanted: &[&str]) -> Res<(Vec<usize>, Gauss)> {
        let mut groups = vec![];
        let mut coordinates = vec![];
        let mut picks = vec![];
        for &name in wanted {
            let &id = made
                .get(name)
                .ok_or_else(|| format!("unknown coordinate {name}"))?;
            if !groups.contains(&id) {
                groups.push(id);
                coordinates.extend(self.object(id));
                if coordinates.len() > iprob::gauss::WIDEST {
                    return Err("local Gaussian routing limit".into());
                }
            }
            picks.push(
                coordinates
                    .iter()
                    .position(|s| s == name)
                    .ok_or("missing port")?,
            );
        }
        Ok((groups, Gauss::wires(&names(&coordinates), &picks)?))
    }
}
