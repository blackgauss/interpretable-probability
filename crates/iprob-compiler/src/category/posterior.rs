use super::{Compiled, Family, Gauss, Mixed, Res};
use crate::Budget;
use iprob::{Interval, Part, Rational, Space};
use serde_json::{json, Value};

/// One Gaussian explanation after observing numbers. The interval encloses its
/// posterior mass, even when several explanations have the same discrete label.
#[derive(Debug, PartialEq, Eq)]
pub struct Component {
    pub point: usize,
    pub mass: Interval,
    pub conditional: Gauss,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Posterior {
    pub points: Space,
    pub probabilities: Vec<Interval>,
    pub components: Vec<Component>,
}
impl Posterior {
    fn encode(&self) -> Value {
        let bounds = |p: &Interval| json!([p.low.to_string(), p.high.to_string()]);
        json!({"probabilities":self.probabilities.iter().map(bounds).collect::<Vec<_>>(),
 "components":self.components.iter().map(|c|json!([c.point,bounds(&c.mass),c.conditional.encode()])).collect::<Vec<_>>()})
    }
}
fn check(g: &Gauss, seen: &[(&str, Rational)], targets: &[&str], b: Budget, n: usize) -> Res<()> {
    if !g.from().is_empty()
        || seen.len() + targets.len() > g.to().len()
        || seen
            .iter()
            .any(|(_, q)| q.denom().bits() > 512 || q.numer().bits() > 512)
    {
        return Err("expected a closed distribution with bounded observations".into());
    }
    let k = seen.len() + targets.len();
    if n.saturating_mul(k.max(1).pow(3)) > b.limits().operations {
        return Err("posterior solve budget".into());
    }
    for name in seen.iter().map(|x| x.0).chain(targets.iter().copied()) {
        if g.to().iter().filter(|x| x.as_str() == name).count() != 1 {
            return Err(format!("ambiguous or missing coordinate {name}").into());
        }
    }
    Ok(())
}
fn observation(seen: &[(&str, Rational)], targets: &[&str], answer: Value) -> Value {
    json!({"seen":seen.iter().map(|(n,v)|(n,v.to_string())).collect::<Vec<_>>(),"targets":targets,"answer":answer})
}
impl Compiled<'_, Gauss> {
    pub fn given(&self, seen: &[(&str, Rational)], targets: &[&str]) -> Res<Gauss> {
        let g = self.run()?;
        check(&g, seen, targets, self.budget, 1)?;
        Ok(g.given(seen, targets)?)
    }
    pub fn given_proof(&self, seen: &[(&str, Rational)], targets: &[&str]) -> Res<Value> {
        self.record(observation(
            seen,
            targets,
            self.given(seen, targets)?.encode(),
        ))
    }
}
impl Compiled<'_, Mixed> {
    /// Numeric evidence requires a nonsingular observed covariance for each part.
    /// Keep the original mixture for further evidence. Never normalize interval midpoints.
    pub fn posterior(&self, seen: &[(&str, Rational)], targets: &[&str]) -> Res<Posterior> {
        let joint = self.run()?;
        if joint.source().0.factors() != 0 || !joint.source().1.is_empty() {
            return Err("bind the program inputs first".into());
        }
        let parts = &joint.rows()[0];
        check(&parts[0].numbers, seen, targets, self.budget, parts.len())?;
        let probabilities = joint.which(seen)?;
        // Give each component its own finite point before applying the same certified calculation.
        let tagged = parts
            .iter()
            .enumerate()
            .map(|(i, p)| Part { to: i, ..p.clone() })
            .collect();
        let unique = Mixed::new(
            &Space::unit(),
            &[],
            &Space::numbered("part", parts.len())?,
            &super::names(joint.target().1),
            &[tagged],
        )?;
        let masses = unique.which(seen)?;
        let mut components = vec![];
        for (p, mass) in parts.iter().zip(masses) {
            components.push(Component {
                point: p.to,
                mass,
                conditional: p.numbers.given(seen, targets)?,
            });
        }
        Ok(Posterior {
            points: joint.target().0.clone(),
            probabilities,
            components,
        })
    }
    pub fn posterior_proof(&self, seen: &[(&str, Rational)], targets: &[&str]) -> Res<Value> {
        self.record(observation(
            seen,
            targets,
            self.posterior(seen, targets)?.encode(),
        ))
    }
}
