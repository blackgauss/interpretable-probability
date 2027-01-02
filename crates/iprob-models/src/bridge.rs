use crate::{
    category::{Markov, Program},
    Model, Res,
};
use iprob::{Arrow, Mixed, Space};
use std::collections::BTreeMap;

impl Model {
    /// Interpret a closed fitted graph as mixed local laws without forming the
    /// Cartesian product of its inputs. Pass resolved node names in output order.
    /// The resulting program binds local kernels and names. Retain the original
    /// Model separately for its aliases and training provenance.
    pub fn mixed_program(&self, outputs: &[&str]) -> Res<Program<Mixed>> {
        self.closed()?;
        let mut p = Program::closed();
        let mut slots = BTreeMap::new();
        for x in self.nodes() {
            let mut source = Space::unit();
            let mut args = vec![];
            for parent in &x.parents {
                source = source.times(&self.space(parent)?);
                args.push(slots[parent]);
            }
            let a = Arrow::new(&source, &self.space(&x.name)?, &x.law()?)?;
            let id = p.push(&x.name, &args, Mixed::from(&a))?;
            slots.insert(x.name.clone(), id);
        }
        let picks = outputs
            .iter()
            .map(|name| p.node(name))
            .collect::<Res<Vec<_>>>()?;
        p.select(&picks)
    }

    /// Lower single-axis finite steps to the existing fitted-model compiler.
    /// Program outputs are exposed as out0, out1, ... and can alias one draw.
    pub fn from_program(p: &Program<Arrow>, provenance: &str) -> Res<Self> {
        if !p.source().is_empty() {
            return Err("bind the program inputs first".into());
        }
        let mut m = Self::new();
        let mut nodes = vec![];
        for (name, parents, law) in p.steps() {
            let args: Vec<_> = parents.iter().map(|&i| nodes[i]).collect();
            m.add(name, &args, law, provenance)?;
            nodes.push(name);
        }
        for (i, &slot) in p.outputs().iter().enumerate() {
            m.expose(&format!("out{i}"), nodes[slot])?
        }
        Ok(m)
    }
}
