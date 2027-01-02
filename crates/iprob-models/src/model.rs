//! A bounded, open collection of local arrows. Every parent precedes its consumer.
use crate::Res;
use iprob::{Arrow, Diagram, Rational, Space};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

const LIMIT: usize = 4 << 20;
const VERSION: &str = "iprob-models/1";
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Node {
    pub(crate) name: String,
    pub(crate) parents: Vec<String>,
    pub(crate) labels: Vec<String>,
    pub(crate) rows: Option<Vec<Vec<String>>>,
    domains: Vec<Vec<String>>,
    pub(crate) provenance: String,
}
fn checked(v: &Rational) -> Res<()> {
    if v.numer().bits() > 512 || v.denom().bits() > 512 {
        return Err("local coefficient exceeds 512 bits".into());
    }
    Ok(())
}
impl Node {
    pub(crate) fn law(&self) -> Res<Vec<Vec<Rational>>> {
        self.rows
            .as_ref()
            .ok_or("open input has no law")?
            .iter()
            .map(|row| {
                row.iter()
                    .map(|s| {
                        if s.len() > 320 {
                            return Err("coefficient too long".into());
                        }
                        let v = s.parse::<Rational>()?;
                        checked(&v)?;
                        if v.to_string() != *s {
                            return Err("noncanonical coefficient".into());
                        }
                        Ok(v)
                    })
                    .collect()
            })
            .collect()
    }
    fn space(&self) -> Res<Space> {
        Ok(Space::new(
            &self.name,
            &self.labels.iter().map(String::as_str).collect::<Vec<_>>(),
        )?)
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    format: String,
    nodes: Vec<Node>,
    outputs: Vec<(String, String)>,
}
/// Finite open model. Reusing a named node reuses one draw. Inclusion creates
/// fresh internal draws and wires all child inputs to explicit parent nodes.
#[derive(Clone, Debug)]
pub struct Model {
    nodes: Vec<Node>,
    index: BTreeMap<String, usize>,
    outputs: BTreeMap<String, String>,
    bytes: usize,
}
impl Default for Model {
    fn default() -> Self {
        Self::new()
    }
}
fn valid(s: &str) -> Res<()> {
    if s.len() > 128
        || s.starts_with('@')
        || s.split('.').any(str::is_empty)
        || s.chars().any(char::is_control)
    {
        return Err("invalid name or namespace".into());
    }
    Ok(())
}
fn labels(s: &Space) -> Res<Vec<String>> {
    if s.factors() != 1 || !(1..=8).contains(&s.size()) {
        return Err("expected a single space of 1 to 8 labels".into());
    }
    let v: Vec<_> = (0..s.size()).map(|i| s.label(i)).collect();
    if v.iter().any(|l| l.is_empty() || l.len() > 128) {
        return Err("empty or oversized label".into());
    }
    Ok(v)
}
impl Model {
    /// Empty composition, without any implicit input distributions.
    pub fn new() -> Self {
        Self {
            nodes: vec![],
            index: BTreeMap::new(),
            outputs: BTreeMap::new(),
            bytes: 768, // envelope including up to two JSON-escaped observed names
        }
    }
    pub(crate) fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    fn lookup(&self, name: &str) -> Res<&Node> {
        Ok(&self.nodes[*self
            .index
            .get(name)
            .ok_or_else(|| format!("unknown node {name}"))?])
    }
    /// Recover the named output domain in its original order.
    pub fn space(&self, name: &str) -> Res<Space> {
        self.lookup(name)?.space()
    }
    fn append(&mut self, n: Node) -> Res<()> {
        valid(&n.name)?;
        if self.index.contains_key(&n.name) {
            return Err(format!("duplicate node {}", n.name).into());
        }
        if self.nodes.len() >= 1536 || n.provenance.is_empty() || n.provenance.len() > 4096 {
            return Err(format!("node or provenance budget at {}", n.name).into());
        }
        let bytes = self.bytes + serde_json::to_vec(&n)?.len() + 1;
        if bytes > LIMIT {
            return Err(format!("4 MiB composition limit at {}", n.name).into());
        }
        self.index.insert(n.name.clone(), self.nodes.len());
        self.nodes.push(n);
        self.bytes = bytes;
        Ok(())
    }
    /// Declare a named input without a prior.
    pub fn input(&mut self, s: &Space) -> Res<()> {
        self.append(Node {
            name: s.name(),
            parents: vec![],
            labels: labels(s)?,
            rows: None,
            domains: vec![],
            provenance: "input".into(),
        })
    }
    fn domains(&self, parents: &[&str]) -> Res<Vec<Vec<String>>> {
        if parents.len() > 3 || parents.iter().collect::<BTreeSet<_>>().len() != parents.len() {
            return Err("expected at most three distinct earlier parents; use a deterministic copy for repeated arguments".into());
        }
        parents
            .iter()
            .map(|p| Ok(self.lookup(p)?.labels.clone()))
            .collect()
    }
    /// Apply a local kernel to named parents in source order. Names may change
    /// but every ordered label must match. Repeated arguments require explicit copies.
    pub fn add(&mut self, name: &str, parents: &[&str], a: &Arrow, provenance: &str) -> Res<()> {
        let domains = self.domains(parents)?;
        if a.source().factors() != parents.len() {
            return Err(format!("input arity at {name}").into());
        }
        for (i, domain) in domains.iter().enumerate() {
            if *domain != labels(&a.source().component(i)?)? {
                return Err(format!("input domain mismatch at {name} argument {i}").into());
            }
        }
        let out = labels(a.target())?;
        let mut rows = vec![];
        for i in 0..a.source().size() {
            let mut row = vec![];
            for v in a.at(i) {
                checked(v)?;
                row.push(v.to_string());
            }
            rows.push(row);
        }
        self.append(Node {
            name: name.into(),
            parents: parents.iter().map(|p| p.to_string()).collect(),
            labels: out,
            rows: Some(rows),
            domains,
            provenance: provenance.into(),
        })
    }
    /// A deterministic multiplexer on the two labels in gate order.
    pub fn switch(&mut self, name: &str, gate: &str, if_zero: &str, if_one: &str) -> Res<()> {
        let g = self.space(gate)?;
        let a = self.space(if_zero)?;
        let b = self.space(if_one)?;
        if g.size() != 2 || labels(&a)? != labels(&b)? {
            return Err("switch requires binary gate and matching branches".into());
        }
        let k = a.size();
        let m = Arrow::function(&g.times(&a).times(&b), &a, |i| {
            if i < k * k {
                i / k
            } else {
                i % k
            }
        })?;
        self.add(name, &[gate, if_zero, if_one], &m, "select by ordered gate")
    }
    /// Expose a node by an alias in a separate output namespace.
    pub fn expose(&mut self, alias: &str, node: &str) -> Res<()> {
        valid(alias)?;
        self.lookup(node)?;
        let bytes = self.bytes + serde_json::to_vec(&(alias, node))?.len() + 1;
        if self.outputs.contains_key(alias) || self.outputs.len() >= 1536 || bytes > LIMIT {
            return Err("duplicate alias or output budget".into());
        }
        self.outputs.insert(alias.into(), node.into());
        self.bytes = bytes;
        Ok(())
    }
    /// Resolve an alias to the node name used by queries and wiring.
    pub fn output(&self, alias: &str) -> Res<&str> {
        self.outputs
            .get(alias)
            .map(String::as_str)
            .ok_or_else(|| format!("unknown output {alias}").into())
    }
    /// Instantiate under a namespace. Bind each child input exactly once.
    /// Internal nodes become prefix.name and outputs become prefix.alias,
    /// including passthrough outputs wired directly to a parent.
    pub fn include(&mut self, prefix: &str, child: &Self, bindings: &[(&str, &str)]) -> Res<()> {
        valid(prefix)?;
        let mut map = BTreeMap::new();
        for &(i, p) in bindings {
            let n = child.lookup(i)?;
            if n.rows.is_some()
                || self.lookup(p)?.labels != n.labels
                || map.insert(i, p.to_string()).is_some()
            {
                return Err(format!("invalid binding at {prefix}.{i}").into());
            }
        }
        let mut staged = vec![];
        let mut cost = self.bytes;
        for n in &child.nodes {
            if n.rows.is_none() {
                if !map.contains_key(n.name.as_str()) {
                    return Err(format!("missing input {prefix}.{}", n.name).into());
                }
                continue;
            }
            let name = format!("{prefix}.{}", n.name);
            valid(&name)?;
            if self.index.contains_key(&name) || self.nodes.len() + staged.len() >= 1536 {
                return Err(format!("duplicate or node limit at {name}").into());
            }
            let parents: Vec<_> = n.parents.iter().map(|p| map[p.as_str()].clone()).collect();
            if parents.iter().collect::<BTreeSet<_>>().len() != parents.len() {
                return Err("repeated arguments need a deterministic copy".into());
            }
            let mut copy = n.clone();
            copy.name = name.clone();
            copy.parents = parents;
            cost += serde_json::to_vec(&copy)?.len() + 1;
            if cost > LIMIT {
                return Err(format!("4 MiB composition limit at {name}").into());
            }
            staged.push(copy);
            map.insert(n.name.as_str(), name);
        }
        let mut aliases = Vec::new();
        for (alias, node) in &child.outputs {
            let name = format!("{prefix}.{alias}");
            valid(&name)?;
            if self.outputs.contains_key(&name) || self.outputs.len() + aliases.len() >= 1536 {
                return Err(format!("duplicate alias or output budget at {name}").into());
            }
            let entry = (name, map[node.as_str()].clone());
            cost += serde_json::to_vec(&entry)?.len() + 1;
            if cost > LIMIT {
                return Err("4 MiB composition limit at outputs".into());
            }
            aliases.push(entry);
        }
        self.outputs.extend(aliases);
        for n in staged {
            self.index.insert(n.name.clone(), self.nodes.len());
            self.nodes.push(n);
        }
        self.bytes = cost;
        Ok(())
    }
    /// Replace each specified open input by a point mass. Others remain open.
    pub fn bind(&self, values: &[(&str, &str)]) -> Res<Self> {
        let mut out = self.clone();
        for &(name, label) in values {
            let i = *out.index.get(name).ok_or("unknown input")?;
            let n = &mut out.nodes[i];
            if n.rows.is_some() {
                return Err(format!("not open: {name}").into());
            }
            let j = n.space()?.point(label)?;
            out.bytes -= serde_json::to_vec(&n)?.len();
            let mut row = vec!["0".to_owned(); n.labels.len()];
            row[j] = "1".into();
            n.rows = Some(vec![row]);
            n.provenance = "bound input".into();
            out.bytes += serde_json::to_vec(&n)?.len();
            if out.bytes > LIMIT {
                return Err("bound input budget".into());
            }
        }
        Ok(out)
    }
    /// Copy local mechanisms only. No joint table is requested.
    pub fn from_diagram(d: &Diagram, why: &str) -> Res<Self> {
        let mut m = Self::new();
        for (name, parents) in d.causes() {
            m.add(
                &name,
                &parents.iter().map(String::as_str).collect::<Vec<_>>(),
                d.mechanism(&name)?,
                why,
            )?;
        }
        Ok(m)
    }
    pub(crate) fn closed(&self) -> Res<()> {
        if self.nodes.is_empty() {
            return Err("empty composition".into());
        }
        if let Some(n) = self.nodes.iter().find(|n| n.rows.is_none()) {
            return Err(format!("unbound input {}", n.name).into());
        }
        Ok(())
    }
    /// Ordered fitted packet for the existing compiler. The proof identifies
    /// the entire interface, including labels, aliases and provenance.
    pub fn packet(&self) -> Res<Value> {
        self.closed()?;
        Ok(json!({
            "selected":VERSION,
            "format":VERSION,
            "nodes":self.nodes,
            "outputs":self.outputs,
            "observed":self.nodes.iter().take(2).map(|n|&n.name).collect::<Vec<_>>()
        }))
    }
    /// Deterministic versioned bytes, including open inputs and output aliases.
    pub fn save(&self) -> Res<Vec<u8>> {
        Ok(serde_json::to_vec(&File {
            format: VERSION.into(),
            nodes: self.nodes.clone(),
            outputs: self
                .outputs
                .iter()
                .map(|(a, n)| (a.clone(), n.clone()))
                .collect(),
        })?)
    }
    /// Validate every local row and its declared ordered parent domains.
    pub fn load(bytes: &[u8]) -> Res<Self> {
        if bytes.len() > LIMIT {
            return Err("oversized model".into());
        }
        let f: File = serde_json::from_slice(bytes)?;
        if f.format != VERSION || f.nodes.len() > 1536 || f.outputs.len() > 1536 {
            return Err("unsupported composition version or budget".into());
        }
        let mut m = Self::new();
        for n in f.nodes {
            if !(1..=8).contains(&n.labels.len()) {
                return Err("label budget".into());
            }
            let output = n.space()?;
            labels(&output)?;
            let names = n.parents.iter().map(String::as_str).collect::<Vec<_>>();
            if m.domains(&names)? != n.domains {
                return Err("parent label mismatch".into());
            }
            if let Some(rows) = &n.rows {
                let mut s = Space::unit();
                for name in names {
                    s = s.times(&m.space(name)?);
                }
                if rows.len() != s.size() || rows.iter().any(|r| r.len() != output.size()) {
                    return Err("invalid row shape".into());
                }
                Arrow::new(&s, &output, &n.law()?)?;
            } else if !n.parents.is_empty() || n.provenance != "input" {
                return Err("invalid input".into());
            }
            m.append(n)?;
        }
        for (alias, node) in f.outputs {
            m.expose(&alias, &node)?;
        }
        Ok(m)
    }
}
