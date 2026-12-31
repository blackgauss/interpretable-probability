#![doc = include_str!("../README.md")]
//! Exact supervised partitions over observed rows. A prediction is the uniform
//! mean of conditional estimates from the learned partitions. Mixture weights
//! describe a randomized predictor, not a posterior on model truth.
//! See README.md for the selection protocol, disclosure and limitations.

use iprob::{rat_zero, Arrow, Information, Rational as Q, Space};
use iprob_train::{
    models::{decision_tree::DecisionTree, Model as Fit},
    parse_rational, rat_usize as r, rationals_value as qs, Data, FitInput, Params,
};
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::BTreeSet;

type Result<T> = std::result::Result<T, String>;
type Rows = [Vec<Q>];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// Number of classes. Targets are consecutive integers from zero.
    Classification(usize),
    Regression,
}

impl Task {
    fn width(self) -> usize {
        match self {
            Self::Classification(k) => k,
            Self::Regression => 1,
        }
    }
    fn check(self) -> Result<()> {
        if matches!(self,Self::Classification(k) if !(2..=1024).contains(&k)) {
            return Err("expected 2..1024 classes".into());
        }
        Ok(())
    }
    fn class(self, y: &Q) -> Result<usize> {
        if self == Self::Regression {
            return Ok(0);
        }
        let j: usize = y
            .numer()
            .try_into()
            .map_err(|_| "negative or oversized label")?;
        if !y.is_integer() || j >= self.width() {
            return Err("class outside declared range".into());
        }
        Ok(j)
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub max_depth: usize,
    pub min_leaf: usize,
    /// Number of feature subsets. One means all features.
    pub trees: usize,
    pub seed: u64,
    /// Maximum absolute excess validation loss to trade for a shallower tree.
    pub tolerance: Q,
    /// Shrink every leaf toward the empirical fit-set mean by this many pseudo-observations.
    pub prior_weight: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_depth: 5,
            min_leaf: 5,
            trees: 1,
            seed: 71,
            tolerance: rat_zero(),
            prior_weight: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct Split {
    feature: usize,
    threshold: Q,
    children: Box<[Node; 2]>,
}

#[derive(Debug, Clone)]
struct Node {
    id: usize,
    n: usize,
    rows: Vec<usize>,
    sum: Vec<Q>,
    prediction: Vec<Q>,
    split: Option<Split>,
}

fn rational(v: &Value) -> Result<Q> {
    parse_rational(v).map_err(|e| e.to_string())
}
fn index(v: &Value) -> Result<usize> {
    v.as_u64()
        .and_then(|i| usize::try_from(i).ok())
        .ok_or("expected nonnegative index".into())
}
fn vector(v: &Value, width: usize) -> Result<Vec<Q>> {
    v.as_array()
        .filter(|a| a.len() == width)
        .ok_or("wrong vector width")?
        .iter()
        .map(rational)
        .collect()
}

impl Node {
    fn empty(k: usize) -> Self {
        Self {
            id: 0,
            n: 0,
            rows: vec![],
            sum: vec![rat_zero(); k],
            prediction: vec![],
            split: None,
        }
    }
    fn topology(t: &Value, cols: &[usize], width: usize, remaining: usize) -> Result<Self> {
        let mut node = Self::empty(width);
        if t.get("leaf").is_none() {
            let left = remaining.checked_sub(1).ok_or("excess tree depth")?;
            node.split = Some(Split {
                feature: *cols.get(index(&t["feature"])?).ok_or("unknown column")?,
                threshold: rational(&t["threshold"])?,
                children: Box::new([
                    Self::topology(&t["left"], cols, width, left)?,
                    Self::topology(&t["right"], cols, width, left)?,
                ]),
            });
        }
        Ok(node)
    }
    fn insert(&mut self, x: &[Q], i: usize) {
        if let Some(s) = &mut self.split {
            s.children[usize::from(x[s.feature] > s.threshold)].insert(x, i);
        } else {
            self.rows.push(i)
        }
    }
    fn compute(&mut self, prior: &[Q], weight: usize) {
        self.n = self.rows.len();
        if let Some(s) = &self.split {
            let [l, h] = s.children.as_ref();
            self.n = l.n + h.n;
            self.sum = l.sum.iter().zip(&h.sum).map(|(a, b)| a + b).collect();
        }
        self.prediction = self
            .sum
            .iter()
            .zip(prior)
            .map(|(a, b)| (a + b * r(weight)) / (r(self.n) + r(weight)))
            .collect();
    }
    fn aggregate(&mut self, task: Task, y: &[Q], prior: &[Q], weight: usize) -> Result<()> {
        if let Some(s) = &mut self.split {
            for child in s.children.iter_mut() {
                child.aggregate(task, y, prior, weight)?
            }
        } else {
            for &i in &self.rows {
                self.sum[task.class(&y[i])?] += if task == Task::Regression {
                    y[i].clone()
                } else {
                    r(1)
                }
            }
        }
        self.compute(prior, weight);
        Ok(())
    }
    fn visit(&self, x: &[Q], depth: usize, mut test: impl FnMut(usize, &Q, bool)) -> &Self {
        let mut node = self;
        for _ in 0..depth {
            let Some(s) = &node.split else { break };
            let gt = x[s.feature] > s.threshold;
            test(s.feature, &s.threshold, gt);
            node = &s.children[usize::from(gt)];
        }
        node
    }
    fn collect(self, into: &mut Vec<usize>) {
        if let Some(s) = self.split {
            for child in *s.children {
                child.collect(into)
            }
        } else {
            into.extend(self.rows)
        }
    }
    fn prune(&mut self, depth: usize, next: &mut usize) {
        if depth == 0 {
            if let Some(s) = self.split.take() {
                for child in *s.children {
                    child.collect(&mut self.rows)
                }
                self.rows.sort_unstable();
            }
        }
        if let Some(s) = &mut self.split {
            for child in s.children.iter_mut() {
                child.prune(depth - 1, next)
            }
        } else {
            self.id = *next;
            *next += 1
        }
    }
    fn encode(&self) -> Value {
        match &self.split {
            Some(s) => {
                json!({"feature":s.feature,"threshold":s.threshold.to_string(),"left":s.children[0].encode(),"right":s.children[1].encode()})
            }
            None => {
                json!({"leaf":self.id,"rows":self.rows,"sum":qs(&self.sum),"prediction":qs(&self.prediction)})
            }
        }
    }
    fn evidence(
        &mut self,
        t: &Value,
        task: Task,
        prior: &[Q],
        weight: usize,
        seen: &mut BTreeSet<usize>,
    ) -> Result<()> {
        if let Some(s) = &mut self.split {
            for (j, key) in ["left", "right"].iter().enumerate() {
                s.children[j].evidence(&t[*key], task, prior, weight, seen)?
            }
        } else {
            if t.get("feature").is_some() || index(&t["leaf"])? != self.id {
                return Err("invalid leaf".into());
            }
            self.rows = serde_json::from_value(t["rows"].clone()).map_err(|e| e.to_string())?;
            if self.rows.is_empty() || self.rows.iter().any(|&i| !seen.insert(i)) {
                return Err("missing or duplicate support".into());
            }
            self.sum = vector(&t["sum"], task.width())?;
            if task != Task::Regression
                && (self.sum.iter().any(|q| !q.is_integer() || q < &rat_zero())
                    || self.sum.iter().sum::<Q>() != r(self.rows.len()))
            {
                return Err("invalid empirical counts".into());
            }
        }
        self.compute(prior, weight);
        if self.split.is_none() && vector(&t["prediction"], task.width())? != self.prediction {
            return Err("prediction conflicts with support".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    names: Vec<String>,
    task: Task,
    trees: Vec<Node>,
    prior: Vec<Q>,
    weight: usize,
    depth: usize,
    history: Vec<Q>,
}

fn check_names(names: &[String]) -> Result<()> {
    if names.is_empty()
        || names.iter().any(String::is_empty)
        || names.iter().collect::<BTreeSet<_>>().len() != names.len()
    {
        return Err("expected unique nonempty column names".into());
    }
    Ok(())
}
fn check_data(x: &Rows, y: &[Q], task: Task, p: usize) -> Result<()> {
    if x.is_empty() || x.len() != y.len() || x.iter().any(|row| row.len() != p) {
        return Err("inconsistent or empty rows".into());
    }
    for v in y {
        task.class(v)?;
    }
    Ok(())
}

impl Model {
    /// Fit on x and y only. Validation chooses a common depth, with exact ties going to simpler models.
    pub fn fit(
        names: Vec<String>,
        x: &Rows,
        y: &[Q],
        validation: Option<(&Rows, &[Q])>,
        task: Task,
        config: Config,
    ) -> Result<Self> {
        check_names(&names)?;
        task.check()?;
        check_data(x, y, task, names.len())?;
        if let Some((v, l)) = validation {
            check_data(v, l, task, names.len())?
        }
        let k = task.width();
        let passes = if k > 2 { k } else { 1 };
        if config.trees == 0
            || config.trees > 1024 / passes
            || config.max_depth > 32
            || config.min_leaf == 0
            || config.tolerance < rat_zero()
        {
            return Err("invalid budget (depth <= 32, 1..1024 total trees, positive leaf size, nonnegative tolerance)".into());
        }
        let mut prior = vec![rat_zero(); k];
        for v in y {
            prior[task.class(v)?] += if k == 1 { v.clone() } else { r(1) }
        }
        for a in &mut prior {
            *a /= r(x.len())
        }
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
        let mut trees = vec![];
        for _ in 0..config.trees {
            let mut cols: Vec<_> = (0..names.len()).collect();
            if config.trees > 1 {
                cols.shuffle(&mut rng);
                cols.truncate(names.len().div_ceil(2))
            }
            let data: Vec<Vec<Q>> = x
                .iter()
                .map(|a| cols.iter().map(|&j| a[j].clone()).collect())
                .collect();
            let mut input = FitInput {
                train: Data::Rows { x: data, y: vec![] },
                validation: None,
            };
            for class in 0..passes {
                let target = if k <= 2 {
                    y.to_vec()
                } else {
                    y.iter().map(|q| r(usize::from(q == &r(class)))).collect()
                };
                let Data::Rows { y: labels, .. } = &mut input.train else {
                    unreachable!()
                };
                *labels = target;
                let params = Params::DecisionTree {
                    max_depth: config.max_depth,
                    min_leaf: config.min_leaf,
                };
                let fitted = DecisionTree::fit(&params, &input).map_err(|e| e.to_string())?;
                let mut root = Node::topology(&fitted.structure(), &cols, k, config.max_depth)?;
                for (i, row) in x.iter().enumerate() {
                    root.insert(row, i)
                }
                root.aggregate(task, y, &prior, config.prior_weight)?;
                trees.push(root);
            }
        }
        let mut m = Self {
            names,
            task,
            trees,
            prior,
            weight: config.prior_weight,
            depth: config.max_depth,
            history: vec![],
        };
        if let Some((v, l)) = validation {
            for d in 0..=config.max_depth {
                let mut losses = Vec::with_capacity(v.len());
                for (row, t) in v.iter().zip(l) {
                    let class = task.class(t)?;
                    let mut loss = rat_zero();
                    for (j, p) in m.at_depth(row, d).iter().enumerate() {
                        let err = if k == 1 {
                            p - t
                        } else {
                            p - r(usize::from(j == class))
                        };
                        loss += &err * &err;
                    }
                    losses.push(loss);
                }
                // Balanced summation avoids adding each term to a progressively
                // larger denominator. It never changes rational arithmetic.
                while losses.len() > 1 {
                    losses = losses.chunks(2).map(|chunk| chunk.iter().sum()).collect();
                }
                m.history.push(losses.pop().unwrap() / r(v.len()));
            }
            let limit = m.history.iter().min().unwrap() + config.tolerance;
            m.depth = m.history.iter().position(|q| q <= &limit).unwrap();
        }
        for tree in &mut m.trees {
            tree.prune(m.depth, &mut 0)
        }
        Ok(m)
    }
    fn at_depth(&self, row: &[Q], depth: usize) -> Vec<Q> {
        let mut a = vec![rat_zero(); self.task.width()];
        for tree in &self.trees {
            for (sum, y) in a
                .iter_mut()
                .zip(&tree.visit(row, depth, |_, _, _| {}).prediction)
            {
                *sum += y
            }
        }
        for p in &mut a {
            *p /= r(self.trees.len())
        }
        a
    }
    fn check(&self, row: &[Q]) -> Result<()> {
        if row.len() != self.names.len() {
            return Err("wrong number of features".into());
        }
        Ok(())
    }
    /// Probability vector ordered by class index, or a singleton mean.
    pub fn predict(&self, row: &[Q]) -> Result<Vec<Q>> {
        self.check(row)?;
        Ok(self.at_depth(row, self.depth))
    }
    /// Reuse split prefixes and their pooled statistics without refitting.
    pub fn simplified(&self, depth: usize) -> Result<Self> {
        if depth > self.depth {
            return Err("requested depth exceeds fitted depth".into());
        }
        let mut out = self.clone();
        out.depth = depth;
        for tree in &mut out.trees {
            tree.prune(depth, &mut 0)
        }
        Ok(out)
    }
    /// The estimates before averaging. Distinct components may share rows.
    pub fn alternatives(&self, row: &[Q]) -> Result<Vec<Vec<Q>>> {
        self.check(row)?;
        Ok(self
            .trees
            .iter()
            .map(|t| t.visit(row, self.depth, |_, _, _| {}).prediction.clone())
            .collect())
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn task(&self) -> Task {
        self.task
    }
    /// Each leaf id is local to one tree. Their tuple identifies a joint observational group.
    pub fn assignments(&self, row: &[Q]) -> Result<Vec<usize>> {
        self.check(row)?;
        Ok(self
            .trees
            .iter()
            .map(|t| t.visit(row, self.depth, |_, _, _| {}).id)
            .collect())
    }
    pub fn information<'a>(&self, space: &'a Space, rows: &Rows) -> Result<Information<'a>> {
        if rows.len() != space.size() {
            return Err("one observation required per point".into());
        }
        let keys = rows
            .iter()
            .map(|a| self.assignments(a))
            .collect::<Result<Vec<_>>>()?;
        Ok(Information::by(space, |i| &keys[i]))
    }
    /// Finite conditional law on supplied observations, available for classification.
    pub fn arrow(&self, space: &Space, rows: &Rows) -> Result<Arrow> {
        if self.task == Task::Regression || rows.len() != space.size() {
            return Err("expected one row per point and a classification model".into());
        }
        let laws = rows
            .iter()
            .map(|x| self.predict(x))
            .collect::<Result<Vec<_>>>()?;
        let classes = Space::numbered("class", self.task.width()).map_err(|e| e.to_string())?;
        Arrow::new(space, &classes, &laws).map_err(|e| e.to_string())
    }
    pub fn explain(&self, row: &[Q]) -> Result<Value> {
        self.check(row)?;
        let components:Vec<_>=self.trees.iter().map(|t|{
            let mut path=vec![];
            let leaf=t.visit(row,self.depth,|j,h,gt|path.push(json!({"feature":self.names[j],"column":j,"value":row[j].to_string(),"operator":if gt{">"}else{"<="},"threshold":h.to_string()})));
            json!({"path":path,"leaf":leaf.id,"rows":leaf.rows,"n":leaf.n,"sum":qs(&leaf.sum),"prediction":qs(&leaf.prediction),"excluded":t.n-leaf.n})
        }).collect();
        Ok(
            json!({"components":components,"weight":(r(1)/r(self.trees.len())).to_string(),"prior":qs(&self.prior),"prior_weight":self.weight,"prediction":qs(&self.predict(row)?)}),
        )
    }
    pub fn summary(&self) -> Value {
        fn leaves(n: &Node) -> usize {
            n.split
                .as_ref()
                .map_or(1, |s| s.children.iter().map(leaves).sum())
        }
        json!({"depth":self.depth,"trees":self.trees.len(),"leaves":self.trees.iter().map(leaves).sum::<usize>(),"training_rows":self.trees[0].n,"history":qs(&self.history),"prior":qs(&self.prior),"prior_weight":self.weight})
    }
    pub fn to_value(&self) -> Value {
        let mut v = self.summary();
        v["format"] = json!("iprob-learning/1");
        v["names"] = json!(self.names);
        v["outputs"] = json!(self.task.width());
        v["trees"] = Value::Array(self.trees.iter().map(Node::encode).collect());
        v
    }
    /// Check internal shape, evidence coverage, leaf rates and priors.
    /// This cannot certify provenance without the original training rows.
    pub fn from_value(v: &Value) -> Result<Self> {
        if v["format"] != "iprob-learning/1" {
            return Err("unknown model format".into());
        }
        let names: Vec<String> =
            serde_json::from_value(v["names"].clone()).map_err(|e| e.to_string())?;
        check_names(&names)?;
        let k = index(&v["outputs"])?;
        let task = if k == 1 {
            Task::Regression
        } else {
            Task::Classification(k)
        };
        task.check()?;
        let depth = index(&v["depth"])?;
        if depth > 32 {
            return Err("depth exceeds limit".into());
        }
        let weight = index(&v["prior_weight"])?;
        let prior = vector(&v["prior"], k)?;
        let history = v["history"]
            .as_array()
            .ok_or("missing history")?
            .iter()
            .map(rational)
            .collect::<Result<Vec<_>>>()?;
        if history.len() > 33
            || (!history.is_empty() && history.len() <= depth)
            || history.iter().any(|x| x < &rat_zero())
        {
            return Err("invalid history".into());
        }
        let n = index(&v["training_rows"])?;
        let mut trees = vec![];
        let cols: Vec<_> = (0..names.len()).collect();
        let mut leaves = 0;
        for t in v["trees"]
            .as_array()
            .filter(|a| (1..=1024).contains(&a.len()))
            .ok_or("invalid tree count")?
        {
            let mut node = Node::topology(t, &cols, k, depth)?;
            let mut count = 0;
            node.prune(depth, &mut count);
            leaves += count;
            let mut seen = BTreeSet::new();
            node.evidence(t, task, &prior, weight, &mut seen)?;
            if seen.len() != n || seen.last().is_none_or(|i| *i >= n) || node.prediction != prior {
                return Err("invalid row coverage or prior".into());
            }
            trees.push(node)
        }
        if leaves != index(&v["leaves"])? {
            return Err("invalid leaf count".into());
        }
        Ok(Self {
            names,
            task,
            trees,
            prior,
            weight,
            depth,
            history,
        })
    }
}
