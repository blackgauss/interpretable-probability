//! Bounded local changes to anonymous latent forests. Every returned candidate
//! is a full specification. The previous specification remains usable.
use super::{group, grouped, moments, residual, Rows, Spec};
use std::collections::BTreeSet;

/// Indices refer to the pre-edit specification. Reconnect uses topological
/// order. Delete drops incident edges. Merge retains the lower index.
#[derive(Clone, Debug)]
pub enum Edit {
    Introduce(Vec<usize>),
    Delete(usize),
    Cardinality(usize),
    Split(usize, Vec<usize>),
    Merge(usize, usize),
    Reconnect {
        child: usize,
        parent: Option<usize>,
    },
    Share {
        observation: usize,
        parents: [usize; 2],
    },
    Independent,
}

/// Additional restrictions on an edit, below the library's hard bounds.
#[derive(Clone, Copy)]
pub struct EditBudget {
    pub hidden: usize,
    pub local_cells: usize,
}
impl Default for EditBudget {
    fn default() -> Self {
        Self {
            hidden: 512,
            local_cells: 256,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Revision {
    before: Spec,
    pub after: Spec,
    pub operation: Edit,
    /// Names whose parent names, identity and alphabet survived unchanged.
    /// This permits a warm start only, never reuse of posterior counts.
    pub unchanged: Vec<String>,
}
impl Revision {
    pub fn undo(self) -> Spec {
        self.before
    }
}

impl Spec {
    /// Check domain references, arity, single-parent forest and emission
    /// membership before constructing any finite spaces or tables.
    pub fn validate(&self) -> Result<(), String> {
        self.check_budget(EditBudget::default())
    }
    fn check_budget(&self, b: EditBudget) -> Result<(), String> {
        let h = self.groups.len();
        let d = self.parents.len();
        if !(1..=1024).contains(&d)
            || self.order.len() != d
            || h > b.hidden.min(512)
            || self.edges.len() > h
            || !(2..=4).contains(&self.k)
            || self.label.len() > 4096
        {
            return Err("invalid or excessive shape".into());
        }
        let mut incoming = vec![false; h];
        for &(a, c) in &self.edges {
            if a >= c || c >= h || incoming[c] {
                return Err("expected forward forest edges".into());
            }
            incoming[c] = true;
        }
        if h > 0 && self.k.pow(if self.edges.is_empty() { 1 } else { 2 }) > b.local_cells {
            return Err("hidden table limit".into());
        }
        let mut owner = vec![None; d];
        for (i, g) in self.groups.iter().enumerate() {
            if g.len() > d {
                return Err("group too large".into());
            }
            for &j in g {
                if j >= d || owner[j].replace(i).is_some() {
                    return Err("invalid or duplicate group member".into());
                }
            }
        }
        let mut seen = vec![false; d];
        for &i in &self.order {
            if i >= d || seen[i] {
                return Err("invalid observation order".into());
            }
            let pa = &self.parents[i];
            let max = if h > 0 {
                2
            } else if d <= 8 {
                7
            } else {
                2
            };
            if pa.len() > max
                || 2 * (if h > 0 { self.k } else { 2usize }).pow(pa.len() as u32)
                    > b.local_cells.min(256)
                || pa.iter().collect::<BTreeSet<_>>().len() != pa.len()
            {
                return Err("parent count or local table limit".into());
            }
            if h == 0 {
                if pa.iter().any(|&p| p >= d || !seen[p]) {
                    return Err("non-topological observed edge".into());
                }
            } else if pa.iter().any(|&p| p >= h)
                || owner[i] != (if pa.len() == 1 { Some(pa[0]) } else { None })
            {
                return Err("inconsistent hidden parent".into());
            }
            seen[i] = true;
        }
        Ok(())
    }

    /// Apply one edit atomically. Split creates a new child of the old factor.
    /// All factors in a specification share a state count. Shared emissions
    /// are kept outside the lists of single-parent group members.
    pub fn edit(&self, op: Edit, b: EditBudget) -> Result<Revision, String> {
        self.validate()?;
        let mut z = self.clone();
        let h = z.groups.len();
        let d = z.parents.len();
        let mut stable = h;
        match &op {
            Edit::Independent => {
                z.groups.clear();
                z.edges.clear();
                z.parents.fill(vec![]);
                stable = 0;
            }
            Edit::Cardinality(k) if h > 0 => {
                z.k = *k;
            }
            Edit::Introduce(g) | Edit::Split(_, g) => {
                if h >= b.hidden.min(512)
                    || g.is_empty()
                    || g.len() > d
                    || h == 0 && z.parents.iter().any(|p| !p.is_empty())
                {
                    return Err("need capacity and independent inputs".into());
                }
                let old = if let Edit::Split(i, _) = &op {
                    if *i >= h || z.groups[*i].len() <= g.len() {
                        return Err("invalid split".into());
                    }
                    z.edges.push((*i, h));
                    vec![*i]
                } else {
                    vec![]
                };
                for &x in g {
                    if x >= d || z.parents[x] != old {
                        return Err("invalid edit member".into());
                    }
                    z.parents[x] = vec![h];
                }
                z.groups.push(vec![]);
            }
            Edit::Delete(i) | Edit::Merge(_, i) if *i < h => {
                stable = *i;
                let into = if let Edit::Merge(a, _) = &op {
                    if a >= i {
                        return Err("merge into earlier factor".into());
                    }
                    Some(*a)
                } else {
                    None
                };
                z.groups.remove(*i);
                let rename = |x: usize| {
                    if x == *i {
                        into
                    } else {
                        Some(x - usize::from(x > *i))
                    }
                };
                z.edges = z
                    .edges
                    .iter()
                    .filter_map(|&(a, c)| {
                        if c == *i {
                            return None;
                        }
                        Some((rename(a)?, rename(c)?))
                    })
                    .collect();
                for pa in &mut z.parents {
                    *pa = pa.iter().copied().filter_map(rename).collect();
                    pa.dedup();
                }
            }
            Edit::Reconnect { child, parent } if *child < h => {
                z.edges.retain(|e| e.1 != *child);
                if let Some(a) = parent {
                    z.edges.push((*a, *child))
                }
            }
            Edit::Share {
                observation,
                parents,
            } if *observation < d && h >= 2 => {
                z.parents[*observation] = parents.to_vec();
            }
            _ => return Err("invalid edit index or domain".into()),
        }
        z.groups.fill(vec![]);
        if !z.groups.is_empty() {
            for (x, pa) in z.parents.iter().enumerate() {
                if let [p] = pa.as_slice() {
                    z.groups[*p].push(x)
                }
            }
        }
        z.check_budget(b)?;
        let mut unchanged = vec![];
        if self.k == z.k {
            for i in 0..stable {
                if self.edges.iter().find(|e| e.1 == i) == z.edges.iter().find(|e| e.1 == i) {
                    unchanged.push(format!("h{i}"))
                }
            }
            for i in 0..d {
                if self.parents[i] == z.parents[i] && self.parents[i].iter().all(|&j| j < stable) {
                    unchanged.push(format!("x{i}"))
                }
            }
        }
        Ok(Revision {
            before: self.clone(),
            after: z,
            operation: op,
            unchanged,
        })
    }
}

/// Recompute cross-minors on contracted emission groups. Returns competing
/// global structures, never extra observations. Scores require a fresh joint fit.
pub fn recursive(rows: &Rows, base: &Spec) -> Result<Vec<Spec>, String> {
    base.validate()?;
    let n = base.groups.len();
    if !(4..=32).contains(&n)
        || base.groups.iter().any(Vec::is_empty)
        || base.parents.len() > 128
        || rows.is_empty()
        || rows
            .iter()
            .any(|r| r.len() != base.parents.len() || r.iter().any(|&x| x > 1))
    {
        return Err("expected binary rows and 4–32 nonempty groups on at most 128 columns".into());
    }
    let (r, _) = moments(rows);
    let mut a = vec![vec![0.; n]; n];
    for (i, g) in base.groups.iter().enumerate() {
        for (j, f) in base.groups.iter().enumerate() {
            a[i][j] = g
                .iter()
                .flat_map(|&x| f.iter().map(move |&y| (x, y)))
                .map(|(x, y)| r[x][y].abs())
                .sum::<f64>()
                / (g.len() * f.len()) as f64;
        }
    }
    let mut out = vec![];
    let mut sets = vec![
        ("star", vec![(0..n).collect()]),
        ("contract", group(&a, true)),
    ];
    if n == 4 {
        let mut splits: Vec<_> = (1..4)
            .map(|j| {
                let rest: Vec<_> = (1..4).filter(|&x| x != j).collect();
                (residual(&a, 0, j), vec![vec![0, j], rest])
            })
            .collect();
        splits.sort_by(|x, y| x.0.total_cmp(&y.0));
        for (label, (_, s)) in ["quartet", "alternate1", "alternate2"]
            .into_iter()
            .zip(splits)
        {
            sets.push((label, s))
        }
    }
    let mut seen = BTreeSet::new();
    for (label, mut sets) in sets {
        sets.sort();
        if sets.iter().map(Vec::len).sum::<usize>() != n || !seen.insert(sets.clone()) {
            continue;
        }
        let m = sets.len();
        let upper = grouped(label, &a, sets, base.k);
        let mut z = base.clone();
        z.label = label.into();
        z.groups.splice(0..0, vec![vec![]; m]);
        z.edges = upper.edges;
        for (i, g) in upper.groups.iter().enumerate() {
            for &j in g {
                z.edges.push((i, j + m));
            }
        }
        for p in z.parents.iter_mut().flatten() {
            *p += m;
        }
        z.validate()?;
        out.push(z);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plain;
    #[test]
    fn round_trip() {
        let mut z = plain("initial", 6);
        for op in [
            Edit::Introduce(vec![0, 1, 2, 3]),
            Edit::Split(0, vec![2, 3]),
            Edit::Reconnect {
                child: 1,
                parent: None,
            },
            Edit::Share {
                observation: 4,
                parents: [0, 1],
            },
            Edit::Cardinality(3),
            Edit::Merge(0, 1),
            Edit::Delete(0),
            Edit::Independent,
        ] {
            let change = z.edit(op, EditBudget::default()).unwrap();
            assert_eq!(change.clone().undo(), z);
            z = change.after;
            z.validate().unwrap();
        }
        assert!(z.groups.is_empty());
    }
    #[test]
    fn invalid() {
        let mut z = plain("reordered", 4);
        z.order = vec![3, 0, 2, 1];
        z.parents[0] = vec![3];
        assert!(z.validate().is_ok());
        z.parents[3] = vec![0];
        assert!(z.validate().is_err());
        let b = EditBudget::default();
        let z = plain("start", 4)
            .edit(Edit::Introduce(vec![0, 1]), b)
            .unwrap()
            .after;
        for op in [
            Edit::Cardinality(usize::MAX),
            Edit::Split(0, vec![0, 0]),
            Edit::Introduce(vec![9]),
            Edit::Reconnect {
                child: 0,
                parent: Some(0),
            },
        ] {
            assert!(z.edit(op, b).is_err());
        }
        assert!(z
            .edit(
                Edit::Cardinality(4),
                EditBudget {
                    local_cells: 4,
                    ..b
                }
            )
            .is_err());
        assert!(plain("large", 1025).validate().is_err());
    }
}
