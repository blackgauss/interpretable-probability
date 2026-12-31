//! Sparse Euclidean neighbor proposals. All distances and edge costs are f64.
//! Edges are undirected, sorted by endpoint, and keep both neighborhood ranks.
use serde::{Deserialize, Serialize};
type Result<T> = std::result::Result<T, String>;
type Rows = [Vec<f64>];
type Neighbors = Vec<(f64, usize)>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub distance: f64,
    /// First neighborhood size at which either endpoint selects the other.
    pub rank: usize,
    /// Size for reciprocal selection, or k+1 if outside cached range.
    pub mutual: usize,
    /// Length normalized by the geometric mean of the two k-radii.
    pub local: f64,
    /// Normalized length penalized for transverse travel.
    pub directional: f64,
    /// Normalized length penalized for an empty central lens.
    pub gap: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Geometry {
    pub edges: Vec<Edge>,
    pub radii: Vec<f64>,
    /// Number of distance evaluations during search.
    pub checks: usize,
    /// Leading local covariance axes. Empty for dissimilarity input.
    pub tangents: Vec<Vec<f64>>,
}

fn validate(x: &Rows, p: usize) -> Result<()> {
    if x.is_empty()
        || p == 0
        || x.iter()
            .any(|row| row.len() != p || row.iter().any(|v| !v.is_finite() || v.abs() > 1e130))
    {
        return Err(
            "expected nonempty rectangular coordinates, finite with magnitude <= 1e130".into(),
        );
    }
    Ok(())
}
fn budget(n: usize, k: usize, checks: usize) -> Result<()> {
    if k == 0 || k >= n || k > 128 {
        return Err("expected 1 <= k <= 128 and k < number of rows".into());
    }
    if n.saturating_mul(k) > checks || n.saturating_mul(k) > 8_000_000 {
        return Err(
            "requested neighborhoods exceed distance budget or eight million directed edges".into(),
        );
    }
    Ok(())
}
fn squared(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

// A balanced kd index laid out in-order. No bounding boxes or dense row pairs.
fn index(x: &Rows, ids: &mut [usize], depth: usize) {
    if ids.len() < 2 {
        return;
    }
    let axis = depth % x[0].len();
    let (left, _, right) = ids.select_nth_unstable_by(ids.len() / 2, |&i, &j| {
        x[i][axis].total_cmp(&x[j][axis]).then(i.cmp(&j))
    });
    index(x, left, depth + 1);
    index(x, right, depth + 1);
}
struct Search<'a> {
    x: &'a Rows,
    remaining: usize,
    k: usize,
    ties: bool,
}
impl Search<'_> {
    fn visit(
        &mut self,
        ids: &[usize],
        depth: usize,
        q: &[f64],
        skip: Option<usize>,
        best: &mut Neighbors,
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let (left, rest) = ids.split_at(ids.len() / 2);
        let (&j, right) = rest.split_first().unwrap();
        let axis = depth % q.len();
        let delta = q[axis] - self.x[j][axis];
        if Some(j) != skip {
            self.remaining = self
                .remaining
                .checked_sub(1)
                .ok_or("neighbor search exceeded distance budget")?;
            let d = squared(q, &self.x[j]);
            offer(best, (d, j), self.k, self.ties)?;
        }
        let (near, far) = if delta <= 0.0 {
            (left, right)
        } else {
            (right, left)
        };
        self.visit(near, depth + 1, q, skip, best)?;
        if best.len() < self.k || delta * delta <= best[self.k - 1].0 {
            self.visit(far, depth + 1, q, skip, best)?;
        }
        Ok(())
    }
}
fn offer(best: &mut Neighbors, pair: (f64, usize), k: usize, ties: bool) -> Result<()> {
    if best.len() >= k && pair.0 > best[k - 1].0 {
        return Ok(());
    }
    let at = best.partition_point(|item| item < &pair);
    best.insert(at, pair);
    if best.len() > k {
        let end = if ties {
            best.partition_point(|v| v.0 <= best[k - 1].0)
        } else {
            k
        };
        best.truncate(end);
        if end > 4096 {
            return Err("too many tied neighbors during search (4096 limit)".into());
        }
    }
    Ok(())
}

/// Nearest training observation for each query, ties broken by training index.
/// This gives an explicit extension rule, not evidence that a point is in support.
pub fn nearest(points: &Rows, queries: &Rows, max_checks: usize) -> Result<Vec<(usize, f64)>> {
    let p = points.first().map_or(0, Vec::len);
    validate(points, p)?;
    if queries.is_empty() {
        return Ok(vec![]);
    }
    validate(queries, p)?;
    let mut ids: Vec<_> = (0..points.len()).collect();
    index(points, &mut ids, 0);
    let mut search = Search {
        x: points,
        remaining: max_checks,
        k: 1,
        ties: false,
    };
    let mut best = Vec::new();
    queries
        .iter()
        .map(|q| {
            best.clear();
            search.visit(&ids, 0, q, None, &mut best)?;
            Ok((best[0].1, best[0].0.sqrt()))
        })
        .collect()
}

/// Search in input coordinates. All tied neighbors at the kth squared distance
/// are included, subject to the explicit sparsity limits.
pub fn build(points: &Rows, k: usize, max_checks: usize) -> Result<Geometry> {
    let n = points.len();
    budget(n, k, max_checks)?;
    validate(points, points[0].len())?;
    let mut ids: Vec<_> = (0..n).collect();
    index(points, &mut ids, 0);
    let mut search = Search {
        x: points,
        remaining: max_checks,
        k,
        ties: true,
    };
    let mut lists = Vec::with_capacity(n);
    let mut space = (4 * n * k).min(8_000_000);
    for (i, q) in points.iter().enumerate() {
        let mut best = Vec::with_capacity(k + 1);
        search.visit(&ids, 0, q, Some(i), &mut best)?;
        space = space
            .checked_sub(best.len())
            .ok_or("ties exceed sparse edge budget")?;
        for v in &mut best {
            v.0 = v.0.sqrt();
        }
        lists.push(best);
    }
    finish(lists, k, max_checks - search.remaining, Some(points))
}

/// Symmetric nonnegative dissimilarities. The diagonal must be zero. This
/// adapter scans the supplied matrix without assuming the triangle inequality.
pub fn from_distances(dist: &Rows, k: usize, max_checks: usize) -> Result<Geometry> {
    let n = dist.len();
    budget(n, k, max_checks)?;
    if n.saturating_mul(n) > max_checks || dist.iter().any(|row| row.len() != n) {
        return Err("expected square matrix within distance budget".into());
    }
    let mut lists = Vec::with_capacity(n);
    let mut space = (4 * n * k).min(8_000_000);
    for (i, row) in dist.iter().enumerate() {
        let mut best = Vec::with_capacity(k + 1);
        for (j, &d) in row.iter().enumerate() {
            if !d.is_finite() || d < 0.0 || d != dist[j][i] || (i == j && d != 0.0) {
                return Err(
                    "expected symmetric finite nonnegative dissimilarities with zero diagonal"
                        .into(),
                );
            }
            if i != j {
                offer(&mut best, (d, j), k, true)?
            }
        }
        space = space
            .checked_sub(best.len())
            .ok_or("ties exceed sparse edge budget")?;
        lists.push(best);
    }
    finish(lists, k, n * n, None)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Multiply by centered local covariance implicitly. Bound work in wide tables
// by avoiding even a single p by p covariance matrix.
fn axis(points: &Rows, i: usize, list: &Neighbors) -> (Vec<f64>, f64) {
    let p = points[i].len();
    let mut mean = vec![0.; p];
    let mut ids = vec![i];
    ids.extend(list.iter().take(8).map(|v| v.1));
    for &j in &ids {
        for (a, b) in mean.iter_mut().zip(&points[j]) {
            *a += b / ids.len() as f64
        }
    }
    let mut v = vec![0.; p];
    let mut trace = 0.;
    let mut longest = 0.;
    for &j in &ids {
        let norm = squared(&points[j], &mean);
        trace += norm;
        if norm > longest {
            longest = norm;
            for l in 0..p {
                v[l] = (points[j][l] - mean[l]) / norm.sqrt()
            }
        }
    }
    if trace == 0. || list[0].0 == 0. && list[list.len().min(8) - 1].0 == 0. {
        return (vec![0.; p], 0.);
    }
    let mut next = vec![0.; p];
    let mut explained = 0.;
    for _ in 0..6 {
        next.fill(0.);
        for &j in &ids {
            let proj: f64 = points[j]
                .iter()
                .zip(&mean)
                .zip(&v)
                .map(|((x, m), a)| (x - m) * a)
                .sum();
            for l in 0..p {
                next[l] += proj * (points[j][l] - mean[l]) / trace
            }
        }
        explained = dot(&next, &v);
        let norm = dot(&next, &next).sqrt();
        if norm == 0. {
            break;
        }
        for l in 0..p {
            v[l] = next[l] / norm
        }
    }
    (v, ((explained - 0.55) / 0.45).clamp(0., 1.))
}
fn finish(lists: Vec<Neighbors>, k: usize, checks: usize, x: Option<&Rows>) -> Result<Geometry> {
    let radii: Vec<_> = lists.iter().map(|a| a[k - 1].0).collect();
    let (tangents, confidence): (Vec<Vec<f64>>, Vec<f64>) = if let Some(points) = x {
        lists
            .iter()
            .enumerate()
            .map(|(i, row)| axis(points, i, row))
            .unzip()
    } else {
        (Vec::new(), Vec::new())
    };
    // Look up reciprocal ranks and common neighbors by merging sorted postings.
    let postings: Vec<_> = lists
        .into_iter()
        .map(|list| {
            let mut rank = 0;
            let mut last = -1.;
            let mut row: Vec<_> = list
                .into_iter()
                .enumerate()
                .map(|(j, (d, b))| {
                    if d != last {
                        rank = j + 1;
                        last = d;
                    }
                    (b, d, rank)
                })
                .collect();
            row.sort_unstable_by_key(|v| v.0);
            row
        })
        .collect();
    let mut edges = Vec::with_capacity(k * postings.len() / 2);
    let mut scans = 250_000_000usize;
    for (i, src) in postings.iter().enumerate() {
        for &(j, d, r) in src {
            let dst = &postings[j];
            let rev = dst
                .binary_search_by_key(&i, |v| v.0)
                .ok()
                .map_or(k + 1, |b| dst[b].2);
            if rev <= k && j < i {
                continue;
            }
            let (a, b) = (i.min(j), i.max(j));
            let scale = radii[a].sqrt() * radii[b].sqrt();
            let local = if d == 0. {
                0.
            } else if scale > 0. {
                d / scale
            } else {
                d / radii[a].max(radii[b])
            };
            scans = scans
                .checked_sub(src.len() + dst.len())
                .ok_or("lens comparison budget exceeded")?;
            let mut lens = d;
            let (mut u, mut v) = (0, 0);
            while u < src.len() && v < dst.len() {
                let (l, h) = (src[u], dst[v]);
                if l.0 == h.0 {
                    lens = lens.min(l.1.max(h.1))
                }
                u += usize::from(l.0 <= h.0);
                v += usize::from(l.0 >= h.0);
            }
            let gap = if d > 0. {
                local * (1. + 2. * ((lens / d - 0.6) / 0.4).clamp(0., 1.))
            } else {
                0.
            };
            let directional = if let Some(points) = x.filter(|_| d > 0.) {
                let transverse = |id: usize| {
                    let alignment: f64 = points[a]
                        .iter()
                        .zip(&points[b])
                        .zip(&tangents[id])
                        .map(|((p, q), v)| (p - q) * v / d)
                        .sum();
                    confidence[id] * (1. - alignment * alignment).clamp(0., 1.)
                };
                local * (1. + 2. * (transverse(a) + transverse(b)))
            } else {
                local
            };
            if !gap.is_finite() || !directional.is_finite() {
                return Err("nonfinite edge cost, rescale input".into());
            }
            edges.push(Edge {
                a,
                b,
                distance: d,
                rank: r.min(rev),
                mutual: r.max(rev),
                local,
                directional,
                gap,
            });
        }
    }
    edges.sort_unstable_by_key(|e| (e.a, e.b));
    Ok(Geometry {
        edges,
        radii,
        checks,
        tangents,
    })
}
