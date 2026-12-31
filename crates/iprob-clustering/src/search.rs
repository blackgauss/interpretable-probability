use super::*;
use iprob_symmetry::Partition;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Merge {
    pub edge: usize,
    pub cost: f64,
    pub smaller: usize,
}

fn forest(n: usize, edges: &[Edge], cost: &[f64]) -> Vec<Merge> {
    let mut order: Vec<_> = (0..edges.len()).collect();
    order.sort_unstable_by(|&a, &b| cost[a].total_cmp(&cost[b]).then(a.cmp(&b)));
    let mut size = vec![1usize; n];
    let mut joins = Vec::with_capacity(n - 1);
    Partition::joining_with(
        n,
        order.iter().map(|&i| (edges[i].a, edges[i].b)),
        |j, a, b| {
            let edge = order[j];
            joins.push(Merge {
                edge,
                cost: cost[edge],
                smaller: size[a].min(size[b]),
            });
            size[a.min(b)] = size[a] + size[b];
        },
    )
    .expect("validated geometry");
    joins
}

pub(crate) fn retained(m: &Merge, minimum: usize, cut: Option<f64>) -> bool {
    m.smaller < minimum || cut.is_none_or(|c| m.cost < c)
}

pub(crate) fn partition(
    n: usize,
    edges: &[Edge],
    tree: &[Merge],
    minimum: usize,
    cut: Option<f64>,
) -> Partition {
    Partition::joining(
        n,
        tree.iter().filter(|m| retained(m, minimum, cut)).map(|m| {
            let e = edges[m.edge];
            (e.a, e.b)
        }),
    )
    .expect("validated edge indices")
}

fn contact(labels: &[usize], groups: usize, edges: &[Edge]) -> f64 {
    let mut sizes = vec![0f64; groups];
    for &i in labels {
        sizes[i] += 1.
    }
    let mut cross = vec![0.; groups];
    for e in edges {
        let (a, b) = (labels[e.a], labels[e.b]);
        if a != b && e.rank <= 6 {
            let w = 1. / (e.rank as f64).sqrt();
            cross[a] += w;
            cross[b] += w;
        }
    }
    sizes
        .iter()
        .zip(cross)
        .map(|(n, c)| c / n.sqrt())
        .fold(0., f64::max)
}
pub(crate) fn discover(
    points: &[Vec<f64>],
    g: &Geometry,
    cfg: &Config,
    mass: &[f64],
) -> (Vec<Candidate>, Vec<Family>) {
    let n = g.radii.len();
    let min = cfg.minimum(n);
    let mut proposals = vec![Candidate::one(n)];
    let mut families = vec![];
    let mut costs = vec![];
    for (name, f) in [
        ("distance", (|e: &Edge| e.distance) as fn(&Edge) -> f64),
        ("neighbors", |e| e.rank as f64),
        ("mutual", |e| e.mutual as f64),
        ("density", |e| e.local),
        ("direction", |e| e.directional),
        ("gap", |e| e.gap),
    ] {
        costs.push((name, g.edges.iter().map(f).collect::<Vec<_>>()));
    }
    if !points.is_empty() && points[0].len() == 2 && cfg.ridge {
        costs.push(("ridge", super::ridge::costs(points, g)));
    }
    // Compare every cut against one common metric. For planar data we
    // estimate a local curve. Else use ambient distances.
    let metric = if costs.last().unwrap().0 == "ridge" {
        &costs.last().unwrap().1
    } else {
        &costs[0].1
    };
    let mut lengths = vec![vec![]; n];
    for e in &g.edges {
        lengths[e.a].push(e.distance);
        lengths[e.b].push(e.distance)
    }
    let mut scale: Vec<_> = lengths
        .into_iter()
        .map(|mut row| {
            row.sort_unstable_by(f64::total_cmp);
            row[5.min(row.len() - 1)]
        })
        .collect();
    scale.sort_unstable_by(f64::total_cmp);
    let bandwidth = scale[n / 2].max(1e-140);
    let reference = forest(n, &g.edges, metric);
    for (name, cost) in costs {
        let joins = forest(n, &g.edges, &cost);
        let mut cuts = vec![None];
        for m in joins.iter().rev().filter(|m| m.smaller >= min) {
            if cuts.last() != Some(&Some(m.cost)) {
                cuts.push(Some(m.cost))
            }
            if cuts.len() >= cfg.scales {
                break;
            }
        }
        let index = families.len();
        for cut in cuts {
            let p = partition(n, &g.edges, &joins, min, cut);
            let count = p.blocks();
            if count < 2 || count > cfg.scales {
                continue;
            }
            let labels = p.ids().to_vec();
            let boundary = contact(&labels, count, &g.edges);
            let mut sizes = vec![0f64; count];
            for (&a, &w) in labels.iter().zip(mass) {
                sizes[a] += w
            }
            let diversity = 1. - sizes.iter().map(|v| v * v).sum::<f64>();
            let margin = reference
                .iter()
                .find(|join| {
                    let e = g.edges[join.edge];
                    labels[e.a] != labels[e.b]
                })
                .map_or(1., |m| (m.cost / (2. * bandwidth)).min(1.));
            // Penalize thin fragments and long, heavily crossed boundaries.
            let penalty = if sizes.iter().any(|&v| v < 0.04) {
                1.
            } else {
                0.
            };
            let score =
                diversity * margin - 0.25 * boundary - 0.04 * (count as f64 - 2.) - 0.12 - penalty;
            proposals.push(Candidate {
                name: format!("{name}-{count}"),
                labels,
                groups: count,
                score,
                boundary,
                margin,
                diversity,
                weight: String::new(),
                family: Some(index),
                cut,
            });
        }
        families.push(Family {
            name: name.to_string(),
            joins,
        });
    }
    (proposals, families)
}
