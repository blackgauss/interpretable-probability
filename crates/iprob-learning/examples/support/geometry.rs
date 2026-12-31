use iprob::{Information, Space};

pub(super) type Point = [f64; 2];
pub(super) fn d(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

// Greedy edge coloring packs disjoint two-point equivalences into each
// Information. Shared information gives precisely their transitive closure.
pub(super) fn components<'a>(s: &'a Space, x: &[Point], k: usize) -> Information<'a> {
    let mut matchings: Vec<Vec<usize>> = vec![];
    let mut edges = vec![vec![]; x.len()];
    for (i, &p) in x.iter().enumerate() {
        let mut ids: Vec<_> = (0..x.len()).filter(|&j| i != j).collect();
        ids.sort_by(|&a, &b| d(p, x[a]).total_cmp(&d(p, x[b])));
        let limit = d(p, x[ids[k - 1]]);
        for j in ids.into_iter().take_while(|&j| d(p, x[j]) <= limit) {
            edges[i].push(j);
            edges[j].push(i);
            let place = matchings
                .iter()
                .position(|m| m[i] == i && m[j] == j)
                .unwrap_or_else(|| {
                    matchings.push((0..x.len()).collect());
                    matchings.len() - 1
                });
            matchings[place][i] = j;
            matchings[place][j] = i;
        }
    }
    let mut q = Information::everything(s);
    for m in matchings {
        let part = Information::by(s, |i| m[i].min(i));
        q = q.shared(&part).unwrap();
    }
    // Independent flood fill verifies that the quotient has exactly
    // the connected components, including disconnected noise fragments.
    let mut group = vec![usize::MAX; x.len()];
    for i in 0..x.len() {
        if group[i] != usize::MAX {
            continue;
        }
        let mut pending = vec![i];
        group[i] = i;
        while let Some(v) = pending.pop() {
            for &j in &edges[v] {
                if group[j] == usize::MAX {
                    group[j] = i;
                    pending.push(j)
                }
            }
        }
    }
    assert_eq!(q, Information::by(s, |i| group[i]));
    q
}
