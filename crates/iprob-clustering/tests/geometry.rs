use iprob_clustering::geometry::{build, from_distances, nearest};

fn distances(x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    x.iter()
        .map(|a| {
            x.iter()
                .map(|b| {
                    a.iter()
                        .zip(b)
                        .map(|(u, v)| (u - v).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect()
        })
        .collect()
}

#[test]
fn exhaustive_ties_duplicates_and_reciprocity() {
    for code in 0..1024usize {
        let x: Vec<_> = (0..5)
            .map(|i| {
                vec![
                    ((code >> (2 * i)) & 1) as f64,
                    ((code >> (2 * i + 1)) & 1) as f64,
                ]
            })
            .collect();
        let d = distances(&x);
        for k in 1..5 {
            let g = build(&x, k, 25).unwrap();
            let matrix = from_distances(&d, k, 25).unwrap();
            assert_eq!(g.radii, matrix.radii);
            assert_eq!(g.edges.len(), matrix.edges.len());
            let mut edges = g.edges.iter().zip(&matrix.edges);
            for i in 0..5 {
                for j in i + 1..5 {
                    let rank = |a: usize| {
                        d[a].iter()
                            .enumerate()
                            .filter(|&(q, v)| q != a && *v < d[i][j])
                            .count()
                            + 1
                    };
                    let r = rank(i).min(rank(j));
                    if r <= k {
                        let (e, f) = edges.next().unwrap();
                        assert_eq!(
                            (e.a, e.b, e.rank, e.mutual),
                            (i, j, r, rank(i).max(rank(j)).min(k + 1))
                        );
                        assert_eq!((e.a, e.b, e.gap, e.local), (f.a, f.b, f.gap, f.local));
                        assert!(e.local.is_finite());
                    }
                }
            }
            assert!(edges.next().is_none());
        }
        let near = nearest(&x, &x, 25).unwrap();
        for (i, (j, distance)) in near.into_iter().enumerate() {
            assert_eq!(j, x.iter().position(|p| p == &x[i]).unwrap());
            assert_eq!(distance, 0.);
        }
    }
}

#[test]
fn safeguards_and_geometry() {
    let x: Vec<_> = (0..20).map(|i| vec![i as f64, 0.]).collect();
    assert!(build(&x, 2, 1).is_err());
    assert!(build(&x, 20, 1000).is_err());
    assert!(build(&[vec![0.], vec![f64::NAN]], 1, 4).is_err());
    assert!(from_distances(&[vec![0., 1.], vec![2., 0.]], 1, 4).is_err());
    assert!(build(&vec![vec![0.]; 20], 2, 400).is_err());
    let g = build(&x, 6, 400).unwrap();
    assert!(g.tangents.iter().all(|v| v[0].abs() == 1.));
    for e in g.edges {
        assert_eq!(e.local, e.directional);
        if e.distance == 1. {
            assert_eq!(e.gap, 3. * e.local)
        }
        if e.distance == 2. {
            assert_eq!(e.gap, e.local)
        }
    }
    assert_eq!(nearest(&x, &[vec![5.5, 0.]], 20).unwrap(), [(5, 0.5)]);
}

#[test]
fn transverse_edges_cost_more_between_parallel_lines() {
    let x: Vec<_> = (0..42)
        .map(|i| vec![(i % 21) as f64, (i / 21) as f64 * 6.])
        .collect();
    let g = build(&x, 16, 42 * 42).unwrap();
    let along = g.edges.iter().find(|e| (e.a, e.b) == (10, 16)).unwrap();
    let across = g.edges.iter().find(|e| (e.a, e.b) == (10, 31)).unwrap();
    assert_eq!(along.distance, across.distance);
    assert!(across.directional > 4. * along.directional);
    assert!(across.gap > 2. * along.gap);
}

#[test]
fn sparse_search_matches_dense_in_various_dimensions() {
    use rand::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(82);
    for p in [1, 2, 5, 32] {
        let x: Vec<Vec<_>> = (0..120)
            .map(|_| (0..p).map(|_| rng.random::<f64>()).collect())
            .collect();
        let g = build(&x, 9, 14400).unwrap();
        let dense = from_distances(&distances(&x), 9, 14400).unwrap();
        assert_eq!(g.radii, dense.radii);
        assert_eq!(g.edges.len(), dense.edges.len());
        for (e, f) in g.edges.iter().zip(dense.edges) {
            assert_eq!(
                Edge {
                    directional: e.local,
                    ..*e
                },
                f
            );
        }
        let near = nearest(&x[..100], &x[100..], 2000).unwrap();
        for (q, (j, d)) in x[100..].iter().zip(near) {
            let exact = x[..100]
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let d: f64 = q.iter().zip(x).map(|(a, b)| (a - b) * (a - b)).sum();
                    (d.sqrt(), i)
                })
                .min_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap();
            assert_eq!((d, j), exact);
        }
    }
}
use iprob_clustering::geometry::Edge;
