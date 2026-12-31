# How the sparse geometry proposals work

[Implementation](../../crates/iprob-clustering/src/geometry.rs) · [Independent checks](../../crates/iprob-clustering/tests/geometry.rs)

The earlier [transfer experiment](../../crates/iprob-learning/examples/transfer.md) kept all edges within each point's kth neighbor distance. Its graph at six neighbors recovered two clean spiral arms. At twelve neighbors a single cross-arm shortcut was enough to join them. We preserve that union graph, store the reciprocal neighborhood size as well, and attach three alternative lengths to the same edges. No proposal uses a center, arm count, angular coordinate or labels.

## From points to edges

Use `geometry::build(&points, k, max_checks)` on coordinates in comparable units. Distance is Euclidean, so feature scale matters. The balanced k-d index recursively splits on successive coordinate axes at a median. Query the nearer half first and skip the farther half only if its separating plane is strictly farther than the current kth distance. A skipped point cannot improve the answer or tie the boundary. Each row excludes itself. The search is exhaustive in the worst case, particularly on high-dimensional data. No approximation mode is used.

On edge (i,j), rank is the smaller of the two directed ranks and mutual the larger. An uncached reverse rank is represented by k+1. Use thresholds at most k. Directed rank is one plus the number of strictly closer neighbors. Distinct rows with identical coordinates therefore have rank one. Equal-distance neighbors at the search boundary are retained. The decision to infer geometric support from observed locations, without duplicating points according to their empirical mass, is specific to this proposal.

`geometry::from_distances` accepts a square symmetric table of nonnegative dissimilarities with a zero diagonal. It scans the table, makes no triangle inequality assumption and omits tangent axes. `geometry::nearest` reuses the same search algorithm for future coordinates. Equidistant training rows resolve to the earliest input index. Nearest assignment can extrapolate arbitrarily far beyond support.

## Three length functions

Let d be the edge length, and r and s the endpoint kth radii. All scores are costs, so smaller is easier to traverse.

- **Local density.** Use L = d / sqrt(r s). With one zero radius divide by the other. Give coincident points cost zero. Scaling distances uniformly leaves these costs unchanged up to floating-point error.
- **Direction.** For each neighborhood center its row and up to eight nearest other observations. Ties at this smaller cap use row order. Estimate the leading covariance direction by six power iterations seeded from the longest centered offset, without allocating a dense covariance. If the axis explains fraction f of the local trace, give it weight clip((f − 0.55) / 0.45, 0, 1). Zero variation gives zero weight. Multiply L by one plus twice the sum of the two weighted squared sines between the edge and the endpoint axes. This makes travel across a thin strand more expensive. Dense noise, high curvature and a poorly chosen scale can erase the axis. The iteration can miss a dominant direction orthogonal to its seed. Without coordinates this cost equals L.
- **Gap.** Find the smallest lens centered on the two endpoints that contains another cached neighbor of both. Its radius h is the minimum over common neighbors of the larger distance to either endpoint, capped at d. With no witness use h = d. Multiply L by 1 + 2 clip((h/d − 0.6) / 0.4, 0, 1). A midpoint witness incurs no penalty. An empty lens incurs the maximum penalty. This local empty-space test can penalize genuine short links in thinly sampled strands. A cached lens can also miss a witness outside one endpoint's neighborhood. It does not reconstruct global holes.

The coefficients are fixed modeling choices. The coordinate search uses squared f64 distances, then square roots for reporting and costs. There is no fuzzy tie tolerance. Inputs must be finite and within ±1e130. Rescale extreme magnitudes to avoid underflow or precision loss. These geometry costs are distinct from exact partition membership and exact empirical mass.

## Verification and resource limits

The geometry tests compare all 1,024 five-observation tables on the unit square's four corners at all four neighborhood sizes against direct rank counting. They also compare indexed and matrix construction on continuous inputs at 1, 2, 5 and 32 dimensions. Two parallel lines check the distinction between equally long along-strand and transverse edges.

For n rows, p coordinates, and E retained directed neighbors, storage is O(np + E) including axes and postings. A median layout uses O(n log n) coordinate comparisons to construct. Search work depends on visited points, with up to O(k) movement for inserting a better neighbor without ties. Lens intersections use two sorted lists per edge, normally O(n k²) in total. Query limits count distance evaluations. The matrix adapter charges all n² entries. For bounded memory, k must be at most 128 and less than n. The implementation rejects more than min(4nk, 8 million) directed neighbors, over 4,096 tied-list entries during a query, and more than 250 million combined posting lengths across lens scans. Failure returns an error instead of silently truncating a tied boundary.

```sh
cargo test --release -p iprob-clustering --test geometry
cargo build --release -p iprob-clustering --example geometry_scale
for n in 500 1000 10000 100000; do
  /usr/bin/time -f '%M' target/release/examples/geometry_scale "$n"
done
```

A single release run on seed 71, uniform 2D coordinates, k = 16. Times cover neighborhood and edge construction only. Peak RSS covers the whole example process. The build machine also ran other workloads.

| Rows | Distance checks | Undirected edges | Seconds | Peak KiB |
|---:|---:|---:|---:|---:|
| 500 | 25,995 | 4,515 | 0.0031 | 2,580 |
| 1,000 | 55,383 | 9,011 | 0.0067 | 3,248 |
| 10,000 | 638,685 | 89,204 | 0.0924 | 13,140 |
| 100,000 | 6,738,251 | 889,443 | 2.6717 | 111,960 |
