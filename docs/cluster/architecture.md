# What the package adds

[Guide](README.md) · [Geometry](geometry.md) · [Results](report.md)

The reusable object is an observation of a finite population. Different proposals can use different geometry and still expose the same kind of observation. Group IDs are local to one partition. Compare two proposals by which pairs they put together.

| Operation | Existing machinery | Clustering policy |
|---|---|---|
| Read rows and counts | iprob-data Dataset, View, number | All nonweight columns are numeric features |
| Represent a graph | iprob-symmetry Relation, Partition | Weak components for supplied relations, sparse edge lengths for geometry |
| Close edges under equivalence | Partition::joining | The new joining_with callback records successful joins, their order and the smaller component size |
| Represent a cut | Information::by, atoms | Canonical row labels retained for each candidate |
| Combine observations | Information::with, shared, tells | Refinement, common information and checked simplification |
| Organize scales | Filtration | One increasing chain per family, including the trivial observation |
| Weigh rows and hypotheses | Rational, Measure::normalized | Positive masses and a discrete distribution on retained proposals |
| Evaluate a decision | iprob-learning evaluation::evaluate | Use the selected cut as the observation for supplied laws and utility |
| Verify a downstream computation | Existing representation compiler and proof replay | [Optional walk example](compiler.md) consumes the fitted observation |

No second partition algebra or general inference engine is required. A family stores a forest and candidates refer back to it by index. The fitted object stores the original data for extensions and replay. The compiler example certifies finite computations after discovery. It makes no claim about geometric optimality or statistical validity.

## How the candidate set is built

[Geometry](geometry.md) describes the sparse neighborhood search, ranks, density, covariance axes and empty lenses. The six general orderings are distance, minimum directed rank, maximum directed rank with missing ranks censored at k+1, local distance, direction and gap. On planar coordinates a seventh [ridge ordering](../../crates/iprob-clustering/src/ridge.rs) estimates smooth strands.

The bandwidth h is the median sixth incident distance, falling back to the last available distance and floored at 1e−140. On the fixed sparse graph, perform five synchronous updates. Express offsets in units of h, skip offsets exceeding ten in either coordinate and include the center with unit weight. Initially use Gaussian weights of unit width. Later use width 1.85 and multiply by exp(−1.5 times the squared projection onto the previous local normal). Recompute the local covariance and move only the normal component of the weighted mean shift. The final edge cost is the square root of squared distance between shifted points plus six times the sum of squared normal projections at the endpoints. This encodes smoothness without specifying an origin or how many strands to find.

[Search](../../crates/iprob-clustering/src/search.rs) sorts edges once per ordering. A successful union contributes one edge to a spanning forest. A cut keeps edges cheaper than its threshold and also keeps joins whose smaller component originally contained fewer than max(2, ceil(n/20)) rows. This discourages isolating lone points. Equal major costs are cut together. The recorded sizes and choice of tied edges can depend on row order.

Start with uncut components and try descending distinct major costs up to the scale budget. Retain two through the configured maximum number of groups. The global one-group candidate is always available. This is a bounded search. A useful split can be absent even when the graph contains enough information to describe it.

## Why a split wins

For normalized block masses p, let D = 1 − sum(p²). Use a common reference forest ordered by ridge cost when enabled on planar data, otherwise by distance. M is the cheapest crossing join there divided by 2h, capped at one, or one if no join crosses. For each group sum 1/√rank over incident crossing edges of minimum rank at most six. Divide by the square root of its row count. B is the maximum of these values.

For a cut with g groups the score is

    D M − 0.25 B − 0.04 (g − 2) − 0.12 − indicator(min p < 0.04)

The one-group score is zero and wins ties. Coefficients are development choices. Row masses affect D, the mass floor, summaries and decisions. Repeating coordinates changes neighborhoods, so weighted geometry need not equal expansion of counts. Alignment in the summary averages squared cosines of nonzero short edges with their endpoint axes. Sparse rows have neighborhood radii above three times the median. Both are descriptive diagnostics. Neither removes points.

## Competing explanations and revision

Geometry, scores, centers and exponentiation use f64. Each candidate receives round(10⁹ exp(12 score)) tickets divided by the number of identical label vectors. Small values can round to zero. Normalization, co-assignment sums and subsequent likelihood updates use exact rationals. These weights describe a chosen distribution over a finite list. They have no empirical calibration guarantee.

`competition()` returns the measure and `group_counts()` its mass by group count. `together(i,j)` sums weights for same-block candidates. `disagreement(i)` averages the peer mass that changes membership relative to the selected block. Neither needs a dense co-assignment matrix.

An external pair judgement with reliability q multiplies agreeing hypotheses by q and others by 1−q. Each observation assumes independent symmetric error. Use 1/2 < q ≤ 1. The update rejects zero total support and allows at most 256 observations. Identical hypotheses pool their mass for selection. A revised choice can undo an earlier merge. New evidence cannot create a missing candidate. Reusing evidence from the original features as if independent can exaggerate confidence.

## Cost boundaries

With E undirected edges, F orderings, n rows and S scales, the forest stage sorts O(F E log E) work and scans up to O(F S (E+n)) edges and labels, apart from union operations. Retained labels use O(F S n) cells, traces O(F n), and the graph O(E) plus coordinate and axis storage. Nearest search can approach quadratic work in high dimensions. Dense input distances are already quadratic. The coordinate path constructs neither a distance matrix nor the set of all partitions.

Defaults allow 80 million checks, 16 neighbors capped at n−1, and eight scales. The effective k must be 1–128 and scales 2–32. There is a million row-scale budget and an eight million directed neighbor ceiling with additional tie limits. These are work guards, not a memory guarantee. CLI JSON includes candidate labels. Full details, repeated archive replay and explicit pairwise diagnostics cost extra. See [measured full fits](report.md).
