# What the first clustering package can do

[Try it](README.md) · [Interactive explorer](explorer.html) · [Architecture](architecture.md) · [Comparisons](../../benchmarks/clustering/results.md) · [Reproduce](benchmarks.md)

**Use this release for inspecting competing geometric explanations.** It can find winding strands, show which edges support each decision, supply a finite observation to other iprob models and revisit a choice. Treat the stopping rule as experimental. It can invent breaks in one continuous curve and miss useful populations in high dimensions.

## 1. Does it discover meaningful geometry?

Yes on several shape families. On five development samples per case, adjusted Rand index (ARI) was 1.000 on clean stratified spirals, moons, rings, separated clouds, unequal density clouds and bridge cores. The generating labels were excluded from fitting. They informed evaluation and development of the selector. ARI compares pairs up to relabeling, with one for identical partitions and roughly zero for chance agreement.

| 500-point spiral experiment | Mean ARI |
|---|---:|
| Initial selector, development | 0.097 |
| Revised selector, development | 0.859 |
| Best available candidate chosen with labels, development | 0.884 |
| Frozen selector, 20 fresh samples | 0.666 |
| Frozen selector, 20 heavily noisy samples | 0.000 |

Fresh scores ranged from 0.131 to 1.000. Development subset stability was only 0.512. The earlier supervised ranking experiments used related labeled examples. [Benchmark notes](benchmarks.md) separate them from eight standard and graph baselines. Four baselines receive the reference number of groups. The native search gets no such count.

![Low, middle and high recovery on fresh samples](../../benchmarks/clustering/stress.png)

## 2. Can it recognize unsupported splits?

It retained one group on 60/60 fresh uniform, gradient and high-dimensional controls. It also retained one group on every heavily noisy spiral. A second test exposed a different failure. Among twenty 500-point samples each of one noisy sine curve and a thin continuous strip it split 19 curves and seven strips. A straight line had perfect axis alignment and one group, yet small coordinate jitter changed that result in 13 of 20 trials. An unsupported decision says only that this search found insufficient evidence for a split. A winning split also needs validation.

[Held-out proximity prediction](validation.md) exposed why predicting nearby points is insufficient. A median split of a uniform square saves code length on fresh relations despite the lack of separate populations. We kept that diagnostic out of the default rule.

## 3. Do competing representations help?

On fresh spirals, averaging co-assignment over candidates reduced pairwise squared error from 0.167 to 0.140. On development spirals it raised error from 0.070 to 0.089. The medoid did not improve mean development ARI. Keep alternatives for inspection and revision. Their weights alone cannot establish confidence.

In a separate **assisted** trial, we queried the pair closest to 50% support on each fresh spiral, then supplied its true relationship at assumed reliability 0.99. Excluding the two queried rows, mean ARI changed from 0.668 to 0.687. Three samples improved, two worsened and fifteen stayed unchanged. Three trials broke existing co-assignments and four created new ones, with overlap. In seed 1050, ARI fell from 0.338 to 0.059. The prior can put too little weight on a useful partition, and even a true answer about one pair can favor a globally poor candidate. [Per-trial data](../../benchmarks/cluster-validation/probes.csv)

## 4. Which assumptions matter?

No spiral center, angular coordinate, opposing gaps or special spiral labels enter discovery. Local strand smoothing is a substantial planar assumption. Across the five development samples, the two-group ridge candidate averaged 0.465 ARI. The analogous directional candidate averaged 0.171 and gap 0.044. The strongest results depended on searching across scales.

In an offline diagnostic on the 20 fresh spirals we measured how well shorter graph paths ranked pairs on the same arm. Using edges of minimum rank at most six and tying unreachable pairs last, mean ROC AUC was 0.595 for distance, 0.612 for direction and 0.611 for gap. These modest differences do not explain the full recovery. [Local symmetry and triangle checks](symmetry.md) fragmented even the clean arms. They remain experiments.

## 5. When does hierarchy help?

A raw graph can join both arms through a single shortcut. Multiple cuts expose where that happened. Keeping smaller branches attached helps with isolated fragments, but also suppresses small real groups. The development spirals selected 2, 2, 3, 3 and 4 groups. Partial recovery of an arm can score well while missing the generating count. The package supports reversible cuts and externally supplied evidence. It does not learn a universal hierarchy or a general stopping policy.

## 6. Does the sparse fit scale?

![Measured distance checks, seconds and memory](../../benchmarks/cluster-scale/scale.png)

One release run per size on uniform 2D coordinates with seed 71. At 100,000 rows the native fit took 3.33 seconds with 156 MiB peak process RSS. It made 6,738,251 distance checks, stored 889,443 edges, recorded 699,993 successful joins and kept 27 candidates with 2.7 million labels. It selected one group. No dense pair table or exhaustive partition search was needed. These costs exclude data generation from the fit timer, file parsing, serialization and proof replay. [Full measurements](../../benchmarks/cluster-scale/results.csv) and [geometry-only run](geometry.md) are separate timings.

High dimensionality, ties and explicit distances can remove the search advantage. The [compiler experiment](compiler.md) reduced a five-step transition calculation from 336 to 36 table cells with larger proofs. This is evidence of exact reuse downstream. The compiler does not accelerate the geometry search.

## 7. What deserves reuse?

The union callback enables sparse trace construction without a second connectivity implementation. Information, Filtration and Measure already suffice for composition, ordered refinements and weighted alternatives. The [decision example](../../crates/iprob-clustering/examples/discover.rs) shows a second model consuming those distinctions. Keep the edge costs, ticket rule and stopping penalties local until another task independently needs them.

## 8. What remains before broad production use?

On a held-out human activity sample, the two-way partition reached 0.325 ARI. A post-fit majority probe reached 34.8% against 18.0% constant. Wine, pooled MNIST, sequence transitions and source text embeddings each yielded one group on all development seeds. Spectral clustering with the supplied count reached 0.229 held-out ARI on MNIST. There is a real cost to conservative selection.

Prioritize continuous reference models and perturbation checks before extending the stopping rule. Then evaluate metric learning on separate training populations, uncertainty calibration, rejection of distant queries and high-dimensional search budgets. Production deployments would also need an archive compatibility policy and resource testing for repeated queries. No private production data was used.

## Verification and reproduction

- Workspace library and integration tests passed 354 with one ignored. Documentation tests passed 38 with one ignored. Release clustering targets passed nine tests. Ten installed Python client tests passed.
- [Geometry tests](../../crates/iprob-clustering/tests/geometry.rs) compare against dense search. [Discovery tests](../../crates/iprob-clustering/tests/discovery.rs) check all five-vertex undirected graphs and their ordered prefixes against Information composition, plus replay, evidence, masses, decisions and malformed inputs.
- All 90 native benchmark rows matched on rerun excluding timings. All 100 stress rows and 20 additional probe rows replayed identically. The offline explorer checked 77 candidate cuts. Compiler replay accepted 14 valid records and refused seven corruptions.
- Follow [benchmark setup](benchmarks.md) first. From the workspace root with the same environment, run the following. The probe and plot scripts use Python only for evaluation and presentation. Scale measurement needs GNU time.

```sh
cargo test --workspace --lib --tests
cargo test --workspace --doc
cargo test --release -p iprob-clustering --all-targets
cargo clippy -p iprob-clustering --all-targets --no-deps -- -D warnings
python benchmarks/cluster-validation/probes.py > /tmp/iprob-probes.csv
sh benchmarks/cluster-scale/run.sh > /tmp/iprob-scale.csv
python benchmarks/cluster-scale/plot.py
python tools/cluster-explorer/build.py
node tools/cluster-explorer/check.mjs
```

The plot script reads the committed measurements. Compare new runs separately. The [validation](validation.md), [symmetry](symmetry.md) and [compiler](compiler.md) notes give their own commands.
