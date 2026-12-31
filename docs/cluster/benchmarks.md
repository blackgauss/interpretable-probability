# Clustering evidence

[Five-seed results](../../benchmarks/clustering/results.md) · [Per-fit baselines](../../benchmarks/clustering/base.csv) · [Native fits](../../benchmarks/clustering/native.csv) · [Candidate scores](../../benchmarks/clustering/candidates.csv) · [Competition](../../benchmarks/clustering/competition.csv)

## Reproduce

Use the repository's [learning data instructions](../../benchmarks/learning/README.md) through `python datasets.py` to populate the public data cache. Use a separate Python environment for clustering. Optional LEARNING_CACHE points at an existing learning cache.

```sh
cargo build --release -p iprob-clustering
cd benchmarks/clustering
python3 -m venv /tmp/cluster-bench
. /tmp/cluster-bench/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python cases.py
python run.py base
python run.py native
python alternatives.py
python summarize.py > results.md
python stress.py > stress.csv
python plot.py
```

The [generator](../../benchmarks/clustering/cases.py) writes seed 50 examples. The [runner](../../benchmarks/clustering/run.py) generates all five seeds 50–54. Only numbered numeric columns reach the executable. Keep cache files out of source control.

## Recovery of the earlier experiments

The original 500-point interlocking spirals used a uniform random radius parameter per point, 1.5 turns, opposing phases and independent Gaussian coordinate noise of standard deviation 0.045. Every coordinate of all five archived test clouds was recreated exactly. The earlier research session trained a supervised ranker on related spiral clouds. We refit its 80 extremely randomized trees on the saved proposals for seeds 45–49 using training ARI as target and recomputed test ARI for seeds 50–54. Its mean was 0.925 with a polar expert and 0.886 without. This supervised reference cannot establish unsupervised recovery. The [replay code](../../benchmarks/clustering/legacy.py) accepts a path to the original pool files and [measurements](../../benchmarks/clustering/legacy.csv) are included. These external archives are unnecessary for all new experiments. Replay covers ranking and evaluation only.

The [transfer example](../../crates/iprob-learning/examples/transfer.md) used more regular sampling and lower noise. The clean case follows its 1.6-turn stratification and uniform jitter with an independent NumPy generator. The noisier case adds Gaussian noise of standard deviation 0.085 to the original cloud. Other synthetic inputs contain 500 observations each. The two-population problems include separated, overlapping, stretched and varying-density Gaussians, two arcs, two circles and Gaussian groups joined by 40 bridge points. We retain bridge points in fitting but exclude them from truth comparisons. Uniform square, monotone triangular coordinates and 40-dimensional standard Gaussian controls have no discrete labels.

## Transfer and scoring

- Wine uses eleven chemical measurements from the learning benchmark with the quality threshold as an external reference. HAR uses its first forty sensor features. MNIST uses forty-nine pooled pixels. We alternate prepared splits 0 and 1 and sample 500 fitting and 150 held-out observations. The Transition feature view of HAR takes the change in RMS body acceleration between successive 16-sample chunks within each window, for 21 coordinates. Both HAR tasks hold out subjects and share a data source.
- Text uses six iprob source modules as external topics. We extract 188 prose doc comments and fit a 128-feature TF-IDF vocabulary on 150 training comments, holding out 38. Module labels are imperfect proxies for meaning. All other real features use training-set mean and standard deviation. We subsample for stability after fixing those transforms. Seeds overlap and do not give independent population estimates.
- KMeans with ten starts, Ward linkage, nearest-neighbor spectral clustering and a full-covariance Gaussian mixture with three starts receive the number of generating groups or external classes, and two on nulls. DBSCAN uses 1.4 times median sixth-neighbor distance and minimum five samples. HDBSCAN uses minimum group size 15 and minimum five samples. Undirected 6- and 12-neighbor graphs include ties. Settings are fixed across tasks. Noise labels from density methods are one common label for ARI, excluded from reported group count, and counted as uncovered in coverage.
- Subset stability compares assignments on the same rows after an independent fit to 80% of the input. Retention counts the fraction of six nearest neighbors with matching non-noise assignments. One cluster maximizes retention and can be perfectly stable. Largest group share and number of groups measure compression of row identities. Native timings include process launch, JSON output and held-out calls. Conventional estimators run in-process. The timing columns are diagnostic only.
- Transfer uses the group of the nearest fitting observation for a shared rule. The majority probe uses fitting labels only after discovery, with the global majority as fallback for noise and first encounter for ties. Distinct classes need not be separated by geometric gaps.
- Pair comparisons use every unordered pair of labeled points. A hard error costs one when same-group membership differs from the generator. The soft score replaces that hard prediction with the total candidate weight joining the pair and uses squared error. The medoid minimizes summed squared deviation from this weighted co-assignment matrix over available candidates. Dense pair arrays exist only in this small benchmark. Weights summarize alternative explanations without a claim of calibration. Oracle ARI uses labels to choose the strongest available candidate after fitting and cannot be used in discovery.

## What survived independent checks?

![Original and cleaner synthetic shapes with four clusterers](../../benchmarks/clustering/comparison.png)

The [first selector](../../benchmarks/clustering/preliminary.md) minimized local boundary contact with a small penalty for more groups. It frequently isolated a fragment and returned two groups with very different sizes. Mean original-spiral agreement was 0.097 despite an oracle score of 0.884. Two uniform controls out of five split. We used these observations during development, so seeds 50–54 are development cases. The final selector uses separation and mass diversity together with boundary and complexity penalties. On these seeds it kept the uniform clouds intact, scored 0.859 on the original spirals and 1.000 on the stratified version. The original clouds yielded two, two, three, three and four groups. Subset stability averaged only 0.512. Recovery of the generating count remains fragile.

![Cross-seed stability, label agreement and retained neighbors](../../benchmarks/clustering/robustness.png)

We froze the executable and ran [20 fresh seeds](../../benchmarks/clustering/stress.csv) on the original and noisier spirals plus three controls. Original mean ARI fell to 0.666, spanning 0.131 to 1.000. All 60 fresh null clouds and all 20 noisier spirals yielded one group. This demonstrates conservative behavior and missed populations under substantial noise. These are three specific nulls. Abstaining on them provides no universal false-positive guarantee.

![Lowest, lower median and highest fresh-seed spiral scores](../../benchmarks/clustering/stress.png)

The weighted co-assignment score was worse on the development spirals (0.089 versus 0.070 hard error) but better on fresh spirals (0.140 versus 0.167). Shrinkage toward uncertain pair scores can reduce squared loss without improving a partition. The medoid did not raise mean development spiral ARI. Held-out HAR pair scores also slightly favored the selected rule, 0.339 versus 0.344 weighted. We found no general case for replacing deterministic selection.

![Co-assignment weights and disagreements](../../benchmarks/clustering/ambiguity.png)

On HAR the two-way native representation gave held-out ARI 0.325, near the density methods, and a majority probe reached 34.8% versus 18.0% constant. It did not recover all six activities. Wine, MNIST, the transition view and source text each yielded a single group on every seed. In particular, MNIST spectral clustering with ten supplied groups achieved held-out ARI 0.229 while the native proposal oracle achieved 0.279 on fitting rows only. More useful partitions may be available than the stopping rule supports. The result cautions against treating an abstention as proof that a dataset lacks useful structure.
