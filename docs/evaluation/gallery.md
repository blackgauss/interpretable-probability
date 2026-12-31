# Choosing a geometric partition without labels

[Historical trials](../../benchmarks/evaluation/gallery/pilot.csv) · [Fresh trials](../../benchmarks/evaluation/gallery/fresh.csv) · [Public tables](../../benchmarks/evaluation/gallery/real.csv) · [Family means](../../benchmarks/evaluation/gallery/summary.csv)

**Keep the policy experimental.** On 200 labeled fresh trials, the guard improved eight scores and lowered none. But it made a single noisy curve look like seven groups and reduced reproducibility when fitted to half as many rows.

## Reproduce

Use the [clustering environment](../cluster/benchmarks.md) and the learning data cache containing the original UCI archives 186 and 240. LEARNING_CACHE can point to an existing learning cache. The [frozen protocol](../../benchmarks/evaluation/gallery/protocol.json) and [audit](audit.md) specify the seeds and endpoint. The runner requires NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1 and Matplotlib 3.11.2. From the workspace root run

```sh
cargo build --release -p iprob-clustering
cd benchmarks/evaluation/gallery
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python gallery.py pilot fresh real
python verify.py
python results.py
```

The native executable receives coordinates and validation indices. For outer evaluation it receives a query table for extension after fitting. No generator labels, intended number of groups or test responses reach the selector. The runner uses labels retrospectively for scoring, palette alignment and the oracle. It checks every candidate's query assignment against an independent dense nearest-row calculation. The oracle maximizes adjusted Rand index (ARI) over the final retained candidates on the evaluation population and is unavailable during selection.

## Historical replay

These trials reuse development samples. Index 0 gives the two galleries. The first six shapes use seeds 30 and 170, with standardization over the whole cloud. The remaining six use the clustering generator at seed 50 in the original units. Subsequent indices i from 1 through 20 use offsets 3000, 4000 and 5000. Each row contains 500 points. Five inner folds follow NumPy default_rng(72).permutation, but the historical search considers names available on the full fit and substitutes a fold's native selection for a missing proposal. The pilot scores assignments on the original cloud. Its ARI measures agreement on seen rows. Column prefixes complete and local respectively switch to predeclared rules with the original coordinates and move the first six shapes' standardization into each fold. Their fallback columns relax the complete-coverage requirement using the incumbent in missing folds.

The native pilot reproduced all 252 historical native, Gaussian and guarded candidate choices. The largest absolute difference from the original development records across 48,205 fold scores was 1.09 × 10⁻¹³ bits. The historical files are archival checks only. The self-contained [numerical check](../../benchmarks/evaluation/gallery/verify.py) refits the ordinary native geometry on training folds of the twelve index-0 shapes and independently recomputes Gaussian and kernel scores with SciPy. All 2,284 comparisons agreed to within 2 × 10⁻¹⁴ bits.

Across the last ten historical indices, mean labeled ARI changed from 0.7014 to 0.7216. Index 0 alone would suggest 0.7078 to 0.7843. The historical policy filled 4,513 missing fold scores with native values. The stricter predeclared search changed 15 of 252 code-only candidate names. Guarded mean ARI on all 210 labeled trials stayed at 0.73094 under complete coverage and under predeclared fallback. Moving scaling inside the folds for the first six shapes moved the overall mean to 0.73165.

![Blobs, arcs and a uniform cloud](../../benchmarks/evaluation/gallery/gallery1.png)

![Spirals and weak separation](../../benchmarks/evaluation/gallery/gallery2.png)

![Held-out description lengths and costs](../../benchmarks/evaluation/gallery/costs.png)

## Fresh evaluation

Use indices 101–120 with the same offsets. Add 500-point controls at seed 6000+i, a sine curve sampled uniformly on [−3,3] with coordinate noise σ=0.015 and a straight strip with transverse noise σ=0.12. High-dimensional noise is the existing 40-dimensional Gaussian control. Shuffle with 9000+i. Keep the last 100 rows untouched until assignment. Only the first 400 enter five-fold selection. Fit standardization within each fold and again on all 400 at refit. Compare the native geometric choice on those same standardized data. Compute pairwise agreement on the outer 100 points from two additional independent 200-row refits on disjoint halves. The two refits use disjoint observations drawn from the same generated cloud. Stability alone rewards always returning one group.

All comparison methods share development-only scaling and nearest training row extension. The [existing baselines](../../benchmarks/clustering/run.py) supply K-means, Ward, spectral and Gaussian mixtures the target group count, or three on controls. These four methods are forced to partition a control. Density and graph methods choose their own counts. Density noise counts as one label for ARI and is excluded from group counts. The bridge excludes only the 40 injected bridge rows from ARI wherever they occur. A control split means more than one predicted group on the 100 evaluation points. Reported paired variation across generated clouds is descriptive. Several families share random inputs at each seed. Treat a seed index as the resampling unit.

### Held-out results

| Policy | Mean labeled ARI | False splits / 100 controls |
|---|---:|---:|
| One group | 0 | 0 |
| Native geometry | 0.6651 | 20 |
| Two-part Gaussian code | 0.4233 | 22 |
| Marginal likelihood | 0.4543 | 73 |
| Guarded | 0.6804 | 20 |
| Require strict refinement | 0.6804 | 20 |
| Substitute missing fold choices | 0.6808 | 20 |
| Remove kernel check | 0.5490 | 20 |
| Remove complexity charge | 0.6856 | 20 |
| Allow splitting a one-group incumbent | 0.6928 | 20 |
| Spectral with supplied count | 0.6286 | 100 |
| HDBSCAN | 0.5562 | 80 |
| Best candidate using evaluation labels | 0.7870 | — |

The paired change averaged +0.01535 with standard deviation 0.0762 over the 200 trials. Resampling the 20 seed indices in blocks, 10,000 percentile bootstrap draws at seed 882 gave a descriptive 95% interval [+0.0072,+0.0239] for the mean over these ten fixed families. The experiment does not sample arbitrary future domains. Improvements concentrated in unequal spread, elongated clouds and blobs. Guarded stability dropped from 0.8690 to 0.8162 on average across the labeled families. Moons illustrate the danger of judging only by the 400-row fit. ARI there was perfect, but stability of the two 200-row fits fell from 0.990 to 0.427.

Of 75,800 candidate-fold evaluations across the 300 fresh clouds, 19,400 were missing, including impossible scales. Four best code rules were absent from the final refit. Substitution for missing folds changed little here. A high fraction of missing scores does not imply that the winner was missing. The CSV distinguishes requested and realized choices. On controls the oracle ID is a one-group placeholder with no ARI.

The continuous comparison protected moons and circles, where removing it produced ARI 0.371 and 0.302 respectively. The requirement to start with multiple groups blocked recovery of two bridge cases. Relaxing it raised bridge mean ARI from 0.898 to 0.998. This exploratory ablation needs a new test set before promotion.

![Seed-level differences and control splits](../../benchmarks/evaluation/gallery/paired.png)

![Four held-out gains](../../benchmarks/evaluation/gallery/changes.png)

![Where the guard fails](../../benchmarks/evaluation/gallery/failures.png)

A missed split has two causes in this sample. For ordinary spirals at index 101 the selected partition scored 0.272 while a retained ridge partition scored 0.853. For heavily noisy spirals at that index, even the best available candidate scored only 0.042. Across all 20 trials the overlap and heavily noisy shapes always returned one group. Meanwhile both selectors split every sine curve. The guard changed 18 of 20 curve selections, increasing mean predicted groups from 2.40 to 7.35. A binary false-split indicator conceals the severity of this failure. The other 80 controls stayed intact.

## Two public populations

Five samples per population use seeds 7100–7104, with 400 development and 100 evaluation observations. Red wine uses quality ≥6 as the external label and the first occurrence per exact feature vector. Activity uses the first 40 supplied UCI HAR features. The official train and test subjects are disjoint. Inner folds group the sampled development subjects into five sets with no shared subject. The two stability refits use the first two versus last three subject sets and preserve these groups in their own inner folds. Public draws can reuse observations across seeds and should not be treated as independent studies. Neither the wine threshold nor six activities imply that these labels define natural geometric groups.


Neither public task gained under the guard. HAR averaged 0.3327 for native, guard and oracle versus 0.3284 for HDBSCAN. The native hypotheses left no additional external agreement for selection on those draws. Wine always retained a single group, with a retrospective best mean of 0.1158 and spectral mean of 0.0681. The policy has no route out of that initial abstention.
