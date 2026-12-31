# Evaluating representations in iprob

**Keep the current defaults.** The strongest result is that we can change the question, compare fitted observations and inspect the cost of preserving their answers. The evidence for a general automatic clustering policy is much weaker.

[Run the examples](README.md) · [Original plan](../learning/representation-evaluation-goal.md) · [Audit and frozen protocol](audit.md)

## 1. What earned reuse?

The existing tree prefixes, geometric candidates, finite information, decision evaluator, split machinery and compiler already supplied the models and semantics. The [shared learning module](../../crates/iprob-learning/src/representation.rs) adds sparse comparison, alignment, paired summaries, resampling and explicit decision comparison. Both consumers can compare assignments on common rows even when their group names differ. Both can feed the same finite decision. Each retains its own fitting and scoring procedure. No new mathematical primitive or universal score was needed.

## 2. Where does exactness end?

Mass, finite losses, utility, partition relations, co-assignment disagreement and proof replay use exact arithmetic. Geometry, density estimates and logarithms are numerical. Resampling quantifies sampling variation conditional on fitted predictions. Fold dispersion is descriptive because training samples overlap. The Gaussian complexity charge, kernel reference and guard are modeling choices. Exact arithmetic cannot validate those assumptions.

## 3. Did the selector generalize?

On 200 fresh labeled problems across ten fixed families, mean held-out adjusted Rand index rose from 0.66509 to 0.68044. The seed-block interval for the difference was +0.0072 to +0.0239. Eight improved, 192 tied. The retrospective best available averaged 0.78698. Direct two-part selection averaged only 0.42326. Mean stability fell from 0.8690 to 0.8162. Neither public population improved. See the [gallery, baselines and ablations](gallery.md) and [runtime measurements](scale.md). These seeds test resampling within known families, with limited evidence about new geometries.

## 4. When should we split?

The [guard](geometry.md) requires an incumbent split, more groups, improvement after charging for extra parameters and competitive raw cost against a continuous density. If these fail it keeps the incumbent, including one group. This protects 80 control cases but preserves false abstentions too. On all 20 continuous sine curves the incumbent already split. Average group count grew from 2.40 to 7.35. A piecewise density can explain curvature efficiently even when no discrete populations exist. For such data report the competing explanations and withhold a claim of distinct populations. A credible next test would compare against a continuous curved model on new controls.

## 5. Which rows count?

Weights affect prediction loss and density estimates without expanding rows. Tree validation aggregates by mass. Geometry averages fold scores equally and charges by observed row count. Require every requested candidate in all folds and check availability again on refit. The historical pilot lacked 4,513 fold scores. Ranking by available scores alone can reward disappearance on hard folds.

Keep people together in grouped folds. For later unseen people use the chronological split and inspect excluded returning people. Complement folds cannot enforce chronology. For geometry supply grouped folds and reserve future data separately. The [weighted regression fixture](../../crates/iprob-tabular/tests/selection.rs) shows how a tolerance of 1/4 can favor depth zero over one. A paired difference of −1/2 with bounds [−3/4, 1/4] on two positive-mass groups illustrates how little evidence a point estimate can convey.

## 6. Can the question change the answer?

Yes. On the same 12 rows and laws, accuracy gave both observations gain 1/11 over the constant. Simplicity chose two groups. Paying three for a correct positive gave the cluster zero gain and three tree leaves 1/66. Inspect [the decisions](../../benchmarks/evaluation/compiler/decisions.json) for the exact comparison.

Changing the prediction target also changes the fitted tree. We sampled 60 windows per training subject from UCI HAR (seed 160), using the first 12 features rounded to five places. Five subjects were held out. For red wine we kept the first row per unique feature vector and treated each row as a group. Four inner folds, seed 71 and minimum leaf size eight were fixed. Lower summed class Brier loss is better within each question.

| Question | Rows | Depth | Constant | Selected | Depth 5 |
|---|---:|---:|---:|---:|---:|
| Six activities | 1,260 | 5 | .83223 | .56971 | .56971 |
| Moving vs stationary | 1,260 | 1 | .49792 | .0000048 | .0001042 |
| Wine quality ≥6 | 1,359 | 4 | .49531 | .38963 | .38989 |

For selected minus depth five, 500 paired group resamples gave bounds of [−.000308, +.0000053] for motion and [−.02491, +.02022] for wine. Both include zero. Simpler predictions were competitive. Five test subjects give especially limited precision. The saved history records the validation choice separately from any manual simplification.

![Depth by question](../../benchmarks/evaluation/trees/depth.png)

With the [gallery environment and data cache](gallery.md), build the release tabular CLI and run `python benchmarks/evaluation/trees/run.py` and `python benchmarks/evaluation/trees/plot.py` from the root. The driver independently recomputes selected test losses from predictions and checks replay. [Exact results](../../benchmarks/evaluation/trees/results.csv)

## 7. What did the compiler establish?

The [executable bridge](compiler.md) binds fitted answers to finite queries. Cluster widths grew from 2 to 3 to 12 as the query required class distinctions and then identity. Unsafe collapse was refused. Joint table cells fell from 588 to 15 for clusters and 876 to 21 for trees. Proof size grew from 4,459 to 5,274 bytes in the cluster comparison. At 100 answers the reduced route took 1.98 ms against 1.55 ms for the best direct path. We observed no speed crossover. Twelve proof cases replayed, 48 mutations were rejected and two bounded cases took direct fallback. The certificate concerns the encoded law and query. Model fitting, geometry and statistical usefulness remain outside it.

## 8. What scales?

[Measured runs](scale.md) compared 100,000 occupied cells from 2.5 billion possible cells in 35.8 ms. Fitting 27 cuts on 100,000 rows took 2.766 s and comparing cached assignments took 0.360 s. This still stores 2.7 million labels. The separate implicit parity fixture traversed a factorized problem with 2^1024 possibilities. Neither result implies arbitrary partition search is cheap. Full five-fold density evaluation hit the work limit at 10,000 and 100,000 rows. On 1,000 rows optimization reduced median time from 163.57 to 139.19 ms.

## 9. Release recommendation

Keep sparse comparison, exact decision evaluation, split accounting, validation history and replay as reusable infrastructure. Expose paired uncertainty with its sampling unit. Keep the density policies and compiler bridge experimental. Keep unguarded criteria as benchmark controls. Defer automatic default changes, unrestricted density search and any universal no-cluster claim. Remove no existing public feature.

## Verification record

Local branch `codex/representation-evaluation` starts at `99a3a0f304d052986c3f50c112cbe564355bcfd4`. Use `git log --oneline 99a3a0f..HEAD` for the audit through this report. No merge or push.

- Clean target with `cargo test --workspace --lib --tests` (367 passed), `cargo test --workspace --doc` (38 passed) and `cargo test -p iprob --example compile_representations` (114 passed). Each run had one existing ignore, the machine-specific throughput check or a documentation example.
- `cargo test --release -p iprob-tabular -p iprob-learning -p iprob-clustering --all-targets` passed 44 tests. Formatting and strict no-dependency Clippy passed for those three packages. The separate compiler example lint run allowed an existing while-condition lint in iprob's learner. An intermediate build during the prefix refactor failed to find the new method. The final clean build passed.
- Thirteen installed optional Python client tests passed. The native examples and client examples ran through save and replay. The [baseline check](../../benchmarks/evaluation/check.py) reproduced default archive and prediction fixtures. A clean rerun reproduced five result tables byte for byte. Timing varies with load.
- Follow the linked gallery, compiler and scale protocols for commands, visualizations, numerical tolerances and raw measurements. Public data caches and generated executables are external to the repository.
