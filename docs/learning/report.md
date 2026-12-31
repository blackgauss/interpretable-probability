# What can we learn from finite observations?

This report describes the original release at 21fd38a. See [weighted learning and evaluation](foundations.md) for subsequent work.

**The strongest result is that the same fitted object can predict a new case, show the observations supporting it and answer a decision question.** The biggest obstacle to wider use is the cost of dense data and retained evidence. Predictive quality also depends on which distinctions the representation preserves.

[Install and try it](README.md) · [Architecture and mathematical mapping](architecture.md) · [Development record](progress.md) · [Interactive wine model](../../benchmarks/empirical/wine.html)

## 1. How much came from the mathematics?

No new foundational primitive was needed. Rows form a finite empirical population. A fitted rule labels each row by a leaf, inducing an Information partition. Counts in a leaf give an empirical conditional law or a target mean. Several rules can contribute equally to a prediction. A probability Arrow on a reference population supports inversion and comparison with the utility of discarding the observation. The choice of reference population and utility matters.

The existing native tree learner supplies splits. New Rust code handles data, retaining the fitted rule, estimating leaf laws, mixing them, selecting depth and exposing evidence. Python calls the same executable. Exact rational arithmetic preserves the stated empirical calculation. It supplies no guarantee of calibration, unbiased discovery or causal relevance.

## 2. Which abstractions earned their place?

- A schema fitted once on training data makes missingness, category vocabulary and prediction on new rows explicit. Indexed views keep group and split membership inspectable.
- A reusable assignment rule bridges an observed partition and future cases. A partition of training IDs alone cannot do that.
- Leaf statistics and row IDs allow independent replay. A validation-selected depth gives a concrete cost for simplifying a model.

The [transfer experiments](../../crates/iprob-learning/examples/transfer.md) show where reuse stops. On 500-point spirals, combining local partitions with Information::shared achieved adjusted Rand index 1 at six neighbors across five seeds. Twelve neighbors joined the arms, as did heavy noise at six. Neighborhood proposals used floating-point geometry and quadratic search. On unseen grid layouts, remembering a key encounter resolved door ambiguity under fixed pickup dynamics. That memory was supplied. Neither result establishes a universal representation learner.

## 3. Where does it scale?

![Measured scaling](../../benchmarks/empirical/scaling.svg)

The [scale runs](../../benchmarks/empirical/README.md) reached one million two-feature rows in 9.06 seconds and 903 MiB peak RSS for a two-leaf tree. Loading the model and predicting 1,000 rows took 10.505 seconds with unbuffered deserialization and 0.464 seconds after reading into memory, with identical predictions. These are individual runs under varying load. Training took longer in the second run. The read optimization trades temporary memory for fewer reads.

A separate 1,000-row, 128-column run finished in 0.37 seconds without constructing the nominal 2^128 product. Distractors repeat. Dense encoding still costs rows times columns and evidence grows with rows times trees. The default ten-million-cell guard limits matrix shape, not total RAM.

### What the compiler checked

The [reproduction commands](../../benchmarks/empirical/README.md) cover two distinct claims.

- For a routed case the three class probabilities were 7/12, 1/4 and 1/6. Off, on and auto agreed in all nine checks. Replay accepted valid certificates and rejected modified answers. A malformed input law was refused. Verification starts at the exported tables after routing. The source CSV, fit and routing require independent checks.
- In the 1,024-input modular parity example, both modes avoided global enumeration and agreed on the answer. Discovery reduced peak entries from 648 to 38 and multiplications from 130,952 to 8,186. Certificate size increased from 3,174,011 to 3,472,351 bytes. This is evidence of reduced intermediate work on a structured program. It establishes no tabular training speedup.

## 4. When did hierarchy help?

In the [two-level experiment](../../crates/iprob-learning/examples/hierarchy.md), validation accepted a second level on all five synthetic trials. Binary Brier fell from 0.1600 for four flat trees to 0.1351. A single tree with all features did better at 0.1220. On wine the selector rejected the second level in every fold. Flat four scored 0.1908, fixed composition 0.1962 and a flat sixteen matching row-tree work 0.1834. Cross-fitting costs work and predictions can erase distinctions needed later. Keep composition experimental until it beats strong flat controls. This test allowed one extra level.

A separate [pooling experiment](../../benchmarks/empirical/pooling.csv) found modest gains from four pseudo-observations on three of four tasks. Adaptive pooling failed to consistently improve on fixed shrinkage and flagged rounded arithmetic in all 20 fits. It stays outside the exact default path.

## 5. How simple and inspectable are the models?

For the [first held-out wine](../../benchmarks/learning/EVIDENCE.md), the six matching groups range from different tests on alcohol and sulphates to a path using density and residual sugar. Their fractions average to 936667/2023680, about 46.29%. Rows can recur across trees. An independent CSV calculation verified 490 paths, memberships and estimates for one held-out case per native fit.

![Simplification costs](../../benchmarks/empirical/simplicity.svg)

[Depth selection](../../benchmarks/empirical/pruning.csv) reserved an inner validation sample and allowed 0.005 additional binary Brier there. Lower loss is better. These six-tree means use smaller training sets than the main comparison.

| Dataset | Full leaves | Selected leaves | Full test Brier | Selected test Brier |
|---|---:|---:|---:|---:|
| Bank | 106.4 | 12.0 | .0896 | .0941 |
| Wine | 149.0 | 81.4 | .1830 | .1874 |
| Breast | 47.8 | 32.4 | .0458 | .0487 |
| Spam | 133.2 | 112.8 | .0708 | .0732 |

On Bank, mean encoded features used fell from 26.6 to 3.2 and occupied joint leaf states from 183.8 to 5. The rule description shrank from 2,880 to 321 bytes excluding evidence. Validation bought substantial simplicity at a measurable test cost. Wine and Bank single-tree roots repeated across all five folds, while the most common Breast root occurred twice. A conventional tree also has readable paths. We demonstrated compression and auditable predictions, without measuring a human comprehension advantage.

## 6. How competitive is it?

[Full scores and learning curves](../../benchmarks/learning/RESULTS.md) · [Split and resource protocol](../../benchmarks/learning/README.md) · [Fold measurements](../../benchmarks/learning/folds.csv)

The 240 evaluations cover eight configurations on 30 splits across nine datasets. Four tasks use five folds grouped by identical predictors. The other five use two subsamples with possible overlap. HAR holds subjects apart. Fixed settings and shared inputs make these comparisons reproducible. They do not estimate each library's tuned ceiling.

Six subsets improved mean AUC over one native tree on seven of eight classification tasks. Covertype declined. Adult AUC was .9045 versus .9042 for random forest, effectively tied. On Bank it was .7365 versus .7609 for CatBoost. Housing RMSE was .7108 versus .5419 for XGBoost. Condensed MNIST illustrates why ranking alone can mislead. Native AUC was .9705 but accuracy was about 80% and ten-bin calibration error about .56. Investigate multiclass averaging before relying on probabilities. The [approximate CPU comparison](../../benchmarks/learning/budget.csv) also favored forests on three of four tasks. There is no broad accuracy or sample-efficiency win.

## 7. Which workflows could switch today?

Use the native package for modest, equal-weight tabular classification or regression where a fitted tree or small mixture suffices. It supports reusable encodings, held-out predictions, export, inspection, support tracing and classification decision analysis. Try a single tree first. Compare probabilities on held-out cases before adopting a mixture. The Python client requires a native executable and incurs process and serialization costs. It does not implement the full scikit-learn estimator, pipeline, search or transformer interfaces. Keep established tools for those workflows and for tasks where the baselines performed better.

## 8. Production priorities

1. Protect evidence. Model files retain row IDs and statistics. Use trusted inputs and restrict access. Separate a compact serving artifact from permissioned evidence and add provenance verification.
2. Validate multiclass calibration, distribution shift and rare-group behavior on larger independent samples. Add weighted fitting before targeting survey workflows. Weighted empirical measures already exist.
3. Reduce dense memory and subprocess overhead with sparse or columnar execution, streaming and an in-process binding. Measure wide, high-cardinality data under repeated resource-controlled runs.
4. Extend proof coverage to assignment and source statistics. Require equal-budget improvements before promoting hierarchy or automatic symmetry search into default fitting.

## Verification record

Workspace library and integration tests passed 332 with one ignored. Documentation tests passed 35 with one ignored. Release tests for the three new crates, transfer checks, targeted overflow regression, formatting and Clippy checks on the new crates passed. The clean Rust consumer, installed CLI and five isolated Python tests passed. The benchmark replay also checked all held-out predictions across 240 depth and fold configurations. See the [benchmark instructions](../../benchmarks/empirical/README.md) for reruns and interpretation of the measurements.
