# Scaling, representation size and evidence

Run from the repository root. The data experiments use the training and test CSVs produced by the [shared benchmark](../learning/README.md). Run that first through the one- and six-subset fits. Raw inputs and model files are deliberately ignored. A fresh checkout can draw the aggregate plots using just Matplotlib and the small tracked measurements.

```sh
cargo build --release -p iprob-tabular
cargo run --release -p iprob-train --example structure
python3 benchmarks/empirical/scale.py
python3 benchmarks/empirical/pruning.py
cargo run --release -p iprob-tabular --example pooling
python3 benchmarks/empirical/explorer.py
python3 benchmarks/empirical/plot.py
cargo build -p iprob --example compile_representations
python3 benchmarks/empirical/compiler.py
target/debug/examples/compile_representations check
target/debug/examples/compile_representations one tree/mod8/n1024/s900/parity on
target/debug/examples/compile_representations one tree/mod8/n1024/s900/parity off
```

Scale and pooling print CSV to stdout. The archived [unbuffered](before.csv) and [buffered](after.csv) measurements each represent a single run. For the earlier read path replace serde_json::from_slice over fs::read with serde_json::from_reader over a directly opened File in the tabular CLI. The input has one binary label equal to the first feature and deterministic binary distractors. The 128-column case repeats distractors. It illustrates avoiding a nominal product of 2^128 values without claiming that the intrinsic information is 128 bits. GNU time measures peak RSS. Each CLI call includes process startup. Prediction includes reloading, validating every supporting ID and emitting exact output. The before and after times are observations under differing concurrent load. Only the read path was optimized in that comparison. Do not interpret changes in training time as a speedup.

[Pruning](pruning.csv) uses a separate protocol from the main leaderboard. Each of 20 outer training folds has approximately one fifth of its rows reserved by a stable hash of all encoded predictors. Identical rows stay together. The one-hot vocabulary is fixed at the outer training stage. All six prefix depths, including constant depth zero, use only the inner fit rows for counts. Train the unpruned tree, prune manually and independently rerun with validation to check that the selected prefix produces identical predictions. The tolerance is 0.01 in two-coordinate loss, or 0.005 binary Brier. Verification reconstructs the exact average on every held-out row. The test labels play no part in choosing depth. Full-depth comparisons here use the same reduced inner fitting population.

- Leaves counts all component leaves. States counts distinct joint leaf tuples seen on the test population. It does not enumerate their product.
- Features counts distinct encoded split columns. Rule bytes measures UTF-8 JSON bytes of split indices, thresholds, structure and predicted fractions only. This is a reproducible description size, not an optimal code.
- Entropy is the observed Shannon entropy of the leaf tuple. It measures distinctions, not information about a true target. Compare Brier separately. Mean range averages the largest minus smallest positive-class probability across trees on each test row. It measures disagreement, not a confidence interval.
- The [wine explorer](wine.html) is self-contained. It uses the first test observation of the first main fold. It shows actual prefix outputs for the six-subset fit with all outer training rows.

[Pooling](pooling.csv) compares unsmoothed binary single trees, four pseudo-observations at the fit-set mean and iprob::pool with equal initial weights at strengths 1, 4, 16 and 64. The prior center and the partitions themselves come from the same training sample. These are exploratory empirical Bayes estimates conditional on selected partitions, not credible intervals with guaranteed coverage. All 20 adaptive fits returned exact=false for the shared law. The library rounds long products and final scoring uses floating point. This branch stays outside the exact prediction API.

The compiler script trains a small model with three classes, then exports one event per class for the same row. Check direct predictions against compiled output in every mode, replay each proof and make sure corruptions are refused. The proof starts from the emitted finite tables. Keep the original model and CSV if you need to check how those tables were obtained. The large parity example is an independent synthetic compiler test.
