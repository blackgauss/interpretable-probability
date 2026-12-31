# Shared-split learning benchmark

[Fold means, spread and resource comparison](RESULTS.md) · [per-fold measurements](folds.csv) · [paired budgets](budget.csv)

## Reproduce

Run from the workspace root on Linux with Rust, Python 3.11, curl and GNU time. Downloads go in the ignored cache and are checked against [SHA-256 digests](SHA256SUMS). Model files contain training-row identifiers. Keep that cache private.

```sh
cargo build --release -p iprob-tabular
cd benchmarks/learning
python3 -m venv /tmp/iprob-bench-env
. /tmp/iprob-bench-env/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python datasets.py
python run.py 0
python run.py 1
python run.py 6
python replay.py
python budget.py
python curve.py
python summarize.py --collect
python evidence.py
```

Use `python summarize.py` alone to redraw from committed measurements. For a smoke test, `python run.py 1 Wine` runs just the five wine splits and replaces cache/run1.csv. Rerun the full command before collecting.

## Data and splits

UCI dataset cards specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Input archives are not redistributed. See [datasets.py](datasets.py) for source URLs and transformations.

| Dataset | Rows used | Task and scope |
|---|---:|---|
| [Bank Marketing](https://doi.org/10.24432/C5K306), Moro and colleagues | 4,521 | Subscription from bank.csv excluding duration. Other contact variables remain. Random row splits cannot establish future or new-client performance. |
| [Wine Quality](https://doi.org/10.24432/C56S3T), Cortez and colleagues | 1,599 | Red wine, quality at least 6. |
| [Spambase](https://doi.org/10.24432/C53G6X), Hopkins and colleagues | 4,601 | Spam label, supplied frequencies. |
| [Wisconsin Diagnostic](https://doi.org/10.24432/C5DW2B), Wolberg and colleagues | 569 | Malignant label, sklearn 1.9.1 breast_cancer.csv (`fed3eb72d0575ef6192293f5093c6e801b1476b577d0386bf4455504522172ed`). Benchmark only, no clinical use. |
| [Adult](https://doi.org/10.24432/C5XW20), Becker and Kohavi | 3,000 / 1,000 | Income above $50K, official train/test. Question marks retained as a category. |
| [California Housing](https://ndownloader.figshare.com/files/5976036), Pace and Barry | 3,000 / 1,000 | Raw eight features from cal_housing.data, value divided by 100,000. Random sample, no geographic holdout. Archive from sklearn's Figshare source. No explicit reuse license established here. |
| [HAR](https://doi.org/10.24432/C54S4K), Reyes-Ortiz and colleagues | 1,500 / 750 | Six activities, official subject-disjoint train/test. First 40 supplied features rounded to six decimals. |
| [MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz), LeCun, Cortes and Burges | 1,500 / 750 | Digits, official train/test. Sum 4×4 blocks to obtain 49 features. Google mirror, no explicit reuse license established here. |
| [Covertype](https://doi.org/10.24432/C50K5N), Blackard and Dean | 3,000 / 1,000 | Seven classes. Random rows streamed from 581,012. No geographic holdout. Copyright Jock A. Blackard and Colorado State University. |

First four tasks use shuffled stratified five-fold groups of identical feature rows, seed 71. Each remaining dataset uses two draws without replacement, seeds 71 and 72. Draws may overlap. Labels start at zero. Every estimator gets the same train/test rows and same train-only one-hot schema. Unknown categories have zero indicators. The earlier four-dataset prototypes used an additional internal validation split. These native runs use every outer training row with fixed hyperparameters.

## Models and fairness

All models have zero tuning trials. Seeds are 71 plus the zero-based fold. The one-tree native fit and sklearn CART share maximum depth 5 and minimum leaf size 12. Native6 averages six half-column subsets rounded up. Multiclass native trees use one-vs-rest splits per class and average the empirical class laws, so six subsets require six times the number of classes in trees. Linear means standardized logistic regression or ridge. Constant uses training frequencies or mean. Forest, CatBoost and XGBoost use 300 trees or rounds on the first four tasks, 40 on the others. CatBoost sees one-hot inputs here. This design compares fixed recipes and cannot establish optimized rankings.

The separate binary CPU experiment grows a single-threaded sklearn forest in batches up to the corresponding Native6 fit CPU time, capped at 1,500 trees. Keep the last completed prefix and discard the overshooting batch. Total benchmark time includes discarded work. Both CPU clocks include training CSV parsing. Native CPU includes process startup and serialization. Forest starts after Python imports, keeps its model in memory and incurs warm-start overhead. Inspect achieved CPU rather than assuming exact equality. Main table elapsed times include CLI process and I/O costs for native models, in-memory calls for Python estimators. Concurrent work makes these rough engineering observations. RSS comes from GNU time on the native fit process only.

Metrics use numeric probabilities, log loss clipped by sklearn, top-class confidence ECE in ten fixed bins and Brier defined as half the sum of squared class errors per row. Binary Brier equals positive-class Brier. AUC is macro one-vs-rest for multiclass. Overlapping training folds preclude treating scores as independent trials.

The optional `python repeat.py /path/to/prior/scores.csv` compares the first four datasets' conventional ensemble baselines with the earlier experiment. Maximum deviation over 60 matched model/fold pairs was below 5e-9 for ROC AUC and Brier (rounding in the new CSV).

For scoring, predictions are converted to float64 and each probability row is normalized before computing log loss, so sklearn clips at the same precision for every estimator. The supplementary sample-size study uses label-blind nested prefixes of randomly shuffled training rows and a fixed outer-training one-hot vocabulary. It measures reduced labeled sample size given that vocabulary, not fully refitted preprocessing or an acquisition policy. The holdout never participates in encoding or training.

## What to watch for

The [matched results](RESULTS.md) show a tradeoff. Averaging six feature subsets improved mean ranking on seven of eight classification problems and worsened it on Covertype. Under the binary fit CPU ceilings the forest had higher mean AUC on three of four tasks. The six-subset model also lagged all three large ensembles on California Housing.

Ranking can conceal poor probabilities. On the pooled-pixel MNIST subset, Native6 had mean AUC 0.971 and accuracy 79.9%, but ten-bin calibration error 0.556 versus CatBoost's 0.052. In this implementation every class-specific partition contributes its **entire** class distribution. Many partitions designed to separate other digits can dilute the winning class. The benchmark establishes underconfidence here; attributing it to a particular design choice would require an ablation.

[Independent replay](EVIDENCE.md) uses training CSV rows and exact rational arithmetic to verify the first holdout row per native model, including the path, excluded count, support, empirical target and exact aggregate. This is a spot check across all fits, not an exhaustive proof. `replay.py` separately reruns prediction on every test row after loading each model, checks the aggregate scores against those from the first run and updates inference times. These second-pass measurements use the buffered CLI. They are not controlled speedup measurements.
