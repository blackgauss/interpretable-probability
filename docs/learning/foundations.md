# Weighted learning and evaluation on later cohorts

[Practical guide](practitioner.md) · [Architecture](architecture.md) · [Rerun all experiments](../../benchmarks/foundations/README.md) · [Development log](foundations-log.md)

The work addresses practitioner requests 1–5 and 7 from the feedback on 21fd38a. Rust implements every calculation. The CLI and optional Python package expose the same code. No new mathematical primitives or required dependencies were introduced. Request 6, packaging pooling, stacking and clustering, remains outside this release.

## What changed for a rare event

If half the population has risk 2% and half 14%, a correct-guess utility always chooses the negative class. Information gain under this utility is zero. With false positives costing 1 and misses costing 9, ignoring both groups costs 0.72 on average. Acting only on the second group costs (0.18 + 0.86)/2 = 0.52. The exact gain is 1/5. Binary Brier reduction is 9/2500. The [tests](../../crates/iprob-tabular/tests/foundations.rs) get these figures for a proxy that never occurs in the tree. The [evaluation tests](../../crates/iprob-learning/src/evaluation.rs) check ties, invalid inputs and agreement with inversion and decision value under a weighted prior.

## What happened on later, previously unseen people

The [generator](../../benchmarks/foundations/fixture.py) creates 4,200 rows with 333 positives, repeated observations, raw counts, a stable risk factor, its duplicate, independent noise, a reversing segment effect and a future app category. No practitioner data were supplied or used. Day cuts 72 and 96 produce the following [observations](../../benchmarks/foundations/cohort.json).

| Population | Rows | People | Mass | Days |
|---|---:|---:|---:|---|
| Fit | 2,472 | 864 | 7,347 | 0–71 |
| Validation | 744 | 288 | 2,260 | 72–95 |
| Test | 744 | 288 | 2,187 | 96–119 |
| Excluded later appearances | 240 | 216 | 701 | 72–104 |

The retained populations share no people. Validation selected depth 1 with zero tolerance. Test outcomes were hidden from selection. Flipping every test label and repeating the split and fit gave identical model bytes.

| Predictor | Weighted held-out binary Brier, lower is better |
|---|---:|
| Constant | 0.062355 |
| Full depth 6 | 0.060152 |
| Selected depth 1 | 0.059115 |

On this seed the full fit also beat the constant. The selected tree used only risk. The first held-out case crossed the 1/2 threshold. The 1,019 matching fit rows carried 3,025 units of mass, including 429 positive units, giving 39/275. The previously unseen app level triggered a diagnostic even though the selected rule never tested it. Across the test set 62 such cells were flagged. Observing the unused proxy gave zero accuracy gain and an estimated 2047/13365 improvement under the cost-sensitive decision. That latter number uses model-implied laws. It is not a realized return.

The [independent replay](../../benchmarks/foundations/verify.py) checks memberships against source CSV, losses against Python fractions, model save/load, predictions, split IDs, diagnostics, actions and the event exported by all interfaces. The compiler accepted the weighted event and rejected a modified answer. Proof coverage begins after routing, at the supplied component probabilities. It does not establish training provenance, routing correctness or future accuracy.

## Timing and memory

In the [optimized release runs](../../benchmarks/foundations/after.csv), keeping 10,000 counted rows instead of expanding to 49,996 produced identical exact answers on 10,000 queries. Fit took 0.086 seconds versus 0.303 seconds at the median, roughly 3.5× faster. Peak fit RSS was 13,600 versus 50,060 KiB. The saved artifact shrank from 290,123 to 90,144 bytes. The compressed artifact retains row masses. This workload intentionally has repeated predictors and low cardinality.

Initial [base](../../benchmarks/foundations/before.csv) and [development](../../benchmarks/foundations/initial.csv) runs exposed extra prediction work. Single trees now reuse their leaf law directly. The final separate batches also showed slower fitting and client loops, so we alternated versions in [six paired trials](../../benchmarks/foundations/paired.csv) to reduce sensitivity to changing load. Medians and observed ranges follow in seconds.

| Work | Base | Current |
|---|---:|---:|
| CLI fit 100k | 0.628 (0.613–0.706) | 0.647 (0.625–0.739) |
| CLI reload and predict 10k | 0.081 (0.078–0.084) | 0.062 (0.059–0.064) |
| Python 64 splits and fits | 1.802 (1.757–1.924) | 1.794 (1.759–1.808) |

Fit was about 3% slower at the median, with substantial overlap. Prediction time fell about 24%. No Python speedup is established. CLI startup including the timing wrapper was about 2.4 ms in the optimized batch. The 100k unweighted fit used 96,872 KiB versus 94,820 before, and model bytes rose from 590,176 to 590,286.

The [old](../../benchmarks/foundations/native-base.csv) and [current](../../benchmarks/foundations/native-current.csv) in-process runs exclude CSV and process overhead. At 10k and 100k rows respectively, median fitting changed from 45.8 to 42.4 ms and 446 to 469 ms. Applying a 100k-trained model to 10k rows fell from 37.7 to 17.8 ms (about 561k rows/s). These are narrow single-tree benchmarks. Fractional mass, many trees and wide encodings have different costs.

## What transfers to representation discovery

The [native comparison](../../crates/iprob-learning/examples/decisions.md) takes one weighted population and evaluates trivial, tree and neighborhood Information partitions. Their group counts are 1, 2 and 3, requiring 2, 4 and 6 grouped class cells. In the signal case accuracy gains are 0, 0 and 1/3. The tree still reduces binary Brier by 1/18. All gains vanish when all labels are negative. Geometry sees coordinates alone. The evaluation uses existing labels on that population and the graph has no out-of-sample assignment. This simple null case checks arithmetic. It cannot detect spurious clusters in a noisy cloud. Future work needs predictive objectives, null comparisons and scale selection on independent data.

## Verification and open risks

- Workspace library and integration tests passed 346, with one machine-specific throughput test ignored. Doctests passed 37, with one interface sketch ignored. Release tests for the four touched crates plus transfer example checks passed 69. The isolated client passed eight tests. The new tutorial and cross-interface replay ran successfully.
- Rust formatting passed on the changed files. Ruff passed. Strict Clippy passed on data, learning and tabular. Ordinary Clippy passed on train with seven existing warnings in linear regression, Markov chain, naive Bayes and ridge. Denying all warnings there still fails. None were in the changed decision tree.
- First, protect serialized row evidence and validate population choice. Count weights assume the declared mass semantics. They do not correct selection bias. Second, test calibration and drift on additional independent data. Third, address dense encodings, arbitrary precision growth, retained evidence and subprocess overhead before scaling wide workloads. Finally, test representation selection against noisy nulls before packaging clustering.
