# Cost of comparing partitions

The [native example](../../crates/iprob-clustering/examples/evaluation_scale.rs) runs three separate workloads in release mode. [Recorded processes](../../benchmarks/evaluation/scale/measurements.csv) use ChaCha8 seed 71 and the same uniform planar coordinates as the earlier [sparse fit](../cluster/report.md). Each cell below gives a median of three runs on a shared machine. Input generation precedes the timer. Peak resident memory covers the whole process. These timings describe this implementation on these data. The 100k fit times ranged from 2.76 to 6.05 seconds.

![Observed fit, comparison and cross-validation costs alongside formal and realized cell counts](../../benchmarks/evaluation/scale/scale.png)

## Cached observations

| Rows | Sparse fit | Compare all cuts | Serialize comparisons | Peak MiB |
|---:|---:|---:|---:|---:|
| 500 | 9.07 ms | 3.60 ms | 21 µs | 3.8 |
| 1,000 | 13.94 ms | 5.08 ms | 13 µs | 4.6 |
| 10,000 | 171.66 ms | 39.02 ms | 11 µs | 18.4 |
| 100,000 | 2,765.73 ms | 359.64 ms | 22 µs | 156.7 |

Each fit selected one block. At 100k, geometry made 6,738,251 distance checks and retained 889,443 sparse edges. The 27 cuts used 2.7 million labels. The timer covers calling iprob_learning::representation::compare separately for each one against the incumbent, with exact unit masses, yielding a total of 106 occupied joint cells. The comparison reports serialize to 4,102 bytes, excluding the model and labels. Reusing the existing information operations avoided a second optimized counting path. Even repeated observation construction here took substantially less time than discovering the candidates.

## Independent product stress test

For even n, partition rows into consecutive pairs. Shift the pairing cyclically by one row for a second observation. Each observed pair of labels is unique. The two observations each put two of n possible second draws with a given first draw. They agree on just one of those, the first row itself. Disagreement with replacement is therefore exactly 2/n. The example checks both this answer and the joint width. At n = 100,000, there are 2.5 billion formal joint cells and 100,000 observed cells. The comparison took 35.8 ms with 22.7 MiB peak memory, including generated coordinates. The memory measurement rules out even a full bit per formal cell. This is a finite population test, separate from [compiler evidence](compiler.md).

## Optional guarded evaluation

Each successful run includes the full standardized refit, five validation folds, a stability check, numerical densities, kernel reference and policy decisions. Instrumentation on stderr sums microseconds within the five folds. Refit includes routing and two smaller fits on the first fold. The remaining time includes full-data fitting and report assembly. The final serialization column is separate. Individual medians need not sum to the total.

| Rows | Evaluation | Fold refits | Gaussian | Kernel | Serialize report |
|---:|---:|---:|---:|---:|---:|
| 500 | 77.77 ms | 46.82 ms | 5.35 ms | 13.31 ms | 52 µs |
| 1,000 | 148.88 ms | 73.32 ms | 8.15 ms | 45.18 ms | 64 µs |

At 1k the kernel stage visits 800,000 training-query pairs across all folds, accumulating three bandwidths per pair. Its coordinate budget is 1.6 million. At 10k and 100k that demand becomes 160 million and 16 billion respectively. The 100 million default guard refused those two evaluations in 0.78 ms and 8.21 ms before any fold refits. Neither refusal constitutes a successful large cross-validation run. The kernel stage is the main quadratic exposure, while the sparse cached comparison still works at those sizes.

## Reproduce

Run from the repository root using GNU time and the [benchmark environment](gallery.md). The scripts overwrite the measurement and plot files. Use a separate worktree to preserve the original evidence.

```sh
cargo build --release -p iprob-clustering --example evaluation_scale
python benchmarks/evaluation/scale/measure.py
python benchmarks/evaluation/scale/plot.py
```

## Optimizing the optional path

The tables above are the initial profile. We then cached Gaussian fits by canonical label vector within each fold and changed kernel accumulation to maintain the running maximum and sum of scaled exponentials. This avoids taking a logarithm for every pair. Each query still visits all training points and takes one final logarithm per bandwidth.

[Seven interleaved runs](../../benchmarks/evaluation/scale/profile.csv) at 1,000 rows took median 163.57 ms before and 139.19 ms after. Kernel time fell from 49.13 to 28.39 ms. Across all 562 historical, fresh and real trial records only kernel scores and their descriptive standard errors changed, by at most 4.27 × 10⁻¹⁴ bits. Choices and all summary scores matched. The independent small SciPy oracle also passed. Machine load varies, so compare interleaved pairs within this run.

For a new paired profile, build the same evaluation_scale example in an isolated checkout with the original density.rs and validation.rs from commit 7378366 and in this checkout. Pass the two release executable paths in that order to `python benchmarks/evaluation/scale/profile.py`. It overwrites profile.csv.
