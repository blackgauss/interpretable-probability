# When should predictions become features?

The adaptive two-stage model accepted its second level on all five synthetic
replicates and rejected it on all five wine folds. The mechanism worked, but
neither task warrants making it the default. A single all-column tree won on
the synthetic task. Spending the same number of tree fits on a wider ensemble
won on wine.

## Reproduction

Generate Wine0 through Wine4 with the repository's benchmarks/learning/datasets.py
from the benchmark directory. The Wine fixture uses UCI red wine quality >= 6,
archive SHA-256 3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4.
Then run from the repository root.

```sh
cargo run --profile test -p iprob-learning --example hierarchy > /tmp/hierarchy.csv
```

The example accepts an alternative benchmark cache path as its first argument.
Its fixture reader only accepts the benchmark's numeric rows. The seeds are
71 through 75. Each synthetic replicate draws 1,600 independent examples of ten
uniform integer inputs in 0..100. When x0 < 50, use x1 < 30 as the class,
otherwise use x2 < 80. Flip each label independently with probability 1/8.
The last 320 examples are held out. Latent accuracy measures agreement with
the rule before noise. This evaluates functional recovery, not unique recovery
of a causal mechanism.

Identical inputs stay together. Roughly one fifth of each outer training
sample is reserved for validation. The rest is split into three groups. Each
group's four first-level probabilities are produced by trees fitted only on
the other groups. A single new four-tree model learns on these out-of-fold
vectors. The validation and test features come from a first-level model fitted
on all non-validation training rows. All fits use depth 4 and minimum leaf
size 12. With more than one tree, each tree draws half the input columns
rounded up. Each intermediate coordinate is the exact probability of class 1
in a particular partition. The next level can pool records from distinct
first-level leaves. The first model remains available for fallback or blending.

Choose the validation minimizer of binary Brier plus 0.002 for using the
second level. Allowed second-level weights are 0, 1/4, 1/2, 3/4 and 1, with
ties broken toward the lower weight. The penalty and maximum of two levels
are design choices. Validation chooses a weight before the held-out labels
are scored. Test scoring uses exact rationals up to final display rounding.
Scores below are arithmetic means over five folds or replicates. Wine folds
share training data. Small differences need further testing.

| Variant | Synthetic Brier | Latent accuracy | Wine Brier | Wine accuracy | Mean ms synthetic / wine |
|---|---:|---:|---:|---:|---:|
| Direct all-feature tree | .1220 | .9956 | .2038 | .7054 | 13 / 17 |
| Flat 4 | .1600 | .9456 | .1908 | .6992 | 38 / 44 |
| Flat 8 | .1549 | .9800 | .1867 | .7111 | 72 / 93 |
| Flat 16 | .1620 | .9713 | .1834 | .7292 | 163 / 199 |
| Flat 20 | .1659 | .9650 | .1833 | .7354 | 207 / 253 |
| Widest within measured adaptive time | .1590 | .9744 | .1846 | .7286 | 141 / 222 |
| Fixed second level | .1351 | .9669 | .1962 | .6998 | 184 / 240 |
| Equal blend | .1425 | .9656 | .1915 | .7035 | 184 / 240 |
| Adaptive | .1351 | .9669 | .1908 | .6992 | 236 / 286 |

Flat 8 matches the eight trees deployed by fixed composition. Its mean leaf
counts were 111.4 and 118.0, versus 111.4 and 119.2 for composition. Flat 16
matches the training row-tree count exactly. For n development rows, the
first fit uses 4n, the three cross-fits together use 8n and level two uses 4n.
Flat 20 matches the total tree count including cross-fits. These budgets do
not equalize feature width or rational arithmetic. The time control takes
the widest measured flat run within the adaptive time on each fold, without
using test scores. It is a retrospective budget comparison, not a deployed
scheduler. Times are approximate under concurrent load and include fitting
and prediction. Fixed and even share the same cached computation and exclude
the final blend. Adaptive includes validation selection and rejected work.
Changes to the training backend and system load may change timings and thus
the time control. Use the fixed work budgets for reproducible comparisons.

This negative control matters. Cross-fitting reduces leakage but training
on predictions still reduces access to the original distinctions. More
trees with random column subsets can also dilute a simple rule that needs all
three relevant features together. Neither strategy guarantees a better
representation. No production hierarchy API was added.
