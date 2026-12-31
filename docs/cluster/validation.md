# Can predicting new relations justify a split?

**A good predictor of future proximity can still invent populations in a uniform square.** Across five uniform clouds, choosing a quotient to compress relation labels saved 0.3839 bits per fresh pair. It chose multiple groups all five times. Even a split at the first coordinate's median saved 0.2441 bits. The native rule retained one group on every uniform sample.

[Trial records](../../benchmarks/cluster-validation/heldout.csv) · [Independent evaluator](../../benchmarks/cluster-validation/run.py) · [Fixture setup and limitations](benchmarks.md)

After preparing the learning cache and Python environment as in the benchmark, run from the repository root.

```sh
cargo build --release -p iprob-clustering
python3 benchmarks/cluster-validation/run.py
```

## Three populations

The CLI receives only feature coordinates. It fits the native proposals and selector on 500 observations, then assigns two additional populations using its nearest training point rule. The harness independently checks all assignments against dense Euclidean nearest search and applies the same extension to alternative partitions. Only the small benchmark uses dense matrices.

- Five synthetic discovery seeds 50–54 each have a fresh 500-row calibration cloud and a fresh 500-row query cloud with seed offsets 1,000 and 2,000. The clean sampler stratifies latent positions in all three runs. No discovery edges enter the relation targets.
- Wine uses the benchmark's fit-standardized 500 observations and 150 observations sampled from its separate test fold. Deduplicate test features, assert no match to training, and halve the remaining rows for calibration and query. These small subsamples overlap across trials. The quality threshold supplies an external decision outcome.
- Neither query outcomes nor query scores participate in the choice of representation. Calibration outcomes are used only by the explicitly supervised diagnostic and post-fit probes. The native discovery algorithm sees no generating labels at any point.

## Relation prediction

For each calibration anchor, a fair coin selects one of two sampling rules. One draws a uniformly random member of the six nearest neighbors within calibration. The other draws uniformly among all other calibration points, possibly hitting a neighbor. The prediction target is the coin. The only predictor is whether both endpoints have the same fitted assignment. Repeat from scratch on query anchors, finding neighbors solely within the query cloud.

A constant observation uses the known fair law. For other observations estimate a binary rate on each side of the same-group indicator with Jeffreys smoothing, adding 1/2 to both counts. Report the mean log base two of twice the assigned probability of the actual query coin. Positive values indicate improved log loss over the fair baseline.

For the experimental **code** rule, compare the constant one-bit code with a conditional code given access to the fitted alternatives and the endpoint pairs. In each same-group indicator bin with counts a and b, the calibration code length is

    log₂ B(1/2,1/2) − log₂ B(a+1/2,b+1/2).

Sum over bins and add ceil(log₂ M) bits to name one of M candidates. Select only if shorter than constant. A common flag identifying the code family cancels. This is an integrated binary likelihood for relation labels conditional on shared side information. It does not charge for transmitting coordinates, the training set or the clustering software. It is not a description length of the entire dataset. Candidate weights from the production model are unused. Computations here use floating-point logs.

| Dataset | Native bits/pair | Median bits/pair | Code bits/pair | Code selected a split |
|---|---:|---:|---:|---:|
| Original spirals | .3119 | .2553 | .5633 | 5/5 |
| Clean spirals | .2994 | .2401 | .5992 | 5/5 |
| Noisy spirals | 0 | .2197 | .3640 | 5/5 |
| Uniform | 0 | .2441 | .3839 | 5/5 |
| Gradient | 0 | .2365 | .3824 | 5/5 |
| High-dimensional noise | 0 | .0086 | 0 | 0/5 |
| Wine | 0 | .0549 | .0116 | 2/5 |

As a negative check, independently permute the calibration and query coin labels while keeping endpoints fixed. With the same chosen partitions, query gains averaged −.0034 bits for native and −.0098 for code over 70 trials. This checks whether prediction depends on genuine proximity. It cannot distinguish local smoothness from discrete structure. Anchor pairs reuse observations, so the bit counts are descriptive scores, without an independent-pairs significance claim.

## A different stopping question

Suppose instead we have a binary decision outcome available on calibration rows. A supervised **outcome** probe chooses among frozen alternatives using the same binary integrated code, now summed over the candidate groups and compared with one pooled binary code. Retain the index penalty. This is a separate downstream task. It is excluded from unsupervised benchmark scores.

To measure the value of reporting a probability under quadratic utility, estimate each group's calibration outcome rate with two pseudo-observations at the overall calibration rate. Compare held-out binary Brier against that overall rate. Entries below give mean reduction in loss for five seeds. Empty outcome fields in the raw data indicate unavailable labels, including the ambiguous bridge case.

| Dataset | Native | First-axis median | Relation code | Supervised outcome |
|---|---:|---:|---:|---:|
| Original spirals | .2480 | −.0018 | .2149 | .2487 |
| Clean spirals | .2500 | .0009 | .2497 | .2500 |
| Noisy spirals | 0 | −.0010 | .0179 | .0446 |
| Overlapping Gaussians | 0 | .1175 | .1147 | .1219 |
| Wine | 0 | −.0024 | .0114 | .0102 |

Independent fair outcomes supplied to the same supervised code selected a split on one of 70 trials. Mean Brier gain on their query outcomes was −.000088. Random controls share their seeded draws across same-size cases, so this fraction is not a calibrated false positive rate.

On the original spirals, better proximity prediction came with worse arm prediction. On overlapping populations a useful predictive distinction remained even when the native rule rejected a discrete split. Keep these criteria as explicit downstream diagnostics. Choosing a stopping objective requires deciding which future question matters.
