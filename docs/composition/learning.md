# Learning from forecasts

Use a binary forecast in two different ways. For a random outcome passed to a downstream channel, wire the variable once and marginalize. For a learner that observes confidence itself, evaluate the upstream law and pass its positive probability as one exact number. The negative probability is its complement. Two rows with probabilities 1/10 and 4/10 collapse to the same hard label, but a tree on the probabilities can separate them.

See [the two-stage round trip](../../crates/iprob-models/tests/learning.rs). A counted categorical source produces a distribution on each observation. For each downstream stage the fitted tree is frozen with an ordered support mapping each input symbol to its exact upstream probability. The compiled graph routes on that deterministic mapping. It does **not** train on draws or divide an observed row among hypotheses. The exported classifier stores the resulting threshold decisions, so keep the numeric support separately for inspection. Recompute it and refit dependent stages if upstream parameters change. This example tabulates one small input axis. It is not a general way to export confidence features on an exponential input product.

The [learning module](../../crates/iprob-models/src/learning.rs) reuses iprob-learning weighted threshold trees and validation scoring. It estimates a conditional class frequency by minimizing weighted squared error within a leaf, optionally shrunk toward the stage's fit-set frequency. Threshold search is greedy. A fitted head is itself a normal tree with the same prediction, prefix simplification, serialization and compilation adapters as before. This is predictive stacking. No posterior on model truth or uncertainty in fitted parameters follows. A jointly fitted latent diagram addresses a different question about hidden values.

## Run

From the repository root run `bash scripts/composition-learning.sh` offline. Add `--real` for the pinned UCI archive (requires curl, unzip and sha256sum). The native examples are also directly runnable with `cargo run --release --locked -p iprob-models --example noisy` or `--example real -- path/to/day.csv`. The real example without a file uses the simulated table. No Python, GPU or test labels are needed to fit these models. The [protocol](learning-protocol.md) specifies all splits and scores. The [shared driver](../../crates/iprob-models/examples/shared/mod.rs) checks numeric time blocks and unique sample IDs before fitting. It uses a separate fit population for each depth and never refits on validation or test labels. The caller must align every score to its original row and disclose all groups. If times and groups conflict, exclude crossing groups before training. The guard rejects overlaps but cannot detect dependence missing from the supplied keys.

The simulated and real runs freeze both stack trees on the first two held-out days. Each day indexes the same calendar, weather and intermediate forecast features wherever they occur. The example reloads the exported graph, compares both compiled probabilities to the original fitted predictions for each day and replays all four proofs. These certify inference given the frozen threshold decisions. They do not certify training or construction of the support.

## Recorded outcomes

Single-coordinate test Brier, lower is better. Episode columns show mean and range over three seeds. Equal seeds pair the underlying randomness between channel settings. The generator supplies the hidden bit, sign and payoff mechanisms to the oracle only. The fitted models see a categorical sign and another sign treated as a scalar. For the flat comparison, the categorical key is appended as one numeric column. The hard cascade thresholds each probability above 1/2, while routing chooses the more confident forecast. Validation compares exact rational scores and reports reasons. Printed log loss and calibration use floating-point reporting only.

| Method | Errors .2 and .2 | Errors .1 and .4 | UCI test |
|---|---:|---:|---:|
| Constant | .2516 [.2497,.2549] | .2516 [.2497,.2549] | .2423 |
| Counts | .2259 [.2174,.2348] | .2126 [.2105,.2168] | .1682 |
| Tree | .2281 [.2190,.2338] | .2501 [.2491,.2519] | .2515 |
| Flat | .2155 [.2066,.2285] | .2143 [.2124,.2173] | .1989 |
| Average | .2207 [.2170,.2267] | .2224 [.2207,.2238] | .1828 |
| Route | .2252 [.2174,.2348] | .2126 [.2105,.2168] | .2180 |
| Hard | .2174 [.2050,.2286] | .2128 [.2082,.2183] | .1815 |
| Soft | .2174 [.2050,.2286] | .2141 [.2117,.2183] | .1578 |
| Deeper | .2164 [.2035,.2275] | .2130 [.2082,.2198] | .1961 |
| Validation choice | .2169 [.2035,.2285] | .2118 [.2082,.2168] | .1961 |
| Generating law | .2138 [.2004,.2270] | .2107 [.2047,.2171] | unknown |
| Incorrect duplicate | .2197 [.2104,.2348] | .2129 [.2068,.2201] | — |

For equally reliable contradictory reports the fair posterior predicts reward with probability 1/2. Counting the first positive twice forces the posterior on the hidden bit to 4/5 and the reward to 13/20. Mean Brier on contradictory episodes rose from .2500 to .2679 under that error. Confidence features need not help when each sign only admits two outputs. Validation chose deeper, flat and hard in the first setting, then hard, counts and counts in the second.

The real series is Hadi Fanaee-T's [Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), UCI repository, DOI 10.24432/C5W894. Chronological demand changed. Validation selected the second stack, which lost to the simple calendar expert on the later test days. Its Brier on consecutive 42-day blocks was .2036, .2157 and .1690. On the first test day, the calendar and weather experts predicted 1/6 and 1926/5621. The first stack output 221/500. The selected second stack combined these three scores and predicted 13/20, a false positive at threshold 1/2. The soft stack's better test score is retrospective. It was not the chosen model.

On the baseline development machine, release binaries built with LTO off and 16 codegen units took 0.84 s and 8224 KiB peak RSS for the six noisy runs together, 0.12 s and 8336 KiB for UCI and 0.07 s and 7164 KiB for simulation (single observations using GNU time). These measurements exclude network access and the Rust build. They include the four replay checks on each calendar dataset.

## Supplemental pure-noise check

After the original comparison we added independent fair errors on both channels. In all four report patterns the compiled generating law, direct inference and explicit likelihood calculation agree on 1/2. The observed Brier scores of the selected predictors were .251073, .250758 and .250214 against .250000 for that law. Validation chose hard, counts and constant respectively. The selector can stop at a constant, but finite samples can also reward accidental differences. A tolerance on validation loss provides no guarantee of recovering the absence of structure.
