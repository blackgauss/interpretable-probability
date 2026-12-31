# Empirical learning development log

Started from 891791a on codex/empirical-learning. All work stays separate from main.

## Audit and baseline

- The core models a learner as a function of Counts producing an Arrow. Use observed rows as the empirical population. Never enumerate all combinations of feature values.
- Reuse iprob-train's exact DecisionTree (including its integer path), Model interface and MSE. A leaf ID only describes a sample until the fitted routing rule is preserved.
- The symmetry report found direct counting competitive. The relations report rejected explicit lists. Do not add solver costs by default. The partition oracle and the unfinished representation compiler demonstrate verification techniques but do not yet establish a production performance advantage.
- Use one fitted encoder, one prediction engine, and one persistence contract from Rust through Python. All fit-dependent transforms must exclude evaluation rows. Keep row evidence local to the model. Treat model files as sensitive.
- Baseline before new code, GNU time elapsed seconds and peak KiB, one run each of the cached /tmp/iptext/native/target/release/native on fold 0 inputs with stdout discarded. Wine 0.42 / 9092, bank 2.80 / 34668, Wisconsin 0.26 / 5668, spam 3.68 / 39180. This legacy harness fits six depths and twelve subset trees plus traces. It is a workload reference, not a like-for-like speed claim.

## Milestones

1. Extracted native tree topology and checked equivalence. Built the empirical, learning and CSV layers and added persistent routing and evidence.
2. Tested held-out assignments and cross-fitted composition. Kept recursive learning experimental after comparison against wider flat controls. Tested geometry and movement on unseen layouts.
3. Added grouped splitting, fitted-event export, CLI inspection and Python deployment. Independent reviews led to shape checks, overflow protection and stronger evidence checks.
4. Ran nine real tasks and independent CSV replay. Measured a million-row read bottleneck, switched to buffered input and checked exact output. Compared validation simplification and shrinkage.
5. Replayed compiled answers and corruptions, exercised a clean Rust consumer and isolated Python installation, and ran workspace tests. See the [final report](report.md) for results, negative controls and remaining work.
