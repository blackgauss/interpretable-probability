# Empirical learning development log

Started from 891791a on codex/empirical-learning. All work stays separate from main.

## Audit and baseline

- The core models a learner as a function of Counts producing an Arrow. Use observed rows as the empirical population. Never enumerate all combinations of feature values.
- Reuse iprob-train's exact DecisionTree (including its integer path), Model interface and MSE. A leaf ID only describes a sample until the fitted routing rule is preserved.
- The symmetry report found direct counting competitive. The relations report rejected explicit lists. Do not add solver costs by default. The partition oracle and the unfinished representation compiler demonstrate verification techniques but do not yet establish a production performance advantage.
- Use one fitted encoder, one prediction engine, and one persistence contract from Rust through Python. All fit-dependent transforms must exclude evaluation rows. Keep row evidence local to the model. Treat model files as sensitive.
- Baseline before new code, GNU time elapsed seconds and peak KiB, one run each of the cached /tmp/iptext/native/target/release/native on fold 0 inputs with stdout discarded. Wine 0.42 / 9092, bank 2.80 / 34668, Wisconsin 0.26 / 5668, spam 3.68 / 39180. This legacy harness fits six depths and twelve subset trees plus traces. It is a workload reference, not a like-for-like speed claim.

## Milestones

In progress: iprob-data (schema, empirical views), iprob-learning (fitted partitions), iprob-tabular (adapter, CLI), benchmark suite. Pending: Python, cross-domain and hierarchical experiments, compiler replay, performance comparisons, independent review and final evidence.
