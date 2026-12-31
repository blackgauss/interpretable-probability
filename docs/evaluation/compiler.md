# Certifying what a learned observation can answer

[Runnable bridge](../../crates/iprob-clustering/examples/evaluation_proof.rs) · [Instrumented commands](../../crates/iprob/examples/compile_representations/external.rs) · [Results](../../benchmarks/evaluation/compiler/measurements.csv)

## Run from the workspace root

```sh
cargo build --release -p iprob --example compile_representations
cargo build --release -p iprob-clustering --example evaluation_proof
target/release/examples/evaluation_proof
packets=$(mktemp -d)
IPROB_PACKETS="$packets" target/release/examples/evaluation_proof
IPROB_PACKETS="$packets" target/release/examples/evaluation_proof
```

Each run prints one JSON object per line including two explicit budget refusals with direct answers. The optional packet directory stores twelve evidence envelopes. Existing files are checked against newly fitted objects and never overwritten. They contain sensitive rows and model data. Use trusted local fixtures only. The command is a developer example with assertions. A failed check exits unsuccessfully.

To regenerate the measurements and chart, use the plotting environment in benchmarks/clustering/requirements.txt and run `python benchmarks/evaluation/compiler/measure.py`. The plotter is optional. The Rust examples execute and verify without Python.

## One model, three questions

A tree fitted on 18 training rows predicts positive probabilities 1/6, 1/3 and 5/6. The evaluation population has twelve ordered rows, 0–5 and 100–105, with masses i/66 for row indices i from 0 through 11. Row zero has no mass. The first two laws both favor action zero under the accuracy payoff. A two-group clustering fitted on these coordinates preserves the optimal actions but loses the distinction between those probabilities. The fitted tree partition retains it. Information::tells confirms this and relabeling leaves the partition unchanged.

For each observation the first table draws a row. The second emits its group, a class sampled from the fitted law, and its row identity. Change only the requested outputs. The entries below count both tables, including the prior.

| Observation | Requested outputs | Original cells | Reduced cells | Retained row distinctions |
|---|---|---:|---:|---:|
| Clustering | Group | 588 | 6 | 2 |
| Clustering | Group and class | 588 | 15 | 3 |
| Clustering | Group, class and ID | 588 | 588 | 12 |
| Tree | Group | 876 | 12 | 3 |
| Tree | Group and class | 876 | 21 | 3 |
| Tree | Group, class and ID | 876 | 876 | 12 |

For clustering the joint table is (7/44, 3/44, 17/132, 85/132). Summing each class across groups gives baseline success 47/66. Adding the larger entry in each group gives 53/66. Both observations earn an exact gain of 1/11. The class predictions differ even though the action gains agree.

## What is checked

1. Trusted inputs are the locally fitted objects, ordered evaluation population, evaluation weights, payoff and requested outputs. The packet includes the model, clustering archive, ordered feature rows, canonical assignment, problem including prior, answer, decision explanation and proof.
2. On checking, regenerate the problem, compare the binding, and independently decode every table cell against predicted laws and group IDs. Include unreachable rows. Direct sparse accumulation must match the entire returned table exactly. The joint query certifies the probabilities used in the decision. Conditional laws, best actions and gain are checked outside the compiler against iprob-learning evaluation::evaluate. The other two queries certify only their respective marginals or full outputs.
3. The compiler example's new `profile FILE on|off` invokes compile, Kept, Work and recheck::about. The `bound FILE PROOF` command reruns the existing independent verifier against the supplied problem. An internally valid proof for a different program or question fails here. Packet comparisons also reject an altered model or population order. Each reduced case exercises eight failures covering those two bindings, a new question, changed transition, moved mass, truncated proof, wrong answer and invalid block map.
4. The proof covers the supplied finite laws. Statistical generalization, geometry, model discovery and selection remain empirical. Normal fitting does no proof work. The dense adapter refuses more than its entry budget before allocating the tables. With a ten-entry budget it explicitly returns only the directly computed joint law. Proof failures terminate the example.

## Costs and limits

![Cluster queries by requested outputs](../../benchmarks/evaluation/compiler/cost.png)

The CSV reports per-field medians of five release runs on a shared machine. Parse, discovery, planning including Kept setup, execution, proof writing and bound verification are measured in nanoseconds using existing stage instrumentation. Peak KiB is compiler process RSS observed at stage boundaries. Wall time includes subprocess launch, checking and 100 repeat evaluations. Independent corruption tests run separately. Output count 1, 2 or 3 refers to the rows of the table above, in order.

For the joint clustering question, proof size increased from 4,459 to 5,274 bytes. Re-evaluating the reduced plan 100 times took 1.98 ms against 10.97 ms unreduced. Direct row accumulation took 3.45 ms, but a specialized direct loop aggregating identical question-specific rows took only 1.55 ms. Repetition uses the same prior, recomputes every answer, and excludes preparation and certificate regeneration. Reusing the reduced plan never beat the faster of the two direct loops across the six median comparisons, so there is no measured break-even against that baseline. Caching a literal constant answer would be cheaper still.

The dense adapter scales poorly with the row ID output. The [separate structural run](../../benchmarks/evaluation/compiler/implicit.json) used the compiler's existing sum/coins/n1024/s900/parity fixture. Here 2^1024 draw configurations collapse to two parity classes. The program adds independent draws through verified class addition tables. The compiler disallows joint enumeration, the recorded enumeration counters stayed zero, execution held at most 38 entries and the largest executed table had four cells. This is an example of bounded structural computation under a known additive model. It provides no guarantee about unrestricted learned tables.

## The payoff changes the winning representation

Set `IPROB_DECISIONS` to a fresh output path when running the example for the [exact comparison](../../benchmarks/evaluation/compiler/decisions.json). The shared `representation::decide` API takes the fitted cluster and tree observations on the same ordered space, their masses, the same predictive laws and a payoff matrix. It includes the constant observation and resolves exact ties by fewer groups then input order.

With one unit for either correct response the gains tie at 1/11, so the two-block cluster wins. With three units for a correct positive and one for a correct negative, the threshold moves from 1/2 to 1/4. The first two probabilities now call for different actions. The cluster gains zero and the three-leaf tree gains 1/66 over the constant. The population and predictor did not change. Both decisions use the same certified joint laws. The decision arithmetic runs outside proof replay.
