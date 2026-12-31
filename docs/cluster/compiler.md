# Compiling repeated moves followed by an observation

From the project root run

```sh
cargo build -p iprob --example compile_representations
cargo run -p iprob-clustering --example compile_walk
```

The [example](../../crates/iprob-clustering/examples/compile_walk.rs) asks for the **entire conditional table for every starting row**. It builds a three-neighbor clustering of two parallel square faces, obtains the fitted Information partition, and independently constructs the components by combining two-point equivalences with Information::shared. The walk uses a broader relation. Its fourth neighbor across the gap gives every point a chance to switch components. Each step is uniform on self and neighbors. After three moves the probability of staying on the original face is 76/125 and the chance of crossing is 49/125.

The bridge calls the existing [question-dependent compiler](../../crates/iprob/examples/compile_representations/REPORT.md) twice on each expression. One plan uses the original finite tables and one discovers quotient maps. Both must match exact recursive enumeration of all paths, including all 8 × 5⁵ paths at five steps. The harness runs replay separately on each certificate. For each reduced certificate it also changes the answer and requires refusal. Where probabilities differ, exchanging unequal entries preserves normalization while falsifying the answer.

| Observation | Steps | Inner widths after discovery | Original cells | Reduced cells | Original / reduced proof bytes |
|---|---:|---|---:|---:|---:|
| Fitted | 3 | 2, 2, 2 | 208 | 28 | 3707 / 4923 |
| Three-neighbor components | 1 | 2 | 80 | 20 | 2206 / 3112 |
| Same | 3 | 2, 2, 2 | 208 | 28 | 3707 / 4923 |
| Same | 5 | 2, 2, 2, 2, 2 | 336 | 36 | 5206 / 6733 |
| Trivial | 3 | 1, 1, 1 | 200 | 11 | 3550 / 4492 |
| Exact point | 3 | 8, 8, 8 | 256 | 256 | 4384 / 7349 |
| Three-neighbor components, remove one crossing edge | 3 | 4, 4, 2 | 208 | 60 | 3709 / 5151 |

The harness reads intermediate widths from the verified wire maps. Cells sum the input width times output width for each transition and final observation, excluding planner workspace and proof overhead. Removing one crossing edge changes the probability of reaching the opposite face for two points. A single two-state transition would now lose information. The compiler keeps four distinctions before the last move.

This is a bounded experiment. The native sparse graph construction uses floating point. The proof begins with the exported transition laws and quotient map and verifies exact rational composition from there. It does not certify which edges should exist, the statistical discovery step or the usefulness of a partition. Dense export and exhaustive checking stay restricted to eight points. The reduced records are larger in all seven cases. The example prints elapsed time including process startup and internal replay, with no claim of end-to-end speedup.
