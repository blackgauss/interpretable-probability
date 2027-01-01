# Structure learning with verified finite queries

Two Rust libraries now carry the reusable parts of the factorization study. Start with [iprob-structure](../../crates/iprob-structure/README.md) for observations, latent candidates, structural edits, comparisons and a supervised quotient. Use [iprob-compiler](../../crates/iprob-compiler/README.md) to estimate, bind and verify a question. [The downstream crate](client/src/main.rs) uses only public interfaces and its own Cargo workspace. The prior mathematical vocabulary was sufficient.

## Run

From the repository root, with a current stable Rust toolchain and Bash, run the two-client smoke check without Python or a data download.

```sh
bash benchmarks/structure/smoke.sh
```

The full command requires git history containing 371e439, GNU time and timeout, curl and an optional reporting environment. The recorded versions are NumPy 2.4.6, pandas 3.0.6 and matplotlib 3.11.2. Supply the UCI zip as an optional second argument to avoid a download. Choose a new durable output directory. The script creates a temporary archive checkout of 371e439 for the comparison. It leaves build products available for inspection.

```sh
PYTHON=python3 bash benchmarks/structure/run.sh "$HOME/iprob-structure-results"
```

Open index.html there. The directory contains the 136-file input manifest in each of base and new, JSON models, exact proof packets, unlabeled generator metadata for evaluation, per-case losses, execution counters, raw trials and figures. The original source and permissions are in [data.md](../factors/data.md). All experiments ran locally on CPU. The [audit](audit.md) fixes the protocol and baseline. Timings are descriptive wall times under variable machine load. The first repeat includes test generation. Comparisons of quality use independent seeds or subjects, never timing repetitions as independent samples.

## Findings and acceptance gates

| Gate | Result | Evidence and qualification |
|---|---|---|
| Legacy semantics | Pass | All 34 selected packets matched the baseline, including the three incorrect synthetic choices. The report checks Brier and log loss to 1e-8 and all original selected conditional answers to equality. [Legacy ladder](../factors/README.md) |
| Reuse | Pass | Two clients share weighted Evidence, exact low-order counts or derived pair statistics, source-aware selection and bound proofs. Model-specific search remains distinct. [Public journeys](../../crates/iprob-structure/README.md) |
| Evidence and revisions | Pass in tested family | Expansion agrees with counted fits. A million occurrences fit as 2, 32 or 1,024 patterns. Edited graphs check ownership, order, cardinality, parent and cell limits. Reversals restore the stored previous specification. [Tests](../../crates/iprob-structure/tests/structure.rs) and [counts](multiplicity.csv) |
| Recursive discovery | Mixed | All 6 balanced or nuisance cases recovered both hidden separators. No exact recovery in 3 weak-link or 3 redundant-branch cases. Two of three noise trials stopped at independence. [Methods and controls](../recursive/README.md) |
| Incremental fitting | Mixed | Compatible warm starts used fewer rounds on all three seeds. Wall time was worse on two seeds. Reuse of stale posterior counts is unsound. [Incremental comparison](incremental.md) |
| Scaling | Pass on strong sparse trees | All 30 distinct generated trees recovered. The 99 timings include repeated work at the shared 16-column, 2,000-row point. Width 1,025 refused before generating the table. [Measurements](scaling.csv) |
| Compiler | Pass on supported queries | Independently replayed 30 scale packets, selected real and synthetic diagrams, both twins and supervised block laws. Tampering failed. [Independent review](independent-review.md) |
| Cost forecasting | Incomplete predictor | A preflight pass did not guarantee a successful final plan. Every measured refusal was retained separately. [Policies](policies.csv) |
| Real transfer | Predictive evidence only | The original full bank beats the observed tree on all nine held-out subjects, with the saturated table slightly better. The external four-model bank is a distinct comparison. [Real client results](client.csv) |
| Verification | Pass | Workspace, release tests, smoke, independent clean build, malformed inputs, source separation and explicit replay. See commands below. |

### What scaled

The paired [legacy comparison](matched-runs.csv) alternated five runs of each executable per width on identical files. Median seconds from read through scoring for old and new were 0.042 and 0.047 at 16, 0.318 and 0.320 at 64, and 0.770 and 0.666 at 128. The small cases have overlapping timing ranges. There is no general speedup claim. Legacy diagnostics still compute every residual for plotting.

The wider driver uses the same four families and computes minors for pairs above the association floor. It keeps the top fourteen indices per row, unions two lists and drops both tested indices before ranking the remaining twelve witnesses. This retains the same top twelve by maximum of the two absolute correlations, including ties. The comparison against full sorting found zero grouping mismatches across widths 3–37. It does not prove that twelve witnesses recover every population constraint. Packed bit intersections, a quadratic spanning-tree frontier, mutable diagram append and scaled hidden products avoid the main bottlenecks. Pair storage remains quadratic. Large counts take the weighted path.

At width 1,024 with 2,000 training rows, median time was 0.182 s through proposal, 6.48 s through selection and 6.93 s through scoring and certification including replay. Range 5.88–8.13 s. Peak RSS was 81,452 KiB. Out of 1,280 variables the first conditional used a median of 13 and its largest arithmetic table had four entries. The stored packet includes all pruned mechanisms. Proof sizes drop after 256 total nodes because larger diagrams prune ancestors before expression construction. The 100,000-row experiment was separate at width 16. The 1,025-column refusal is a policy cap, not a hardware limit.

The generator supplies strong binary channels, four emissions per hidden node, a .6 link and a binary tree family. Anonymous order and bit flips conceal memberships. A selected spanning tree among inferred parents is substantially easier than discovering arbitrary internal causes. The recursive experiment supplies a bounded quartet search, including all three splits. It proposes connections between inferred groups and jointly fits all measurements. Mean balanced test losses were 0.47349 nats per measurement versus 0.47490 for one contraction and 0.47496 for hard votes. The small gain and weak-link failure constrain the interpretation. Beam replay did not reduce actual fits there. The separate Session experiment measures avoided fits.

### When to reuse a plan or fit

The shape proxy sums local cells and elimination visits before fitting. Final lowering also accounts for concrete arithmetic and limits. We compared 15 tasks over five families with three seeds each. Unrestricted selection and the four-local-cell heuristic verified 15/15 each under the default execution cap. With 16 entries and 40 operations, only 14/15 pair queries and 0/15 four-output joints passed the actual planner. An additional diagnostic at 128 operations verified 6/15 four-output queries. All refused models retained their held-out scores. Use actual compilation for a deployment decision. The broader questions return joint laws, not conditionals silently collapsed to two outputs.

Each comparison was repeated cold and in a session already populated by the unrestricted bank. Every chosen packet and validation comparison matched. Median pair-policy selection time fell from 22.24 ms to 0.409 ms after the initial fit. Cache hits require an identical ordered specification, label, seed and immutable folds. The bound compiler uses a distinct single-slot cache. For 1,000 repeated local evidence updates, its warm plan was 4.49 times faster than binding each time. Looking up rows of the same stored answer was faster still. [Inference sweep](../../crates/iprob-compiler/README.md)

### Migration and verification

The original factors, factor_controls, factor_proof, compile_exactly and compile_representations entry points remain available. The shared compiler modules moved to iprob_compiler. Use certify for standard production-style proof generation. Use profile to add the slow diagnostic with rules disabled and repeated timings. That distinction arose when a development run spent over 30 seconds on diagnostics after discovery. Do not import files by source path. Use the exact packet as an independent trust anchor. Projection and query equivalence do not certify EM convergence, structure selection, supervised routing or causality.

For supervised HAR transfer the first seven anonymous bits predict the eighth, which varies with the permutation. The selected depths 2, 3 and 1 achieved Brier losses 0.03056, 0.02450 and 0.03327. On the first held-out row in fit 1, the rule chose block 1 with probability 67/1930 for bit one. The tree archive records its training rows. Independent routing and rational enumeration were checked separately from the proof. Do not interpret the average of different prediction tasks as an activity-recognition benchmark.

```sh
cargo test --locked --workspace
cargo test --locked --release -p iprob-compiler -p iprob-structure
cargo test --locked --release -p iprob --example factors --example factor_proof --example factor_controls
cargo clippy --locked --release --no-deps -p iprob-structure -p iprob-compiler --all-targets
```

Promote the small fold, evidence, comparison, edit, fitting and bound query interfaces for experimentation. The thresholds, beam strategy, fixed model bank, task-specific bit encodings and research command formats remain provisional. Weighted evidence accepts positive integer frequencies. Arbitrary missing training values and unrestricted DAG discovery remain outside this experiment.

## Reproduction check

A second [complete run](repeat.csv) of run.sh finished successfully with the cached UCI archive. All 30 distinct scale packets were byte-identical to the first run. At width 1,024 the second median was 3.58 s (3.51–3.70 s) under lighter concurrent load. Peak RSS was 79,752 KiB. Treat the two runs as evidence of timing variability. The interleaved 128-bit medians on the repeat were 0.614 s before and 0.532 s after. Identical outputs across runs give stronger evidence than a claim about machine-independent latency.

The final workspace command used CARGO_PROFILE_TEST_DEBUG=0 and CARGO_PROFILE_TEST_OPT_LEVEL=1. It passed 467 tests with two existing ignored tests. Release checks passed 42 compiler tests, eight structure tests, two documentation examples and five original example tests. Clippy found sixteen redundant clone suggestions in tests moved with the existing compiler modules. The new structure crate was clean. Formatting was checked on the new Rust sources, leaving existing source style in place.

Development commits on codex/structure-learning started at c6f18ac for the audit, c1cdb38 for core fitting, 8e677f6 for extraction and the two clients, and 74b457c for session reuse and additional checks. Review on 8e677f6 was followed by rerunning the client and full reproduction harness after the session cache changes.
