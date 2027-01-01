# Learning sparse explanations from anonymous measurements

Research examples on codex/factorization, based on 8885ae7. See [the frozen design](protocol.md), [data](data.md), [identifiability and temporal controls](controls.md), [compiler contract](compiler.md) and [all scores](results.csv).

## Reproduce

Small native demonstration from the repository root, with no external data or Python required

```bash
D=$(mktemp -d)
cargo run --release -p iprob --example factor_controls -- "$D"
cargo run --release -p iprob --example factor_proof -- "$D/twin0.json" >"$D/proof.json"
cargo run --release -p iprob --example factor_proof -- "$D/twin0.json" "$D/proof.json"
```

Complete study with GNU time and optional Python preparation and plotting (NumPy 2.4.6, pandas 3.0.6, matplotlib 3.11.2)

```bash
set -e
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
DATA=$(mktemp -d)
b=$PWD/benchmarks/factors
curl -fsSL https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip -o "$DATA/har.zip"
python "$b/prepare.py" "$DATA"
bash "$b/run.sh" "$DATA"
bash "$b/evaluate.sh" "$DATA"
python "$b/control_plots.py" "$DATA"
(cd "$DATA" && python "$b/report.py")
cargo test --release -p iprob --example factors --example factor_controls --example factor_proof
```

For one's own data, run target/release/examples/factors DIRECTORY 1 on train.txt, val.txt and test.txt with whitespace-separated unsigned source ID then 3–128 complete binary columns. Use at least two independent sources per training and validation block, disjoint from test. Repeated rows carry multiplicity. Arbitrary missing values in training are refused. The proof executable needs only model.json. The optional --diagnose switch is exclusively for trusted benchmark fixtures after selection, with truth.json. Never pass that file to fitting.

## Results and gates

| Question | Finding |
|---|---|
| Exact constraints | Pass. Fifteen pair moments isolate ADF and BCE and squared link 9/25 in the supplied symmetric family. All ten splits survive a unit link. The incompatible loading, equal-mean control and latent twins demonstrate distinct failure modes. |
| False structure | Independence selected on 6/6 noise or shuffled runs. This is a small negative control. |
| Unknown state count | Correct on 5/6 flat mixtures. A binary source was represented by four states once. |
| Membership and hidden edges | 2/3 unbalanced groups with nuisance and 2/3 three-node chains matched. Both errors added a split. In tree2 local grouping was correct. Validation favored splitting by 0.000167 nats per measurement. Test loss rose from 0.423205 to 0.423349. |
| Higher order | 3/3 anonymous parity triples and 3/3 overlapping graphs recovered. On overlap1 adding a shared child reduced validation loss from 0.455286 to 0.413762. The gallery compares a withheld third moment with both predictions. Parity orientation remains ambiguous. |
| Sequence transfer | Exercised across three seeds and changed laws, with state count and chronology supplied. See controls.md. |
| Scale | All seven wide graphs matched, including the deep chain and 128 observations with 32 inferred binary factors. These are favorable strong channels with four children per factor. Width 129 rejected at input. |
| Real sources | Predictive gain over an observed tree, insufficient evidence for substantive latent classes. See below. |
| Proof | Ten selected models and two twins replayed. An exact query establishes a property of a particular saved diagram. |
| General identification | Unresolved. Search assumes complete binary observations, a bounded family, one contraction of sibling groups followed by a spanning tree and limited revisions. It cannot recursively invent arbitrary hidden separators or mixed cardinalities within trees. |

Recovery compares unordered leaf sets and undirected hidden edges after matching memberships, plus cardinality and any shared child or parity triple. Extra redundant nodes count as failures. Emission MAE uses the best hidden permutation separately per recovered group, excluding shared and nuisance bits. Seeds rerun on each fixed structure changed test loss by at most 0.00135. Maximum selected local probability rounding drift was below 0.0000005. Fitting uses floating EM with additive half counts. Reaching the cap is recorded separately from convergence. The fitted tables define exact rational laws even when optimization stopped early.

The small-sample stress oracle gives conservative sets only for balanced triples. General search uses heuristics, a paired one-standard-error validation rule and no confidence guarantee. The largest minor uses up to twelve witnesses. The algebraic rank of a probability flattening bounds the required number of product terms from below because each term contributes at most rank one. No numerical rank threshold certifies cardinality here. The exact Kruskal check applies to a positive single-root mixture with at most eight states and only direct observed children. It tries every three-way allocation through six children and one cyclic allocation thereafter. A failed sufficient test leaves the issue open.

## Reading the phone model

No activity labels were used. Each window contributes six standard deviations and two means. In fit 1, gyro Z standard deviation exceeding the training median 0.0609994 encodes x0=0. The compiled chance that acceleration Z standard deviation exceeds 0.0282991 (x1=1) is 478350245990617811/500100841708000000, about 95.65%. The posterior mass on hidden index 2 increases from 46.1% to 92.1%. Its six motion channels are almost always above median. Two quieter states differ mainly on the two total acceleration channels. The state labels are arbitrary. All three selected phone fits hit the optimization cap and state counts were 4, 3, 3.

Across the same nine unseen subjects, mean test nats per measurement were 0.35034 for the observed tree, 0.32199 for the selected model, 0.33970 for uniform averaging, 0.31705 for learned averaging and 0.31627 for a saturated eight-bit table. Mean gain over the tree was 0.02835 with a descriptive 95% paired bootstrap interval [0.02295, 0.03346]. Average within each subject across fits before resampling nine subjects 10,000 times. Repeated splits share test subjects. Window-level independence would overstate precision. Source IDs never enter the conditional laws.

## Execution and review

wide128 used 15,820 KiB peak RSS and 0.86 s including scoring on the repeat run. The observed joint alone would need 2^128 entries. For P(x1 | x0), 12 of 160 nodes survived, with 40 adds, 88 multiplies, four entries in the largest table, eight peak live kernel entries and 229 denominator bits. The 98,391-byte inner certificate replayed. Rules off refused before expansion. For har1 arithmetic fell from 1,020 adds and 8,192 multiplies to 12 and 32. Each proof.log records three queries where a latent exists, including planning, execution, warm and replay costs. The optional four-cell local limit changed 13 selections. This is a shape proxy and cannot guarantee that an entire compiled plan fits.

A separate review on a clean archive of 404b76f reproduced har1 byte for byte, recovered a fresh tree with seed 67191 and checked 900 real and 500 synthetic test cases by rational enumeration, including flips. Per-case differences were below 5e-16. Fresh, har1 and wide64 replays rejected changed probabilities and selection. Keep original JSON bytes because metadata round trips can alter bindings. After temporary storage was cleared the full data manifest and experiment were regenerated. Review observations above come from the original run. Compact results are from the repeat. Diagnostics and visualizations were added after the freeze. No selection cutoffs changed.

Each report.json contains local laws, predictions, source IDs, validation scores, weights, first masked answer and posterior. The CSV adds ten equal-width-bin calibration error on the masked bit, paired 2,000-resample intervals per case, optimizer range and evaluator-only oracle topology fit. The uniform and greedy mixtures deduplicate by graph and cardinality on training data. Their grouped folds refit proposals, with eligibility shared across folds. Weights are predictive choices. A zero cell in the sample is smoothed, and impossible conditioning in proof replay returns null.

No new crate. The reusable additions are local mechanism access, sparse bounded smoothed EM and per-case likelihoods. Keep family selection and compiler lowering experimental. The current examples use fixed-size proposals and abort on invalid input or failed fits. They do not give a general posterior on structures, guarantee optimal search, or learn causal direction. Real images were outside the required ladder.

Verification passed 412 workspace tests and 44 release example tests. Clippy ran with the existing while_immutable_condition lint allowed for learner.rs. Existing type complexity warnings remain in eliminate.rs and learner.rs.
