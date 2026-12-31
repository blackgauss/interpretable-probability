# Which distinctions are useful?

[Findings](report.md) · [Reuse audit](audit.md) · [Clustering](geometry.md) · [Gallery](gallery.md) · [Compiler](compiler.md) · [Scale](scale.md)

Choose a question and reserve evaluation rows before fitting. A tree can predict an outcome, a cluster can describe coordinates, and either observation can inform an action. Their scores answer different questions. Higher decision value is better. Lower prediction loss or shorter description length is better.

## A native example

From the repository root run the following in a shell. This weighted table has one feature, two outcomes, ten people and three periods. The last row is a returning person. The split keeps only later people absent from the earlier windows.

```sh
cargo build --release -p iprob-tabular -p iprob-clustering
export PATH="$PWD/target/release:$PATH"
d=$(mktemp -d)
printf 'person,day,x,y,w\n' > "$d/rows.csv"
for i in 0 1 2 3 4 5 6 7 8 9; do
  day=$((1 + (i >= 6) + (i >= 8)))
  printf '%s,%s,0,no,1\n%s,%s,1,yes,1/2\n' "$i" "$day" "$i" "$day" >> "$d/rows.csv"
done
printf '0,3,0,no,1\n' >> "$d/rows.csv"
printf '{"group":"person","time":"day","weight":"w","boundaries":["2","3"],"depth":3,"min_leaf":1,"draws":100}\n' > "$d/options.json"
iprob-tabular evaluate "$d/rows.csv" y "$d/options.json" "$d/tree" > "$d/report"
iprob-tabular replay-evaluation "$d/rows.csv" "$d/report" "$d/tree"
iprob-tabular describe "$d/tree" "$d/rows.csv" 0
iprob-tabular simplify "$d/tree" 0 "$d/flat"
iprob-tabular event "$d/tree" "$d/rows.csv" 0 no > "$d/question"
```

Expect depth one. Depth zero has sum Brier loss 4/9 and every deeper candidate has zero validation loss. The chosen tree is refitted on train plus validation. Its validation history remains in the ordinary archive. The separate report records which rows were used. Test row 20 is excluded because person 0 appeared earlier. Fitted evidence IDs index `refit_ids`, which in turn indexes the input table.

For a cross-validated tree, remove the time column and the time options, set `folds` to 2–32 and retain the group column. Use the [Rust options](../../crates/iprob-tabular/src/selection.rs) for the full schema. No options beyond the target are required. Pass an empty JSON object for a seeded 60/20/20 split by row. Enter exact tolerances and chronological boundaries as strings. All unreserved columns are predictors. Remove IDs and future-derived columns before use.

## Optional client

With the executables on PATH, install the existing client in a virtual environment with `python -m pip install ./python`. Both fitting and scoring run in Rust.

```python
import iprob

rows = [{"person": i // 4, "x": i % 4, "y": int(i % 4 >= 2)} for i in range(120)]
model, report = iprob.evaluate_representations(
    rows, "y", group="person", folds=3, depth=4, draws=200
)
print(report["reason"], report["test_selected_minus_original"])
assert iprob.replay_evaluation(rows, model, report) == report
assert model.simplified(0).summary_["model"]["manual"]

points = [{"x": i % 30 + 100 * (i // 30), "y": i % 7} for i in range(60)]
fit = iprob.cluster(points, evaluate="guarded")
evidence = fit.evaluation()
print(evidence["choices"], evidence["reason"])
print(fit.explain_pair(0, 50))
alternative = fit.select(evidence["choices"]["code"])
print(alternative.explain_pair(0, 50))
```

`iprob.cluster(points)` retains the existing geometry and has no evaluation report. Opting in standardizes axes within folds by default. Pass `raw=True` to keep supplied units. The [clustering guide](geometry.md) explains missing proposals, abstention, row mass, alternative policies and budgets. The fitted archive replays the original evaluation. Manual choices and pair evidence can change the current partition. The report remains a record of the original comparison.

## Interpreting tree evidence

- The constant is depth zero. The incumbent is the requested maximum depth. Each validation fold fits its own encoder and tree, then evaluates every prefix against the same rows. Loss is summed across classes for classification and squared error for regression. Weight each fold mean by its total validation mass. Choose the shallowest prefix within the exact absolute tolerance of the best loss. The runner-up is the lowest loss among the remaining depths. It can have lower loss than the selected prefix when tolerance is positive.
- For one split, use 60/20/20 or supply two time boundaries. With multiple folds, reserve the last 20% by seeded row or group blocks after rounding development down. Use validation complements inside development. This latter protocol is invalid for time. Requested time plus cross-validation is rejected. Split formation includes zero-weight records. Training, validation and scoring exclude their mass. Positive groups lacking a training class can make evaluation impossible. Such failures are explicit.
- `candidates` shows validation loss, incremental improvement, selections, test scores and test group IDs. Test metrics and stability are computed after choosing the depth. Do not use them to retune. `stability_first_two_fits` compares the first two fold models on the same active test IDs, with null for a single split. These training sets may overlap. A disagreement of 0 means identical pair memberships on positive mass.
- `draws` defaults to zero. Positive values resample entire test groups with replacement or individual rows if no group is given. Compare selected minus incumbent loss using fixed predictions, retaining paired rows and raw weights. Negative favors selection. The 2.5% and 97.5% empirical order statistics are descriptive. They omit refitting and model-selection uncertainty. Require at least two positive groups and at most two million group draws. Training imposes its usual budgets plus the evaluation cap on rows times folds times the larger of column count and number of depths.
- Keep the original data, report and model together in trusted storage. Replay recomputes the report and compares model semantics. It checks consistency of the observed evidence, not file authenticity or arbitrary changes to unused inputs. Reports contain membership and split IDs. Clustering archives include raw rows.

## Rust composition

Use `iprob_tabular::selection::evaluate` for the tree protocol and `Cluster::fit_evaluated` for geometry. Both yield ordinary fitted observations for future rows. A list of saved group IDs by itself cannot predict new memberships. See the [shared functions](../../crates/iprob-learning/src/representation.rs).

For observations A and B, compare both directions of Information::tells. To assess stability, draw two independent rows with replacement. The probability their membership decision differs is the sum of squared group probabilities for A plus the same for B minus twice the sum for their joint observation. Only occupied groups enter. The logical comparison still sees zero-mass rows. Use `aligned` for separately indexed records. Equal IDs must denote the same rows. Duplicated or differently ordered IDs are refused.

For an exact question use `representation::decide` with an ordered space, named observations, conditional laws, optional weights, a utility matrix and work budget. It includes a constant, compares exact gains and breaks ties by fewer groups then input order. It uses the existing decision evaluator. It assigns no additional votes to duplicate proposals. The [executable example](compiler.md) compares a cluster and a tree on identical rows, changes payoffs and independently checks the conditional law used by both decisions.
