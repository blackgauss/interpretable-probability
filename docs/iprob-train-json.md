# The `iprob-train` program

`iprob-train` trains a model on data and reports how well it does.

```sh
cargo run --release --quiet -p iprob-train -- <file.json>
```

`<file.json>` holds one request or an array of requests. The output has the same
shape, answers in the same order, and nothing else goes to stdout. Exit code 0
unless the file cannot be read or parsed.

## Numbers

Every number that is not a count, an index or a label is **exact**. In requests
it is a string (`"3"`, `"-7/4"`) or a JSON integer. In answers it is always a
string. No floating point anywhere: the same request always gives the same bytes.

## Request

```json
{ "id": "a1", "model": "linear_regression", "params": {},
  "data": { "x": [["1"], ["2"], ["3"]], "y": ["5", "8", "11"] },
  "split": { "seed": 7, "validation": "1/5", "test": "1/5" },
  "predict": [["10"]] }
```

`split` and `predict` may be left out. `x` is a list of rows.

## Answer

```json
{ "id": "a1", "model": "linear_regression", "ok": true,
  "split": { "train": [0, 1, 2], "validation": [], "test": [] },
  "fitted": { "intercept": "2", "coefficients": ["3"] },
  "metrics": { "train": { "n": 3, "mse": "0" },
               "validation": { "n": 0, "mse": null },
               "test": { "n": 0, "mse": null } },
  "predictions": ["32"] }
```

A request that cannot be answered:

```json
{ "id": "a1", "model": "linear_regression", "ok": false,
  "error": "malformed", "note": "row 3 has 2 values, expected 1" }
```

`error` is `malformed` (the request breaks a rule on this page), `singular` (no
unique solution) or `unsupported_model` (unknown name). `note`
is for people. Never panic.

## Split

The items are the rows, or for `markov_chain` the sequences. With `n` items,
`validation` gets `floor(n * validation)`, `test` gets `floor(n * test)` and
`train` the rest. Which item goes where depends only on `n`, the fractions and
the seed (an unsigned 64-bit integer), and must look shuffled. The answer lists
the indices in increasing order. Without `split`, everything is `train`.

A fraction below 0, or an empty `train`, is `malformed`.

**The model learns from `train` only.** `validation` may choose between settings,
where a model says so. `test` is only ever measured.

Each metric is computed separately on each part. `n` is how many things were
measured; with `n` 0 the metric is `null`. `mse` is the mean squared error.
`accuracy` is the fraction predicted correctly.

## Models

Wherever two choices are equally good, the rule given here decides, so the
answer is unique.

### `linear_regression`

`params` is empty. Least squares with an intercept, on equally weighted rows.
`fitted`: `intercept`, `coefficients` (one per column). Metric: `mse`. No unique
solution: `singular`.

### `ridge`

`params`: `lambdas`, a non-empty list of numbers >= 0. For one lambda, minimise

    (1/n) * sum((y - a - b.x)^2) + lambda * sum(b^2)

The intercept `a` is not penalised. Fit each lambda on `train` and keep the one
with the smallest `mse` on `validation`; on a tie, the larger lambda. More than
one lambda with an empty `validation` is `malformed`. If any lambda has no unique
solution: `singular`.

`fitted`: `lambda`, `intercept`, `coefficients`, and `validation_mse`, one per
lambda in the order given (each `null` if `validation` is empty). Metric: `mse`.

### `naive_bayes`

Features and labels are integers counted from 0. `params`: `classes` (how many
labels), `levels` (how many values each column can take), `alpha` > 0.

    prior[c] = count(c) / n
    likelihood[column][c][v] = (count(c, v) + alpha) / (count(c) + alpha * levels[column])

`fitted`: `priors`, `likelihoods`. A prediction is
`{ "class": c, "posterior": [one per class, summing to 1] }`, where `class` has
the largest posterior; on a tie, the smallest label. Metric: `accuracy`. A value
outside its range, in `data` or `predict`, is `malformed`.

### `markov_chain`

`data` is `{ "sequences": [[0, 1, 1], [2, 0]] }`, with states counted from 0 and
no empty sequence. `params`: `states` (how many), `alpha` >= 0.

    initial[i] = (sequences that start in i) / (number of sequences)
    transition[i][j] = (count(i to j) + alpha) / (count(i to anything) + alpha * states)

A row whose denominator is 0 is uniform. `fitted`: `initial`, `transition`.
`predict` is a list of `{ "state": i, "steps": k }` with `k` from 0 to 64; the
prediction is the distribution over states `k` steps after `i`. Metric:
`accuracy` of guessing each next state as the likeliest one, on a tie the
smallest; `n` counts transitions. A state outside its range is `malformed`.

### `decision_tree`

A regression tree. `params`: `max_depth` >= 0 (0 is a single leaf) and
`min_leaf` >= 1, both integers.

A node is a leaf holding the mean of its `y`, unless a split helps. A split sends
`x[feature] <= threshold` left and the rest right. Thresholds to try are the
midpoints between neighbouring distinct values of that column in the node. Both
sides need at least `min_leaf` rows. Take the split that lowers the sum of
squared errors most; on a tie, the smallest feature, then the smallest threshold.
If none lowers it, or the node is at `max_depth`, it is a leaf.

`fitted`: `{ "tree": T }`, where `T` is `{ "leaf": "7/2" }` or
`{ "feature": 0, "threshold": "3/2", "left": T, "right": T }`. Metric: `mse`.

## Also `malformed`

- A missing or wrongly typed field, or a missing parameter.
- No items, rows of different lengths, no columns, or `x` and `y` of different
  lengths.
- A `predict` row of the wrong length.
- A value, label or state outside its range, wherever it is: in `train`, in
  `validation`, in `test` or in `predict`.
- More than 1,000,000 numbers in the fitted tables, however large the parameters
  are: `states * states` for `markov_chain`, `classes * (sum of levels)` for
  `naive_bayes`.
