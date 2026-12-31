# What is a distinction worth?

From the project root run

```sh
cargo run -p iprob-learning --example decisions
cargo test -p iprob-learning --lib evaluation
```

The [example](decisions.rs) compares three observations on the same weighted six-point space. The coordinates are 0, 1, 10, 11, 20, 21. Their respective masses are 1, 2, 2, 1, 1, 2. Each observation is an existing `Information`.

1. Discard everything.
2. Use a one-split tree trained separately on two endpoints.
3. Take connected components of the one-nearest-neighbor graph using the [transfer experiment's proposal](support/geometry.rs). This step sees only coordinates. Its distance search is quadratic and uses floating point.

Only after constructing all three observations do we assign reference outcomes. In the signal case only the middle pair is positive. In the null case every outcome is negative. Correct guesses earn one unit. Decision value is the best expected utility given the observation. Gain compares it with no observation. The printed joint-cell count measures the size of the grouped class table, excluding row inputs, search and explanations.

| Signal case | Group masses | Value | Gain | Binary Brier reduction | Joint cells |
|---|---|---:|---:|---:|---:|
| Trivial | 9 | 2/3 | 0 | 0 | 2 |
| Tree | 6, 3 | 2/3 | 0 | 1/18 | 4 |
| Neighbors | 3, 3, 3 | 1 | 1/3 | 2/9 | 6 |

In the null case the same three partitions all have value 1 and both improvements vanish. Even when geometry separates the points cleanly, the distinctions may be irrelevant for the chosen decision.

## Why grouped evaluation works

For each row i, supply a nonnegative mass w(i) and a class law p(i). These laws can be point masses on observed outcomes as in this example, or predictions from a model. Keep the same row order as the partition. With total mass W the joint probability of group g and class c is

    J(g,c) = sum over i in g of w(i) p(i,c) / W.

This equals the class prior times the conditional probability of the group given the class. The native evaluator sums each group's largest action payoff over the joint table, exactly the objective used by `iprob::value`. Dividing the group's joint entries by the group probability yields its conditional law. Groups of mass zero contribute nothing and have no reported law. This execution path skips materializing a dense observation arrow. The refinement test independently computes inversion, composition, discard and decision value on a small weighted multiclass population. Group by class, action by class and potential group by action tie lists each have a million-cell guard.

`Decision::explanation()` reports exact rational strings and all optimal action indices. A changed conditional law need not change the best action. The expected Brier reduction measures the weighted squared deviation of conditional laws from the prior. This uses one coordinate for binary laws and the sum for multiclass. In contrast, `evaluation::score` compares actual predictions against held-out outcomes and sums *all* class coordinates, matching depth selection. Divide its binary result by two for scalar Brier. For regression it returns mean squared error.

The graph has no rule for a new point. The analysis describes this finite population only. A positive gain here cannot certify useful clusters. To compare generalization, fit assignment rules and group predictors on development rows, freeze both and score on independent outcomes.
