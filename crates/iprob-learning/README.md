# iprob-learning

This crate fits exact threshold partitions to finite numeric observations. It uses
the existing iprob-train regression tree for split search. Each learned partition
can both classify unseen rows and produce an iprob Information object on a supplied
finite sample. Classification models expose the conditional law as an Arrow on
that sample. No enumeration of feature products is required.

## Example

```rust
use iprob::rat_int as r;
use iprob_learning::{Config,Model,Task};

let x = vec![vec![r(2)],vec![r(3)],vec![r(6)],vec![r(9)]];
let y = [r(0),r(0),r(1),r(1)];
let model = Model::fit(vec!["hours".into()], &x, &y, None,
    Task::Classification(2), Config { min_leaf: 1, ..Config::default() }).unwrap();
assert_eq!(model.predict(&[r(4)]).unwrap(), vec![r(1),r(0)]);
let plain = model.simplified(0).unwrap();
assert_eq!(plain.predict(&[r(4)]).unwrap()[1],r(1)/r(2));
```

## What training selects

* Use Model::fit on rows with a fixed feature order. Pass only fitting targets.
  An optional separate validation pair chooses the shallowest common depth from
  zero to max_depth within tolerance of the minimum validation loss. History
  reports exact mean squared error or sum-over-classes Brier loss (twice the
  positive-class convention in binary classification). Without validation the
  requested maximum depth is used. Actual paths can terminate earlier.
* The fit rows alone determine splits and empirical probabilities. One tree
  slot uses all features. Multiple slots select a seeded random half of columns
  rounded up per slot, without resampling rows. This is a uniform ensemble.
  For more than two classes, each slot fits one partition for each one-versus-rest
  indicator. All partitions estimate full class vectors, so no score normalization
  or class ordering assumption is required. Regression predicts the mean.
* Each component returns (sum + prior_weight × global mean) / (n + prior_weight).
  A nonzero prior_weight is fixed shrinkage, not an inferred Bayesian posterior.
  Sums for classification are counts. The returned prediction averages these
  estimates equally. Model::alternatives returns each component estimate.
* A validation run grows each maximal tree once, then evaluates prefix cuts
  using aggregated statistics. Model::simplified prunes to an earlier cut.
  Such pruning can change predictions. It makes no preservation claim. The
  history stays the original search history after manual pruning.
* A model records fitting row offsets for faithful support inspection.
  These offsets are relative to the supplied fitting matrix. The evidence
  in Model::explain includes exact comparisons, excluded counts, support,
  totals, prior and the component mixture. Model::from_value checks internal
  counts, coverage, rates, priors and shape. A model file contains potentially
  sensitive training statistics and membership information. It does not prove
  the accuracy of its own training data. Validate provenance separately.
* Per-tree support storage is linear in observed rows. Split search and
  temporary dense matrices can still be expensive on wide or sparse data.
  Exact rational losses can grow large. The implementation sums row errors
  pairwise. No floating point is substituted. Raw sampled rows must have
  equal weight. Missing values need an upstream encoding.
