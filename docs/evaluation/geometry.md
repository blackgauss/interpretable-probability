# Compare geometric proposals on held-out coordinates

The ordinary cluster fit is unchanged. Use numeric development rows with labels and metadata removed. Keep outer test rows separate. This example needs no Python.

```sh
cargo build --release -p iprob-clustering
d=$(mktemp -d)
printf 'x,y\n0,0\n1,1\n2,0\n3,1\n4,0\n5,1\n100,0\n101,1\n102,0\n103,1\n104,0\n105,1\n' > "$d/train.csv"
printf 'x,y\n101,0\n' > "$d/test.csv"
target/release/iprob-clustering fit "$d/train.csv" --k 3 --evaluate guarded --test "$d/test.csv" --save "$d/model.json"
target/release/iprob-clustering inspect "$d/model.json" --pair 2 9 --simplify trivial
```

In Rust, call `Cluster::fit_evaluated(points, weights, config, Evaluation::default())`. The fitted object retains the usual prediction, Information and decision APIs. `report()` contains the evidence. See [selection](../../crates/iprob-clustering/src/validation.rs) and [density calculations](../../crates/iprob-clustering/src/density.rs).

## Reading the result

1. Compare `evaluation.choices.native` to `evaluation.choices.guarded`. The former is the geometric incumbent in the fitted metric. The latter can only add groups to a nontrivial incumbent. Read `evaluation.reason` for the requested policy and `evaluation.reasons` for alternatives.
2. In `evaluation.rules`, compare the **native rule** with the **code_request** rule. Native uses the winner inside each training fold. A named rule requests a family and group count on each new fit. Labels have no meaning across fits. Each paired delta subtracts native loss. Negative favors the rule. Inspect missing folds, individual losses, fallback loss and additional charge. The runner-up ranks by two-part loss before guards.
3. The field `code_vs_native` compares the final partitions using Information and exact mass. A four-group alternative can erase distinctions made by a two-group incumbent. The refinement policy checks preservation. The stability diagnostic compares native predictions on the first validation fold from two disjoint fits on alternating rows of its training complement. It reports exact co-assignment disagreement under independent draws with replacement. It can be null for tiny populations. Perfect stability alone is uninformative for a constant observation.
4. The CLI gives each candidate's held-out labels in `candidate_predictions` with `--test`. Compare paths with `inspect --select NAME --pair I J`. Centers use input units. Edge costs, nearest distances and local alignment use fitted coordinates.
5. Explicit selection or external pair evidence supersedes the policy. The initial report stays unchanged. Conditioning uses the original geometric competition, with no density score counted as independent evidence. Inspect current status and assignments separately. Version 2 archives contain the original rows, options and report. Loading recomputes the report, assignments and competition and rejects disagreement. Load only trusted files. Different builds may disagree numerically. Ordinary version 1 files still replay through their original path.

## Splits

Default evaluation uses five seeded validation folds. Supply `--folds FILE.json` for an array of 2–32 validation index lists covering each development row exactly once. Row IDs are zero-based positions in the supplied order. Training uses the complement, so supply group-disjoint folds for repeated subjects. This API cannot enforce forward chronology. Keep future records outside development and use a separate chronological test. Every training fold needs two or more rows.

By default the training mean and population standard deviation determine each fold's transform. Constant axes use scale one. The final transform uses all development rows. Use `--raw` to retain supplied units. Losses are in fitted coordinates, so compare policies on the same transform. For historical replication use `--pilot` (raw, 2D, unit weights, k=16) and explicitly pass the pilot's NumPy seed-72 folds. This mode restricts names to those present in the full fit and substitutes native predictions in missing folds. It is transductive. Clean evaluation declares the family/count grid independently of full-fit winners and requires complete fold coverage. It also reports the fallback ablation, where missing folds use native. If the winning rule cannot be realized on final refit, keep the incumbent. Ties keep the first rule in deterministic search order, with trivial first. Identical partitions have identical losses and earn no extra votes.

## Numerical assumptions

For each training cut, assign validation points via the nearest training row. Pay the negative log base two of the training block mass fraction and of the Gaussian density inside that block. This joint score transmits both group and coordinates. The marginal alternative sums weighted densities over all groups first. A common quantization constant is omitted. Continuous scores can be negative. Each full covariance is the weighted maximum-likelihood estimate plus a diagonal ridge of 1e−5 times the training mean axis variance, using one for an entirely constant cloud. Cholesky solves avoid explicit inversion. The exact Gauss primitive supplies the independent moment check. It has no weighted log-density scoring interface.

The continuous reference averages isotropic kernels centered on training rows. Widths are 0.25, 0.5 and 1 times each center's training k-neighbor radius (default 16). A zero radius uses the same ridge variance as above. Sums run in log space. Choose the bandwidth with lowest mean fold loss. Its fold sample standard deviation divided by the square root of fold count is a descriptive tolerance. Overlapping training sets invalidate the usual independent-sample interpretation.

Positive row masses influence moments, kernel weights, fold averages and the native geometric score. Fold means are averaged equally. Exact totals remain in the report. Normalized masses must be representable as positive finite floating-point numbers for density work. Counts never duplicate geometric points. The complexity heuristic counts independent rows regardless of the mass they represent. Per extra group the charge is (1 + d + d(d+1)/2) log₂(n)/(2n) bits, covering mass, means and covariance. It is not a calibrated model evidence calculation.

## Policies and bounds

`native`, `trivial`, `code` and `marginal` directly choose the named criterion. The default opt-in `guarded` accepts the code winner only if the incumbent already split, the winner has more groups, its charged loss beats native and its raw loss is below the continuous reference plus tolerance. This cannot repair false abstentions. Compare `no_split`, `no_penalty`, `no_kde`, `refinement` and `fallback` to remove individual checks, require strict refinement or change coverage. These options compute all comparisons even if one policy ignores some criteria.

The default preflight limit is 100 million training-validation coordinate comparisons across folds, adjustable via `--budget`. Kernel scoring streams over training rows for each validation query and retains no pair matrix. Time remains quadratic for balanced folds. The limit does not bound total runtime. Gaussian code charges d² × (training rows + groups × (d + validation rows)) before scoring each distinct realized partition, capped at two billion cumulative terms. Dimensions above 64 are rejected. Existing neighborhood and scale limits apply per fit. Set IPROB_EVAL_TIMING=1 to emit diagnostic microseconds to stderr. Refit time includes query routing and the first fold's stability fits. No compiler runs during evaluation.
