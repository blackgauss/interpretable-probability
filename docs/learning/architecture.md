# From observations to questions

## Ownership

| Layer | Reused operations | New responsibilities |
|---|---|---|
| Probability | Space, Measure, Quantity, Information, Counts, Arrow, value, pool | None added |
| Exact split search | iprob-train DecisionTree with integer and rational paths | FittedTree::structure exposes the existing JSON topology directly |
| [iprob-data](../../crates/iprob-data/README.md) | Empirical measure, quantities, grouped counts, information | CSV, typed transforms fitted on training indices, indexed views and splits |
| [iprob-learning](../../crates/iprob-learning/README.md) | Existing split search, finite quotient by leaf tuple, Arrow on supplied observations | Route new rows, aggregate exact prefix counts, smooth estimates, combine and select fitted partitions, preserve evidence |
| [iprob-tabular](../../crates/iprob-tabular/src/lib.rs) | All preceding layers, Bayes inversion and decision value | Preserve class and column maps, fit and reload, present evidence, simplify and export a finite question |
| Python | Same Rust executable | File and record interchange, Fraction results and estimator convenience |
| [Compiler example](../../crates/iprob/examples/compile_representations/main.rs) | Existing expression reader, compiler, limits and independent proof checker | Accept an external finite expression and question |

No mathematical primitive changed. A reusable learned object needs a rule for new inputs as well as a partition of the observed population. An arbitrary partition does not assign a future point. This distinction made a common fitted predictor valuable. A shared superclass for all learning problems did not earn a place.

## What is fitted

Given encoded input x, component j routes it to a leaf q_j(x) by comparing original measured quantities or category indicators with exact thresholds. A label c has empirical probability

    p_j(c | x) = (mass(c in leaf) + w × fit_frequency(c)) / (leaf_mass + w)

The model averages those probabilities equally. The regression formula uses weighted sums of targets and the fitting mean. With w = 0, this is the empirical conditional mean. The supported row IDs are stored once per tree. Each internal node keeps pooled totals for prefix evaluation. With validation, the learner considers the same depth cap across components and selects the shallowest within the requested absolute excess squared loss. The default tolerance is zero. Binary class loss sums both coordinates, so a tolerance of 0.01 means 0.005 on the positive probability alone. No validation means use the requested maximum depth. A constant predictor is depth zero.

Class order is lexical. Binary trees use the second class indicator. For K > 2, each subset supplies K one-versus-rest partitions, each contributing a complete empirical law. The final model is a uniform mixture, with no posterior interpretation. No global product is needed. A row only visits one path per tree. Model::assignments returns the tuple of leaf identifiers. Model::information turns these tuples into Information on a chosen population. Use tells, with or shared to check refinement, join distinctions or extract common information. Model::arrow returns a finite law for the particular rows supplied. Predictions can coincide even when the component assignments differ.

## What the explanation establishes

Each component includes input values, exact inequalities, matching fit IDs, excluded count, target sums, smoothed estimate and mixture weight. For unweighted empirical data each retained row moves from weight 1/N to 1/n within its leaf before shrinkage. The public explanation summarizes that calculation from the stored sufficient statistics. Reconstructing a path from the original CSV and comparing the actual retained IDs independently tests routing. A serialized model checks coverage and arithmetic, but cannot prove the source table or authenticate a schema. Do not load untrusted models.

To evaluate a feature, the fitted classifier supplies a law on outcomes for each row of a reference sample. Conceptually invert this Arrow with the normalized reference masses, then compose with the feature's Information arrow. In execution, evaluation::evaluate accumulates the grouped joint masses directly. Its [oracle test](../../crates/iprob-learning/src/evaluation.rs) checks the two computations against each other. The same evaluator accepts any partition aligned with the rows, including the [neighborhood example](../../crates/iprob-learning/examples/decisions.md). The difference between the optimal expected utility from this experiment and from discarding all observations is the model's value for that feature. It depends on the reference distribution, grouping and utility. It is neither a causal effect nor a conditional acquisition strategy for one person.

## Weighted execution

The [data layer](../../crates/iprob-data/README.md) reads raw masses and can normalize them into the existing Measure. Split reports use original row IDs. The tabular adapter learns the schema and class vocabulary from positive training support and keeps array positions aligned. The [learner](../../crates/iprob-learning/README.md) propagates raw masses to the existing CART search. For child mass M and weighted response sum S, the contribution to the maximized split score is S²/M. Terms independent of the candidate partition cancel. Equal gains retain the first feature and cut. Scaling to checked integers is an execution shortcut. Fractional weights and out-of-range products take the arbitrary precision path. Neither requires repeating observations.

Validation uses the same weighted squared-error kernel as held-out scores, with a separate population for each use. A single component already gives the mixture law, so prediction returns the leaf estimate directly. An input column can be absent from every retained split and still carry information about the output through another feature.

## Costs and boundaries

For N training rows, D encoded columns, T partitions and K output coordinates, the schema materializes a dense N × D rational table. The high-level fit checks the combined fit and validation cell count against 10 million by default. Change it with --max-cells or Fitted::fit_bounded. This is a shape guard, not a memory limit. Encoding many distinct identifiers is a poor fit. Splits use sorted rows in the existing tree implementation. Evidence takes O(NT) indices. Prediction visits at most T times the depth limit in comparisons and combines TK numbers. Encoding runs in 256-row batches on prediction, while CSV input and output remain materialized. Conditional decision queries cap dense temporary channels at one million cells. Use smaller reference populations when needed.

Loaded models retain their evidence. There is no separate evidence-free runtime. The compiler example can verify a fitted class event after routing for a supplied row. It does not certify an entire trained forest on arbitrary inputs. Prefix simplification is a statistical trade, whereas a checked compiler rewrite preserves the stated answer exactly. Large likelihood products in the separate iprob::pool experiment may trigger documented rounding. Geometric proposals, benchmark charts and standard comparison metrics use floating point.
