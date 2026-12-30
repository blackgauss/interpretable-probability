# Can we learn a small program from observations?

The first decision is whether to build a learner, an evaluator alone, or neither.
A hand-written program that scales establishes feasibility of execution. Only a
program fitted from observations and tested on fresh cases establishes learning.

## First experiment

Give the learner rows of binary inputs and one binary answer. Supply a balanced
tree connecting the inputs in pairs. Hide every internal value and every gate.
Learn a four-entry Boolean table per node and a probability of the answer for
each of the two root values. Keep the tree fixed so that a failed search has
a useful interpretation. Learning the wiring is a separate experiment.

For 32 inputs the fitted program contains 31 gates, 124 table bits and two
probabilities, plus its wiring. Each row visits 31 gates. Never construct the
joint input Space, including when scoring. Dense local tables are fine.
Use the full table only as an independent check on at most eight inputs.

Read crates/iprob/examples/what_to_remember.rs for merging and the two-coin
counterexample, train_a_network.rs for repeated fits, and src/learner.rs in
crates/iprob for score conventions. Keep experiments under
crates/iprob/examples/learn_a_program/ with main.rs as the entry point.
Leave the public API and existing examples alone during the trial.

## Work orders

### A. Experiment owner — fixtures and scoring

Own main.rs, data.rs and score.rs. Publish the shared interfaces first.
Use rows of input bits and an answer bit, a tree of input or earlier node indices,
and a fitted predictor from an input slice to a probability. Give the learner
only training rows and wiring. Keep generator metadata in the evaluator.

- Generate independent fair inputs at widths 4, 8, 16 and 32. Use 4,096 training,
  1,024 validation and 8,192 test rows per run. Use ChaCha8 with independent
  streams for splits, teacher and search. Record seeds 0 through 19.
- First use a teacher that ORs each adjacent pair of inputs, ANDs adjacent
  results, then alternates OR and AND to the root. Also test a shuffled
  pairing hidden from the learner. Report answer prevalence at every width.
- Include parity as a stress test, a single informative input as a simple
  control, and independent random labels as a leakage check. Repeat the aligned
  teacher with 10% independent label flips.
- Score mean binary log loss in bits per test row. Fit each root probability
  as (ones + 0.5) / (count + 1), including empty groups. Apply the same
  smoothing to all empirical baselines. Report classification error too.
  This smoothing is an experimental choice. Do not change iprob's unseen.
- Compare the overall rate, the best single input selected on training data,
  a greedy depth-limited decision tree, and the true wiring with true gates
  and fitted root rates. The last is a diagnostic reference only. Choose
  tree depth from 2, 4, 8 on validation data. Use the same splits throughout.

Deliver a reproducible release command and one JSON record per run, including
configuration, losses, prevalence, time, peak memory measurement method,
candidate evaluations, restarts and fitted size. Smoke-test on width 4 first.

### B. Execution owner — can a program stay small?

Own program.rs. After A fixes interfaces, implement deterministic evaluation
in topological order. Reject invalid references and malformed rows. Compare
all outputs through width 8 against a separately constructed dense Arrow and
against direct evaluation of the teacher. Test constant gates and reused inputs.

Run evaluation alone at widths 32, 128, 512 and 1,024 on streamed rows.
Record gate visits, peak scratch entries and elapsed time separately from data
generation. Require exactly d - 1 visits and at most 2d scratch bits or entries
per row for a balanced d-input tree. Report units. Audit allocations for
products of input cardinalities. A batch cache during fitting may cost O(Nd).

### C. Learning owner — can we discover useful intermediate states?

Own search.rs. Start after A publishes interfaces. Use B's evaluator when ready.
Compare two searches on identical data and wiring.

1. At each node choose the gate minimizing empirical conditional entropy of
   the answer given its output. Freeze it and move up the tree.
2. Initialize the whole tree, replace one gate at a time, and score the whole
   program on training rows. Refit the root rates for every candidate.
   Try all 16 gates. Keep the incumbent on ties. Shuffle node order each pass.
   Include a greedy start and seven independent random starts. Stop each
   start after a pass without improvement or ten passes. Choose the start
   by validation loss. Log training curves and distinct root outputs.

Check the search against exhaustive enumeration of 16^3 programs at width 4.
Report the training gap. Verify any cached rescoring against full recomputation
on random replacements. Pilot with two seeds before committing to the full run.
If runtime is excessive, cache unaffected subtrees or pack rows into bitsets.
Record any changed budget before examining test results.

Parity can give a flat objective until several gates change together. If the
teacher scores well and both searches fail, test paired replacements on small
trees under a matched candidate budget. Report this separately. Never feed
hidden states to the main learner.

### D. Independent evaluation owner — decide what the evidence supports

Own the experiment report and a script summarizing raw records. Check split
isolation, rerun two seeds independently, and verify that no test label affects
gate choices, early stopping or hyperparameters. Report paired differences
across seeds, medians, ranges, and 95% bootstrap intervals over seeds.
Include failed runs. Distinguish fitting cost from prediction cost.

Freeze these proposed pilot criteria before running the held-out evaluation.

- Execution passes with exact small-case agreement and the stated linear
  bounds. Any failure blocks integration.
- On the aligned noiseless task at widths 16 and 32, require the selected
  learner to recover at least 80% of the available improvement over the
  constant predictor in at least 16 of 20 seeds at each width. Compute
  (constant loss - learned loss) / (constant loss - teacher loss).
  If the denominator is below 0.1 bits, mark the fixture inconclusive.
- For a practical advantage, require either a positive lower interval bound
  for tree loss minus learned loss, or at least a twofold reduction in stored
  model bytes with median loss within 0.01 bits of the tree. Count wiring
  and rates in both sizes using the same encoding.
- Investigate any reproducible gain on random labels before proceeding.
  Report noisy, shuffled and parity results separately. Failures there limit
  the claim. A fixed tree does not demonstrate automatic structure discovery.

## After the report

If execution alone succeeds, keep a runnable example and investigate the
search failure before introducing a learner API. If learning succeeds without
an advantage over the baseline, retain the experiment and identify which
workloads justify further investment. If both succeed, repeat on a real
dataset with a defensible grouping and a split appropriate to its use.

Then extract the smallest reusable pieces in separate changes.

1. A validated deterministic program and row evaluator with small-space
   equivalence tests. Reuse existing Arrow semantics for local maps.
2. A fitter returning the program, score trace, seed and resource use.
   Keep the scorer independent of dense Counts over all input variables.
3. A simplifier that tries gate deletion, subtree substitution and reduced
   probability precision. Accept edits against a validation budget measured
   from the original program. Evaluate the final program once on fresh data.
   Describe this as empirical tolerance, never a guaranteed KL bound.
4. Compare fixed wiring with learned pairings under equal search budgets.
   Separately try a shared recurrent update on variable-length sequences.
   Test longer sequences than those used for fitting.

Defer general stochastic graphs. Shared random nodes must retain their joint
dependence, and exact marginalization can be exponential even for small programs.
