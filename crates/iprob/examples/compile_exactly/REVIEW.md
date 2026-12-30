# Is a plan right? A separate check

`verify.rs` reads a proof as plain JSON and decides whether the plan follows from the model and the
question. It imports no other file of this experiment. It numbers the wires itself, works out the
reasons, the smaller network, the costs and the answer itself, and never asks the planner.

This page is about whether plans are right, and whether the full run can be repeated. All 576 proofs of
the full run were accepted, and a second checker found the same answers. No wrong answer and no wrong
count was found. Some of the claims about speed are too close to call, and one of the two seeds that were
kept back is a weak test of `repeat`. Both are described under "The full run".

## How to repeat it

From the root of the repository:

```sh
cargo test --release -p iprob --example compile_exactly adversarial -- --nocapture
cargo run --release -p iprob --example compile_exactly -- check
cargo run --release -p iprob --example compile_exactly -- verify DIR     # all proofs of a run
cargo run --release -p iprob --example compile_exactly -- replay FILE    # a single proof
python3 crates/iprob/examples/compile_exactly/summarize.py DIR           # all files and records of a run
```

A single case can be planned, run and checked again, or measured again on one path. With `, counted` after
the path, the second gives the counts and the proof, and without it the times:

```sh
cargo run --release -p iprob --example compile_exactly -- one hierarchy/plain/w1024/s5/root
cargo run --release -p iprob --example compile_exactly -- measure hierarchy/plain/w1024/s5/root "plan, counted"
cargo run --release -p iprob --example compile_exactly -- measure hierarchy/plain/w1024/s5/root diagram
```

## What is taken for granted

- The JSON of a model says what is meant. Two tables are two draws, also if they are equal. One wire with
  two names is one draw. Every step of a `repeat` draws anew.
- Every row of a table is at least 0 and adds to exactly 1. This is checked for every table, needed or not.
- A network has `max(0, x)` after every layer but the last. Its plan is only for the box, ends included.
- The fractions of the library are exact. The second checker below does not use them.
- For the full run, the `manifest.json` that is checked in was fixed before seeds 4 and 5 were run. The sums
  show that the files are the same, and not when they were made.

## What a proof has to show

**Finite models.** The whole model is read first, so a bad table is found even if no answer needs it.
Then: every output is the very wire that was asked for. Every table has the right wires and is used
once. A wire is added up only if it is no input and no output, and no table that is left has it. A
node that is left out is not read by any node that is kept. A `repeat` that is squared has one body,
which ends on the wires where it starts and gives the whole state. The steps must say exactly
this, no more and no less. Then all tables are worked out again and the answer is compared number by
number.

**Networks.** Points cannot show that two networks are equal on a whole box. This does:

1. The bounds of every unit are worked out again from the box, and must be the same. The end of a range
   that counts depends on the sign of the weight.
2. A unit without a path has weight exactly 0 from every unit that is kept in the next layer, or is an
   output that nobody asked for. Leaving it out changes nothing.
3. A dead unit is at most 0 on the box, so `max(0, x)` is 0 there. Leaving it out changes nothing.
4. A linear unit is at least 0 on the box, so `max(0, x)` is `x` there.
5. Two layers are joined only if no kept unit between them still has `max(0, x)`. Then
   `W (V x + c) + b` is `(W V) x + (W c + b)`.
6. The network that these steps lead to is put together again from the given one, with exact
   fractions. It must equal the plan in every weight, every shift and every place.

Each step holds at every point of the box, so the result does too. The points in a proof are checked
as well, but the claim does not rest on them.

**Costs.** `estimate`, `no_rules` and `saves` are worked out again and must be equal. What was counted
in a run can be at most the estimate, or for a network the estimate times the number of points. The
length of the fractions in a network run depends on the point and has no such limit.

## What was tried

| test | tried | result |
|---|---|---|
| proofs written by hand, one for each kind of plan | 3 | accepted; the planner finds the same costs and answers |
| wrong proofs, each with the reason it must be rejected for | 87 | all rejected, for that reason |
| models and questions that make no sense | 19 | all refused by the planner |
| every single change to 11 good proofs | 8,540 | 8,129 rejected, 411 accepted; all 411 are harmless or still true |
| finite plans made up at random | 3,000 | 2,145 accepted, all with the right answer; 855 rejected |
| network plans made up at random | 3,000 | 2,401 accepted, all right at every point tried; 599 rejected |
| the planner's own plans for those 6,000 models, with some rules off | 6,000 | all accepted, all right |

"Right" was decided by the library: `Arrow` composition for finite models, `Network::at` for networks.

In the two random tests every second plan is made carelessly: it can leave out what is needed, add a
wire up too early, or call a unit dead that is not. Their costs and answers are not looked at, as whoever
forges a plan can forge those too. Of the 855 finite plans that were rejected, 850 give a wrong answer or
break when they are run without a check. Of the 599 network plans, 358 give a wrong number at a point that
was tried. No careful plan was rejected.

The 411 accepted changes are of these kinds: text or counts that are not checked (see below), an order
that means nothing, a rule that was allowed and not used, and a different model or point for which the
proof is also true. `verify DIR` finds the last kind by comparing sums with the manifest.

The checker was tested too: 19 of its conditions were switched off, one at a time, and each time at
least one test failed.

## The smallest counterexample for each reason

What goes wrong if the reason is ignored:

| rule | without this reason | right | wrong |
|---|---|---|---|
| `drop_unused` | the rows of the child add to 1. Take a fair coin, and a child with rows adding to 1 and to 1/2 | 1/2, 1/4 | 1/2, 1/2 |
| `sum_early` | no table that is left has the wire. Take a fair coin that is read twice | equal: 1 | equal: 1/2 |
| `square` | every step is the same. Take a flip and then a reset to 0, from 1 | 0 | 1, by the flip squared |
| `square` | the state is whole. A hidden fair coin turns `s` in both of two steps | back at 0: 1 | back at 0: 1/2 |
| `square` | the number of steps is that of the model. A reset, 0 times, from 1 | 1 | 0, by one step |
| `drop_dead` | the upper end is at most 0. `max(0, x - 1)` on `[-1, 1001/1000]`, at the end | 1/1000 | 0 |
| `keep_linear` | the lower end is at least 0. `max(0, x)` on `[-1/1000, 1]`, at the start | 0 | -1/1000 |
| `slice_outputs` | the weight is exactly 0. `y = u / 1000`, at `u = 1` | 1/1000 | 0 |
| `fuse` | nothing bends in between. `max(0, x)` at -1 | 0 | -1 |
| `fuse` | the first shift is carried along. `2 (x + 1)` at 0 | 2 | 0 |
| `fuse` | dead units are left out, not joined. `max(0, x - 2)` at 0 | 0 | -2 |

The strongest is the second. Two copies of one fair coin always agree, and two fair coins agree half the
time, yet every single coin looks the same. A plan that mixes them up gives chances that add to 1 and
look fine.

## The full run

`verify` accepted 576 of 576 proofs, and `summarize.py` found all 4,050 records and gave the same page
again. All sums of the manifest, the sources and the files of the run were right.

**A second checker.** It was written from the brief in Python with `fractions.Fraction`, and shares only
the JSON with this program. It is not kept here. It went through all 576 cases, so also both seeds that
were kept back and 1,024 inputs:

| what was done | result |
|---|---|
| Finite answers from the model as given, with every table in it, also those the plan leaves out. A `repeat` goes step after step | 336 of 336 equal |
| The same as one large matrix, where at most 1,024 points are side by side | 216 of 216 equal |
| What the question can reach by the wiring, against what the plan keeps | 336 of 336 equal |
| All tables that were left out replaced by others made up at random | 33,092 tables in 137 cases, no answer changed |
| Tables that are kept replaced, one at a time: all in models of up to 31 tables, three in larger ones | 1,269 tried; the answer changed for 1,254 |
| Both networks written as sums over the inputs and the units that bend, with bounds from the middle and half the width | 240 of 240 are the same function on the whole box |
| Units kept, from the weights and those bounds | 240 of 240 equal |
| Networks at the points of the cases, and at new points | 1,920 and 7,680, all equal |
| Counts for finite plans, and for `plan`, `as given` and `sliced` in networks: operations, tables or units, longest fractions | all equal |
| Answers of all other paths that did not say no | 3,820 records, all with the same answer |

In 15 of the 1,269 tries the answer stayed the same, as numbers happened to cancel. The planner goes by
the wiring and keeps such a table. This checker can say no: 18 single changes to proofs and records were
all found.

**Relations.** Another order or grouping gave the same answers in all 85 pairs: `turned`, `regrouped` and
`split`. `both` is `left` and `right` together in all 70 networks, and `first` is part of `ends` in all 35
products. All 234 cases on seeds 4 and 5 and the coins were planned again with random names and labels. The
plans were the same but for the names, so the planner does not go by names.

**Changes to proofs of this run.** 528 single changes to answers, reasons, bounds, weights, shifts, places
of outputs and costs, in cases of every family but the coins, on seeds 4 and 5. `replay` rejected all.

**Done again.** 41 whole cases, two of each variant or its only one, on seeds 4 and 5 where there are
any. For every path the status, answers, costs, counts and kept parts were equal, and so was every proof,
letter by letter. Besides times, memory and load, only the notes about 100 uses that were left out differ.
They depend on the time of one use: `product/plain/w8/s5/all` on `eager` and `repeat/noisy/w256/s5/end`
without `square` have 100 uses in the run, and not when done again on a busier machine.

**What the run does not support as well as it seems:**

- **Seed 4 is a weak test of `repeat`.** At 15 and 256 steps both rows of the step came out equal: 7/16 and
  9/16, or 1/4 and 3/4. So one step forgets the start, and the fractions do not grow: 6 bits at 256 steps,
  against 1,580 on seed 5. This is so for `plain` at both, and for `split` and `open` at 15. The answers are
  right, but the times there say nothing about growth. That `plain` and `split` at 15 steps win on seed 4 and
  lose on the other four fits this. At 64 and 1,024 steps the seed is a normal one.
- **Some `yes` are within the noise.** Twelve questions that were close, or won on one seed only, were timed
  three more times on seeds 4 and 5, on a machine in use. `network/mixed/w64` for `right` had won by 1 in 100
  on both seeds, and took between 1.00 and 1.04 times the baseline in all six. `mixed/w4` for `both` took
  0.91 to 1.02, and `turned/w4` for `both` 0.83 to 1.10. These three should not count as wins. For `mixed`
  that leaves 2 of 9 questions and not 4, and for `turned` 1 of 6 and not 2. The other close wins were there
  again.
- **The gates are not all different.** The trees have 1,023 gates, drawn from 140 possible tables. Each gate
  makes its own draw, so the answers are not affected.
- **`Is it correct?` says `incomplete`** only because `repeat/varying/w64` without `sum_early` was refused on
  all five seeds. It would take up to 2^72 operations. No plan with all rules on was refused.

## What this does not show

- **That a plan is the best one.** A plan that keeps a dead part, although the rule was allowed, is
  accepted. The random tests rely on that. Compare the costs to see what a rule does.
- **That the counts are right.** In `verify`, `observed` is only held against its upper limits. A count that
  is too low is accepted. For the full run the second checker counted again, but not the most numbers at once
  in a plan with a `repeat` or in a network, and not the ways by hand, `interpret` or plans with a rule off.
  Times and memory cannot be checked from the files at all.
- **The text** in `declined.why`. Only that the rule was really not used there is checked. The list of
  allowed rules must have every rule that was used, but the checker cannot know what else was allowed.
- **Large tables.** The checker stops at 1,000,000 products for one table or one step of a `repeat`,
  and 20,000,000 in all, and says "not checked". The planner accepts some plans above that: two steps
  over a state of 300 points take 27,000,000 products. A `repeat` of more than one step can have at most
  100 points in its state.
- **The library itself.** Both sides use its fractions. For equal steps the checker uses whole numbers over
  one denominator instead, and goes step after step, or from the other end of the number of steps if
  there are very many.
- **Tight bounds.** The bounds treat units as if they could all be at their worst at once. They are never
  too narrow, but often too wide: with `u = v = x`, the unit `max(0, u - v)` is always 0, and its bounds
  on `[-1, 1]` leave room above 0. The plan stays right and keeps the unit.
- **The run directory.** `verify DIR` compares the proofs with the manifest in the same directory, and that
  manifest with the one that was built into the program. It does not look at the records of the times.
  `summarize.py` compares all files with the sums in `hashes.txt`, which can be changed as well.
- **Evidence.** There is no way to write a condition on something that was seen, so nothing was tested
  for it. Leaving out a part because its rows add to 1 would be wrong if that part had been observed.

## A limit that is not one

The planner limits the number of operations, but an operation on long fractions takes much longer. A
chain of 52,000 steps on two states needs few operations and gives fractions of 260,000 bits, just inside
the limit. It took 15 seconds, planning, running and checking together, on a busy machine. The time limit
has to be enforced from outside.
