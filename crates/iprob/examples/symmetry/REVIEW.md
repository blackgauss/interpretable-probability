# Are the results right? A separate check

`oracle.rs` works out the answers again, mostly by trying everything, and compares. `bench.rs` runs
the cases and measures them. `summarize.py` turns a run into tables and decisions.

This page is about the code, a pilot of 251 cases, the full run of 1,107 cases, and a [later trial](#after-the-full-run) of 707
cases. The full run was
checked in two ways: by `verify`, and by a separate program in Python that was written from the plan and
shares only the files with the code. **It found no wrong number.** What it found instead is about what
the numbers mean, and that is under "The strongest counterexamples".

**Sizes and seeds that were seen too early.** No case with 16 or 32 inputs should have been run before the
cases were fixed. Some were:

- To test the tables, `shuffled` and `random` were tried once with 32 inputs, 65,536 rows and the seeds
  300 to 319. On `shuffled` the fixed wiring lost by 0.4844 [0.4793, 0.4896] bits, so the answer to the
  criterion `selection` was known in advance.
- Three single learner cases were run with 200 and 219, which were seeds of the full run at that time.
- All cases of `models` were run twice with the seeds the full run had then, also with 16 and 32 inputs. So
  were some of `bench/search`.

The criteria were written before that and were not changed after it. The seeds of the full run were then
changed to 400 and up, in all three parts, and nobody had run those before the cases were fixed. So the
numbers of the full run are new, but it is not a test at sizes that nobody had looked at.

## How to repeat it

From the root of the repository:

```sh
cargo build --release -p iprob --example symmetry --example compile_exactly   # the second one is for adapters/compile
cargo test --release -p iprob --example symmetry
cargo run --release -p iprob --example symmetry -- check
cargo run --release -p iprob --example symmetry -- run DIR
cargo run --release -p iprob --example symmetry -- verify DIR
cargo run --release -p iprob --example symmetry -- one oracle/solver/named     # any single case
cargo run --release -p iprob --example symmetry -- one learners/shuffled/32/65536/400
python3 crates/iprob/examples/symmetry/summarize.py DIR
```

To fix the cases before the full run, write the output of `cases` to a file, call
`summarize.py --freeze FILE`, and build again. After that `run` refuses other cases. The limits and the
criteria are in `manifest.json` too. The program holds that file, so a change needs a new build.

## What is worked out again, and how

| claim | the other way | what is shared with the code under test |
|---|---|---|
| 520 functions and 260 keys | all 65,536 tables of 16 values. A program can make one only if, written as a square with A, B down and C, D across, it has at most two kinds of rows and two kinds of columns. By hand: 2 + 14 + 14 + 10 * 7 * 7 = 520 | nothing |
| best keys, score, predictions | every one of the 260 tables scored with whole numbers, on 40 random data sets, 24 of them with a tie | the library's fractions |
| how many programs a key stands for | all 4,096 programs, one row and one gate at a time | nothing |
| found symmetries | every permutation of up to 8 places, against all that the generators make | nothing |
| more than 8 places | a search of its own, below | nothing |
| the check of one permutation | 275,191 permutations on 20 graphs, all ordered pairs | nothing |
| factors, chains, sums, maps in a row | 3,840 tables, 150,000 chains, 358 pairs of maps, by direct sums. For chains also two steps and then the block against the block and then two steps | nothing |
| counts in blocks, nested exchanges | all 64 graphs on 4 places with all 15 partitions, and 6 trees on 3 graphs. The keys must be exactly the orbits of rows | nothing |
| the proposed tree | built again from the words of the plan, on 15 data sets | how the rows are made |
| the selected model | the rule applied again to the recorded losses and sizes. The test loss of each model that is written out is computed again | how the rows are made |
| the 335,924 functions of `models/whole` | 1 + 2 * 259 + 5 * 259 * 259 | nothing |

`verify` does this for the records of a run, runs every case again in a process of its own, and checks
every certificate. A case that is stopped by the clock is counted and not compared.

**More than 8 places.** The claim "there are no other symmetries" is checked in two halves. The generators
are turned into one list for each place, by taking random products apart. Then, for every place that the
lists do not reach, a search shows that no symmetry goes there. What the search says is certain. That the
lists are full is only very likely, but if they are not, a right answer is called wrong, and never the
other way round.

## What was tried to break it

- 43 certificates that are wrong by construction: a changed key, rates that go to the wrong place, false
  generators, a missing generator with the claim to be complete, wrong blocks, wrong witnesses. All are refused.
- 14 mistakes put into the code on purpose, one at a time, such as a stopped search that claims to be
  complete, a lost generator, single entries compared instead of totals, and a wrong number of
  programs for a key. Each made at least one `oracle` case fail, and without them all pass.
- Runs changed by hand, also with the sums of the files made to fit: a missing case, a case that is there
  twice, another choice, turned rates and a removed generator. `verify` found all of them.
- 123 searches stopped early, and one with no time at all. What they had was right, and none claimed more.

## What went wrong on the way

- The first version of the check for more than 8 places called a right answer wrong, on a ring of 64. Its
  random products could miss places. It now fills each list completely.
- The plain search that the package is timed against was at first about 100 times slower on some graphs than it had to be,
  because it worked out the same things again. That made the package look better than it is. It was
  corrected before any full run.
- The first pilot said that the four ways to search disagree in 2 of 6 cases. That was the comparison: it
  included the order of the two rates, which can be turned if opposites are not merged. Keys, scores and
  predictions were the same. Now these are compared.

No error was found in the finished code of the other parts. The
`check` of every part, the tests of the example and the pilot all passed on the same files.

## The full run, worked out again

All 1,107 cases have a record, all are complete, and none was refused, stopped or failed. The files named in the
manifest were the same after the run as before it.

| part of the run | done again by the separate program | found |
|---|---|---|
| four bits: `demo`, `bench/search` | all 4,096 programs and 260 keys, all scores as fractions, on 44 data sets. The rows of `bench/search` were made again from their seeds | same counts, best keys, scores and predictions |
| 50 graphs with their generators | up to 8 points (27 graphs) every permutation against all that the generators make. Above that (23 graphs) the exact size of the whole group by another search, and a proved lower bound for what the generators make | same groups. Two records do not claim to be complete, and they do not have to |
| factors, chains, maps of rates, flips | every row of the certificates, chains for 8 steps, wide programs on 4,000 rows | all hold |
| the 15 partitions | their order, the 60 pairs where neither is finer, and all 60 cases of `models/partitions` from their seeds | same losses and choices |
| `relabel`, `average`, `functions`, `whole` | all of it, also all 540,800 programs on 8 inputs for 12 data sets | same |
| `climb`, and `flips` where all rows fit | where each search ends, how many scores it asks, how many programs are left | same |
| **the learners, all 880 cases** | rows from the seed, profiles, tree, all eight models, both gate searches with their random starts, the choice, and the true wiring | same in 97,251 comparisons |

For the learners this includes both sizes with 32 inputs. Each model was compared as a whole, with its
rates, by the short number in its record. Losses agree within 1e-9. In the separate program the test rows are made
only after the choice. As it finds the same models, no model of these 880 cases can depend on them.

All medians are the same to four digits. The intervals were drawn again with other random numbers and
100,000 draws. Their ends move by at most 0.0033, and no decision changes. With only 20 seeds a t interval is
a little wider. Two intervals of the comparison with fixed wiring just miss zero, and with a t interval they do not.
They should not be called gains:
`masked` with 32 inputs and 65,536 rows (0.0026 [0.0001, 0.0061], better in 4 seeds and worse in 3), and `random`
with 16 inputs and 4,096 rows (0.0006 [0.0001, 0.0012]). The interval of `masked` with 16 inputs and 4,096 rows
contains zero in both ways.

149 whole cases, at least one of each of 76 kinds, were run again with `one`. All but the cost was the same.
To see that the separate program can say no, eight records
were changed by hand in a copy, such as a key, a removed generator, a loss by 0.000001 and a choice. It named all eight.

## The strongest counterexamples

**1. A tree can be found without any symmetry, and on more tasks.** This is the strongest one against the
proposal by profiles. The rival uses the same balanced shape and the same gate search. It puts two inputs together if
a single gate on them keeps what both together say about the answer:

- For each pair, each other input and each of the 5 gates that use both sides (up to the opposite), count how many bits about
  the answer are lost if only the output of the gate is known and not both values. Add up over the other inputs.
- Take the pair and the gate that lose the least, then the best of the rest, and go on with the outputs.

It does not ask whether the two can change places. Median test loss in bits over the 20 seeds, and in how many the whole
tree was found:

| task, inputs / rows | selected in the run | profiles | rival | tree by profiles | tree by rival |
|---|---|---|---|---|---|
| shuffled 32 / 65,536 | 0.0000 | 0.0000 | 0.0000 | 20 | 20 |
| shuffled 32 / 4,096 | 0.3742 | 0.3742 | 0.2126 | 5 | 3 |
| noisy 32 / 65,536 | 0.4725 | 0.4725 | 0.4725 | 20 | 20 |
| noisy 32 / 4,096 | 0.6628 | 0.7003 | 0.6944 | 0 | 0 |
| biased 16 / 65,536 | 0.0069 | 0.3542 | 0.0000 | 4 | 20 |
| biased 32 / 65,536 | 0.1389 | 0.4063 | 0.0000 | 0 | 20 |
| biased 32 / 4,096 | 0.3920 | 0.4402 | 0.3582 | 0 | 1 |
| xor_first 16 / 65,536 | 0.0746 | 0.4128 | 0.0000 | 0 | 20 |
| xor_first 32 / 65,536 | 0.8012 | 0.8012 | 0.0000 | 0 | 20 |
| mixed 32 / 65,536 | 0.0289 | 0.2364 | 0.0262 | 0 | 0 |
| masked 32 / 65,536 | 0.6681 | 0.6791 | 0.6765 | 0 | 0 |
| chain 16 / 65,536 | 0.0004 | 0.3787 | 0.3787 | 0 | 0 |

So the win on `shuffled` shows that looking for a tree helps. It does not show that symmetry is what helps. The rival was
thought of after the results were known, and in this table it was tried on the same seeds and the same test rows. The [later trial](#after-the-full-run)
has it with new seeds, with the same outcome.

**2. An exact symmetry that the profiles do not see.** In `biased` the two sides of each node can change places without changing
the answer, as in `shuffled`. But the inputs are not equally often on, so their profiles differ. Even with exact profiles,
as from endless rows, the whole tree is found in 4 of 20 seeds with 16 inputs and in none with 32.

**3. Equal profiles without a symmetry.** This is `learners/witness`. The answer is whether an odd number of the first three
of four inputs is on. All pair profiles agree exactly, and still the fourth input cannot change places with another. With the
second one, profiles are wrong in both directions.

**4. The same count, but another orbit.** On a ring of four places 1100 and 1010 have the same count, and no turn takes one to the other.

**5. Merging programs by renamed inputs.** On `models/relabel/lopsided` this misses the best program by 0.32 bits for each
answer, and it does so on 16 of 20 data sets that nobody designed.

## What the results can and cannot say

- `shuffled` and `noisy` are made in just the way that the proposal looks for. A win there says that it finds
  what was planted. `chain`, `masked`, `xor_first` and `parity` were not made for it, and have to be
  reported next to it.
- **Beating fixed wiring is a weak test.** On `shuffled` the fixed tree is wrong by construction. On `chain`, `mixed` and most
  of `biased` the decision tree was selected, so the win there is not one of the proposal.
- The decision tree was not held back much by its limit of 12 levels. With 14, 16 and 20 levels also allowed, its median on `shuffled`
  with 32 inputs and 65,536 rows goes from 0.2223 to 0.2254. It does get better in other places, such as from 0.7489 to 0.4878
  on `masked` with 16 inputs and 65,536 rows. That is better than the model selected there, with 0.5845.
- The selected model is good at few of the hard tasks. On `xor_first` with 32 inputs it stays at 0.80 bits, where the true
  wiring gives 0.0000.
- **No speed comes from the symmetry package in the search on four bits.** The small search takes 8 of 16
  gates for each node, and does not call the package. The fair comparison is with making all 4,096
  programs and looking each table up, opposites together, before fitting. Both fit 260 times. The difference is 0.17 [-0.11, 0.41] ms with 64
  rows and 0.15 [-0.32, 0.66] ms with 256, so the criterion `search_speed` failed.
- On more inputs a plain trick is hard to beat: one pass over the rows gives the scores of all 16 gates of a
  node, and uses no symmetry.
- The package is not always the fastest way to find symmetries. A plain search is as fast or faster on
  most graphs of up to 32 points. The package needed less than 2 ms for every graph. It is clearly better on long rings (0.6
  against 100 ms for two rings with 128 points together), and where every point has three neighbours by chance. There the
  plain search did not end within 3 million steps with 64 points. The plain search is no other library.
  A better plain search ends on these graphs too, see [below](#after-the-full-run).
- Graphs in `bench/solver` have at most 128 points. Nothing is known here about larger or harder ones.
- The machine was busy during the whole run. Differences in time that are small should not be used.

## After the full run

A second review, with programs that are not in this repository, tried to break the parts and the claims.

- **It found no wrong answer.** It compared 225,350 random graphs of up to 7 points with all permutations, and 9,661 graphs of 8 to
  16 points with a full count. It left out 209 graphs with more than 3,000 symmetries. Of 450,700 searches with a limit 373,505 were stopped, and none
  claimed too much. 238,019 keys of nested exchanges and 244,203 keys of block counts were exactly the orbits of rows.
- **It found claims that were too strong and baselines that were too weak.** They could not be answered from the full run, so `later.rs` was added. It
  has new seeds, 1500 to 1519. What was expected was written, and all files were hashed, before one of them was run. The code was tried
  before that on the seeds 400 to 419 and 1400 to 1419, so the outcome was no surprise.

| what the review said | what was done |
|---|---|
| a tree can be found without asking about symmetry | `later/trees`, `no symmetry` |
| the proposal fails on `biased` and `xor_first` for reasons that can be repaired, and depends on which value is called "on" | `later/trees`, `up to a factor`, `layer by layer` and the task `negated` |
| the decision tree was held back by 12 levels | `later/trees`, `deeper tree`. The full run stays as it is |
| most of the time on four bits is spent on exact fractions | `later/search` |
| the plain search for symmetries is weak on graphs with three neighbours, and it was timed once while the package was timed up to five times | `later/solver`, with a better search and one clock for all |
| `search_speed` could hardly pass, as the effect is smaller than the noise | said in the report. The criterion and its verdict stay |
| the solver has no part in the smaller searches or in the learners | said in the report |
| gains that only just clear zero are no gains | said in the report |
| on `masked` the search for gates gets stuck with the true tree too. With 7, 31 and 127 random starts it ends below 0.01 bits in 2, 3 and 8 of 20 seeds | said in the report. More starts were not added |

The full run was then repeated with the final files. All 1,107 records are the same but for time and memory. `verify` was run on it and on the
later trial. All 1,107 and all 707 cases came out the same, and the 137 and 27 certificates hold. The answers of 897 cases of the full run were worked out in
another way, and none of the later trial. The first run is kept as `evidence/run`, and its manifest names the files as they were then.

## What is assumed

- Balanced shape: by `fixed`, `proposed` and `grouped`, and by the rival above. On `chain` it is wrong, and both kinds of proposal fail.
- The rows of one seed share random numbers across tasks and sizes. So the 20 seeds are separate evidence, but the
  44 rows of the tables are not.
- The intervals treat the 20 seeds as drawn from all tasks of that kind. They say nothing about other generators.

## What is not checked

- How the random numbers are made. The separate program follows the source of the library `rand` for this, and takes the
  description of each task from `data.rs`. A task that is not what its name says would be found only by its own tests.
- The gates found by the learner. It is a search that can miss the best program, and it does not claim more. On `masked`
  it fails even with the true wiring (0.55 to 0.61 bits).
- Times and memory were not measured again. They are from one run on a busy machine.
- `models/flips` with 16 and 32 inputs, `models/diagrams`, and in `models/climb` how often each way counts all rows. These were
  only run again with the same program. So were the counts that the `oracle` cases give of their own work.
- The compiler. Its answers were compared with the program row by row, also for the 20 rows with 32 inputs. For all rows of 32
  inputs at once it refuses, as the table would be too large, and the record says so.
- The later trial has no second calculation of its own. In four cells that had been tried before, its ways to propose a tree gave the same
  number of trees as the separate programs that they come from.
- `verify` runs the same program again. That shows that a case comes out the same, and not that it is right.
- The memory limit is one of address space, 512 MiB for each process. A case that reaches it is
  recorded as failed.
