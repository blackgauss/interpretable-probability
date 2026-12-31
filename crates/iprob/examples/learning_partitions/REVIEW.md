# Are the answers about partitions right? A separate check

`oracle.rs` works out by itself what is right, and compares the library and the files of a run with that.
Nothing on this page is a result about learning or about speed. Those belong into `REPORT.md`.

**State.** All checks below pass. 44 faults were put in one at a time, and the check finds each of them. Three of
them it did not find at first, and it was made stricter for these.
The full run was worked out a second time by another program, and nothing in its files is wrong. But the three gates about
cost that passed there do not hold against a [stronger simple way](#the-strongest-cases-against-what-passed).

## How to repeat it

From the root of the repository:

```sh
cargo test --release -p iprob --example learning_partitions oracle::
cargo run --release -p iprob --example learning_partitions -- check
cargo run --release -p iprob --example learning_partitions -- one demo/six generated     # one case again
cargo run --release -p iprob --example learning_partitions -- replay FILE                # one problem again
cargo run --release -p iprob --example learning_partitions -- verify DIR                 # the files of a run
```

`replay` solves the problem in the file by the library, and then `oracle.rs` adds up the same masses without it.
It ends with an error if either one does not agree with the answers in the file. The problems on this page can be
pasted as they are.

## What is taken for granted

- `Rational` and `Space`. For runs also the code that makes a case: the clouds with their truth, and the tables of `cost`.
- What is right uses numbers and lists only, in one module that sees nothing of this experiment. Two points are
  together or not. A chance is a sum of masses over all partitions, divided by another such sum.
- All partitions of up to seven points come from all sets of pairs, 2,097,152 for seven points. A set is thrown away
  if it has exactly two pairs of some three points. What is left is 1, 2, 5, 15, 52, 203 and 877.

## What was compared

| check | how much | what it can find |
|---|---|---|
| all partitions, once and in order | 1 to 7 points | one that is missing, there twice or at another place |
| searches that stop | every limit on partitions and steps, and memory in steps of 8 bytes, up to 5 points | a part that is called the whole, or a limit that is passed |
| joining whole blocks | every partition of 1 to 7 points, 22,207 results, two ways | a wrong lift, a lost coarsening |
| two partitions with each other | 44,168 pairs, crossing ones too | a wrong refusal or a wrong pair as its reason, a wrong loss, wrong `with` and `shared` |
| families that are cut down | every partition of up to 5 points, 7 laws | mass on what is not allowed, and evidence that cannot be |
| chances of pairs and numbers of groups | 9,791 questions, 3,652 of them about what cannot happen | a wrong sum, histories that are counted once, 0 in place of "impossible" |
| decisions | 149 laws, some about blocks with sizes, some with actions that the family does not have | a wrong loss, ties that are left out |
| other names | every order of 4 and of 5 points, with other numbers for the blocks | an answer that depends on names |
| what makes no sense | 32 calls, with the same calls on what fits | spaces of the right size with another name or order, no mass, negative mass, steps that cross |
| joins that are taken back | all ways to join up to 5 points one by one, also with a step left out, and every choice | a join that is missed or made up |
| proposed histories | two seeds, 40 histories, many limits, and 4,000 first joins | steps that are not nested, seeds that do not give the same again, the wrong noise |

A tie is all of the best ones, and the answer is the first by block numbers. With other names for the points the same
ones tie. Which of them is first can change, and that is what the rule says.

## The smallest cases

**Only a split repairs this.** `b` and `c` were joined first, and `ab / c` is right. Two partitions keep `b` with `c`,
and neither is right: their adjusted Rand indices are -1/2 and 0. Stopping earlier does not help either, as all apart has 0. Two
points are not enough for this: there every partition is a step of the history. Here nine tenths of the mass is on the right
one, and it is refused because of `b` and `c`:

```sh
cargo run --release -p iprob --example learning_partitions -- replay /dev/stdin <<'END'
{"format":"learning_partitions/1","points":{"name":"point","labels":["a","b","c"]},"mass_on":"partitions","partitions":[[0,0,0],[0,0,1],[0,1,1]],"masses":["1","18","1"],"reach":{"kind":"sampled","domain":"three partitions"},"fine":[0,1,1],"separated":[null,["b","c"],null],"ask":[{"together":["a","b"]},{"groups":2}],"answers":["1/2","1/2"]}
END
```

**A split that breaks what was right.** With `ab / c` still right, now `a` and `b` were joined first, and the index is 1.
The revision to `a / bc` takes that join back and has -1/2. So "it takes a join back" says nothing about whether that was good.

**The most probable partition is not the one with the least loss.** `abc` has 3 of 7. Its expected loss is 10/7, and `ab / c`
has 8/7. The loss counts pairs, and only `a` and `b` are more likely together than apart:

```sh
cargo run --release -p iprob --example learning_partitions -- replay /dev/stdin <<'END'
{"format":"learning_partitions/1","points":{"name":"point","labels":["a","b","c"]},"mass_on":"partitions","partitions":[[0,0,0],[0,0,1],[0,1,2]],"masses":["3","2","2"],"reach":{"kind":"sampled","domain":"three partitions"},"fine":null,"separated":[],"ask":[{"groups":1},{"together":["a","b"]},{"together":["a","c"]},{"together":["b","c"]}],"answers":["3/7","5/7","3/7","3/7"]}
END
```

**Likely pairs are not a partition.** `a` is with `b` in two of three, `b` with `c` in two of three, and `a` with `c` in one:

```sh
cargo run --release -p iprob --example learning_partitions -- replay /dev/stdin <<'END'
{"format":"learning_partitions/1","points":{"name":"point","labels":["a","b","c"]},"mass_on":"partitions","partitions":[[0,0,0],[0,0,1],[0,1,1]],"masses":["1/3","1/3","1/3"],"reach":{"kind":"sampled","domain":"three partitions"},"fine":null,"separated":[],"ask":[{"together":["a","b"]},{"together":["b","c"]},{"together":["a","c"]}],"answers":["2/3","2/3","1/3"]}
END
```

**Impossible is not 0.** One group has no mass. Its chance is 0, and there is no answer to what holds if there is one group:

```sh
cargo run --release -p iprob --example learning_partitions -- replay /dev/stdin <<'END'
{"format":"learning_partitions/1","points":{"name":"point","labels":["a","b"]},"mass_on":"partitions","partitions":[[0,0],[0,1]],"masses":["0","1"],"reach":{"kind":"exhaustive","domain":"all partitions of point"},"fine":null,"separated":[],"ask":[{"groups":1},{"together_if_groups":[["a","b"],1]}],"answers":["0",null]}
END
```

**Two histories that end at one partition.** With mass on histories it has 2/3. With `"mass_on":"partitions"` the same file is refused:

```sh
cargo run --release -p iprob --example learning_partitions -- replay /dev/stdin <<'END'
{"format":"learning_partitions/1","points":{"name":"point","labels":["a","b"]},"mass_on":"histories","partitions":[[0,0],[0,1],[0,0]],"masses":["1/3","1/3","1/3"],"reach":{"kind":"sampled","domain":"three histories"},"fine":null,"separated":[],"ask":[{"groups":1}],"answers":["2/3"]}
END
```

**A part that is called the whole.** This one is wrong, and has to end with an error. One of the two partitions is missing.
The library cannot see that, as it believes what a file says about its search. The separate check counts:

```sh
cargo run --release -p iprob --example learning_partitions -- replay /dev/stdin <<'WRONG'
{"format":"learning_partitions/1","points":{"name":"point","labels":["a","b"]},"mass_on":"partitions","partitions":[[0,0]],"masses":["1"],"reach":{"kind":"exhaustive","domain":"all partitions of point"},"fine":null,"separated":[],"ask":[{"groups":1}],"answers":["1"]}
WRONG
```

It counts for `all partitions of ...` and `all ways to join whole fragments`. For a domain with other words it cannot.

## Were the checks checked?

Each fault was put into the code by itself, and only the tests of `oracle.rs` were run. The last column is the smallest case
that showed it.

| fault | shown by |
|---|---|
| **listing:** the last partition is left out | 1 point |
| a number goes up too far at the seventh point | 7 points |
| a stop at the limit of steps is called exhaustive | 1 point, 0 steps |
| one partition, or one step, over the limit | 1 point, limit 0 |
| steps are counted for blocks and not for points | 2 points in one block |
| memory is counted without the points | 1 point |
| **families:** the masses of equal histories are not added up | 2 points, 3 histories |
| repeats are taken for different partitions; a negative mass is hidden by a sum | `ab / cd` twice, masses 3 and -1 |
| partitions of two spaces in one family; a lift does not compare spaces | 4 points `p` with 4 points `q`, and with `b a c d` |
| the order is turned around | 2 points |
| only the first of a tie, or ties from the end | 5 partitions of 3 points |
| the size of a block stops at 2 | 3 points in one block |
| `separated` asks the wrong way around | `ab` and `a / b` |
| masses stay as they were when a likelihood is seen | 2 points |
| **decisions:** sizes are left out, or added in place of multiplied | 2 points |
| masses with denominators that do not divide each other | 2 points |
| an action that tells points apart which the family never does | 3 partitions of 5 points |
| the largest loss; one group less; a chance that is not turned into a change | 1 or 2 points |
| pairs count twice, or pairs of both are not taken off | `ab` with `a / b`, and with itself |
| too few sizes are taken | 4 points, 3 sizes. This ends in a panic of the program and not in a refusal |
| **search:** nothing is refused, or it is asked the wrong way around | 2 points |
| a smaller domain is called the same question | 1 point |
| steps that cross are taken for a history | `ab / cd`, then `ac / bd` |
| the last step is no place to stop | 6 points |
| a join is taken back if any pair of it is apart | `ab`, then `abc`, and the choice `ac / b` |
| a join has the number of the step before | 2 points |
| one stream for all histories; the noise is taken off and not added | 3 blocks, 4,000 histories |
| a stream that depends on how many histories there are; the smallest score first; the order of the joins matters | 5 blocks |
| a search that stopped is called a sample | 5 partitions |
| **problems:** the fragments are not applied; 0 for what cannot happen; the condition is left out | 2 points |

Three got through the first version of the check, and it was changed for each:

- One stream for all histories. Each history was only compared with itself. Now they also have to differ.
- Noise that is taken off. Now the first join has to be drawn in proportion to e^(score / noise). For the best of three
  that is 0.665. With the noise taken off it was seen in 0.701 of 4,000 histories, and that is found.
- Memory that is counted without the points. The bound was too loose.

A test changes a small run in 21 ways, such as another answer, a metric that does not fit, or a record that is missing or
there twice, and makes the sums in `hashes.txt` fit again. Each one is found for the right reason.

**A real run.** `verify` was tried on a small pilot: two clouds of 120 points, the cases of `cost` for 6 points and those of `observed`,
96 records in all. Every answer was right. But it said that `relations on histories` for `cloud/arms3/n120/s900` does not come out
the same again. That was no wrong result: `best_ari` was 0.10262414954955568 in the file and 0.10262414954955569 when it was made again, as
reading a float from JSON can change its last digit. With metrics compared to 12 digits, in a private copy, all 96 came out the
same. `bench.rs` was changed since to read floats exactly, and has a test for that. After that a larger pilot was checked, with
117 clouds and `cost` up to 9 points. All 2,907 answers were right, but `verify` called a proof wrong that was only too long
for the checker. That was a fault of `bench.rs` too. With both repaired, a small pilot of 146 records passed from start to end.
Two copies with one fault each and with right sums were refused: two chances exchanged in `cost/groups/n6/s900`, and one state of
`cost/chain/n6/s900` sent to another block.

## The full run, worked out a second time

This is about the first full run, `evidence/run`. What was changed because of it is in `REPORT.md`.

A second program was written for this from the brief and the formats of the files. It is in another language and is not kept
here. It shares no code with the experiment, but the way in which a seed makes a case had to be written the same again. The sums in
`inputs.jsonl` say whether that came out right, and they do for all 468 clouds and all 84 cases of `cost`.

| what | how much | not the same |
|---|---|---|
| the numbers of the demo | all | 0 |
| index, count error, loss, splits and regret of each cloud, from its partition | 10,764 partitions | 0. The index differs by at most 2e-16 |
| joins taken back or not, and what that gained | 7,488 | 0 |
| the best of all coarsenings of the greedy partition, by listing them | 331 clouds with up to 7 greedy groups | 0 |
| `likelihood` and `held out` on coarsenings: hidden points, answers, choice, expected loss | 130 choices on 65 clouds | 0 |
| the observation model: chances, posteriors, groups, choices, losses, worth of one more pair | 10 cases, both ways | 0 |
| answers of `cost`, by adding up | 624 records | 0 |
| proofs that were written down: their tables, and the answer from these | 129 | 0 |
| the bridge, from what was given | 60 | 0. 252 changed ones were all refused: a block, a mass, an answer, a name or a step |
| paired differences with intervals from other draws | 74 lines, 12 gates | 0 verdicts |
| cost gates, from the single rounds | 6 gates | 0 verdicts |
| whole cases done again by the experiment itself, all but times | 9,085 records | 0 |

`verify` had time for 2,329 of the 11,408 records, and these are the first 101 clouds in the order of the manifest. They are
spirals with one to three arms and no others, and of `cost` only the proofs were checked again. All other records were then done
again apart from it, so now each one has been. For the 367 other clouds that was the same program with one more command, which does
many of them in one process. The rest used the program of the run as it is. `verify` was changed after that: it now takes the first seed of
every shape and size, then the second, and so on. In the full run that was made again with the final files it had time for 2,078 records, and all came out the same.

The intervals of `summarize.py` draw 12 clouds from 12, which makes them about 4% too short. With Student's t in their place
no verdict changes. The nearest one is `learned on coarsenings` against `polar alone` on 4 and 5 groups. It ends at +0.047, and
from +0.050 on it would be called blind. It has 72 clouds and needs 131, so "not passed" says no more there than "blind".

### The strongest cases against what passed

**Fewer states do not pay for one table.** `fewer states` and `fewer states, by arrows` passed on `observed` only, against `indexed` and `kept`.
Both of these write every chance of the table as a long whole number and keep a list of them. One pass over the same table does not
need that. It adds up mass times chance for each answer in whole numbers of 128 bits, over one denominator, and keeps the answer
for the next use. It gave the same fractions in all 12 cases of `observed`:

| points | uses | one pass | `grouped, indexed` | `kept` |
|---|---|---|---|---|
| 7 | 1 | 0.09 ms | 0.23 ms | 0.41 ms |
| 8 | 1 | 0.35 ms | 0.85 ms | 2.0 ms |
| 9 | 1 | 2.0 ms | 4.8 ms | 12 ms |
| 9 | 100 | 2.1 ms | 7.5 ms | 12 ms |

It was at least twice as fast as both grouped ways in each of the 12 cases, so all six regimes that passed would be lost.
There is a reason for that: to check that a block has equal rows, `factor` reads all rows, and that is as much as it takes to
answer. Blocks can only pay if they are used for more than one law or question, and a run has no such case with a table of chances.

**Neither does generating coarsenings, by the rule of 9/10.** `generate, by numbers` passed for `sparse` with 8 and 9 points and 100 uses. Instead of block numbers
each partition can be one number with a bit for each pair of points, and then "keeps these blocks whole" is one `and`. That gave the same
answers in the first 100 questions of all 12 cases. It took 0.82 to 0.99 of the time of `generated, indexed` with 8 points, and 0.84 to 0.86 with 9.

Both were measured in one process, 14 rounds in turns after one to warm up, with other work on the machine. That is no
gate. It is enough to say that the rivals in the manifest were not the strongest ones. Both ways are in the example now, as `one pass` and
`pairs as bits`. `later` measures them like all others, one process for each, and comes to the same: see `REPORT.md`.

**The right number of groups and the wrong partition.** `cloud/arms2-gap/n800/s606` has two arms with a gap. The greedy joins stop at
four groups with an index of 0.50. Joining the right two pairs of them gives 0.975, and that is among the candidates. `learned on histories` takes
two groups too, and joins the wrong ones: 0.02, with a count error of 0. `relations on histories` keeps the four. So a count error of 0 says little.

**More histories are not all candidates.** For `cloud/arms2-gap/n800/s602` one of the 15 coarsenings of the greedy partition has 0.965, and
`learned on coarsenings` takes it. The best of 4,028 candidates from histories has 0.514. Coarsenings have the better candidate, by more than 0.02, on 53 of 396
clouds, and histories on 184. Neither pool contains the other.

**Does `revision` only count candidates?** Histories have about 4,000 candidates, and coarsenings a median of 15. Where there were at least
1,000 coarsenings, on 56 clouds, `learned on histories` was still better by 0.052, give or take 0.037. This was looked at afterwards and has few clouds.
On the 100 clouds with ten or more greedy groups the coarsenings are a sample too, though the manifest says that they are listed completely.

**Taught on two arms, it passes on average only.** On `rings3` it is 0.244 below `greedy`, and on `arms3` 0.119. For `cloud/rings3/n800/s600`
the greedy partition has 0.996 and is among the candidates, and this way takes one with 13 groups and 0.308. On 5 arms alone nothing is shown:
+0.040, give or take 0.06. What passes for `4 and 5 groups` comes from 4 arms.

**It has not learned to say two.** `learned on histories` says two groups for none of the 72 clouds with 4 or 5 arms. But it says the right number
for only a third of `arms4` and a sixth of `arms5`, mostly too many, and two or more for every cloud with one group. No cloud in
`train` had one group.

One case again, with everything but the times as in the run. A learned way takes some seconds more, as it learns first. All seven were tried:

```sh
cargo run --release -p iprob --example learning_partitions -- one cloud/arms2-gap/n800/s606 "learned on histories"
cargo run --release -p iprob --example learning_partitions -- one cloud/arms2-gap/n800/s602 "learned on histories"
cargo run --release -p iprob --example learning_partitions -- one cloud/arms2-gap/n800/s602 "learned on coarsenings"
cargo run --release -p iprob --example learning_partitions -- one cloud/rings3/n800/s600 "learned on histories, with polar, taught on two arms"
cargo run --release -p iprob --example learning_partitions -- one cost/observed/n9/s800 "grouped, indexed"
cargo run --release -p iprob --example learning_partitions -- one cost/same-support/n7/s800 "grouped, compiler"   # blocks are refused
cargo run --release -p iprob --example learning_partitions -- one observed/pairs/n6/s702 library                  # most probable is not least loss
```

## The adjusted Rand index

It is worked out from all pairs of points, as a fraction. By hand: 1 for equal partitions with other names, 4/7 for `ab / cd`
and `ab / c / d`, -1/2 for `ab / cd` and `ac / bd`, and 8/33 for `abc / def` and `ab / cd / ef`. It is 0/0 only if both have all
points together, or both have all apart. Then they are equal, and it is 1.

**It says nothing about a cloud with one cluster.** Against one cluster every other answer has 0: one point
split off, and all points apart. So for disks the index is the same as "not split at all", and a mean over disks is a
count of those. How bad a split is can only be seen from the loss in pairs. The same holds if the truth is all apart.

## What these checks cannot show

- **Two families with equal names and sizes take quantities of each other.** The spaces of hypotheses are only numbered. The
  smallest case: `abc`, `ab / c` in one family and `a / bc`, `a / b / c` in the other, both called `h`. "One group" of the first gives 1/4 in the
  second, which has no partition with one group. With another name it is refused. A test holds this down.
- What "taken back" means is a choice. A join of two parts counts as there if some point of the one is with some point of the
  other. With `ab`, then `abc`, and the choice `ac / b`, only the join of `a` and `b` is taken back, though `b` and `c` are apart too.
- Nothing above 7 points was compared with all partitions. Up to 500 points only one answer at a time is worked out again.
- Whether a score is a good one, or a pool has good candidates, is not asked here. `verify` works out `ari`, `count_error` and
  `split_disk` again from the answer and the truth. It has no pool, so `best_ari` and `regret` can only be held against each
  other, and by making the whole result again. The files of a run have no pool either. So for candidates from histories, and for all
  learned scores, the choice was only made again by the same code. The trees and the greedy joins were not written a second time.
- A tie goes to the first one. In 44 of the 130 choices that were worked out again, several candidates had the most mass.
- Times cannot be done again. The machine had other work during the run, with a load of 3 to 29.
- That the truth does not get into candidates or scores cannot be seen from the outside. It has to be read in `fragments.rs`.
- The rule that makes a case is trusted. It was written twice, and gives the same clouds and tables. If the rule itself is a bad
  one, that would be the same for all ways.
