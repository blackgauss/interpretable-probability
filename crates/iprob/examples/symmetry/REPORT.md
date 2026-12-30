# Can symmetry make model search smaller?

**Yes for exact counting, but a plain list does it too. Not shown for learning from samples.** Exact
symmetries can be found and checked. Programs that predict the same need one fit and not many. But the
symmetry solver has no part in that saving. In learning, symmetry in the rows did help to find a
hidden tree on the task made for it. A simple rival that never asks about symmetry did as well there, and
much better on two other tasks.

## One decision, from start to end

Four bits A to D. A and B meet in a gate, C and D in another, and the two results in a third. Each
gate is one of 16, and the chance of yes is fitted for each value of the last one. There are 39 answers
(`demo/first`).

- **What was identified.** The 4,096 settings of the gates give 520 functions, and these split the 16 inputs into
  at most two groups in only 260 ways. The program `(not (A or B)) or (not (C or D))` makes the same two groups as
  `(A or B) and (C or D)`. It was not fitted. Its rates 37/42 and 3/40 change places, and then every prediction is the same.
- **Which fits were avoided.** 3,836 of 4,096. Only 512 programs had to be written down for that. The best
  groups, the score and all 16 predictions are the same as when everything is fitted. The best is
  `(A or B) and (C or D)`, with 0.3896 bits for each answer.
- **Which distinctions still mattered.** If the two rates are fixed at 1/4 and 3/4, opposites predict different things and there are
  520 cases, not 260. Merging them then loses the best program. Programs may also not be merged because their inputs have other names:
  on a data set made to show it, that loses 0.32 bits for each answer (`models/relabel/lopsided`).
- **What was predicted on new data.** The row 1010 was not in the data. It gets 37/42, the rate of its group. Four
  bits have no fresh rows, so the test is on 32 inputs (`learners/shuffled/32/65536/400`). There a tree was
  proposed from 65,536 rows, its gates were searched, and it was selected on validation rows. It got all 8,192 fresh
  answers right. The constant is wrong in 12.3% of them, the wrong tree in 12.3% and the decision tree in 6.9%.

The last point is a success on data made for it. What it does and does not show is under [question 3](#3-choosing-from-samples).

## Three questions, three answers

| question | answer | strongest baseline | strongest counterexample |
|---|---|---|---|
| Can exact symmetries be found? | Yes. Every group was right wherever it could be checked, and a stopped search never claimed to be complete | A better plain search, written later. It also finishes all 27 graphs, in at most 2.99 ms | Nothing against its answers. Against its need: on 17 of the 27 graphs the better plain search is as fast or faster |
| Can the same predictions be fitted only once? | Yes: 260 fits, not 4,096 | A list of what was fitted gives the same 260. Scoring all 4,096 programs in floats takes 0.23 ms, against 7.75 ms for the small search with exact fractions | Merging by renamed inputs missed the best program on 16 of 20 data sets that nobody designed |
| Do symmetries in the rows lead to a better model? | They lead to the right tree on `shuffled`. That symmetry is the reason is not shown | A way to find the tree with no idea of symmetry: with 32 inputs and 65,536 rows it does the same on `shuffled`, and finds 20 of 20 trees against 0 on `biased` and `xor_first` | The same function with some inputs turned around: from 20 of 20 trees to 0 |

### What was supplied, inferred, assumed and proved

| | in the exact part | in the learning part |
|---|---|---|
| supplied | the four-bit wiring; the graphs; which rows or columns may change places | the names of the inputs; the true tree, only to a reference that cannot be selected |
| inferred | the best program on the given counts | the proposed tree, the gates, the size of the groups, which model to use |
| assumed | two free rates; no difference in prior or penalty between programs that are merged | that the tree is balanced; neighbours meet (`fixed`); one group for all inputs (`count`) |
| proved | each generator, by comparing every edge; that a finished search missed none, by the argument in `solver.rs`; that merged programs predict the same; that a smaller table or chain is exact | nothing about the data. No proposed tree is a certified symmetry |

The learner never gets the order in which the inputs were shuffled, the gates or the groups.

## The criteria

They were fixed before the full run of 1,107 cases, and have not changed. None of the cases failed, ran
out of time or is missing.

| criterion | found | result |
|---|---|---|
| `solver`: right groups, no false generator, no false claim to be complete | all complete | pass |
| `quotients`: right maps, wrong witnesses refused | all complete | pass |
| `search_answers`: the same 260 keys, best score and predictions | 260 keys, 512 made, 260 fits, same answers | pass |
| `search_speed`: making 512 programs is faster than making 4,096 and looking each up | 64 rows: 0.169 [-0.114, 0.406] ms; 256 rows: 0.146 [-0.324, 0.663] ms | **FAIL** |
| `selection`: `shuffled`, 32 inputs, 65,536 rows, better than fixed wiring | 0.4920 [0.4883, 0.4956] bits, in 20 of 20 seeds. Also better than the decision tree in 20 of 20 | pass |
| `random_labels`: at most 0.01 bits worse than the constant | 0.0017, 0.0001, 0.0023 and 0.0003 bits | pass |
| `test_rows`: other test rows change no model and no choice | all complete | pass |

An interval is a 95% bootstrap of the mean difference within a seed, over 20 seeds. Losses are log losses in bits for
each answer.

**`selection` was not a surprise.** Before the cases were fixed, `shuffled` had been tried at this size on 20 other
seeds, against the plan, with nearly the same result. The seeds of the full run were then changed to new ones. [REVIEW.md](REVIEW.md)
has the list of all cases that were run too early.

## 1. Exact symmetries

The package `iprob-symmetry` has permutations, groups given by generators, a search for all
symmetries of a colored graph, and maps that forget only what may be forgotten.

- On all 27 graphs of the timing with up to 128 points the search ended, in at most 1.81 ms.
- Up to 8 points every permutation was tried as a check. Above that the size of the group was worked out in another way.
  No group was wrong. All 137 certificates of the run hold.
- 43 certificates that are wrong on purpose are all refused. A search that is stopped names the cells that it did not
  settle.
- Equal counts are not the same as an orbit. On a ring of four, 1100 and 1010 both have two ones, and no turn takes one to the other.
  There are 6 orbits of rows and 5 counts.
- A table over 16 rows was made smaller exactly, to 9 and then 2 rows. Where that is not allowed, two rows
  and their different chances are given. A Markov chain with four states went to two in the same way.

**It is not the fastest way.** The plain search of the full run was weak on graphs where every point has three
neighbours by chance: it was stopped at 64 and 128 points. That was its own fault. A
better plain search, added later, ends on all 27 graphs with the same orbits. All times are in ms, from one clock:

| graph | points | package | plain search of the run | better plain search |
|---|---|---|---|---|
| three neighbours | 32 | 0.24 | 50.34 | 0.12 |
| | 64 | 0.51 | stopped | 0.46 |
| | 128 | 1.42 | stopped | 2.06 |
| two rings | 128 | 0.63 | 113.25 | 2.46 |
| one ring | 128 | 0.58 | 5.71 | 2.99 |
| no edges | 64 | 1.73 | 1.36 | 1.92 |
| random | 64 | 0.54 | 0.36 | 0.89 |

What is left is a factor of 4 to 5 on long rings. An established library for this was not tried.

## 2. Not fitting the same thing twice

Median time in ms on four bits, from the counts to the written answer, over 20 seeds:

| way | programs made | exact fits | 64 rows | 256 rows |
|---|---|---|---|---|
| each program | 4,096 | 4,096 | 125.68 | 709.70 |
| each truth table | 4,096 | 520 | 15.52 | 83.40 |
| each pair of groups | 4,096 | 260 | 8.46 | 44.16 |
| gates up to flips first | 512 | 260 | 8.23 | 43.72 |

- **The gain is from not fitting twice.** The last two ways both fit 260 times, and the third only keeps a list.
- **`search_speed` failed because the effect is smaller than the noise.** The last way saves the
  writing of 3,584 programs. In the three demo cases of the full run that took 0.12 to 0.14 ms, of about 5 ms in all.
  The interval of the test is much wider than that. So the finding is "too small to show", not "no gain".
- **Most of the time is spent on exact fractions.** This was a later trial, with new seeds. All 4,096 programs were scored in floats, and
  only near ties with fractions. The best keys, scores and predictions were the same in all 40 cases:

| way | 64 rows | 256 rows |
|---|---|---|
| gates up to flips first, exact | 7.75 | 50.14 |
| all 4,096 in floats | 0.23 | 0.38 |
| 260 in floats, from 4,096 made | 0.20 | 0.36 |
| 260 in floats, from 512 made | 0.07 | 0.24 |

So 126 against 8 ms is no measure of what symmetry buys. It shows what a fit costs here. When fits
are that cheap, making fewer programs is what counts, but then all of it takes under half a millisecond.

- **The solver is not used for any of this.** The smaller search rests on one fact about free gates: a gate may be
  flipped if the gate above it is changed to match. That was written by hand and checked.
- **On 8 inputs the same fact counts for more.** For all programs of one wiring it cuts 4,326,400 candidates to 540,800,
  from about 207 to 26 ms on `aligned`. Leaving out unused halves gives 335,924 and 18 ms.
- **On wider programs plain counting wins.** Changing one gate at a time on 32 inputs and 65,536 rows of `shuffled` took
  50.10 ms with no memory, 20.32 ms with a memory for flips and unused parts, and 14.64 ms if one pass over the rows gives the scores of all 16 gates of
  a node. The last uses no symmetry. This is from 3 seeds.
- **Averages need the number of programs.** With a weight for each program, one program for each group gives the exact
  average only if it carries the weight of all that it stands for.
- **15 ways to group four inputs.** Choosing one on validation rows was better than keeping all
  distinctions on two of three tasks with 1,024 rows, by 0.0033 [0.0019, 0.0047] and 0.0041 [0.0030, 0.0053] bits. In both a
  grouping was right by construction. On the third it was not: -0.0030 [-0.0073, 0.0000]. With 64 rows no interval is clear of zero. A coarser
  grouping is contained in a finer one, but that is no reason to drop either.

## 3. Choosing from samples

Eight models are fitted: a constant, the best single input, the number of inputs that are on (`count`), such numbers for groups,
a table of all rows, a gate program on a fixed tree, a gate program on the proposed tree, and a decision
tree. The one with the lowest loss on 2,048 validation rows is selected, and it is scored on 8,192 other rows.

The proposal looks at two inputs that are both on, and at how often the answer is then yes. Inputs that have the same row
of such numbers may be able to change places, so the closest are put together, level by level.

Tasks with a tree. Median test loss over 20 seeds. `True` is told the true tree and cannot be selected. "Found"
is in how many seeds the whole tree was proposed, from the rows and from exact numbers as from endless rows. 0.0000 is a loss that rounds to that.
On `noisy` no model can do better than about 0.47, as 10% of the answers are flipped.

| task | inputs / rows | constant | `count` | fixed | proposed | decision tree | true | **selected** | what was selected | found: rows, exact | fixed minus selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `shuffled` | 16 / 4,096 | 0.9318 | 0.6636 | 0.8112 | 0.0004 | 0.1402 | 0.0004 | 0.0004 | proposed 20 | 20, 20 | 0.8054 [0.7924, 0.8174] |
|  | 16 / 65,536 | 0.9315 | 0.6596 | 0.8077 | 0.0000 | 0.0115 | 0.0000 | 0.0000 | proposed 20 | 20, 20 | 0.8007 [0.7889, 0.8109] |
|  | 32 / 4,096 | 0.5344 | 0.4058 | 0.5040 | 0.3742 | 0.4876 | 0.0004 | 0.3742 | proposed 12, count 8 | 5, 20 | 0.2296 [0.1606, 0.3048] |
|  | 32 / 65,536 | 0.5343 | 0.4015 | 0.4910 | 0.0000 | 0.2223 | 0.0000 | 0.0000 | proposed 20 | 20, 20 | 0.4920 [0.4883, 0.4956] |
| `noisy` | 16 / 4,096 | 0.9561 | 0.8047 | 0.8874 | 0.4721 | 0.6630 | 0.4713 | 0.4721 | proposed 20 | 19, 20 | 0.4065 [0.3916, 0.4180] |
|  | 16 / 65,536 | 0.9560 | 0.8017 | 0.8800 | 0.4714 | 0.5570 | 0.4714 | 0.4714 | proposed 20 | 20, 20 | 0.4066 [0.3994, 0.4129] |
|  | 32 / 4,096 | 0.7179 | 0.6628 | 0.7112 | 0.7003 | 0.7133 | 0.4729 | 0.6628 | count 20 | 0, 20 | 0.0468 [0.0439, 0.0495] |
|  | 32 / 65,536 | 0.7177 | 0.6613 | 0.7022 | 0.4725 | 0.6503 | 0.4725 | 0.4725 | proposed 20 | 20, 20 | 0.2301 [0.2268, 0.2333] |
| `biased` | 16 / 4,096 | 0.9498 | 0.6729 | 0.7408 | 0.3592 | 0.1000 | 0.0004 | 0.0987 | tree 17, proposed 3 | 3, 4 | 0.6602 [0.6304, 0.6898] |
|  | 16 / 65,536 | 0.9489 | 0.6701 | 0.7381 | 0.3542 | 0.0072 | 0.0000 | 0.0069 | tree 16, proposed 4 | 4, 4 | 0.7246 [0.6981, 0.7498] |
|  | 32 / 4,096 | 0.5615 | 0.4310 | 0.5110 | 0.4402 | 0.3920 | 0.0004 | 0.3920 | tree 14, proposed 4, count 2 | 0, 0 | 0.1314 [0.1124, 0.1508] |
|  | 32 / 65,536 | 0.5618 | 0.4293 | 0.5008 | 0.4063 | 0.1389 | 0.0000 | 0.1389 | tree 20 | 0, 0 | 0.3699 [0.3358, 0.4024] |
| `xor_first` | 16 / 4,096 | 0.7045 | 0.6825 | 0.6469 | 0.4391 | 0.6049 | 0.0004 | 0.4391 | proposed 19, grouped 1 | 0, 0 | 0.2004 [0.1737, 0.2274] |
|  | 16 / 65,536 | 0.7044 | 0.6808 | 0.6696 | 0.4128 | 0.3247 | 0.0000 | 0.0746 | grouped 20 | 0, 0 | 0.5855 [0.5737, 0.5955] |
|  | 32 / 4,096 | 0.9301 | 0.9245 | 0.9057 | 0.8227 | 0.9070 | 0.0004 | 0.8227 | proposed 20 | 0, 0 | 0.0956 [0.0795, 0.1177] |
|  | 32 / 65,536 | 0.9299 | 0.9211 | 0.9107 | 0.8012 | 0.8703 | 0.0000 | 0.8012 | proposed 20 | 0, 0 | 0.1107 [0.0950, 0.1278] |
| `mixed` | 16 / 4,096 | 0.6247 | 0.6208 | 0.3430 | 0.2032 | 0.0312 | 0.0065 | 0.0312 | tree 20 | 0, 0 | 0.3226 [0.2094, 0.4389] |
|  | 16 / 65,536 | 0.6246 | 0.6191 | 0.3356 | 0.1986 | 0.0027 | 0.0000 | 0.0027 | tree 19, proposed 1 | 0, 0 | 0.3524 [0.2329, 0.4738] |
|  | 32 / 4,096 | 0.4967 | 0.4973 | 0.3095 | 0.2566 | 0.1078 | 0.0472 | 0.1012 | tree 17, proposed 2, constant 1 | 0, 0 | 0.2594 [0.1582, 0.3641] |
|  | 32 / 65,536 | 0.4967 | 0.4958 | 0.3092 | 0.2364 | 0.0289 | 0.0157 | 0.0289 | tree 19, fixed 1 | 0, 0 | 0.3309 [0.2131, 0.4530] |
| `masked` | 16 / 4,096 | 0.9886 | 0.9791 | 0.8856 | 0.8832 | 0.9902 | 0.6085 | 0.8832 | fixed 13, proposed 7 | 0, 0 | 0.0117 [-0.0001, 0.0281] |
|  | 16 / 65,536 | 0.9879 | 0.9760 | 0.8836 | 0.8847 | 0.7489 | 0.6069 | 0.5845 | table 20 | 0, 0 | 0.3001 [0.2971, 0.3030] |
|  | 32 / 4,096 | 0.6995 | 0.7020 | 0.7042 | 0.6991 | 0.7028 | 0.5551 | 0.6990 | proposed 8, constant 4, fixed 4, single 2, tree 2 | 0, 0 | 0.0089 [0.0037, 0.0149] |
|  | 32 / 65,536 | 0.6994 | 0.6991 | 0.6688 | 0.6791 | 0.6993 | 0.5640 | 0.6681 | fixed 13, proposed 7 | 0, 0 | 0.0026 [0.0001, 0.0061] |
| `chain` | 16 / 4,096 | 0.9191 | 0.8254 | 0.3737 | 0.3778 | 0.0035 | 0.0643 | 0.0035 | tree 20 | 0, 0 | 0.3357 [0.2977, 0.3669] |
|  | 16 / 65,536 | 0.9190 | 0.8231 | 0.3683 | 0.3787 | 0.0004 | 0.0131 | 0.0004 | tree 20 | 0, 0 | 0.3372 [0.2995, 0.3681] |
|  | 32 / 4,096 | 0.9186 | 0.8781 | 0.3448 | 0.3766 | 0.0042 | 0.0629 | 0.0042 | tree 20 | 0, 0 | 0.2863 [0.2481, 0.3255] |
|  | 32 / 65,536 | 0.9185 | 0.8742 | 0.3445 | 0.3778 | 0.0003 | 0.0213 | 0.0003 | tree 20 | 0, 0 | 0.2901 [0.2514, 0.3294] |

- **`shuffled` and `noisy` were made for the proposal.** Inputs are fair coins, and each layer has one symmetric gate. A win there says
  that it finds what was planted.
- **Beating the fixed tree is a weak test.** That tree is wrong by construction. On `chain`, `mixed` and most of `biased`
  the decision tree was selected, so the gain there is not from the proposal.
- `masked` with 32 inputs and 65,536 rows just clears zero, but the selected model is better in 4 seeds and worse in 3. That is no gain.

Tasks with no tree to find, with 65,536 rows:

| task | inputs | constant | `count` | fixed | proposed | decision tree | **selected** | what was selected |
|---|---|---|---|---|---|---|---|---|
| `threshold` | 16 | 0.9733 | 0.0002 | 0.7817 | 0.7826 | 0.5207 | 0.0002 | count 20 |
|  | 32 | 0.9857 | 0.0003 | 0.8616 | 0.8616 | 0.8721 | 0.0003 | count 20 |
| `parity` | 16 | 1.0000 | 0.0002 | 1.0001 | 1.0000 | 1.0002 | 0.0002 | count 17, fixed 3 |
|  | 32 | 1.0000 | 0.0003 | 1.0003 | 1.0004 | 1.0004 | 0.0003 | count 20 |
| `single` | 16 | 1.0000 | 0.9543 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | single 20 |
|  | 32 | 1.0000 | 0.9755 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | single 20 |
| `random` | 16 | 1.0000 | 1.0002 | 1.0001 | 1.0002 | 1.0003 | 1.0002 | proposed 8, fixed 6, grouped 4, constant 1, count 1 |
|  | 32 | 1.0000 | 1.0003 | 1.0005 | 1.0003 | 1.0002 | 1.0004 | fixed 10, proposed 10 |

On `threshold` and `parity` the number of inputs that are on is all that matters, and `count` is given that. It does not know the
rule: a number that was not seen in training gets 1/2. On `parity` all pairs of inputs look alike and the proposal has nothing to go on.
On `random` nothing should be learned, and the loss stays within the limit.

### Is it symmetry that helps?

A later trial asked this, with 20 new seeds. What was expected was written before those seeds were run, and all four expectations came true.
But the trial was designed when earlier results were known, so it explains the full run and is no second test of the idea. It
compares four ways to propose a tree. All assume a balanced tree and all are followed by the same search for gates.

- `profiles` is the way of the full run.
- `up to a factor` also takes two inputs together if one row of numbers is a multiple of the other.
- `layer by layer` is `profiles`, but fits the gates of a layer before it pairs the next one.
- `no symmetry` takes two inputs together if one gate on them keeps nearly all that both say about the answer. It never asks if
  they can change places.

In how many of 20 seeds the whole tree was found:

| task | inputs / rows | `profiles` | `up to a factor` | `layer by layer` | `no symmetry` |
|---|---|---|---|---|---|
| `shuffled` | 16 / 4,096 | 20 | 20 | 20 | 20 |
|  | 16 / 65,536 | 20 | 20 | 20 | 20 |
|  | 32 / 4,096 | 4 | 14 | 5 | 8 |
|  | 32 / 65,536 | 20 | 20 | 20 | 20 |
| `negated` | 16 / 4,096 | 0 | 20 | 0 | 20 |
|  | 16 / 65,536 | 0 | 20 | 0 | 20 |
|  | 32 / 4,096 | 0 | 14 | 0 | 8 |
|  | 32 / 65,536 | 0 | 20 | 0 | 20 |
| `noisy` | 16 / 4,096 | 19 | 19 | 19 | 20 |
|  | 16 / 65,536 | 20 | 20 | 20 | 20 |
|  | 32 / 4,096 | 0 | 0 | 0 | 0 |
|  | 32 / 65,536 | 20 | 20 | 20 | 20 |
| `biased` | 16 / 4,096 | 3 | 19 | 5 | 20 |
|  | 16 / 65,536 | 5 | 20 | 6 | 20 |
|  | 32 / 4,096 | 0 | 0 | 0 | 2 |
|  | 32 / 65,536 | 0 | 20 | 0 | 20 |
| `xor_first` | 16 / 4,096 | 0 | 0 | 20 | 20 |
|  | 16 / 65,536 | 0 | 0 | 20 | 20 |
|  | 32 / 4,096 | 0 | 0 | 7 | 5 |
|  | 32 / 65,536 | 0 | 0 | 20 | 20 |
| `mixed` | 16 / 4,096 | 0 | 2 | 0 | 2 |
|  | 16 / 65,536 | 0 | 1 | 0 | 3 |
|  | 32 / 4,096 | 0 | 0 | 0 | 0 |
|  | 32 / 65,536 | 0 | 0 | 0 | 0 |

`negated` is `shuffled` with each input turned around or not, by a coin. It has the same tree.

- **On `shuffled` symmetry is not needed.** `no symmetry` minus `profiles` is 0.0000 [0.0000, 0.0000] bits with 32 inputs and 65,536 rows.
- **On `biased` and `xor_first` the rival is far better.** `profiles` minus `no symmetry` is 0.3490 [0.3080, 0.3876] and
  0.7859 [0.7682, 0.8002] bits at the same size.
- **The proposal depends on which value is called "on".** On `negated` it is worse than `up to a factor` by 0.4518 [0.4410, 0.4610] bits.
- **The best case for the idea** is `shuffled` with 32 inputs and only 4,096 rows. There `up to a factor` finds 14 trees and `no symmetry` 8. That
  was seen after the fact, on one size.
- No way finds the trees of `masked` and `chain`, and none finds more than 3 of `mixed`.

### Why each loss happened

| where | why | how this is known |
|---|---|---|
| `shuffled` and `noisy`, 32 inputs, 4,096 rows | too few rows | exact numbers give the tree in 20 of 20 |
| `biased` | two sides can change places in the truth table, but their inputs are not equally often on, so their numbers differ | exact numbers give at most 4 trees of 20 too. Allowing a factor finds 20 of 20 at 65,536 rows |
| `xor_first` | all layers are paired from the raw inputs. Two inputs only say something if they meet in an XOR. That gives the pairs, but then all pairs look alike | fitting each layer first finds 20 of 20 at 65,536 rows |
| `negated` | only rows with both inputs on are used | allowing a factor, also a negative one, finds 20 of 20 at 65,536 rows |
| `masked` | all exact numbers are equal, so the tree cannot be seen in pairs. The search for gates also gets stuck: even with the true tree it stays at 0.5551 to 0.6085 bits | by construction, and from the column `true` |
| `mixed` | its gates are not symmetric | exact numbers find none, and no way finds more than 3 of 20. It is not known what would work |
| `chain` | the tree is not balanced, which all ways assume | by construction |
| `search_speed` | the gain is about 0.12 to 0.14 ms and the noise is larger | times of the demo cases |

The two sides of a tree in `biased` show that an exact symmetry can go unseen. The other mistake happens too: if the answer is whether an odd number of
the first three of four bits is on, all pairs have the same numbers, but the fourth bit cannot change places with any other (`learners/witness`).

**The decision tree was held back in places.** It could have at most 12 levels. With 16 and 20 also allowed, in the later trial, its
median on `masked` with 16 inputs and 65,536 rows goes from 0.7450 to 0.4926, which is better than the selected model with 0.5847. On `shuffled` with 32
inputs and 65,536 rows it stays at 0.2214.

## What changed after the cases were fixed

- **No criterion, limit, case or seed changed, and no result of the full run was replaced.**
- `later.rs` was added, with 707 cases of its own. All were complete. To let it use the existing code, some functions were made
  visible to it. `summarize.py` got more tables.
- The program was therefore built again, and the full run was repeated with the final files. All 1,107 records are the
  same as before, apart from time and memory, and every verdict is the same. `search_speed` fails again: 0.092 [0.003, 0.163] ms with 64 rows
  and 0.169 [-0.492, 0.913] ms with 256. The first just clears zero this time, but both had to. The slowest graph took the package 2.30 ms.
- `verify` ran both again. All 1,107 and all 707 cases came out the same. For 897 of the first the answer was also worked out in another way,
  but for none of the later trial. There, the ways to search are only compared with each other.
- The later trial has better baselines for the search on four bits and for the graphs. They were found missing in a review of the full run.

## What is not known

- Anything about real data. All tasks here are made by a program, with independent inputs. In a check outside this repository, inputs that
  are correlated across the tree brought the proposal from 20 trees to 0, and so did a gate drawn for each node.
- Whether `no symmetry` or `up to a factor` holds up on tasks that were not known when they were written.
- How to propose a tree that is not balanced. All ways here assume a balanced one.
- Graphs with more than 128 points, or made to be hard. The time can grow very fast there.
- Small differences in time. The machine was in use during all runs.
- `models/flips` with 16 and 32 inputs and `models/diagrams` were not worked out in a second way, only run again.
- The bound that makes the float scores safe is an estimate for up to 256 rows, not a proof.
- The compiler of `compile_exactly` agrees on every row that was asked. All rows of 32 inputs at once are
  too large for it: 1,048,576 numbers, with a limit of 1,000,000. It said so and did not guess.
- The 20 seeds of a cell are separate evidence. The tasks and sizes are not, as they share random numbers.

## Recommendations

| part | recommendation | why |
|---|---|---|
| group operations | **promote** | small, exact, no mistake found |
| solver | **promote**, as an exact check for small graphs | right in every check, and honest when stopped. Make no claim about speed, and add no more machinery until something needs it |
| quotient adapters | **promote** the maps in the package. Leave the adapters to `iprob` in the example | exact, and a wrong use gives two rows as proof. No user but this example yet |
| model reduction | **promote the rule, not a tool**: fit each pair of groups once, and score in floats before fractions | the saving is real when a fit is costly or all programs are tried. A list is enough. No gain from the solver |
| statistical selection by `profiles` | **stop** in this form | it passed its criterion, but only where it was planted. A simple rival is as good there and better elsewhere |
| finding a tree from rows | **experiment further** | `no symmetry` against `up to a factor`, with criteria first, on tasks made by someone else, with correlated inputs and trees that are not balanced |

## Run it again

From the root of the repository. No command writes over an existing run.

```sh
cargo build --release -p iprob --example symmetry --example compile_exactly
cargo test --release -p iprob-symmetry
cargo test --release -p iprob --example symmetry
cargo run --release -p iprob --example symmetry -- demo
cargo run --release -p iprob --example symmetry -- check
cargo run --release -p iprob --example symmetry -- run /tmp/iprob-symmetry-run
cargo run --release -p iprob --example symmetry -- verify /tmp/iprob-symmetry-run
cargo run --release -p iprob --example symmetry -- later /tmp/iprob-symmetry-later
cargo run --release -p iprob --example symmetry -- one learners/shuffled/32/65536/400   # any single case
```

`run` took 398 seconds, `later` 421. A case may use one thread, 60 seconds and 512 MiB. The most that one needed was
33.0 MB and 9.8 seconds.

The tables come from the files in [`evidence`](evidence):

```sh
cd crates/iprob/examples/symmetry
python3 summarize.py evidence/run     # the full run, and all numbers here unless another is named
python3 summarize.py evidence/again   # the same cases again, with the final files
python3 summarize.py evidence/later   # the later trial
```

They hold what the tables need of each record. `summary.json` has the hash of the whole records. The single cases of the first section come back with
`one`. How everything was checked is in [REVIEW.md](REVIEW.md).
