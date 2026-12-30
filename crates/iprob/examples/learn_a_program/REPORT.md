# Can a small program be learned from examples?

**Yes, on one simple rule, if you already know which inputs meet where.** From 4,096 rows the
learner found the rule for 16 and for 32 inputs in all 20 seeds. With the wrong tree it failed
at every width.

## What was asked

Each row has yes/no inputs, which are fair coins, and one yes/no answer. The learner gets a tree
in which neighbouring inputs meet in pairs, then the pairs meet in pairs, up to one root. It must
find a gate for each meeting point, out of 16 possible ones, and the chance of yes for each value
of the root. There are two searches:

- `bottom_up` picks each gate once, from the inputs up.
- `replace` changes one gate at a time in a whole program, from 8 starts.

The *selected* learner is the one with the lower loss on 1,024 validation rows. All losses below
are log losses in bits per row, on 8,192 other rows. The comparisons are the overall rate of yes
("constant"), the best single input, a greedy decision tree of depth 2, 4 or 8, and the true
program with fitted rates ("teacher"). There are six tasks, four widths and 20 seeds: 480 runs,
of which none failed. The criteria were fixed before any test loss was computed, and did not change.
The code did change once after that, see [below](#what-changed-after-the-results-were-seen).

## Criteria

| criterion | width | found | result |
|---|---|---|---|
| execution: exact on small cases | 2 to 8 | agrees with dense tables and with the rule | pass |
| execution: `d - 1` gates visited, at most `2d` entries | 32, 128, 512, 1024 | `d - 1` of both | pass |
| aligned: 80% of the possible gain in 16 of 20 seeds | 16 | 20 of 20 | pass |
| | 32 | 20 of 20 | pass |
| aligned: lower loss than the tree, or half its size at a similar loss | 16 | loss: yes; size: yes, 19.6 times smaller | pass |
| | 32 | loss: yes; size: no, only 1.3 times smaller | pass |
| random labels: no reproducible gain | 4, 8, 16, 32 | a small loss at each width | pass |

Nothing was inconclusive. The possible gain, constant minus teacher, was at least 0.923 bits at
width 16 and 0.509 at width 32, and the limit is 0.1.

## Aligned: the rule fits the tree

The rule is OR, then AND, then OR, and so on. Test loss is the median over seeds. The last column
is the mean difference within a seed, with a 95% bootstrap interval over the seeds.

| width | constant | single input | tree | learned | teacher | tree minus learned |
|---|---|---|---|---|---|---|
| 4 | 0.9889 | 0.8836 | 0.0012 | 0.0004 | 0.0004 | 0.0009 [0.0009, 0.0009] |
| 8 | 0.7037 | 0.6757 | 0.0045 | 0.0004 | 0.0004 | 0.0042 [0.0041, 0.0042] |
| 16 | 0.9313 | 0.9171 | 0.2163 | 0.0004 | 0.0004 | 0.2173 [0.2140, 0.2206] |
| 32 | 0.5285 | 0.5256 | 0.4837 | 0.0004 | 0.0004 | 0.4864 [0.4791, 0.4942] |

In single seeds, tree minus learned goes from 0.2065 to 0.2336 at width 16 and from 0.4546 to
0.5286 at width 32. The learned program had the same test loss as the teacher in every seed.
`bottom_up` alone also passes the 80% criterion in all seeds, so this task does not need `replace`.

The rule says yes in 56%, 81%, 65% and 88% of all cases at widths 4, 8, 16 and 32. The median share
of wrong answers at width 16 is 34.7% for the constant, 7.0% for the tree and 0 for the learned
program. At width 32 it is 12.0%, 12.3% and 0.

The comparison favours the learner, because the decision tree is not told which inputs meet. As a
check made after seeing the results, deeper trees (12 and 16) were allowed too. The median loss of
the tree then fell from 0.216 to 0.142 at width 16, and did not change at width 32.

## The other tasks

These limit the claim. "Solved" counts the seeds that reach 80% of the possible gain.

| task | width | constant | tree | learned | teacher | solved | tree minus learned |
|---|---|---|---|---|---|---|---|
| noisy | 4 | 0.9931 | 0.4745 | 0.4714 | 0.4714 | 20 | 0.0026 [0.0020, 0.0031] |
| | 8 | 0.8185 | 0.5168 | 0.4706 | 0.4706 | 20 | 0.0458 [0.0426, 0.0491] |
| | 16 | 0.9572 | 0.6672 | 0.4735 | 0.4735 | 20 | 0.1964 [0.1920, 0.2007] |
| | 32 | 0.7118 | 0.7072 | 0.4753 | 0.4714 | 18 | 0.2294 [0.2206, 0.2369] |
| shuffled | 4 | 0.9889 | 0.0012 | 0.4324 | 0.0004 | 0 | -0.4291 [-0.4322, -0.4255] |
| | 8 | 0.7047 | 0.0045 | 0.4567 | 0.0004 | 0 | -0.4346 [-0.4622, -0.4056] |
| | 16 | 0.9309 | 0.2122 | 0.8009 | 0.0004 | 0 | -0.5850 [-0.5989, -0.5693] |
| | 32 | 0.5267 | 0.4886 | 0.5037 | 0.0003 | 0 | -0.0126 [-0.0181, -0.0072] |
| single input | 4 to 32 | 1.000 | 0.0004 | 0.0004 | 0.0004 | 20 each | 0.0000 |
| parity | 4 | 1.0001 | 0.0028 | 0.0004 | 0.0004 | 20 | 0.0025 [0.0025, 0.0025] |
| | 8 | 1.0002 | 0.0458 | 0.0004 | 0.0004 | 20 | 0.0454 [0.0453, 0.0455] |
| | 16 | 1.0001 | 1.0018 | 1.0026 | 0.0004 | 0 | -0.0003 [-0.0009, 0.0004] |
| | 32 | 1.0001 | 1.0030 | 1.0037 | 0.0004 | 0 | -0.0006 [-0.0021, 0.0007] |

- **Noisy** is the aligned rule with 10% of the answers flipped. Here `replace` helps: at width 32
  it solves 18 seeds and `bottom_up` 11. The selected learner gets between 74% and 100% of the
  possible gain there.
- **Shuffled** uses the same gates, but other inputs meet than the learner is told. The decision
  tree is better at every width.
- **Single input** is a simple control. The decision tree does as well and is smaller.
- **Parity** asks whether an odd number of inputs is on. All the solved seeds come from `replace`.
  At width 4 all 4,096 programs can be tried. On two seeds `replace` found the best one, and
  `bottom_up` stayed 0.80 and 1.00 bits above it. On the aligned rule both found the best.
- **Random labels** are coin tosses. The learned program is a little worse than the constant.
  Constant minus learned:

| width | mean difference |
|---|---|
| 4 | -0.0007 [-0.0009, -0.0004] |
| 8 | -0.0016 [-0.0020, -0.0011] |
| 16 | -0.0024 [-0.0031, -0.0016] |
| 32 | -0.0033 [-0.0043, -0.0024] |

### Parity with two gates at a time

This is a separate trial with 120 runs, none of which failed. Changing one gate often makes no
difference to parity, so it tries changing two together with the same number of evaluations. It
counts the seeds with a test loss below 0.01 bits.

| width | evaluations | one gate | two gates |
|---|---|---|---|
| 4 and 8 | 50,000 or 500,000 | 20 | 20 |
| 16 | 50,000 | 0 | 0 |
| 16 | 500,000 | 5 | 1 |

Two gates did not help. The 5 against 1 is too little to say that one gate is better.

## What it costs

Medians on the aligned task. Fitting happens once. Prediction is one row after the other.

| | width | tree | `bottom_up` | `replace` |
|---|---|---|---|---|
| fitting, ms | 16 | 0.63 | 0.10 | 2.19 |
| | 32 | 1.34 | 0.17 | 6.19 |
| prediction, ns per row | 16 | 27 | 67 | 67 |
| | 32 | 10 | 104 | 103 |
| size, bytes | 16 | 1786 | 91 | 91 |
| | 32 | 218 | 171 | 171 |

A program is slower to use than the tree, because it visits every gate. These times are rough. They
come from one computer with 12 runs at once, which slow each other down: the same runs one after the
other took about half as long. Of the 3,840 starts of `replace`, 6 were still getting better when
they reached the limit of ten passes, none of them on the aligned task.

Evaluation was also timed alone, with nothing else running, so do not compare it with the table. It
took 49, 199, 745 and 1456 ns per row at widths 32, 128, 512 and 1024, and 2.3 to 25.0 ns with 64
rows at once.

## Was the test kept apart?

- Every answer in the test rows was flipped, then replaced by coin tosses, and then the inputs were
  replaced too. In all 480 runs nothing outside the test scores changed: no gate, no stopping
  point, no depth, no choice.
- Other validation answers changed only which start, which tree depth and which of the two
  searches was chosen, and what follows from that.
- As a control, other training answers changed the gates in all 480 runs.
- A second run of everything gave the same records, apart from time and memory.
- The losses of the constant, the teacher and both searches were worked out again from the rows
  by a separate program, and so was the decision tree. They agree in all 480 runs.
- At widths 4 and 8 there are so few possible inputs that every test row also occurs in training.
  At width 16 about 6% do, and at width 32 none. So only 16 and 32 test new cases.

## What changed after the results were seen

A review of the first full run found two faults in the code. Both were put right, and everything was
run again, including the checks above. The numbers in this report are from the second run.

- **Ties in the decision tree.** Of two inputs that are equally good for a split, the first should
  win. Rounding sometimes made a later one win. This changed one run of 480: noisy, width 16, seed 5,
  where the test loss of the tree went from 0.6883 to 0.6894. The mean difference in that cell went
  from 0.1963 to 0.1964.
- **Time and memory of `replace`.** They included a count of the different outputs seen, which is
  only for the record. It is now made apart. The median time to fit at width 32 on the aligned task
  went from 13.34 to 6.19 ms, and the most memory of any run from 9,124 to 3,552 KiB.

No gate, no other loss and no result of a criterion changed. The records of `pairs` now also hold
memory, how often the answer is yes, and the budget that was used. Its losses did not change.

## What this does not show

- **It does not find structure.** The tree was fixed and given. When it was wrong, the learner
  failed.
- **It is one rule.** The aligned gates are the same in all seeds of a width. The seeds change the
  rows, so the intervals say nothing about other rules. Parity shows that another rule on the
  right tree can fail completely.
- **The widths and tasks are not separate evidence.** With the same seed they share input columns.
- **It is not about real data.** The inputs are independent fair coins, and the rule is a tree.
- The intervals are for each comparison on its own, not for all of them together.

## Run it again

From the root of the repository. `run` and `pairs` do not write over an existing file.

```bash
cargo test --release --example learn_a_program
cargo run --release --example learn_a_program -- check
cargo run --release --example learn_a_program -- execution > /tmp/execution.jsonl
cargo run --release --example learn_a_program -- run /tmp/records.jsonl
cargo run --release --example learn_a_program -- pairs /tmp/pairs.jsonl
python3 crates/iprob/examples/learn_a_program/summarize.py /tmp/records.jsonl /tmp/execution.jsonl /tmp/pairs.jsonl
```

The last command prints the criteria and all tables with medians and ranges. This takes under a
minute after compiling. The changed-answer checks and the second scoring program are not part of
the example.
