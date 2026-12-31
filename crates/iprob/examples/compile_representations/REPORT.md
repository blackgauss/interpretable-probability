# Can a program find out which distinctions a question needs?

**Yes, exactly and without the whole space. But it is not faster than a plain loop, and nothing should be promoted now.** The same model gets
other blocks for other questions, up to 4,096 leaves or draws. The strongest direct way got just as far, and answered one question 6 to 556 times
faster than the compiler with its proof.

**How to read the numbers.** All verdicts are from one full run of 344 cases with a frozen manifest. What was tried after it has its own part, "After the
run", and decides nothing. A time is the median of seven processes on each of five seeds, and then the median over the seeds. `~` marks one process that counted memory
too. The tables come from `evidence/` by `summarize.py`.

## One example, from start to end

Four states a, b, c, d, the start 1/2, 1/4, 1/8, 1/8, and the same step two times:

```text
      a    b    c    d
a   1/2  1/4  1/4    0
b     0  3/4    0  1/4
c   1/4    0  1/2  1/4
d     0  1/4    0  3/4
```

One table reads the state at the end and says three things: is it in {a, b}, is it in {a}, and which one is it.

| question | blocks that were found | answer |
|---|---|---|
| in {a, b}? | ab, cd | yes 9/16 |
| in {a}? | first a, bcd. The step tells c from b and d, so a, bd, c | yes 3/16 |
| which? | all four, nothing is saved | 3/16, 3/8, 21/128, 35/128 |

- **The blocks belong to the question.** With ab, cd the question about {a} is refused: a and b are in one block, and "no" has chance 0
  from a and 1 from b.
- **The blocks belong to the model.** Move a quarter of row b from b to d. The old blocks fail: a goes to {a, b} with 3/4 and b with 1/2. The new search
  keeps all four states, and yes is 59/128.
- **A smaller model with a good proof is not enough.** The record ties its blocks to the model as given, and a separate checker looks at every row.

`demo` prints all of this.

### Both plans

```text
              in {a, b}?                                   in {a}?

  start   4 numbers -> 2: 3/4 1/4             start   4 numbers -> 3: 1/2 3/8 1/8
    |                                           |
    |  state: ab | cd                           |  state: a | bd | c
    v                                           v
  step    4 x 4 -> 2 x 2: 3/4 1/4             step    4 x 4 -> 3 x 3: 1/2 1/4 1/4
    |                     1/4 3/4               |                       0   1   0
    |                                           |                     1/4 1/4 1/2
    |  two times, one after the other           |  two times, one after the other
    v                                           v
  read    the outputs that nobody asks        read    the outputs that nobody asks
    |     for have one block                    |     for have one block
    v                                           v
  no 7/16   yes 9/16                          no 13/16   yes 3/16

  12 products, largest table 4                24 products, largest table 9
  as given: 96 products, largest table 16     as given: 96 products, largest table 16
```

The products are what the planner expects. In a tree the plan has the same form at each gate:

```text
  a: 8 labels -> 2 blocks --+
                            +-- gate: 8 x 8 x 8 = 512 numbers -> 2 x 2 x 2 = 8 --> 2 blocks --> ..
  b: 8 labels -> 2 blocks --+
```

A large tree is cut into parts. Each part has a proof of its own, and its law is put into the part around it as a table.

## The strongest failure

**1. The checker let a wrong answer pass.** A record could say two answers, a wrong one and the right one after it. The checker read the last, and a
reader may see the first. The frozen program accepts such a record with 578 claims. This was found after the run by a separate check. It is fixed, and
three records like that are rejected in the tests now. The compiler never wrote one. Still, **a wrong answer that passes the checker stops
promotion, also after it is fixed**: the checker has had six holes so far, and there is no fresh frozen run of it since the last one. See [REVIEW.md](REVIEW.md).

**2. A plain loop is faster.** `whole` goes up the tree with whole numbers over one denominator and looks for nothing. For parity over 1,024 leaves with 8 labels:

| | time |
|---|---|
| `whole`, everything | **17.6 ms** |
| find the maps | 49.7 ms |
| plan | 22.6 ms |
| carry out | 15.1 ms |
| write the certificate | 131 ms |
| check it | 134 ms |

So to look for blocks takes longer than to answer. A gate with 512 numbers has to be read more than once to find them, and `whole` reads it once. To carry out the smaller model
takes nearly as long as all of `whole`, as both work with the same long fractions near the root.

## Decisions

| gate | in the run | decision |
|---|---|---|
| **Exact execution** | passed: 13,016 answers compared, 0 wrong. 1,051 of 1,071 certificates accepted, 20 not checked | **not promoted**, because of the hole in the checker |
| **Automatic discovery** | passed: 150 of 150 cases have the width of their question. `auto` declined 15 of 15 random trees with 16 or more leaves | works, for trees, chains and sums whose form is given |
| **Scale without enumeration** | passed: `tree/mod8` and `sum/coins` at 4,096, all certificates with maps accepted | works. Three direct ways for trees and three for sums got as far |
| **Incremental benefit** | not passed: faster than the old plan in 16 regimes, faster than the strongest direct way in none | **no** |
| **Learned search** | not passed: read more than plain splitting on all three shapes | **leave it out** |
| **Reusable package** | not decided: nothing in a run can show it, and there is no second client | **no** |

What these gates can and cannot see:

- **Of the 13,016 comparisons** 7,081 are of the compiler or its maps, from 1,516 pairs of case and way. 1,820 are later rounds of the way that
  is compared with. The rest are other direct ways.
- **The 20 certificates that were not checked** are for the model as given, without maps, at 4,096 leaves. The check would need more
  than its memory. A second program carried out the 15 plans that were written down, and got the answers. The 5 of `auto` were not written down.
- **"0 points visited" cannot fail.** Only code that asks is counted. The attempt `endless` goes through 62,500,000 points and has 0. What does stop such code is tested: tables over
  1,000,000 numbers, 500,000,000 numbers read, 60 s and 512 MiB. And the numbers read by the search fit an exact formula in N, see "Bounds".
- **The widths** are checked at the widest wire only. A second program worked out all maps of 242 expressions again, and they were the same.

## Results by family

One answer, everything from the start. `on` has a proof and its check, `off` is the old plan with the same. `maps, whole` finds the maps and then uses `whole`, without a proof of the sums, as
the direct ways have none. The strongest way is chosen for each case after the run, in favour of the direct ways.

| family, question | N | blocks | `off` | `on` | `maps, whole` | strongest | `on` against it |
|---|---|---|---|---|---|---|---|
| `tree/mod8` parity | 1,024 | 2 of 8 | 1.91 s | 353 ms | 57.4 ms | `whole` 17.6 ms | 1/20 |
| `tree/mod8` mod4 | 1,024 | 4 of 8 | 1.92 s | 670 ms | 76.9 ms | `whole` 17.7 ms | 1/38 |
| `tree/mod8` mod8 | 1,024 | 8 of 8 | 1.85 s | 2.14 s | 39.8 ms | `whole` 18.4 ms | 1/116 |
| `tree/even` parity | 64 | 2 of 8 | 95.6 ms | 17.3 ms | 1.47 ms | `whole` 388 us | 1/45 |
| `tree/planted` block | 64 | 2 of 8 | 79.9 ms | 16.6 ms | 2.95 ms | `whole` 929 us | 1/18 |
| `tree/noisy` block | 64 | 2 of 8 | 245 ms | 63.4 ms | 20.6 ms | `whole` 5.25 ms | 1/12 |
| `tree/random` parity | 64 | 8 of 8 | 81.4 ms | 107 ms | 2.2 ms | `whole` 996 us | 1/107 |
| `chain/blocks` block | 32 | 4 of 32 | 74.9 ms | 4.09 ms | 1.67 ms | `whole` 648 us | 1/6.3 |
| `chain/support` block | 32 | 4 of 32 | 103 ms | 4.31 ms | 1.65 ms | `whole` 708 us | 1/6.1 |
| `chain/blocks` state | 32 | 32 of 32 | 74.5 ms | 77.2 ms | 970 us | `whole` 683 us | 1/113 |
| `chain/nearly` block | 32 | 32 of 32 | 208 ms | 204 ms | 2.09 ms | `whole` 773 us | 1/264 |
| `sum/coins` parity | 1,024 | 2 | refused | 111 ms | 7.6 ms | `wrapped` 725 us | 1/154 |
| `sum/coins` seven | 1,024 | 8 | refused | 376 ms | 9.84 ms | `capped` 1.55 ms | 1/243 |
| `sum/coins` count | 64 | 65 of 65 | 228 ms | 229 ms | 14 ms | `capped` 411 us | 1/556 |

**Those that lost,** also against the old plan:

- `tree/mod8` mod8 and `tree/random`: no labels can be put together. `on` takes 11 to 64 % longer than `off` from 16 leaves on. `auto` declines, and pays 5 to 6 %
  for looking. But if it is told of 100 answers it takes the maps of `tree/random/n16`, and that costs up to 32 %.
- `chain/nearly`: one entry moved by 1/1000003 and no two states are alike any more.
- `sum/coins` count from 256 draws on: refused, a table of 4,276,737 numbers is needed. `count` does 4,096 draws in ~5.08 s.
- `sum/shared`: refused, as one draw that is used twice is not two draws. The answer exists.
- `wide/coins` all: refused before anything is built, as the answer has 2^64 or 2^1024 rows. Asked for the first coin only it is fast.

**What the new rule buys beyond the old plan**, at 1,024 leaves for parity: tables of 8 numbers instead of 512, 38 numbers held at once instead of 648, 69 MiB instead of
176, and 5.2 to 5.5 times less time. For sums the old plan is refused from 256 draws on.

**The old compiler already avoids the whole space** in all trees: `off` does 4,096 leaves too. So the new rule is not what makes that possible.

### Which earlier ways scaled as well

| way | how far | one answer at 4,096 |
|---|---|---|
| `whole`, whole numbers up the tree | 4,096 leaves | ~79.1 ms, parity |
| `tree`, fractions up the tree | 4,096 leaves | ~1.69 s |
| `compose`, one `Arrow::then` for each gate | 4,096 leaves | ~3.28 s |
| `off`, the old plan | 4,096 leaves | ~2.72 s, its certificate not checked |
| `on` | 4,096 leaves | ~1.72 s, checked |
| `wrapped`, counts that go round | 4,096 draws | ~4.61 ms, parity |
| `capped`, counts that stop at a limit | 4,096 draws | ~9.32 ms, at least 7 |
| `count`, all counts | 4,096 draws | ~2.93 s, parity |
| `on` | 4,096 draws | ~468 ms parity, ~1.64 s at least 7 |

`wrapped` finds the same classes of counts by itself, from the read alone. So for sums the compiler finds nothing that a simple stream does not.

## Against N

Peak memory is of the whole process. "Held" is the most numbers in tables at one time while the plan is carried out.

| `tree/mod8` parity, N | all points | held by `on` | held by `off` | peak `on`, `off`, `whole` in MiB | total `on` | total `off` | total `whole` |
|---|---|---|---|---|---|---|---|
| 4 | 2^12 | 14 | 136 | 5.79, 6.16, 5.26 | ~1.41 ms | ~4.59 ms | ~73.4 us |
| 16 | 2^48 | 22 | 264 | 6.61, 8.15, 5.77 | 4.57 ms | 19.6 ms | 255 us |
| 64 | 2^192 | 30 | 392 | 9.77, 16.2, 8.13 | 18.3 ms | 92.4 ms | 1.07 ms |
| 256 | 2^768 | 38 | 520 | 22.7, 48.2, 17 | ~87.6 ms | ~461 ms | ~4.72 ms |
| 1,024 | 2^3072 | 38 | 648 | 69, 176, 52.8 | 353 ms | 1.91 s | 17.6 ms |
| 4,096 | 2^12288 | 38 | 776 | 237, 328, 196 | ~1.72 s | ~2.72 s, not checked | ~79.1 ms |

| `sum/coins` seven, N | all points | held by `on` | peak `on`, `wrapped` in MiB | total `on` | total `wrapped` |
|---|---|---|---|---|---|
| 16 | 2^16 | 80 | 6.38, 4.89 | ~4.5 ms | ~27 us |
| 64 | 2^64 | 176 | 9.38, 4.85 | 20 ms | 74.7 us |
| 256 | 2^256 | 401 | 20.9, 4.94 | ~97.4 ms | ~345 us |
| 1,024 | 2^1024 | 785 | 38.8, 5.27 | 376 ms | 1.55 ms |
| 4,096 | 2^4096 | 785 | 70.5, 7.06 | ~1.64 s | ~9.59 ms |

- **The compiler needs more memory than `whole`**, though its tables are smaller: it also holds the model, the maps and the record.
- **Closest to the limit:** `auto` at `tree/mod8/n4096`, mod8, takes 493 of 512 MiB. A little more would probably make it fail, and not refuse.
- **The longest:** `on` for mod8 at 4,096 leaves, 11 s, of which 7.41 s are the check.

`summarize.py` draws time, memory and held numbers against all points for each question.

## Bounds

From the code, for N leaves or draws, d labels and b blocks:

| family | search and rebuilding | largest table | checkers | measured numbers read by the search |
|---|---|---|---|---|
| tree | O(N d^3), each gate once | d^3 as given, b^3 on blocks | each gate as given once, each smaller one once: O(N (d^3 + b^3)) | parity in `tree/mod8`: `1408 (N - 1) + 18 N + 1056`, exact at all six sizes |
| sum | O(c N) comparisons for c classes, N - 1 gates | c^3 | N + 1 counts, N - 1 gates of c^3 | parity: `6 N + 2`. At least 7: `18 N - 124` from 16 draws on |
| chain, S states | up to S rounds of S^2 | S^2 as given, b^2 on blocks | S^2 for each table | no formula was tried |

**This is not linear time.** The fractions grow with N: up to 13,345 bits for 4,096 leaves. All laws at one height have O(b N B) bits for leaves of B bits, so the laws in a
record have O(b N B log N) bits at most, and products near the root cost more than in proportion. The certificate has 14.7 KiB for 4 leaves and 13.3 MiB for 4,096.

## Where it starts to pay

How many answers with new laws it takes until the search is paid back. `on` never gets there against the strongest direct way.

| question | `maps, whole` against the strongest way as it was in the run |
|---|---|
| `tree/even` n64 | from 8 answers on |
| `tree/mod8` parity, n16 to n1024 | 14 to 16 |
| `tree/planted`, n16 and n64 | 14 to 15 |
| `tree/noisy`, n16 and n64 | 17 |
| `tree/mod8` mod4, n16 to n1024 | 26 to 30 |
| `sum/coins` seven n1024; count n64 | 72; 702, more than was run |
| `tree/mod8` mod8, `tree/random`, `chain/blocks`, `sum/coins` parity | never, or not for long |

With 100 answers `maps, whole` was at least 20 % faster than the strongest direct way in 11 regimes, by up to 3.9 times. **This is no win of the rule:**

- It counts only what the manifest calls total. With making the laws it is 6 regimes, and from start to end 4.
- `whole` had room to be faster. See the next part.
- None of the 100 answers has a certificate. There is one, for the laws of the model as given.

## After the run

**Exploration, not part of the gates.** 115 cases, 5,870 processes, seeds 921 to 925, which were used nowhere before. 5,650 answers compared, 0 wrong.
Since then only `main.rs` (one line of a comment, and the command `expression`) and the page of `summarize.py` were changed.

**A better direct way.** `short` is `whole` with numbers of 128 bits for as long as they fit. Times for 100 answers:

| question | N | `whole` | `maps, whole` | `short` | `maps, short` | `maps, short` over `short`, by seed |
|---|---|---|---|---|---|---|
| `tree/mod8` parity | 16 | 5.63 ms | 2.53 ms | 1.75 ms | 1.58 ms | 1.10 to 1.12 |
| `tree/mod8` parity | 64 | 22.3 ms | 9.27 ms | 7.42 ms | 5.7 ms | **1.28 to 1.31** |
| `tree/mod8` parity | 1,024 | 427 ms | 179 ms | 226 ms | 121 ms | **1.80 to 1.92** |
| `tree/mod8` mod4 | 16 | 5.86 ms | 3.91 ms | 2.12 ms | 2.33 ms | 0.87 to 0.93 |
| `tree/mod8` mod4 | 64 | 23.9 ms | 15 ms | 8.75 ms | 8.77 ms | 0.97 to 1.02 |
| `tree/mod8` mod4 | 1,024 | 481 ms | 308 ms | 280 ms | 218 ms | 1.24 to 1.32 |
| `tree/even` parity | 64 | 22.1 ms | 7.49 ms | 5.43 ms | 3.84 ms | **1.40 to 1.43** |
| `tree/planted` | 16 | 5.51 ms | 2.51 ms | 1.75 ms | 1.57 ms | 1.09 to 1.14 |
| `tree/planted` | 64 | 23 ms | 9.41 ms | 7.57 ms | 5.87 ms | **1.28 to 1.33** |
| `tree/noisy` | 16 | 24.7 ms | 6.82 ms | 5.84 ms | 5.72 ms | 1.00 to 1.07 |
| `tree/noisy` | 64 | 106 ms | 27.1 ms | 29 ms | 22.7 ms | 1.25 to 1.29 |

20 % less time is 1.25 on every seed.

- **What the run measured, `maps, whole`, wins nowhere** against `short`. All 11 regimes are gone.
- **With 128 bits on both sides** the maps win in the four regimes in bold. If making the laws counts too, or everything from start to end, they win in none.
- **For one answer** `short` helps in the chains and in `tree/even`. For the other trees `whole` stays the best or as good. The maps win nowhere.
- **`chain/blocks`:** `ahead` stays the strongest for 100 answers. It has no form with 128 bits here, so what is left there is open.

**Trees as deep as they are long.** `tree/comb` adds one leaf at each gate. With 30 leaves all modes answer. From 31 on `on`, `off` and `auto` refuse, as the certificate would be too
deep to be read back. The maps and the direct ways do 64. So "4,096 leaves" is for balanced trees only. The full run had no other tree.

**Adding from the left** instead of in a balanced order, on the classes that were found:

| `sum/coins` | N | largest table, balanced and left | balanced | left | `wrapped` |
|---|---|---|---|---|---|
| seven | 64 | 512, 128 | 924 us | 838 us | 73.1 us |
| seven | 1,024 | 512, 128 | 9.08 ms | 11.5 ms | 1.37 ms |
| parity | 1,024 | 8, 8 | 7.01 ms | 7.98 ms | 656 us |
| count | 64 | 70,785, 8,320 | 13.3 ms | 22 ms | 400 us |
| count | 1,024 | both refused | - | - | 129 ms |

The smaller tables do not make it faster, and both lose to a stream.

## What was given and what was found

| given | found |
|---|---|
| the form of the expression: which gate reads which wire | the map of each wire, going back from the question |
| that a sum is a sum, and which draws are in it | the classes of counts that the read needs |
| the balanced order of adding | nothing about an order. This was not searched |
| that a step repeats | the coarsest blocks that the question and the step keep |
| the hidden orders, only to the direct way `residues` | the maps do not get them. The labels are shuffled for each wire |

"Coarsest" is for blocks that keep what was asked, for any number of steps. For a fixed number of steps fewer can do, and a model that is not made of blocks can be smaller
still: 3 numbers for each state instead of 4 blocks in `chain/blocks/n64/s605/block`.

**Learned order.** With training on 20 other chains it read 171,072, 44,544 and 140,896 numbers on ten chains each of three shapes. Splitting until nothing changes read
146,048, 37,056 and 66,656 for the same blocks. To check one guess reads about as much as the whole search. This verdict is written in the manifest, from the pilot. The full run did not
work it out again.

## Changed after the freeze

`manifest.json` was not changed, and no number or verdict of the run moved.

| file | what | can it change the run? |
|---|---|---|
| `verify.rs` | rejects a question or an answer with a field twice. `replay` reads plain proofs too | only a certificate that is wrong. All 589 that the run wrote down and that fit were checked again with this version and accepted. 15 are too large, as before |
| `hostile.rs` | three more wrong records, 66 now | no |
| `compile.rs` | a model that is nested too deep is refused before the work, and no longer after it | no, no model of the run is that deep |
| `bench.rs`, `fixtures.rs`, `explore.json`, `hierarchy.rs`, `main.rs` | the ways `short`, `maps, short` and `maps, left`, the shape `tree/comb` and the command `explore` | no, the plan of the run is the same |
| `bench.rs` | the sum of the program in `machine.json` is right now. In the run it is the sum of a sum. `verify` checks runs of other versions too, and names the files that differ | no |
| `summarize.py` | counts the comparisons by kind, says what the visits cannot show, has a table for three ways to take the time, and reads and writes the small evidence | words only |
| `structural.rs`, `work.rs` | comments | no |
| `main.rs` | the command `expression`, for a model and a question from another program. It was added after the run and the exploration, so the sum of `main.rs` in the evidence is another one | no, nothing that was measured uses it |

So the 48 minutes of the run were not repeated. `verify` also worked out one answer of 342 cases again, and all are the same.

`revision` in the evidence is that of a copy made for the experiment, and not one of this repository. What fixes the code are the sums under `sources`.

## What was deleted or not written

| what | instead |
|---|---|
| `replayed` in `main.rs` | `recheck::replay`, for both kinds of text |
| `proposed` in `main.rs`, and a mark for maps that somebody supplies | `refine::stable` from the blocks in question |
| an index for splitting | a plain scan. The index is in a test, which compares the times |
| learned order in the compiler | plain splitting. `learn.rs` is kept as the pilot and used by nothing |
| a planner, a kind of number or a probability operation of its own | those of `compile_exactly` and the library |

No new mathematical primitive was needed. Each file has a table with the callers of what is new, the nearest operation and what that lacks. `reuse` and `asking` have
the demo and the tests as callers only, and nothing measured uses them.

## What is not known

- **Is the checker right now?** It had six holes. The switches that tested each of its rules were not tried again after the last fix. The library's
  fractions and the old checker are taken for granted.
- **Trees that are not balanced**, between a comb and a balanced tree, over 30 leaves.
- **Other machines.** All times are from one, with a load of 5.5 in the median and 9.2 at most during the run, on 16 threads. The rates that `auto` uses are from it too.
- **Models from practice.** All were made for this. That a tree is a good picture of something was never asked.
- **Shared parts.** Only trees, chains and sums of separate draws were run. Nothing is promised for a graph.
- **Larger ones.** 4,096 is the largest that was shown. Memory would be the first limit.
- **A better direct way for chains** with 128 bits, and what the maps are worth against it.

## What should go into the library

**Nothing now.** Discovery and scale passed, but what makes them safe to use is the checker, and that is blocked. No speed asks for it, and there is one client.

| file | recommendation |
|---|---|
| `local.rs`, `refine.rs`, and `discover` and `rebuild` of `hierarchy.rs` | **the only candidates**, as discovery passed. Later, as `crates/iprob-representations/src/{local,refine,hierarchy}.rs`, and only after the three steps below. Until then they stay here |
| `verify.rs`, `record.rs` | blocked. They have to go with the files above or not at all |
| `compile.rs` | **do not extract.** Benefit did not pass. `auto` chooses between two ways that both lose to `whole`, by rates of one machine |
| `structural.rs` | **do not extract.** `wrapped` finds the same classes, and is 6 to 34 times faster than the maps with `whole` |
| `learn.rs` | **do not extract.** It lost to plain splitting |
| `whole`, `short`, `wrapped`, `ahead` in `fixtures.rs` | **do not extract as part of this.** They are the strongest ways here, but they were made to compare with and have no contract. If speed is what is needed, start there |
| `work.rs`, `bench.rs`, `fixtures.rs`, `hostile.rs`, `tests.rs`, `summarize.py` | parts of the experiment |
| `crates/iprob`, `crates/iprob-symmetry`, `Cargo.toml`, `compile_exactly` | no change. `iprob-compile` and `iprob-partitions` were not tested by this and are decisions of their own |

Before anything is promoted:

1. A fresh frozen run of the checker, with new seeds and wrong records by somebody who did not write it, and no hole found.
2. A second client that needs the maps for something else than to be compared here.
3. A use in which the maps win from start to end, or a client that needs the smaller model and not the time.

## How to repeat it

From the root of the repository. Each directory has to be new.

```sh
cargo build --release -p iprob --example compile_exactly
cargo test --release -p iprob --example compile_representations
cargo run --release -p iprob --example compile_representations -- demo
cargo run --release -p iprob --example compile_representations -- check
cargo run --release -p iprob --example compile_representations -- pilot /tmp/iprob-repr-pilot      # about 5 minutes
cargo run --release -p iprob --example compile_representations -- run /tmp/iprob-repr-run          # 48 minutes, 812 MB
cargo run --release -p iprob --example compile_representations -- explore /tmp/iprob-repr-explore  # 8 minutes
cargo run --release -p iprob --example compile_representations -- verify /tmp/iprob-repr-run
python3 crates/iprob/examples/compile_representations/summarize.py /tmp/iprob-repr-run
cargo test --workspace
```

All tables and plots from what is in this folder, without a run:

```sh
E=crates/iprob/examples/compile_representations
python3 $E/summarize.py $E/evidence/run /tmp/iprob-repr-plots
python3 $E/summarize.py $E/evidence/explore /tmp/iprob-repr-explore-plots
```

**One case.** A name is `shape/nSIZE/sSEED/QUESTION`. `cases confirm` and `cases pilot` print all of them.

| shape | questions | sizes in the run |
|---|---|---|
| `tree/mod8` | `parity`, `mod4`, `mod8` | 4, 16, 64, 256, 1024, 4096 |
| `tree/even` | `parity` | 4, 16, 64, 1024 |
| `tree/planted`, `tree/noisy` | `block` | 4, 16, 64, 1024 |
| `tree/random` | `parity` | 4, 16, 64, 256 |
| `chain/blocks` | `block`, `state` | 8, 16, 32, 64 |
| `chain/support`, `chain/nearly` | `block` | 8, 32, 64 |
| `sum/coins` | `parity`, `seven`, `count` | 4, 16, 64, 256, 1024, 4096 |
| `sum/shared` | `parity` | 4, 16 |
| `wide/coins` | `first`, `all` | 64, 1024, seed 601 only |
| `tree/comb` | `parity` | not in the run |

The seeds are 601 to 605 in the run, 900 and 901 in the pilot and 921 to 925 in the exploration. The four states are `four/plain/n4/s0/in_ab` and so on.

```sh
R="cargo run --release -p iprob --example compile_representations --"
$R one tree/mod8/n1024/s601/parity on                       # or off, or auto: answer, work, memory and time as JSON
$R measure tree/mod8/n1024/s601/parity "whole"              # one direct way
$R measure tree/mod8/n1024/s601/parity "maps, whole x100"   # 100 answers
$R measure tree/mod8/n64/s921/parity "short x100"           # the way with 128 bits
$R record tree/mod8/n64/s601/parity FILE                    # write the certificate
$R replay FILE                                              # check it
$R measure tree/mod8/n64/s601/parity "check FILE"           # check that it is about this case
$R one tree/random/n64/s601/parity auto                     # declines the maps
$R one sum/shared/n4/s601/parity on                         # refused
$R one tree/comb/n31/s921/parity on                         # refused, 30 leaves are not
$R measure tree/mod8/n1024/s900/parity endless              # has to be stopped, as have eager, silent and hungry
```

**The evidence.** `evidence/run` and `evidence/explore` have the manifest, the machine with the sums of all sources, and all records, 382 kB in all. The records are packed. Times have five digits, so a
last digit in a table can differ by one from the page of the full records. The sum of the full records is in `machine.json` under `packed_from`. The certificates are
too large to be here. `run` makes them again.
