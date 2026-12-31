# Is a smaller model the right one? A separate check

`verify.rs` (module `recheck`) reads a record as text and decides whether the smaller model, the parts and the answer
follow from the model as given and the question. It uses no other file of this experiment: not the search,
not the code that makes the smaller model, and not its signatures. The proofs about the smaller model go to the old
checker of `compile_exactly`, unchanged. `hostile.rs` tries to get wrong records past it.

**The checker that was used for the full run had a hole.** It accepted a record that says a wrong answer next to the right one: see
defect 6. Before the freeze five other holes were found and fixed, and with one of them, defect 5, a wrong answer passed too. All six are closed now, and no record that the
compiler wrote was wrong because of any of them. But an accepted wrong answer stops promotion, also after it is fixed.

After the full run a second program, which shares only the file formats with this one, went through all of it: every answer, map,
smaller table, part, plan, median and verdict. It found no wrong answer and no number that differs. What it does find fault with is one
claim about speed: see "The strongest counterexample".

The first part of this page is about the checker, and its times are single runs on a busy machine.

## How to repeat it

From the root of the repository:

```sh
T="cargo test --release -p iprob --example compile_representations"
R="cargo run --release -p iprob --example compile_representations --"
$T hostile -- --nocapture                                # everything under "What was tried"
$R check                                                 # the same with half as many random cases
LIE='a circle' $T one_wrong_record -- --ignored --nocapture    # print one wrong record, and what is said about it
$R record tree/mod8/n64/s900/mod8 FILE                   # make one record
$R replay FILE                                           # is it right about the program inside of it?
$R measure tree/mod8/n64/s900/mod8 "check FILE"          # is it right about this case?
```

For another program than the one of the run, `verify` works with the present files and names those that differ. One case of the full run. The manifest is frozen, so the seeds 601 to 605 can be used now:

```sh
$R verify DIR                                                                      # all certificates and one answer for each case
$R one tree/mod8/n64/s601/parity on                                                # one case, as JSON
$R record tree/mod8/n64/s601/parity FILE                                           # the same bytes as in DIR/proofs
$R measure tree/mod8/n64/s601/parity "check DIR/proofs/tree_mod8_n64_s601_parity.on.txt"
$R measure tree/mod8/n16/s601/parity "maps, whole x100"                            # 100 answers with new laws
$R measure tree/mod8/n16/s601/parity "whole x100"                                  # the direct way: the same `answer_sum`
$R one sum/shared/n4/s601/parity on                                                # refused: one draw is not two
$R one wide/coins/n64/s601/all on                                                  # refused: the answer has 2^64 rows
```

`DIR` is the directory of a run and has to be written in full. `replay` cannot know which model was meant. Whoever has the model has to use `recheck::about`, as
`measure CASE "check FILE"` does.

## What is taken for granted

- The JSON of the program says what is meant. Two tables are two draws, one wire is one draw, and every step
  of a `repeat` draws anew. In a sum, a draw that is used twice is one draw.
- The tree of an expression and the fact that something is a sum are given. Nobody here checks that a
  model is a good picture of anything.
- The fractions of the library are exact, and the old checker is right. The tests compare with a sum over all
  outcomes, and that uses the same fractions.

## What a record has to show

The reasons are at the top of `verify.rs`. In short:

1. **Tables.** Every row of every table adds to 1, and two rows whose inputs are in the same blocks have the same total in
   every block of outputs. What is asked for keeps all its labels. This is checked for tables that no answer needs too.
2. **Sums.** The class of `c + 1` depends on the class of `c` only, and the read is the same in a class. This takes one look at
   each count, and is as strong as a look at all pairs. No draw is used twice.
3. **Parts.** The checker makes the smaller model itself. The model in each proof must be equal to it, with the law of each part
   as a table in its place. Each part is used once, by a later one, so there is no circle.
4. **Proofs.** The old checker accepts each. A proof that is shared is checked once and never written out.

## What was tried

| test | tried | result |
|---|---|---|
| wrong records, each with the reason it has to be rejected for | 66 | all rejected, for that reason |
| right certificates about another model or question | 4 | all rejected |
| every single change to 5 good records | 15,672 | 704 accepted, and all of these are true; the rest rejected |
| random small models with random maps | 3,000 | 2,028 accepted, 1,440 of them in parts and 1,636 with real blocks, all true; 972 rejected, 797 of them with a wrong answer |
| all ways to put the counts of up to 5 coins into classes, for 3 questions | 831 | 38 accepted: just those that all pairs of counts allow |
| random sums | 3,000 | 2,370 accepted, all true |
| new laws in a structure that was kept | 1,000 | all answers true; the certificate is right for the new model and rejected for the old one |
| texts that are too deep, too long or too large | 4 | all `Unsupported` |
| random damage to the text | 20,000 | no crash, and what was accepted is true |
| the pilot cases, with `on` and with `auto` | 166 runs | 152 accepted; 14 refused by the compiler: 12 with a shared draw, 2 with an answer of 2^64 rows |

"True" means equal to a sum over all outcomes of the model as given, without any proof. The wrong
records have all that was asked for: other names or labels, missing mass, points counted once or twice, another question, a made up
split, a missing part, one draw taken for two, proofs in another order, a circle, old results after a change, a huge table, counts
that are cut off too early, a map that is not onto, two branches swapped, the table of another place, a row of zeros, a broken
table that is not needed, and an answer in another order.

**Can the tests see a hole?** Each of the 42 conditions of the checker was switched off, one at a time, and 8 more
changes were made to it by hand. The tests noticed 48 of these 50. The other two do no harm:

- "part k uses a part that is not directly inside of it". Such a part is also stopped by "is not inside of" or as
  "about another model".
- Parts may be cut out inside of a `repeat`. No part can be at a place there, so nothing is ever cut out.

This was done before defect 6 was fixed. The rule that came with that has three wrong records of its own. In the first round 8 conditions were not noticed. Seven got wrong records of their own since. The switches are not in this folder.

## Defects that were found

The first four were in the first version of `verify.rs`, and are fixed. The command prints the smallest record that shows it and
what is said now. The first version accepted all four.

| | defect | one case |
|---|---|---|
| 1 | **A table with no rows was accepted.** 64 wires with two labels, each with one block, claim 2^64 rows. The product went around to 0, and 0 rows were there. So a broken model passed. | `LIE='a table with more rows than there are numbers' $T one_wrong_record -- --ignored --nocapture` |
| 2 | A proof with two `question` fields. JSON keeps the last, and a reader may see the first. | `LIE='a proof with two questions' ...` |
| 3 | The same with two answers in the record. | `LIE='a record with two answers' ...` |
| 4 | `2/4` for `1/2`. This does no harm, but one model then has two texts. | `LIE='a fraction that is not in its shortest form' ...` |

**5. A proof without maps could be about another model.** For a proof of the old planner, `bench.rs` looked for the text
of the model anywhere in the proof, and the old checker then read the last `model` field. A proof
with two models passed, and said 69/128 where the truth is 7/16:

```sh
$R measure four/plain/n4/s0/in_ab "off, counted" | sed 1d > right
$R measure four/moved/n4/s0/in_ab "off, counted" | sed 1d > other
python3 - <<'END'
right, other = open("right").read(), open("other").read()
a = right.index('"model":'); b = right.index(',"plan":', a)
open("forged", "w").write("{" + right[a:b] + "," + other[1:])
END
$R measure four/plain/n4/s0/in_ab "check forged"        # was: accepted, 51 claims. Now it is rejected
```

**6. A record could say two answers.** This was found after the full run. The checker had a rule against fields that are there twice, but not
inside of the lines `question` and `answer`. If `answer` had two tables, it took the last, and a reader may take the first. The program of the full run
accepts such a record with 578 claims. These three are rejected now:

```sh
LIE='an answer with two tables of chances' $T one_wrong_record -- --ignored --nocapture
LIE='two tables of chances in the answer of the record alone' $T one_wrong_record -- --ignored --nocapture
LIE='a question with two lists of outputs' $T one_wrong_record -- --ignored --nocapture
```

All certificates that a run writes to its directory were checked once more with the new rule: see REPORT.md, "Changed after the freeze".

About defect 5: no proof that the planner writes looks like this, so no result was wrong because of it. `bench.rs` now calls `recheck::about`
for both kinds of certificates. It took the same time and memory for 2,048 leaves
(7.4 s against 7.2 s, 344 MiB both). For 4,096 leaves without maps it says `not checked` at 334 MiB, where the
old way ran into the limit of 512 MiB and the process died.

## What a check costs

It looks once at every number of the program and of each proof, and then does what the old checker does. It holds the
program, about 24 bytes for a number, and one proof. Seconds and memory of whole processes with a limit of 512 MiB, seed 900:

| case, with `on` | check | peak |
|---|---|---|
| `tree/mod8/n4096`: `parity`, `mod4`, `mod8` | 1.4 s, 2.8 s, 11.0 s | 250, 275, 387 MiB |
| `tree/planted/n4096/block` | 1.0 s | 250 MiB |
| `sum/coins/n4096`: `parity`, `seven` | 0.4 s, 1.5 s | 42, 70 MiB |

For `mod8` the check takes longer than all the rest together.

## The full run once more, by another program

It was written from the brief, in another language, and is not in this folder. It has its own whole numbers, its own random
numbers, and no part of the search or of either checker.

| looked at | how | result |
|---|---|---|
| 14,399 records | the plan worked out from the manifest, all sums of files | nothing missing, nothing extra, nothing changed |
| 13,488 answers with a sum, up to 4,096 leaves or draws | trees wire by wire, sums one draw after the other, with the 100 new laws made again from the seeds | all the same |
| the same trees and sums in a second way | 50 trees modulo 8: labels read off the tables, then a stream. 30 sums: the product formula for parity | all the same |
| tiny cases | 22 trees of 4 leaves and 20 sums of 4 or 16 draws, over all outcomes | all the same |
| 362 records with maps or classes (`on`, and `off` for sums) | the smaller tables made again from the model as given | all the same |
| the maps of 242 expressions | the coarsest maps worked out again | all the same |
| the same on tiny cases | all 4,140 partitions of 8 points: 20 chains, and both inputs of 105 gates | each is the coarsest |
| the classes of 75 sums | two classes that could be one would need equal reads after adding anything | none could be |
| 642 parts | each is used once, by the part right around it, and its answer is the law of that wire added up in blocks | all right |
| 884 plans, also the 15 written without a check | carried out as they are written | all give the answer |
| numbers read by the search | formulas from the shapes, such as `1408 (N - 1) + 18 N + 1056` for parity in `tree/mod8` | exact at all sizes |
| medians, ranges, crossovers, what was held, and all gates that rest on the run | from the raw records | 692 cells and 242 rows, and every verdict, all the same. The tables of stages and of what `auto` did were not worked out again |
| 14 cases in all their ways, 205 processes | rounds 0 and 1 run again with the program of the run | the same but for times, and in 20 of them the bytes in use, by a few. 23 certificates are the same byte for byte |

It can see faults: of 12 changes made to a copy, one at a time, it noticed all.

## The strongest counterexample

**The gain with 100 answers is mostly the price of long numbers in the direct way.** `maps, whole` is at least 20 % faster than
the strongest direct way in 11 regimes. That way, `whole`, keeps every number as a `BigInt`, which takes memory for each product. But a
law over 16 leaves fits into 128 bits, and in a tree of any size most gates are over fewer leaves than that. So `whole` was
changed in a copy, for trees only: numbers of 128 bits as long as they fit, and `BigInt` above. It learns nothing about the question. Times in ms for 100 answers, the median
of the seeds 900 to 904, five rounds each, three for 1,024 leaves:

| case | `whole` | `maps, whole` | `whole`, 128 bits | `maps, whole`, 128 bits | gain of the maps if both have 128 bits, by seed |
|---|---|---|---|---|---|
| `tree/mod8/n16` parity | 5.98 | 2.61 | 1.62 | 1.59 | 1.00 to 1.04 |
| `tree/mod8/n16` mod4 | 6.27 | 4.17 | 2.04 | 2.41 | 0.78 to 0.89 |
| `tree/planted/n16` | 7.21 | 3.30 | 1.87 | 1.97 | 0.95 to 1.20 |
| `tree/noisy/n16` | 28.1 | 8.02 | 6.60 | 6.81 | 0.96 to 0.99 |
| `tree/mod8/n64` parity | 26.9 | 11.3 | 8.27 | 6.47 | 1.22 to 1.29 |
| `tree/mod8/n64` mod4 | 28.2 | 17.9 | 9.42 | 10.2 | 0.91 to 0.93 |
| `tree/planted/n64` | 26.9 | 11.2 | 8.25 | 6.81 | 1.07 to 1.26 |
| `tree/noisy/n64` | 120 | 30.5 | 32.7 | 26.0 | 1.24 to 1.31 |
| `tree/even/n64` parity | 24.0 | 8.03 | 6.16 | 3.92 | 1.52 to 1.60 |
| `tree/mod8/n1024` parity | 572 | 305 | 287 | 205 | 1.24 to 1.52 |
| `tree/mod8/n1024` mod4 | 955 | 598 | 417 | 436 | 0.83 to 1.08 |

20 % less time is a gain of 1.25. The `maps, whole` of the run reaches that against the better direct way in none of these 11. With 128 bits on both
sides it does so on every seed in one, `tree/even/n64`, where all gates share three tables and the search looks at each once. So the maps
save products everywhere, but what that is worth depends on what a product costs. This was done after the freeze and with pilot seeds. It
is no part of the run and changes none of its verdicts, as the gates for speed were not passed anyway. The machine was busy, most of
all for the two rows with 1,024 leaves, with a load of 10 to 12.

The 128 bits are now a way of their own, `short`, and `explore DIR` measures it on new seeds, with a load of about 2 on 16 threads. There the maps of the run win
nowhere too. With 128 bits on both sides they win in four regimes and not in one, if only the total of the manifest counts, and nowhere from start to end. See
REPORT.md, "After the run".

Other limits of what the run shows:

- **`on` never wins.** With proof and check it is slower than the strongest direct way everywhere, also after 100 answers.
- **One entry moved by 1/1000003 undoes everything.** `chain/nearly` has 8, 32 and 64 blocks for as many states. That is right, as
  the answer has to be exact. It is no fault of using blocks: the span of what the steps say about the question has full rank too.
- **The coarsest blocks are not the smallest model.** In `chain/blocks/n64/s605/block` 4 blocks are found, and 3 numbers for each
  state are enough if they need not be blocks. And for a fixed number of steps fewer blocks can do.

## Limits

- **A tree as deep as it is long** has no certificate from 31 leaves on. JSON is read only 127 lists deep. This is refused before
  the work now, and was refused after it in the full run's program: `$R one tree/comb/n31/s921/parity on`. No shape of the run is like this.
- **Not read:** more than 64 MiB of text, 100 million numbers in tables, 127 lists in each other, 160,000 signs in one fraction or name, or
  a proof that would take more than about 360 MiB as JSON. All of this is `Unsupported`, which is not `Rejected`. The memory is
  a guess from the number of values, made before anything is held.
- **The old checker** does no table of more than a million products and no more than 20 million in all.
  `$R measure chain/blocks/n128/s900/state on` has a right-looking answer and no accepted proof: `not checked`.
- **Adding draws from left to right is dear to check**, as the fractions get long. 4,096 coins and `at least 7` took 461 s, against
  2.6 s in a balanced order. These two records were made by the tests and not by the compiler.
- **A draw that is used twice** in a sum is refused, though the answer exists. Nothing wrong is said about it.
- **What no check in this folder looks at:** the counts, estimates and `why` texts next to a record, that the blocks are the coarsest (only the tests
  do, on small tables), and the times.
- **100 answers have one certificate**, for the laws of the model as given. None of the 100 has these laws, so none has a proof of its own. They
  are compared with a direct way.
- **20 certificates of the run are not checked**, all without maps, at `tree/mod8/n4096`. The answers are right, and the plans of the 15 that were
  written down give them. The 5 of `auto` were not written down.
- **Close to the limit of memory:** `auto` at `tree/mod8/n4096`, `mod8`, takes 493 of 512 MiB. With a little more it would probably fail, and not refuse.
- **0 visits** is what the program counts itself, where it asks for a walk through all points. Code that does not ask is not counted. The attempts
  `silent` and `hungry` show that the limits on time and memory stop such code.
- **Automatic discovery** is judged by the widest wire only. That each map is right was looked at by the other program.
- **Learned search** has a verdict that is written in the manifest and not worked out from the run. `$R measure learn pilot` gives the same numbers again.
- **`program` in `machine.json`** of the full run is the sum of the text of the sum of the program, so `sha256sum` of the file gives another one. This is
  right in later runs. `revision` is that of the copy in which the run was made. What fixes the sources is the list `sources`.
- The random models are small: they have to be, to be summed over all outcomes. For large ones there is only the argument
  above and the old checker.
