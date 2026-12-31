# Are the answers right, and what can the times show? A separate check

`oracle.rs` works out by itself what is possible and how likely it is, and compares every way with that.
`bench.rs` makes the cases and measures. `summarize.py` makes the tables and applies the rules that are
fixed in `manifest.json`.

**State: the manifest was frozen, the full run was done, and another program has worked it out again.** Before the
freeze only pilots of size 8 were run, and all rules were fixed on them. What the run finds is in [REPORT.md](REPORT.md).
This page says how far it can be trusted. After the run the way `compiler, index` was removed. A repeat without it was begun
and stopped on purpose, see [below](#the-repeat-that-was-stopped). "The run" here is always the frozen, complete one, which is in `evidence/run`.

## How to repeat it

From the root of the repository:

```sh
cargo build --release -p iprob --example compile_exactly
cargo test --release -p iprob --example relations
cargo run --release -p iprob --example relations -- check
cargo run --release -p iprob --example relations -- pilot DIR     # size 8 only, about half a minute
cargo run --release -p iprob --example relations -- run DIR       # the full run, some hours
cargo run --release -p iprob --example relations -- verify DIR
python3 crates/iprob/examples/relations/summarize.py DIR
```

One case again, with what is given, the answer and the counts, or as a run measures it:

```sh
cargo run --release -p iprob --example relations -- one product/two/n8/s900 index
cargo run --release -p iprob --example relations -- measure product/two/n8/s900 index
cargo run --release -p iprob --example relations -- measure product/two/n8/s900 "index, counted"
cargo run --release -p iprob --example relations -- measure product/two/n8/s900 "compiler, checked"
```

`check` asks the program `compile_exactly` that was built next to it. To ask another build, such as one from
before a change to `finite.rs`, name its file in `RELATIONS_COMPILER`.

The same for a case of the full run. `one` prints both tables and the whole answer. `measure` with
`, counted` gives the counts and the sum of the answer, as in `records.jsonl`, and without it one round of times:

```sh
P=target/release/examples/relations
$P one product/one/n32/s11 rows
(ulimit -v 524288; timeout 60 $P measure product/quarter/n256/s11 "index, counted")
(ulimit -v 524288; timeout 60 $P measure product/quarter/n256/s11 index)
(ulimit -v 524288; timeout 60 $P measure parts/islands/n10000/s11 "onwards, levels, counted")
grep -F '"id":"product/quarter/n256/s11"' DIR/records.jsonl | grep -F '"way":"index"'
```

By hand `measure` has no limits, and only a `run` sets them. That is why they are written out here. Without them
the ways in fractions on `product/dense/n256` go on for some minutes.

The records in `evidence` are packed. `summarize.py` reads them as they are, and `verify` needs them unpacked:

```sh
git apply crates/iprob/examples/relations/evidence/removed.patch     # and build both examples again
cp -r crates/iprob/examples/relations/evidence/run DIR && gunzip DIR/records.jsonl.gz
$P verify DIR                                                        # many minutes
```

`verify` wants the manifest of its own program, so the patch has to be there. It gives the 14 source files whose hashes are
in `evidence/run/machine.json`, and the way `compiler, index`. The library is not among them: `Arrow::then` has been made
faster since the run, so the way `arrow` gives the same answers and other times. The `revision` in that file is of a working copy, and is in no
other history. In the same way `evidence/later/probe.patch` gives the program of
the later trial. Each of the two goes onto the files as they are now, and not onto the other.

A long run can be done in pieces: with `RELATIONS_SECONDS=600` it stops after the case at which 600 seconds are
over, and the same command goes on from there. It never goes on with a run of another program, and never writes
to one that is finished.

## What is taken for granted

- The generator of the cases, the type for a fraction, and `Arrow` as what holds a table.
- Tables have rows that add to 1. Relations with empty rows are lists of successors and never `Arrow`s.
- What is right is worked out in whole numbers, by a loop over every place in between. It uses no list, no
  test for 0 and nothing of `support.rs`, `components.rs` or `compiler.rs`.

## What was compared

| check | compared | what it can find |
|---|---|---|
| all relations from 2 to 3 points with all from 3 to 2 | 4,096 pairs, empty rows too, forwards, backwards and as a graph | a place that is missed or made up |
| the same without empty rows, as chances | 1,323 pairs in every way | a path that is lost or counted once too often |
| pilot cases by label and fraction | 30 products of size 8, against `Arrow` and the program `compile_exactly` | an answer at the wrong label |
| one edge less | 12,288 edges: 5,712 changed what is possible, and 6,576 did not | an edge matters exactly if there is no other way |
| all graphs on 4 points | 64 graphs in every way, and 192 pairs of levels in both orders | groups that are wrong, or levels that are not in order |
| all directed graphs on 3 points | 64 graphs; 96 edges turned around, of which 90 changed what is reached | joined taken for reached: 102 pairs are joined and not reached |

These were wrong on purpose, or look like something else:

| change | what has to happen |
|---|---|
| one number becomes 0 and its chance goes elsewhere | every way gives the new chances, and what is possible changes |
| the places in between have the same labels in another order, or another name | every way refuses, and so do `composed`, `between`, `Arrow` and the program |
| the outputs have their labels in another order | by place nothing differs. By label it is found |
| an edge is turned around | what is reached changes. What is joined never does |
| two cases of one shape, with other zeros, ready at the same time and used in turns | each keeps its own answer |
| a plan of the compiler is used for tables with other zeros | the answer is that of the new tables |
| a chance of 10^-400, which is 0 as a float | it stays possible, and the fraction is exact |

## Impossible, and not known

The smallest case where every part is possible and the whole is not: three bits that must differ two by two.
Each pair has 4 of 8 settings, two pairs together have 2, and all three have none. With three values there
are 6. `Diagram::given` says "impossible" for the bits, and is right for the three values.

The search behind it stops after 100,000 steps, and is not public. Two cases go past that:

- Nine things and eight values are impossible. The error is about a limit, and does not say impossible.
- Six numbers from 0 to 7 that must all be 7. Only the last of 262,144 settings is possible. The answer is still right.

That the search did give up in the second case follows from the order of its loop, and was not observed. It would
have to say so itself for that.

A way that refuses gives no answer here. Refusals are counted apart, and a way that never answers does not pass.

## Were the checks checked?

Bugs were put in on purpose, one at a time:

| bug | found by |
|---|---|
| the last way to an output replaces the ones before | `check` |
| a chance is tested for 0 as a float | `check` |
| a 0 counts as possible | `check` |
| lists are kept by shape and used for other tables | `check` |
| one way does not compare the labels in between | `check` |
| whole numbers are divided by the total of another row | `check` |
| one way always refuses | `check` |
| the last edge of a graph is left out | `check` |
| fractions are not in lowest terms | the run, `verify` and `summarize.py`; `check` compares values and lets it pass |
| a way claims 0 multiplications | `verify` only |

A test changes the files of a finished pilot in 13 ways, such as a record that is missing, there twice, wrong or
without a time. `verify` finds each for the right reason, also if the sums in `hashes.txt` are made to fit. Another
test lets one way be stopped in the third round and one be wrong, and both get a record that says so.

## How it is measured

- Each number comes from a process of its own, with one thread, 60 s and 512 MiB of addresses.
- There are seven rounds. In each round every way gets one process, and each round starts with the next way.
- A total is getting ready and then 1 or 100 uses, from the same process.
- If 100 uses would take over 5 s they are not timed. The total then has 100 times one use in it, and a ~.
- A first use only warms up, unless it took over 1 s. Then it is the sample. So long cases have no warm-up.
- The separate check of a plan is timed for `compiler` only. It says nothing about steps that another way skips.
- `peak_kib` is what the process ever had, and that includes making the case. The part after that is shown next to it.

**What was simple is in it from the start.** The ways without lists, `dense`, `rows` and `whole`, are measured
like the others, and lists get no credit for what these do already.

## What the times cannot show

Two pilots with the same program were compared, each way with itself. Nothing changed, so every "faster" is wrong:

| uses | one seed called faster | all five seeds called faster |
|---|---|---|
| 1 | 26 of 680 | 0 of 136 |
| 100 | 46 of 680 | 0 of 136 |

Then the times of one side were made shorter by a known factor. This is how often that was seen in all five seeds:

| real ratio | 1 use | 100 uses |
|---|---|---|
| 0.9 | 4 of 136 | 10 of 136 |
| 0.8 | 48 of 136 | 77 of 136 |
| 0.7 | 95 of 136 | 112 of 136 |
| 0.5 | 131 of 136 | 134 of 136 |

So the rule is safe against a gain that is not there, and **it misses most gains of less than about 20%**. At size 8 a
use takes microseconds. Larger cases may vary less, but that was not measured. "Not shown" is therefore no
proof that two ways are equally fast. The page says for each such regime how small the ratio had to be to be seen,
and calls it blind if that is below 8/10.

The first version of the rule wanted the slowest round of one way to be faster than the fastest of the other. In the
first pilot the rounds of one way often differed by a factor of two, so that rule could not have seen what
it was made for. It was changed before anything larger than 8 was run, and the manifest has the new one.

Other limits:

- At size 8, `two`, `quarter` and `even` all have two outputs for each input. The pilot cannot tell them apart.
- Rows with other totals make the common denominators long, which is hard on whole numbers. `even` has equal totals for that reason.
- The cases are random or made on purpose. None is a model that somebody uses.
- The separate checker refuses products of more than 1,000,000 terms, so there is no time for checking at 128 and 256.
- `verify` works out every answer of a run again. Times and memory it can only find to be there.

## Before the freeze

Only size 8 with seeds from 900 on was run. All records that are left from before the freeze have only these, and no other
file from then names a case of the full run. Work that left no file cannot be excluded like this.
`bench.rs` refused them while the manifest said `"frozen": false`, and a test asked for each of them. The manifest is
built into the program, so a change to it needs a new build, and gives another program.

What was changed after the last pilot of the parts and before the freeze:

- `compiler, index` also has to be faster than `dense`. Otherwise the lists would get the credit for avoiding a new 0 in
  each comparison. The reason was right, but `dense` was not a good stand-in for the compiler with that one line changed. See below.
- More pairs are shown, among them `whole` against `dense` and `onwards, levels` against `smaller, levels`.

These were tried with real processes: one was stopped from outside and ran into the 60 s, and one was killed. Both were
written down as `timed_out` and `failed`, and the run went on. A pilot in two pieces was as complete as one in one piece.
The limit for memory was never reached.

## After the full run

- 1,110 records: 1,075 are ok and 35 ran into the 60 s. Those are all seven ways in fractions on `dense` at 256, for all
  five seeds. `verify` worked out the 1,075 answers again and they are the same. There were no faults and no refusals.
- The machine was not idle. The load was between 1.2 and 36.8, with other programs, builds and much swapping. The
  rounds in turns make this fair between ways, but the ranges are wide, above all for `even` at 256 and `one` at 256.
- **The rule against `dense` cannot tell all it was made for.** `compiler, index` is not faster than `dense` anywhere,
  so by the rules the lists go into the compiler for no regime. But `dense` also leaves out the plan, a second table, the
  layout, and the counters that the loop of the compiler moves at every place. The rule does not mention the counters. So to
  lose against `dense` does not show that the lists gain nothing over the compiler with a cheap test for 0. That compiler was
  measured later, see [the trial after the run](#the-trial-after-the-run).
- **What the page calls counted less is not where the time goes.** A cheaper comparison changes no count. The column was called
  "where the gain is", and that was wrong. The column "by the rule" was called "recommended". It only knows about lists, and
  says to leave the compiler alone on `dense`, where whole numbers are far faster.
- 100 uses were often not timed at 128 and 256. Those totals have a ~ and say nothing new beyond one use.
- By the rule of the brief alone, which is to be faster than the unchanged compiler for all seeds, the lists win in 14 of 18
  regimes, already with one use. Every one of these is lost to `dense` or not shown against it.

## The trial after the run

The question that was left is what the compiler gets from the cheap test alone. First an estimate was made by taking times
from each other. It said 95 to 97% of what the lists get, and it was wrong. So the loop itself was changed in a copy and timed. This was done
twice, with the changed loops written anew but for the check of the layout, and with other new seeds. Neither followed a frozen rule.

| on `one` and `two` | first trial | second trial, in `evidence/later` |
|---|---|---|
| the cheap test against the unchanged compiler, at 256 | 0.37 to 0.41 times | 0.36 to 0.42 times |
| then with lists, at 256 | 0.12 to 0.14 times of that | 0.07 to 0.08 times of that |
| then with rows and no lists, at 256 | 0.12 to 0.15 times of that | 0.06 to 0.09 times of that |

- Both say the same: the test alone is not enough, skipping matters much, and lists add nothing to skipping rows.
- They differ in how much is left after skipping. The first trial worked out a sum of each answer between two times, and the second one
  did not. That this is the reason is a guess.
- Single cases were later measured with the newer library, which has another `Arrow::then`. They are in `evidence/later/newer_library.txt`. `check` also passes with it.
- Every answer was compared with that of the unchanged loop. On `dense` at 256 that loop takes too long, and the two ways there were compared with each other.
- The second trial also has whole numbers in the loop. No other program has repeated that part.
- `dense` at 128 has one seed and three rounds. At 256 only whole numbers were tried.

Before it was removed, the path with lists was also tried on 120,000 random layouts against a direct sum, and on 16,106 runs of random
models against the plain loop. No answer was different. So it was removed because it did not pay, and not because it was wrong.

## The repeat that was stopped

After the clean-up the same command was started once more, with the cleaned program. The owner stopped it, as it added nothing new. It
did not fail. It had written 531 records, which are 59 whole cases in nine ways, and none was cut off.

| compared with the run | how many | different |
|---|---|---|
| answers, by their sum | 531 | 0 |
| counts of the work of one use | 531 records | 0 |

- **Reached:** `one`, `two` and `spread` at 32, 128 and 256, `quarter` at 32 and 128, and four of five seeds of `quarter` at 256.
- **Not reached:** seed 15 of `quarter` at 256, all of `dense` and `even`, and all graphs.
- **Its times are not used** in any table or verdict. The machine did other work, and one use took 1.22 times as long as in the run (median).
- `evidence/again.txt` has the answers. To compare them with the run:

```sh
python3 - <<'END'
import gzip, json
here = "crates/iprob/examples/relations/evidence/"
run = {}
for line in gzip.open(here + "run/records.jsonl.gz", "rt"):
    r = json.loads(line)
    run.setdefault(r["id"], set()).add(r["answer_sum"])
again = [line.split() for line in open(here + "again.txt") if line[0] != "#"]
print(len(again), "cases,", sum(int(n) for _, n, _ in again), "answers,", sum(run[case] != {s} for case, _, s in again), "different")
END
```

One comment in `compiler.rs` was corrected after that. The program is the same otherwise.

## Worked out again by another program

A second program in another language shares only the formats of the files. It makes the random numbers, the tables, the
products and the graphs itself. It is not part of these files. The sources were read before it was written: the order of
the random draws, and what each counter means, are taken from there. So it finds wrong work, but not a wrong idea of what
a counter should mean. The small relations and the laws were worked out from the brief. All it found is here:

| what | how much | different |
|---|---|---|
| tables and graphs that `one` prints | 40 of size 8, and 30 of the full run up to 256 and 10,000 | 0 |
| answers of products, by their sum | 865, from all 90 cases, `dense` at 256 too | 0 |
| answers of graphs, by their sum | 210, from all 30 cases | 0 |
| counters, by formulas from the places above 0 | 10,750 numbers | 0 |
| levels are in order | ten levels for each graph, and after every single edge for those of 100 points | 0 |
| cells of the page of `summarize.py`: medians, ranges, memory, work, verdicts, reasons | 1,442 comparisons, which is every table of the page | 0 |
| pairs of small relations: composed, backwards, one edge less | 4,096 pairs and 12,288 edges, with the numbers above | 0 |
| laws: doing nothing, order of brackets, side by side | 64, 65,536 and 65,536 cases | 0 |
| small relations as chances, with other weights, asked from `compile_exactly` | 1,323 | 0 |
| the same from the program before the change to `finite.rs` | 1,323 whole proofs, byte by byte | 0 |
| the demo | both answers and what is possible | 0 |
| how often a way is called faster than itself, from the two pilots | both tables above | 0 |
| whole cases run again in every way | 24 cases, 215 records with an answer | 2, see below |

In the 2 records only one thing differs: whether 100 uses were timed. That depends on whether one use took less than 50 ms at
that moment, so it is a time as well. The peak of memory differed by up to 736 KiB from run to run.

## The strongest counterexample

**Looking at 16 times fewer places saved no time.** In `product/quarter/n256/s11` a quarter of each table is above 0, and
all ways but `arrow` make the same 1,048,576 products and 983,040 sums.

| way | places looked at | one use |
|---|---|---|
| `dense` | 16,777,216 | 2.01 s |
| `index` | 1,048,576 | 2.00 s |
| `whole` | 16,777,216 | 0.17 s |

Looking is cheap, and adding fractions is not. In all five seeds `index` takes 0.99 to 1.00 times as long as `dense`, and
`whole`, which looks at everything, takes 0.09 times as long as `index`. Against the unchanged compiler the lists do win here,
with 0.79 times. But `dense` has the same gain, 0.78 times, and has no list. So this gain does not show that knowing what
is possible saves work.

Another one is `spread` at 32: 32 times fewer places, and 1.00 to 1.05 times the time.

For the answers it is the three bits above: every pair is possible, and all three are not. So what is possible for each
part must not be put together before all that shares a wire has been joined.

## What is still open

- **No changed compiler has passed a frozen test.** The trial after the run says which change is worth one.
- A `levels` way writes down only its last level. The nine before it were compared for small graphs by `check`. For the
  large ones only their work was, which fits levels that are right but does not prove them.
- What `compiler` scanned and visited is a formula in `compiler.rs` and not a count. It was compared with the loop in
  `finite.rs` and with the order of the tables in its plan, by reading. Its multiplications and additions are counted.
- But for the first place of a round, each way always ran right after the same other way, such as `dense` after `compiler`. On eight cases the rounds were done
  again in a random order. The main ratios stayed on the same side of 1, and those that changed side are ones that the run calls
  "not shown". So no effect of the order was seen, but eight cases with one seed each cannot exclude a small one.
- 100 times one use stands in for 100 uses in the rows with a ~. Where both were timed and one use took over 10 ms, they differ
  by 0.96 to 1.15 times, so this is good enough there. For uses under 0.1 ms it would be wrong by up to 5 times, and there it is never done.
- "As good as `graph`" says no in 8 rows, but in none of them was the graph faster. The rule wants all five seeds within
  11/10, and at these sizes that is less than the rounds vary.
- For `dense` at 256 there is no time for the ways in fractions. For seed 13, `index` and `dense` were run once without
  the limit. They took 243 s and 251 s, and gave the right answer with the right counts. So the limit stopped work and not an error.
- Times cannot be worked out again. In the repeated cases a single time was 0.33 to 2.37 times the old median, on a
  machine with other work. Only ratios of ways that ran side by side mean something.
- Only products of two tables were timed. Longer models, given values and what a real model looks like were not.
