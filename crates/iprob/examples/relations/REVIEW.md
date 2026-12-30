# Are the answers right, and what can the times show? A separate check

`oracle.rs` works out by itself what is possible and how likely it is, and compares every way with that.
`bench.rs` makes the cases and measures. `summarize.py` makes the tables and applies the rules that are
fixed in `manifest.json`.

**State: the manifest is frozen.** Before that only pilots of size 8 were run, and all rules were fixed on them.
What the full run finds belongs into `REPORT.md`, and nothing on this page is a result about speed.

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

Only size 8 with seeds from 900 on was run. No larger case and no seed of the full run was made or timed by anybody.
`bench.rs` refused them while the manifest said `"frozen": false`, and a test asked for each of them. The manifest is
built into the program, so a change to it needs a new build, and gives another program.

What was changed after the last pilot of the parts and before the freeze:

- `compiler, index` also has to be faster than `dense`. Otherwise the lists would get the credit for avoiding a new 0 in
  each comparison, which one changed line does as well.
- More pairs are shown, among them `whole` against `dense` and `onwards, levels` against `smaller, levels`.

These were tried with real processes: one was stopped from outside and ran into the 60 s, and one was killed. Both were
written down as `timed_out` and `failed`, and the run went on. A pilot in two pieces was as complete as one in one piece.
The limit for memory was never reached.
