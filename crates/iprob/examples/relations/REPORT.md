# Can possibility save work before we compute probabilities?

**Yes, but not by making lists of what is possible.** Knowing where the zeros are saves a lot if tables are
nearly empty. A plain loop that skips a whole row at a 0 gets that already. The lists were tried in the compiler, did
not earn their place, and are removed. On fuller tables the time is in adding fractions, and there whole numbers help
and zeros do not. Nothing new belongs in the public API.

**How to read the times.** All verdicts are from one complete run of 120 cases, and so are all times but those marked as tried after it. The run was made before the code
was cleaned up, so it still has the way with lists in the compiler, which is removed now. It also has the `Arrow::then` of that
day. The library has made that much faster since then: it leaves out zeros and adds up in whole numbers. So **every
comparison with `arrow` here is with the old one.**

## One example, from start to end

```text
  X -> H   h0   h1  h2         H -> Y   y0   y1
  x0      1/2  1/2   0         h0        1    0
  x1        0    0   1         h1        1    0
                               h2      1/3  2/3
```

- **What can follow?** x0 leads to y0 only. x1 leads to y0 and y1.
- **By which way?** x0 to y0 goes by h0 or by h1. That is one possible pair with two witnesses, and its chance is 1, not 2.
- **Why not x0 to y1?** x0 leads only to h0 and h1, and neither leads to y1. All places in between were looked at.
- **The exact chances** by `Arrow::then` are 1, 0 and 1/3, 2/3. They are above 0 exactly at the possible pairs.
- **What possibility forgets.** With 1/2, 1/2 as the last row the same pairs are possible, and x1 gets 1/2, 1/2.
- **What may not be merged.** Two inputs with the rows 1/3, 2/3 and 2/3, 1/3 can lead to the same outputs. `factor` refuses to
  make them one: for y0 it is 1/3 from i0 and 2/3 from i1.

`demo` prints all of this.

## The strongest counterexample

**Looking at 16 times fewer places saved no time.** In `product/quarter/n256/s11` a quarter of each table is above 0. All three
ways make the same 1,048,576 products and 983,040 sums. `whole` makes 32,768 more products to change the tables first.

| way | places looked at | one use |
|---|---|---|
| `dense`, a loop over everything | 16,777,216 | 2.01 s |
| `index`, only where lists lead | 1,048,576 | 2.00 s |
| `whole`, a loop over everything in whole numbers | 16,777,216 | 0.17 s |

For answers it is three bits that must differ two by two. Every pair is possible, and all three are not. So what is
possible for each part may not be put together before all that shares a wire has been joined.

## What was reused, and what was proposed

| need | reused | what it lacks | proposed | result |
|---|---|---|---|---|
| fitting spaces | `Arrow::source`, `target` | nothing | - | reused |
| exact chances | `Arrow::then`, `beside` | nothing. At the time of the run `then` multiplied zeros too, and now it does not | - | reused as the reference |
| places above 0 in a row | `Quantity::event` | it makes a table with a fraction for every pair | `positive(row)`, one line | private, only this example has it |
| what can follow after two steps | `Arrow::then`, then looking for 0 | it does all the arithmetic | `composed`, `reached` | private. Callers: the demo and the checks |
| by which place | nothing | - | `between` | private. Callers: the demo and the checks |
| going backwards | `Relation::into` | nothing | - | reused |
| lists of successors | `Relation::from` | it keeps both directions, 1.96 to 3.98 times the bytes of plain lists | plain lists | lists as good or better. Then neither was needed |
| groups at one threshold | `Partition::joining`, `Information::by`, `shows`, `arrow` | nothing | - | reused |
| groups at many thresholds | `Partition::joining` and `quotient::compose` | nothing. It is slower than a sweep | a public `join` | not proposed: one outside caller |
| nested levels | `Filtration::increasing`, `Information::tells` | nothing | - | reused |
| merging inputs | `factor`, `lump` | nothing | - | reused |
| impossible or not known | `Diagram::given` | it does not say that its search gave up | - | reused |
| products in the compiler | its loop, which skips zeros already | a cheap test for 0, and skipping rows | lists of the places above 0 | **removed** |

New public types: none. New public functions: none.

## Three claims, kept apart

| | is it correct? | do several callers share it? | does it pay? |
|---|---|---|---|
| composing what is possible | Yes. All 4,096 pairs of small relations, with empty rows, and 1,323 of them as chances | No. Only this example | Not measured as a question of its own |
| skipping what is 0 in a product | Yes. 1,075 answers of the run were worked out again | Yes: `Kernel::compose`, which does it by now, and the compiler | Yes on nearly empty tables. On `quarter` it gains little, on `dense` nothing |
| lists of the places above 0 | Yes, the same answers | No | Only over 100 uses of the same numbers, in 4 of 18 regimes. In the compiler not at all |
| whole numbers | Yes, the same fractions | Yes: `eliminate.rs` has it, and by now `Kernel::compose` too | Yes wherever many sums are left, up to 75 times against `dense` |
| groups as information | Yes. 1,024 graphs, 1,458 ways to give lengths, 23,328 martingale checks | Yes: `joining` has several users | `joining` is as good as anything for one threshold on sparse graphs. For many levels see below |
| joined means reached | **No.** Of 342 joined ordered pairs in all directed graphs on 3 points, 102 cannot be followed. The smallest is 0 to 1 and 0 to 2 | - | - |

A martingale check passes for any labels. It says that levels are nested, not that they are good.

## The rules, and what they gave

They were frozen before anything larger than 8 was run, and have not changed. There are 18 regimes: six shapes at 32, 128 and
256. A regime counts only if all five seeds agree. "Not shown" does not mean equal: the rule misses most gains below
about 20%.

| frozen rule | found, with 1 use | with 100 uses | verdict |
|---|---|---|---|
| every answer right, every check passed, nothing missing | 1,110 records: 1,075 right, 35 stopped at 60 s | - | pass |
| `compiler, index` faster than `compiler` | faster in 14, not shown in 3, no time in 1 | the same | holds in 14 of 18 |
| `compiler, index` faster than `dense` | faster in 0, slower in 10, not shown in 7, no time in 1 | faster in 0, slower in 9, not shown in 8, no time in 1 | **fails in all 18** |
| `index` faster than every simple way | in 0 | in 4: `one` and `two` at 128 and 256 | holds in 4, only by amortization |
| `index` at most 11/10 of `graph`, so no graph | yes in 12, no in 5, no time in 1 | yes in 14, no in 3, no time in 1 | no graph |
| **lists in the compiler** | - | - | **for no regime** |

- **By the brief alone the lists would pass in 14 regimes.** That rule only asks to be faster than the unchanged compiler. The two
  rules that ask for the credit were added before the freeze.
- **The comparison with `dense` is not about a changed compiler.** The rule says that `dense` does the same work with a cheap test and
  without a plan, a copy or a layout. It is also without the counters that the compiler moves at every place. So losing to
  `dense` does not show what a better compiler loop would give. That was tried afterwards, and is [below](#what-the-cheapest-changes-get).
- **`index` against `graph`.** In the 8 rows with "no" the graph was not faster in any, and the ratio was 0.98 to 1.03. The rule wants every seed
  within 11/10, and the rounds vary more than that. The graph was not shown faster anywhere.
- **`even` at 256 is blind.** Four of five seeds were faster at 0.53 times. The rounds varied so much that only 0.78 could have been seen.
- **`dense` at 256 has no time** for any way in fractions. All were stopped at 60 s, in all seeds.

### What was run

A product takes two tables of the same size. Its shape says how many places in a row are above 0:

| `one` | `two` | `spread` | `quarter` | `even` | `dense` |
|---|---|---|---|---|---|
| 1 | 2 | few, but all outputs are possible after both | a quarter | a quarter, with equal row totals | all |

| way | what it does |
|---|---|
| `arrow` | `Arrow::then` as it was at the run, the reference |
| `compiler` | the unchanged `compile_exactly` |
| `dense` | looks at every place, with a cheap test for 0 |
| `rows` | skips a whole row of the second table at a 0 in the first. Makes no list |
| `index`, `graph` | go only where plain lists, or one `Relation`, lead |
| `whole` and `..., whole` | the same in whole numbers over a common denominator |
| `compiler, index` | the compiler with lists, now removed |

A graph is a `chain` of all points, or `islands` of at most ten. `relabel` and `smaller` keep the group of each point in a list, and
`..., levels` makes the groups at ten thresholds: `joining` from the start each time, `onwards` from the level before.

### Which way against which

Median ratio over the seeds, for 1 use / 100 uses. A number alone is "faster" by the rule, "open" is not shown.

| shape, size | `compiler, index` against `compiler` | `compiler, index` against `dense` | `index` against `dense` | `index` against `rows` | `index` against `graph` | `rows` against `arrow` | `whole` against `compiler` | `rows, whole` against `compiler` |
|---|---|---|---|---|---|---|---|---|
| one 32 | 0.35 / 0.19 | slower 6.25 / slower 3.66 | 0.62 / 0.40 | open 1.02 / open 0.86 | 0.74 / open 0.98 | 0.0043 / 0.0026 | 0.10 / 0.04 | 0.076 / 0.017 |
| one 128 | 0.12 / 0.081 | slower 3.08 / slower 2.04 | 0.16 / 0.089 | open 1.04 / 0.75 | open 0.93 / open 0.98 | 0.00056 / 0.00044 | 0.065 / 0.054 | 0.033 / 0.02 |
| one 256 | 0.084 / 0.058 | slower 1.86 / slower 1.41 | 0.14 / 0.043 | open 1.22 / 0.46 | open 1.01 / open 1.01 | 0.00051 / 0.00033 | 0.06 / 0.052 | 0.028 / 0.016 |
| two 32 | 0.37 / 0.22 | slower 3.42 / slower 2.19 | open 0.82 / 0.76 | open 1.04 / open 0.94 | open 0.93 / open 1.00 | 0.012 / 0.0098 | 0.13 / 0.057 | 0.11 / 0.039 |
| two 128 | 0.12 / 0.083 | slower 2.89 / slower 1.91 | 0.27 / 0.21 | open 0.99 / 0.86 | open 0.99 / open 1.01 | 0.0012 / 0.0011 | 0.07 / 0.055 | 0.036 / 0.024 |
| two 256 | 0.077 / 0.053 | slower 1.83 / slower 1.25 | 0.17 / 0.083 | open 1.07 / 0.61 | open 0.98 / open 1.01 | 0.00055 / 0.00047 | 0.057 / 0.05 | 0.027 / 0.016 |
| spread 32 | 0.50 / 0.44 | slower 1.62 / slower 1.31 | open 1.01 / open 0.99 | open 1.01 / open 0.99 | open 1.00 / open 1.00 | 0.041 / 0.039 | 0.21 / 0.17 | 0.20 / 0.17 |
| spread 128 | 0.24 / 0.23 | slower 1.37 / slower 1.27 | open 0.88 / open 0.90 | open 0.99 / open 0.98 | open 0.99 / open 1.01 | 0.011 / 0.011 | 0.20 / 0.20 | 0.18 / 0.18 |
| spread 256 | 0.15 / 0.14 | slower 1.27 / slower 1.15 | 0.82 / 0.81 | open 0.96 / open 0.94 | open 0.99 / open 1.00 | 0.0059 / 0.0059 | 0.13 / 0.13 | 0.11 / 0.11 |
| quarter 32 | 0.62 / 0.60 | slower 1.17 / open 1.06 | open 0.99 / open 0.98 | open 1.01 / open 1.00 | open 1.00 / open 1.00 | 0.10 / 0.10 | 0.21 / 0.20 | 0.21 / 0.19 |
| quarter 128 | 0.72 / 0.72 | open 1.00 / open 0.99 | open 0.97 / open 0.97 | open 1.01 / open 1.01 | open 1.00 / open 1.00 | 0.095 / 0.095 | 0.10 / 0.10 | 0.10 / 0.10 |
| quarter 256 | 0.79 / 0.79 | open 1.02 / open 1.02 | open 1.00 / open 1.00 | open 1.00 / open 1.00 | open 0.99 / open 0.99 | 0.089 / 0.089 | 0.067 / 0.066 | 0.063 / 0.062 |
| dense 32 | open 1.00 / open 1.00 | open 1.08 / open 1.08 | open 0.98 / open 0.98 | open 1.00 / open 1.00 | open 1.00 / open 1.00 | open 0.97 / open 0.97 | 0.038 / 0.04 | 0.04 / 0.04 |
| dense 128 | open 0.99 / open 0.99 | open 1.00 / open 1.00 | open 0.98 / open 0.98 | open 1.01 / open 1.01 | open 1.01 / open 1.01 | open 0.98 / open 0.98 | 0.013 / 0.013 | 0.013 / 0.013 |
| dense 256 | no time | no time | no time | no time | no time | no time | no time | no time |
| even 32 | 0.57 / 0.53 | open 1.24 / open 1.11 | open 1.00 / open 0.97 | open 0.95 / open 0.98 | open 1.00 / open 1.00 | 0.094 / 0.10 | 0.13 / 0.10 | 0.11 / 0.089 |
| even 128 | 0.57 / 0.57 | open 1.01 / open 0.99 | open 0.95 / open 0.95 | open 1.00 / open 1.00 | open 0.98 / open 0.98 | 0.091 / 0.091 | 0.067 / 0.068 | 0.056 / 0.053 |
| even 256 | open 0.53 / open 0.53 | open 0.96 / open 0.95 | open 0.91 / open 0.90 | open 1.06 / open 1.06 | open 1.02 / open 1.03 | 0.09 / 0.09 | 0.07 / 0.067 | 0.045 / 0.043 |

The last three columns were chosen after the run was seen, and no rule uses them. `arrow` is the old `Arrow::then`. `whole` runs without a plan, a second
table or a layout, so this is not what the compiler would gain.

## All times

Getting ready and then 1 use / 100 uses. Each number is the median over five seeds of the medians of seven rounds. With ~ the 100 uses
were not timed, and 100 times one use was put in. Ranges, the single parts, work, bytes and memory are on the page that
`summarize.py` makes.

| shape, size | `arrow` | `compiler` | `dense` | `rows` | `index` | `graph` | `whole` | `rows, whole` | `index, whole` | `compiler, index` |
|---|---|---|---|---|---|---|---|---|---|---|
| one 32 | 3.93 ms / 415 ms | 538 us / 44.7 ms | 29.8 us / 2.3 ms | 17.2 us / 1.06 ms | 17.7 us / 926 us | 24 us / 944 us | 54.2 us / 1.78 ms | 39.7 us / 770 us | 42 us / 587 us | 186 us / 8.43 ms |
| one 128 | 271 ms / ~27.1 s | 26.1 ms / 2.54 s | 972 us / 100 ms | 152 us / 11.9 ms | 159 us / 8.91 ms | 173 us / 9.15 ms | 1.7 ms / 136 ms | 857 us / 51.5 ms | 837 us / 49.1 ms | 3.03 ms / 203 ms |
| one 256 | 2.39 s / ~239 s | 211 ms / ~20.5 s | 9.38 ms / 821 ms | 1.21 ms / 79 ms | 1.19 ms / 36.7 ms | 1.64 ms / 36.4 ms | 12.8 ms / 1.07 s | 5.92 ms / 325 ms | 6.78 ms / 296 ms | 17.5 ms / 1.2 s |
| two 32 | 5.44 ms / 545 ms | 757 us / 68.9 ms | 83 us / 6.71 ms | 66.3 us / 5.39 ms | 68.2 us / 5.06 ms | 70.8 us / 5.07 ms | 96.9 us / 3.84 ms | 79.1 us / 2.61 ms | 85.4 us / 2.59 ms | 280 us / 15.1 ms |
| two 128 | 288 ms / ~28.8 s | 29.5 ms / 2.84 s | 1.27 ms / 126 ms | 350 us / 31.4 ms | 348 us / 26.4 ms | 340 us / 26.7 ms | 2.06 ms / 156 ms | 1.08 ms / 67.3 ms | 1.08 ms / 62 ms | 3.5 ms / 236 ms |
| two 256 | 2.37 s / ~237 s | 210 ms / ~20.5 s | 8.49 ms / 835 ms | 1.26 ms / 112 ms | 1.38 ms / 68.7 ms | 1.66 ms / 69.1 ms | 12.1 ms / 1.04 s | 5.99 ms / 328 ms | 5.43 ms / 259 ms | 16.8 ms / 1.09 s |
| spread 32 | 9.52 ms / 1 s | 1.19 ms / 116 ms | 377 us / 39.3 ms | 385 us / 39.1 ms | 387 us / 39 ms | 387 us / 38.8 ms | 255 us / 20.3 ms | 242 us / 19.9 ms | 248 us / 19.4 ms | 616 us / 51.5 ms |
| spread 128 | 639 ms / ~63.9 s | 44.2 ms / ~4.32 s | 7.9 ms / 782 ms | 7.03 ms / 701 ms | 7.01 ms / 688 ms | 7.06 ms / 688 ms | 8.59 ms / 852 ms | 7.85 ms / 785 ms | 7.61 ms / 767 ms | 10.8 ms / 984 ms |
| spread 256 | 5.16 s / ~516 s | 301 ms / ~29.6 s | 35.8 ms / 3.54 s | 30.4 ms / 3.03 s | 29.4 ms / 2.87 s | 29.7 ms / 2.86 s | 38.6 ms / 3.85 s | 33.3 ms / 3.36 s | 32.3 ms / 3.22 s | 45.2 ms / 4.09 s |
| quarter 32 | 13 ms / 1.32 s | 2.4 ms / 245 ms | 1.3 ms / 138 ms | 1.28 ms / 136 ms | 1.26 ms / 136 ms | 1.28 ms / 135 ms | 523 us / 49.7 ms | 504 us / 46.5 ms | 498 us / 44.2 ms | 1.5 ms / 147 ms |
| quarter 128 | 1.67 s / ~167 s | 225 ms / ~22.4 s | 161 ms / ~16.1 s | 158 ms / ~15.7 s | 159 ms / ~15.9 s | 158 ms / ~15.7 s | 23.2 ms / 2.26 s | 21.9 ms / 2.16 s | 20.4 ms / 2.01 s | 162 ms / ~16.1 s |
| quarter 256 | 22.2 s / ~2,222 s | 2.53 s / ~252 s | 1.98 s / ~198 s | 1.98 s / ~198 s | 1.98 s / ~198 s | 2 s / ~200 s | 173 ms / ~16.9 s | 162 ms / ~15.8 s | 151 ms / ~14.7 s | 2.03 s / ~202 s |
| dense 32 | 70 ms / ~7 s | 74.2 ms / ~7.41 s | 68 ms / ~6.8 s | 67.1 ms / ~6.71 s | 67.2 ms / ~6.72 s | 68 ms / ~6.79 s | 2.92 ms / 300 ms | 3.02 ms / 305 ms | 2.9 ms / 303 ms | 74.3 ms / ~7.41 s |
| dense 128 | 14.2 s / ~1,418 s | 14.4 s / ~1,441 s | 14.1 s / ~1,411 s | 13.8 s / ~1,378 s | 14 s / ~1,401 s | 13.9 s / ~1,393 s | 182 ms / ~17.9 s | 181 ms / ~17.9 s | 179 ms / ~17.7 s | 14.4 s / ~1,442 s |
| dense 256 | stopped | stopped | stopped | stopped | stopped | stopped | 4.14 s / ~412 s | 2.11 s / ~207 s | 2.29 s / ~226 s | stopped |
| even 32 | 14.9 ms / 1.6 s | 3.07 ms / 309 ms | 1.41 ms / 147 ms | 1.48 ms / 153 ms | 1.52 ms / 149 ms | 1.48 ms / 154 ms | 416 us / 32.4 ms | 358 us / 28.1 ms | 361 us / 27.9 ms | 1.83 ms / 173 ms |
| even 128 | 1.23 s / ~123 s | 218 ms / ~21.5 s | 127 ms / ~12.7 s | 115 ms / ~11.4 s | 117 ms / ~11.7 s | 121 ms / ~12 s | 14.5 ms / 1.38 s | 12.1 ms / 1.17 s | 11.5 ms / 1.01 s | 120 ms / ~11.8 s |
| even 256 | 13 s / ~1,302 s | 2.26 s / ~225 s | 1.25 s / ~125 s | 1.21 s / ~121 s | 1.24 s / ~124 s | 1.2 s / ~119 s | 195 ms / ~18.8 s | 115 ms / ~10.7 s | 84.1 ms / ~7.77 s | 1.21 s / ~119 s |

- **`rows` is the strongest simple way in fractions.** It makes no list. `index` was not shown faster than it for one use anywhere.
- **`arrow` multiplied every zero then.** So `rows` takes 0.0005 times as long on `one` at 256, and 0.09 times on `quarter`. That is no longer so, see the next table.
- **Whole numbers win where sums are left**: 0.09 times `dense` on `quarter` at 256, and 0.01 times on `dense` at 128. On `one` and `two` at 128
  and 256 `whole` is slower than `dense`, but `rows, whole` has a lower median there.
- The largest process took 44,756 KiB of the allowed 524,288.

### `Arrow::then` as it is now

**Tried after the run, and no rule uses it.** Single cases were measured with the newer library, three times each (`rows` on `dense` at 128 once).
The last three columns are from the same few minutes, and the first one is from the run.

| case, one use | `arrow` in the run | `arrow` now | `rows` | `rows, whole` |
|---|---|---|---|---|
| product/one/n256/s11 | 2.57 s | 5.99 ms | 1.65 ms | 6.22 ms |
| product/two/n256/s11 | 2.51 s | 5.46 ms | 1.64 ms | 6.19 ms |
| product/spread/n256/s11 | 5.27 s | 44.4 ms | 37.2 ms | 42.3 ms |
| product/quarter/n128/s11 | 1.67 s | 31 ms | 199 ms | 25.7 ms |
| product/quarter/n256/s11 | 22.7 s | 203 ms | 2.6 s | 194 ms |
| product/dense/n32/s11 | 70 ms | 4.59 ms | 80.3 ms | 3.68 ms |
| product/dense/n128/s11 | 13.3 s | 248 ms | 15.9 s | 210 ms |

So the way `arrow` now takes 0.88 to 1.25 times as long as `rows, whole`. On `one` and `two` it takes over three times as long as `rows`, which is some milliseconds.

## Where a gain comes from

- **Arithmetic: none.** All ways in fractions but `arrow` make the same products and sums. The compiler skipped zeros before.
- **Traversal** is less in every regime that the lists win. That is counted, but it is not where most of the time goes.
- **A cheaper comparison** is, on the shapes with zeros, by the later trial below. The loop of the compiler makes a new exact 0 for every
  number that it looks at.
- **Amortization** is only in `index` against `rows`: nothing for one use, 0.46 to 0.86 times for 100. The lists in the compiler did not
  have it, as each run made its own.

### What the cheapest changes get

**This part was done after the run. No frozen rule covers it, and it decides nothing by itself.** The loop in `finite.rs` was changed in a copy.
All ways did one use of the same plan, in turns in one process, with new seeds (three, but one for `dense` at 128). The plan is not
in the times. The numbers are ratios to the unchanged compiler.

| shape, size | compiler | cheap test | cheap test, rows | cheap test, lists | whole | whole, rows |
|---|---|---|---|---|---|---|
| one 32 | 519 us | 0.52 | 0.16 | 0.16 | 0.45 | 0.21 |
| one 128 | 31.5 ms | 0.39 | 0.04 | 0.04 | 0.30 | 0.06 |
| one 256 | 215 ms | 0.41 | 0.03 | 0.03 | 0.32 | 0.04 |
| two 32 | 818 us | 0.40 | 0.18 | 0.18 | 0.34 | 0.19 |
| two 128 | 33.5 ms | 0.38 | 0.05 | 0.05 | 0.30 | 0.06 |
| two 256 | 264 ms | 0.36 | 0.03 | 0.03 | 0.27 | 0.04 |
| spread 32 | 1.47 ms | 0.53 | 0.42 | 0.42 | 0.54 | 0.46 |
| spread 128 | 53.7 ms | 0.41 | 0.20 | 0.19 | 0.38 | 0.23 |
| spread 256 | 394 ms | 0.36 | 0.12 | 0.11 | 0.31 | 0.14 |
| quarter 32 | 3.42 ms | 0.66 | 0.58 | 0.58 | 0.32 | 0.25 |
| quarter 128 | 324 ms | 0.77 | 0.67 | 0.67 | 0.15 | 0.12 |
| quarter 256 | 3.62 s | 0.85 | 0.79 | 0.81 | 0.13 | 0.09 |
| dense 32 | 96 ms | 0.95 | 0.93 | 0.94 | 0.05 | 0.05 |
| dense 128 | 18.2 s | 1.00 | 0.96 | 0.96 | 0.02 | 0.02 |
| dense 256 | not tried | - | - | - | 6.72 s | 5.9 s |
| even 32 | 2.72 ms | 0.63 | 0.53 | 0.52 | 0.22 | 0.15 |
| even 128 | 187 ms | 0.69 | 0.55 | 0.56 | 0.13 | 0.06 |
| even 256 | 1.64 s | 0.70 | 0.53 | 0.54 | 0.10 | 0.04 |

- **One changed line**, the cheap test, gets 58 to 80% of what skipping rows gets on the shapes with zeros.
- **Skipping rows** then leaves 0.07 to 0.13 times of that on `one` and `two` at 128 and 256, 0.34 to 0.78 on `spread`, and 0.74 to 0.92
  on `quarter` and `even`.
- **Lists add nothing to skipping rows**: 0.93 to 1.09 times.
- **Whole numbers with skipped rows** are at most 0.23 times the compiler from 128 on, on every shape where the compiler was timed. On nearly empty tables they take
  up to 1.57 times as long as skipping rows in fractions, which is 3 ms more on `one` at 256.

## Groups at many thresholds

| shape, size | `joining` | `relabel` | `smaller` | `joining, levels` | `onwards, levels` | `relabel, levels` | `smaller, levels` |
|---|---|---|---|---|---|---|---|
| chain 100 | 5.31 us / 75.6 us | 11.7 us / 590 us | 5.8 us / 135 us | 32.4 us / 1.61 ms | 45.7 us / 2.68 ms | 42.5 us / 2.17 ms | 35.6 us / 1.68 ms |
| chain 1,000 | 15.6 us / 681 us | 448 us / 47.2 ms | 21.2 us / 1.39 ms | 503 us / 49.3 ms | 827 us / 81.6 ms | 1.04 ms / 106 ms | 580 us / 55.7 ms |
| chain 10,000 | 171 us / 15.4 ms | 49.5 ms / ~4.94 s | 508 us / 47.3 ms | 8.66 ms / 841 ms | 12.7 ms / 1.36 s | 58.9 ms / ~5.88 s | 8.74 ms / 833 ms |
| islands 100 | 6.7 us / 97.2 us | 11.4 us / 589 us | 6.15 us / 147 us | 30 us / 1.73 ms | 48.7 us / 3 ms | 44 us / 2.24 ms | 36.2 us / 1.84 ms |
| islands 1,000 | 47.5 us / 1.57 ms | 428 us / 40.2 ms | 44.2 us / 1.81 ms | 574 us / 51.8 ms | 860 us / 86.4 ms | 932 us / 97 ms | 585 us / 59.9 ms |
| islands 10,000 | 580 us / 56.2 ms | 34.5 ms / ~3.43 s | 613 us / 57.8 ms | 8.04 ms / 707 ms | 11.5 ms / 1.15 s | 40.7 ms / ~4.09 s | 6.74 ms / 696 ms |

Median ratios for 1 use / 100 uses, as above:

| shape, size | `relabel` against `joining` | `smaller` against `joining` | `onwards, levels` against `joining, levels` | `smaller, levels` against `joining, levels` | `onwards, levels` against `smaller, levels` |
|---|---|---|---|---|---|
| chain 100 | slower 2.16 / slower 8.17 | open 1.20 / slower 1.75 | open 1.44 / slower 1.72 | open 1.15 / open 1.06 | slower 1.26 / slower 1.61 |
| chain 1,000 | slower 27.97 / slower 69.29 | open 1.29 / slower 2.02 | slower 1.64 / slower 1.64 | open 1.16 / open 1.13 | slower 1.42 / slower 1.46 |
| chain 10,000 | slower 270.37 / slower 314.85 | slower 2.96 / slower 3.00 | slower 1.54 / slower 1.59 | open 1.01 / open 0.98 | slower 1.67 / slower 1.67 |
| islands 100 | slower 1.73 / slower 6.31 | open 0.92 / open 1.52 | slower 1.62 / slower 1.74 | open 1.14 / open 1.07 | open 1.41 / slower 1.62 |
| islands 1,000 | slower 8.81 / slower 27.05 | open 0.91 / slower 1.23 | slower 1.61 / slower 1.66 | open 1.15 / open 1.15 | slower 1.47 / slower 1.43 |
| islands 10,000 | slower 59.41 / slower 63.40 | open 1.09 / open 1.03 | slower 1.43 / slower 1.62 | open 0.89 / open 1.02 | slower 1.62 / slower 1.57 |

- **For one threshold use `Partition::joining`.** Nothing was shown faster on these graphs.
- **On sparse graphs, joining again from the start is fine.** Going on from the level before, by `joining` and `compose`, was slower in 11 of 12 rows.
- **That does not hold for all pairs of points.** These graphs have fewer edges than points. The geometry example sweeps
  every pair. This was tried after the run, on 500 random points with 124,750 pairs and three seeds:

| levels | `joining` | `onwards` | `relabel` | `smaller` |
|---|---|---|---|---|
| 1 | 488 us | 615 us | 310 us | 189 us |
| 3 | 994 us | 463 us | 311 us | 196 us |
| 10 | 2.79 ms | 410 us | 391 us | 215 us |
| 100 | 25.2 ms | 487 us | 406 us | 290 us |
| 300 | 79.4 ms | 836 us | 711 us | 603 us |

So its sweep may not be replaced by repeated full joins. Here `smaller` is faster than `joining` even for one level. The sort of the edges is in none of these times.

## Changed after the freeze

- **Before the freeze** only size 8 was run, with seeds from 900 on.
- **Removed:** the path with lists in `compile_exactly/finite.rs`, which is again byte for byte as before the experiment, and with it the way `compiler, index`.
  The list of ways in `manifest.json` has one less, and one line says so. The rules and limits in it are the same.
- **`summarize.py`:** two columns have new names, as `where the gain is` and `recommended` said more than was known. It reads packed records and
  shows a few more pairs under a heading of their own. No verdict changed.
- **An estimate was dropped.** It had said that the cheap test gets 95 to 97% of what lists gain in the compiler. Measured on `one` and `two`, it is 58 to 73%.
- **The times are from before this clean-up.** What was removed is only in the columns named `compiler, index`. No other way was changed.
- **A repeat was begun with the cleaned program and stopped on purpose.** It added nothing new, and there was no fault. It had
  59 of the 120 cases whole, and none cut off. All 531 answers in it, and all counts of the work, are those of the first run.
- **What the repeat did not reach:** `product/dense` and `product/even` at every size, one seed of `product/quarter` at 256 (s15), and all
  graphs, both `chain` and `islands`. For these the cleaned program was only checked on small cases.
- **No time of the repeat is used.** It shared the machine with other work, and one use took about 20% longer (median). Its answers are
  in `evidence/again.txt`, without times.
- **A comment in `compiler.rs`** was corrected after the repeat: the counts of `arrow` are those of the old `Arrow::then`.

## What was deleted

| what | instead |
|---|---|
| `run_on_lists`, `on_lists` and their five tests in `finite.rs`, 265 lines | the loop as it was |
| the way `compiler, index` | - |
| a second `require` in `compiler.rs` | the one in `main.rs` |
| `Clone` in the type of `positive` | nobody used it |
| a function for going backwards (not written) | `Relation::into`, or `reached` with predecessors |
| a function for two arrows side by side (not written) | two uses of `positive` |
| a union-find for the thresholds (not written) | `Partition::joining` and `quotient::compose` |

[`evidence/removed.patch`](evidence/removed.patch) brings back the program of the frozen run.

## What is not known

- **No change to the compiler has passed a frozen test.** The numbers above are for one product of two tables, in one process, on three seeds.
  Longer models, `repeat`, given values and other layouts were not timed.
- **Whole numbers can get long.** The trial had no limit for the common denominator. `eliminate.rs` stops at 1,024 bits and goes on in fractions.
- **If the compiler can call `Kernel::compose`** for a product of two tables, and what copying the tables in and out costs, was not tried.
- **No case is a model that somebody uses.** All are random or made on purpose.
- **The question "what can follow?" was not timed** on its own, only as a part of products.
- **The machine was in use.** Only ratios of ways that ran side by side mean something.
- **What the compiler looked at** is worked out from its loop and not counted. Its products and sums are counted.
- **The levels before the last one** are not in the records of the large graphs. All levels were compared on small graphs only.
- **The search behind `Diagram::given`** does not say when it gives up. That it did in one of the checks follows from its loop and was not seen.

## Recommendations

### Add

| part | what |
|---|---|
| support queries | Nothing. The one change that this run speaks for is to skip zeros in the private body of `Kernel::compose`. The library has that by now, and whole numbers too. It was done apart from this experiment |
| quotients and filtrations | Nothing |
| compiler execution | First the cheap test for 0 in the loop of `finite.rs`. It is one line and gives the same answers. Then, as one change with its own frozen test: whole numbers for a product, with the limit of `eliminate.rs`, and skipping rows where the layout allows it |

### Reuse

| part | what |
|---|---|
| support queries | `Arrow::at` and a filter for one row. `Arrow::then` as the reference. `Relation` if both directions are asked for again and again |
| quotients and filtrations | `Partition::joining`, `Information::by`, `shared` and `tells`, `Filtration::increasing`, `factor` and `lump`. For more levels `joining` on the groups of the level before, and `compose`. `learn_geometry` keeps its own sweep |
| compiler execution | The plan, limits, meter and `replay` as they are. The idea of `in_whole_numbers` from `eliminate.rs`. It is private to its crate, so an example cannot call it. `Kernel::compose` is public and by now does whole numbers and skipped rows for two tables. So try first to call it where the layout fits. That was not tried here |

### Remove

| part | what |
|---|---|
| support queries | Nothing in the library. Do not make `positive`, `reached`, `composed` or `between` public: no second example needs them |
| quotients and filtrations | Nothing. `Information::shared` has its own small union-find, and must keep it, as `iprob` cannot depend on `iprob-symmetry` |
| compiler execution | The lists of places above 0, which is done. No graph for a product |

### Files of a production patch

| file | change |
|---|---|
| `crates/iprob/examples/compile_exactly/finite.rs` | the test for 0 in `Ready::run`. Later, after its own frozen test, the product in whole numbers and with skipped rows, with tests |

No other file has to change: not `crates/iprob/src/lib.rs`, where `Kernel::compose` is done, not `Cargo.toml`, nothing in `iprob-symmetry`, not `learn_geometry.rs`. The times that `compile_exactly` reports would have to be taken
again, as its runs name the hash of `finite.rs`. This experiment did not make the change.

## How to repeat it

```sh
cargo build --release -p iprob --example compile_exactly
cargo test --release -p iprob --example relations
cargo run --release -p iprob --example relations -- demo
cargo run --release -p iprob --example relations -- check
cargo run --release -p iprob --example relations -- run /tmp/iprob-relations-run      # some hours
cargo run --release -p iprob --example relations -- verify /tmp/iprob-relations-run
python3 crates/iprob/examples/relations/summarize.py /tmp/iprob-relations-run
cargo run --release -p iprob --example relations -- one product/quarter/n256/s11 index   # any single case
```

The full `run`, and `verify` on it, were done with the program from before the clean-up. With the cleaned one every other
command was done: `verify` and `summarize.py` on a pilot of size 8, and `run` only as far as the stopped repeat went.

The tables come from the files in [`evidence`](evidence):

```sh
cd crates/iprob/examples/relations
python3 summarize.py evidence/run     # the complete run, and all numbers here unless another is named
```

`evidence/later` has the changed loop as a patch and what it printed. How everything was checked is in [REVIEW.md](REVIEW.md).

The run: AMD Ryzen 9 5900HS with Radeon Graphics, one of 16 threads, rustc 1.100.1, Linux 7.2.15-76070215-generic, release build, 60 s and 512 MiB for each process. It took 3 hours and 46 minutes on a machine that others used too,
with a load of 1.2 to 27.4 at the end of the cases.
