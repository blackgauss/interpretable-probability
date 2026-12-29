# What a sample can tell

[Back to the front page](../README.md)

## How sure a sample makes you

`Counts` holds how often each thing was seen. What is said about it holds for any
sample size, not only for large ones:

- `proportion` gives an interval for a chance (Clopper and Pearson).
- `fisher` tests whether the rows of a table, of any shape, differ by more than luck.
- `Independence::luck` does so among cases that are alike in other ways, for large samples too.
- `adjusted_effect` and `effect_bounds` give the range of a causal effect, with the
  sampling error included.

You choose how often an interval may miss the truth, and it misses at most that
often. For small samples, the tests confirm this by adding up every possible sample.

In `cargo run --release --example how_sure`, the drug from [Causes and effects](causes.md) gains 15
points:

| patients | severity recorded | only a lottery |
|---|---|---|
| 1,600 | +1.6 to +27.0 | -41.9 to +36.2 |
| 16,000 | +11.0 to +18.9 | -35.8 to +29.9 |
| 1,600,000 | +14.6 to +15.4 | -33.3 to +27.3 |

More patients close the first range, but not the second. What is missing there is
not patients, but knowing how severe the cases were.

**A range is about the time and place that the sample comes from.** It covers the luck of
the draw and nothing else. If the chances themselves change from week to week, a range
from this week can easily miss next week's, and more data makes that more likely, not
less, because the range gets narrower. All of this also needs independent draws, and the
causal ranges need the right diagram, which no data can check.

The causal ranges are cautious, as their promise holds for any sample size. In
`adjusted_effect`, luck in one group makes up for luck in another, so that many groups
do little harm: with 25 groups and rare outcomes, the tests ask for less than 3 times the
width of the usual formula, which is only right for large samples. `effect_bounds` still
guards each chance on its own, and is wider than it needs to be.

### Small groups

Three yeses out of 5 say little on their own. `pool` lets groups learn from each other:
their chances come from one shared distribution, the data come from the chances, and
Bayes' rule turns that round. A group with few data is pulled towards what is typical, and
one with many hardly moves.

How hard to pull is learned as well. `pool` weighs a list of shared distributions by how
well they explain all groups, and what stays unsure about that is part of the answer, as
`unsettled`. The list is yours to choose, and the groups must be alike as far as anyone
knows beforehand.

`cargo run --example small_groups` takes 18 baseball players after 45 times at bat each,
and predicts the rest of their season. The squared error is 0.075 from each player's own
results and 0.022 pooled, and pooling is closer for 15 of the 18.

This is for yes and no results. Groups of numbers with normal noise pool by composing
`Gauss` arrows, but there the strength has to be given.

### Which models are left

Most tools choose one model and fit its numbers. `Candidates` searches the other way round: a
*shape* says only which causes act together, and it is possible if any numbers at all make
it fit what was seen. The result is the list of the simplest possible shapes, and what they
all have in common.

`cargo run --release --example which_models` has three causes of a click. In truth, device
and hour act together, and place adds to them:

| visits of each kind | the simplest possible | in all possible |
|---|---|---|
| 50 | device, hour; or hour, place | hour |
| 500 | device with hour; or device, hour, place | device, hour |
| 1,500 | device with hour | device with hour |
| 5,000 | place, device with hour | place, device with hour |

All shapes are held against the same limits, so trying many does no harm: the true one is
ruled out at most as often as you allow. Whether a shape is possible is decided exactly.
`Candidates::near` does the same for a known table and a change that you accept.

`table` gives a model of a shape, with its numbers. For counts, every draw weighs the same, so
a combination with few draws has little say. It keeps to the limits.

- **Possible is not true.** With little data, too simple a shape is possible as well, as in
  the first three rows.
- **A narrow range is no sign of being right.** With 500 visits, one of the two shapes puts
  the click rate between 29.0% and 29.3%, and it is 31.9%. That shape is nearly ruled out, so
  few numbers are left for it. The range that needs no shape is 26.2% to 37.1%.
- **Count each person once.** The limits need independent draws. If a few people make up most
  of the visits, causes that do nothing can look needed. The first visit of each person will do.
- **The simplest model need not predict best.** It leaves out effects that the data cannot
  show yet, and small ones can still help.
- It tries every shape, so it takes at most 5 causes. There are 7,580 shapes for 5, and
  nearly 8 million for 6.
