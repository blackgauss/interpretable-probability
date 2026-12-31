# Learning which points belong together, and what can be left out

**Three questions, three answers.**

1. **Which operations belong into a reusable library?** Three: a law on partitions, listing the partitions that join whole
   blocks, and the choice with the least expected loss. They are short functions over what is there. They need no new primitive.
2. **Does learning improve the choice of partition on new data?** Against the greedy joins yes, on average. Not in general: the gate did not pass.
   On numbers of groups that were not taught, a simpler score is as good. And it splits every cloud that is one group.
3. **Does the compiler answer a stated question more cheaply, with a proof that can be checked?** Not more cheaply than plain sums. With its proof it is
   never faster than the strongest plain way. No rule is proposed.

None of these rests on another. Where the rules of the manifest passed and later evidence says otherwise, both are here.

## One example, from start to end

Six points in three fragments, `ab / cd / ef`. The points of a fragment stay together. There are 203 partitions of six points, and 5 of
them join whole fragments. Making these 5 at once and filtering all 203 give the same ones. `ac / bdef` is refused, and the reason is the
pair `a`, `b`: together in a fragment, and apart there.

| partition | mass | chance | groups |
|---|---|---|---|
| abcdef | 5 | 1/3 | 1 |
| ab / cdef | 4 | 4/15 | 2 |
| abef / cd | 3 | 1/5 | 2 |
| abcd / ef | 2 | 2/15 | 2 |
| ab / cd / ef | 1 | 1/15 | 3 |

| question | answer |
|---|---|
| are `a` and `c` together? | 7/15 |
| are `a` and `b` together? | 1 |
| are there two groups? | 3/5 |
| are `a` and `c` together, if there are two groups? | 2/9 |

The most probable partition has one group. The most probable number of groups is two. These are two questions, and both answers are right.

Pairs are not enough either. On three points, 1/3 on each of `xy / z`, `xz / y` and `x / yz` gives every pair the chance 1/3. So does
1/3 on `xyz` and 2/3 on `x / y / z`. In the first there are always two groups, and in the second never.

## The strongest failure

`cloud/arms2-gap/n800/s606` has two spiral arms with a gap. The greedy joins stop at four groups, with an adjusted Rand index
(ARI) of 0.50. Joining the right two pairs of these gives 0.975, and that is one of the candidates.
`learned on histories` says two groups, which is the right number, and has an ARI of **0.02**. It joined the wrong pairs. `relations on histories` keeps the
four groups. So the right number of groups says little, and a learned score can throw a good answer away.

The failure that decides is a wider one: **`learned on histories` splits all 72 clouds that are one group.** No cloud that it was taught on had one group.

## 1. Correctness: passed

| what | records | result |
|---|---|---|
| clouds | 10,764 | all there. Each choice was held against the truth again |
| the observation model, by the library and by going through everything | 20 | all equal, as exact fractions |
| cost, all ways of a case with one answer | 624 | 540 equal to another way. The other 84 are what the others were compared with |
| proofs | 132 | 124 accepted, and 8 more for the first questions only |
| proofs too long for the checker, all of `chain` | 12 | **unknown**, not wrong |

- All partitions of 1 to 7 points were listed and compared with a slow way of its own, and so were 9,791 questions and 149 decisions.
- `check` refuses 26 certificates that are wrong on purpose. A separate check changed a block, a mass, an answer, a name or a step in 252 more, and all were refused.
- 44 faults were put into the code one at a time. The checks find all of them. Three got through at first.
- A second program in another language made every cloud and table again and found nothing wrong. [REVIEW.md](REVIEW.md) has the details and the smallest cases.

The gate says nothing about whether an answer is useful.

## 2. Learning: a gain on average, and not passed

A cloud is one unit. 396 clouds have two or more groups and 72 have one: 13 shapes, 350, 500 and 800 points, 12 seeds. The learned scores saw 10 other
clouds, spirals with two and three arms. All ways have the same limits: 25,000 partitions and 128 histories. ARI is better if it is higher.

### The gates, to the letter

A gate passes only if its way beats every rival in every part, by 0.02 or more and with an interval of 95% above 0.

| gate | verdict | the line that decides, as ARI gained |
|---|---|---|
| `learned` | **not passed** | against `relations`, on 4 and 5 groups: -0.019 (-0.044 to +0.006) |
| `learned, joins kept` | **not passed** | against `greedy`, on 4 and 5 groups: -0.025 (-0.048 to -0.005) |
| `learned, one group` | **not passed** | 72 of 72 split, and at most a tenth is allowed |
| `without count` | **not passed** | against `relations`, on 4 and 5 groups: -0.030 (-0.059 to -0.001) |
| `without count, joins kept` | **not passed** | against `greedy`: -0.007 (-0.024 to +0.009). One line is blind: `polar alone`, on 4 and 5 groups |
| `without count, one group` | **not passed** | 37 of 72 split |
| `taught on two arms` | passed | against `greedy`: +0.060 (+0.039 to +0.080), and on 4 and 5 groups +0.084 (+0.037 to +0.131) |
| `likelihood` | **not passed** | against `held out`: -0.012 (-0.029 to +0.005) |
| `likelihood, joins kept` | **not passed** | against `greedy`: -0.204 (-0.216 to -0.192) |
| `likelihood, one group` | **not passed** | 23 of 72 split |
| `revision` | passed | against joins kept: +0.124 (+0.104 to +0.143). Against one history: +0.035 (+0.022 to +0.050) |
| `revision without count` | passed | against joins kept: +0.155 (+0.133 to +0.178). Against one history: +0.070 (+0.051 to +0.089) |

### All ways, on the same clouds

`histories` are the greedy one and 128 with noise. `coarsenings` join whole greedy groups. `one history` may also stop earlier.
`relations` needs no truth: it learned from hidden points whether two fragments are connected. Regret is the best candidate minus the choice.
The error of the count is without its sign.

| way | ARI | best candidate | regret | error of the count | one group split, of 72 | joins undone |
|---|---|---|---|---|---|---|
| greedy | 0.502 | - | - | 3.86 | 68 | - |
| two groups | 0.372 | - | - | 0.82 | 72 | - |
| polar alone | 0.381 | - | - | 1.16 | 36 | - |
| **histories:** relations | 0.620 | 0.766 | 0.146 | 5.00 | 70 | 1.87 |
| count | 0.439 | 0.766 | 0.327 | 0.82 | 72 | 0.24 |
| held out | 0.581 | 0.766 | 0.185 | 4.69 | 48 | 1.72 |
| likelihood | 0.569 | 0.766 | 0.197 | 0.68 | 23 | 0.33 |
| least loss | 0.570 | 0.766 | 0.196 | 0.68 | 24 | 0.32 |
| learned | 0.664 | 0.766 | 0.102 | 2.36 | 72 | 1.37 |
| learned without count | 0.650 | 0.766 | 0.116 | 2.65 | 37 | 1.38 |
| learned, with polar | 0.674 | 0.777 | 0.103 | 2.15 | 72 | 1.07 |
| learned, taught on two arms | 0.619 | 0.769 | 0.150 | 2.75 | 72 | 1.59 |
| learned, with polar, taught on two arms | 0.562 | 0.783 | 0.221 | 1.90 | 72 | 1.19 |
| **coarsenings:** relations | 0.283 | 0.620 | 0.337 | 2.90 | 67 | 0 |
| count | 0.411 | 0.620 | 0.209 | 0.85 | 68 | 0 |
| held out | 0.366 | 0.620 | 0.253 | 2.75 | 43 | 0 |
| likelihood | 0.299 | 0.620 | 0.321 | 0.95 | 25 | 0 |
| learned | 0.540 | 0.620 | 0.080 | 1.56 | 67 | 0 |
| learned without count | 0.495 | 0.620 | 0.125 | 1.92 | 36 | 0 |
| learned, with polar | 0.584 | 0.694 | 0.110 | 1.47 | 67 | 0 |
| **one history:** learned | 0.628 | 0.714 | 0.086 | 2.25 | 72 | 0.75 |
| learned without count | 0.580 | 0.714 | 0.134 | 2.64 | 37 | 0.82 |
| **prefixes:** learned | 0.597 | 0.617 | 0.020 | 4.29 | 72 | 0.87 |

The first three lines have no pool. `likelihood` is a real model with a prior, so what it gives is a posterior, and the expected loss was
6,127 pairs where the true one was 27,128. So the model is far too sure of itself. All other scores are only scores.

### Every kind of cloud

ARI minus that of `greedy`, on histories, with half the length of the interval.

| shape | greedy | relations | likelihood | learned | learned without count | learned, joins kept | with polar, taught on two arms |
|---|---|---|---|---|---|---|---|
| 2 arms | 0.532 | +0.060 ± 0.073 | +0.217 ± 0.078 | +0.213 ± 0.074 | +0.211 ± 0.067 | +0.114 ± 0.044 | +0.295 ± 0.082 |
| 2 arms, noisy | 0.148 | +0.189 ± 0.066 | +0.136 ± 0.089 | +0.235 ± 0.076 | +0.212 ± 0.074 | +0.023 ± 0.022 | +0.337 ± 0.078 |
| 2 arms, gap | 0.367 | +0.059 ± 0.048 | +0.107 ± 0.064 | +0.152 ± 0.082 | +0.169 ± 0.074 | +0.105 ± 0.077 | +0.173 ± 0.109 |
| 3 arms | 0.552 | +0.153 ± 0.073 | +0.108 ± 0.073 | +0.233 ± 0.078 | +0.196 ± 0.079 | +0.071 ± 0.039 | **-0.119 ± 0.071** |
| 3 arms, noisy | 0.175 | +0.176 ± 0.064 | +0.063 ± 0.058 | +0.173 ± 0.049 | +0.127 ± 0.042 | +0.011 ± 0.020 | +0.025 ± 0.047 |
| 3 arms, gap | 0.393 | +0.153 ± 0.055 | +0.095 ± 0.073 | +0.191 ± 0.053 | +0.170 ± 0.061 | +0.052 ± 0.036 | -0.021 ± 0.063 |
| 4 arms | 0.348 | +0.220 ± 0.065 | +0.034 ± 0.070 | +0.221 ± 0.064 | +0.201 ± 0.071 | -0.021 ± 0.037 | +0.128 ± 0.077 |
| 5 arms | 0.269 | +0.245 ± 0.051 | -0.004 ± 0.054 | +0.205 ± 0.054 | +0.204 ± 0.054 | -0.029 ± 0.019 | +0.040 ± 0.052 |
| 2 rings | 0.936 | +0.037 ± 0.031 | +0.038 ± 0.030 | +0.065 ± 0.028 | +0.065 ± 0.028 | +0.065 ± 0.028 | +0.037 ± 0.051 |
| 3 rings | 0.813 | -0.003 ± 0.027 | -0.037 ± 0.056 | +0.080 ± 0.038 | +0.064 ± 0.035 | +0.018 ± 0.052 | **-0.244 ± 0.045** |
| moons | 0.994 | +0.000 ± 0.000 | -0.022 ± 0.048 | +0.006 ± 0.008 | +0.006 ± 0.008 | +0.006 ± 0.008 | +0.006 ± 0.008 |

For one arm and the disk, ARI is 1 if the cloud is not split and 0 if it is. `likelihood on histories` leaves all 36 with one arm whole and 13 of 36 disks.
`learned without count` leaves 35 and 0. `polar alone` leaves all disks whole and splits every single arm.

- **350 points are too few for every way.** For noisy arms the ARI there is below 0.16, but for `polar alone`.
- **`taught on two arms` passed on average only.** It loses to `greedy` on three arms and on three rings. For `cloud/rings3/n800/s600` the greedy
  partition has 0.996 and is a candidate. This way takes one with 13 groups and 0.308.

### What was learned? Looked at afterwards

These are 130 fresh clouds, seeds 3000 to 3009, 500 points. **The comparisons were chosen after the full run was seen. They decide no gate.**
Most were first made by a separate check on the same seeds, and 18 of the 20 ways chose the very same partitions here. So they are not a second confirmation.

| question | ARI gained | reading |
|---|---|---|
| `learned` against `relations`, on histories | +0.078 (+0.054 to +0.101) | the gain is there again |
| `relations` with the number of groups that `learned` took, against `relations` | +0.046 (+0.020 to +0.070) | more than half of it is only the number of groups |
| `learned` against `relations` with that number | +0.032 (+0.012 to +0.054) | there is something else too, but not on two arms: -0.009 (-0.045 to +0.026) |
| taught on 4 and 5 arms, against `relations` | **-0.060** (-0.084 to -0.036) | taught on others, it loses. On 4 and 5 groups it gains +0.099, on rings and moons it loses 0.281 |
| taught on one group too, against `relations` | +0.069 (+0.044 to +0.095) | 0 of 20 clouds with one group are split, but these are the two shapes that were taught |
| `learned` against `relations`, on coarsenings | +0.279 (+0.244 to +0.314) | nearly all of this is a rule for ties |
| the same, if `relations` takes the last of a tie | +0.036 (+0.012 to +0.061) | on 4 and 5 groups -0.006 (-0.030 to +0.018) |

- **"It learned to prefer two groups" is wrong as it stands.** It says two for none of the 72 clouds with 4 or 5 arms. **"It learned which numbers of groups are usual where it was
  taught" is not ruled out.** Three findings point that way: the gain from the number alone, the loss when taught on 4 and 5 arms, and the disks.
- **`without count` still knows the count.** Its other numbers give it away: a separate check worked the count out from them, with an R² of 0.975. So this
  ablation does not show that a score works without it.
- **The gates on coarsenings had a weak rival.** All coarsenings of a cloud whose greedy groups are far apart tie under `relations`, and the first one is the single block.

### Does it help to take joins back?

`revision` passed. In the full run `learned on histories` took joins back on 257 of 468 clouds. That raised the ARI on 177 and lowered it on 33.
But the pools differ in size. A coarsening is one of a median of 15 candidates, and histories have about 4,000. The later clouds separate the two a little:

| histories besides the greedy one | candidates, median | against `one history` |
|---|---|---|
| 1 | 45 | -0.006 (-0.031 to +0.020) |
| 3 | 117 | +0.002 (-0.024 to +0.031) |
| 10 | 360 | +0.008 (-0.019 to +0.036) |
| 30 | 1,012 | +0.026 (-0.002 to +0.055) |
| 128 | 3,872 | +0.053 (+0.023 to +0.084) |

`one history` itself has 7 to 21,152 candidates, with a median of 207. So the gain of `revision` holds for equal limits, which is what the gate asks. It comes with thousands of
candidates. **That taking joins back is worth more than looking at more candidates is not shown.** Neither pool contains the other: coarsenings have
the better candidate on 53 of the 396 clouds, by more than 0.02, and histories on 184.

## 3. Cost: passed in a few places, and none of them holds

A total is getting ready and 1 or 100 uses. A way has to take at most 9/10 of the time of every rival, in at least 6 of 7 rounds and for all 4 seeds.

| gate | what is new | verdict in the full run | against stronger simple rivals, later |
|---|---|---|---|
| `fewer states` | states with equal answers as one, plain sums | passed for `observed`: 8 and 9 points with 1 use, 9 points with 100 | **not faster anywhere**. `one pass` takes less than half |
| `fewer states, by arrows` | the same with `Arrow::then` | passed for `observed`: 7, 8 and 9 points with 1 use | **not faster anywhere**. `one pass` takes less than half |
| `fewer states, by the compiler` | the same, compiled | **not passed** | not tried |
| `rule` | the same, with proof and check | **not passed** | not tried |
| `generate` | make the coarsenings, not filter all | **not passed** | not tried |
| `generate, by numbers` | make their block numbers and look them up | passed for `sparse`: 8 and 9 points with 100 uses | **not faster anywhere**, and 13% to 44% slower than `pairs as bits` |

The inputs are all partitions of 7, 8 and 9 points: 877, 4,140 and 21,147. Medians in the full run:

| question, 9 points | uses | `Arrow::then` | plain sums | plain sums, answers kept | fewer states, plain sums | compiler | compiler, fewer states | that with proof and check |
|---|---|---|---|---|---|---|---|---|
| one pair | 1 | 19.5 ms | 1.19 ms | **1.18 ms** | 2.09 ms | 37.6 ms | 1.9 ms | 17.1 ms |
| number of groups | 1 | 63 ms | **1.48 ms** | 1.51 ms | 2.73 ms | 129 ms | 3.01 ms | 26.6 ms |
| one of 43 questions | 1 | 107 ms | **1.32 ms** | 1.33 ms | 4.08 ms | 222 ms | 4.95 ms | 38.5 ms |
| 43 questions in turns | 100 | over 5 s | 18 ms | 8.19 ms | **5.42 ms** | over 5 s | 63.3 ms | 1.1 s |
| noisy answers | 1 | 45.9 ms | 17 ms | 16.6 ms | 6.47 ms | 1.15 s | **6.25 ms** | 67.2 ms |
| noisy answers | 100 | over 5 s | 824 ms | 16.8 ms | **9.52 ms** | over 5 s | 30.2 ms | 92.4 ms |
| a chain of 512 states | 1 | 30.8 ms | **2.01 ms** | 2.2 ms | 41.2 ms | 92.3 ms | 42 ms | 47 ms |
| equal support, other chances | 1 | 41.5 ms | 16.4 ms | **16.4 ms** | 17.5 ms | 771 ms | 772 ms | 2.31 s |

- **Why they do not hold.** To know that a block has equal rows, `factor` has to read all rows. That is as much work as to answer the question once. One pass over the
  table that adds up mass times chance and keeps the answer took less time for every seed, size and number of uses. The two gates took 2.3 to 7.5 times as long.
- **For generating**, one number per partition with a bit for each pair takes a single `and` per question. `generate, by numbers` took 1.13 to 1.44 times as long.
- **A lead, and no result.** For 43 questions, 100 uses and 9 points, putting equal states together in one plain loop took 1.97 ms. Plain sums with the answers kept took 6.45 ms, and fewer states by the library 3.53 ms.
  So fewer states can pay for many questions about one law. What costs is the detour over the library. This has no gate, and no stronger rival was looked for.
- **The unchanged compiler gains a lot from fewer states**: 17.1 ms and not 206 ms for one pair with 9 points, with proof and check. It still loses to 1.18 ms without a proof.
  With its proof and the check, fewer states by the compiler took at least 5 times as long as the best plain way, in every shape, size and number of uses.
- **Where it does nothing.** With equal support and other chances no two states may be joined. `factor` names two of them, and all states are used.
- **A chain** is the worst case for one use: blocks take 20 to 32 times as long as plain sums.

A process may take 60 s, 512 MiB and one thread. The largest took 173,560 KiB, and the longest number had 102 bits. In clouds the longest had 1,187, for `likelihood`. Times moved a lot, as the machine had other work, with a load of 3 to 29.
The tables also have what each way multiplies and adds, candidates proposed, unique, scored and retained, and all parts of the time.

## 4. Placement

The letter of the manifest says "propose it" in four lines: the law on partitions, blocks of states, generating coarsenings, and competing histories. Three of these are taken back
here. Blocks of states and generating lost to simpler ways. Competing histories have one caller, and what they gain is not separated from more candidates.
A later comparison can only take a proposal back. It never made one.

## The first experiment, checked again

The pilot was five training and five test clouds of 500 points with two arms, seeds 45 to 54.

| what it said | what came out |
|---|---|
| greedy .842 with polar gaps, .848 without | the same: .8418 and .8478 |
| relations .734 and .734 | the same |
| learned .925 and .886, on coarsenings .925 and .925 | the same from its stored choices. **The scores could not be made again**: the files with the ranks and the program for the trees are missing |
| the same, written again | .90 to .92 with polar gaps and .83 to .89 without, for three random states |
| 44,227 candidates checked | 21,856 with polar gaps and 22,371 without. All fit |
| 31 of 22,371 keep the greedy joins | the same |
| 49,920 steps of histories for each cloud | a slip. It is 4,992 for each, and 49,920 for ten |

- The expert on polar gaps alone has .995 on these clouds. So two arms were easy without any learning.
- The best candidate always kept the greedy joins. So the pilot could not test whether taking them back helps.
- A mass is exactly the float of the score, and the choice was the same in 56 of 56 cases. Rounding to tenths changed 10 of 28 learned choices, to hundredths 2, and to thousandths none.
- Four of its 15 experts are kept here.

## What was changed after the freeze

Seeds, sizes, limits, rivals and gates were frozen before the first cloud of the full run was made. `manifest.json` has not changed since. **The full run was seen before
any of the following was written**:

| finding | change | can it change a result of the full run? |
|---|---|---|
| the rivals for cost were not the strongest | `one pass`, `merged by hand` and `pairs as bits`, only in `later` | no |
| the gain may be the count, ties, more candidates or what was taught | 11 more ways for clouds, only in `later` | no |
| 350, 500 and 800 points of one seed share their first points, so there are 132 separate draws and not 396 clouds | the summary also draws whole seeds. No verdict of 74 changes | no |
| `verify` had time for the first 101 clouds only, all of them spirals | it now takes the first seed of everything, then the second | no |
| `verify` took 685 MiB, and a process may take 512 | it keeps the text of the records and not all answers, and a case of `cost` gets a process of its own, as in a run. Now it takes 400 MiB | no |
| a function that only the checks called | `Quotient::fine` is gone | no |

One test was changed after the last runs, so `bench.rs` here is not the file whose sum is in the evidence. The test also asked that reading a
number directly is sometimes wrong. In a build of the whole workspace another package turns on exact reading, and then it is not. The test now asks only
that numbers are read as they were written. Nothing that a run uses was changed.

**What moved.** The full run was made again with the final files, but for that test. All 11,408 records are the same in everything but times, memory and load, so nothing moved in correctness or
learning. The times were taken on a quieter machine: a median load of 2.1 and not 5.8. Two gates of cost pass in more places, and no gate or line of the placement changes:

| gate | full run that decides | again |
|---|---|---|
| `fewer states` | `observed`: 8 and 9 points with 1 use, 9 with 100 | also 7 points with 1 use, and `repeated` with 9 points and 100 uses |
| `fewer states, by arrows` | `observed`: 7, 8 and 9 points with 1 use | also 9 points with 100 uses |
| the other four | as above | the same |

The new places do not hold either: `one pass` is faster on `observed`, and one plain loop takes 1.97 ms where `fewer states` takes 3.53 ms on `repeated`. The first run stays the one that decides. It was
stopped twice, as too little memory was free, and went on from there. Between the two there was one more, from before the last change to `verify`. It has the same records
and passes in the same places as the last one.

Known and left as it is, because the gates are frozen: the manifest says that coarsenings are listed completely, but on 100 of the 396 clouds there are ten or more greedy groups, and
there they are a sample too. The intervals are about 4% too short. With Student's t no verdict changes.

## What was deleted

| gone | why |
|---|---|
| `Quotient::fine` | no caller but the checks |
| 9 permissions for dead code | they hid what nobody used. What came up was deleted or is used now |
| a second way to filter a family in `record.rs` | it calls `supplied` now |
| one process per cloud | each one had to learn everything again, and a choice takes a fraction of a second |
| `pilot: bool` wherever a run is made or checked | the name of the part does it |

Eight files of `compile_exactly` are included as they are, and have that permission still, because this example does not use all of them.

## What is not known

- Whether a learned score helps on clouds that somebody else makes. All 13 shapes were known to the authors before the freeze.
- Whether taking joins back is worth anything with equal numbers of candidates.
- Whether a score can tell one group from more on shapes that it was not taught.
- Whether the 12 proofs of `chain` hold. They are too long for the checker.
- The memory for each cloud. They share one process, so the records do not have it. One case alone with 800 points took 93 MiB with learning.
- Small differences in time. The machine was in use during all runs.
- The trees and the greedy joins were not written a second time. For candidates from histories and for learned scores, only the same code made the choice again.
- Nothing above 7 points was compared with all partitions.

## Where everything goes

| kind | what | where it goes |
|---|---|---|
| reused operations | `Space`, `Arrow::{state, uniform, function, then, beside, invert}`, `Quantity::{event, mean}`, `given`, `reweigh`, `pushforward`, `Information::{by, tells, with, shared, group}`, `Filtration`; `quotient::{compose, factor, lump}` | they stay as they are |
| private library functions, worth proposing | `Family` with its law, `partitions` and `coarsenings` with `Budget` and `Reach`, `decide` | a small module in `iprob`, see below |
| private library functions, not proposed | `Quotient`, `separated`, `disagreements`, `supplied`, `compete`, `ends`, `undone` | stay in the example: one client each, or only the checks |
| experimental policies | fragments, relations, learned scores, `likelihood`, `held out`, the noise of histories | stay in `fragments.rs`. None passed its gates and the later comparisons |
| proposed compiler changes | none | `compiler.rs` stays an experiment |

### Zero new primitives

Every question about a law on partitions is one expression over what is there. The chance of a pair is `Quantity::event(h, ..).mean(law)`. The number of groups is a `pushforward`. New evidence
is `reweigh`. A filter is `tells`. The table at the top of `inference.rs` has them all, and tests hold them against the functions. Nothing was found that composition cannot say.

What is proposed is repeated work, and not a missing law:

| function | closest expression | what that lacks | two callers | without it |
|---|---|---|---|---|
| `Family::on_partitions`, `on_histories`, `reweighed` | `Space::numbered`, `pushforward`, `reweigh` | one order for ties. Mass on histories is added up before it is a law, and a partition that is there twice is refused | `fragments.rs`, `observations.rs` | both sort, compare and add up by themselves, and may count a history twice |
| `partitions`, `coarsenings` | `Information::by` on a list of numbers | the list, a limit that is not passed, and whether it is all | `observations.rs` has all partitions, `fragments.rs` all coarsenings. The first calls the second | two loops, and two rules for when to stop |
| `decide` | `Quantity::new(.., disagreements).mean(law)` for each action, or `iprob::value` | it goes through all partitions again for each action. For six things `value` took 20 times as long as going through everything | `fragments.rs`, `observations.rs` | the same answers, and slower |

Both callers are clients in this example. They share no code and no data, but they have the same authors.

### If the owner wants it

Nothing in `iprob`, `iprob-symmetry` or the compiler was changed. A patch would be:

| file | change |
|---|---|
| `crates/iprob/src/partitions.rs`, new | `Budget`, `Limit`, `Kind`, `Reach`, `Found`, `Family`, `partitions`, `coarsenings`, `decide`, from `family.rs`, `search.rs` and `inference.rs`, with their tests. It needs `iprob` alone |
| `crates/iprob/src/lib.rs` | the module, and what it exports |
| `family.rs`, `search.rs`, `inference.rs` here | keep `Quotient`, `separated`, histories and `supplied` |
| `crates/iprob-symmetry` | nothing. `Quotient` needs both packages and has no second client |
| planner and `verify.rs` | nothing |

It can wait for a third caller outside this example without any loss.

**What a rule for the compiler would need.** With `q` from states to blocks, a proof has to say `law' = law ; q`, `step ; q = q ; step'` and `end = q ; end'`, and the checker has to
work these out from the original input. The format of proofs cannot name `q` now. `bridge` in `compiler.rs` checks the same outside of the proof. So this is a checked step before the compiler, and not a
rule of it. As the cost gate did not pass, nothing more was built.

## Run it again

From the root of the repository. No command writes over an existing run.

```sh
cargo build --release -p iprob --example compile_exactly
cargo test --release -p iprob --example learning_partitions
cargo run --release -p iprob --example learning_partitions -- demo
cargo run --release -p iprob --example learning_partitions -- check
cargo run --release -p iprob --example learning_partitions -- pilot /tmp/iprob-partitions-pilot
cargo run --release -p iprob --example learning_partitions -- run /tmp/iprob-partitions-run
cargo run --release -p iprob --example learning_partitions -- verify /tmp/iprob-partitions-run
python3 crates/iprob/examples/learning_partitions/summarize.py /tmp/iprob-partitions-run
cargo run --release -p iprob --example learning_partitions -- later /tmp/iprob-partitions-later
cargo run --release -p iprob --example learning_partitions -- one cloud/arms2-gap/n800/s606 "learned on histories"   # the strongest failure
```

`run` took 2 hours and 6 minutes on a quiet machine, `pilot` about 40 minutes, `later` 10 minutes and `verify` 12. `verify` works out every answer again, checks every proof that is written down, and
then makes whole records again for ten minutes: 2,078 of the 11,408 here. For the first full run a separate check made all of them again. For `later` `verify` made all 2,780.

All tables come from the small copies in [`evidence`](evidence), by Python alone:

```sh
cd crates/iprob/examples/learning_partitions
python3 summarize.py evidence/run     # the full run that decides, and all numbers here unless another is named
python3 summarize.py evidence/again   # `cost` and `observed` again, with the final files
python3 summarize.py evidence/later   # what was compared later
```

A small copy has what the tables need of each record, and not the answers. `summarize.py --pack` makes one, and the page from it is the same. `verify`
needs a whole run, made by the same files.

| what | value |
|---|---|
| revision | `13a51202cf13`, and this directory, which is new |
| toolchain | `rustc 1.100.1 (20ddd0171 2026-11-25)`, release build, Linux 7.2, one thread of a Ryzen 9 5900HS |
| seeds | training 1000 to 1004. Full run: clouds 600 to 611, `observed` 700 to 704, `cost` 800 to 803. Pilots 900 to 922. Later 3000 to 3009 |
| what was given, full run | sha256 `32082f0ff8ac...` of `inputs.jsonl`, the same in both runs |
| records of the full run that decides | sha256 `c41f2aaf8a44...` |
| manifest | sha256 `5dc712d6ab23...` |

The rest of the sums, and those of all sources, are in `machine.json` and `hashes_of_the_run.txt` of each copy. How everything was checked is in [REVIEW.md](REVIEW.md).
