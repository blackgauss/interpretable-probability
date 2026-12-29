# Interpretable probability

Probability, statistics and machine learning in one framework, in Rust: spaces,
and Markov kernels as arrows between them. The mathematics is established; the
point here is to make it something you can run. Answers are exact and can show
their working.

- **`iprob`**, the library: spaces and arrows, arrows with normal noise, arrows that mix both, small neural networks as lists of regions and how to train them, commutative diagrams, hypothesis tests, comparison of
  experiments, intervals and tests from counts, causal diagrams, classes of models,
  hidden variables, logistic regression, events, conditioning, best linear predictors, stochastic kernels, martingales,
  stopping times and the Doob decomposition on finite spaces. Exact fractions throughout, plus a fast sampling engine that
  reports its own error.
- **`iprob-train`**: linear regression, ridge, naive Bayes, Markov chains and
  decision trees, trained in exact fractions. The same request always gives the
  same bytes.

## An answer with its working

One person in 100 is ill. A test finds 9 in 10 of the ill, and is wrong about 1
in 20 of the healthy. `cargo run --example rare_disease` prints:

```text
How likely is someone with a positive test to be ill?

2 of 4 outcomes fit what is known; together they weigh 117/2000.
Ruled out: ill, test negative; healthy, test negative.

  outcome                  before    now  value  adds
  ill, test positive       9/1000   2/13      1  2/13
  healthy, test positive  99/2000  11/13      0     0

Answer: 2/13, about 0.1538.
```

In code, that is `iprob::explain`:

```rust
use iprob::{explain, rat_int, Measure};

let die = Measure::normalized(&vec![rat_int(1); 6])?;
let why = explain(&die, &die.indicator(&[5]), &[1, 3, 5])?; // a six, given an even roll
println!("{}", why.describe(|i| format!("rolled {}", i + 1)));
```

`cargo run --example monty_hall` is another. So far only conditional
probabilities and means explain themselves; the models' predictions do not yet.

## One picture

A distribution is an arrow from the one-point space, a function is an arrow
without randomness, and a statistical model is an arrow from parameters to data.
Arrows run one after another (`then`), side by side (`beside`), and backwards
given a prior (`invert`, which is Bayes' rule). The rest is built from those:

| | in this library | what comes back |
|---|---|---|
| Bayesian inference | `model.invert(&prior)` | the posterior, for every possible observation |
| Conditional expectation | the inverse of a function, averaged over | the projection of a variable |
| Naive Bayes | copy the label, one likelihood per copy, invert | exactly what `iprob-train` predicts |
| Hypothesis test | `most_powerful_test(&experiment, &level)` | the test, as an arrow from data to decisions |
| Sufficient statistic | `sufficient(&model, &statistic)` | how to rebuild the data from it, or a decision it spoils |
| Better experiment | `compare(&first, &second)` | how to imitate the second, or a decision in which it wins |

The last two never answer with a bare yes or no: the result is a proof that can
be checked. `cargo run --example better_experiment` shows both kinds.

These work on finite spaces and store whole tables, so they suit small models:
an arrow may hold at most a million numbers. Of continuous distributions, only the
normal ones and mixtures of them are here, below, and games are not here yet. All
the trained models have been connected to the picture.

## One table, five questions

In 1986, a study compared two treatments for kidney stones in 700 patients. A worked for 78% of
those who got it, and B for 83%. But A worked more often for small stones, 93% against 87%, and
also for large ones, 73% against 69%. It looks worse overall because it was mostly given to
patients with large stones, which are harder to treat.

A statistical model of this is a set of arrows, and `cargo run --release --example kidney_stones`
asks the same things of each one:

| | in this library | for treatment <- stones -> result |
|---|---|---|
| What can it say? | `ModelClass` | the size decides the treatment and the result, and the treatment does nothing |
| Which version is nearest to the data? | `fit` | the rates that were seen, for each arrow |
| How far off is it, and where? | `gap`, `cases` | 0.0036 bits, 84% of that for small stones |
| Is that more than luck? | `test` | it need not be: luck gives as much in 19 of 100 shuffles |
| How well will it predict? | `unseen`, `shortfall` | about as well as the model with all links |

A model without the size is 0.2392 bits off, and luck does not explain that. So the size
matters a lot, and 700 patients are too few to be sure that A is better.

If all of them had been given the same treatment, A would have worked for 83.3% and B for
77.9% (`adjust`). That is right only if nothing else both decided who got what and mattered for
the result, which the table cannot show. And the range that the sample allows is wide, from 14
points worse to 23.5 points better (`adjusted_effect`, which is cautious).

The data are from Charig and others (British Medical Journal, 1986), split by size as in Julious
and Mullee, "Confounding and Simpson's paradox" (BMJ, 1994).

### Any kind of model

Whatever a model is made of, learning turns counts of draws from a source to a target into an
arrow between the two. So **any function from `Counts` to an `Arrow` is a model here**, and the
questions are answered once for all of them: `misfit` says how far it is from the draws it
learned from, `check` where it fails and whether that is more than luck, and `unseen` how well
it does on a draw that was left out.

`cargo run --release --example side_by_side` predicts for whom the treatment worked, in bits per
patient:

| | misfit | luck gives as much | new patient |
|---|---|---|---|
| a diagram: nothing matters | 0.03413 | 0.1% | 0.71825 |
| a diagram: treatment | 0.03175 | 0.1% | 0.71795 |
| a diagram: size | 0.00356 | 18% | 0.68976 |
| a diagram: size and treatment | 0.00000 | 100% | 0.69058 |
| logistic regression: size + treatment | 0.00104 | 32% | **0.68920** |
| 2 hidden groups | 0.00356 | 8% | 0.68976 |
| a function of one's own: only small stones with A stand out | 0.02110 | 0.1% | 0.70747 |

Whatever leaves out the size fails by more than luck. With 999 samples, 0.1% is the least that
can be found. Weights do best: they let both matter, but have less to learn than the full table.
The differences between the best ones are small, and could be luck.

The last model takes a few lines, and `check` finds that it is wrong. One that is made up to fit
what the table shows would pass too easily.

```rust
let weights = |counts: &Counts| Logistic::predict(counts, 0.0);
println!("{}", iprob::check(weights, &seen, 399, 1)?.describe());
println!("{}", iprob::unseen(weights, &seen)?);
```

- **`check` is not exact.** It draws new samples from what was learned, learns from each again,
  and compares. In trials, a right model came out below 5% in 5 to 7 of 100 samples. For
  diagrams, `test` shuffles instead and keeps its promise exactly.
- That a model passes does not show that it is right. With few draws, most models do.
- For diagrams, `gap` also names the missing link, and `ModelClass::unseen` is faster.

## What can be measured, and what can be told apart

Two things about a space need no chances at all.

A `Quantity` is a number for each point. An event is a quantity that is 0 or 1, so `and`,
`or` and `not` are arithmetic, and the chance of an event is its mean. A quantity knows its
space, and is refused where it does not belong, even if the sizes match.

`Information` says which points can be told apart:

| the question | the call |
|---|---|
| Does this tell at least as much as that? | `a.tells(&b)` |
| What do they tell together? | `a.with(&b)` |
| What do both tell, each on its own? | `a.shared(&b)` |
| Does it settle this quantity? | `a.settles(&f)` |

In `cargo run --example what_you_can_tell`, two dice are thrown, and you hear the total,
or how far apart they are:

```text
  told          groups  explained  left over  settles the higher die
  total           11     10447/6480 97/270     false
  gap             6      665/1296   35/24      false
  both            21     2555/1296  0          true
```

Both together settle how high the higher die is, but not which one it was. On their own,
both tell whether the total is even, and that is all they share.

These types cost next to nothing. A quantity is a list of numbers and a reference to its
space, information is one number per point, and which code to run is settled when the
program is compiled. Plain lists still work wherever a quantity does. Conditioning on
information builds no table: for 5,000 points in 200 groups it takes 0.03 seconds instead
of 3, and it also works where the table would be too large.

## Seeing less

A *view* is any arrow out of a space: one that merges points, forgets a factor, or
measures with noise. `given(&state, &view, &f)` is the conditional expectation of `f`
given that view, as a function on what the view shows.

| the view | the answer |
|---|---|
| nothing | the plain mean |
| a function, or `Information` | the mean in each group |
| an experiment | the posterior mean |
| everything | `f` itself |

It is the best guess at `f` in mean square that uses only the view. `explained` and
`left_over` split the variance of `f` into what the view accounts for and what it cannot,
and `through` looks at one view through another. A regression line is a further step of
the same kind: the line nearest to `y` is also the line nearest to the conditional mean
of `y`, which is tested.

In `cargo run --example coarser_view`, a forecast that knows only the site is exactly
right for every site, and wrong for every device. Whether a forecast is right depends on
the view it is judged from.

### What explains it, and how simply

A conditional mean and a regression are both the nearest quantity to `f` among those that
are allowed. `nearest(&state, &allowed, &f)` finds it for any choice:

| what is allowed | what it is |
|---|---|
| all that some `Information` settles | the conditional mean |
| `Span::of`, a few quantities added up | the regression on them |
| `Span::patterns`, functions of at most 1, 2, ... factors, added up | single effects, then pairs, and so on |

`steps` allows more at each step and says what that adds. `cargo run --example
how_complicated` does this for plants that need sun, water and feed:

```text
  part           size  share
  one at a time  51/4  17/21
  pairs          11/4  11/63
  all three       1/4   1/63
```

`effects` puts several explanations side by side. If sunny beds also get more water, the
two explain some of the same growth, and their sizes add up to more than there is. The
answer then says which parts overlap. `overlap` finds out whether that can happen at all:
for two pieces of information, it cannot exactly when they are independent.

### Do the causes add up?

`order` asks the same about an arrow. If the chances are sums of terms that each look at
one cause, the causes add up and the order is 1. If some have to be looked at in pairs, it
is 2, and so on. It names the causes that act together, and says how much that does.

The order is how much you have to know. In `cargo run --example do_causes_interact`, half of
all visits are on a mobile and half are in the evening, and the chance of a click is

| if these two | site of order 1 | site of order 2 |
|---|---|---|
| have nothing in common | 7/20 | 2/5 |
| always go together | 7/20 | 9/20 |
| never do | 7/20 | 7/20 |

Arrows whose causes add up can follow one another, and the causes still add up. The order
belongs to the arrow, however common each input is. It is exact, so in a table filled from
counts luck alone makes nearly everything interact: look at the size as well. And it is
about chances: logistic regression adds up the logarithms of odds, which is not the same.

### Another crowd

`change(&from, &to)` is the change of measure between two distributions: how many times
as likely each point becomes. That one ratio has many names.

| from | to | the usual name |
|---|---|---|
| the prior | the posterior | the evidence for each point |
| data in one state | data in the other | the likelihood ratio, which the best test uses |
| what is seen | what stepping in would do | inverse probability weights |
| the people asked | everyone | survey weights |

`mean` uses it to answer a question about the second distribution from the first. `lost`
says how much no reweighting can reach, because the first never shows it, and `worth` how
much one observation still counts for. Seen through a view, the ratio is its own
conditional mean, and the conditional mean of anything that is never negative is such a
ratio, up to scale.

`cargo run --example other_crowd` corrects a survey and finds the effect of a drug by the
same step.

## Drawings that commute

Finite spaces and arrows form a category, and a `Sketch` is a drawing in it: objects,
arrows between them, and the demand that every two paths with the same ends are equal.
`check` says whether it commutes, or where two paths differ most.

With an arrow missing, `fill` looks for it. The answer is the only arrow that fits, or
two different ones, or a proof that there is none. Many questions are of this kind:

| what is drawn | the missing arrow | the question |
|---|---|---|
| truth to X, truth to Y | X to Y | is experiment X at least as good as Y? (Blackwell) |
| truth to X, truth to T(X) | T to X | is the statistic T sufficient? |
| evidence, and evidence with hypothesis | evidence to hypothesis | what does the evidence say? (Bayes) |

`cargo run --example missing_arrow` asks all three. Bayes' rule is the only arrow that
fits, as long as all evidence can occur.

Every path may go through missing arrows once, which keeps the equations linear. A
`Diagram`, below, is something else: a causal graph.

## Numbers instead of finite sets

A `Gauss` arrow takes numbers `x` and gives `A x + b` plus normal noise. These arrows
join, copy and turn round like the finite ones, and still in exact fractions, because
means and covariances need nothing else. One operation, `conditional`, then covers:

| what is known | what is asked | the usual name |
|---|---|---|
| the inputs, under the normal distribution that fits the data | the output | linear regression |
| the same inputs, measured with noise of variance lambda | the output | ridge regression |
| all sightings so far | where it is now | Kalman filter |

The first two give the same fractions as `linear_regression` and `ridge` in
`iprob-train`, which is tested.

`compare` says whether one experiment is better than another for every purpose. In
`cargo run --example straight_lines`, weighing the sum and the difference of two things
beats weighing them one at a time, and the program shows how to imitate the worse way
from the better one.

An arrow may have at most 300 numbers on each side. `compare` needs noise in every
direction.

### Both at once

A `Mixed` arrow carries a finite value and some numbers: for each value there is a list
of `Gauss` arrows, each with a chance and a value that comes out. Finite arrows and
`Gauss` arrows are both of this kind, so all of them can be joined, exactly.

- `of_data` learns groups from labelled cases, each with its own mean and covariance.
- `moments` splits the covariance into the part within groups and the part between them.
- `when` takes in finite evidence, exactly.
- `which` says which group some numbers come from. That takes square roots and
  exponentials, which are no fractions, so it gives a range for each chance that is
  certain to hold it. The ends are at most a few trillionths apart.

In `cargo run --example which_group`, a bird with a bill of 42 mm is tall with
probability 26.0%, and 61.2% if it lives in the south.

If two groups have the same noise, `which` is logistic regression: the logarithm of the
odds is a straight line in the numbers.

Numbers cannot change the chances of a finite value inside these arrows, so a threshold
is not one of them; that is what the next ones are for. Groups are not learned from cases without labels, and a `Sketch`
only takes finite arrows.

## Reading a small neural network

A `Regions` arrow has no chance in it. Flat cuts divide its input into regions, and in
each region the result is a plain linear formula. Decision trees are of this kind, and so
are networks of `max(0, x)` units, so `Regions::network` can write down all that a small
network does. Then there are exact answers about all inputs at once:

| the question | the call | the answer |
|---|---|---|
| How high can the output go? | `highest(name, &limits)` | the limit, where it is, and a proof for each region |
| Can it ever say this? | `can(answer, &limits)` | an input for which it does, or none |
| Are these two the same? | `differ(&other, &limits)` | an input for which they differ, or none |

`cargo run --example read_a_network` has two networks for a light with two switches. They
agree on all four settings of the switches, but not in between:

```text
No. At (1/4, 1/2) the first gives 3/4 and the second 1/4.
```

The number of regions grows fast. On a laptop (Ryzen 9 5900HS), 16 units on 2 inputs give 137
regions in about 2 seconds, and 8 units on 8 inputs give 256 in about 13. At most 20,000
are allowed. Noise cannot pass through a cut yet.

## Training a small network

`Network::learn` finds the weights from examples and gives a network that can be read as
above. Searching for weights is guesswork, and there may always be a better network. But
the library works out what can be known exactly around that:

- **The error of the result**, in fractions, after rounding the weights to simple ones.
- **A floor that no model of any kind can go below**, because the same inputs came with
  different outcomes. A network that reaches it is proved best.
- **The best straight line**, to see whether the network was worth it.

`cargo run --release --example train_a_network` trains on the two switches:

```text
  units  error  proved best  starts that got there
  1      1/6    false        0 of 40
  2      0      true         6 of 40
  3      0      true         15 of 40
  4      0      true         19 of 40
```

Most starts get stuck, so it takes many of them. And proved best on the examples does not
mean that there is one answer. Trained from 30 seeds, 2 units come out perfect every time,
but as two different functions: with both switches halfway, 25 say 0 and 5 say 1. The
examples do not decide that.

**A network with enough units also learns what is only luck.** Keep some cases apart, and
compare it on them with something plain, like an average. That can come out against the
network, and choosing the number of units on a few cases can go wrong as well.

This is for small networks: at most 400 weights. With 168 cases, 2 inputs and 40 starts,
6 units take about 2 seconds on a laptop.

### What is learned first

`cargo run --release --example what_is_learned_first` writes down the chances of 256 cases,
made of patterns of one, two and three variables, each in a strong and a weak version. It
then trains small networks on them and measures all patterns along the way. This is the
training step at which half of a pattern is there, in the middle one of 20 random starts:

| | strong | weak |
|---|---|---|
| one variable | 3 | 2 |
| two | 18 | 26 |
| three | 116 | 217 |

Simple comes before strong: the weak pair is ahead of the strong pattern of three in 19 of
20 starts, and in at least 18 of 20 in each of seven other settings, one of which makes the
threes eight times as strong as the pairs. On the way, the networks tell apart most cases
that are equally likely in truth, and later merge them again. (Trained on only 5,000 drawn
cases they mostly stay apart, because luck makes them differ.) So this is not learning to
tell more and more apart: patterns are added one after another.

This is one small made-up world, and it says nothing yet about large networks.

## What would happen if

A `Diagram` keeps its arrows apart instead of multiplying them out, so one of them
can be replaced. That is the difference between seeing and doing: `conditional`
looks at the cases where a variable had some value, `set` gives it that value.

In `cargo run --example does_it_work`, a drug helps everyone but goes mostly to
severe cases, so those who took it recover less often. The recovery rate rises by
3/20 if everybody takes it instead of nobody, and what the data can say about that
depends on what was recorded:

| the data | the gain |
|---|---|
| severity was recorded: `adjustment` finds that this is enough, `adjust` uses it | exactly 3/20 |
| it was not | between -447/800 and 353/800 |
| it was not, but a lottery offered the drug: an instrument | between -33/100 and 27/100 |

`bounds` gives such a range together with two models, one for each end. Both
produce exactly the same data, which is why no method can do better without
assuming more. If the instrument cannot be a valid one, it says so, with the
combination of the data that gives it away.

### How large a diagram can be

The size of a diagram matters less than how tangled it is. `joint` and `given` never write
out the whole distribution: they leave out what cannot affect the answer, and
add up the rest one variable at a time, in the best order that a few simple rules find.
The answers are exact fractions all the same. `cargo run --release --example how_large`
asks for the chance of the last variable:

| yes/no variables | the largest table needed | time |
|---|---|---|
| a chain of 1,000 | 4 | 0.1 s |
| a grid of 100 by 10 | 2,048 | 1.1 s |
| a grid of 16 by 16 | 131,072 | 0.2 s |
| a grid of 24 by 24 | 33,554,432 | refused, as the limit is a million |
| the same, asking what follows once its end is known | 2 | under 0.01 s |

In the last row, the one known value cuts the whole grid off from the question. A question
that is too large is refused before any arithmetic is done.

`separated` reads independence off the shape of a diagram. `adjustment` uses the
back-door criterion, so `None` means that adjusting will not do, not that the
effect cannot be found in another way.

`adjust` and `bounds` take the data to be the true distribution. For counts from a
sample, use `adjusted_effect` and `effect_bounds` below.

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

In `cargo run --release --example how_sure`, the drug from above gains 15 points:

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

## Classes of models

A `ModelClass` is a shape: which variables there are, and what each is made from.
Naive Bayes, Markov chains of a given length and Bayesian networks are all of this
kind. The arrows are what training chooses.

- `fit` chooses the arrows under which the data are likeliest, by reading off each
  variable given its causes.
- `contains` says whether one class can produce everything another can. If so,
  `express` translates any model without changing its distribution. If not, the
  answer is a rule that the first class always obeys, and a model of the second
  that breaks it.
- `equivalent` says whether two shapes are the same class.

`cargo run --example same_model` compares three stories about exercise, sleep and
mood. Exercise -> sleep -> mood and exercise <- sleep -> mood turn out to be the
same class: looking cannot tell them apart, but making everyone exercise could.

### How far off, and where

`fit` finds the nearest model of a class. `gap` says how near that is, and where the
distance comes from: one part for each thing that the class takes for granted.
`cargo run --example where_it_fails` tries three shapes on made-up data, in which exercise
helps sleep, and both help the mood:

```text
no links: 0.1685 bits from the data
  0.0693 bits against: sleep and exercise are independent
  0.0582 bits against: mood and sleep are independent given exercise
  0.0410 bits against: mood and exercise are independent

exercise -> sleep -> mood: 0.0160 bits from the data
  0.0160 bits against: mood and exercise are independent given sleep

all links: 0.0000 bits from the data
```

The distance is the relative entropy: how much each draw counts against the model, on
average. It has logarithms in it, but `Bits` keeps them as they are, so sums and
comparisons are exact.

- The parts always add up to the distance. How it is shared out depends on the order of the
  variables.
- Here the way from the data to the chain and on to no links is exactly as long as the
  direct way, as in the theorem of Pythagoras. That holds if any two causes of a variable
  are linked themselves, and no arrow is shared. Otherwise it can fail.
- `Change::bits` gives the distance between any two distributions. Seen through an arrow, it
  never grows.
- In a sample, a gap is seldom exactly 0, even if the class is right.

`test` says whether a gap is more than luck. If two variables are independent among cases
that are alike in some others, shuffling one of them among those cases changes nothing. So
it shuffles, and counts how often luck gives at least the gap that was seen.
`cargo run --release --example more_than_luck` draws days from the same made-up world, and
looks at the link that exercise -> sleep -> mood leaves out:

| days | gap | luck gives that | ruled out |
|---|---|---|---|
| 50 | 0.0343 bits | 35% of the time | no |
| 500 | 0.0085 bits | 5% of the time | borderline |
| 5,000 | 0.0066 bits | 0.01% of the time, the least that 9,999 shuffles can say | yes |

- `Independence::cases` says in which cases a link shows, as for the kidney stones above.
- The promise holds for samples of any size: with a limit of 1 in 20, something true is ruled
  out in at most 1 of 20 samples. `ruled_out` keeps to that for all parts of a class together.
- It asks about one link at a time, and so it sees far smaller effects than `Candidates`, which
  judges all shapes at once. It does not say what shape an effect has.
- **Count each person once.** Many draws from the same person are not independent, and then
  luck looks rarer than it is.
- Whether one arrow serves in several places is not tested.

### How much data it takes

A richer model is closer to the truth, but there is more to learn. `shortfall` gives both
sides, if the truth is known: what the shape misses, and what is lost by learning from so
few draws. It is a sum over all samples, not a simulation. For the same made-up world, in
`cargo run --release --example how_much_data`:

| days | no links | exercise -> sleep -> mood | all links |
|---|---|---|---|
| 10 | 0.3767 | **0.3229** | 0.3366 |
| 30 | 0.2395 | **0.1352** | 0.1560 |
| 100 | 0.1900 | 0.0522 | **0.0511** |
| 1,000 | 0.1706 | 0.0196 | **0.0051** |

With 30 days, the chain predicts better than the true shape, although it lacks a real link.

`unseen` needs only a sample. It leaves out each draw in turn, learns from the others, and
says how many bits the one left out takes. On average that is exactly what a new draw takes.

- **Picking the smallest is not always best.** Each number is fair, but with few draws they
  are noisy, and the smallest can be so by luck. With 30 days, it picks the chain in about
  half of the samples. On real counts of a rare event, keeping only the links that `test`
  confirmed predicted better while samples were small. With more data, the two did alike.
- It is about new draws from the same population. If the chances change, all of this can fail.
- `shortfall` does not take shared arrows. `unseen` does.

### One rule in many places

Variables can share an arrow. Then there is one rule to learn, from every place it is
used, and it can be carried to a class with more places. That is what a Markov chain
is, and `iprob-train` learns exactly the same numbers. In
`cargo run --example one_rule`:

- `ModelClass::chain` with `learn` finds the rule for tomorrow's weather from records of
  at most six days, and `carry` applies it to a month.
- Three days can be told forwards or backwards. With a rule of its own for each step,
  that is the same class, and no record can say which way time runs. With one rule for
  all steps the classes differ, and records can, unless the chain has settled into a
  state that looks the same both ways.

With shared arrows there is no complete test for whether one class contains another.
A yes or a no is still proved, but the answer can also be `Unsettled`.

### What nobody sees

`hide` makes variables of a class invisible. `HiddenClass::mixture` has a hidden group
behind the data, `HiddenClass::markov` a chain of hidden states behind a sequence.

- `learn` searches from several starting points. It may miss the best model, so it
  also reports a score that no model of any kind can pass.
- `meaning` says whether the chances of what is seen settle what a hidden variable
  means. If not, it gives a second model with exactly the same chances. If so, it has
  checked Kruskal's condition, which proves that there is none. For most hidden Markov
  models it answers `Unsettled`.
- `given` infers the hidden values of one case, in exact fractions.

In `cargo run --release --example hidden_groups`, two diseases are found from three
signs of illness, and the signs settle them. With only two of the signs, another pair
of diseases, as common as 46% and 54% instead of 30% and 70%, fits every record just
as well.

**Does something hidden help to predict, or does it only fit this sample better?** `gap` and
`unseen` work here too, and can be compared with those of classes without anything hidden.
`cargo run --release --example does_hiding_help` asks it twice, in bits:

| | 300 made-up patients, two hidden diseases | | the kidney stones | |
|---|---|---|---|---|
| | distance | new draw | distance | new draw |
| no links | 0.4496 | 4.7228 | 0.2416 | 2.7221 |
| treatment <- stones -> result | | | 0.0036 | **2.4882** |
| all links | 0.0000 | 4.4001 | 0.0000 | 2.4888 |
| 2 hidden groups | 0.0511 | **4.3535** | 0.0036 | 2.4904 |
| 3 hidden groups | 0.0365 | 4.3826 | 0.0000 | 2.4889 |

For the made-up patients, two groups predict best, although other models are nearer to the
sample. For the kidney stones, hidden groups do no better than the size, which was seen.

- **The distance is an upper limit.** The search may have missed a nearer model, so a
  distance above 0 does not show that the class fails. It is not split into parts either.
- `unseen` searches again for each different draw that it leaves out. With too few starts it
  can be off, so try another seed.
- Shuffling cannot say whether a gap is more than luck here, as it needs to know who is alike.
  `check` can, but not exactly.

Learning uses decimals, unlike the rest, and the model it returns is rounded to
fractions of about a millionth. The score is that of the rounded model.

### A formula instead of a table

A table has a row for every combination of inputs, a million for twenty yes/no
questions. A `Logistic` arrow gives each input a weight and adds them up, so it needs
21 numbers, and its inputs can also be numbers.

- `Logistic::fit` finds the best weights, together with a ceiling that no other weights
  can pass. It also says when there are no best ones, because larger is always better.
- `working` lists what each input adds for one case.
- `arrow` writes out the table when it is small enough, to go into a `Diagram`.
- `interaction` tests exactly whether a table can be given by weights at all. Naive
  Bayes turned round always can.

`cargo run --example cold_launch` learns from the 23 shuttle flights before the
Challenger accident how damage to the seals depends on the temperature, and finds the
published weights. It ends with a light on two switches, on when exactly one is up. The
best weights only toss a coin there, and that is proved.

The weights are decimals, and the ceiling holds up to their rounding. There are no
intervals for the weights yet. Neural networks stack such arrows, which removes that
limit but also the ceiling. They are not covered yet.

### What depends on what

These pieces are enough to explore a table that you know nothing about. `learn_counts`
learns a small class from counts, and `score_counts` says how well it predicts other
counts. A column depends on another if knowing that one makes the score better.

`cargo run --example what_depends_on_what` does this for the made-up sales of some coffee
shops, over two months:

```text
         made from      1st alone     1st     2nd  2nd at best
shop                        1.585   1.585   1.585        1.585
weather  shop               0.997   0.951   0.951        0.951
card     shop               0.997   0.636   0.636        0.636
drink    weather            0.984   0.587   0.587        0.587
offer    weather            0.998   0.604   1.364        0.989  <- another rule now
cake     offer, drink       0.996   0.815   0.718        0.718
```

The numbers are bits for each sale, and less is better. The columns in `made from` are
those that the data were made with. In the second month the tills gave out offers by
another rule, and what was learned in the first is worse than knowing nothing.

It is a search in steps, for columns in a given order. It can miss columns that only help
together, and what predicts something need not cause it.

## Reading a formula

`read` takes a model written as a formula and the variables there are, and says what it
means before any data come in: `read("click ~ site", &variables)`.

```mermaid
graph LR
  v0["site"]
  v1(["weights"])
  v2["click"]
  v0 --> v2
  v1 --> v2
```

`describe` lists the arrows, what is taken to be independent, what else is assumed, and how
the model is put together and fitted, in terms of arrows. `mermaid` gives the drawing, and
`fit` the numbers. If there is a variable `device` that the formula leaves out, one line is

```text
click and device are independent given site and weights.
```

Leaving something out is a claim. These lines are worked out from the diagram, not written
down for each kind of formula, so the same formula always gets the same reading.

| formula | outcome | the model |
|---|---|---|
| `y ~ x + z` | a number, from numbers | linear regression |
| `y ~ x + z` | a choice, from numbers and choices | logistic regression |
| `y ~ (1 \| group)` | one of two | partial pooling |

That is all it reads so far. Anything else is refused with a reason, such as `x * z`,
`x + (1 | group)`, and groups of numbers. A reading says what a model assumes, not whether
that is true, and its arrows are not causes.

`cargo run --example read_a_formula` reads three formulas, and then shows data in which the
line above is wrong.

## Using it

Both crates are libraries, and each has a program that reads JSON:

```sh
cargo run --release -p iprob -- case.json
cargo run --release -p iprob-train -- crates/iprob-train/fixtures/linear.json
```

The formats are in [docs/iprob-json.md](docs/iprob-json.md) and
[docs/iprob-train-json.md](docs/iprob-train-json.md).

## On an ordinary computer

Running well on consumer hardware is a goal. This is the starting point, on a
laptop with a Ryzen 9 5900HS (8 cores) and 16 GB, from `cargo bench -p
iprob-train --bench laptop` on 28 December 2026. One run, so small differences
mean nothing.

| | size | time | peak memory |
|---|---|---|---|
| linear regression | 10,000 x 10 | 0.8 s | 31 MB |
| linear regression | 1,000 x 50 | 0.7 s | 14 MB |
| ridge, 4 lambdas | 10,000 x 10 | 3.1 s | 31 MB |
| ridge, 4 lambdas | 1,000 x 50 | 6.9 s | 15 MB |
| naive Bayes | 100,000 x 20 | 0.1 s | 267 MB |
| Markov chain, 50 states | 10,000 sequences of 30 | 1.3 s | 938 MB |
| decision tree, depth 8 | 10,000 x 10 | 0.1 s | 31 MB |
| decision tree, depth 8 | 100,000 x 10 | over 10 s | |
| sampling, 1 thread | | 370 million draws/s | 3 MB |
| sampling, 16 threads | | 2.8 billion draws/s | 3 MB |

## Tests

`cargo test`. Besides the unit tests, answers are compared with frozen ones from
independent implementations, including very large numbers, ties and broken input.

## License

[MIT](LICENSE): use it for anything, as long as the copyright notice stays with it.
