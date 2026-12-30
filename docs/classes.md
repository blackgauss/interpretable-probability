# Classes of models

[Back to the front page](../README.md)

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

## How far off, and where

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

- `Independence::cases` says in which cases a link shows, as for the kidney stones on the
  [front page](../README.md).
- The promise holds for samples of any size: with a limit of 1 in 20, something true is ruled
  out in at most 1 of 20 samples. `ruled_out` keeps to that for all parts of a class together.
- It asks about one link at a time, and so it sees far smaller effects than `Candidates`, which
  judges all shapes at once. It does not say what shape an effect has.
- **Count each person once.** Many draws from the same person are not independent, and then
  luck looks rarer than it is.
- Whether one arrow serves in several places is not tested.

## How much data it takes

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

## One rule in many places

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

## What nobody sees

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

**Does something hidden help to predict, or does it only fit this sample better?** `gap` works
here too. For new draws, give `predict` to the free function `unseen`, with counts whose source is
a single point, as `Counts::drawn` makes them. Then all variables of a draw count, and the result
can be compared with `ModelClass::unseen`.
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

Here, half a draw is added to every count (`extra`), also in the hidden groups. On the front page
nothing is added, and there two groups come out ahead of the model with all links. The
difference between them is small enough to depend on that.

- **The distance is an upper limit.** The search may have missed a nearer model, so a
  distance above 0 does not show that the class fails. It is not split into parts either.
- `unseen` learns, and so searches, again for each different draw that it leaves out. With too few starts it
  can be off, so try another seed.
- Shuffling cannot say whether a gap is more than luck here, as it needs to know who is alike.
  `check` can, but not exactly.

Learning uses decimals, unlike the rest, and the model it returns is rounded to
fractions of about a millionth. The score is that of the rounded model.

## How fast to forget

A rate that changes is a hidden state: one arrow moves it overnight, another gives what you see.
Each day, what you believe goes through the first arrow, and then Bayes' rule adds the day. So
there is no window to choose. How much old days count follows from how you think the world moves.

In `cargo run --release --example how_fast_to_forget`, about 4 of 20 visitors to a shop buy
something each day, and from day 9 on about 12. The rate you believe in, under three assumptions:

| day | buyers | it stands still | it drifts | it jumps now and then |
|---|---|---|---|---|
| 8 | 4 | 20% | 21% | 20% |
| 9 | 12 | 25% | 31% | 56% |
| 12 | 12 | 33% | 47% | 60% |

With normal noise, standing still makes all days count the same, and one speed of drifting halves
the weight of each day before: 1/2, 1/4, 1/8. So the usual fading average is a model of a drifting
world. If the world jumps, there are no fixed weights: old days count until something breaks.

**The days can say which it is.** Bits to tell the next day, on 200 made-up histories of 60 days:

| the rate really | "stands still" | "drifts" | "jumps" | last 7 days | last 20 days |
|---|---|---|---|---|---|
| stands still | **2.936** | 3.020 | 2.990 | 2.994 | 2.949 |
| drifts | 3.615 | **3.156** | 3.225 | 3.205 | 3.373 |
| jumps | 5.690 | 3.779 | **3.214** | 4.056 | 4.994 |

The right assumption wins each time, and the last column shows what a long window costs when things
change. But something still has to stand still: here, the rule for how the rate moves.

This uses `HiddenClass::markov` with `score`, and `reweigh` for each day. `Gauss` gives the weights.

## A formula instead of a table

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
intervals for the weights yet. [Neural networks](numbers.md) can do more than such an arrow, but
have no such ceiling.

## What depends on what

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
