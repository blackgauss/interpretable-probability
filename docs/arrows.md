# Chances, arrows and views

[Back to the front page](../README.md)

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

`cargo run --example monty_hall` is another. Of the models,
only logistic regression can show how it gets to a prediction, with `working`.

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
normal ones and [mixtures of them](numbers.md) are here, and games are not here yet. All
the trained models have been connected to the picture.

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

## Knowing more as you go

In a game of several rounds, what you know grows. That is a `Filtration`: a list of pieces of
information, each telling at least as much as the one before. Three old ideas rest on it:

| the idea | in plain words | the call |
|---|---|---|
| martingale | a fair game: you expect to have later what you have now | `martingale_test` |
| stopping time | a rule for when to quit that uses only what you know by then | `stopping_time` |
| Doob decomposition | any game is a part known a round ahead, plus a fair game | `doob` |

In `cargo run --example when_to_quit`, a fair coin is thrown up to four times, for 1 each:

```text
quit                  end ahead  rounds   gain  a rule you can follow
play all four              5/16       4      0  true
when 1 ahead                5/8    19/8      0  true
after the first loss        1/4    15/8      0  true
at the highest point        5/8   25/16  19/16  false
```

A rule can make it likelier to end ahead, but not change what you gain on average. That is a
theorem, and here it is also checked for every rule there is: all 677 gain exactly 0. Quitting
at the highest point would pay, but nobody knows at the time that it is the highest.

Doubling the stake after each loss does not help either. And at a roulette wheel, `doob` splits
what you have into what the wheel takes, 1/19 of every stake, and luck, which is 0 on average.

All of this is for games with a last round. Without one, and with no limit to what you can owe,
doubling does win.

## Remembering less

How little can you remember and still answer the question? Things can be put in one group if the
answer hardly depends on which of them it was, and what that loses is a number of bits.
`cargo run --release --example what_to_remember` puts together the two groups that cost the least,
again and again. For the kidney stones on the front page:

| groups | bits lost | bits for a new patient | told apart |
|---|---|---|---|
| 4 | 0 | 0.69058 | size and treatment |
| 3 | 0.00056 | **0.68902** | size, and the treatment of small stones |
| 2 | 0.00356 | 0.68976 | size |
| 1 | 0.03413 | 0.71825 | nothing |

So choosing a model and summing up what you know can be the same step. The bits lost are its
`misfit`, and `unseen` says whether the detail was worth keeping. The search for the groups is part
of the model, so it cannot profit from the patient that is left out.

**Losses add up**, if each step sees only the result of the one before. So a long history can be
summed up day by day, with a budget. A machine wears out, and a light warns of it, unreliably:

| days | budget for each day, in bits | groups to remember | unknown today | lost, at most | really lost |
|---|---|---|---|---|---|
| 15 | 0.01 | 5 | 0.55424 | 0.09347 | 0.01421 |
| 15 | 0.001 | 13 | 0.54181 | 0.01091 | 0.00179 |
| 365 | 0.01 | 5 | 0.56633 | 2.94183 | ? |
| 365 | 0.001 | 14 | 0.55272 | 0.31589 | ? |

A year has 2^365 histories, and 14 groups do nearly as well as 41, which leave 0.55136 unknown. The
limit is safe but very cautious for a long time, as old mistakes fade and it still counts them.

**Judge a part by everything it bears on.** If the question is whether two coins differ, forgetting
one seems to lose nothing as long as you look at that coin only. Together with the other, it loses
the whole answer. In the machine, each day is judged by the state of the machine, because all that
comes later depends on the past only through that.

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
`Diagram` is something else: a [causal graph](causes.md).
