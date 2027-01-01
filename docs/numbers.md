# Numbers and networks

[Back to the front page](../README.md)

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

### How far apart two versions of a model are

`differ` says whether two networks are the same. `cargo run --release --example compare_models`
says how far apart they can get, and where. A network with 8 units learns the quality of red
wines from 11 measurements, and then its weights are rounded to fewer bits:

| bits | error on 320 unseen wines | furthest apart on 1,599 wines | on any input in the ranges |
|---|---|---|---|
| 16 | 0.412 | | |
| 8 | 0.412 | 0.009 | between 0.037 and 0.039 |
| 6 | 0.412 | 0.042 | between 0.135 and 0.136 |
| 4 | 0.416 | 0.221 | between 0.760 and 0.762 |

So a test cannot tell the version with 6 bits from the first, but there is an input for which
they are 0.135 apart. The program prints the input for the version with 4 bits. The last column
is proved: the lower number is what comes out at an input that was found, in fractions, and no
input goes above the higher one. The search uses decimals to be fast, with a margin for all that
rounding can do.

This does not list regions, so it goes further than `differ`. On the same laptop each row takes
less than a tenth of a second, and versions of a network with 16 units about a fifth of a second,
or with 24 units one and a half. The search uses all processors, and gives the same answer on any
number of them. The work still grows fast with the size. With 32 units, or two layers of 16, the
two numbers were still apart after 10,000 steps in each direction: 1.09 and 1.20 for 32 units with
4 bits, and 1.53 and 2.33 for the two layers. They hold then too, but say less. Two networks that
were trained apart take much longer than two versions of one. The ranges also allow inputs that
make no sense, like a wine that nobody could make.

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
