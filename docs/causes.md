# Causes and effects

[Back to the front page](../README.md)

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
sample, use `adjusted_effect` and `effect_bounds`, in [What a sample can tell](samples.md).
