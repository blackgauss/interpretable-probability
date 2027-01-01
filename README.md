# Interpretable probability

[Train a neural network](docs/learning/neural-training.md) · [Scaling measurements](docs/learning/nn-scaling-results.md)

[Learn from a table](docs/learning/README.md) · [Native results and limitations](docs/learning/report.md)

[Discover clusters](docs/cluster/README.md) · [Geometry and limitations](docs/cluster/report.md)
[Compare representations](docs/evaluation/README.md) · [Held-out results and compiler checks](docs/evaluation/report.md)


Probability, statistics and machine learning are usually taught and programmed as separate
things. Here they are one: **a model is a function that turns counts into an arrow**, and every
such model can be asked the same five questions.

- What can it say?
- Which version of it is nearest to the data?
- How far off is it, and where?
- Is that more than luck?
- How well will it predict something new?

An *arrow* gives, for each thing you may know, the chances of what follows. The mathematics is
established. The point here is to make it something you can run, in Rust, on an ordinary computer.
Most answers are exact fractions, and those that are not say so.

## Try it

A study compared two treatments for kidney stones, A and B, in 700 patients. Can logistic
regression describe for whom they worked?

```rust
use iprob::{check, unseen, Counts, Logistic, Result, Space};

fn main() -> Result<()> {
    let stones = Space::new("stones", &["small", "large"])?;
    let treatment = Space::new("treatment", &["A", "B"])?;
    let result = Space::new("result", &["worked", "failed"])?;
    // small stones with A and with B, then large stones
    let patients = [vec![81, 6], vec![234, 36], vec![192, 71], vec![55, 25]];
    let seen = Counts::new(&stones.times(&treatment), &result, &patients)?;

    let model = |counts: &Counts| Logistic::predict(counts, 0.0);
    print!("{}", check(model, &seen, 999, 1)?.describe());
    println!("A new patient takes {}.", unseen(model, &seen)?);
    Ok(())
}
```

```text
0.0010 bits from the sample, luck 0.3160
  0.0006 bits, luck 0.3060: small, A
  0.0002 bits, luck 0.3230: large, B
  0.0001 bits, luck 0.3270: small, B
  0.0001 bits, luck 0.3210: large, A
A new patient takes 0.6892 bits.
```

It is a little off, but luck alone gives as much in about a third of samples, so nothing here
speaks against it. The last line says how hard it is to predict a patient that the model has not
seen. Less is better, and it only means something next to other numbers:

| what you know | bits for a new patient |
|---|---|
| nothing, as for a coin flip | 1 |
| that 80% of all treatments worked | 0.7182 |
| the size, the treatment and this model | 0.6892 |

So the model fits well, and yet it saves only 4% compared with the overall rate. Size and treatment
do not say much about how it will go for a single patient.

To use the library, add this to your `Cargo.toml`. It is not on crates.io yet.

```toml
[dependencies]
iprob = { git = "https://github.com/blackgauss/interpretable-probability" }
```

## The whole idea in one picture

```mermaid
flowchart TB
    space["<b>Space</b><br/>what can happen"]
    counts["<b>Counts</b><br/>how often it was seen"]
    model(["<b>A model</b><br/>any function that turns<br/>counts into an arrow"])
    arrow["<b>Arrow</b><br/>for each thing you know,<br/>the chances of what follows"]
    questions["<b>The five questions</b><br/>what can it say?<br/>which version is nearest?<br/>how far off, and where?<br/>is that more than luck?<br/>how well does it predict?"]
    more["<b>More arrows</b><br/>one after another,<br/>side by side,<br/>or backwards (Bayes' rule)"]
    known["<b>Information</b> and <b>Quantity</b><br/>what can be told apart,<br/>and numbers to ask about"]
    guess["<b>Best guesses</b><br/>the mean given what<br/>you know, regression,<br/>fair games"]

    space --> counts
    space --> known
    counts -->|go into| model
    model -->|gives| arrow
    counts --> questions
    arrow --> questions
    arrow --> more
    arrow --> guess
    known --> guess
```

A distribution is an arrow too, from a space with a single point: there is nothing to know yet. So
it is also what a measure is here, and what Bayes' rule starts from.

| you may know it as | here it is |
|---|---|
| a probability distribution | an arrow from a single point |
| a function | an arrow without chance |
| an experiment, a likelihood | an arrow from what is true to what is seen |
| a classifier | an arrow from what you know to the label |
| a causal diagram, a Bayesian network | several arrows put together |
| training | the function from counts to an arrow |

[Chances, arrows and views](docs/arrows.md) goes through it step by step.

## Any kind of model

As a model is only a function, very different ones can be put side by side.
`cargo run --release --example side_by_side` does that for the same patients:

| | how far off, in bits | luck gives as much | a new patient, in bits |
|---|---|---|---|
| a diagram: nothing matters | 0.03413 | 0.1% | 0.71825 |
| a diagram: only the treatment matters | 0.03175 | 0.1% | 0.71795 |
| a diagram: only the size matters | 0.00356 | 18% | 0.68976 |
| a diagram: both matter | 0.00000 | 100% | 0.69058 |
| logistic regression on both | 0.00104 | 32% | **0.68920** |
| 2 hidden groups | 0.00356 | 8% | 0.68976 |

No counts are added to those that were seen. The models without the size fail by more than luck. Logistic regression predicts best: it lets both
matter, but has less to learn than the full table. The differences between the best ones are small,
and could be luck.

**[Write your own model](docs/your-own-model.md)** shows how to add one in a few lines.

## One table, five questions

There is a trap in those patients. A worked for 78% of those who got it, and B for 83%. But A worked
more often for small stones, 93% against 87%, and also for large ones, 73% against 69%. It looks
worse overall because it was mostly given to patients with large stones, which are harder to treat.

`cargo run --release --example kidney_stones` takes the model in which the size decides both the
treatment and the result, and the treatment does nothing: treatment <- stones -> result.

| | in this library | the answer |
|---|---|---|
| What can it say? | `ModelClass` | result and treatment are independent, given the size |
| Which version is nearest? | `fit` | the rates that were seen, for each arrow |
| How far off is it, and where? | `gap`, `cases` | 0.0036 bits, 84% of that for small stones |
| Is that more than luck? | `test` | it need not be: luck gives as much in 19 of 100 shuffles |
| How well will it predict? | `unseen`, `shortfall` | about as well as the model with all links |

`gap` and `unseen` of a `ModelClass` count all variables, and the functions `misfit` and `unseen`
above only the result. So their numbers are not comparable.

A model without the size is 0.2392 bits off, and luck does not explain that. So the size matters a
lot, and 700 patients are too few to be sure that A is better.

If all of them had been given the same treatment, A would have worked for 83.3% and B for 77.9%
(`adjust`). That is right only if nothing else both decided who got what and mattered for the
result, which the table cannot show. And the range that the sample allows is wide, from 14 points
worse to 23.5 points better (`adjusted_effect`, which is cautious).

The data are from Charig and others (British Medical Journal, 1986), split by size as in Julious
and Mullee, "Confounding and Simpson's paradox" (BMJ, 1994).

## What else is here

| page | what it is about |
|---|---|
| [Write your own model](docs/your-own-model.md) | functions from counts to arrows, and what to watch out for |
| [Chances, arrows and views](docs/arrows.md) | Bayes' rule, tests and conditional means as arrows, answers with their working, and drawings that commute |
| [Classes of models](docs/classes.md) | which models are the same, where one fails, how much data it takes, hidden variables, rates that change, logistic regression, formulas |
| [Causes and effects](docs/causes.md) | what would happen if, and what data cannot settle |
| [What a sample can tell](docs/samples.md) | intervals and tests that hold for any sample size, small groups, and which models are left |
| [Numbers and networks](docs/numbers.md) | regression and Kalman filters in fractions, groups with normal noise, and small neural networks read and trained |
| [On an ordinary computer](docs/performance.md) | times and memory on a laptop |

There are 47 programs in [crates/iprob/examples](crates/iprob/examples), and the pages say what each
one shows. Run one with `cargo run --release --example` and its name.

There are nine crates. **`iprob`** is all of the above, and a fast sampling engine that reports its
own error. **`iprob-train`** trains linear regression, ridge, naive Bayes, Markov chains and decision trees in exact fractions, so that the same request
always gives the same bytes. **`iprob-symmetry`** finds which points of a small graph or table can change places,
checks every such exchange, and joins the points that are the same. Six more learn from data:

| Crate | What it does |
|---|---|
| [`iprob-data`](crates/iprob-data/README.md) | holds a table of observations, and how it was prepared for training |
| [`iprob-learning`](crates/iprob-learning/README.md) | learns groups of rows with regression trees in fractions |
| [`iprob-tabular`](crates/iprob-tabular) | trains a predictor on a table, and shows what its answers rest on |
| [`iprob-clustering`](crates/iprob-clustering/README.md) | groups points by their neighbors, at several scales |
| [`iprob-structure`](crates/iprob-structure/README.md) | searches for diagrams that explain yes-or-no measurements |
| [`iprob-compiler`](crates/iprob-compiler/README.md) | answers questions about a learned diagram exactly, within a limit on the work |

`iprob` and `iprob-train` also have a program that reads JSON:

```sh
cargo run --release -p iprob -- case.json
cargo run --release -p iprob-train -- crates/iprob-train/fixtures/linear.json
```

The formats are in [docs/iprob-json.md](docs/iprob-json.md) and
[docs/iprob-train-json.md](docs/iprob-train-json.md).

## What it is not

- **Not for large data with many columns.** Tables are mostly stored whole, and an arrow may hold at most
  a million numbers.
- **Not for any distribution.** Values come from finite lists, or are numbers with normal noise.
  The five questions are for finite lists. Models of numbers have tools of their own.
- **Not a judge of what you do not measure.** Every promise about luck needs independent draws,
  and every answer about causes needs the right diagram.

## Tests

`cargo test`. Besides the unit tests, answers are compared with frozen ones from
independent implementations, including very large numbers, ties and broken input.

## License

[MIT](LICENSE): use it for anything, as long as the copyright notice stays with it.
