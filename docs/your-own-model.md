# Write your own model

[Back to the front page](../README.md)

A model is any function from `Counts` to an `Arrow`. `Counts` say how often each result was seen
for each thing you knew. An `Arrow` gives the chances of each result, for each of them. How your
function gets from one to the other is up to you.

## The simplest one

This model says that nothing you know matters. Everybody gets the same chances:

```rust
use iprob::{check, unseen, Arrow, Counts, Rational, Result, Space};

fn same_for_all(counts: &Counts) -> Result<Arrow> {
    let results = counts.target().size();
    let all: u64 = counts.rows().iter().flatten().sum();
    if all == 0 {
        return Err(iprob::Error::Malformed("no observed results".into()));
    }
    let share = |y: usize| {
        let seen: u64 = counts.rows().iter().map(|row| row[y]).sum();
        Rational::new(seen.into(), all.into())
    };
    let row: Vec<Rational> = (0..results).map(share).collect();
    Arrow::new(counts.source(), counts.target(), &vec![row; counts.source().size()])
}

fn main() -> Result<()> {
    let stones = Space::new("stones", &["small", "large"])?;
    let result = Space::new("result", &["worked", "failed"])?;
    let seen = Counts::new(&stones, &result, &[vec![315, 42], vec![247, 96]])?;

    print!("{}", check(same_for_all, &seen, 999, 1)?.describe());
    println!("A new patient takes {}.", unseen(same_for_all, &seen)?);
    Ok(())
}
```

```text
0.0306 bits from the sample, luck 0.0010
  0.0166 bits, luck 0.0010: small
  0.0140 bits, luck 0.0010: large
A new patient takes 0.7182 bits.
```

`check` says that the model fails by more than luck, and where. With 999 samples, 0.0010 is the
least that can be found.

## One with a setting

A closure can hold on to a setting. This one starts from the rate in each group, and pulls it
towards the rate of everybody, as if each group had `pull` more patients with that rate:

```rust
use iprob::{rat_int, unseen, Arrow, Counts, Rational, Result, Space};

fn pulled(counts: &Counts, pull: i64) -> Result<Arrow> {
    let whole = |n: u64| Rational::from_integer(n.into());
    let all = whole(counts.rows().iter().flatten().sum());
    let share = |y: usize| whole(counts.rows().iter().map(|row| row[y]).sum()) / &all;
    let row = |row: &Vec<u64>| -> Vec<Rational> {
        let size = whole(row.iter().sum()) + rat_int(pull);
        row.iter().enumerate().map(|(y, &n)| (whole(n) + rat_int(pull) * share(y)) / &size).collect()
    };
    let rows: Vec<Vec<Rational>> = counts.rows().iter().map(row).collect();
    Arrow::new(counts.source(), counts.target(), &rows)
}

fn main() -> Result<()> {
    // made up: five small clinics
    let clinic = Space::new("clinic", &["a", "b", "c", "d", "e"])?;
    let result = Space::new("result", &["worked", "failed"])?;
    let rows = [vec![7, 3], vec![5, 4], vec![9, 2], vec![6, 6], vec![8, 3]];
    let seen = Counts::new(&clinic, &result, &rows)?;

    for pull in [1, 10, 100] {
        println!("{pull:>3}: {:.4}", unseen(|counts: &Counts| pulled(counts, pull), &seen)?);
    }
    Ok(())
}
```

```text
  1: 1.0301 bits
 10: 0.9778 bits
100: 0.9547 bits
```

With so few patients, it is best to pull hard: the clinics may hardly differ.

## Compare it with others

The models that come with the library are used in the same way, so they can go in the same list:

| | the function |
|---|---|
| a diagram | `\|c\| class.predict(c, &extra)`, for a `ModelClass` |
| hidden groups | `\|c\| hidden.predict(c, &extra, tries, seed)`, for a `HiddenClass` |
| logistic regression | `\|c\| Logistic::predict(c, price)` |

`cargo run --release --example side_by_side` compares six of them with one that is written there.

There are three questions for any function. `misfit` says how far it is from the draws it learned
from, and a richer model always looks better there. `check` adds where it fails and whether that is
more than luck. `unseen` is the one to compare models with.

For diagrams there is more. `gap` names the missing link, and `test` keeps its promise about luck
exactly. Both are in [Classes of models](classes.md).

## What to watch out for

- **Do not rule anything out.** A chance of 0 for something that then comes up is an error, as no
  number of bits is enough. Adding a little to every count avoids that.
- **Give the same answer for the same counts.** If your model searches, use a fixed seed.
- **Keep the spaces.** The arrow must go from `counts.source()` to `counts.target()`.
- **For `check`, learn the likeliest arrow, or one close to it.** The pulled rates above are not,
  with a large `pull`. Use `unseen` for those.
- **`check` is not exact.** It draws new samples from what was learned, learns from each again, and
  compares. In trials, a right model came out below 5% in 5 to 7 of 100 samples.
- **Passing does not show that a model is right.** With few draws, most models pass.
- **Do not make it up after looking.** A model that is built to fit what a table shows passes too
  easily, and looks too good to `unseen` as well.
- **Count each person once.** All of this needs independent draws.
- If your chances are decimals, `rat_float` turns one into a fraction. Give the last result what
  is left, so that each row adds up to exactly 1.
