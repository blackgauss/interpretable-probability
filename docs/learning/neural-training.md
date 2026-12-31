# Training a neural network in Rust

Choose `Network::learn` for a small problem where simple fractions, a fitted line and an empirical lower bound matter. Choose `iprob::network::Training` for a larger problem with a validation set. Both produce ordinary exact networks when recovery succeeds. Neither guarantees a successful search.

## From observations to an exact model

This example holds out two ranges of inputs. Choose splits before fitting a feature encoder. With repeated subjects or time order use the data package's split report. The trainer accepts unweighted pairs of rational vectors. It has no implicit weight column.

```rust
use iprob::{rat_int, Case};
use iprob::network::{Export, Training};

fn main() -> iprob::Result<()> {
    let rows: Vec<Case> = (-30_i64..=30)
        .map(|x| (vec![rat_int(x)], vec![rat_int(x.abs())]))
        .collect();
    let train = &rows[10..51];
    let validation = &rows[51..];
    let test = &rows[..10];
    let settings = Training { batch: 8, seed: 77, ..Default::default() };
    let fit = settings.fit(&["x"], &["distance"], &[8], train, validation)?;
    let line = settings.fit(&["x"], &["distance"], &[], train, validation)?;
    println!("epoch {}, loss {}, linear comparison {}",
             fit.epoch, fit.history[fit.epoch], line.history[line.epoch]);
    let result = fit.export(train, Export::default())?;
    assert_eq!(result.network.error(train)?, result.error);
    let x = &test[0].0;
    println!("numerical features {:?}", fit.hidden(x, 0)?);
    println!("rational features {:?}", result.network.hidden(x, 0)?);
    println!("exact prediction {:?}", result.network.at(x)?);
    println!("exact test loss {}", result.network.error(test)?);
    Ok(())
}
```

The training mean competes at epoch zero. Ties favor earlier epochs. The example demonstrates a fixed architecture and a separate linear comparison. To select among widths or seeds compare validation losses before accessing test rows. Use `fit_until` to monitor loss or stop after an epoch. Use `predict_batch` for numerical predictions.

## What each number means

- Search runs single-worker Adam in f64 with moments 0.9 and 0.999, epsilon 1e-8, uniform fan-in initialization, zero biases, shuffled row IDs and a zero derivative at the ReLU kink. Loss sums squared errors across outputs and averages across rows. Centering and scaling use only training rows. All outputs share one scale. A constant column uses scale one.
- History records validation in original loss units. The returned model folds preprocessing into its coefficients. A discrepancy larger than 1e-8 times one plus selected loss on validation causes refusal. Large offsets can consume significant digits. Center them exactly upstream. Validation checks cannot guarantee numerical stability at other inputs.
- Export rounds each restored coefficient to a multiple of 2 to the power −bits. Default precision is 16 fractional bits. The network then represents that function exactly. With integer inputs, checked i128 products on a common denominator speed up scoring. Overflow and nonintegral inputs use arbitrary precision. Compare max_drift and changed_signs on the export rows. They are descriptive diagnostics, never guarantees outside those rows.
- Set refit to true to solve the best exact linear head for the fixed rounded features on the supplied rows. This can improve training loss and worsen held-out loss. Only pass training rows. The solver handles dependent columns. Direct residuals cross-check the optimal head loss. The scalable result has no proved_best flag.
- Each export evaluates one candidate. To compare precisions, process them one at a time and keep only the incumbent. Compare rational validation errors directly. Include a separate test split when making this choice.

## Resource limits

Search holds the caller's rational rows, one converted table per split, row indices, history, five parameter buffers and one activation and reverse buffer. Training estimates numeric payload before allocation. Settings cap parameters and buffer bytes. They do not cap process RSS or the caller's rational inputs. Batch size sets update frequency. Rows within a batch share scratch storage.

Export limits parameter visits, fractional precision, head width and arithmetic growth. The default product limit counts rows times parameters. It excludes diagnostics and the head solve. The optional refit holds the last hidden rows and a small dense Gram matrix. A conservative minor bound can refuse a solve before it begins. The reported bit count measures inspected rational components and fixed-point activation numerators and denominators. It excludes solver temporaries. An error returns no replacement approximation. The numerical checkpoint remains usable.

## Compile a bounded question

The existing example bridge saves and reloads an exact fitted network, selects one output on a box and compares direct predictions with both compiler modes. Only the prediction claim is verified. The command emits a standalone JSON proof.

```sh
cargo run --release -p iprob --example compile_exactly -- trained > proof.json
cargo run --release -p iprob --example compile_exactly -- replay proof.json
cargo test -p iprob --example compile_exactly trained::
```

The compiler tests reject an altered prediction and refuse a larger query under a one-operation limit. Training never calls regions. Exact scoring alone supplies no compiler evidence.

## Evidence

Read the [audit](neural-audit.md), [component profile](neural-profile.md), [study and plots](nn-scaling-results.md), [independent replay](neural-verification.md) and [CIFAR patch probe](../../crates/iprob-learning/examples/patch_probe.md). These benchmarks use Rust on CPU. Python is optional for regenerating plots.
