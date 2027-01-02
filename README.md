# Interpretable probability

**iprob** is a Rust workspace for asking questions about finite probability models. Start with counts or specify a model yourself. Compute what a measurement tells you, compare decisions and trace a prediction back to the observations behind it.

Choose it when the difference between two answers matters enough to inspect the arithmetic. For a single descriptive statistic, a spreadsheet is simpler. For large dense arrays or general deep learning, use a dedicated numerical library. Exact fractions can grow expensive, and a small description can still have an enormous joint distribution.

**0.1.0 source preview** · [Compatibility and limits](docs/release/support.md) · [Changes](CHANGELOG.md) · [MIT](LICENSE)

## First answer

Use a recent stable Rust toolchain with Cargo. From the unpacked source root, fetch dependencies once, then run the independent consumer offline. No Python, GPU, external data or account is needed.

```sh
cargo fetch --locked
cargo fetch --locked --manifest-path examples/tour/Cargo.toml
cargo run --offline --locked --release --manifest-path examples/tour/Cargo.toml -- decision
```

```text
Fault given light = 2/3. Accuracy 4/5 -> 22/25. Copy gain = 0.
```

Of 24 parts that lit the lamp, 16 were faulty. Reading the lamp improves the chance of a correct decision by eight percentage points. Copying that same reading adds nothing. [Check the arithmetic and follow it into the compiler](docs/first-principles.md).

To use the library in a separate Rust project, give Cargo the path to the unpacked core crate. Keep the source tree together. The example assumes a sibling folder named `iprob`.

```toml
[dependencies]
iprob = { path = "../iprob/crates/iprob" }
```

## Choose a question

| Question | Working starting point |
|---|---|
| What does a fitted model say, and how far off is it? | [A table, five questions](docs/walkthrough.md) · [Write a model](docs/your-own-model.md) |
| Can I trust a prediction about a new person? | [Three runnable examples](docs/tour.md) · [Weighted cohorts](docs/learning/practitioner.md) |
| How do I run this from another language? | [JSON cases](docs/iprob-json.md) · [Training JSON](docs/iprob-train-json.md) · [Optional Python client](python/README.md) |
| How do I connect fitted models? | [Composition, shared draws and posterior queries](docs/composition/README.md) · [Scaling study](docs/composition/scale.md) |
| How do I check a compiled answer? | [Replay a certificate](docs/tour.md#verify-a-small-answer-in-a-large-space) · [Compiler reference](crates/iprob-compiler/README.md) |
| Which crate owns this operation? | [Crate map](docs/release/audit.md) · [Learning architecture](docs/learning/architecture.md) |

For the mathematical background see [arrows](docs/arrows.md), [model classes](docs/classes.md), [samples](docs/samples.md), [causes](docs/causes.md) and [numbers and networks](docs/numbers.md). Generate the local API reference with `cargo doc --locked --workspace --no-deps --open`.

## Further experiments

Explore [table learning](docs/learning/README.md), [clustering](docs/cluster/README.md), [representation selection](docs/evaluation/README.md), [latent structure](crates/iprob-structure/README.md) and [neural training](docs/learning/neural-training.md). Treat research measurements as results for their stated data and budgets. Exact evaluation of a frozen model does not guarantee that its learned structure is true.

[Contribute and verify](CONTRIBUTING.md) · [Maintainer checklist](docs/release/checklist.md)
