# Learning from a table

[Counts and rare decisions](practitioner.md) · [Foundations report](foundations.md) · [Rust cohort](../../crates/iprob-tabular/examples/cohort.rs) · [Partitions and decisions](../../crates/iprob-learning/examples/decisions.md)

[Original results and boundaries](report.md) · [Architecture](architecture.md) · [Benchmark](../../benchmarks/learning/RESULTS.md) · [Interactive wine model](../../benchmarks/empirical/wine.html)

[Native structure learning](../../crates/iprob-structure/README.md) · [Compiled questions](../../crates/iprob-compiler/README.md) · [Structure discovery benchmarks](../../benchmarks/structure/README.md)

Start with one fitted tree when you want a short explanation. Try several feature subsets for better prediction. Both models return the training evidence behind their answers.

## Run locally

Use a current stable Rust toolchain and Python 3.10 or newer. Run from the workspace root. The Python package uses the native executable on PATH. Set IPROB_TABULAR to its absolute path to override discovery.

```sh
cargo install --locked --path crates/iprob-tabular
python -m pip install ./python
python -I python/test_client.py
```

For development without installation, run `cargo build --release -p iprob-tabular`, add `target/release` to PATH and `python` to PYTHONPATH.

## Your first classifier

```python
import iprob

train = [
    {"size": 1, "shape": "round",  "outcome": "no"},
    {"size": 2, "shape": "round",  "outcome": "no"},
    {"size": 4, "shape": "square", "outcome": "yes"},
    {"size": 5, "shape": "round",  "outcome": "yes"},
]
model = iprob.classifier(min_leaf=1).fit(train, "outcome")
row = {"size": 4, "shape": "oval"}
assert model.predict(row) == ["yes"]
print(model.classes_, model.predict_proba(row))
print(model.describe(row))
print(model.explain(row)["evidence"]["components"][0]["rows"])
print(model.value_of_information(train, "size"))
print(model.simplified(0).predict_exact(row))
```

The learned split is at size 3. Both matching rows have label yes. The estimate is 1 for this tiny empirical group, with no guarantee of future certainty. The zero-depth tree pools all four rows and returns 1/2 for each class. Under the model's predicted laws and this four-row reference population, observing size increases the best achievable expected classification accuracy by 1/2 over observing nothing. This calculation compares decisions under a specified distribution. It does not establish an effect of changing size. A unique identifier may appear valuable on a small reference table. Use a separate representative population and meaningful observables.

## Real tables and splits

Use CSV paths, records or DataFrames. CSV files require a header and comma separators. Empty cells denote missing observations. Pass fully specified features at prediction time. New levels have all-zero category indicators and produce a warning in the CLI and Python. Use strict=True to reject them. A column inferred numeric rejects new nonnumeric text. Missing cells unseen during fitting are rejected. Preserve decimal spelling with CSV strings for exact input. See [data semantics](../../crates/iprob-data/README.md).

```python
rows = iprob.read_csv("subjects.csv")
parts = iprob.split(rows, train=12, validation=3, group="subject", seed=71)
def subset(name):
    return [{k:v for k,v in rows[i].items() if k != "subject"} for i in parts[name]]

model = iprob.classifier(trees=6, depth=5, min_leaf=12, prior=4,
                         tolerance="0.01").fit(
    subset("train"), "activity", validation=subset("validation"))
predictions = model.predict(subset("test"))
model.save("activity.json")
assert iprob.load("activity.json").predict(subset("test")) == predictions
```

This example requires at least 16 distinct subjects. Counts refer to blocks. Use `time="timestamp"` for chronological blocks of equal numeric times. If neither option is supplied, blocks are shuffled rows. Remove IDs, post-outcome features and any other leakage yourself. Evidence indices refer to positions in the fitting subset. Map them back with `parts["train"][index]`. Training and validation targets must be present and all validation classes must occur in training.

Class names are strings in lexical order. A tied maximum predicts the first class. Use `predict_exact` for Fraction rows, `representations()` for the actual trees and `learning_history()` for exact validation losses by depth starting at zero. Train regression with `iprob.regressor().fit(rows, "price")`. The default fit is one depth-five tree with at least five rows per leaf. There is no implicit holdout. The CLI and Python client refuse to overwrite model files.

## Command line

```sh
iprob-tabular fit train.csv activity activity.json --validation val.csv --trees 6 --depth 5 --min-leaf 12 --prior 4
iprob-tabular inspect activity.json
iprob-tabular predict activity.json test.csv --exact
iprob-tabular explain activity.json test.csv 0
iprob-tabular describe activity.json test.csv 0
iprob-tabular value activity.json test.csv sensor_mode
iprob-tabular simplify activity.json 0 constant.json
iprob-tabular fit housing.csv price price.json --regression
```

The value command requires a fitted column, here sensor_mode. It uses exact class probabilities, an equally weighted reference population and unit utility for correct classification. Supply a named class-by-action table with --utility and a reference mass column with --weight. Use --details for conditional laws and actions. Large dense reference queries fail with a budget error.

Model files record training-row membership, aggregates and category names. Keep them private. Read only trusted files. Structural validation cannot authenticate where a model came from.

## Rust

Run `cargo run -p iprob-tabular --example consumer`. Its [source](../../crates/iprob-tabular/examples/consumer.rs) also works in a standalone crate with path dependencies on iprob-data and iprob-tabular. Access `Fitted::model` to recover the [learned representation](../../crates/iprob-learning/README.md). Use `Fitted::encode` and the same ordered observation IDs for the rows passed to `Model::information` and `Model::arrow`.
