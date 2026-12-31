# Reproduce the empirical foundations experiments

Run from the workspace root on Linux. Use a fresh temporary folder and an isolated Python 3.10+ environment. The Python client itself only requires the standard library and installed CLI. Timings need GNU time. No private records, network datasets or Python estimators are used.

```sh
cargo build --release -p iprob-tabular --bins --examples
cargo build -p iprob --example compile_representations
cargo run --release -p iprob-learning --example decisions
export PATH="$PWD/target/release:$PATH"
work=$(mktemp -d)
python3 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install ./python
"$py" -I python/test_client.py
"$py" -I benchmarks/foundations/verify.py > "$work/results.json"
diff -u benchmarks/foundations/cohort.json "$work/results.json"
```

[verify.py](verify.py) generates a new fixture, runs the [Rust example](../../crates/iprob-tabular/examples/cohort.rs), exercises the installed Python API and calls the CLI directly. It checks the split against the generator's calendar rule, flips future outcomes, compares model bytes, reconstructs the selected rule's support and prediction from CSV, recomputes held-out losses with Fraction, compares utilities, loads a legacy model and replays an exported event. A deliberate alteration to the proof must fail. A warning about 62 unseen cells is expected.

## Inspect the CLI directly

```sh
python3 benchmarks/foundations/fixture.py "$work"
target/release/examples/cohort "$work"
iprob-tabular split-report "$work/cohort.csv" boundaries 72 96 --group person --time day --weight count > "$work/ids.json"
iprob-tabular fit "$work/train.csv" y "$work/model.json" --depth 6 --weight count --validation "$work/validation.csv" --validation-weight count
iprob-tabular describe "$work/model.json" "$work/test.csv" 0
iprob-tabular loss "$work/model.json" "$work/test.csv" --weight count
echo '{"classes":["0","1"],"actions":["ignore","act"],"values":[[0,-1],[-9,0]]}' > "$work/actions.json"
iprob-tabular value "$work/model.json" "$work/test.csv" proxy --weight count --utility "$work/actions.json" --details
iprob-tabular event "$work/model.json" "$work/test.csv" 0 1 > "$work/event.json"
target/debug/examples/compile_representations expression "$work/event.json" on
```

The fixture generator independently projects training, validation and test tables in source order. The Rust example uses chronological order. When mapping evidence positions back to the cohort, use the ordering of the actual table supplied to fit. The first test observation has the same identity under both orderings. Never include person or day as predictors in this workflow.

## Timing protocol

The archived [base](before.csv), [first implementation](initial.csv) and [optimized](after.csv) runs use three repetitions. Only the current implementation supports compressed rows. n counts source rows before replication. Expanded represents 49,996 observations from 10,000 rows with counts cycling 1 through 9. Predict reopens the saved model, applies it to 10,000 queries and prints exact answers. The harness compares compressed and expanded output byte for byte. Peak KiB covers the fit executable. Startup measures 20 help calls per trial including GNU time. The loop of 64 Python splits and fits runs once per trial, repeated in CSV columns for convenience.

```sh
old="$work/base"
mkdir "$old"
git archive 21fd38a | tar xf - -C "$old"
cp crates/iprob-tabular/examples/native_timing.rs "$old/crates/iprob-tabular/examples/"
(cd "$old" && cargo build --release -p iprob-tabular --bin iprob-tabular --example native_timing)
PYTHONPATH="$old/python" IPROB_TABULAR="$old/target/release/iprob-tabular" python3 benchmarks/foundations/bench.py > "$work/before.csv"
PYTHONPATH=python IPROB_TABULAR="$PWD/target/release/iprob-tabular" python3 benchmarks/foundations/bench.py weighted > "$work/after.csv"
python3 benchmarks/foundations/paired.py "$old" "$PWD" > "$work/paired.csv"
"$old/target/release/examples/native_timing" > "$work/native-base.csv"
target/release/examples/native_timing > "$work/native-current.csv"
```

[Alternating trials](paired.csv) flip which binary runs first, compare exact predictions and include launching the Python interpreter once per 64 calls. The query includes an ignored target column in this comparison. The [native harness](../../crates/iprob-tabular/examples/native_timing.rs) starts after constructing in-memory tables and stops before serialization. It isolates native fit and prediction from process startup, CSV and model I/O. Avoid overlapping compilation while timing. Compare distributions, since load and machine speed vary.
