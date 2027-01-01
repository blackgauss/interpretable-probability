# Optional Python client

From the source root in an activated Python 3.10+ virtual environment, build the native tools and install the matching client. For just the table API you can omit the clustering binary and its tests.

```sh
cargo build --release --locked -p iprob-tabular -p iprob-clustering
export PATH="${CARGO_TARGET_DIR:-$PWD/target}/release:$PATH"
python -m pip install ./python
for suite in python/test_*.py; do python -I "$suite"; done
```

Alternatively set IPROB_TABULAR and IPROB_CLUSTERING to absolute binary paths. The wheel contains no executables. The optional `bash scripts/client.sh` creates its own environment using uv or Python venv, builds and installs a local wheel, and runs the tests and [tour](../docs/tour.md). Initial package setup may download build tools.

See the [learning guide](../docs/learning/README.md). Calls use subprocesses with temporary CSV and JSON files. Batch requests to amortize startup. Load trusted files only. Stored models may retain membership and training aggregates.
