# Python client

Install the native executable and this client from the workspace root. The
executable must be on PATH or named by IPROB_TABULAR.

```sh
cargo install --locked --path crates/iprob-tabular
python -m pip install ./python
python -I python/test_client.py
```

See [the learning tutorial](../docs/learning/README.md). Calls use a subprocess
and temporary CSV and JSON files. Batch requests to amortize process startup.
Loading a model checks its internal consistency. The file contains training
membership and aggregates, so store it privately and use trusted files only.
