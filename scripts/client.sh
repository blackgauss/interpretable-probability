#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo build --release --locked -p iprob-tabular -p iprob-clustering
export IPROB_TABULAR="$CARGO_TARGET_DIR/release/iprob-tabular"
export IPROB_CLUSTERING="$CARGO_TARGET_DIR/release/iprob-clustering"
export PATH="$CARGO_TARGET_DIR/release:$PATH"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
if command -v uv >/dev/null; then
  uv venv --seed "$work/venv"
else
  python3 -m venv "$work/venv"
fi
py=$work/venv/bin/python
"$py" -m pip wheel --no-deps -w "$work" ./python
"$py" -m pip install --no-index "$work"/*.whl
for suite in python/test_*.py; do "$py" -I "$suite"; done
sed -n '/^```python$/,/^```$/p' docs/tour.md | sed '1d;$d' >"$work/tour.py"
"$py" -I "$work/tour.py"
