#!/usr/bin/env bash
# Rebuild the two disjoint-stage workloads. Only --real downloads UCI data.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --release -p iprob-models --example noisy --example real
bin=${CARGO_TARGET_DIR:-target}/release/examples
"$bin"/noisy
"$bin"/real
if [[ ${1:-} == --real ]]; then
  dir=$(mktemp -d)
  trap 'rm -f "$dir/bike.zip" "$dir/day.csv"; rmdir "$dir"' EXIT
  curl -fsSL 'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip' -o "$dir/bike.zip"
  echo "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401  $dir/bike.zip" | sha256sum -c -
  unzip -p "$dir/bike.zip" day.csv >"$dir/day.csv"
  "$bin"/real "$dir/day.csv"
fi
