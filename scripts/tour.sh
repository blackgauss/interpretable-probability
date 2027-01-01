#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo build --release --locked --manifest-path examples/tour/Cargo.toml
bin=$CARGO_TARGET_DIR/release/iprob-tour
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
"$bin" decision
"$bin" table "$out"
"$bin" query "$out"
"$bin" verify "$out"
"$bin" legacy
cargo test --release --locked --manifest-path examples/tour/Cargo.toml --doc
