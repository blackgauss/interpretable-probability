#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
export CARGO_PROFILE_TEST_DEBUG="${CARGO_PROFILE_TEST_DEBUG:-0}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-2}"
cargo build --workspace --locked --release
cargo test --workspace --locked --all-targets
cargo test --workspace --locked --doc
cargo clippy --workspace --all-targets --locked
RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links" cargo doc --locked --no-deps --workspace
cargo fmt --manifest-path examples/tour/Cargo.toml -- --check
bash scripts/tour.sh
bin=$CARGO_TARGET_DIR/release
"$bin/iprob" examples/case.json | grep -F '"value":"167/50"'
"$bin/iprob-train" crates/iprob-train/fixtures/linear.json
if "$bin/iprob" Cargo.toml; then echo 'Accepted malformed JSON' >&2; exit 1; fi
cargo run --locked --release -p iprob --example better_experiment
cargo run --locked --release -p iprob --example kidney_stones
