#!/usr/bin/env bash
# Offline after cargo fetch for both locked manifests. Supply a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-fast}
case "$mode" in fast|full) ;; *) echo 'usage: bash scripts/composition.sh fast|full [NEW_DIRECTORY]' >&2; exit 2;; esac
if [[ $# -ge 2 ]]; then
  mkdir -- "$2"
  out=$(cd "$2" && pwd)
else
  out=$(mktemp -d)
fi
echo "Composition artifacts in $out"
export CARGO_NET_OFFLINE=true RAYON_NUM_THREADS=1
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
export CARGO_PROFILE_TEST_DEBUG="${CARGO_PROFILE_TEST_DEBUG:-0}"
cargo test --locked -p iprob-models --all-targets
cargo build --locked -p iprob-models --examples
cargo build --locked --manifest-path examples/composition/Cargo.toml
bin="$CARGO_TARGET_DIR/debug"
"$bin/composition-client" write "$out/pair"
"$bin/composition-client" verify "$out/pair"
"$bin/examples/heterogeneous" write "$out/hidden"
"$bin/examples/heterogeneous" verify "$out/hidden"
"$bin/examples/persistence"
"$bin/examples/noisy" > "$out/noisy.txt"
"$bin/examples/real" > "$out/stand-in.txt"
mkdir "$out/chain"
"$bin/examples/scale" depth 64 "$out/chain"
"$bin/examples/scale" replay 64 "$out/chain"
if [[ "$mode" == full ]]; then
  bash scripts/composition-learning.sh --real | tee "$out/learning.txt"
  bash scripts/composition-scale.sh "$out/scale"
fi
