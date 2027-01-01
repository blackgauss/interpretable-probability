#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export RAYON_NUM_THREADS=3 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/target"}
x=$CARGO_TARGET_DIR/release
tmp=$(mktemp -d)
for s in train val test; do
  case $s in train) base=0;; val) base=100;; test) base=200;; esac
  for ((i=0;i<80;i++)); do echo "$((base+i)) $((i%2)) $((i/2%2)) $((i%2))"; done >"$tmp/$s.txt"
done
cargo build --locked --release --manifest-path benchmarks/structure/client/Cargo.toml
"$x/structure-client" fit "$tmp"
"$x/structure-client" verify "$tmp"
echo "Verified two clients in $tmp"
