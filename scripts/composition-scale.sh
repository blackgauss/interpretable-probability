#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?supply a new directory for results and proof}
mkdir -p "$out"
export RAYON_NUM_THREADS=1
cargo build --release --locked -p iprob-models --example scale
binary=${CARGO_TARGET_DIR:-target}/release/examples/scale
{
 git rev-parse HEAD
 rustc -Vv
 uname -sm
 if [[ -r /proc/cpuinfo ]]; then grep -m1 'model name' /proc/cpuinfo || true; fi
} > "$out/system.txt"
{
 for round in 1 2 3; do
   for depth in 8 16 32 64 128 129; do "$binary" depth "$depth" "$out"; done
   "$binary" replay 64 "$out"
   for width in 2 4 8; do "$binary" width "$width" "$out"; done
   for alternatives in 2 4 8; do "$binary" alternatives "$alternatives" "$out"; done
   for fan in 2 4 8 16; do "$binary" fan "$fan" "$out"; done
   for k in 1 2 4 8; do "$binary" outputs "$k" "$out"; done
   for branch in 64 512; do "$binary" irrelevant "$branch" "$out"; done
   (ulimit -v 524288; "$binary" wide 16 "$out")
 done
} | tee "$out/measurements.jsonl"
