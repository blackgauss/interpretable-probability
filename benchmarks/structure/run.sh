#!/bin/bash
# Use a new output directory. Optional second argument is the original UCI archive.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RAYON_NUM_THREADS=3 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export OPENBLAS_NUM_THREADS=1
unset CARGO_TARGET_DIR
d=$(realpath -m "$1")
mkdir -p "$d"/{new,base,scale}
p=${PYTHON:-python3}
if [ -n "${2:-}" ];then cp "$2" "$d/base/har.zip"
else curl -fsSL https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip -o "$d/base/har.zip";fi
cp "$d/base/har.zip" "$d/new/"
legacy=$(mktemp -d)
git archive 371e439 | tar -x -C "$legacy"
root=$PWD
b=$root/benchmarks/structure
x=$root/target/release/examples
for variant in base new;do
 (
  if [ "$variant" = base ]; then cd "$legacy";fi
  f=$PWD/benchmarks/factors
  "$p" "$f/prepare.py" "$d/$variant"
  bash "$f/run.sh" "$d/$variant"
  bash "$f/evaluate.sh" "$d/$variant"
  cd "$d/$variant"
  "$p" "$f/control_plots.py" .
  "$p" "$f/report.py" >report.txt
 )
done
bash "$b/matched.sh" "$legacy/target/release/examples/factors" "$x/factors" "$d"
cargo build --locked --release -p iprob-structure --examples
cargo build --locked --release -p iprob-compiler --example updates
cargo build --locked --release -p iprob --example incremental_fit
"$x/incremental_fit" > "$d/incremental.csv"
"$x/updates" "$d/new/wide16/model.json" > "$d/updates.jsonl"
"$x/recursive" > "$d/recursive.jsonl"
"$p" benchmarks/recursive/plot.py "$d/recursive.jsonl"
(cd "$d/scale"; bash "$b/protocol.sh" "$x/scale" >runs.jsonl 2>runs.log)
for f in "$d"/scale/*.model;do "$x/factor_proof" "$f" "${f%.model}.proof";done
CARGO_TARGET_DIR=$root/target cargo build --locked --release --manifest-path "$b/client/Cargo.toml"
for i in 1 2 3; do
 for m in fit verify;do "$root/target/release/structure-client" "$m" "$d/new/har$i" > "$d/new/har$i/$m.out";done
done
"$root/target/release/structure-client" policies "$d/new" > "$d/policies3.jsonl"
"$p" "$b/report.py" "$d"
