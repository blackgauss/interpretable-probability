#!/bin/bash
set -euo pipefail
b=$(cd "$(dirname "$0")" && pwd)
x=$b/../../target/release/examples
cd "$1"
export RAYON_NUM_THREADS=3
"$x/factor_controls" . > controls.log
for t in twin0 twin1; do
 "$x/factor_proof" "$t.json" > "$t.proof" 2>"$t.metrics"
 "$x/factor_proof" "$t.json" "$t.proof"
done
for t in har1 wide128 wide64 wide16 wide32 wide64deep mix21 overlap1 groups1 tree1; do
 "$x/factor_proof" "$t/model.json" >"$t/proof.json" 2>"$t/proof.log"
 "$x/factor_proof" "$t/model.json" "$t/proof.json"
done
for f in */model.json; do
 t=${f%/*}
 s=${t: -1}
 [[ $t == wide* ]] && s=1
 "$x/factors" "$t" "$s" --diagnose
done
