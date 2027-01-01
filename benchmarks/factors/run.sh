#!/bin/bash
set -euo pipefail
b=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$b/../.." && pwd)
out=$(realpath "$1")
cd "$root"
export RAYON_NUM_THREADS=3
cargo build --release -p iprob --example factors --example factor_controls --example factor_proof
x=$root/target/release/examples
cd "$out"
for task in noise shuffled mix2 mix3 groups tree parity overlap har;do
 for seed in 1 2 3;do
  /usr/bin/time -v "$x/factors" "$task$seed" "$seed" > "$task$seed/log" 2>&1
 done
done
for t in wide16 wide32 wide64 wide128 wide64small wide64large wide64deep;do
 /usr/bin/time -v "$x/factors" "$t" 1 > "$t/log" 2>&1
done
