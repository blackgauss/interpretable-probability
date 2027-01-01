#!/bin/bash
# Interleaved, same inputs and four model bank, including diagnostics.
set -euo pipefail
export RAYON_NUM_THREADS=3
old=$1
new=$2
d=$3
mkdir -p "$d/matched"
for w in 16 64 128; do
 for rep in 1 2 3 4 5; do
  order="old new"
  if (( rep%2 == 0 ));then order="new old";fi
  for variant in $order; do
   t=$d/matched/$variant-$w-$rep
   mkdir -p "$t"
   cp "$d/base/wide$w/"*.txt "$t"
   /usr/bin/time -f '%M %e' -o "$t/time" "${!variant}" "$t" 1 >"$t/log"
  done
 done
done
