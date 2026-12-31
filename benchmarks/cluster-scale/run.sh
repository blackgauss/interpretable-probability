#!/bin/sh
set -eu
cargo build --release -p iprob-clustering --example full_scale
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
echo rows,checks,edges,joins,candidates,label_cells,groups,fit_s,peak_kib
for n in 500 1000 10000 100000; do
    row=$(/usr/bin/time -f %M -o "$tmp" target/release/examples/full_scale "$n")
    echo "$row,$(cat "$tmp")"
done
