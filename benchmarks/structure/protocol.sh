#!/bin/bash
set -eu
export RAYON_NUM_THREADS=3
run() { (ulimit -v 4194304; /usr/bin/time -f 'rss_kb=%M elapsed=%e' timeout 300 "$@"); }
for seed in 651 652 653; do
 for width in 16 32 64 128 256 512 1024; do run "$@" "$width" 2000 "$seed" 3; done
 for rows in 500 2000 10000 100000; do run "$@" 16 "$rows" "$seed" 3; done
done
run "$@" 1025 2000 651 1
