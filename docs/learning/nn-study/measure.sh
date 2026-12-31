#!/bin/sh
# Run from the repository root with a fresh output directory as argument.
set -eu
out=${1:?provide a new output directory}
mkdir "$out"
export RAYON_NUM_THREADS=1
cargo build --release -p iprob --example nn_scaling
driver=target/release/examples/nn_scaling
queue() {
    seed=$1
    run() {
        file=$1
        shift
        timeout 600 "$driver" "$@" >> "$out/$file-$seed.csv" ||
            echo "exit $? for $*" >> "$out/failures-$seed.txt"
    }
    for rep in 1 2 3; do
        for name in tiny small shared deep; do
            run baseline "$name" "$seed"
        done
    done
    for rep in 1 2 3; do
        for name in shared deep medium large; do
            run scaling "$name" "$seed" direct
        done
    done
    for name in shared deep; do
        for epochs in 5 20 50; do
            run scaling "$name" "$seed" direct 16 "$epochs"
        done
    done
    for name in shared deep medium large; do
        run scaling "$name" "$seed" linear
    done
    for name in noise conflict dependent half small; do
        run scaling "$name" "$seed" direct
    done
    if [ "$seed" = 77 ]; then
        for bits in 4 8 12; do
            run scaling medium "$seed" direct "$bits"
        done
        run scaling medium "$seed" refit
    fi
}
for seed in 77 78 79; do queue "$seed" & done
wait
for file in baseline scaling; do
    head -n1 "docs/learning/nn-study/$file.csv" > "$out/$file.csv"
    cat "$out/$file"-*.csv >> "$out/$file.csv"
done
