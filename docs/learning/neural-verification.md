# Independent neural checks

I used a fresh local Git clone at 99ca020, an empty build directory, Cargo release defaults, two build jobs and one Rayon worker. Each command ran once, sequentially, on the same shared host. These checks test reproducibility. Use the [repeated study](nn-scaling-results.md) for timing distributions.

After `cargo build --release -p iprob --example nn_scaling`, run `target/release/examples/nn_scaling` with these arguments. Times end after validation. The oracle and test measurements are outside the timer. Every scalable run reproduced the archived training loss as the same fraction, including the exact head refit.

| Arguments | Seconds | Peak KiB | Exported test loss |
| --- | ---: | ---: | ---: |
| shared 77 | 6.552 | 19824 | 0 |
| shared 77 direct | 0.304 | 12456 | 0.00003675 |
| deep 77 direct | 0.371 | 12440 | 0.00000835 |
| medium 77 oracle | 0.833 | 12772 | 9.89840 |
| medium 78 direct | 0.807 | 12552 | 0.00340 |
| medium 79 direct | 0.812 | 12764 | 0.01209 |
| medium 77 refit | 8.567 | 14608 | 9.95169 |
| large 77 direct | 13.236 | 105596 | 3.22745 |
| large 78 direct | 13.695 | 106072 | 3.14906 |
| large 79 direct | 13.603 | 105708 | 2.01478 |

The 880-parameter oracle recomputed the complete training loss on 4096 rows with Network::error and matched exactly. Median held-out losses of 0.01209 and 3.14906 beat the respective training-mean predictors at 92.257 and 87.430. The medium numerical median was 0.01207. Direct conversion retained over 99.99% of its improvement. The larger model stayed under 104 MiB. Only the medium run had the independent full training oracle.

An external Rust client revealed cancellation in the initial checkpoint implementation. With inputs 2⁵² + i and targets 3i + 1 for i from −8 through 8, train on the first 14 and validate on the remaining three. Use a linear model, 500 epochs, batch four and other defaults. The standardized validation loss in original units was 0.000475, but evaluating the restored affine coefficients gave 0.666667. This numerical edge case is distinct from exact rational scoring.

Rechecking at 7085aa3 through that client, the fit explicitly refused and reported both losses with advice to center the data. The same guard caught offsets 2⁴⁵ and 2⁴⁹.

I reran shared direct, medium oracle and large direct at 7085aa3 with seed 77. All three returned the same exact training scores. The larger case took 13.915 seconds and used 106124 KiB.

## Compiler check

At clean revision 979b07d, I ran the following commands.

```sh
cargo run --release -p iprob --example compile_exactly -- trained > proof.json
target/release/examples/compile_exactly replay proof.json
cargo test --release -p iprob --example compile_exactly trained::
```

The trained example selected epoch 100. A hidden feature changed from 3.295207798566903 to 215955/65536. The direct, unreduced and optimized answers agreed. The separate replay accepted 188 claims. These concern the bounded prediction using the exported network.

Both adversarial checks passed. The verifier rejected a changed answer and the planner refused a larger model with an operations budget of one.
