# Where the legacy neural trainer spends time

Diagnostic profile of b3d10ff in a disposable source copy. Rust 1.100.1, Cargo release defaults, Ryzen 9 5900HS, shared host. Use this to identify costs. Use the uninstrumented benchmark for comparisons.

Generate 128 rows in order. Start a wrapping u64 state at 77 and for each of 16 inputs update it by multiplying by 6364136223846793005 and adding one. Take the high three bits as an integer and subtract four. Output j is max(0, input j + input (j + 8)) for j from 0 through 7. Use integer rationals, one hidden layer of width eight, two starts and seed 77.

Measure wall time with Rust Instant across Network::learn and each parallel collection. In Draft::improve accumulate elapsed nanoseconds per row for pass plus slopes and then for normal equation accumulation. Separately time a.clone and diagonal damping plus solve_decimals per attempt. In rounded measure each hidden candidate including exact activation generation, best_last including optimum scoring, final head simplification and its direct loss. Verify the winning error independently with Network::error. Timers add overhead. Nested operations exclude some allocations, drops and optimizer bookkeeping.

| Stage in milliseconds, one run each | One Rayon worker | Two workers |
| --- | ---: | ---: |
| Whole fit | 4631 | 4087 |
| Parallel numerical starts | 685 | 607 |
| Empirical floor | 0.68 | 1.15 |
| Exact straight line | 56 | 109 |
| Parallel rational recovery | 3887 | 3361 |
| Independent score after fit | 41 | 34 |

Two copies of this study ran concurrently. Thread scaling is sensitive to contention. The following nested measurements sum both starts from the single-worker run.

| Operation | Calls | Total ms |
| --- | ---: | ---: |
| Forward and derivatives | 13184 | 55.6 |
| Normal equations | 13184 | 344.4 |
| Dense matrix clone | 213 | 4.2 |
| Damping and solve | 213 | 229.8 |
| Rounded hidden layers and activations | 32 | 712.4 |
| Exact head fit and optimum score | 32 | 2869.3 |
| Simplify head | 14 | 83.0 |
| Direct simplified scores | 14 | 213.2 |

The two starts needed 49 and 54 rounds. Each 208² double matrix costs 346112 bytes, doubled while the damped clone is live. At 17624 weights those two buffers alone would need 4.63 GiB per active start. At small scale the 32 exact head fits consumed 62% of fit time. Any alternative training path should budget the number of exact solves alongside numerical work and expose direct export separately.
