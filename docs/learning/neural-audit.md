# Native training audit and frozen protocol

Base b3d10ff, fixture b1bf466. The laptop reference in docs/performance.md covers regression, trees and sampling. Neural training needs its own baseline.

| Existing component | Decision |
| --- | --- |
| Public iprob::network Case, Layer, Network, LearnedNetwork | Preserve the legacy entry point and guard. Return an ordinary Network via explicit export. |
| Private Draft, ChaCha8, fits, run_layer, best_last, linear::solve | Reuse layout, validation, exact evaluation and rank-deficient solve. Use flat reusable buffers for a joint reverse pass. |
| Public iprob-data Encoder, View, split_report | Split upstream by row, group or time and fit encoders on training IDs. Accept unweighted Case slices only. Index one converted table per split. Avoid a dependency cycle. |
| iprob-train JSON | Supports linear regression, ridge, trees, naive Bayes and Markov chains. No public neural serializer or mini-batch trainer found. |
| iprob-learning representation::aligned | Compare observed partitions on identical row IDs outside the core. |
| compile_representations and compile_exactly | Example-only. The former refines discrete blocks. Use the latter's Net JSON, bounded Question, prove and verify::replay for predictions. |

Network::learn standardizes with training means, column deviations and one total output deviation. Seeded drafts enter parallel Levenberg–Marquardt search. Each of at most 500 rounds forms derivatives per output per row, accumulates a lower triangle over active parameters, clones and damps it and retries a Cholesky solve. With N rows, M outputs and P parameters, worst-case accumulation costs O(N M P²), each solve O(P³), and two f64 matrices alone take 16 P² bytes per concurrent start. At 17,624 parameters that exceeds 4 GiB. Keep the 400 guard.

The ten best starts each try up to 16 hidden roundings retaining inputs, then up to 30 head simplifications. Both tolerance steps use variance / 1000. The normal-equation shortcut in 3dee945 works at a least-squares solution even with dependent columns. Other heads require direct residuals. Equality to the duplicate-input floor proves empirical optimality only. Offer Training::fit with a constant checkpoint, an optional linear run and Export with direct dyadic rounding or exact head refit. No implicit floor, proof or region enumeration. Network::at remains the independent oracle. Compiler interval bounds prune dead and irrelevant units before point evaluation. Replay checks the serialized model, plan and answer.

## Frozen before optimization

Ryzen 9 5900HS, release profile (thin LTO, one codegen unit), one Rayon thread per process. Concurrent processes allowed. Timeout 600 seconds per baseline run. Three repeats each for seeds 77, 78 and 79. One legacy start. Adam 100 epochs, batches of 64, rate 0.003, best validation epoch including the training mean. Direct 16 fractional bits. Compare 4, 8, 12, 16 bits and refit at seed 77 on the 880-parameter case. Report total through validation with export, test separately. Record setup, peak memory, spread and failures.

ChaCha8 seed 817, independent integers from −4 through 4. Mix positive parts of x0+x1 and x2−x3 with x4 and x5 into eight outputs as fixed in nn_scaling. Remaining coordinates are nuisance. Train on the prefix, validate on the next 256 and test on the last 256. Keep stress cases separate. A line cannot express either kink.

- 128 and 512 rows with 16 inputs and widths 4 and 8. Investigate legacy median regression above 10%.
- 4096 rows with 16 inputs and widths [8] and [6,8]. Target twice as fast on [8] retaining 95% of legacy validation gain over the mean including exact scoring.
- 4096 rows with 16 inputs and [32,8], then 256 inputs and [64,16]. Require median test loss at least 20% below the mean predictor on both. Require full exact scoring and 95% retention of numerical gain on the former, peak RSS under 2 GiB and attempted export on the latter.
- CIFAR patch transfer uses seed 77, width 8, two 4096-row fits, 512 validation patches per direction from separate training images and the same Adam settings. Compare raw and shuffled controls.

Initial unmodified release run of nn_scaling tiny 77, fixture fd21143b668d119e, took 0.18181 s through validation, peak 4804 KiB, exact loss zero on all splits. Shared seed 77 (b56847182ae617c3) took 6.91 s with zero loss. The train_a_network example produced one-unit loss 1/6, line 1/4 and 30 of 30 optimal two-unit fits with two distinct functions. Its stdout SHA256 was 85511dd5ee73bb9e19d795f7a691c2b9e3ca4e08d823aa74c561a9f2894b125c. Repeated measurements and component profile follow separately.
