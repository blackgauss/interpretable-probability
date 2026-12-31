# Native factorization controls

Run `cargo run --offline --release -p iprob --example factor_controls -- OUTPUT` and `cargo test --release -p iprob --example factor_controls` from the workspace root. Optional plots and intervals use `python benchmarks/factors/control_plots.py OUTPUT` with NumPy, pandas and matplotlib. The fixed oracle supplies a binary symmetric tree family and balanced group sizes. Its results do not measure general graph search. Baseline hidden_groups at 8885ae7 matched the three-view likelihood ceiling to six decimal places and found a two-view twin (0.01 s, 3876 KiB peak in the isolated release build).

## What the measurements identify

The generator uses Diagram::with and joint on each observable pair. The tiny oracle checks 15 moments against explicit enumeration of 64 outputs. For signs A through F with emission correlations .9, .6, .8, .5, .7, .4, a hidden link of .6 and independent sign flips conditional on each parent, all cross-block moments have an outer-product form. Enumerating ten balanced splits and testing the vanishing cross-block minors with exact Rational arithmetic leaves only ADF versus BCE. The squared link is 9/25. With link one every split survives. A unit test also gives a valid observed law with vanishing cross minors that would need an impossible squared loading of 36/25 within the proposed binary tree. Local constraints are only necessary.

For a separate two-view mixture the observed probability matrix has determinant 1/16, proving at least two product components. HiddenClass::meaning supplies a twin with exactly the same observable law (5,3,3,5)/16. Conditioning on category zero of x0 gives probability 3/4 for hidden category zero in twin0.json and 1/2 in twin1.json. A third informative view yields Unique within the stated family. A blind third yields Unsettled. This proof concerns exact laws. EM on samples does not prove the parameters of the generator. In a further control, outcomes 0 and 2 with equal probability and the constant outcome 1 both have mean one. Ignoring the distinction costs 3/8 in expected multiclass Brier loss for equally common contexts.

## Finite samples

stress.csv contains 200 independent simulations per cell, ChaCha8 seed 314, randomly permuted columns and independently relabelled binary alphabets per trial. Rank splits by sum of squared cross minors. Compare a uniform random split and maximum within-group absolute pair association, equivalent to minimizing cross-group absolute association. The confidence set retains a split if every tetrad admits overlapping product intervals. Each raw sign-product mean has radius sqrt(2 ln(600)/n) by Hoeffding for [-1,1] with a union bound over 15 means at 95%. Product intervals use all four endpoints. This conservative rule abstains unless a singleton remains. The point estimates are reported even on abstentions.

| Link | Draws | Best residual hit | Association hit | Mean set size |
|---|---:|---:|---:|---:|
| .6 | 100 | .755 | .955 | 10 |
| .6 | 1,000 | 1 | 1 | 9.23 |
| .6 | 10,000 | 1 | 1 | 1 |
| .95 | 100 | .160 | .170 | 10 |
| .95 | 1,000 | .275 | .050 | 10 |
| .95 | 10,000 | .845 | 0 | 10 |
| 1 | all | .040–.095 | .000–.020 | 10 |

Every set retained the generating split and best residual candidate. The conservative rule fails to separate even promising near-ties. At link one hits measure arbitrary agreement with an unidentifiable generating partition.

## Shared temporal laws

sequences.csv contains independent length-five binary trajectories. Seeds 17, 31 and 47 each use 400 training sequences and 400 new ones in each domain. Compare a static two-class product mixture with time-specific emissions against HiddenClass::markov with two latent states, one tied transition and one tied emission kernel. Both use learn with two starts, floating EM and rounded rational inference. Chronology, family and state count are supplied. Neither model adapts after training. Train with initial probability .5, state retention .8 and emission error .1. Change either the initial probability to .9 or retention to .2. Joint loss uses mean natural-log loss per step. Brier scores the probability of the fifth one given the first four symbols.

| Domain | Static loss | HMM loss | HMM minus static, 95% interval | Static Brier | HMM Brier |
|---|---:|---:|---:|---:|---:|
| Same | .6444 | .6277 | [−.0211, −.0120] | .2287 | .2146 |
| Prior changed | .6567 | .6407 | [−.0204, −.0113] | .2255 | .2111 |
| Transition changed | .7922 | .8525 | [.0550, .0652] | .2795 | .3416 |

Intervals resample 1,200 paired per-sequence loss differences within domain, 3,000 draws with NumPy default_rng(17), percentile 2.5 and 97.5. They condition on fitted models and omit training uncertainty. Tied transitions transferred across a prior shift and hurt under a reversal of the mechanism.
