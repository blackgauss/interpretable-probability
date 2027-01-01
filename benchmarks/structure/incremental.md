# Sparse fitting after an edit

Use ModelClass::push and Diagram::push for building a graph without cloning the entire prefix after every append. Name lookup still scans preceding nodes. The older with methods preserve immutable construction. Both routes validate before mutating. The statistical units used in validation must remain distinct from these training counts.

```rust
use iprob::{Space, HiddenClass};
let two = |s| Space::numbered(s, 2).unwrap();
let first = HiddenClass::mixture(&two("z"), &[two("x"), two("y")])?;
let rows = [vec![0, 1], vec![1, 1]];
let multiplicity = [1_000_000, 12];
let (model, _, _, _) = first.learn_weighted(&rows, &multiplicity, 2, 17, 40, None)?;
let next = HiddenClass::mixture(&two("z"), &[two("x"), two("y"), two("w")])?;
let (updated, rounds, settled, drift) = next.learn_weighted(
    &[vec![0, 1, 0], vec![1, 1, 1]], &multiplicity, 2, 17, 40, Some(&model)
)?;
# Ok::<(),iprob::Error>(())
```

ModelClass::learn_weighted uses exact u64 counts with overflow checks and rational additive smoothing. HiddenClass::learn_weighted uses numerical EM with a half count per entry and positive millionth export. Both weighted APIs accept complete rows only and require positive integral multiplicities. Omit zero-mass rows. EM limits total multiplicity to 2^53 to preserve conversion of input counts. Conditional expectations are floating-point. Multiplying a count changes regularization relative to data. Do not interpret weights as independent subjects.

The first EM start can take positive tables from a previous diagram matching output space and ordered parent spaces, including names and category labels. Preserve the semantics of each name across edits. For tied parameters the class representative supplies the table. Other entries use the same random initialization as the cold run. Reuse is only an initial condition, never an instruction to freeze parameters. Build new contraction plans per fit, reuse each plan over all distinct cases of its length and over all rounds, and recompute all posterior sufficient statistics per round. Even a one-leaf change in a two-hidden-node tree alters distant counts. The distant_posterior_changes_after_local_edit test compares the resulting E step with an exact posterior and the resulting one-round warm fit with an explicit full update.

Plan construction limits the aggregate load cells and step map indices over all prefixes to eight million entries per fit or score call, separate from the existing million-entry limit on individual tables. This is an index bound, not a total memory guarantee. Distinct complete patterns still need storage. The scoring path validates borrowed inputs and does not group or clone observations. Fan-in above 40 uses a log-scaled product and reverse accumulation with the same scale. This addresses the wide star's probability underflow. Numerical learning in general can still lose very small contributions. Exact exported-model answers use Diagram and the separate compiler checker.

## Reproduction

```bash
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 RAYON_NUM_THREADS=3
cargo test --offline --release -p iprob --lib hidden
cargo run --offline --release -p iprob --example incremental_fit
```

The benchmark fits an eight-channel binary mixture and then adds a ninth noisy channel. Structure is supplied. One random start per arm, 80 rounds maximum, 2,000 training rows and 500 independent test rows per seed. Each repeat measures the second fit only including grouping, planning, parameter transfer where applicable and numerical export. Scores are mean natural log probability per row. Order alternates by repeat. Warm and cold optimization can converge to different solutions.

[Measured results](incremental.csv). Across nine runs per arm the pooled median was 2.714 ms warm (2.372–3.849) versus 2.865 ms cold (2.192–4.080). Warm fits took 11, 13 and 11 rounds on the three seeds versus 13, 15 and 16. Each settled. The mean log probability difference stayed below 0.000001 in absolute value. Median wall time was worse on two of three individual seeds despite fewer iterations. This is evidence for fewer update rounds, with noisy timings that do not establish a general speedup.
