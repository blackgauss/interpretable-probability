# Release scope at 91619af

Base 91619af586afbc316356e0a634d70260012fbbc8 was main, with no local tags, CI or release policy. All nine packages inherit MIT and 0.1.0. Recommend a **0.1.0 source candidate**. There is no reviewed 1.0 API inventory. Public fields, re-exports, error strings, numeric types, opaque JSON layouts and example-only adapters would all become compatibility constraints. Use the whole source tree. No registry crate is in scope. All nine package file lists build, but lists do not establish installability. Normal path dependencies lack registry versions and symmetry explicitly disables publication. The core's dev dependencies on symmetry, structure and compiler support examples and tests only. No Cargo feature switches are declared. Do not lift publication restrictions automatically.

## Ownership and proposed support

| Surface and user | Normal internal dependencies | Scope, risks and checks |
|---|---|---|
| iprob, Rust practitioners | none | Preview finite counts, arrows, decisions and JSON cases. Hand checks, reference files, malformed input, zero support. Numerical learners and sampling need separate tolerances. See [arrows](../arrows.md). |
| iprob-train, batch callers | iprob | Preview [training JSON](../iprob-train-json.md). Compare exact fixtures and repeated output. |
| iprob-data, table authors | iprob | Preview views, splits and encoding. Check repeated people and train-only schemas. |
| iprob-learning, Rust implementers | iprob, train | Preview tree path. Selection policies and representation search experimental. Test baseline and depth selection. |
| iprob-tabular, analysts | iprob, data, learning, train | Preview local fitting, inspection and trusted model reload. Check counted data and legacy artifacts. See [table guide](../learning/README.md). |
| iprob-symmetry, researchers | none | Private workspace package. Experimental bounded searches. Check quotient fixtures. |
| iprob-compiler, model authors | iprob, symmetry | Experimental. Budget, binding and replay checks with an independent input. See [compiler](../../crates/iprob-compiler/README.md). |
| iprob-clustering, analysts | iprob, data, learning, symmetry | Experimental geometry, optional CLI. Check abstention and save/load. See [guide](../cluster/README.md). |
| iprob-structure, researchers | iprob, compiler, data, learning, symmetry | Experimental binary observations. Exercise fitting and proof clients. No identifiability guarantee. |
| python, analysts | native executables via subprocess | Optional matching source version. Check wheel isolation, executable discovery and exact predictions. |
| Research users | examples, benchmarks, cluster explorer | Historical artifacts. Keep outside support promises. Node handler check passed. No promise of fresh datasets or reproducible hardware timings. |

The five apparent missing mathematical guides in the original checkout are local experiment briefs. They are not installation prerequisites. The tracked research tree includes machine reports, compressed traces, data summaries, generated HTML and figures. Keep public distribution gated on a provenance review or exclusion of research materials. No binaries or dependency sources are needed in the source candidate.

## Baseline and gates

Linux x86-64, Ryzen 9 5900HS, rustc and Cargo 1.100.1, six build jobs, two Rayon threads. Locked workspace release build 55 s. The README consumer reproduced 0.6892 bits. Rustdoc with broken intra-doc links denied passed. Formatting differed in 144 files. Clippy stopped at the invariant sampling loop in learner.rs. Counts limits total draws to 2^40, below the saturation point. Clarify the guard, test this boundary, preserve the seeded stream on ordinary inputs and check subsequent diagnostics. Avoid an unrelated mass reformat. Thirteen optional tests passed on Python 3.11 after waiting for release binaries. All-target and doctest gates are tracked separately in the final report.

Freeze the downstream consumer before repairs. Counts → frequencies → Bayes inversion → utility must give 2/3 and 22/25. A seven-row cohort must exclude a repeated person, fit on weight 16, select depth zero and reload with equal halves. A two-bit joint must equal the product-rule reference. Extending to 80 bits must preserve it, reject an entry limit of one and replay from a separate process. Three release runs of the unmodified libraries gave four peak entries, 6,989 proof bytes and median 670 µs planning, 8.4 µs execution and 974 µs fresh-process verification inside the verifier. Repeat with identical inputs. Tiny command times round to zero with GNU time. Compare artifacts, resource counts and repeated timings before attributing differences to the patch.

Before 1.0, inventory public items and their transitive types, separate experimental exports, settle schema/version compatibility, verify minimum toolchains and platform matrix, and rehearse each intended registry artifact in dependency order with explicit owner approval. A source release can proceed independently of registry work.
