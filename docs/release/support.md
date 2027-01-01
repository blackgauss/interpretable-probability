# Using the source preview

Use the complete 0.1.0 source tree with its lockfiles. Pin the exact candidate revision or archive checksum. This preview offers no crates.io package, published wheel, hosted service or 1.0 guarantee. The [audit](audit.md) maps packages, dependencies and intended users. The [tour](../tour.md) is the acceptance contract.

## Compatibility

| Interface | What to rely on in this preview | Before upgrading |
|---|---|---|
| Rust | Public calls exercised by the tour, same-revision path dependencies | Compile your consumer and rerun its fixtures. Public fields, enums, error strings and dependencies can change before 1.0. |
| CLI | [iprob](../iprob-json.md) and [iprob-train](../iprob-train-json.md) accept a JSON file path. Preserve argument order. Usage and parse failures exit nonzero. Inspect each result even on success. Tabular and clustering command errors exit 2. | Check exit status and parse stdout. Keep stderr for diagnostics. Avoid scraping human output. |
| Saved models | Trusted files from the same revision. A [legacy fixture](../../examples/tour/legacy/table.json) tests iprob-tabular/2 with iprob-learning/2 from 91619af. | Back up originals and compare predictions on fixed rows. Refuse unknown versions. Do not edit format labels to force a load. |
| Compiler | Experimental. Replay the original question with the original evidence, model identity and budget. Two base fixtures cover compile_exactly/1. | Keep the input separately. Test old proofs before deployment. If incompatible, regenerate under the new checker and compare exact answers. |
| Python | Optional local subprocess client. Match both executables and package to the same source revision. | Use a clean virtual environment and run all client suites. Model artifacts can contain membership and aggregates. Restrict access. |
| Experiments | Geometry, symmetry search, hidden structure, learned representations, neural optimization and research drivers are exploratory. | Check numerical assumptions, stopping criteria, selection policy, memory and seeds. Pin complete runs for comparisons. |

Proposed patch policy for 0.1.x covers bug repairs and documentation. Announce intentional API or format breaks in the changelog before a new minor series, provide a migration example and test an old artifact. Deprecate before removal where practical. The base-to-candidate rehearsal requires no conversion. Public signatures and the lockfile of the workspace are unchanged.

## Reading an answer

- A space names alternatives. An arrow gives a probability row per input. A prior is an arrow with one possible input. A posterior conditions on a supported observation. A quotient collects outcomes considered equivalent for a question.
- Exact fractions describe the encoded finite inputs. Display rounding, logarithms in bits, fitted floating coefficients, simulated draws and optimization stopping rules have different precision. Check the API for the returned type. Seeded sampling has a sampling error. Preserve seeds, data order, thread settings and dependencies for reproduction. Do not expect elapsed times or all floating results to be portable bit for bit.
- `Counts` permits at most 2^40 observations in total. A zero row has no empirical frequency. Arrow tables are dense and limited to a million entries. Small local factors can still generate large intermediate tables. Forecast the requested query and enforce a budget. A refusal establishes no statistical conclusion.
- A good validation score supports a particular predictive use. It cannot identify hidden causes by itself. A certificate establishes a specific computation for a supplied model. It cannot certify the data collection or search.

## Installation and troubleshooting

Tested on Linux x86-64 with rustc/Cargo 1.100.1 and CPython 3.11. Other platforms and minimum Rust versions are unverified. Python metadata requests 3.10 or later. Use stable Rust with Clippy and rustfmt for development. There are no optional Cargo feature flags. Core builds use CPU only.

From the source root, run `cargo build --locked --release --workspace`. Find binaries in `target/release` unless CARGO_TARGET_DIR overrides it. Use `cargo install --locked --path crates/iprob` for a user-local CLI. For a reversible installation add `--root /absolute/path/to/empty-prefix` and put its bin directory on PATH. See the [client guide](../../python/README.md) for the other binaries.

If offline Cargo reports a missing dependency, fetch each relevant locked manifest while connected. If a release build runs out of memory, reduce CARGO_BUILD_JOBS to 2. If a data import fails, inspect headers, empty cells and numeric encoding before fitting. Missing classes in a fold and new categories require inspecting the split. Use [grouped validation](../learning/practitioner.md). Keep high-cardinality IDs out of the predictors.
