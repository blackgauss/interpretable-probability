# Contributing

Start with the [crate map](docs/release/audit.md). Place a mathematical operation in the lowest crate with the necessary concepts. Keep data handling, estimator choices and task policy separate. Search the public examples first. Keep Python optional.

1. Reproduce the issue on a small public fixture. Include the exact command, toolchain, seed and expected answer. Leave private data and model files out.
2. Add a regression and a direct calculation for tiny cases. For a learned result distinguish fitting from inference. For an optimization compare equivalent outputs and measure matched release builds.
3. Run `bash scripts/verify.sh` from the root. This requires Cargo, Clippy, rustfmt and Bash. The release build and example tests can take several minutes. Use a fresh absolute CARGO_TARGET_DIR when testing installation.
4. Run `cargo fmt --all -- --check` and compare against the base. Keep new code formatted and avoid sweeping unrelated changes. The workspace has pre-existing rustfmt drift. The isolated tour has a strict format gate. Run `python3 scripts/links.py` for local Markdown destinations and `bash scripts/client.sh` for optional bindings.
5. Document changed behavior, compatibility impact, limits and migration in [the changelog](CHANGELOG.md). For release acceptance follow the [checklist](docs/release/checklist.md).

The checks run the workspace tests including examples, doctests, Clippy, rustdoc, independent consumer, executable examples and CLI cases. The ignored throughput test is machine-specific. The ignored hostile-record helper needs a chosen input. The ignored training sketch is pseudocode. Neither the benchmark downloads nor the exploratory studies are a prerequisite for contributing.
