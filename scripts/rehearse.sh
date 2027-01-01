#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?Pass a new absolute directory outside the repository}
[[ $out = /* && $out != "$PWD" && $out != "$PWD/"* && ! -e $out ]]
mkdir -p "$out"
sha=$(git rev-parse --verify HEAD)
printf '%s\n' "$sha" > "$out/revision"
git archive --format=tar --prefix=iprob/ "$sha" | gzip -n > "$out/iprob.tar.gz"
cd "$out"
sha256sum iprob.tar.gz > SHA256SUMS
tar -tzf iprob.tar.gz > files
if grep -E '(^|/)(target|\.git|\.env|__pycache__|\.aws)(/|$)' files; then exit 1; fi
tar -xzf iprob.tar.gz
cd iprob
test -s LICENSE && test -s Cargo.lock
export CARGO_TARGET_DIR=$out/target
export CARGO_PROFILE_TEST_DEBUG=0
cargo fetch --locked
cargo fetch --locked --manifest-path examples/tour/Cargo.toml
cargo fetch --locked --manifest-path benchmarks/structure/client/Cargo.toml
export CARGO_NET_OFFLINE=true
cargo build --locked --release --workspace
bash scripts/tour.sh
cargo test --workspace --locked --doc
"$CARGO_TARGET_DIR/release/iprob" examples/case.json | grep -F "167/50"
bash benchmarks/structure/smoke.sh
(cd .. && sha256sum -c SHA256SUMS)
