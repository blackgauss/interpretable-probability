# Compiling the selected local tables

The Rust bridge lives in [factor_proof.rs](../../crates/iprob/examples/factor_proof.rs). It includes existing compile_exactly example modules by path. No new proof format is required for the finite claims. The outer JSON binds the supplied artifact, an ordered list of existing proofs and their exact normalized answers.

```sh
cargo build --release -p iprob --example factor_proof
x=$PWD/target/release/examples/factor_proof
cd "$DATA/har1"
"$x" model.json >proof.json 2>proof.log
"$x" model.json proof.json
```

Use trusted local files. A model contains a nonempty selected identifier, topologically ordered nodes with name, parents in table-index order and rows of exact rational strings, and ordered observed names. Labels are decimal indices starting at zero. Rows follow Diagram::with order. The prior and every local mechanism are lowered directly including unreachable rows. A pick names the same parent draw for each child. Beside evaluates the separate local tables with those inputs and passes prior wires through. A level emits all nodes at that depth. Tied coefficients in the frozen model are retained as equal tables. Parameter training history and parameter tying across hypothetical refits are outside the certificate.

The reference implementation compiles a joint of the first and second observed variables, the second marginal alone and, when present, a joint of the first observation with the first latent. The first observation is the evidence. Each row of the returned conditional is for a different evidence label, starting with index zero. A zero-mass event yields null. The same joint serves all evidence values. The denominator is a sum over the other axis of the verified joint. This avoids compiling a separate evidence query or multiplying posterior summaries. This diagnostic does not claim to certify the masked validation score.

The reader compares the entire model with the expected local artifact, rebuilds its expression and fixed questions, compares them to the proof inputs, invokes the compiler's separate checker, compares with Diagram::joint and checks each normalized row with Diagram::given. It also recomputes the recorded conditional outputs. No learning or replanning is needed for replay. Keep the expected artifact separate from the certificate. Changing both is a new claim. Timing, fit quality, latent meaning and selection history are not certified.

## Limits and interpretation

The model limit is 4 MiB, proof envelope 128 MiB, 256 nodes, three parents, eight values per node, 512 bits per input numerator or denominator. Reject malformed or oversized local shapes before expression construction. The finite planner uses default arithmetic, table and byte limits plus a 500,000 operation estimate cap for both modes. A wide fan-in is explicitly rejected. Orders are chosen by the existing planner. Rules off can exceed the budget even if a narrow order exists. Record the refusal separately. The no-rules estimate is a hypothetical full product. No speedup is calculated from this estimate.

The stderr JSON lines include cold planning time, one metered run, mean of five additional executions of the same Ready plan, independent proof replay plus direct query checks, serialized inner proof bytes and the measured and estimated counters. The counters concern the arithmetic kernel, excluding expression metadata, reading and serializing, and planner overhead. On tiny cases with at most 32 joint points and affordable eager cost also compare against the fully expanded expression. The larger execution never asks for the joint of every measurement. Generating proofs reruns compilation and independently checks both modes wherever affordable.
