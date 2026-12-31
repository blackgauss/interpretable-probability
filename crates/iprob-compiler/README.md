# iprob-compiler

This experimental Rust library owns the exact expression planner, checker, and fitted-diagram adapter formerly in iprob/examples/compile_exactly and factor_proof. Existing CLI syntax and small-model proof envelopes are retained. The representation, relations and learning-partitions examples import the same modules. The benchmarks' source inventories now read those library files while retaining historical logical names. No second checker or new mathematical primitive is needed.

## Fitted questions

The input is an ordered JSON diagram with a selected identifier and observed names. Each node carries its name, ordered parent names and normalized rows of rational strings. Parent indices vary with the last index fastest, matching Diagram. Use the original model as the independent trust anchor. Renaming, reordering or reserializing metadata can change a binding.

```rust
use iprob_compiler::{estimate, compile, verify_query, Budget, Res};
use serde_json::json;

fn main() -> Res<()> {
    let budget = Budget::default();
    let forecast = estimate(&[2,2], &[vec![], vec![0]], &[0,1], budget)?;
    assert_eq!(forecast.live, 2);
    let packet = json!({"selected":"edge","observed":["x","y"],"nodes":[
        {"name":"x","parents":[],"rows":[["1/2","1/2"]]},
        {"name":"y","parents":["x"],"rows":[["1/4","3/4"],["1","0"]]}
    ]});
    let query = ["x", "y"];
    let bound = compile(&packet, &query, budget)?;
    let (_joint, counts) = bound.run()?;
    assert!(counts.nodes > 0);
    let record = bound.proof()?;
    verify_query(&packet, &query, budget, &record)?;
    assert_eq!(record["answers"][0], json!(["1/4","3/4"]));
    Ok(())
}
```

Two outputs mean a joint with conditional rows for every value of the first variable. An impossible condition produces null. Use verify_at with an independently expected row and index. Other arities give the joint, including single marginals. Bound.run always recomputes the joint. The proof method separately generates a checkable plan and checks it against native elimination. The legacy certify and verify functions answer the first observed pair, second marginal, and first hidden posterior when available. Their three proofs share one model. For diagrams larger than 256 nodes the ancestor union of these outputs is retained before expression lowering. Smaller legacy examples preserve their old full expression. Custom queries prune individually. All original local rows are validated even for pruned subgraphs. The replay adapter reconstructs the mapping from the expected model, checks the independent proof and directly verifies its joint and conditional laws. A claim concerns the given law, independent of its statistical interpretation.

## Limits and reuse

estimate accepts cardinalities, earlier-parent indices and a query. It runs finite::order over relevant scopes and reports the largest local, generated or answer table in entries. The operations proxy sums relevant input cells and elimination cell visits. The coefficient-aware planner separately budgets actual estimated operations, arithmetic growth and live storage. The two measures need not agree. A forecast refusal is a policy decision and does not imply statistical rejection. Plans depend on shapes and wiring, with bit growth also depending on coefficient values. Cache holds one shape analysis keyed by ordered domains, wiring, outputs and budget, plus one executable keyed by full artifact, query and budget. Evidence changes reuse a joint. Parameter changes invalidate the executable. There is no implicit result memoization.

Defaults cap each shape at 1,536 nodes, three parents, eight labels per variable, 512-bit input numerators and denominators, 16 output names, 128 lowered layers and 32,768 layer-node pairs. Table entries are capped at one million for preflight and custom queries, operations at 500,000 and kernel storage at 512 MiB. Model and proof envelopes are limited to 4 and 128 MiB. Use bounded reads before parsing JSON, as in factor_proof. Keep process limits for untrusted artifacts. Legacy rules-off figures on wide graphs concern the retained subgraph only. Unsupported shapes return errors. The public low-level modules expose the existing research compiler for compatibility. Prefer the bound adapter for learned models.

## Reproduce

From the workspace root run cargo test --release -p iprob-compiler. For repeated questions run cargo run --release -p iprob-compiler --example updates -- PATH/TO/wide16/model.json with the prior study's frozen model. JSON lines report microseconds across three repetitions per batch. Cold means lowering, planning, execution and normalization for each update. Warm uses the same executable and reruns arithmetic, checking the answer each time. Cached joint normalizes stored rows alone. Evidence alternates between the two labels. The broader question computes four target bits jointly given the first. Two additional records compare shape costs for changing the question on a fixed graph.

## Measurements

With the frozen wide16 model, medians of three batches in microseconds were as follows. See updates.jsonl for individual times, arithmetic counters and certificate sizes. The broader query needed a 32-entry table. These are wall times on a shared workstation under concurrent builds.

| Targets | Updates | Cold | Warm plan | Stored joint |
|---|---:|---:|---:|---:|
| One | 1 | 745 | 151 | 17 |
| One | 100 | 77,748 | 17,420 | 1,881 |
| One | 1,000 | 779,189 | 173,591 | 20,156 |
| Four | 1 | 3,436 | 2,771 | 292 |
| Four | 100 | 326,308 | 214,796 | 30,111 |
| Four | 1,000 | 3,207,242 | 2,167,118 | 264,383 |

For the 1,000-update local question, reuse alone reduced median elapsed time by a factor of 4.49. The larger factor achieved by storing an answer applies only to the same frozen law and question. In the shape-only fixture all local tables have at most eight entries. Asking about one child retained three nodes and peaked at eight entries. Asking for all six children retained ten nodes and peaked at 128 entries.
