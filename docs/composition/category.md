# One wiring program, three probability models

A part has a size. Two plugs on other parts read it. If each plug makes a noisy measurement, they share the size and have separate errors. If both plugs simply pass it on, the readings coincide. The distinction survives a change from a finite size class to a continuous length.

The experimental module `iprob_compiler::category` is also available as `iprob_models::category`. It leaves the core types and the existing finite Diagram intact. See [the executable tests](../../crates/iprob-models/tests/category.rs) and [the motion example](../../crates/iprob-models/examples/motion.rs).

## A common interface

```rust
use iprob_compiler::{category::Markov, Res};

fn two_readings<A: Markov>(source: &A, sensor: &A) -> Res<A> {
    let shared = source.then(&A::copy(&sensor.source())?)?;
    shared.then(&sensor.beside(sensor)?)
}
```

| Interpretation | Associated object | Result of composition |
|---|---|---|
| Arrow | Space | Exact finite kernel |
| Gauss | Vec of coordinate names | Affine map and Gaussian noise |
| Mixed | Space paired with coordinate names | Weighted Gaussian kernels grouped by discrete output |
| Program of A | Ordered vector of A's port objects | Symbolic wiring of local A mechanisms |

The trait supplies identity, copy, discard, then, beside and a derived graph. It expresses a convention with mathematical laws that implementations must respect. Rust cannot prove those laws. Use exact equality on materialized results. Programs with different schedules can describe the same law. A symbolic port may be a whole correlated vector. Sequential symbolic composition requires the same port grouping on both sides.

A Program starts open with explicitly ordered ports or closed with none. Use push for local laws, include for fresh instances and select for the desired ports, including permutations and copies. Port indices belong to that program. A name resolves with node. The inputs have indices starting at zero. An empty selection discards everything. Repeated references share one draw. A fresh instance reuses the kernel but draws again. Conditions on observations belong to the inference API for each family.

## Gaussian diagrams by name

```rust
use iprob::{Gauss, rat_int as r};
use iprob_compiler::{category::Program, Budget, Res};

fn main() -> Res<()> {
    let size = Gauss::state(&["size"], &[r(2)], &[vec![r(4)]])?;
    let hand = Gauss::new(&["size"], &["hand"], &[vec![r(2)]],
                          &[r(0)], &[vec![r(1)]])?;
    let p = Program::named(&[], &[hand, size], &["size", "hand"])?;
    let b = Budget::default();
    let plan = p.compile(b)?;
    let observation = [("hand", r(5))];
    let proof = plan.given_proof(&observation, &["size"])?;
    let posterior = p.verify_given(b, &observation, &["size"], &proof)?;
    assert_eq!(posterior.shift()[0], r(2) + r(8) / r(17));
    assert_eq!(posterior.noise()[0][0], r(4) / r(17));
    Ok(())
}
```

The named constructor accepts unordered laws. Every coordinate must have one producer. Cycles and missing producers fail even in discarded branches. The output list determines what to keep, including evidence. Grouping correlated coordinates into one draw preserves their joint noise. A routing map folds the required projections into the local consumers. The final selected numbers occupy a single output port. For an open program, the returned Gaussian arrow accepts the inputs in the declared order. Supply a state upstream to ask posterior questions.

For direct construction, use Gauss::renamed to change boundary names while preserving order and dimensions. Use prior.onward(&measurement) to keep all coordinates and append a new block. The compiler's indexed variant route_then also drops old coordinates after their last read. If the old covariance is S and the selected input transformation is A, the retained cross covariance comes from S Aᵀ. Replacing it by zero would break inference back through the assembly.

## What an equality means

If both arms use the same length X, the model contains one draw. Copying it changes no belief. If X and Y were independent standard normals and we observe X − Y = 0, Gaussian conditioning gives Var(X | X − Y = 0) = 1 − 1²/2 = 1/2. Both arms now agree, but the variance differs from the shared-source model. This second interpretation adds evidence. A noisy comparison adds its error variance to the denominator. A deterministic difference known to be zero cannot then be observed to be one.

For a loop in an assembly, decide in the describing system whether a shared source closes the loop or a separate measurement constrains it. Categorical composition supplies no automatic equation or feedback solver. Directed wiring alone also does not establish causal identification.

## Mixed inference

Model::mixed_program embeds the local kernels of a closed fitted finite graph. Resolve aliases before requesting ports. The bridge preserves draw identity and ordered labels. Keep the original artifact for its training provenance. Model::from_program goes the other way for closed, single-axis Arrow steps accepted by the existing finite compiler. It exposes selected nodes as out0, out1 and so on. Prefer that finite backend for questions requiring its elimination order and independent finite proof checker.

A Mixed::switch can choose continuous mechanisms by finite state. A program can also lift a Gauss or Arrow directly through Mixed::from. Numerical inputs cannot change the discrete transition weights of a forward Mixed arrow. Evidence can change the posterior weights. The motion example starts with west/east frequencies 3/5 and 2/5, applies four steps with a shared direction and independent Gaussian innovations, and observes a reading of 3. A directional prior mean m is −4 or 4. The conditional mean is m + 5(3 − m)/9 and the variance is 20/9. The model supplies the two directions, dynamics and sensor noise.

The posterior retains intervals for each discrete point and each Gaussian component, even when several components share a point. The calculation reuses Mixed::which and Gauss::given. All conditional means and covariances are rational. The probabilities generally involve exponentials and square roots. Use their certified bounds. For additional observations, query the original joint with all evidence together. Substituting interval midpoints would change the model. Mixed evidence currently needs a nonsingular observed covariance in each component. Pure Gaussian conditioning accepts consistent singular evidence.

For measured decimals, rat_rounded(x, places) rounds the exact binary input to a decimal grid, breaking ties away from zero. Use iprob_data::number for decimal text, rat_float for the exact binary value, and rat_f64 for display. A rounded measurement should retain its declared precision.

## Execution and replay

The compiler works backwards from selected outputs, then runs the required mechanisms in construction order. A mechanism receives its parents beside the values needed later. After a final use the compiler discards the port. Gaussian execution fuses copying and projection. Mixed execution combines identical kernels exactly. This strategy retains a dense distribution on the current live ports. It is sensitive to scheduling and can be expensive for many simultaneously live ancestors.

Budget entries and operations bound a structural estimate of table and matrix cells and accumulated work. They do not count floating-point operations, bytes or elapsed time. There are limits of 1,536 ports and 32,768 scheduled references, 300 numeric coordinates on a materialized boundary, 512-bit local coefficients and 100,000 mixed terms. A long chain can exceed 300 total variables. A single dense 301-dimensional boundary still fails. Distinct mixture histories can grow exponentially. Refusals do not invoke moment matching or sampling.

The experimental replay record binds the supplied program, including inactive mechanisms, selection, schedule, budget and claim. Pass a trusted independently constructed program, evidence and targets to verify, verify_given or verify_posterior. The checker rederives the schedule and reruns with reversed retained port order. On Gaussian queries this also bypasses the fused kernel. It shares core mathematics with execution. This is deterministic computational replay, with no claim of an independent formal proof of the interval routines, parameters or model assumptions. The legacy finite checker does not accept these records. Keep model and record sizes bounded before parsing. The 4 MiB program and 128 MiB record checks cover serialized payloads, not peak process memory.

## Reproduce

```sh
cargo test --locked -p iprob --test onward
cargo test --locked -p iprob-models --test category --example motion
out=$(mktemp -d)
cargo run --locked -p iprob-models --example motion -- write "$out/proof.json"
cargo run --locked -p iprob-models --example motion -- verify "$out/proof.json"
```
