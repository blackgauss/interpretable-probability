# Composing fitted mechanisms

Suppose two lamps light up. Does the second lamp tell us anything new? A good answer depends on whether the lamps have independent errors, share a faulty sensor or simply display the same reading. The experimental Rust crate **iprob-models** lets a client state those distinctions, fit individual parts, combine them and ask about an intermediate variable after seeing the outputs.

Start at the workspace root with stable Rust and Cargo. Fetch both lockfiles once while connected.

```sh
cargo fetch --locked
cargo fetch --locked --manifest-path examples/composition/Cargo.toml
bash scripts/composition.sh fast
```

The last command runs offline on CPU. Cold builds take longer. It prints a fresh artifact directory, runs the [external client](../../examples/composition/src/main.rs) in separate producer and verifier processes, exercises the fitted examples, and checks a 64-variable chain. Inspect model.json and proof.json in each of pair, hidden and chain. The hidden example refits a seeded mixture and checks its posterior against the original Diagram. To specify an output location append a new absolute directory to the command.

For the full reproduction on Linux, use the following after the same fetches. It adds release sweeps and retrieves the public UCI archive with curl, sha256sum and unzip. The script uses a Bash address-space limit for the adversarial case. No Python, GPU or sibling checkout is involved.

```sh
CARGO_BUILD_JOBS=4 bash scripts/composition.sh full
```

## The smallest useful interface

A component owns a list of local arrows in application order. An input has an ordered space and no row. An output is a reference. An entire fitted component can therefore become part of another without first evaluating its predictions. Include it once per fresh instance. Resolve a public output and pass its node name to each consumer that should see the same realized value.

```rust
use iprob::{Arrow, Counts, Space};
use iprob_models::{Model, Budget, Query, Res};

fn main() -> Res<()> {
    let h = Space::numbered("h", 2)?;
    let y = Space::numbered("y", 2)?;
    let fit = Counts::new(&h, &y, &[vec![8, 2], vec![2, 8]])?.frequencies()?;
    let mut part = Model::new();
    part.input(&h)?;
    part.add("reading", &["h"], &fit, "training counts 8/2 and 2/8")?;
    part.expose("signal", "reading")?;

    let mut pair = Model::new();
    pair.add("source", &[], &Arrow::uniform(&h)?, "assumed fair")?;
    pair.include("left", &part, &[("h", "source")])?;
    pair.include("right", &part, &[("h", "source")])?;
    let q = Query::new(&["source"], &[
        (pair.output("left.signal")?, "1"),
        (pair.output("right.signal")?, "1"),
    ]);
    let b = Budget::default();
    let plan = pair.compile(&q, b)?;
    let (answer, counts) = plan.run()?;
    assert_eq!(answer[1].to_string(), "16/17");
    assert_eq!(pair.verify(&q, b, &plan.proof()?)?, answer);
    println!("{} active kernels", counts.nodes);
    Ok(())
}
```

The source generating the two conditionals is explicit. If the source is known at input time, use part.bind(&[("h", "1")]) instead. With an open parent, bind later by name. An unbound port anywhere prevents inference. A supplied distribution is an ordinary Arrow::state wired upstream. Binding is substitution for an external argument. Conditioning learns about an existing random variable. Intervention would replace a mechanism and requires its own causal assumptions.

## Why the wiring matters

For a frozen component with inputs u, local laws K and topologically ordered internal variables x, the conditional mass of a complete assignment is

```text
P(x | u) = product over i of K_i(x_i | parents_i).
```

Each local row sums to one. Summing out the last draw removes its factor, and repeating proves normalization. Inclusion substitutes earlier variables for inputs, renames private variables and appends normalized factors. This preserves acyclicity. A deterministic map contributes an indicator. Summing out an intermediate state gives ordinary Arrow::then. Reordering the parentheses of a serial chain changes the order of finite sums. It preserves the law when the same variables are identified. Independent parallel draws give Arrow::beside. A common source must appear once in the product, even when several branches read it.

For example, suppose P(H=1) = 1/3. A copy agrees with its source with probability one. A new draw with identical parameters agrees with probability (2/3)² + (1/3)² = 5/9. Now let a noisy channel return one with probabilities 1/5 or 4/5 according to H. Averaging over H yields 2/5. Choosing its most likely value first yields 1/5. Two independent errors given one H yield two successes with probability 6/25. Independent fresh sources yield 4/25. Marginal forecasts alone cannot tell us which answer to use.

With a fair source the odds after two reports equal the prior odds times two likelihood ratios. The second ratio must condition on the first report. For independent errors given the source, two positives give 1 × 4 × 4 = 16, hence 16/17 posterior probability. For a copy, the second factor is 1/1. A negative after a positive gives odds 1. Impossible evidence has zero mass and no posterior. If an alternative has zero likelihood, report the masses directly or mark the odds undefined. The external example checks the reconstruction in the displayed order. Reordering evidence can move individual contributions while preserving the posterior.

## Which quantity moves between stages?

* A **random label** flows along one wire. A query sums over all supported labels. Reading that wire twice preserves dependence.
* A **forecast** may itself be observed. A downstream learner can split on the number 2/5. The [learning examples](learning.md) keep one row per record and train each stage on a disjoint population. They export finite dictionaries of scores. A scoring rule measures agreement with later outcomes. It does not make a score a posterior on model truth.
* A **realized observation** can enter evidence. Two summaries computed from one observation carry shared information. To combine them supply a generative graph or a joint coupling. Multiplying their posterior rows generally counts the shared information twice.

For an uncertain choice C, the switch returns whichever branch has its index. A fixed prior gives a mixture. A conditional arrow gives a context-dependent gate. Observations can update the choice. In the [persistence example](../../crates/iprob-models/examples/persistence.rs), observing success moves an active-state probability from 1/3 to 2/3. If the same state persists, the next success probability is 3/5. With fresh choices given context it stays 2/5. Each step uses fresh noise and the same parameter values. A declared finite horizon keeps the graph acyclic. Editing a stored coefficient does not automatically retie other copies. Rebuild from the common parameter source.

## Further reading
* [Categorical wiring, Gaussian diagrams and mixed posteriors](category.md)

* [Architecture and proof boundary](architecture.md) and [fitted adapters](adapters.md)
* [Learning results](learning.md) and [scaling measurements](scale.md)
* [Readiness review](readiness.md), [initial audit](audit.md) and [exact regression oracles](../../crates/iprob-models/tests/laws.rs)
