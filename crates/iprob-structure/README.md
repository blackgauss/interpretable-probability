# Finite structure learning

Use this experimental Rust library when the observations are complete binary vectors and the question is whether an observed tree or a latent probability diagram can explain them. The supervised alternative predicts the last bit by routing its features through an iprob-learning tree. Each path may select a constant explanation.

```rust
use iprob_structure::{evidence::Evidence, search, quotient};
use iprob_compiler::{Budget, certify, verify};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let split = |start| Evidence::new(
        (0..80).map(|i| vec![i%2, i/2%2, i%2]).collect(),
        (start..start+80).collect(), vec![1;80], 64);
    let mut train = split(0)?;
    let val = split(80)?;
    let pair = train.witness(&[0,2])?;
    assert_eq!(pair.sign,1.0);
    let (bank, evidence) = search::screen(&train);
    let mut session = search::Session::new(&train,&val,17)?;
    let (slot, comparison) = session.compare(bank,&[0,1],Some(Budget::default()))?;
    let winner = session.fitted(slot).unwrap();
    let packet = winner.packet();
    let proof = certify(&packet)?;
    verify(&packet,&proof)?;
    let tree = quotient::fit(&train,&val)?;
    let rows = [[1,0], [0,1]];
    let answers = quotient::predict_inputs(&tree,rows.iter().map(|r|r.as_slice()))?;
    assert_ne!(answers[0].1,answers[1].1);
    verify(&tree,&certify(&tree)?)?;
    Ok(())
}
```

Use Evidence::from_view for named binary fields, an integer source and optional positive integral frequencies. The support of one source remains one source regardless of multiplicity. The cache belongs to one immutable fold. The limit counts witnesses (up to 65,536, each with at most sixteen cells). Exact counts include sampling zeros. The sign standard error assumes independent sources and is descriptive for a selected witness. Pair scores are numerical. The wide screen tests every pair and retains up to twelve outside witnesses per association, with a 0.18 association floor and 0.15 cross-minor tolerance. Bit packing accelerates unit weights. General frequencies stream the rows. Storage includes quadratic pair matrices. No joint of all measured bits is required.

Session compares up to 64 distinct ordered specs on fixed training and validation folds. It memoizes validation losses and fits, never test rows. The same named spec with different wiring misses. Changing data, folds or optimizer seed requires a new session. To revise, use Spec::edit and Revision::undo. To propose internal separators call edits::recursive on a complete, unweighted training sample and a nonempty leaf grouping, then compare the returned specs alongside simpler ones. Weighted callers should use screen and explicit edits. For an incremental optimizer start, call Spec::fit_weighted with a previous diagram. All expectations are regenerated. Keep warm and cold comparisons separate. See the recursive example for additional bounded reconnect proposals.

Selection uses source-clustered paired differences and the simplest eligible model. Rejection by the compiler's shape forecast, statistical rejection, and failure of an exact execution budget have different meanings. Pass None to preserve statistically eligible models regardless of lowering support. Always run the bound compiler with the actual requested budget before claiming executability. The standard certificate answers the first observed pair and second marginal plus the first hidden posterior when available. Custom questions use iprob_compiler::compile and verify_query. Store the expected packet separately from the proof. Tree routing is checked against its saved conditional on every prediction. Certificates cover the block law and its query. They cannot establish the identity of a real-world factor.

Use validated Evidence, Session, Spec edits and predict_logs at application boundaries. The low-level free functions accepting raw matrices, Data, or aligned score vectors preserve the original research harness assumptions and may panic on invalid inputs. The fixed legacy bank, greedy mixture weights and generator-specific settings remain research helpers. Use positive complete integer frequencies, at most 100,000 rows, 1,024 bits and 16,777,216 input cells per fold. Joint EM is approximate. Only frozen rational predictions have exact semantics.

The independent downstream example in benchmarks/structure/client shows persistence and fresh-process replay. No Python dependency is needed for either client.
