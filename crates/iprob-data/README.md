# iprob-data

A dataset owns rectangular UTF-8 cells with unique, nonempty headers. Construct one with `Dataset::new` or `Dataset::from_csv` (comma-delimited with headers and CSV quoting). Row IDs are zero-based source positions. Views borrow cells and IDs in caller order, so a repeated ID represents a repeated observation. Only the observed positions form the finite space. Group keys are raw text, so "1" and "1.0" are distinct categorical values.

```rust
use iprob_data::{Dataset, Encoder, Order};
let d = Dataset::from_csv("time,x,w\n2,3,1\n1,1,2\n3,4,1").unwrap();
let s = d.split(Order::Time("time"), 2, 0).unwrap();
let train = d.view(&s.train).unwrap();
let law = train.measure(Some("w")).unwrap();
let x = train.quantity("x").unwrap();
assert_eq!(law.expectation(x.values()).to_string(), "5/3");
let enc = Encoder::fit(&d, &s.train, &["x".into()]).unwrap();
assert_eq!(enc.transform(&d, &s.test).unwrap()[0][0].to_string(), "4");
```

Splits reserve whole blocks for training and validation, with remaining blocks assigned to test. Blocks are rows for shuffle, distinct nonempty identifiers for groups and distinct numeric times for chronological splits. Equal times stay together. Group sizes may vary. Weighting affects the empirical measure. Counts record unweighted occurrences with an explicit allocation limit. Learners must explicitly support weights to use them for fitting.

Only training IDs establish the schema. Numeric values include exact decimals, fractions and scientific notation. Other columns become sorted one-hot levels with an all-zero code for new categories. Empty fields mean missing, with a zero placeholder and a separate flag if seen during fit. Unexpected missing fields at prediction time are rejected. An entirely empty training column defaults to numeric with the flag. A raw view groups empty values together and rejects them in quantities or weights. All transforms produce dense rows, so avoid identifier columns and unbounded categorical domains. Output labels must remain unique after encoding.
