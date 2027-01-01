# Three questions you can run

Start in the source root. Use the two fetch commands in the [README](../README.md) once while online. Then run `CARGO_NET_OFFLINE=true bash scripts/tour.sh`. This builds [a separate Cargo project](../examples/tour/src/main.rs), uses only declared public dependencies and checks all three answers and the Rust code in the guides. The shell script uses a temporary directory. To keep the artifacts, run the commands below in order from the source root, or replace `target/demo` with a new output path. Files of the same names are overwritten.

## Would a second display help?

```sh
cargo run --release --locked --manifest-path examples/tour/Cargo.toml -- decision
```

| Observation | Best expected accuracy |
|---|---:|
| None | 4/5 |
| One lamp | 22/25 |
| Two identical displays | 22/25 |

The posterior given a light is 2/3. The program also checks zero-support and invalid-dimension cases. [Work through the calculation](first-principles.md) before changing a payoff or assuming independent readings.

## Should we keep a split?

```sh
cargo run --release --locked --manifest-path examples/tour/Cargo.toml -- table target/demo
```

The seven synthetic records are in the consumer. Each day has different people except for one person returning on day two with weight 50. The group and time split excludes that record. The program checks the IDs before fitting. It projects away person and day, reserves the count as a weight, and learns from the remaining feature x. Two training rows carry mass eight each.

| Predictor | Day 2 validation loss | Day 3 test loss |
|---|---:|---:|
| Split on x | 2 | 0 |
| Constant | 1/2 | 1/2 |

Validation selects depth zero. The saved model predicts (1/2, 1/2) after reload. Its explanation reports two training rows with weighted totals (8, 8). The loss sums squared errors across both classes. The relationship reverses on day two and returns on day three. The deeper model wins on day three. Selecting it after seeing that result would spend the test set.

With the [optional client](../python/README.md) installed, try the same already-separated training and validation rows.

```python
import iprob
train = [dict(x=0,y="no",n=8), dict(x=1,y="yes",n=8)]
valid = [dict(x=0,y="yes",n=3), dict(x=1,y="no",n=3)]
model = iprob.classifier(min_leaf=1).fit(train, "y", weight="n",
    validation=valid, validation_weight="n")
assert model.predict_proba([dict(x=0)]) == [[0.5, 0.5]]
```

## Verify a small answer in a large space

```sh
cargo run --release --locked --manifest-path examples/tour/Cargo.toml -- query target/demo
cargo run --release --locked --manifest-path examples/tour/Cargo.toml -- verify target/demo
```

A fair bit x0 feeds every child. The first child x1 has probabilities (1/4, 3/4) under zero and (1, 0) under one. Multiplying each row by 1/2 gives the joint **(1/8, 3/8, 1/2, 0)** in last-index-fastest order. The consumer checks those four cells against both compiled runs.

| Binary variables | Joint size | Peak plan entries | Proof bytes at baseline |
|---:|---:|---:|---:|
| 2 | 4 | 4 | 1,927 |
| 80 | 2^80 | 4 | 6,989 |

The entry count measures intermediate arithmetic, not process memory. Both runs reject a one-entry budget. The second process reconstructs the expected model and query independently, verifies the record and checks that changing the output order or the answer fails. The certificate covers the declared calculation. An incorrect scientific assumption could still yield a valid proof.

The `legacy` command checks a frozen table and both proofs generated from the same consumer on 91619af. These small synthetic fixtures carry no user records.

[Back to the guide](../README.md)
