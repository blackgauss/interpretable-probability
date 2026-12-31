# iprob-clustering

Native Rust discovery of finite partitions from numeric observations. The crate proposes sparse geometric connections, retains alternative cuts, and can decline to split. Python is optional.

```rust
use iprob_clustering::{Cluster, Config};

let x = (0..12).map(|i| vec![(i % 6 + 100 * (i / 6)) as f64]).collect();
let fit = Cluster::fit(x, None, Config { k: 3, ..Config::default() }).unwrap();
assert_eq!(fit.selected().groups, 2);
assert_eq!(fit.predict(&[vec![104.5]]).unwrap(), [1]);
```

[Guide](../../docs/cluster/README.md) · [Exact and numerical operations](../../docs/cluster/architecture.md) · [Results](../../docs/cluster/report.md)
