# Discover and inspect groups

[Open the offline explorer](explorer.html) · [Results and failures](report.md) · [Architecture](architecture.md) · [Benchmark instructions](benchmarks.md)

Start with the explorer. Download or open the HTML file locally in a browser. Choose the spiral or the uniform cloud. Pick two points, change the candidate, and compare the path between them. Turn on axes to see which way local neighborhoods extend. The merge slider replays raw joins, while the named cuts also protect small branches. [Explorer details](../../tools/cluster-explorer/README.md)

![A fitted geometry and three nested cuts](../../benchmarks/cluster-scale/geometry.png)

The orange segments show the 70 largest increases over local distance under each penalty. Green segments show the connections kept by the fitted two-group ridge cut. The second row shows reversible cuts of one forest on development seed 50. There are three points on the wrong arm up to label exchange. This example illustrates a good fit. [See the range across fresh samples](../../benchmarks/clustering/stress.png).

## Fit a table

Run from the workspace root. Use numeric columns with comparable units. Remove identifiers and labels first. Fit any scaling on training rows alone. Here counts give different mass to identical-sized groups.

```sh
cargo build --release -p iprob-clustering
export PATH="$PWD/target/release:$PATH"
dir=$(mktemp -d)
printf 'x,w\n0,1\n1,1\n2,1\n3,1\n4,1\n5,1\n100,2\n101,2\n102,2\n103,2\n104,2\n105,2\n' > "$dir/train.csv"
printf 'x\n101.5\n' > "$dir/test.csv"
iprob-clustering fit "$dir/train.csv" --weight w --k 3 --save "$dir/model.json"
iprob-clustering inspect "$dir/model.json" --row 2 --pair 0 11 --test "$dir/test.csv"
iprob-clustering inspect "$dir/model.json" --simplify trivial
iprob-clustering inspect "$dir/model.json" --observe 0 11 same 3/4
```

Read the JSON fields `status`, `reason`, `selected`, `mass` and `assignments` first. This table yields masses 6 and 12. Row and group numbers start at zero. New observations inherit the closest training row's group, with ties going to the earliest row. A very distant query still gets an assignment. Centers are weighted summaries and can lie in empty space.

- **unsupported** means the one-group option won. Keep it as a legitimate answer. A continuous curve or an unsuitable metric can produce this outcome.
- **ambiguous** means a different partition scored within 0.04 of the winning split. Compare membership under the alternatives and check sensitivity on fresh samples.
- **split** means one partition led by a wider margin. This carries no significance guarantee.
- **updated** and **manual** distinguish external evidence and explicit selection from the original geometry decision.

Inspect `candidates` for boundaries, separation margins, labels and weights. Use `--select NAME` to revisit a candidate and `--simplify NAME` to require coarsening. Add `--details` for individual edges and join sequences on small inputs. Use `--no-ridge` to remove the planar curve assumption from both proposals and scoring. The default neighborhood size is 16 and the search considers up to eight scales per family. Neither is a requested cluster count.

## Optional Python

Install the existing client with `python -m pip install ./python` in a virtual environment. Keep the binary on PATH or set IPROB_CLUSTERING to its path. The client calls Rust and may replay a fit for inspection. Use the in-process Rust API for repeated large queries.

```python
import iprob

rows = [{"x": i % 6 + 100 * (i // 6), "w": i + 1} for i in range(12)]
m = iprob.cluster(rows, k=3, weight="w")
print(m.status, m.information(), m.summary()["mass"])
print(m.explain_pair(0, 11))
print(m.predict([{"x": 101.5}]))
print([(c["name"], c["weight"]) for c in m.alternatives()])
flat = m.simplified()
revised = m.observe_pair(0, 11, same=True, reliability="3/4")
```

Use `m.save(path)` and `iprob.load_cluster(path)` with a fresh file. Archives contain the original data. Protect them accordingly. Only load trusted files. Restoring repeats the fit and updates and checks the resulting choice, labels and weights. Floating-point differences across builds can cause rejection. The CLI and Python add a feature schema around the Rust archive.

## Use the result as information

Run `cargo run -p iprob-clustering --example discover`. The [example](../../crates/iprob-clustering/examples/discover.rs) fits a classifier on separate rows, computes the partition shared by its leaves and the discovered groups, and asks how much a correct decision is worth given just the groups. The answer under those model predictions is exactly 7/26. Simplifying to one group gives zero. This evaluates a specified decision under supplied laws. Estimate real utility separately on held-out outcomes.

For other input formats use Rust. `Cluster::from_distances` accepts an explicit symmetric table and supports assignments on those rows only. `components(space, relation)` returns weak components including isolated rows. Pass the resulting Information or another partition to `fit.compose(&other, true)` for joint distinctions or `false` for shared ones. Align the row order yourself. A matching length alone cannot establish identity.
