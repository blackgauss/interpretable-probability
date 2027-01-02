# How far does one exact query scale?

A binary chain of 128 nodes has 2^128 assignments. Its last marginal took **758 additions and multiplications** and four peak tracked entries. The largest local conditional had four cells. The bound plan returned the exact law in 1.29 ms. Compilation took 50 ms and proof generation 274 ms. For a single request, the hand-written Arrow fold (1.65 ms) is simpler and cheaper. Reusing the compiled plan avoids recompilation. A narrow query does not guarantee a cheap certificate.

## Reproduce

Follow the [protocol](scale-protocol.md) on Linux from the repository root. No dataset, Python or network service is required.

```bash
cargo test --locked -p iprob-models --release --example scale
out=$(mktemp -d)
bash scripts/composition-scale.sh "$out"
sha256sum "$out/model.json" "$out/proof.json"
```

The [driver](../../scripts/composition-scale.sh) writes system.txt, measurements.jsonl and the last depth-64 model and proof. The [example](../../crates/iprob-models/examples/scale.rs) checks each successful case against direct diagram execution and verifies the proof. For a single chain output it also compares an Arrow fold and an independent recurrence starting at the first label with probability one and applying p′ = (p + 1/width)/2 componentwise. For fan-out n it checks that all children are true with probability ((1/4)^n + (3/4)^n)/2. Redrawing the common bit per child would incorrectly give (1/2)^n. The alternatives test encodes expert rows in one channel and checks their uniform average, 1/2.

Three rounds passed on Linux x86-64, Ryzen 9 5900HS, rustc 1.100.1, release profile, one Rayon worker, default budgets. Of 72 fresh processes, 63 checked successful inference, three independently reconstructed the expected model and query and replayed the saved proof (median 66,109 µs including loading, maximum 23,320 KiB), and six checked refusals.

* Depth 129 passed shape estimation but compilation rejected the expression wire limit (maximum 5,448 KiB). Shape alone cannot certify executable plans.
* All 16 octal outputs require 8^16 cells. Under a 512 MiB address-space cap, both estimate and compile rejected the output table before allocation (maximum 4,268 KiB).
* With 512 unused children the same 16 live nodes and 86 arithmetic operations survived. Compilation and verification still handled the complete input. After restricting direct execution to active nodes, median direct time on this case fell from 10,076 to 922 µs across two separate three-round sweeps. Other changes and machine load were uncontrolled.
* Increasing requested outputs from one to eight grew the required binary answer from two to 256 entries. A graph that is cheap for one question can still be expensive for another.

Depth-64 SHA-256 digests for comparison within this revision

```text
d6ece96704e65a1eabd5874f44a205861fd0f9890f1e90d6effdaea4747f4ed7  model.json
ff08a19434b53035e03c3c039d0da2caa5193401cb59ea25b0f294eccd4ed69e  proof.json
```

## Cost by phase

Medians in µs per process. Freeze includes save and reload. Ten totals ten further evaluations of the bound plan. Direct includes preflight and reconstruction. Arrow includes creating the manual chain and omits unused children. Proof includes reevaluation. RSS is maximum Linux VmHWM in KiB across whole processes including all comparisons and proof handling. Runs used a shared machine. Treat small timing differences as noise.

| Sweep | Size | Build | Freeze | Estimate | Compile | Run | Ten | Direct | Arrow | Proof | Verify | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| depth | 8 | 141 | 114 | 36 | 416 | 36 | 263 | 111 | 35 | 1736 | 900 | 4960 |
| depth | 16 | 161 | 156 | 49 | 1223 | 72 | 880 | 268 | 107 | 4923 | 3054 | 6248 |
| depth | 32 | 202 | 331 | 125 | 3090 | 139 | 1270 | 642 | 163 | 17469 | 11178 | 10460 |
| depth | 64 | 272 | 593 | 113 | 11338 | 401 | 3985 | 1335 | 488 | 80744 | 49193 | 26336 |
| depth | 128 | 441 | 1124 | 227 | 49914 | 1290 | 12216 | 3952 | 1650 | 273773 | 190575 | 87032 |
| width | 2 | 143 | 160 | 57 | 964 | 61 | 538 | 256 | 72 | 5479 | 3515 | 6196 |
| width | 4 | 162 | 331 | 56 | 1534 | 235 | 2453 | 478 | 117 | 7203 | 4945 | 6708 |
| width | 8 | 294 | 1535 | 62 | 2717 | 949 | 10030 | 1471 | 279 | 13338 | 12808 | 8048 |
| alternatives | 2 | 71 | 53 | 39 | 147 | 14 | 51 | 40 | – | 306 | 233 | 4400 |
| alternatives | 4 | 78 | 52 | 32 | 151 | 20 | 103 | 48 | – | 445 | 227 | 4412 |
| alternatives | 8 | 95 | 69 | 39 | 163 | 35 | 275 | 91 | – | 556 | 404 | 4424 |
| fan | 2 | 137 | 67 | 53 | 269 | 42 | 222 | 103 | – | 789 | 483 | 4512 |
| fan | 4 | 119 | 102 | 79 | 472 | 48 | 350 | 213 | – | 1747 | 1029 | 4912 |
| fan | 8 | 217 | 207 | 248 | 1377 | 110 | 868 | 428 | – | 3594 | 2780 | 5880 |
| fan | 16 | 223 | 305 | 411 | 3415 | 189 | 1712 | 1165 | – | 11787 | 12791 | 9180 |
| outputs | 1 | 199 | 239 | 88 | 1530 | 84 | 535 | 231 | 70 | 3970 | 2465 | 6252 |
| outputs | 2 | 189 | 247 | 83 | 933 | 63 | 524 | 226 | – | 4375 | 2387 | 6240 |
| outputs | 4 | 134 | 156 | 46 | 897 | 95 | 816 | 229 | – | 4260 | 2675 | 6248 |
| outputs | 8 | 129 | 155 | 40 | 936 | 1353 | 13906 | 1209 | – | 10806 | 6208 | 6288 |
| irrelevant | 64 | 389 | 691 | 65 | 1973 | 70 | 568 | 283 | 72 | 4361 | 4932 | 7040 |
| irrelevant | 512 | 2183 | 5034 | 209 | 17011 | 107 | 690 | 922 | 74 | 4945 | 18611 | 12280 |

## Structural costs

Local counts the largest stored conditional in cells. Forecast is the shape estimate of peak table size. Largest and Peak are execution counters for largest intermediate and peak tracked entries respectively. These exclude compiler and proof allocations. Ops sums additions and multiplications. Bits shows numerator/denominator counter maxima. Final three columns are compact JSON byte counts. Proof size grew almost fourfold from depth 64 to 128 despite constant table width.

| Sweep | Size | Nodes | Live | Local | Forecast | Largest | Peak | Ops | Bits | Model | Packet | Proof |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| depth | 8 | 8 | 8 | 4 | 4 | 2 | 4 | 38 | 8/10 | 1273 | 1316 | 8762 |
| depth | 16 | 16 | 16 | 4 | 4 | 2 | 4 | 86 | 16/18 | 2568 | 2595 | 23197 |
| depth | 32 | 32 | 32 | 4 | 4 | 2 | 4 | 182 | 32/34 | 5176 | 5171 | 72842 |
| depth | 64 | 64 | 64 | 4 | 4 | 2 | 4 | 374 | 64/66 | 10392 | 10323 | 255111 |
| depth | 128 | 128 | 128 | 4 | 4 | 2 | 4 | 758 | 128/130 | 20935 | 20738 | 954297 |
| width | 2 | 16 | 16 | 4 | 4 | 2 | 4 | 86 | 16/18 | 2568 | 2595 | 23197 |
| width | 4 | 16 | 16 | 16 | 16 | 4 | 8 | 396 | 17/20 | 3964 | 3991 | 28029 |
| width | 8 | 16 | 16 | 64 | 64 | 8 | 16 | 1688 | 18/22 | 9876 | 9903 | 43903 |
| alternatives | 2 | 2 | 2 | 4 | 4 | 2 | 4 | 6 | 1/3 | 311 | 365 | 2338 |
| alternatives | 4 | 2 | 2 | 8 | 8 | 2 | 4 | 14 | 4/5 | 367 | 421 | 2468 |
| alternatives | 8 | 2 | 2 | 16 | 16 | 2 | 4 | 30 | 6/7 | 479 | 533 | 2732 |
| fan | 2 | 4 | 4 | 8 | 8 | 4 | 8 | 26 | 4/6 | 635 | 694 | 3915 |
| fan | 4 | 8 | 8 | 8 | 8 | 8 | 16 | 62 | 8/10 | 1277 | 1336 | 7995 |
| fan | 8 | 16 | 16 | 8 | 8 | 8 | 16 | 134 | 16/18 | 2561 | 2620 | 20209 |
| fan | 16 | 32 | 32 | 8 | 8 | 8 | 16 | 278 | 32/34 | 5152 | 5211 | 61181 |
| outputs | 1 | 16 | 16 | 4 | 4 | 2 | 4 | 86 | 16/18 | 2568 | 2595 | 23197 |
| outputs | 2 | 16 | 16 | 4 | 4 | 4 | 6 | 84 | 16/18 | 2568 | 2595 | 23148 |
| outputs | 4 | 16 | 16 | 4 | 16 | 16 | 18 | 116 | 17/20 | 2568 | 2595 | 23506 |
| outputs | 8 | 16 | 16 | 4 | 256 | 256 | 258 | 1836 | 20/24 | 2568 | 2595 | 34250 |
| irrelevant | 64 | 80 | 16 | 4 | 4 | 2 | 4 | 86 | 16/18 | 11454 | 11481 | 32083 |
| irrelevant | 512 | 528 | 16 | 4 | 4 | 2 | 4 | 86 | 16/18 | 74138 | 74165 | 94767 |
