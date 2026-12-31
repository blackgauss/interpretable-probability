# Which abstractions transfer?

Run from the repository root. The SVG argument is optional. It writes a grid of
actual partitions for seed 71, including the failure cases.

```sh
cargo test -p iprob-learning --example transfer
cargo run --profile test -p iprob-learning --example transfer -- /tmp/transfer.svg > /tmp/transfer.csv
```

Both applications take a finite space of observations and use the same
`Information` API to inspect what each representation retains. Clustering
discovers a partition of one population. Predicting a transition on a new
map needs a rule for assigning a new observation. The existing supervised
`Model` gives that rule and induces information on a new space with
`Model::information`. The two tasks need different proposals and objectives.

## Recovering curves

For each seed 71–75, draw 250 points per curve using one uniform draw in
each of 250 parameter intervals. Shuffle all observations. The rings have
radii 1 and 2. The moons are offset semicircles. The spirals turn 1.6 times
at radii 0.14 to 1.14. Add independent uniform coordinate noise within
±0.018 or ±0.13 for the stress case. Geometry uses f64. The sparse graph
connects each point to its k nearest neighbors, including ties and ignoring
direction. Disjoint edge batches define partitions. Repeated
`Information::shared` merges overlapping groups transitively. Independent
flood fill checks every result and `tells` checks coarsening as k increases.

The graph methods receive neither labels nor a cluster count. The comparison
uses Euclidean two-means with the correct number of clusters, ten starting
pairs and 60 iterations. The lowest within-cluster sum of squares wins.
Adjusted Rand index uses pair counts from the common refinement with the
generating labels. The following values average over five seeds.

| Cloud | Two-means | Graph k=6 | Graph k=12 |
|---|---:|---:|---:|
| Rings | −0.002 | 1 | 1 |
| Moons | 0.253 | 1 | 1 |
| Spirals | 0.008 | 1 | 0 |
| Noisy spirals | 0.011 | 0 | 0 |

Both graph failures merge the arms into one component. Neither neighborhood
size was selected with a label-based criterion. This is transductive, and
the experiment's brute-force neighbor search costs quadratic distance
evaluations. Uneven sampling, bridges and noise undermine connectivity.
These results do not establish an automatic scale selection rule.

Cloud CSV fields are type, shape, seed, method, group count and ARI. The
SVG shows ARI above each cloud. Colors identify groups within each panel.

## Predicting movement on held-out layouts

Use a 5 by 3 grid divided by a wall with one door. Place a key in one of
five left-side cells excluding the starting cell. The three possible door
heights give 15 distinct layouts. Shuffle them separately for each seed,
train on nine and test on six. Map splits overlap across seeds. Each map
has 12 independent 48-step random walks starting at (1,1), giving 5,184
training and 3,456 test transitions per seed. The key sets a permanent
inventory bit for the episode. The inventory determines whether entering
a door succeeds. Before each action the sensor sees only the destination
tile type (empty, wall, door or key). The model gets neither coordinates,
map ID nor inventory.

Fit the same native classifier at depth at most 5 and minimum leaf size 8.
The constant baseline gets a zero column. Current gets only the sensor
reading. One-step adds the previous reading. History adds four indicators
for which tile types have been observed strictly before this action.
No feature uses future readings. Scores are mean proportions over five seeds.

| Inputs | Accuracy | Door accuracy | Binary Brier | Mean groups on test |
|---|---:|---:|---:|---:|
| Constant | .61655 | .73235 | .23649 | 1 |
| Current | .99057 | .73235 | .00693 | 4 |
| One-step | .99161 | .76210 | .00640 | 6.4 |
| History | 1 | 1 | 0 | 5 |

Averaging across all actions hides the difficult cases. Only 122.4 of
3,456 transitions per split on average attempt door entry. On seed 71 the
observed door path checks the current tile code against 1/2 and 3/2 and
then splits on whether a key was previously seen. The history partition
determined every test outcome in each run, checked by `Information::tells`.

The history update was engineered. Seeing the key as the destination
guarantees pickup because entering the key tile always succeeds. A separate
test reconstructs the inventory from earlier observations and checks both
door outcomes. A consumable key or failed pickup would invalidate this
summary. The result is one-step transfer under fixed dynamics, without
learning a memory update, policy or a general world simulator.

Map CSV fields are type, task, seed, method, groups on test, accuracy, door
accuracy, Brier, door count and whether test groups determine outcomes.
