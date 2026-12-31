# Cluster explorer

After running the clustering benchmark's baseline data generation and building the release CLI, run from the workspace root with NumPy and Node available.

```sh
python3 tools/cluster-explorer/build.py
node tools/cluster-explorer/check.mjs
```

Open [the standalone HTML](../../docs/cluster/explorer.html) locally. No server or external assets are needed. The two cases use the benchmark cache's original rows. The build checks their alignment with the independent k-means run, then adds reference labels for the spirals after native fitting.

Choose a fitted candidate, inspect a path between two rows, toggle local covariance axes, or replay merges for each edge cost. The reset button restores the native selection. The replay slider is the number of successful joins in the forest. It deliberately shows the raw join order before the small-branch rule. Agreement with A sums candidate weights over partitions that put each point in A's group. This compares memberships independently of arbitrary label numbers. The display rounds floating-point values, including the weighted agreement, and does not claim calibrated uncertainty.

The Node check runs the interaction handlers with lightweight DOM and canvas stand-ins. It replays each fitted cut and checks all connected components against the saved native labels, tests raw merge counts for each forest, changes views and verifies that selecting the same point twice gives complete agreement. It does not test browser rendering.
