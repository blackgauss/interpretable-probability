"""Generate Markdown from per-fit measurements."""

import csv
from statistics import mean


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def avg(rows, key):
    xs = [float(r[key]) for r in rows if r[key]]
    return f"{mean(xs):.3f}" if xs else "—"


def table(header):
    print("| " + " | ".join(header) + " |")
    print("|---" + "|---:" * (len(header) - 1) + "|")


def row(cols):
    print("| " + " | ".join(map(str, cols)) + " |")


native = read("native")
base = read("base")
pool = read("competition")
cand = read("candidates")
cases = list(dict.fromkeys(r["case"] for r in native))
assert (
    len(native) == len(cases) * 5
    and len(base) == len(native) * 8
    and len(pool) == len(native)
)
methods = list(dict.fromkeys(r["method"] for r in base)) + ["iprob"]
print(
    "# Results over five seeds\n\n[Protocol and interpretation](../../docs/cluster/benchmarks.md)\n"
)
print(
    "## Adjusted Rand index\n\nKMeans, Ward, spectral and GMM get the target count. Oracle uses external labels to choose the best iprob candidate after fitting. It is a diagnostic upper bound. The bridge score excludes bridge points.\n"
)
table(["Data", *methods, "Oracle"])
for name in cases:
    results = [r for r in base + native if r["case"] == name]
    if results[0]["ari"]:
        row(
            [
                name,
                *[
                    avg([r for r in results if r["method"] == m], "ari")
                    for m in methods
                ],
                avg([r for r in pool if r["case"] == name], "best_ari"),
            ]
        )
print(
    "\n## Two-group proposals\n\nCells show mean external agreement and number of seeds that actually produced this cut. Different support makes direct comparisons conditional. Missing proposals are never replaced by hand-picked cuts.\n"
)
experts = sorted({r["name"] for r in cand if r["name"].endswith("-2")})
table(["Data", *experts])
for name in cases:
    line = [name]
    for method in experts:
        group = [
            r for r in cand if r["case"] == name and r["name"] == method and r["ari"]
        ]
        line.append(f"{avg(group, 'ari')} ({len(group)})" if group else "—")
    if any(v != "—" for v in line[1:]):
        row(line)
print(
    "\n## Native decisions and competition\n\nHard error compares pair membership with the generator. Soft Brier uses weighted co-assignment. Medoid chooses the candidate minimizing squared discrepancy to the weighted co-assignment matrix. The last two scores use external labels only for evaluation.\n"
)
table(
    [
        "Data",
        "One group / 5",
        "Mean groups",
        "Largest share",
        "Stability",
        "6-NN retained",
        "Pair error",
        "Soft Brier",
        "Medoid ARI",
        "Seconds",
    ]
)
for name in cases:
    group = [r for r in native if r["case"] == name]
    c = [r for r in pool if r["case"] == name]
    row(
        [
            name,
            sum(float(r["k"]) == 1 for r in group),
            *[avg(group, m) for m in ("k", "largest", "stability", "retained")],
            *[avg(c, m) for m in ("pair_error", "soft_brier", "medoid_ari")],
            avg(group, "seconds"),
        ]
    )
print(
    "\n## Held-out observations\n\nARI uses the same nearest training row extension across methods. Native ARI uses the package assignment rule. Probe accuracy uses training labels after fitting to assign each group its majority class.\n"
)
table(["Data", *methods, "Native ARI", "iprob probe", "Constant"])
for name in cases:
    group = [r for r in native + base if r["case"] == name]
    if group[0]["transfer"]:
        row(
            [
                name,
                *[
                    avg([r for r in group if r["method"] == m], "transfer")
                    for m in methods
                ],
                *[avg(group[:5], m) for m in ("native_transfer", "probe", "constant")],
            ]
        )

print(
    "\n## Held-out pair prediction\n\nAll candidates use the shared nearest-row extension. The medoid is fixed using the original, unlabeled fitting pairs.\n"
)
table(["Data", "Selected error", "Weighted Brier", "Medoid ARI"])
for name in cases:
    group = [r for r in pool if r["case"] == name]
    if group[0]["holdout_error"]:
        row(
            [
                name,
                *[
                    avg(group, m)
                    for m in ("holdout_error", "holdout_brier", "holdout_medoid")
                ],
            ]
        )
