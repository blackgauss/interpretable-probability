"""Compute paired summaries and galleries solely from recorded native runs."""

import csv
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from gallery import cache, here, measure, methods, names
from scipy.optimize import linear_sum_assignment


def read(key):
    with (here / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


pilot = read("pilot")
fresh = read("fresh")
real = read("real")
ink = "#133349"
teal = "#11786c"
orange = "#c95126"
paper = "#f6f8f8"
palette = [
    teal,
    orange,
    "#6e5da7",
    "#a6932b",
    "#a44071",
    "#519f37",
    "#4b74b2",
    "#866744",
]


def draw(a, x, y, z):
    groups = np.unique(z)
    ref = np.unique(y[y >= 0])
    mat = np.array([[np.sum((z == g) & (y == h)) for h in ref] for g in groups])
    r, c = linear_sum_assignment(-mat)
    colors = dict(zip(groups[r], c))
    for g in groups:
        if g not in colors:
            colors[g] = next(j for j in range(10) if j not in colors.values())
    a.scatter(
        *x.T,
        c=[palette[colors[g] % 8] if g >= 0 else "#abb8be" for g in z],
        s=6 if len(y) > 100 else 14,
        alpha=0.9,
        lw=0,
    )
    a.set_aspect("equal", adjustable="datalim")
    a.axis("off")


def gallery(rows, title, dest):
    fig, axs = plt.subplots(
        len(rows),
        5,
        figsize=(12, 1.92 * len(rows) + 1.5),
        squeeze=False,
        facecolor=paper,
    )
    h = fig.get_figheight()
    fig.subplots_adjust(
        left=0.13, right=0.98, top=1 - 1.36 / h, bottom=0.5 / h, hspace=0.36, wspace=0.1
    )
    fig.text(0.03, 1 - 0.38 / h, title, fontsize=17, weight="bold", color=ink)
    fig.text(
        0.03,
        1 - 0.68 / h,
        "Adjusted Rand agreement   /   Labels only for external scoring, color matching and oracle   /   Gray bridge points excluded from scoring",
        fontsize=10,
        color=ink,
    )
    for i, d in enumerate(rows):
        case = d["case"]
        s = d["seed"]
        with np.load(cache / f"{case}-{s}.npz") as data:
            x = data["x"]
            y = data["y"]
            for j, k in enumerate(["y", "native", "code", "guarded", "oracle"]):
                a = axs[i, j]
                z = data[k]
                if i == 0:
                    a.text(
                        0.5,
                        1.12,
                        ["Reference", "Geometry", "Gaussian code", "Guarded", "Oracle"][
                            j
                        ],
                        ha="center",
                        transform=a.transAxes,
                        fontsize=12,
                        weight="bold",
                        color=teal if j == 3 else ink,
                    )
                if j == 0:
                    a.text(
                        -0.03,
                        0.5,
                        case + (f"\nseed {s}" if int(s) > 0 else ""),
                        transform=a.transAxes,
                        ha="right",
                        va="center",
                        color=ink,
                        fontsize=11,
                        weight="bold",
                    )
                if j:
                    if d[k]:
                        assert measure(y, z) == float(d[k])
                        label = d[k + "_id"] + f"   {float(d[k]):.3f}"
                    else:
                        label = d[k + "_id"] if j != 4 else "no target"
                    a.text(
                        0.5,
                        -0.11,
                        label,
                        transform=a.transAxes,
                        ha="center",
                        color=teal if j == 3 else ink,
                        fontsize=9,
                        weight="bold" if j == 3 else "normal",
                    )
                    if j == 4 and not d[k]:
                        a.axis("off")
                        continue
                draw(a, x, y, z)
    fig.savefig(here / f"{dest}.png", dpi=146, bbox_inches="tight")
    plt.close(fig)


def vec(rows, key):
    return np.array([float(r[key]) for r in rows])


def delta(r):
    return float(r["guarded"]) - float(r["native"])


def metric(r, k):
    return float(r[k]) if r[k] else int(r[k + "_groups"]) > 1


listed = [
    *methods,
    "oracle",
    "KMeans",
    "Ward",
    "DBSCAN",
    "HDBSCAN",
    "Spectral",
    "GMM",
    "graph6",
    "graph12",
]
data = [*fresh, *real]
targets = [d for d in fresh if d["native"]]
controls = [d for d in fresh if not d["native"]]


def by_case(rows, name):
    return [d for d in rows if d["case"] == name]


with (here / "summary.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "case",
            "metric",
            "n",
            *listed,
            "pair_delta_sd",
            "improved",
            "worse",
            "native_stability",
            "guarded_stability",
        ]
    )
    for name in [*names, "HAR", "Wine", "Labeled", "Controls"]:
        a = (
            targets
            if name == "Labeled"
            else controls
            if name == "Controls"
            else by_case(data, name)
        )
        e = np.array([metric(r, "guarded") - metric(r, "native") for r in a])
        w.writerow(
            [
                name,
                "ARI" if a[0]["native"] else "multiple groups",
                len(a),
                *[
                    ""
                    if k == "oracle" and not a[0]["native"]
                    else round(np.mean([metric(r, k) for r in a]), 5)
                    for k in listed
                ],
                round(e.std(ddof=1), 5),
                int(sum(e > 0)) if a[0]["native"] else "",
                int(sum(e < 0)) if a[0]["native"] else "",
                *[
                    round(vec(a, k + "_stability").mean(), 4)
                    for k in ["native", "guarded"]
                ],
            ]
        )
for lo, hi in [(0, 6), (6, 12)]:
    gallery(
        pilot[lo:hi],
        "Historical gallery   /   500 points, seed index 0",
        f"gallery{lo // 6 + 1}",
    )
diff = sorted([r for r in targets if delta(r) != 0], key=delta)
if diff:
    gallery(
        diff[:2] + diff[-2:], "Four of eight gains on 100 held-out points", "changes"
    )
gallery(
    [
        r
        for r in fresh
        if r["seed"] == "101"
        and r["case"] in ["Spirals", "Noisy spirals", "Overlap", "Curve"]
    ],
    "Missed distinctions and a false split   /   100 held-out points",
    "failures",
)
changes = np.array([delta(d) for d in targets]).reshape(20, 10).mean(axis=1)
print(
    "Seed-block bootstrap",
    np.quantile(
        np.random.default_rng(882).choice(changes, size=(10000, 20)).mean(1),
        [0.025, 0.975],
    ),
)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", facecolor=paper)
a, b = axes
labeled = list(dict.fromkeys(r["case"] for r in targets))
for i, c in enumerate(labeled):
    d = [delta(r) for r in by_case(targets, c)]
    a.scatter(
        d,
        np.arange(20) * 0.023 + i - 0.22,
        c=[orange if v < 0 else teal if v > 0 else "#aebcca" for v in d],
        s=16,
        lw=0,
    )
    a.scatter(np.mean(d), i, c=ink, marker="D", s=26)
a.set_yticks(range(len(labeled)), labeled)
a.invert_yaxis()
a.set_xlabel("Guarded minus native ARI    /    diamonds show means")
a.axvline(0, color="#9eacb5", lw=0.7, zorder=0)
cats = list(dict.fromkeys(r["case"] for r in controls))
for i, (k, col) in enumerate(
    zip(["native", "code", "guarded", "no_split"], [ink, orange, teal, "#8878ba"])
):
    b.barh(
        np.arange(len(cats)) + 0.17 * (i - 1.5),
        [sum(metric(r, k) for r in by_case(controls, c)) for c in cats],
        height=0.16,
        label=k,
        color=col,
    )
b.set_yticks(range(len(cats)), cats)
b.invert_yaxis()
b.set_xlabel("Trials with multiple predicted groups out of 20")
b.set_xlim(0, 20)
b.legend(loc="lower right", fontsize=8)
for axis, title in zip(
    axes, ["Paired differences on fresh clouds", "False splits on controls"]
):
    axis.set_title(title, loc="left", color=ink, weight="bold", pad=16)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0, colors=ink)
fig.savefig(here / "paired.png", dpi=145)
fig, a = plt.subplots(figsize=(10, 4), layout="constrained")
rows = [pilot[i] for i in [0, 1, 2, 4, 7, 9]]
for i, r in enumerate(rows):
    x0 = float(r["native_bits"])
    x1 = float(r["code_bits"])
    x2 = x1 + float(r["penalty"])
    limit = float(r["kde"]) + float(r["se"])
    a.plot([x0, x1], [i] * 2, color="#c8d4de", lw=2)
    for p, m, col, key in [
        (x0, "o", ink, "Geometry"),
        (x1, "o", teal, "Code"),
        (x2, "|", orange, "Code + penalty"),
        (limit, "D", "#9970b6", "Kernel + tolerance"),
    ]:
        a.scatter(
            p,
            i,
            c=col,
            marker=m,
            s=120 if m == "|" else 40,
            label=key if not i else None,
        )
a.set_yticks(range(len(rows)), [r["case"] for r in rows])
a.invert_yaxis()
a.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, -0.31), frameon=False)
a.set_xlabel(
    "Bits per point in the supplied coordinate units, lower is better within each row"
)
a.set_title(
    "What the historical selector compared", loc="left", color=ink, weight="bold"
)
a.spines[["top", "right", "left"]].set_visible(False)
fig.savefig(here / "costs.png", dpi=145)
for key in [
    "native",
    "code",
    "guarded",
    "complete_guarded",
    "complete_fallback",
    "local_guarded",
]:
    for p in [pilot[:12], pilot[132:], pilot]:
        vals = [float(d[key]) for d in p if d[key]]
        print(key, len(vals), np.mean(vals))
for p in [pilot, fresh]:
    print("fallback", sum(vec(p, "missing")), sum(vec(p, "opportunities")))
for d in diff[:3] + diff[-3:]:
    print(d["case"], d["seed"], d["native"], d["guarded"], d["guarded_id"])
print(Counter(d["reason"] for d in targets))
