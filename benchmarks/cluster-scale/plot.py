"""Render observed resource use and actual geometry edges from a native fit."""

import csv
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

here = Path(__file__).resolve().parent
table = here.parent / "clustering/cache/spirals.csv"
data = list(csv.DictReader((here / "results.csv").open()))


def values(key):
    return np.array([float(row[key]) for row in data])


plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "text.color": "#173149",
        "axes.edgecolor": "#acb8c0",
    }
)
blue, orange, teal = "#2c5683", "#d35930", "#138379"
n = values("rows")
fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
for ax, key, title, color in zip(
    axs,
    ["checks", "fit_s", "peak_kib"],
    ["Distance checks", "Fit time (seconds)", "Peak memory (MiB)"],
    [blue, orange, teal],
):
    y = values(key) / (1024 if key == "peak_kib" else 1)
    ax.loglog(n, y, "o-", color=color, lw=2, label="Observed")
    ax.set_xticks(n, ["500", "1k", "10k", "100k"])
    ax.set_title(title)
    ax.set_xlabel("Rows")
    ax.grid(axis="y", alpha=0.2)
    ax.minorticks_off()
    ax.annotate(
        f"{y[-1] / 1e6:.2f}M" if key == "checks" else f"{y[-1]:.3g}",
        (n[-1], y[-1]),
        xytext=(-10, 0),
        textcoords="offset points",
        ha="right",
        color=color,
    )
axs[0].plot(n, n * (n - 1), "--", color="#98a4b3", label="All directed pairs")
axs[0].legend(frameon=False, fontsize=8)
fig.savefig(here / "scale.png", dpi=160)
d = json.loads(
    subprocess.check_output(
        [here.parents[1] / "target/release/iprob-clustering", "fit", table, "--details"]
    )
)
x = np.loadtxt(table, delimiter=",", skiprows=1)
g = d["geometry"]
edges = g["edges"]
fig, axs = plt.subplots(2, 3, figsize=(10, 6.8), layout="constrained")
for ax in axs.flat:
    ax.set_aspect("equal")
    ax.axis("off")
for ax, key, title in zip(
    axs[0],
    ["directional", "gap", "joins"],
    ["Across local axes", "Empty neighborhood lenses", "Retained ridge connections"],
):
    ax.scatter(*x.T, s=4, color=blue, alpha=0.6)
    if key == "joins":
        joins = next(f["joins"] for f in d["families"] if f["name"] == "ridge")
        cut = next(c["cut"] for c in d["candidates"] if c["name"] == "ridge-2")
        subset = [
            edges[m["edge"]]
            for m in joins
            if m["smaller"] < d["minimum"] or m["cost"] < cut
        ]
    else:
        subset = sorted(edges, key=lambda e: e[key] - e["local"], reverse=True)[:70]
    ax.add_collection(
        LineCollection(
            [x[[e["a"], e["b"]]] for e in subset],
            colors=teal if key == "joins" else orange,
            linewidths=1,
            alpha=0.8,
        )
    )
    ax.set_title(title, fontsize=11)
for ax, k in zip(axs[1], [4, 3, 2]):
    c = next(v for v in d["candidates"] if v["name"] == f"ridge-{k}")
    ax.scatter(
        *x.T, s=9, c=np.array([blue, orange, teal, "#9c7199"])[c["labels"]], lw=0
    )
    ax.set_title(
        f"{k} groups    /    score {c['score']:+.3f}"
        + ("   • selected" if k == 2 else ""),
        fontsize=10,
    )
fig.savefig(here / "geometry.png", dpi=170)
