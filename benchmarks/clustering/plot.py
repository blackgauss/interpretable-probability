"""Small raster plots of actual fits and stability measurements."""

import csv
import json
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.metrics import adjusted_rand_score as ari

from cases import cache, spiral
from run import fit

ink = "#14283e"
paper = "#f7f8f9"
teal = "#168679"
red = "#dc652a"
plt.rcParams.update(
    {
        "figure.facecolor": paper,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 10,
    }
)
palette = ListedColormap(
    [
        "#147f79",
        "#d56828",
        "#5078b6",
        "#925081",
        "#c5a42d",
        "#1d3e47",
        "#79b04e",
        "#bd4072",
    ]
)


def title(fig, t, note):
    fig.text(0.05, 0.946, t, fontsize=19, fontweight="bold")
    fig.text(0.05, 0.901, note, fontsize=10)


def scatter(ax, x, z):
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.scatter(
        *x.T, c=[palette(int(i % 8)) if i >= 0 else "#aaa" for i in z], s=6, lw=0
    )


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


rows = read("native")
fig, axes = plt.subplots(5, 5, figsize=(11, 11))
fig.subplots_adjust(
    left=0.12, right=0.985, top=0.84, bottom=0.06, wspace=0.09, hspace=0.25
)
title(
    fig,
    "When does geometry separate the points?",
    "500 observations per panel  ·  seed 50  ·  numbers show adjusted Rand index against the generator",
)
for i, case in enumerate(["moons", "rings", "clean", "spirals", "noisy"]):
    b = np.load(cache / f"base-{case}.npz")
    native = np.load(cache / f"native-{case}.npz")
    for j, method in enumerate(["Generator", "KMeans", "Spectral", "HDBSCAN", "iprob"]):
        ax = axes[i, j]
        x, y = b["x"], b["y"]
        z = y if j == 0 else native[method] if j == 4 else b[method]
        scatter(ax, x, z)
        if i == 0:
            ax.set_title(method, fontweight="bold", pad=14)
        if not j:
            ax.text(
                -0.08,
                0.5,
                ["Moons", "Rings", "Stratified", "Original", "Noisier"][i],
                ha="right",
                transform=ax.transAxes,
                fontweight="bold",
            )
        else:
            ax.text(
                0.5,
                -0.05,
                f"{ari(y, z):.3f}   ·   {len(set(z) - {-1})} groups",
                transform=ax.transAxes,
                ha="center",
                fontsize=9,
            )
fig.text(
    0.05,
    0.015,
    "KMeans and Spectral receive k = 2. Gray marks HDBSCAN noise. Colors are local IDs and repeat after eight groups.",
    fontsize=9,
)
fig.savefig("comparison.png", dpi=145)
plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(11.5, 6.5))
fig.subplots_adjust(
    left=0.05, right=0.96, top=0.79, bottom=0.13, wspace=0.18, hspace=0.43
)
title(
    fig,
    "Competing partitions on the same observations",
    "Seed 50  ·  heat maps use candidate weights, with rows and columns sorted by selected group then x coordinate",
)
for j, case in enumerate(["spirals", "noisy", "noise", "gradient"]):
    obj = json.loads((cache / f"{case}-50.json").read_text())
    x = np.load(cache / f"base-{case}.npz")["x"]
    labels = obj["assignments"]
    order = np.lexsort((x[:, 0], labels))
    scatter(axes[0, j], x, labels)
    axes[0, j].set_title(
        ["Original", "Noisier", "Uniform null", "Gradient null"][j], fontweight="bold"
    )
    axes[0, j].text(
        0.5,
        -0.12,
        f"{obj['selected']} · {len(set(labels))} groups",
        transform=axes[0, j].transAxes,
        ha="center",
        fontsize=9,
    )
    p = np.zeros((len(x), len(x)))
    for c in obj["candidates"]:
        z = np.asarray(c["labels"])[order]
        p += float(Fraction(str(c["weight"]))) * (z[:, None] == z)
    a = axes[1, j]
    im = a.imshow(p, cmap="viridis", interpolation="nearest", vmin=0, vmax=1)
    a.axis("off")
    a.text(
        0.5,
        -0.14,
        f"Mean disagreement {np.mean(2 * p * (1 - p)):.3f}",
        transform=a.transAxes,
        fontsize=9,
        ha="center",
    )
fig.colorbar(im, cax=fig.add_axes([0.95, 0.135, 0.009, 0.255]), ticks=[0, 0.5, 1])
fig.text(
    0.05,
    0.028,
    "Each pixel gives the total weight grouping a pair together. Disagreement is between two independent draws from the heuristic weights.",
    fontsize=9,
)
fig.savefig("ambiguity.png", dpi=145)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 6))
fig.subplots_adjust(left=0.14, right=0.965, bottom=0.17, top=0.78, wspace=0.23)
title(
    fig,
    "How much survives resampling?",
    "Each dot is one seed. Bars show the five-seed mean. Stability compares a fresh 80% subset fit with the restricted full partition.",
)
order = list(dict.fromkeys(r["case"] for r in rows))
for j, (key, caption) in enumerate(
    [
        ("ari", "External agreement"),
        ("stability", "Subset stability"),
        ("retained", "6-neighbor retention"),
    ]
):
    ax = axes[j]
    ax.set_facecolor(paper)
    for i, name in enumerate(order):
        vals = [float(r[key]) for r in rows if r["case"] == name and r[key]]
        if vals:
            ax.barh(i, np.mean(vals), height=0.54, color="#b6dfd9")
            ax.scatter(vals, [i] * len(vals), s=12, color=ink, alpha=0.68)
        else:
            ax.text(0.02, i, "no label", va="center", color="#617183", fontsize=8)
    ax.set_yticks(range(len(order)), order if j == 0 else [])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(-0.12, 1.07)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_title(caption, fontweight="bold", pad=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", alpha=0.24)
fig.text(
    0.05,
    0.055,
    "A single group gives perfect retention and can be perfectly stable. Neither score alone establishes that there are distinct populations.",
    fontsize=10,
)
fig.savefig("robustness.png", dpi=145)

# Replay three cross-seed examples to show what low agreement looks like.

stress = [r for r in read("stress") if r["case"] == "spirals"]
stress.sort(key=lambda r: float(r["ari"]))
fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.4))
fig.subplots_adjust(left=0.05, right=0.95, top=0.73, bottom=0.19, wspace=0.2)
title(
    fig,
    "The spiral result depends on the sample",
    "Fresh seeds 1050–1069  ·  same generator and configuration  ·  no class count supplied",
)
for a, r, label in zip(
    axes,
    [stress[0], stress[9], stress[-1]],
    ["Lowest", "Lower median", "Highest"],
    strict=True,
):
    x, y = spiral(int(r["seed"]))
    z = fit(x, None)["assignments"]
    assert abs(ari(y, z) - float(r["ari"])) < 1e-6
    scatter(a, x, z)
    a.set_title(f"{label}   ·   ARI {float(r['ari']):.3f}", fontweight="bold")
    a.text(
        0.5,
        -0.11,
        f"Seed {r['seed']}   /   {r['selected']}",
        transform=a.transAxes,
        ha="center",
    )
fig.text(
    0.05,
    0.045,
    "Panels ordered by external score after fitting. Different colors indicate distinct discovered groups.",
    fontsize=9,
)
fig.savefig("stress.png", dpi=145)
