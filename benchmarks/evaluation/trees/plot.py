"""Display unrounded-loss comparisons as decimals, retaining exact CSV values."""

import csv
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
rows = list(csv.DictReader((here / "results.csv").open()))
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
fig.subplots_adjust(left=0.065, right=0.985, top=0.72, bottom=0.19, wspace=0.30)
fig.text(
    0.03,
    0.90,
    "Which tree depth earned its cost?",
    fontsize=17,
    weight="bold",
    color="#173751",
)
fig.text(
    0.03,
    0.81,
    "Sum of class Brier losses   /   lower is better   /   vertical line marks the depth chosen on validation rows",
    color="#435977",
)
for ax, (k, name) in zip(
    axes,
    [
        ("Activity", "Six activities"),
        ("Mobile", "Moving or stationary"),
        ("Wine", "Red wine quality ≥ 6"),
    ],
    strict=True,
):
    d = [v for v in rows if v["question"] == k]
    i = int(d[0]["selected"])
    ax.axvline(i, ls=":", c="#6a7785", lw=1)
    for metric, col in [("validation", "#007973"), ("test", "#cc5926")]:
        y = [float(Fraction(v[metric])) for v in d]
        ax.plot(range(6), y, "o-", ms=4, label=metric.capitalize(), color=col)
        print(k, metric, [round(x, 5) for x in y])
    ax.set_title(name, loc="left", fontsize=11, weight="bold", color="#173751")
    ax.set_xlabel("Depth")
    ax.set_xticks(range(6))
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
axes[0].legend(frameon=False, fontsize=9)
fig.savefig(here / "depth.png", dpi=170)
