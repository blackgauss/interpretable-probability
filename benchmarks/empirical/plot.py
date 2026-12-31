"""Recreate the performance, pruning and prediction figures from small records."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent
ink, blue, teal, orange = "#183144", "#386692", "#007965", "#bf5526"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": ink,
        "axes.titlecolor": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.grid": True,
        "grid.color": "#e5eaef",
        "axes.axisbelow": True,
        "svg.fonttype": "none",
        "svg.hashsalt": "empirical",
    }
)


def figure(title, sub):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.22, top=0.69, wspace=0.33)
    fig.text(0.035, 0.9, title, weight="bold", fontsize=18)
    fig.text(0.035, 0.82, sub, fontsize=11)
    return fig, axes


def save(fig, name, footer):
    fig.text(0.035, 0.046, footer, fontsize=10)
    fig.savefig(root / (name + ".svg"), metadata={"Date": None})
    svg = root / (name + ".svg")
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
    fig.savefig(root / (name + ".png"), dpi=155)


fig, (a, b) = figure(
    "The cost of keeping row evidence",
    "Two binary features  /  One exact tree  /  Wall time in seconds, logarithmic axes",
)
for file, label, color in [
    ("before", "Unbuffered", orange),
    ("after", "One file read", teal),
]:
    data = [
        d
        for d in csv.DictReader((root / (file + ".csv")).open())
        if d["features"] == "2"
    ]
    for panel, metric in [(a, "fit_s"), (b, "apply_1000_s")]:
        panel.loglog(
            [int(d["rows"]) for d in data],
            [float(d[metric]) for d in data],
            "o-",
            color=color,
            label=label,
            lw=2,
        )
        panel.set_xticks([1000, 10000, 100000, 1000000], ["1k", "10k", "100k", "1M"])
        panel.minorticks_off()
        panel.set_xlabel("Fitting rows")
a.set_title("Train and save", loc="left", weight="bold")
b.set_title("Reload and score 1,000 rows", loc="left", weight="bold")
b.legend(frameon=False, loc="upper left")
save(
    fig,
    "scaling",
    "The read change affects reload only. Each point is a single run under variable load. The two leaves retain every training ID.",
)

fig, ax = figure(
    "How much structure did validation keep?",
    "Six trees  /  Mean of five folds  /  Selected depth versus fixed depth five",
)
data = [d for d in csv.DictReader((root / "pruning.csv").open()) if d["slots"] == "6"]
for i, (key, title) in enumerate(
    [
        ("leaves", "Total leaves across six trees"),
        ("brier", "Brier loss  ·  lower is better"),
    ]
):
    tasks = ["Wine", "Bank", "Breast", "Spam"]
    for sign, field, match, label, c in [
        (1, "depth", "5", "Full depth", blue),
        (-1, "chosen", "1", "Selected", teal),
    ]:
        values = [
            mean(float(d[key]) for d in data if d["task"] == t and d[field] == match)
            for t in tasks
        ]
        offsets = [j + sign * 0.18 for j in range(4)]
        bars = ax[i].barh(offsets, values, height=0.31, color=c, label=label)
        ax[i].bar_label(bars, fmt="%.1f" if i == 0 else "%.4f", padding=4, fontsize=10)
    ax[i].set_yticks(range(4), tasks)
    ax[i].invert_yaxis()
    ax[i].set_xlim(0, 185 if i == 0 else 0.24)
    ax[i].set_title(title, loc="left", weight="bold")
    ax[i].grid(axis="y", visible=False)
ax[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncols=2, frameon=False)
save(
    fig,
    "simplicity",
    "Validation allowed 0.005 extra binary Brier loss. That tolerance does not guarantee a maximum loss on future rows.",
)
