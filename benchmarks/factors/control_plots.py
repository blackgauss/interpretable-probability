"""Usage: python control_plots.py OUTPUT_DIRECTORY"""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / "gallery"
out.mkdir(exist_ok=True)
ink, teal, rust, grey = "#162d3e", "#00776d", "#c35522", "#687882"
plt.rcParams.update(
    {
        "figure.facecolor": "#fcfaf5",
        "axes.facecolor": "#fcfaf5",
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titleweight": "bold",
        "xtick.color": ink,
        "ytick.color": ink,
    }
)


def base(title, subtitle, number):
    fig, axs = plt.subplots(1, number, figsize=(13, 5.5))
    fig.subplots_adjust(left=0.065, right=0.977, bottom=0.22, top=0.72, wspace=0.24)
    fig.text(0.045, 0.90, title, weight="bold", size=20)
    fig.text(0.045, 0.83, subtitle, size=11)
    for ax in axs:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbded8")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    return fig, axs


s = pd.read_csv(root / "stress.csv")
fig, axs = base(
    "When two hidden groups become indistinguishable",
    "Supplied family: two groups of three binary measurements. 200 trials per cell, random column order and category labels.",
    3,
)
for ax, (link, g) in zip(axs, s.groupby("link")):
    avg = g.groupby("n").mean()
    ax.set_title(f"Hidden correlation {link:.2f}", pad=11)
    for col, color, name in [
        ("hit", teal, "Smallest tetrad residual"),
        ("association_hit", rust, "Strongest association"),
        ("random_hit", grey, "Random"),
    ]:
        ax.plot(range(3), avg[col], marker="o", color=color, lw=2, label=name)
    ax.set_ylim(-0.04, 1.05)
    ax.set_xticks(
        range(3),
        [f"{int(i):,} draws\n{k:.2f} splits" for i, k in zip(avg.index, avg.set_size)],
        fontsize=10,
    )
    ax.set_yticks(np.linspace(0, 1, 5), [f"{i}%" for i in range(0, 101, 25)])
axs[0].set_ylabel("Generating split selected")
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.5, 0.14),
    ncol=3,
    frameon=False,
)
fig.text(
    0.5,
    0.029,
    "Split counts show the mean size of the conservative 95% set. At correlation 1 all ten splits are equivalent.",
    ha="center",
    fontsize=10,
)
fig.savefig(out / "stress.png", dpi=140)
plt.close(fig)

s = pd.read_csv(root / "sequences.csv")
fig, axs = base(
    "A shared transition law transfers until the mechanism changes",
    "Supplied family: two states, five time steps. Three fitted seeds, each with 400 training sequences and 400 unseen sequences per domain.",
    2,
)
for ax, key, title in zip(
    axs,
    ["nll", "brier"],
    [
        "Log loss per step  ·  lower is better",
        "Final prediction Brier  ·  lower is better",
    ],
):
    ax.set_title(title, pad=12)
    for i, d in enumerate(["same", "prior", "shift"]):
        g = s[s.domain == d]
        a, b = [g[m + "_" + key].mean() for m in ["static", "hmm"]]
        delta = (g["hmm_" + key] - g["static_" + key]).values
        low, high = np.percentile(
            delta[np.random.default_rng(17).integers(len(g), size=(3000, len(g)))].mean(
                1
            ),
            [2.5, 97.5],
        )
        print(d, key, a, b, low, high)
        for name, v, x, color in [
            ("Static", a, i - 0.17, rust),
            ("Hidden Markov", b, i + 0.17, teal),
        ]:
            ax.bar(x, v, width=0.29, color=color, label=name if i == 0 else None)
            ax.text(
                x, v + 0.01 * ax.get_ylim()[1], f"{v:.3f}", ha="center", fontsize=10
            )
    ax.set_ylim(0, 0.96 if key == "nll" else 0.39)
    ax.set_xticks(range(3), ["Unchanged", "New prior", "New transition"])
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.5, 0.15),
    ncol=2,
    frameon=False,
)
fig.text(
    0.5,
    0.045,
    "Training retention probability 0.8. Prior changes from 0.5 to 0.9 or retention drops to 0.2. Neither model adapts at test time.",
    ha="center",
    fontsize=10,
)
fig.savefig(out / "sequences.png", dpi=140)
