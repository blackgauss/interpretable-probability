"""Regenerate descriptive tables and compact vector chart from fold-level scores."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from datasets import cache, large, small


def collect():
    frames = []
    for n in (0, 1, 6):
        frame = pd.read_csv(cache / f"run{n}.csv")
        assert len(frame) == (6 if n == 0 else 1) * 30
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    assert not result.duplicated(["task", "fold", "model"]).any()
    result.to_csv("folds.csv", index=False, float_format="%.8g")


def table(d, columns):
    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "|" + "---|" * len(columns),
            *["| " + " | ".join(str(v) for v in row) + " |" for row in d],
        ]
    )


def show():
    frame = pd.read_csv("folds.csv")
    labels = [
        "Native1",
        "Native6",
        "CART",
        "Forest",
        "CatBoost",
        "XGBoost",
        "Linear",
        "Constant",
    ]
    stats = frame.groupby(["task", "model"])
    tasks = small + large

    def metric(k):
        return "rmse" if k == "Housing" else "auc"

    means = stats.mean()
    rows = [
        [k, metric(k).upper(), *[f"{means.loc[(k, m), metric(k)]:.4f}" for m in labels]]
        for k in tasks
    ]
    lines = [
        "# Same-input comparison",
        "",
        "Mean over five held-out folds on the first four datasets and two subsamples on the remaining five. Macro one-vs-rest ROC AUC for multiclass. Housing uses RMSE in $100,000 units, lower is better. See [methods and limits](README.md).",
        "",
        table(rows, ["Dataset", "Score", *labels]),
        "",
        "## Variation and native fit cost",
        "",
        "Native6 minus Native1 on each matching fold. The range is descriptive, not a confidence interval. CPU includes CSV reading and saving. RSS is the largest native fit process in the set.",
        "",
    ]
    diffs = []
    for k in tasks:
        d = frame[frame.task == k]
        u = d.pivot(index="fold", columns="model", values=metric(k))
        delta = u.Native6 - u.Native1
        n = d[d.model == "Native6"]
        diffs.append(
            [
                k,
                f"{delta.mean():+.4f}",
                f"{delta.min():+.4f} to {delta.max():+.4f}",
                f"{n.cpu_s.mean():.3f}",
                f"{n.fit_kib.max() / 1024:.1f}",
            ]
        )
    lines.append(
        table(
            diffs,
            ["Dataset", "Mean change", "Range", "Mean fit CPU (s)", "Max RSS (MiB)"],
        )
    )
    budget = pd.read_csv("budget.csv")
    lines += [
        "",
        "## Forest under a matched training CPU ceiling",
        "",
        "The last completed forest prefix inside the measured native budget is retained. See [per-fold timings](budget.csv).",
        "",
    ]
    rows = []
    for k in small:
        b = budget[budget.task == k]
        n = frame[(frame.task == k) & (frame.model == "Native6")]
        assert (b.trees > 0).all() and (b.cpu <= b.budget).all()
        rows.append(
            [
                k,
                f"{n.auc.mean():.4f}",
                f"{b.auc.mean():.4f}",
                f"{b.trees.min()}–{b.trees.max()}",
                f"{b.budget.mean():.3f}",
                f"{b.cpu.mean():.3f}",
            ]
        )
    lines.append(
        table(
            rows,
            [
                "Dataset",
                "Native6 AUC",
                "Forest AUC",
                "Forest trees",
                "CPU limit (s)",
                "Used (s)",
            ],
        )
    )
    sample = pd.read_csv("sample.csv")
    rows = []
    for (task, model), g in sample.groupby(["task", "model"]):
        q = g.groupby("frac").auc.mean()
        rows.append([task, model, *[f"{a:.4f}" for a in q]])
    lines += [
        "",
        "## Nested training samples",
        "",
        "Mean held-out AUC on the same five folds, subsampling fitting rows without looking at their labels. The schema is frozen from the outer training partition. Forest40 uses 40 trees. See [paired measurements](sample.csv).",
        "",
        table(rows, ["Task", "Model", "12.5%", "25%", "50%", "100%"]),
        "",
        "![Classification comparison](comparison.svg)",
        "",
        "[One exact prediction and its evidence](EVIDENCE.md)",
    ]
    Path("RESULTS.md").write_text("\n".join(lines) + "\n")
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "learning",
            "font.size": 10,
            "text.color": "#19364d",
            "axes.titlecolor": "#19364d",
            "xtick.color": "#19364d",
            "ytick.color": "#19364d",
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 5.2), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    fig.subplots_adjust(left=0.12, right=0.965, top=0.73, bottom=0.19, wspace=0.36)
    fig.text(
        0.025,
        0.91,
        "What changes when we average six feature subsets?",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.025,
        0.84,
        "Held-out classification  /  Fold means  /  Same rows and columns for every learner",
    )
    keys = [k for k in tasks if k != "Housing"]
    for j, (ax, name, title) in enumerate(
        zip(axes, ["auc", "brier"], ["ROC AUC  ↑", "Half Brier sum  ↓"])
    ):
        for i, k in enumerate(keys):
            vals = means.loc[k, name]
            ax.plot([vals.Native1, vals.Native6], [i, i], lw=3, c="#acbec6", zorder=1)
            for m, c, marker, dy in [
                ("Native1", "#526a80", "o", 0),
                ("Native6", "#00836f", "o", 0),
                ("CatBoost", "#bf542d", "D", 0.18),
            ]:
                ax.scatter(
                    vals[m],
                    i + dy,
                    s=44,
                    c=c,
                    marker=marker,
                    label=m if i == 0 else None,
                    zorder=2,
                    edgecolors="white",
                    linewidth=0.6,
                )
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=10)
        ax.set_yticks(range(len(keys)), keys if not j else [""] * len(keys))
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e9ed")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axes[0].legend(
        frameon=False,
        loc="lower left",
        ncol=3,
        bbox_to_anchor=(0.35, -0.32),
        borderaxespad=0,
    )
    fig.savefig("comparison.svg", metadata={"Date": None})
    path = Path("comparison.svg")
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    if "--collect" in sys.argv:
        collect()
    show()
