"""Plot medians from the recorded processes. Blank cells are never imputed."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
rows = list(csv.DictReader((here / "measurements.csv").open()))
sizes = [500, 1000, 10000, 100000]


def vals(mode, key, count=4):
    return np.array(
        [
            np.median(
                [
                    float(r[key])
                    for r in rows
                    if r["mode"] == mode and int(r["size"]) == n
                ]
            )
            for n in sizes[:count]
        ]
    )


for mode in ["cached", "product", "cv"]:
    for key in (
        "fit_s",
        "compare_s",
        "report_s",
        "bytes",
        "peak_kib",
        "cv_s",
        "kernel_s",
        "refit_s",
        "gaussian_s",
        "refusal_s",
        "work",
    ):
        if any(r[key] for r in rows if r["mode"] == mode):
            print(
                mode,
                key,
                [
                    np.median(v)
                    if (
                        v := [
                            float(r[key])
                            for r in rows
                            if r["mode"] == mode and r[key] and int(r["size"]) == n
                        ]
                    )
                    else None
                    for n in sizes
                ],
            )
ink = "#153247"
teal = "#0d8077"
orange = "#d75f2d"
fig, (a, b, c) = plt.subplots(
    1, 3, figsize=(12, 3.7), layout="constrained", facecolor="#f6f8fa"
)
for k, col, title in [
    ("fit_s", ink, "Sparse fit"),
    ("compare_s", teal, "Compare all cuts"),
]:
    a.loglog(sizes, vals("cached", k), "o-", color=col, label=title)
a.loglog(
    sizes[:2], vals("cv", "cv_s", 2), "o-", color=orange, label="Full 5-fold evaluation"
)
a.axvspan(10000, 100000, color=orange, alpha=0.08)
a.text(28000, 0.01, "CV budget\nrefused", ha="center", color=orange, fontsize=9)
b.semilogx(
    sizes, vals("cached", "peak_kib") / 1024, "o-", color=teal, label="Fit and compare"
)
b.semilogx(
    sizes, vals("product", "peak_kib") / 1024, "o-", color=ink, label="Staggered pairs"
)
for k, col, title in [
    ("implicit_cells", orange, "Formal product"),
    ("observed_cells", teal, "Observed groups"),
]:
    c.loglog(sizes, vals("product", k), "o-", color=col, label=title)
for ax, title in zip(
    [a, b, c], ["Elapsed seconds", "Peak memory (MiB)", "Staggered pair partitions"]
):
    ax.set_xticks(sizes, ["500", "1k", "10k", "100k"])
    ax.set_xlabel("Rows")
    ax.set_title(title, loc="left", pad=12, weight="bold", color=ink)
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
fig.savefig(here / "scale.png", dpi=155)
