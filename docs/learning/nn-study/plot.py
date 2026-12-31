"""Optional plots from archived native benchmark rows. Run with matplotlib."""
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

here = Path(__file__).parent
with (here / "scaling.csv").open() as source:
    runs = list(csv.DictReader(source))


def points(name, field, bits=16, epochs=100, seed=None):
    return median(float(r[field]) for r in runs
                  if r["name"] == name and r["mode"] == "direct"
                  and (seed is None or r["seed"] == seed)
                  and int(r["bits"]) == bits and int(r["epochs"]) == epochs)


fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.18)
ink, accent = "#135b7c", "#b34e19"
ax = axes[0]
for label, color in [("shared", ink), ("deep", accent)]:
    budgets = [5, 20, 50, 100]
    ax.plot([points(label, "seconds", epochs=e) for e in budgets],
            [points(label, "val", epochs=e) for e in budgets],
            "o-", label=label, color=color)
ax.set(xlabel="Seconds through validation", ylabel="Validation squared loss",
       title="Training budget", yscale="log")
ax.legend()
ax = axes[1]
sizes = [208, 228, 880, 17624]
for field, label, color in [("peak_kib", "Training RSS", ink),
                            ("data_kib", "After fixture", accent)]:
    ax.plot(sizes, [points(name, field) / 1024 for name in
                    ["shared", "deep", "medium", "large"]],
            "o-", label=label, color=color)
ax.set(title="4,096 training rows", xlabel="Parameters", ylabel="Peak MiB",
       xscale="log", yscale="log")
ax.legend()
ax = axes[2]
bits = [4, 8, 12, 16]
ax.plot(bits, [points("medium", "export", b, seed="77") for b in bits], "o-", color=ink)
ax.set(title="880 parameters", xlabel="Fractional bits",
       ylabel="Exact export seconds", xticks=bits)
twin = ax.twinx()
twin.plot(bits, [points("medium", "drift", b, seed="77") for b in bits], "o--", color=accent)
twin.set(yscale="log", ylabel="Maximum drift")
twin.yaxis.label.set_color(accent)
ax.yaxis.label.set_color(ink)
fig.savefig(here / "scaling.png", dpi=155)
