"""Run release examples from the repository root."""

import csv
import json
import subprocess
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
bin_dir = Path("target/release/examples")
samples = []
for run in range(5):
    lines = subprocess.check_output([bin_dir / "evaluation_proof"], text=True)
    cases = list(map(json.loads, lines.splitlines()))
    assert sum(x.get("status") == "direct only" for x in cases) == 2
    full = [x for x in cases if "stages" in x]
    assert len(full) == 12
    for case in full:
        stages = case.pop("stages")
        for k in ("parse", "discover", "plan", "execute", "write", "check"):
            case[k] = stages.get(k, {}).get("wall_ns", 0)
        case["peak_kib"] = max(s["peak_kib"] or 0 for s in stages.values())
        case["widths"] = " ".join(map(str, case["widths"]))
        case["gain"] = case.pop("decision")["gain"]
    samples.append(full)
rows = []
for batch in zip(*samples, strict=True):
    row = {}
    for key in batch[0]:
        vals = [item[key] for item in batch]
        if key in {"fixture", "mode", "outputs", "widths", "cells", "bytes", "gain"}:
            assert len(set(vals)) == 1
            row[key] = vals[0]
        else:
            row[key] = median(vals)
    rows.append(row)
with (here / "measurements.csv").open("w") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
struct = json.loads(
    subprocess.check_output(
        [
            bin_dir / "compile_representations",
            "one",
            "sum/coins/n1024/s900/parity",
            "on",
        ]
    )
)
assert struct["checked"] == "accepted" and struct["joint_bits"] == 1024
assert struct["operations"]["peak_entries"] < 100
assert all(c["assignments"] == 0 for c in struct["stages"].values())
(here / "implicit.json").write_text(json.dumps(struct, indent=2) + "\n")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, k, title in zip(
    axes,
    ["cells", "reuse100_ns"],
    ["Finite table cells", "100 repeated answers (ms)"],
    strict=True,
):
    for mode, offset, color, label in [
        ("off", -0.18, "#466b94", "Original plan"),
        ("on", 0.18, "#008577", "Quotient plan"),
    ]:
        v = [d[k] / (1 if k == "cells" else 1e6) for d in rows[:6] if d["mode"] == mode]
        ax.bar(
            [0 + offset, 1 + offset, 2 + offset],
            v,
            width=0.34,
            color=color,
            label=label,
        )
    if k == "reuse100_ns":
        ax.scatter(
            range(3),
            [min(d["direct100_ns"], d["specialized100_ns"]) / 1e6 for d in rows[:6:2]],
            label="Direct",
            color="#bf571a",
            zorder=4,
        )
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xticks(range(3), ["Group", "+ class", "+ row ID"])
    ax.spines[["right", "top"]].set_visible(False)
    ax.margins(y=0.24)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
fig.savefig(here / "cost.png", dpi=140)
