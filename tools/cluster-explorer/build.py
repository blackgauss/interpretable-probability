"""Build a static explorer from native fits and independent benchmark outputs."""
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
cache = root / "benchmarks/clustering/cache"
binary = root / "target/release/iprob-clustering"


def fit(case):
    table = cache / f"{case}.csv"
    d = json.loads(subprocess.check_output([binary, "fit", table, "--details"]))
    x = np.loadtxt(table, delimiter=",", skiprows=1)
    truth = cache / f"{case}.truth"
    baseline = np.load(cache / f"base-{case}.npz")
    assert np.array_equal(x, baseline["x"])
    g = d["geometry"]
    families = []
    for family in d["families"]:
        joins = []
        for m in family["joins"]:
            edge = g["edges"][m["edge"]]
            joins.append([edge["a"], edge["b"], m["cost"], m["smaller"]])
        families.append({"name": family["name"], "joins": joins})
    candidates = d["candidates"]
    for c in candidates:
        c["w"] = float(Fraction(c["weight"]))
    assert abs(sum(c["w"] for c in candidates) - 1) < 1e-10
    assert any(c["labels"] == d["assignments"] for c in candidates)
    return {
        "x": x.round(6).tolist(),
        "truth": np.loadtxt(truth, dtype=int).tolist() if truth.exists() else None,
        "means": baseline["KMeans"].tolist(),
        "tangents": np.round(g["tangents"], 4).tolist(),
        "edges": len(g["edges"]),
        "minimum": d["minimum"],
        "status": d["status"],
        "selected": d["selected"],
        "families": families,
        "candidates": candidates,
    }


data = [fit(case) for case in ("spirals", "noise")]
page = (here / "index.html").read_text()
(root / "docs/cluster/explorer.html").write_text(
    page.replace("/*FITS*/", json.dumps(data, allow_nan=False, separators=(",", ":")))
)
