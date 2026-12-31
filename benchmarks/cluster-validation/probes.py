"""External pair feedback and geodesic diagnostics, excluded from model selection."""

import csv
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import roc_auc_score

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "benchmarks/clustering"))
from cases import synthetic


def cli(*args):
    return json.loads(
        subprocess.check_output(
            [root / "target/release/iprob-clustering", *map(str, args)]
        )
    )


def fit(x, directory, save=False):
    path = directory / "x.csv"
    np.savetxt(path, x, delimiter=",", header="x,y", comments="")
    return cli(
        "fit", path, *(["--details", "--save", directory / "fit"] if save else [])
    )


def probe(seed, directory):
    rng = np.random.default_rng(seed)
    _, x, y = next(v for v in synthetic(seed) if v[0] == "spirals")
    m = fit(x, directory, True)
    a, b = np.triu_indices(len(x), 1)
    p = np.zeros(len(a))
    for c in m["candidates"]:
        z = np.array(c["labels"])
        p += float(Fraction(c["weight"])) * (z[a] == z[b])
    t = np.argmin(abs(p - 0.5))
    i, j = a[t], b[t]
    same = y[i] == y[j]
    u = cli(
        "inspect",
        directory / "fit",
        "--observe",
        i,
        j,
        "same" if same else "different",
        "99/100",
    )
    z = np.array(m["assignments"])
    v = np.array(u["assignments"])
    keep = (np.arange(len(x)) != i) & (np.arange(len(x)) != j)
    before = z[a] == z[b]
    after = v[a] == v[b]
    row = {
        "seed": seed,
        "i": i,
        "j": j,
        "same": int(same),
        "prior": p[t],
        "before": ari(y[keep], z[keep]),
        "after": ari(y[keep], v[keep]),
        "undone": sum(before & ~after),
        "joined": sum(after & ~before),
    }
    edges = [e for e in m["geometry"]["edges"] if e["rank"] <= 6]
    ends = ([e["a"] for e in edges], [e["b"] for e in edges])
    for key in ("distance", "directional", "gap"):
        graph = csr_matrix(([e[key] for e in edges], ends), shape=(len(x), len(x)))
        d = dijkstra(graph, directed=False)[a, b]
        row[key] = roc_auc_score(
            y[a] == y[b], -np.where(np.isfinite(d), d, d[np.isfinite(d)].max() + 1)
        )
    t = np.linspace(-3, 3, len(x))
    for key, points in [
        ("curve", np.c_[t, np.sin(2 * t)] + rng.normal(0, 0.015, x.shape)),
        ("line", np.c_[t, 0 * t]),
        ("thin", np.c_[t, rng.normal(0, 0.12, len(x))]),
    ]:
        r = fit(points, directory)
        row[key] = r["groups"]
        row[key + "_alignment"] = r["alignment"]
        row[key + "_stability"] = ari(
            r["assignments"],
            fit(points + rng.normal(0, 0.005, x.shape), directory)["assignments"],
        )
    return row


if __name__ == "__main__":
    for seed in range(1050, 1070):
        with tempfile.TemporaryDirectory() as tmp:
            row = probe(seed, Path(tmp))
            if seed == 1050:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
