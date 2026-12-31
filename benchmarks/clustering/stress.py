"""Fresh seeds after implementation freeze. Keep these separate from development data."""

import csv
import sys
from fractions import Fraction

import numpy as np
from sklearn.metrics import adjusted_rand_score as ari

import run
from cases import synthetic
from run import fit

run.cache = run.cache / "stress"
run.cache.mkdir(exist_ok=True)

w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(
    [
        "seed",
        "case",
        "groups",
        "largest",
        "selected",
        "ari",
        "hard_error",
        "soft_brier",
        "entropy_bits",
    ]
)
for seed in range(1050, 1070):
    for case, x, y in synthetic(seed):
        if case not in {"spirals", "noisy", "noise", "gradient", "highdim"}:
            continue
        result = fit(x, None)
        z = np.asarray(result["assignments"])
        _, counts = np.unique(z, return_counts=True)
        freq = counts / len(z)
        hard = soft = score = None
        if y is not None:
            score = round(ari(y, z), 6)
            a, b = np.triu_indices(len(z), 1)
            same = y[a] == y[b]
            hard = round(float(np.mean((z[a] == z[b]) != same)), 6)
            p = np.zeros(len(a))
            for c in result["candidates"]:
                v = np.asarray(c["labels"])
                p += (v[a] == v[b]) * float(Fraction(str(c["weight"])))
            soft = round(float(np.mean((p - same) ** 2)), 6)
        w.writerow(
            [
                seed,
                case,
                len(counts),
                max(freq),
                result["selected"],
                score,
                hard,
                soft,
                round(-sum(freq * np.log2(freq)), 6),
            ]
        )
