"""Evaluate candidate recovery only after the discovery runs are complete."""

import csv
import json
from fractions import Fraction

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score as ari

from cases import cache, cases

with (
    open("candidates.csv", "w", newline="") as f,
    open("competition.csv", "w", newline="") as g,
):
    cw = csv.writer(f, lineterminator="\n")
    cw.writerow(["case", "seed", "name", "groups", "score", "weight", "ari"])
    w = csv.writer(g, lineterminator="\n")
    w.writerow(
        [
            "case",
            "seed",
            "best_ari",
            "pair_error",
            "soft_brier",
            "ambiguity",
            "k_mean",
            "k_sd",
            "medoid_ari",
            "holdout_error",
            "holdout_brier",
            "holdout_medoid",
        ]
    )
    for seed in range(50, 55):
        for case, x, y, u, test in cases(seed):
            obj = json.loads((cache / f"{case}-{seed}.json").read_text())
            pool = obj["candidates"]
            hard = np.asarray(obj["assignments"])
            i, j = np.triu_indices(len(x), 1)
            if y is not None:
                m = (y[i] >= 0) & (y[j] >= 0)
                i, j = i[m], j[m]
            weights = np.array([float(Fraction(str(c["weight"]))) for c in pool])
            assert abs(weights.sum() - 1) < 1e-6
            labels = np.array([c["labels"] for c in pool])
            same = labels[:, i] == labels[:, j]
            p = weights @ same
            medoid = np.argmin(same @ (1 - 2 * p))
            scores = []
            ks = []
            for c, z, q in zip(pool, labels, weights, strict=True):
                k = len(set(z))
                ks.append(k)
                a = ari(y[y >= 0], z[y >= 0]) if y is not None else None
                scores.append(a)
                cw.writerow(
                    [
                        case,
                        seed,
                        c["name"],
                        k,
                        round(c["score"], 6),
                        round(q, 8),
                        None if a is None else round(a, 6),
                    ]
                )
            mu = weights @ ks
            sd = np.sqrt(weights @ (ks - mu) ** 2)
            a = b = e = d = None
            if y is not None:
                a = max(scores)
                b = scores[medoid]
                t = y[i] == y[j]
                e = ((hard[i] == hard[j]) != t).mean()
                d = ((p - t) ** 2).mean()
            he = hb = hm = None
            if u is not None:
                extension = cdist(u, x).argmin(axis=1)
                hm = ari(test, labels[medoid, extension])
                left, right = np.triu_indices(len(test), 1)
                truth = test[left] == test[right]
                r, s = extension[left], extension[right]
                he = np.mean((hard[r] == hard[s]) != truth)
                probs = weights @ (labels[:, r] == labels[:, s])
                hb = np.mean((probs - truth) ** 2)
            w.writerow(
                [
                    case,
                    seed,
                    *[
                        None if v is None else round(v, 7)
                        for v in [
                            a,
                            e,
                            d,
                            (2 * p * (1 - p)).mean(),
                            mu,
                            sd,
                            b,
                            he,
                            hb,
                            hm,
                        ]
                    ],
                ]
            )
