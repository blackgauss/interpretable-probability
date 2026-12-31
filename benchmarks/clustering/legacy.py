"""Optional replication of the prior supervised ranker from archived candidate pools."""

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import adjusted_rand_score

from cases import spiral

archive = Path(sys.argv[1])
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["polar", "seed", "candidates", "greedy", "relation", "supervised"])
for exclude in (0, 1):
    xs = []
    ys = []
    for seed in range(45, 55):
        f = np.load(archive / f"pool{seed}_{exclude}.npz")
        B = f["B"]
        F = f["F"]
        base = f["base"]
        if seed < 50:
            # ARI over contingency counts from the forty fragments.
            cells = np.zeros((40, 2))
            np.add.at(cells, (base, f["y"].astype(int)), 1)

            def pairs(cols, b=B):
                return (
                    np.array(
                        [
                            sum(np.sum(np.bincount(row, weights=c) ** 2) for c in cols)
                            for row in b
                        ]
                    )
                    - 500
                )

            both = pairs(cells.T)
            pred = pairs([cells.sum(1)])
            truth = (cells.sum(0) ** 2).sum() - 500
            expected = pred * truth / (500 * 499)
            xs.append(F)
            ys.append((both - expected) / ((pred + truth) / 2 - expected))
            continue
        if seed == 50:
            model = ExtraTreesRegressor(
                n_estimators=80, min_samples_leaf=5, random_state=12
            ).fit(np.vstack(xs), np.hstack(ys))
        x, y = spiral(seed)
        assert np.array_equal(f["x"], x)
        ids = [int(f["gi"]), F[:, 1].argmax(), model.predict(F).argmax()]
        w.writerow(
            [
                1 - exclude,
                seed,
                len(B),
                *[round(adjusted_rand_score(y, B[i, base]), 6) for i in ids],
            ]
        )
