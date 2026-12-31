"""Benchmark all methods on the same rows. No labels in native inputs."""

import csv
import json
import os
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.cluster import (
    DBSCAN,
    HDBSCAN,
    AgglomerativeClustering,
    KMeans,
    SpectralClustering,
)
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.mixture import GaussianMixture

from cases import cache, cases, write

binary = Path(
    os.environ.get(
        "CLUSTER_BINARY", cache.parents[2] / "target/release/iprob-clustering"
    )
)


def baseline(x, k, seed):
    yield "KMeans", KMeans(k, random_state=seed, n_init=10).fit_predict(x)
    yield "Ward", AgglomerativeClustering(k).fit_predict(x)
    dist = cdist(x, x)
    eps = 1.4 * np.median(np.partition(dist, 6)[:, 6])
    yield "DBSCAN", DBSCAN(eps=max(eps, 1e-12), min_samples=5).fit_predict(x)
    yield (
        "HDBSCAN",
        HDBSCAN(copy=True, min_cluster_size=15, min_samples=5).fit_predict(x),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Graph is not fully connected.*")
        yield (
            "Spectral",
            SpectralClustering(
                k, affinity="nearest_neighbors", n_neighbors=10, random_state=seed
            ).fit_predict(x),
        )
    yield (
        "GMM",
        GaussianMixture(
            k, covariance_type="full", random_state=seed, n_init=3
        ).fit_predict(x),
    )
    for j in (6, 12):
        yield (
            "graph" + str(j),
            connected_components(
                dist <= np.partition(dist, j)[:, j, None], directed=False
            )[1],
        )


def evaluate(z, x, y, u, t, subsample, small, seconds, predict):
    z = np.asarray(z)
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    neighbors = np.argsort(d)[:, :6]
    groups, mass = np.unique(z[z >= 0], return_counts=True)
    row = {
        "seconds": seconds,
        "k": len(groups),
        "coverage": (z >= 0).mean(),
        "largest": mass.max(initial=0) / len(z),
        "retained": ((z[:, None] == z[neighbors]) & (z[:, None] >= 0)).mean(),
        "stability": ari(z[subsample], small),
    }
    if y is not None:
        keep = y >= 0
        row["ari"] = ari(y[keep], z[keep])
    if u is not None:
        # Same nearest training observation extension for all algorithms.
        a = z[cdist(u, x).argmin(axis=1)]
        row["transfer"] = ari(t, a)
        if predict is not None:
            row["native_transfer"] = ari(t, predict)
        # Post-fit majority probe. No supervision for clustering.
        prior = Counter(y).most_common(1)[0][0]
        majority = {g: Counter(y[z == g]).most_common(1)[0][0] for g in groups}
        row["probe"] = np.mean(
            [majority.get(g, prior) == label for g, label in zip(a, t, strict=True)]
        )
        row["constant"] = np.mean(t == prior)
    return row


def profile(gen):
    results = {}
    while True:
        start = time.perf_counter()
        try:
            name, z = next(gen)
        except StopIteration:
            return results
        results[name] = (z, time.perf_counter() - start)


def run(native):
    mode = "native" if native else "base"
    with open(mode + ".csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "case",
                "seed",
                "method",
                "ari",
                "k",
                "coverage",
                "largest",
                "retained",
                "stability",
                "transfer",
                "native_transfer",
                "probe",
                "constant",
                "seconds",
                "selected",
                "status",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for seed in range(50, 55):
            for case, x, y, u, t in cases(seed):
                k = {"MNIST": 10, "Text": 6, "Transition": 6, "HAR": 6}.get(case, 2)
                ids = np.random.default_rng(seed + 10).choice(
                    len(x), int(0.8 * len(x)), replace=False
                )
                predict = None
                extra = {}
                if native:
                    result, small, predict, extra = iprob(x, u, ids, case, seed)
                else:
                    result = profile(baseline(x, k, seed))
                    small = profile(baseline(x[ids], k, seed))
                for name, (z, s) in result.items():
                    row = evaluate(z, x, y, u, t, ids, small[name][0], s, predict)
                    w.writerow(
                        dict(
                            case=case,
                            seed=seed,
                            method=name,
                            **extra,
                            **{key: round(float(v), 6) for key, v in row.items()},
                        )
                    )
                if seed == 50:
                    np.savez(
                        cache / f"{mode}-{case}.npz",
                        x=x,
                        y=y if y is not None else np.zeros(len(x)),
                        **{name: z for name, (z, _) in result.items()},
                    )
                f.flush()
                print(case, seed, flush=True)


if __name__ == "__main__" and sys.argv[1] == "base":
    run(False)


def fit(x, u):
    write(cache / "fit.csv", x)
    args = [binary, "fit", cache / "fit.csv"]
    if u is not None:
        write(cache / "test.csv", u)
        args.extend(["--test", cache / "test.csv"])
    return json.loads(subprocess.check_output(args))


def iprob(x, u, ids, case, seed):
    start = time.perf_counter()
    obj = fit(x, u)
    elapsed = time.perf_counter() - start
    small = fit(x[ids], None)
    (cache / f"{case}-{seed}.json").write_text(json.dumps(obj))

    def extract(data, seconds):
        return {"iprob": (np.asarray(data["assignments"]), seconds)}

    return (
        extract(obj, elapsed),
        extract(small, 0),
        obj.get("predictions"),
        {k: obj[k] for k in ("selected", "status")},
    )


if __name__ == "__main__" and sys.argv[1] == "native":
    run(True)
