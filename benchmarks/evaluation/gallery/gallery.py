"""Generate unlabeled inputs, call the native CLI, score saved outputs separately."""

import csv
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.preprocessing import StandardScaler

here = Path(__file__).resolve().parent
root = here.parents[2]
sys.path.insert(0, str(root / "benchmarks/clustering"))
from cases import synthetic, write
from run import baseline

cache = here / "cache"
binary = (
    Path(os.getenv("CARGO_TARGET_DIR", root / "target")) / "release/iprob-clustering"
)
names = [
    "Circles",
    "Moons",
    "Unequal spread",
    "Elongated",
    "Blobs",
    "Uniform",
    "Clean spirals",
    "Spirals",
    "Noisy spirals",
    "Bridge",
    "Overlap",
    "Gradient",
    "Curve",
    "Strip",
    "Highdim",
]
methods = [
    "native",
    "trivial",
    "code",
    "guarded",
    "refinement",
    "no_kde",
    "no_penalty",
    "no_split",
    "marginal",
    "fallback",
]


def folds(n):
    return [
        f.tolist() for f in np.array_split(np.random.default_rng(72).permutation(n), 5)
    ]


def suite(s):
    a, b = (30, 170) if s == 0 else (3000 + s, 4000 + s)
    yield make_circles(n_samples=500, factor=0.5, noise=0.05, random_state=a)
    yield make_moons(n_samples=500, noise=0.05, random_state=a)
    yield make_blobs(n_samples=500, cluster_std=[1, 2.5, 0.5], random_state=b)
    x, y = make_blobs(n_samples=500, random_state=b)
    yield x @ np.array([[0.6, -0.6], [-0.4, 0.8]]), y
    yield make_blobs(n_samples=500, random_state=a)
    yield np.random.RandomState(a).rand(500, 2), None
    d = {k: (x, y) for k, x, y in synthetic(5000 + s if s else 50)}
    for k in ["clean", "spirals", "noisy", "bridge", "overlap", "gradient"]:
        yield d[k]
    r = np.random.default_rng(6000 + s)
    t = np.linspace(-3, 3, 500)
    yield np.c_[t, np.sin(2 * t)] + r.normal(0, 0.015, (500, 2)), None
    yield np.c_[t, r.normal(0, 0.12, len(t))], None
    yield d["highdim"]


def real(s):
    source = Path(os.environ.get("LEARNING_CACHE", root / "benchmarks/learning/cache"))
    rng = np.random.default_rng(7100 + s)
    with ZipFile(source / "186.zip") as z:
        d = np.loadtxt(z.open("winequality-red.csv"), delimiter=";", skiprows=1)
        # Retain only first occurrence of a feature vector.
        pick = rng.choice(
            np.unique(d[:, :-1], axis=0, return_index=True)[1], 500, replace=False
        )
        x, y = d[pick, :-1], (d[pick, -1] >= 6).astype(int)
        yield "Wine", x[:400], y[:400], x[400:], y[400:], folds(400)
    with (
        ZipFile(source / "240.zip") as a,
        ZipFile(BytesIO(a.read("UCI HAR Dataset.zip"))) as z,
    ):

        def sample(p, n):
            def read(name):
                return np.loadtxt(z.open(f"UCI HAR Dataset/{p}/{name}_{p}.txt"))

            g = read("subject")
            ids = rng.choice(len(g), n, replace=False)
            return read("X")[ids, :40], read("y")[ids].astype(int) - 1, g[ids]

        x, y, g = sample("train", 400)
        q, t, h = sample("test", 100)
        assert not set(g) & set(h)
        parts = [
            np.flatnonzero(np.isin(g, b)).tolist()
            for b in np.array_split(rng.permutation(np.unique(g)), 5)
        ]
        yield "HAR", x, y, q, t, parts


def fit(x, f, q=None, flags=()):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write(d / "train", x)
        (d / "folds").write_text(json.dumps(f))
        args = [
            binary,
            "fit",
            d / "train",
            "--evaluate",
            "guarded",
            "--folds",
            d / "folds",
            *flags,
        ]
        if q is not None:
            write(d / "test", q)
            args.extend(["--test", d / "test"])
        return json.loads(subprocess.check_output(args))


def measure(y, z):
    if y is None:
        return ""
    keep = y >= 0
    return round(float(ari(y[keep], z[keep])), 7)


def score(m, y, query):
    ev = m["evaluation"]
    chosen = ev["choices"]
    labels = {c["name"]: np.array(c["labels"]) for c in m["candidates"]}
    if query:
        labels = {k: np.array(v) for k, v in m["candidate_predictions"].items()}
    vals = {k: measure(y, v) for k, v in labels.items()}
    keys = {k: chosen[k] for k in methods}
    keys["oracle"] = max(vals, key=vals.get) if y is not None else "trivial"
    stats = {k: vals[v] for k, v in keys.items()}
    for k, v in keys.items():
        stats[k + "_id"] = v
        stats[k + "_groups"] = len(np.unique(labels[v]))
    rules = {c["name"]: c for c in ev["rules"]}
    for k, v in [("native", "native"), ("code", keys["code"]), ("trivial", "trivial")]:
        stats[k + "_bits"] = rules[v]["bits"]
    stats.update(
        kde=ev["kde_bits"],
        se=ev["kde_se"],
        penalty=ev["penalty"],
        missing=sum(c["missing"] for c in rules.values()),
        opportunities=5 * len(rules),
        reason=ev["reason"],
        relation=ev["code_vs_native"]["relation"],
        code_requested=ev["code_request"],
        fallback_requested=ev["fallback_request"],
        fallback_missing=rules[ev["fallback_request"]]["missing"],
        code_missing=rules[ev["code_request"]]["missing"],
    )
    return stats, labels, keys


def evaluate(s, name, x, y, q, t, f):
    m = fit(x, f, q)
    out, z, keys = score(m, t, True)
    out.update(seed=s, case=name)
    # Same nearest training row extension for all methods. Check native predictions.
    scaler = StandardScaler().fit(x)
    a = scaler.transform(x)
    b = scaler.transform(q)
    idx = cdist(b, a).argmin(1)
    for c in m["candidates"]:
        assert np.array_equal(z[c["name"]], np.array(c["labels"])[idx]), (
            s,
            name,
            c["name"],
        )
    k = {"Blobs": 3, "Unequal spread": 3, "Elongated": 3, "HAR": 6}.get(
        name, 2 if y is not None else 3
    )
    for method, v in baseline(a, k, 10000 + s):
        out[method] = measure(t, v[idx])
        out[method + "_groups"] = len(set(v[idx]) - {-1})
    # Refit on disjoint portions, respecting HAR groups.
    halves = []
    for part in (
        [f[:2], f[2:]]
        if name == "HAR"
        else [
            [a]
            for a in np.array_split(np.random.default_rng(72).permutation(len(x)), 2)
        ]
    ):
        ids = np.sort(np.concatenate(part))
        newfolds = (
            [np.searchsorted(ids, l).tolist() for l in part]
            if name == "HAR"
            else folds(len(ids))
        )
        sm = fit(x[ids], newfolds, q)
        halves.append(
            {
                k: sm["candidate_predictions"][sm["evaluation"]["choices"][k]]
                for k in ["native", "guarded"]
            }
        )
    for k in halves[0]:
        out[k + "_stability"] = round(ari(halves[0][k], halves[1][k]), 7)
    if s == 101 or out["native"] != out["guarded"]:
        np.savez(
            cache / f"{name}-{s}",
            x=q,
            y=t if t is not None else np.zeros(len(q)),
            **{k: z[keys[k]] for k in ["native", "code", "guarded", "oracle"]},
        )
    return out


def run(job):
    mode, s = job
    rows = []
    if mode == "real":
        for args in real(s):
            rows.append(evaluate(s, *args))
        return rows
    for i, (name, (x, y)) in enumerate(zip(names, suite(s), strict=True)):
        if mode == "fresh":
            ids = np.random.default_rng(9000 + s).permutation(500)
            a, b = ids[:400], ids[400:]
            rows.append(
                evaluate(
                    s,
                    name,
                    x[a],
                    None if y is None else y[a],
                    x[b],
                    None if y is None else y[b],
                    folds(400),
                )
            )
            continue
        if i >= 12:
            break
        a = StandardScaler().fit_transform(x) if i < 6 else x
        m = fit(a, folds(500), flags=["--pilot"])
        stats, z, keys = score(m, y, False)
        stats.update(case=name, seed=s)
        if s == 0:
            np.savez(
                cache / f"{name}-0",
                x=a,
                y=y if y is not None else np.zeros(len(x)),
                **{k: z[keys[k]] for k in ["native", "code", "guarded", "oracle"]},
            )
        (cache / f"{s}-{name}.json").write_text(json.dumps(m["evaluation"]["rules"]))
        # Control candidate availability and standardization separately.
        for title, data, flags in [
            ("complete", a, ["--raw"]),
            ("local", x, [] if i < 6 else ["--raw"]),
        ]:
            alt, _, _ = score(fit(data, folds(500), flags=flags), y, False)
            for key in [
                "guarded",
                "guarded_id",
                "fallback",
                "fallback_id",
                "code",
                "code_id",
            ]:
                stats[title + "_" + key] = alt[key]
        rows.append(stats)
    return rows


if __name__ == "__main__":
    cache.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv("JOBS", "5"))) as pool:
        for mode in sys.argv[1:]:
            tasks = {"pilot": range(21), "fresh": range(101, 121), "real": range(5)}[
                mode
            ]
            rows = []
            for group in pool.map(run, [(mode, s) for s in tasks]):
                print(mode, group[0]["seed"], flush=True)
                rows.extend(group)
            with (here / (mode + ".csv")).open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
