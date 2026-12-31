"""Prepare anonymous observed measurements. Truth is evaluator-only."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
HAR = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
manifest = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(case, rng, splits, truth):
    out = ROOT / case
    out.mkdir(exist_ok=True, parents=True)
    d = splits[0][1].shape[1]
    perm = rng.permutation(d)
    inv = np.argsort(perm)
    flip = rng.integers(2, size=d)
    truth.update(flip=flip.tolist(), original_columns=perm.tolist())

    def mapped(cols):
        return sorted(int(inv[i]) for i in cols)

    truth["groups"] = [mapped(g) for g in truth["groups"]]
    for key in ["shared", "nuisance", "xor"]:
        truth[key] = mapped(truth.get(key, []))
    seen = set()
    for name, (ids, x) in zip(["train", "val", "test"], splits, strict=True):
        assert seen.isdisjoint(ids)
        seen.update(ids)
        assert np.isin(x, [0, 1]).all()
        z = np.column_stack([ids, x[:, perm].astype(int) ^ flip])
        rng.shuffle(z)
        path = out / (name + ".txt")
        np.savetxt(path, z, fmt="%d")
        manifest[str(path.relative_to(ROOT))] = digest(path)
    path = out / "truth.json"
    path.write_text(json.dumps(truth, sort_keys=True, indent=1) + "\n")
    manifest[str(path.relative_to(ROOT))] = digest(path)


def synthetic(case, kind, seed, size=2000):
    rng = np.random.default_rng(seed)
    n = size + 1000
    truth = {"seed": seed, "k": [], "groups": [], "edges": [], "link": 0.6}

    def coin():
        return rng.integers(2, size=n)

    def noisy(bit, corr):
        return bit ^ (rng.random(n) < (1 - corr) / 2)

    if kind in ["noise", "shuffled"]:
        x = rng.integers(2, size=(n, 8))
        if kind == "shuffled":
            z = coin()
            for j in range(8):
                x[:, j] = noisy(z, 0.8)
                for block in np.split(x[:, j], [size, size + 500]):
                    rng.shuffle(block)
        truth["nuisance"] = list(range(8))
    elif kind == "parity":
        a, b = coin(), coin()
        x = np.column_stack([a, b, noisy(a ^ b, 0.94), coin(), coin(), coin()])
        truth.update(xor=[0, 1, 2], nuisance=[3, 4, 5])
    else:
        counts = {
            "mix2": [8],
            "mix3": [9],
            "groups": [3, 4],
            "tree": [3, 4, 5],
            "overlap": [3, 4],
        }
        widths = [4] * (int(kind[4:]) // 4) if kind.startswith("wide") else counts[kind]
        zs = []
        columns = []
        corr = []
        for i, w in enumerate(widths):
            k = 3 if kind == "mix3" else 2
            if i:
                parent = (
                    i - 1 if case.endswith("deep") or kind == "tree" else (i - 1) // 2
                )
                z = noisy(zs[parent], 0.6)
                truth["edges"].append([parent, i])
            else:
                z = rng.integers(k, size=n)
            zs.append(z)
            truth["groups"].append(list(range(len(columns), len(columns) + w)))
            truth["k"].append(k)
            for j in range(w):
                c = float(rng.uniform(0.72, 0.90))
                corr.append(c)
                columns.append(noisy(z == j % 3 if k == 3 else z, c))
        truth["original_emission_strengths"] = corr
        if kind == "groups":
            truth["nuisance"] = [len(columns)]
            columns.append(coin())
        if kind == "overlap":
            truth["shared"] = [len(columns)]
            columns.append(noisy(zs[0] ^ zs[1], 0.94))
        x = np.column_stack(columns)
    idx = np.split(np.arange(n), [size, size + 500])
    save(case, rng, [(a, x[a]) for a in idx], truth)


def har():
    path = ROOT / "har.zip"
    assert digest(path) == HAR
    with zipfile.ZipFile(path) as outer:
        archive = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
    names = [f"{s}_{axis}" for s in ["body_acc", "body_gyro"] for axis in "xyz"]

    def data(part):
        folder = f"UCI HAR Dataset/{part}/"
        with zipfile.ZipFile(archive) as z:

            def get(prefix):
                with z.open(folder + prefix + "_" + part + ".txt") as f:
                    return np.loadtxt(f)

            ids = get("subject").astype(int)
            vals = [get("Inertial Signals/" + name).std(axis=1) for name in names]
            vals.extend(
                get("Inertial Signals/total_acc_" + axis).mean(axis=1) for axis in "xy"
            )
            return ids, np.column_stack(vals)

    train, test = data("train"), data("test")
    for r in [1, 2, 3]:
        rng = np.random.default_rng(24000 + r)
        pool = rng.permutation(np.unique(train[0]))
        splits = []
        sources = []
        for (ids, x), subjects, n in [
            (train, pool[:16], 125),
            (train, pool[16:], 100),
            (test, np.unique(test[0]), 100),
        ]:
            rows = np.concatenate(
                [
                    rng.choice(np.flatnonzero(ids == s)[::2], n, replace=False)
                    for s in subjects
                ]
            )
            sources.append(
                {"subjects": subjects.tolist(), "original_rows": rows.tolist()}
            )
            if not splits:
                threshold = np.median(x[rows], axis=0)
            splits.append((ids[rows], x[rows] > threshold))
        save(
            f"har{r}",
            rng,
            splits,
            {
                "seed": 24000 + r,
                "groups": [],
                "k": [],
                "edges": [],
                "splits": sources,
                "original_medians": threshold.tolist(),
                "original_fields": names + ["total_acc_x", "total_acc_y"],
            },
        )


for i, kind in enumerate(
    ["noise", "shuffled", "mix2", "mix3", "groups", "tree", "parity", "overlap"]
):
    for r in [1, 2, 3]:
        synthetic(kind + str(r), kind, 41000 + 10 * i + r)
for d in [16, 32, 64, 128]:
    synthetic(f"wide{d}", f"wide{d}", 51000 + d)
for i, (suffix, n) in enumerate([("small", 500), ("large", 5000), ("deep", 2000)]):
    synthetic("wide64" + suffix, "wide64", 52000 + i, n)
har()
(ROOT / "manifest.json").write_text(
    json.dumps(manifest, sort_keys=True, indent=1) + "\n"
)
print(len(manifest) // 4, "cases", digest(ROOT / "manifest.json"))
