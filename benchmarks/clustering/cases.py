"""Inputs and evaluation labels live in separate arrays throughout."""

import math
import random
from pathlib import Path

import numpy as np

cache = Path(__file__).resolve().parent / "cache"
cache.mkdir(exist_ok=True)


def write(path, x):
    np.savetxt(
        path,
        x,
        delimiter=",",
        comments="",
        header=",".join(f"f{i}" for i in range(x.shape[1])),
    )


def spiral(seed):
    rng = random.Random(seed)
    rows = []
    for i in range(500):
        t = rng.random()
        a = 3 * (t * math.pi) + math.pi * (i % 2)
        rows.append(
            (
                (0.14 + t) * math.cos(a) + rng.gauss(0, 0.045),
                (0.14 + t) * math.sin(a) + rng.gauss(0, 0.045),
                i % 2,
            )
        )
    rng.shuffle(rows)
    x = np.array(rows)
    return x[:, :2], x[:, 2].astype(int)


def synthetic(seed):
    from sklearn.datasets import make_circles, make_moons

    r = np.random.default_rng(seed)
    x, y = spiral(seed)
    yield "spirals", x, y
    # Stratified sampling and noise as in transfer.rs, independent RNG.
    source = np.random.default_rng(seed + 100)
    t = (np.tile(np.arange(250), 2) + source.random(500)) / 250
    side = np.repeat([0, 1], 250)
    a = 3.2 * np.pi * t + side * np.pi
    clean = np.c_[np.cos(a), np.sin(a)] * (t + 0.14)[:, None] + source.uniform(
        -0.018, 0.018, (500, 2)
    )
    perm = source.permutation(500)
    yield "clean", clean[perm], side[perm]
    yield "noisy", x + r.normal(0, 0.085, x.shape), y
    yield "moons", *make_moons(500, noise=0.045, random_state=seed)
    yield "rings", *make_circles(500, noise=0.045, factor=0.48, random_state=seed)
    g = r.normal(size=x.shape)
    shift = np.c_[2 * y - 1, np.zeros(500)]
    yield "separated", g + shift * 4, y
    yield "overlap", g + shift, y
    yield "anisotropic", (g + shift * 3) @ np.array([[0.32, 0.25], [-2, 2]]), y
    yield "uneven", g * (0.18 + 0.82 * y[:, None]) + shift * 2.6, y
    bridge = g * 0.6 + shift * 3
    bridge[:40] = r.uniform([-3, -0.08], [3, 0.08], (40, 2))
    yield "bridge", bridge, np.where(np.arange(500) < 40, -1, y)
    yield "noise", r.uniform(-1, 1, x.shape), None
    yield "gradient", r.triangular(-1, -1, 1, x.shape), None
    yield "highdim", r.normal(size=(500, 40)), None


if __name__ == "__main__":
    for name, x, y in synthetic(50):
        write(cache / (name + ".csv"), x)
        if y is not None:
            np.savetxt(cache / (name + ".truth"), y, fmt="%d")


def real(seed):
    import os
    import re
    from io import BytesIO
    from zipfile import ZipFile

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler

    r = np.random.default_rng(seed)
    root = Path(os.environ.get("LEARNING_CACHE", cache.parents[1] / "learning/cache"))
    for case in ("Wine", "HAR", "MNIST", "Transition"):
        if case == "Transition":
            with (
                ZipFile(root / "240.zip") as archive,
                ZipFile(BytesIO(archive.read("UCI HAR Dataset.zip"))) as z,
            ):

                def samples(part):
                    folder = f"UCI HAR Dataset/{part}/"
                    signals = np.stack(
                        [
                            np.loadtxt(
                                z.open(
                                    folder + f"Inertial Signals/body_acc_{a}_{part}.txt"
                                )
                            )
                            for a in "xyz"
                        ],
                        axis=-1,
                    )
                    # Window-local change in RMS acceleration.
                    bins = np.sqrt((signals.reshape(-1, 8, 16, 3) ** 2).mean(axis=2))
                    return np.diff(bins, axis=1).reshape(-1, 21), np.loadtxt(
                        z.open(folder + f"y_{part}.txt")
                    )

                x, y = samples("train")
                u, t = samples("test")
        else:
            folder = root / (case + str(seed % 2))
            d = np.loadtxt(folder / "train.csv", delimiter=",", skiprows=1)
            x, y = d[:, :-1], d[:, -1]
            u = np.loadtxt(folder / "test.csv", delimiter=",", skiprows=1)
            t = np.loadtxt(folder / "truth.txt")
        a = r.choice(len(x), 500, replace=False)
        b = r.choice(len(u), 150, replace=False)
        scale = StandardScaler().fit(x[a])
        yield case, scale.transform(x[a]), y[a], scale.transform(u[b]), t[b]
    docs = []
    for label, module in enumerate(
        ("causal", "counts", "hidden", "sample", "logistic", "information")
    ):
        src = (cache.parents[2] / "crates/iprob/src" / (module + ".rs")).read_text()
        for block in re.findall(r"(?m)(?:^[ \t]*///[^\n]*\n)+", src):
            s = " ".join(block.replace("///", "").split())
            if len(s) >= 50 and "```" not in s:
                docs.append((s, label))
    texts, y = zip(*docs, strict=True)
    order = r.permutation(len(y))
    a, b = order[: int(0.8 * len(y))], order[int(0.8 * len(y)) :]
    embed = TfidfVectorizer(max_features=128, stop_words="english")
    x = embed.fit_transform(np.array(texts)[a]).toarray()
    yield (
        "Text",
        x,
        np.array(y)[a],
        embed.transform(np.array(texts)[b]).toarray(),
        np.array(y)[b],
    )


def cases(seed):
    for name, x, y in synthetic(seed):
        yield name, x, y, None, None
    yield from real(seed)
