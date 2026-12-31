"""Independent diagnostic, never fed back into the native fit."""

import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import betaln

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clustering"))
import cases

CLI = HERE.parents[1] / "target/release/iprob-clustering"


def samples(seed):
    a, b, c = [list(cases.synthetic(seed + offset)) for offset in (0, 1000, 2000)]
    for (name, x, _), (n, u, y), (m, v, t) in zip(a, b, c, strict=True):
        assert name == n == m
        if name == "bridge":
            y = t = None
        yield name, x, u, v, y, t
    # Wine has a duplicate-aware test fold prepared by the tabular benchmark.
    name, x, _, u, y = next(cases.real(seed))
    assert name == "Wine"
    _, idx = np.unique(u, axis=0, return_index=True)
    idx.sort()
    u, y = u[idx], y[idx]
    assert not set(map(tuple, u)).intersection(map(tuple, x))
    mid = len(u) // 2
    yield name, x, u[:mid], u[mid:], y[:mid], y[mid:]


def pairs(u, rng):
    # For each anchor, sample either a held-out neighbor or another
    # held-out observation, with the source chosen by a fair coin.
    n = len(u)
    labels = rng.integers(2, size=n)
    dist = cdist(u, u)
    np.fill_diagonal(dist, np.inf)
    nearest = np.argsort(dist, kind="stable", axis=1)[:, :6]
    i = np.arange(n)
    j = np.where(
        labels,
        nearest[i, rng.integers(6, size=n)],
        (i + rng.integers(1, n, size=n)) % n,
    )
    return j, labels


def counts(ids, labels, k):
    return np.bincount(2 * ids + labels, minlength=2 * k).reshape(k, 2)


def saved_bits(c):
    # KT integrated likelihood for binary targets given co-membership.
    return c.sum() + (
        betaln(c[:, 0] + 0.5, c[:, 1] + 0.5) - betaln(0.5, 0.5)
    ).sum() / math.log(2)


def relation(a, b, p, q, models):
    if len(set(a)) == 1:
        return 0.0, 0.0
    j, y = p
    k, t = q
    c = counts((a == a[j]).astype(int), y, 2)
    bits = saved_bits(c) - math.ceil(math.log2(models))
    law = (c + 0.5) / (c.sum(axis=1, keepdims=True) + 1)
    test = np.log2(2 * law[(b == b[k]).astype(int), t]).mean()
    return bits, test


def score(a, b, y, t):
    if y is None:
        return ""
    c = counts(a, y.astype(int), int(max(a.max(), b.max())) + 1)
    rate = y.mean()
    conditional = (c[:, 1] + 2 * rate) / (c.sum(axis=1) + 2)
    return float(np.mean((t - rate) ** 2 - (t - conditional[b]) ** 2))


def trial(seed, name, x, u, v, y, t, tmp):
    cases.write(tmp / "train.csv", x)
    uv = np.vstack([u, v])
    cases.write(tmp / "test.csv", uv)
    result = json.loads(
        subprocess.check_output(
            [CLI, "fit", tmp / "train.csv", "--test", tmp / "test.csv"]
        )
    )
    pred = np.array(result["predictions"])
    nearest = cdist(uv, x).argmin(axis=1)
    assert np.array_equal(np.array(result["assignments"])[nearest], pred)
    rng = np.random.default_rng(10000 + seed)
    p, q = pairs(u, rng), pairs(v, rng)
    # Negative relation target. Independently shuffle the source coins.
    p0, q0 = (p[0], rng.permutation(p[1])), (q[0], rng.permutation(q[1]))
    control = (uv[:, 0] > np.median(x[:, 0])).astype(int)
    # Negative outcome probe on independently generated labels.
    r, s = rng.integers(2, size=len(u)), rng.integers(2, size=len(v))

    def assess(z, models):
        a, b = z[: len(u)], z[len(u) :]
        bits, gain = relation(a, b, p, q, models)
        random_bits, random_gain = relation(a, b, p0, q0, models)
        return (
            bits,
            gain,
            random_bits,
            random_gain,
            score(a, b, y, t),
            score(a, b, r, s),
        )

    yield "native", result["selected"], assess(pred, 1)
    yield "median", "first_axis", assess(control, 1)
    # Candidate index conditional on both ends knowing the native proposal set.
    alt = result["candidates"]
    null = ("trivial", (0, 0, 0, 0, 0 if y is not None else "", 0))
    best = null
    winners = [(0, null), (0, null)]
    penalty = math.ceil(math.log2(len(alt)))
    for c in alt:
        labels = np.array(c["labels"])[nearest]
        if len(set(labels[: len(u)])) < 2:
            continue
        row = assess(labels, len(alt))
        if row[0] > best[1][0]:
            best = c["name"], row
        # Optional supervised choice using only calibration labels after discovery.
        for i, target in enumerate([y, r]):
            if target is None:
                continue
            split = counts(labels[: len(u)], target.astype(int), int(labels.max()) + 1)
            saving = (
                saved_bits(split)
                - saved_bits(split.sum(axis=0, keepdims=True))
                - penalty
            )
            if saving > winners[i][0]:
                winners[i] = (saving, (c["name"], row))
    yield "code", *best
    if y is not None:
        yield "outcome", *winners[0][1]
    yield "random", *winners[1][1]


def main():
    with (
        tempfile.TemporaryDirectory() as tmp,
        (HERE / "heldout.csv").open("w", newline="") as f,
    ):
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "case",
                "seed",
                "rule",
                "choice",
                "cal_bits",
                "query_bits_per_pair",
                "shuffled_cal_bits",
                "shuffled_query_bpp",
                "outcome_brier_gain",
                "random_brier_gain",
            ]
        )
        for seed in range(50, 55):
            for sample in samples(seed):
                for rule, choice, values in trial(seed, *sample, Path(tmp)):
                    out.writerow(
                        [
                            sample[0],
                            seed,
                            rule,
                            choice,
                            *[round(x, 7) if x != "" else "" for x in values],
                        ]
                    )


if __name__ == "__main__":
    main()
