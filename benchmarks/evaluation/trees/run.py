"""Check group-aware prefix selection against a direct prediction oracle."""

import csv
import json
import os
import subprocess
import tempfile
from fractions import Fraction as Q
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[2]
binary = (
    Path(os.environ.get("CARGO_TARGET_DIR", root / "target")) / "release/iprob-tabular"
)
cache = Path(os.environ.get("LEARNING_CACHE", root / "benchmarks/learning/cache"))


def tables():
    with (
        ZipFile(cache / "240.zip") as archive,
        ZipFile(BytesIO(archive.read("UCI HAR Dataset.zip"))) as z,
    ):

        def load(name):
            return np.loadtxt(z.open("UCI HAR Dataset/train/" + name + "_train.txt"))

        g = load("subject").astype(int)
        x = load("X")[:, :12].round(5)
        y = load("y").astype(int)
        rng = np.random.default_rng(160)
        ids = np.concatenate(
            [
                rng.choice(np.flatnonzero(g == j), 60, replace=False)
                for j in np.unique(g)
            ]
        )
        for target, v in [("Activity", y), ("Mobile", (y <= 3).astype(int))]:
            yield target, np.column_stack((g[ids], x[ids], v[ids]))
    with ZipFile(cache / "186.zip") as z:
        wine = np.loadtxt(z.open("winequality-red.csv"), delimiter=";", skiprows=1)
        _, ix = np.unique(wine[:, :-1], axis=0, return_index=True)
        wine = wine[np.sort(ix)]
        yield (
            "Wine",
            np.column_stack((np.arange(len(wine)), wine[:, :-1], wine[:, -1] >= 6)),
        )


def call(*a):
    return json.loads(subprocess.check_output([binary, *map(str, a)]))


with (here / "results.csv").open("w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "question",
            "n",
            "test_groups",
            "depth",
            "selected",
            "validation",
            "test",
            "paired_delta",
            "low",
            "high",
            "disagreement",
        ]
    )
    for name, x in tables():
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)

            def table(file, a, path=path):
                np.savetxt(
                    path / file,
                    a,
                    fmt="%.7g",
                    delimiter=",",
                    comments="",
                    header=",".join(
                        ["group", *[f"x{i}" for i in range(a.shape[1] - 2)], "y"]
                    ),
                )

            table("data", x)
            config = {
                "depth": 5,
                "folds": 4,
                "group": "group",
                "min_leaf": 8,
                "seed": 71,
                "draws": 500,
            }
            (path / "options").write_text(json.dumps(config))
            v = call("evaluate", path / "data", "y", path / "options", path / "model")
            test = v["active_test_ids"]
            assert set(x[test, 0]).isdisjoint(x[v["refit_ids"], 0])
            for f in v["folds"]:
                assert set(x[f["validation"], 0]).isdisjoint(x[f["train"], 0])
            table("test", x[test])
            pred = call("predict", path / "model", path / "test", "--exact")
            y = x[test, -1].astype(int)
            loss = sum(
                (Q(p) - int(str(k) == label)) ** 2
                for k, row in zip(y, pred["predictions"], strict=True)
                for label, p in zip(pred["classes"], row, strict=True)
            ) / len(y)
            selected = v["selected"]
            assert loss == Q(v["candidates"][selected]["test_loss"])
            b = v["test_selected_minus_original"]
            assert Q(b["delta"]) == loss - Q(v["candidates"][-1]["test_loss"])
            (path / "report").write_text(json.dumps(v))
            assert (
                call(
                    "replay-evaluation", path / "data", path / "report", path / "model"
                )
                == v
            )
            print(
                name,
                len(x),
                b["groups"],
                selected,
                float(loss),
                float(Q(b["delta"])),
                [float(Q(x)) for x in b["percentiles"]],
                flush=True,
            )
            for c in v["candidates"]:
                w.writerow(
                    [
                        name,
                        len(x),
                        b["groups"],
                        c["depth"],
                        selected,
                        c["validation_loss"],
                        c["test_loss"],
                        b["delta"],
                        *b["percentiles"],
                        c["stability_first_two_fits"]["disagreement"],
                    ]
                )
