"""Compare complexity, model disagreement and predictive risk along a pruning path."""

import csv
import hashlib
import json
import math
import statistics
import subprocess
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
from tempfile import TemporaryDirectory

cli = "target/release/iprob-tabular"
cache = Path("benchmarks/learning/cache")


def run(*args):
    return json.loads(subprocess.check_output([cli, *args]))


def paths(task, f, root):
    source = cache / f"{task}{f}"
    rows = list(csv.reader((source / "train.csv").open()))
    head = rows.pop(0)

    # Identical predictors never appear on opposite sides of the validation split.
    def held(row):
        return hashlib.sha256(json.dumps(row[:-1]).encode()).digest()[0] < 51

    fit, val = root / "fit.csv", root / "val.csv"
    for file in (fit, val):
        with file.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(head)
            writer.writerows(r for r in rows if held(r) == (file == val))
    test = source / "test.csv"
    truth = list(map(int, (source / "truth.txt").read_text().split()))
    x = list(csv.reader(test.open()))[1:]
    inputs = [[Q(v) for v in row] for row in x]
    assert len(inputs) == len(truth)
    for slots in (1, 6):
        full = root / f"full{slots}"
        opts = (
            "--depth",
            "5",
            "--min-leaf",
            "12",
            "--trees",
            str(slots),
            "--seed",
            str(71 + f),
        )
        run("fit", fit, "target", full, *opts)
        selected = root / f"selected{slots}"
        chosen = run(
            "fit",
            fit,
            "target",
            selected,
            *opts,
            "--validation",
            val,
            "--tolerance",
            "0.01",
        )
        best = chosen["model"]["depth"]
        for depth in range(6):
            reduced = root / f"prefix{slots}-{depth}"
            model = run("simplify", full, str(depth), reduced)["model"]
            scores = run("predict", reduced, test, "--exact")["predictions"]
            if depth == best:
                assert (
                    scores == run("predict", selected, test, "--exact")["predictions"]
                )
            z = json.loads(reduced.read_text())["model"]
            assert z["names"] == head[:-1]
            groups, features, widths, brier = Counter(), set(), [], []

            def structure(node, features=features):
                if "leaf" in node:
                    return node["prediction"]
                features.add(node["feature"])
                return [
                    node["feature"],
                    node["threshold"],
                    structure(node["left"]),
                    structure(node["right"]),
                ]

            size = len(
                json.dumps(list(map(structure, z["trees"])), separators=(",", ":"))
            )
            for row, score, label in zip(inputs, scores, truth, strict=True):
                values, ids = [], []
                for node in z["trees"]:
                    while "leaf" not in node:
                        side = row[node["feature"]] > Q(node["threshold"])
                        node = node["right" if side else "left"]
                    values.append(Q(node["prediction"][1]))
                    ids.append(node["leaf"])
                assert sum(values) / slots == Q(score[1])
                widths.append(float(max(values) - min(values)))
                groups[tuple(ids)] += 1
                brier.append((float(Q(score[1])) - label) ** 2)
            entropy = -sum(
                (n / len(x)) * math.log2(n / len(x)) for n in groups.values()
            )
            yield [
                task,
                f,
                slots,
                depth,
                int(depth == best),
                model["leaves"],
                len(groups),
                len(features),
                size,
                entropy,
                statistics.mean(widths),
                statistics.mean(brier),
            ]


if __name__ == "__main__":
    with Path(__file__).with_name("pruning.csv").open("w") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "fold",
                "slots",
                "depth",
                "chosen",
                "leaves",
                "states",
                "features",
                "rule_bytes",
                "entropy_bits",
                "mean_range",
                "brier",
            ]
        )
        for task in ("Wine", "Bank", "Breast", "Spam"):
            for fold in range(5):
                with TemporaryDirectory() as tmp:
                    writer.writerows(paths(task, fold, Path(tmp)))
                print(task, fold, flush=True)
