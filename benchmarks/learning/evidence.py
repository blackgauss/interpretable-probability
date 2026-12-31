"""Replay the first holdout row's explanation independently from raw CSV cells."""

import csv
import json
import subprocess
from fractions import Fraction as Q
from pathlib import Path

from datasets import cache, large, small
from structure import summary

cli = "../../target/release/iprob-tabular"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(k, f, trees):
    path = cache / f"{k}{f}"
    rows = read(path / "train.csv")
    test = read(path / "test.csv")[0]
    model = path / f"model{trees}.json"
    why = json.loads(
        subprocess.check_output([cli, "explain", model, path / "test.csv", "0"])
    )
    ev = why["evidence"]
    assert not ev["prior_weight"]
    weights = Q(ev["weight"])
    assert weights * len(ev["components"]) == 1
    pred = list(map(Q, ev["prediction"]))
    total = [Q(0)] * len(pred)
    raw_names = list(test)
    checks = 0
    for c in ev["components"]:
        ids = list(range(len(rows)))
        for rule in c["path"]:
            column = raw_names[rule["column"]]
            assert Q(test[column]) == Q(rule["value"])
            h = Q(rule["threshold"])
            right = rule["operator"] == ">"
            assert (Q(test[column]) > h) == right
            ids = [i for i in ids if (Q(rows[i][column]) > h) == right]
        assert sorted(c["rows"]) == ids and c["n"] == len(ids)
        assert c["excluded"] == len(rows) - len(ids)
        target = [rows[i]["target"] for i in ids]
        sums = (
            [target.count(a) for a in why["classes"]]
            if why["classes"]
            else [sum(map(Q, target))]
        )
        assert sums == list(map(Q, c["sum"]))
        for j, s in enumerate(sums):
            assert Q(s, len(ids)) == Q(c["prediction"][j])
            total[j] += weights * Q(s, len(ids))
        checks += 1
    assert pred == total
    # Ask for exact prediction independently on the single selected observation.
    case = path / "first.csv"
    with case.open("w") as g:
        writer = csv.DictWriter(g, raw_names)
        writer.writeheader()
        writer.writerow(test)
    output = json.loads(
        subprocess.check_output([cli, "predict", model, case, "--exact"])
    )
    assert list(map(Q, output["predictions"][0])) == total
    return ev, checks


def example(ev):
    names = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
    ]
    lines = [
        "# One prediction in six partitions",
        "",
        "First held-out wine in fold zero, selected by row order. Each row shows a full path and the count of matching training wines scoring at least 6. Thresholds and inputs are rendered in decimal for readability. The replay uses exact fractions.",
        "",
        "| Path | Positive / matched |",
        "|---|---:|",
    ]
    for c in ev["components"]:
        clauses = []
        for rule in c["path"]:
            threshold = float(Q(rule["threshold"]))
            v = float(Q(rule["value"]))
            clauses.append(
                f"{names[rule['column']]} ({v:g}) {rule['operator']} {threshold:.8g}"
            )
        lines.append(f"| {' AND '.join(clauses)} | {c['sum'][1]}/{c['n']} |")
    lines += [
        "",
        f"Each component receives weight {ev['weight']}. The average is **{ev['prediction'][1]}** ({float(Q(ev['prediction'][1])):.2%}). The same training row can occur in multiple groups. The groups do not form six independent pieces of evidence.",
    ]
    return lines


if __name__ == "__main__":
    count = 0
    for k in small + large:
        for f in range(5 if k in small else 2):
            for n in [1, 6]:
                ev, m = verify(k, f, n)
                count += m
                if k == "Wine" and f == 0 and n == 6:
                    lines = example(ev)
    lines += [
        "",
        f"Checked {count} paths from the first held-out observation in each of 60 fits. The independent CSV replay agreed with every path, membership list, count, conditional estimate and exact mixture prediction.",
    ]
    lines.extend(["", *summary()])
    Path("EVIDENCE.md").write_text("\n".join(lines) + "\n")
