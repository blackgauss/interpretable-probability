"""Small independent numerical oracle for pilot. Run after gallery.py pilot."""

import csv
import json
import subprocess

import numpy as np
from gallery import binary, cache, folds, here, names, suite, write
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler


def main():
    rows = list(csv.DictReader((here / "pilot.csv").open()))
    errors = []
    for i, (x, _) in enumerate(suite(0)):
        if i >= 12:
            break
        if i < 6:
            x = StandardScaler().fit_transform(x)
        rules = json.loads((cache / f"0-{names[i]}.json").read_text())
        costs = []
        for ix, ids in enumerate(folds(len(x))):
            train = np.delete(x, ids, axis=0)
            q = x[ids]
            write(cache / "oracle.csv", train)
            m = json.loads(
                subprocess.check_output([binary, "fit", cache / "oracle.csv"])
            )
            p = {c["name"]: np.asarray(c["labels"]) for c in m["candidates"]}
            z = p[m["selected"]]
            d = cdist(q, train, "sqeuclidean")
            nn = d.argmin(axis=1)
            r = np.partition(cdist(train, train), 16, axis=1)[:, 16]
            costs.append(
                [
                    -np.mean(
                        logsumexp(
                            -0.5 * d / (h * r) ** 2 - np.log(2 * np.pi * (h * r) ** 2),
                            axis=1,
                        )
                        - np.log(len(train))
                    )
                    / np.log(2)
                    for h in [0.25, 0.5, 1.0]
                ]
            )
            for rule in rules:
                labels = p.get(rule["name"], z)
                loss = 0
                for g in np.unique(labels):
                    block = train[labels == g]
                    sub = q[labels[nn] == g]
                    if not len(sub):
                        continue
                    cov = (
                        np.cov(block.T, bias=True)
                        + np.eye(2) * 1e-5 * train.var(axis=0).mean()
                    )
                    law = multivariate_normal(block.mean(0), cov)
                    loss += np.sum(-law.logpdf(sub) - np.log(len(block) / len(train)))
                errors.append(abs(loss / len(q) / np.log(2) - rule["folds"][ix]))
        v = np.array(costs)[:, np.argmin(np.mean(costs, axis=0))]
        errors.extend(
            [
                abs(v.mean() - float(rows[i]["kde"])),
                abs(v.std(ddof=1) / np.sqrt(5) - float(rows[i]["se"])),
            ]
        )
    print(len(errors), "comparisons, max absolute difference", max(errors))
    assert max(errors) < 1e-6


if __name__ == "__main__":
    main()
