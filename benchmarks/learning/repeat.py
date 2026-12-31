"""Independent replication check against an optional previous score table."""

import sys

import pandas as pd

old = pd.read_csv(sys.argv[1])
new = pd.read_csv("cache/run0.csv")
matched = old.merge(new, on=["task", "model", "fold"], validate="one_to_one")
assert len(matched) == 60
for metric in ["AUC", "Brier"]:
    print(metric, abs(matched[metric] - matched[metric.lower()]).max())
