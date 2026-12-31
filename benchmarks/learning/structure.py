"""Compare root decisions and fitted model size between folds."""

import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from datasets import archive, binary, cache, small


def leaf_count(node):
    return 1 if "leaf" in node else leaf_count(node["left"]) + leaf_count(node["right"])


def summary():
    out = []
    for task in small:
        x, y = binary(task)
        g = pd.util.hash_pandas_object(x, index=False)
        roots = []
        sizes = {1: [], 6: []}
        for f, (train, _) in enumerate(
            StratifiedGroupKFold(5, shuffle=True, random_state=71).split(x, y, g)
        ):
            columns = pd.get_dummies(x.iloc[train], dtype=float).columns
            for n, counts in sizes.items():
                model = json.loads(
                    (cache / f"{task}{f}" / f"model{n}.json").read_text()
                )["model"]
                counts.append(sum(map(leaf_count, model["trees"])))
                if n == 1:
                    idx = model["trees"][0]["feature"]
                    roots.append(str(columns[idx]))
        mode, count = Counter(roots).most_common(1)[0]
        if task == "Spam":
            with archive(94) as z:
                fields = [
                    s.split(":")[0]
                    for s in z.read("spambase.names").decode().splitlines()
                    if "continuous." in s and ":" in s
                ]
            assert len(fields) == 57
            mode = fields[int(mode)]
        out.append(
            f"| {task} | {mode} | {count}/5 | {np.mean(sizes[1]):.1f} | {np.mean(sizes[6]):.1f} |"
        )
    return [
        "## Root stability and model size",
        "",
        "On the four five-fold binary datasets, each root is from the single full-feature native tree. The counts measure split-variable recurrence only. The thresholds and lower branches may vary. Leaves are summed across components before averaging over folds.",
        "",
        "| Dataset | Most frequent root | Folds | Mean Native1 leaves | Mean Native6 leaves |",
        "|---|---|---|---|---|",
        *out,
    ]
