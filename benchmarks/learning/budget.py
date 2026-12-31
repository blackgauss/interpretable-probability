"""Alternative forest control with a CPU ceiling derived solely from native fitting."""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from run import cache, score, small


def compare(k, f, budget):
    path = cache / f"{k}{f}"
    start = time.process_time()
    d = pd.read_csv(path / "train.csv")
    y = d.pop("target").to_numpy()
    x = d.to_numpy(float)
    forest = RandomForestClassifier(random_state=71 + f, n_jobs=1, warm_start=True)
    count = 0
    while count < 1500:
        forest.set_params(n_estimators=count + (1 if count < 4 else 4)).fit(x, y)
        elapsed = time.process_time() - start
        if elapsed > budget:
            break
        count = len(forest.estimators_)
        cpu = elapsed
    if not count:
        return {"task": k, "fold": f, "budget": budget, "trees": 0}
    # Keep the last prefix completed inside the budget, independent of any test scores.
    forest.estimators_ = forest.estimators_[:count]
    forest.n_estimators = count
    u = pd.read_csv(path / "test.csv").to_numpy(float)
    t = np.loadtxt(path / "truth.txt", dtype=int)
    return dict(
        task=k,
        fold=f,
        budget=budget,
        trees=count,
        cpu=cpu,
        **score(t, forest.predict_proba(u), False),
    )


if __name__ == "__main__":
    native = pd.read_csv(cache / "run6.csv")
    results = [
        compare(r.task, r.fold, r.cpu_s) for r in native.itertuples() if r.task in small
    ]
    pd.DataFrame(results).to_csv("budget.csv", index=False, float_format="%.8g")
