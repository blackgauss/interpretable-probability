"""Nested, label-blind training samples on a frozen outer holdout."""

import shutil

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from run import cache, fit_native, score


def curve():
    rows = []
    for k in ["Bank", "Wine"]:
        for f in range(5):
            path = cache / f"{k}{f}"
            sub = cache / "curve"
            sub.mkdir(exist_ok=True)
            d = pd.read_csv(path / "train.csv", dtype=str).sample(
                frac=1, random_state=71 + f
            )
            t = np.loadtxt(path / "truth.txt", dtype=int)
            shutil.copyfile(path / "test.csv", sub / "test.csv")
            u = pd.read_csv(sub / "test.csv").to_numpy(float)
            for frac in [0.125, 0.25, 0.5, 1.0]:
                train = d.iloc[: round(frac * len(d))].copy()
                train.to_csv(sub / "train.csv", index=False)
                native = fit_native(sub, False, 71 + f, 6)[0]
                y = train.pop("target").to_numpy(int)
                forest = RandomForestClassifier(
                    n_estimators=40, random_state=71 + f, n_jobs=1
                )
                pred = forest.fit(train.to_numpy(float), y).predict_proba(u)
                for name, p in [("Native6", native), ("Forest40", pred)]:
                    rows.append(
                        dict(
                            task=k,
                            fold=f,
                            model=name,
                            frac=frac,
                            n=len(train),
                            **score(t, p, False),
                        )
                    )
            print(k, f, flush=True)
    pd.DataFrame(rows).to_csv("sample.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    curve()
