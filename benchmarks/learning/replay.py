"""Remeasure CLI reload and prediction and check scores against retained models."""

import json
import subprocess
import time

import numpy as np
import pandas as pd

from run import cache, score


def replay(n):
    path = cache / f"run{n}.csv"
    data = pd.read_csv(path)
    for i, row in data.iterrows():
        split = cache / f"{row['task']}{row['fold']}"
        reg = row["task"] == "Housing"
        cmd = [
            "../../target/release/iprob-tabular",
            "predict",
            split / f"model{n}.json",
            split / "test.csv",
        ]
        start = time.monotonic()
        output = subprocess.check_output(cmd)
        data.loc[i, "predict_s"] = time.monotonic() - start
        p = np.array(json.loads(output)["predictions"], float)
        t = np.loadtxt(split / "truth.txt", dtype=float if reg else int)
        for metric, value in score(t, p, reg).items():
            np.testing.assert_allclose(value, row[metric], rtol=1e-7, atol=1e-10)
    data.to_csv(path, index=False, float_format="%.8g")


if __name__ == "__main__":
    for n in [1, 6]:
        replay(n)
