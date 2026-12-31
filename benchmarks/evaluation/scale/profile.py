"""Interleave identical workloads on the original and optimized executables."""

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

with Path(__file__).with_name("profile.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["version", "trial", "cv_s", "refit_us", "gaussian_us", "kernel_us"])
    by = [[], []]
    assert len(sys.argv) == 3
    for run in range(7):
        for j in (run % 2, 1 - run % 2):
            p = subprocess.run(
                [sys.argv[1 + j], "1000", "cv"],
                text=True,
                capture_output=True,
                check=True,
                env=dict(os.environ, IPROB_EVAL_TIMING="1"),
            )
            times = re.findall(r"refit=(\d+) gaussian=(\d+) kernel=(\d+)", p.stderr)
            assert len(times) == 5
            row = [
                json.loads(p.stdout)["cv_s"],
                *[sum(map(int, a)) for a in zip(*times, strict=True)],
            ]
            by[j].append(row)
            w.writerow([["initial", "optimized"][j], run, *row])
    for rows in by:
        print([median(a) for a in zip(*rows, strict=True)])
