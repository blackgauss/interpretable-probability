"""Interleave old/new CLI runs and check each pair for exact prediction agreement."""

import csv
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

old, new = map(Path, sys.argv[1:])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["trial", "version", "fit_s", "apply_s", "client64_s"])
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    data = p / "data.csv"
    rows = [f"{i % 7},{i % 11},{int(i % 13 == 0)}\n" for i in range(100000)]
    data.write_text("x,z,y\n" + "".join(rows))
    query = p / "query.csv"
    query.write_text("x,z,y\n" + "".join(rows[:10000]))
    for trial in range(6):
        answers = []
        for folder in [old, new] if trial % 2 == 0 else [new, old]:
            exe = folder / "target/release/iprob-tabular"
            version = "base" if folder == old else "current"
            model = p / f"{trial}-{version}.json"
            start = time.perf_counter()
            subprocess.check_output([exe, "fit", data, "y", model, "--depth", "3"])
            trained = time.perf_counter()
            answers.append(
                subprocess.check_output([exe, "predict", model, query, "--exact"])
            )
            predicted = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """import iprob
rows=[{"x":i%7,"z":i%11,"y":int(i%13==0)} for i in range(3000)]
for seed in range(64):
    parts=iprob.split(rows,2100,seed=seed)
    iprob.classifier(depth=2).fit([rows[i] for i in parts["train"]],"y")
""",
                ],
                env={
                    **os.environ,
                    "PYTHONPATH": str(folder / "python"),
                    "IPROB_TABULAR": str(exe),
                },
                check=True,
            )
            out.writerow(
                [
                    trial,
                    version,
                    round(trained - start, 5),
                    round(predicted - trained, 5),
                    round(time.perf_counter() - predicted, 5),
                ]
            )
            sys.stdout.flush()
        assert answers[0] == answers[1]
