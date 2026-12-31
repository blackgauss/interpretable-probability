"""Use IPROB_TABULAR and PYTHONPATH from the corresponding checkout."""

import csv
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import iprob

cli = os.environ["IPROB_TABULAR"]


def timed(*args):
    start = time.perf_counter()
    out = subprocess.check_output(
        ["/usr/bin/time", "-f", "%M", "-o", root / "rss", cli, *args]
    )
    return round(time.perf_counter() - start, 5), int((root / "rss").read_text()), out


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "mode",
            "trial",
            "n",
            "fit_s",
            "peak_kib",
            "bytes",
            "predict_s",
            "rows_s",
            "startup_s",
            "loop64_s",
        ]
    )
    for trial in range(3):
        startup = sum(timed("--help")[0] for _ in range(20)) / 20
        rows = [{"x": i % 7, "z": i % 11, "y": int(i % 13 == 0)} for i in range(3000)]
        start = time.perf_counter()
        for seed in range(64):
            parts = iprob.split(rows, 2100, seed=seed)
            iprob.classifier(depth=2).fit([rows[i] for i in parts["train"]], "y")
        loop = time.perf_counter() - start
        for mode, n in [("plain", 10000), ("plain", 100000), ("expanded", 10000)] + (
            [("compressed", 10000)] if "weighted" in sys.argv else []
        ):
            data = root / "rows.csv"
            model = root / f"{trial}-{mode}-{n}.json"
            compressed = mode == "compressed"
            with data.open("w") as f:
                f.write("x,z,y" + (",w" if compressed else "") + "\n")
                for i in range(n):
                    count = 1 + i % 9
                    row = f"{i % 7},{i % 11},{int(i % 13 == 0)}"
                    f.write(
                        (row + (f",{count}" if compressed else "") + "\n")
                        * (count if mode == "expanded" else 1)
                    )
            fit, rss, _ = timed(
                "fit",
                data,
                "y",
                model,
                "--depth",
                "3",
                *(["--weight", "w"] if compressed else []),
            )
            query = root / "query.csv"
            query.write_text(
                "x,z\n" + "".join(f"{i % 7},{i % 11}\n" for i in range(10000))
            )
            pred, _, answer = timed("predict", model, query, "--exact")
            if mode == "expanded":
                oracle = answer
            if compressed:
                assert answer == oracle
            w.writerow(
                [
                    mode,
                    trial,
                    n,
                    fit,
                    rss,
                    model.stat().st_size,
                    pred,
                    round(10000 / pred),
                    round(startup, 6),
                    round(loop, 4),
                ]
            )
            sys.stdout.flush()
