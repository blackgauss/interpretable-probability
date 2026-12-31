"""Three separate processes per stage and size, measured with GNU time."""

import csv
import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
binary = here.parents[2] / "target/release/examples/evaluation_scale"
rows = []
with TemporaryDirectory() as tmp:
    rss = Path(tmp) / "rss"
    for size in [500, 1000, 10000, 100000]:
        for mode in ["product", "cv", "cached"]:
            for trial in range(3):
                p = subprocess.run(
                    ["/usr/bin/time", "-f", "%M", "-o", rss, binary, str(size), mode],
                    text=True,
                    check=False,
                    capture_output=True,
                    env=dict(os.environ, IPROB_EVAL_TIMING="1"),
                )
                if p.returncode:
                    raise ValueError(p.stderr)
                row = {
                    "mode": mode,
                    "size": size,
                    "trial": trial,
                    "peak_kib": int(rss.read_text()),
                    **json.loads(p.stdout),
                }
                folds = re.findall(
                    r"evaluation_us fold=(\d+) refit=(\d+) gaussian=(\d+) kernel=(\d+)",
                    p.stderr,
                )
                if row.get("status") == "ok":
                    assert len(folds) == 5, p.stderr
                    for i, k in enumerate(["refit_s", "gaussian_s", "kernel_s"], 1):
                        row[k] = sum(int(a[i]) for a in folds) * 1e-6
                else:
                    assert not folds
                rows.append(row)
                print(row, flush=True)
with (here / "measurements.csv").open("w") as f:
    writer = csv.DictWriter(
        f, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
