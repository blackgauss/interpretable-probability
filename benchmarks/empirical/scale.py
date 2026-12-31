"""Measure a bounded finite classification workload. Run from workspace root."""

import csv
import json
import subprocess
import tempfile
from pathlib import Path
from time import monotonic

binary = "target/release/iprob-tabular"


def timed(*args):
    start = monotonic()
    with tempfile.NamedTemporaryFile() as stats:
        out = subprocess.check_output(
            ["/usr/bin/time", "-o", stats.name, "-f", "%M", binary, *args]
        )
        rss = int(stats.read())
    return json.loads(out), round(monotonic() - start, 4), rss


def run(root, n, width):
    source = root / "sample.csv"
    model = root / f"{n}-{width}.json"
    probes = root / "probes.csv"
    with source.open("w") as stream, probes.open("w") as test:
        writer, held = csv.writer(stream), csv.writer(test)
        fields = [f"x{i}" for i in range(width)]
        writer.writerow([*fields, "y"])
        held.writerow(fields)
        for i in range(n + 1000):
            # A balanced signal, plus seeded binary distractors. No global product.
            bits = bin((i * 1103515245 + 12345) & ((1 << 31) - 1))[2:].zfill(31)
            row = [i % 2, *(bits * (1 + width // 31))[: width - 1]]
            if i < n:
                writer.writerow([*row, i % 2])
            else:
                held.writerow(row)
    result, fit, rss = timed("fit", source, "y", model, "--depth", "2")
    p, predict, pred_rss = timed("predict", model, probes, "--exact")
    assert all(row[(n + i) % 2] == "1" for i, row in enumerate(p["predictions"]))
    print(
        n,
        width,
        result["model"]["leaves"],
        fit,
        rss,
        predict,
        pred_rss,
        model.stat().st_size,
        sep=",",
        flush=True,
    )


if __name__ == "__main__":
    print("rows,features,leaves,fit_s,fit_kib,apply_1000_s,apply_kib,model_bytes")
    with tempfile.TemporaryDirectory() as directory:
        for count in (1000, 10000, 100000, 1000000):
            run(Path(directory), count, 2)
        run(Path(directory), 1000, 128)
