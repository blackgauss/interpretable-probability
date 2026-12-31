"""Entirely synthetic. Generate a cohort plus projected fit/validation/test tables."""

import csv
import random
import sys
from pathlib import Path


def records():
    rng = random.Random(331)
    for day in range(120):
        for j in range(12):
            person = 12 * day + j
            risk = int(rng.random() < 0.4)
            segment = int(rng.random() < 0.45)
            for delay in (0, 1, 9):
                t = day + delay
                if t >= 120:
                    continue
                app = "new" if t >= 96 and j == 0 else ("a" if segment else "b")
                # Risk persists. Segment effect reverses.
                p = 0.012 + 0.115 * risk + 0.04 * (segment if t < 72 else 1 - segment)
                y = int(rng.random() < p)
                yield {
                    "person": person,
                    "day": t,
                    "risk": risk,
                    "app": app,
                    "proxy": risk,
                    "noise": rng.randrange(8),
                    "count": rng.randrange(1, 6),
                    "y": y,
                }


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate(root):
    root.mkdir(exist_ok=True, parents=True)
    rows = list(records())
    write(root / "cohort.csv", rows)
    # Independent calendar oracle. Person IDs encode their first day.
    for name, lo, hi in [("train", 0, 72), ("validation", 72, 96), ("test", 96, 120)]:
        subset = [
            {k: v for k, v in row.items() if k not in ("person", "day")}
            for row in rows
            if lo <= row["person"] // 12 <= row["day"] < hi
        ]
        write(root / (name + ".csv"), subset)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
