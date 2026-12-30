#!/usr/bin/env python3
"""Tables and pass criteria from the records of learn_a_program.

    python3 summarize.py RECORDS EXECUTION [PAIRS]

RECORDS is the file from `run`, EXECUTION the output of `execution` and PAIRS the file from
`pairs`. Losses are in bits per test row. Each interval is a 95% bootstrap over the seeds, of the
mean difference within a seed. A run that failed or is missing counts as a seed that did not pass.
"""

import json
import random
import sys
from statistics import fmean as mean, median

TASKS = ["aligned", "noisy", "shuffled", "parity", "single", "random"]
WIDTHS = [4, 8, 16, 32]
SEEDS = range(20)
MODELS = ["constant", "single", "tree", "bottom_up", "replace", "selected", "teacher"]


def read(path):
    """One JSON value on each line, or one list of them."""
    text = open(path).read()
    return json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines()]


def interval(values, draws=10_000):
    """The middle 95% of the means of samples drawn from the values, with a fixed seed."""
    g = random.Random(0)
    means = sorted(mean(g.choices(values, k=len(values))) for _ in range(draws))
    return means[round(0.025 * (draws - 1))], means[round(0.975 * (draws - 1))]


def model(run, name):
    return run["models"][run["selected"] if name == "selected" else name]


def bits(run, name):
    return model(run, name)["test"]["bits"]


def differences(runs, one, other):
    """Loss of `one` minus loss of `other`, for each seed."""
    return [bits(r, one) - bits(r, other) for r in runs]


def available(run):
    """How far below the constant predictor the teacher gets."""
    return bits(run, "constant") - bits(run, "teacher")


def recovered(run):
    """The share of that which the selected learner gets."""
    return (bits(run, "constant") - bits(run, "selected")) / available(run)


def size_ratio(runs):
    return median(model(r, "tree")["bytes"] / model(r, "selected")["bytes"] for r in runs)


def spread(values, digits=4):
    return f"{median(values):.{digits}f} ({min(values):.{digits}f} to {max(values):.{digits}f})"


def estimate(values):
    low, high = interval(values)
    return f"{mean(values):.4f} [{low:.4f}, {high:.4f}]"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def criteria(cells, execution):
    """The criteria as they were fixed before the test rows were looked at."""
    rows = []
    found = {e["width"]: e for e in execution}
    within = [d in found and found[d]["gate_visits_per_row"] == d - 1 and found[d]["peak_scratch_entries_per_row"] <= 2 * d for d in (32, 128, 512, 1024)]
    rows.append(["execution: d - 1 visits, at most 2d entries", "32 to 1024", f"{sum(within)} of 4 widths", "pass" if all(within) else "FAIL"])
    for width in (16, 32):
        runs = cells["aligned", width]
        smallest = min(map(available, runs), default=0)
        good = sum(available(r) >= 0.1 and recovered(r) >= 0.8 for r in runs)
        verdict = "inconclusive" if runs and smallest < 0.1 else "pass" if good >= 16 else "FAIL"
        rows.append(["aligned: at least 80% recovered in 16 of 20 seeds", width, f"{good} of {len(SEEDS)}, smallest denominator {smallest:.3f}", verdict])
    for width in (16, 32):
        runs = cells["aligned", width]
        if not runs:
            rows.append(["aligned: practical advantage over the tree", width, "no runs", "FAIL"])
            continue
        low = interval(differences(runs, "tree", "selected"))[0]
        ratio = size_ratio(runs)
        gap = median(bits(r, "selected") for r in runs) - median(bits(r, "tree") for r in runs)
        better, smaller = low > 0, ratio >= 2 and gap <= 0.01
        what = f"loss: {'yes' if better else 'no'} (lower bound {low:.4f}); size: {'yes' if smaller else 'no'} ({ratio:.1f} times)"
        rows.append(["aligned: practical advantage over the tree", width, what, "pass" if better or smaller else "FAIL"])
    for width in WIDTHS:
        runs = cells["random", width]
        gain = differences(runs, "constant", "selected")
        verdict = "inconclusive" if not runs else "INVESTIGATE" if interval(gain)[0] > 0 else "pass"
        rows.append(["random labels: no reproducible gain", width, estimate(gain) if runs else "no runs", verdict])
    print("## Criteria\n")
    table(["criterion", "width", "found", "result"], rows)
    print("Execution also needs exact agreement on small cases. `check` tests that and fails if it is broken.\n")


def losses(cells, task):
    print(f"## {task}\n")
    runs = {width: cells[task, width] for width in WIDTHS if cells[task, width]}
    names = [m for m in MODELS if all(r["models"].get(m, True) for rs in runs.values() for r in rs)]
    print("Median test loss, with the range over seeds:\n")
    table(["width", *names], [[w, *(spread([bits(r, m) for r in rs]) for m in names)] for w, rs in runs.items()])
    print("Median share of test rows with the wrong answer:\n")
    table(["width", *names], [[w, *(f"{median(model(r, m)['test']['error'] for r in rs):.4f}" for m in names)] for w, rs in runs.items()])
    rows = []
    for w, rs in runs.items():
        gain, against = differences(rs, "constant", "selected"), differences(rs, "tree", "selected")
        row = [w, estimate(gain), estimate(against), spread(against), f"{size_ratio(rs):.1f}"]
        if "teacher" in names:
            row += [f"{sum(available(r) >= 0.1 and recovered(r) >= 0.8 for r in rs)} of {len(SEEDS)}", spread([recovered(r) for r in rs], 3), f"{min(map(available, rs)):.3f}"]
        rows.append(row)
    head = ["width", "constant minus selected, mean", "tree minus selected, mean", "tree minus selected, median", "tree bytes / selected bytes"]
    if "teacher" in names:
        head += ["seeds with 80% recovered", "share recovered, median", "smallest denominator"]
    table(head, rows)


def costs(cells):
    print("## Cost\n")
    print("Medians over all tasks and seeds. Fitting is once per run, in milliseconds. Prediction is")
    print("one row after the other, in nanoseconds per row.\n")
    names = [m for m in MODELS if m not in ("selected", "teacher")]
    fitting, predicting, size = [], [], []
    for width in WIDTHS:
        runs = [r for task in TASKS for r in cells[task, width]]
        if not runs:
            continue
        of = lambda name, field, scale, digits: f"{scale * median(r['models'][name][field] for r in runs):.{digits}f}"
        fitting.append([width, *(of(m, "fit_seconds", 1000, 3) for m in names)])
        predicting.append([width, *(of(m, "predict_nanoseconds_per_row", 1, 1) for m in names)])
        tried = [median(r["searches"][s]["evaluations"] for r in runs) for s in ("bottom_up", "replace")]
        size.append([width, *(of(m, "bytes", 1, 0) for m in names), *(f"{t:.0f}" for t in tried), max(r["peak_memory"]["after_fitting_kib"] or 0 for r in runs)])
    print("Fitting:\n")
    table(["width", *names], fitting)
    print("Prediction:\n")
    table(["width", *names], predicting)
    print("Bytes stored, gates tried, and the most memory of any run:\n")
    table(["width", *names, "tried by bottom_up", "tried by replace", "peak KiB"], size)


def pairs(records):
    print("## Two gates at a time, on parity\n")
    rows = []
    for width, most in sorted({(r["config"]["width"], r["evaluations"]) for r in records}):
        all_runs = [r for r in records if (r["config"]["width"], r["evaluations"]) == (width, most)]
        runs = [r for r in all_runs if "failed" not in r]
        if not runs:
            rows.append([width, most, *["-"] * 5, len(all_runs)])
            continue
        solved = {name: [r["models"][name]["test"]["bits"] < 0.01 for r in runs] for name in ("one", "two")}
        only = [sum(a and not b for a, b in zip(solved[x], solved[y])) for x, y in (("one", "two"), ("two", "one"))]
        seconds = [median(r["models"][name]["fit_seconds"] for r in runs) for name in ("one", "two")]
        rows.append([width, most, sum(solved["one"]), sum(solved["two"]), f"{only[0]} / {only[1]}",
                     f"{seconds[0]:.2f} / {seconds[1]:.2f}", estimate([r["models"]["one"]["test"]["bits"] - r["models"]["two"]["test"]["bits"] for r in runs]), len(all_runs) - len(runs)])
    table(["width", "evaluations", "solved by one", "solved by two", "only one / only two", "seconds, one / two", "one minus two, mean", "failed"], rows)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    records, execution = read(sys.argv[1]), read(sys.argv[2])
    place = lambda r: (r["config"]["task"], r["config"]["width"], r["config"]["seed"])
    wanted = {(t, w, s) for t in TASKS for w in WIDTHS for s in SEEDS}
    if len(set(map(place, records))) != len(records) or not set(map(place, records)) <= wanted:
        sys.exit("a run is there twice, or is not one of those that were planned")
    good = [r for r in records if "failed" not in r]
    cells = {(t, w): [r for r in good if place(r)[:2] == (t, w)] for t in TASKS for w in WIDTHS}
    print(f"{len(good)} of {len(wanted)} runs, {len(records) - len(good)} failed, {len(wanted) - len(records)} missing\n")
    for lost in sorted(wanted - set(map(place, good))):
        print("no result:", *lost)
    criteria(cells, execution)
    print("## How often the answer is yes\n")
    table(["width", *TASKS], [[w, *(f"{mean(r['prevalence']['exact'] for r in cells[t, w]):.4f}" if cells[t, w] else "-" for t in TASKS)] for w in WIDTHS])
    for task in TASKS:
        losses(cells, task)
    costs(cells)
    if len(sys.argv) == 4:
        pairs(read(sys.argv[3]))


main()
