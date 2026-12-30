#!/usr/bin/env python3
"""Tables and decisions from a run of the symmetry experiment.

    python3 summarize.py DIR              # the directory of a run
    python3 summarize.py --freeze CASES   # put the output of `symmetry -- cases` into manifest.json
    python3 summarize.py --keep DIR NEW   # what this file reads of a run, as a small new directory

It checks that the files are the ones that were written, and names every case that is missing, is
there twice or has no result. Each interval is a 95% bootstrap over the seeds, of the mean
difference within a seed, with a fixed seed. It only reads what is in the directory. Whether the
records are right is for `symmetry -- verify DIR`, which does everything again.
"""

import functools
import gzip
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean as mean, median

HERE = Path(__file__).resolve().parent
SEEDS = 20
# `true_wiring` is told the tree. It is a reference and can never be selected.
MODELS = ["constant", "single", "count", "grouped", "table", "fixed", "proposed", "tree", "true_wiring"]


def interval(values, draws=10_000):
    """The middle 95% of the means of samples drawn from the values, with a fixed seed."""
    g = random.Random(0)
    means = sorted(mean(g.choices(values, k=len(values))) for _ in range(draws))
    return means[round(0.025 * (draws - 1))], means[round(0.975 * (draws - 1))]


def estimate(values, scale=1, digits=4):
    low, high = interval(values)
    return f"{scale * mean(values):.{digits}f} [{scale * low:.{digits}f}, {scale * high:.{digits}f}]"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def load(directory):
    """The manifest and the records by name, and all that is wrong with the files."""
    wrong = []
    plan = json.loads((directory / "manifest.json").read_text())
    whole = directory / "records.jsonl"
    kept = None if whole.exists() else gzip.decompress((directory / "records.jsonl.gz").read_bytes())
    records, lines = {}, (whole.read_text() if kept is None else kept.decode()).splitlines()
    for at, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except ValueError:
            wrong.append(f"line {at} of records.jsonl is not a record")
            continue
        if record["id"] in records:
            wrong.append(f"{record['id']} is there twice, and only the first one is used")
        elif record["id"] not in plan["cases"]:
            wrong.append(f"{record['id']} is not in the manifest")
        else:
            records[record["id"]] = record
    twice = [case for case, n in Counter(plan["cases"]).items() if n > 1]
    wrong += [f"{case} is twice in the manifest" for case in twice]
    end = directory / "summary.json"
    if not end.exists():
        wrong.append("there is no summary.json, so the run did not end")
    else:
        end = json.loads(end.read_text())
        found = {"records" if kept is None else "kept": whole.read_bytes() if kept is None else kept, "manifest": (directory / "manifest.json").read_bytes()}
        for name, data in found.items():
            if hashlib.sha256(data).hexdigest() != end.get(name):
                wrong.append(f"the {name} are not those that were written")
    return plan, records, wrong


def complete(records, names):
    """Which of these cases do not have a full result, with the reason."""
    bad = []
    for name in names:
        record = records.get(name)
        if record is None:
            bad.append(f"{name}: missing")
        elif record["status"] != "complete":
            bad.append(f"{name}: {record['status']}")
    return bad


def searches(records):
    """The cases bench/search/nROWS/sSEED, by the number of rows and then the seed."""
    out = defaultdict(dict)
    for name, record in records.items():
        if name.startswith("bench/search/") and record["status"] == "complete":
            out[record["settings"]["rows"]][record["settings"]["seed"]] = record
    return dict(sorted(out.items()))


def differences(cells, one, other):
    return [r["cost"]["seconds"][one] - r["cost"]["seconds"][other] for _, r in sorted(cells.items())]


def show_search(records):
    cells = searches(records)
    print("## Search on four bits\n")
    if not cells:
        print("No records.\n")
        return
    names = {"Each": "each program", "Tables": "each truth table", "Keys": "each pair of groups", "Children": "gates up to flips first"}
    rows = []
    for size, seeds in cells.items():
        for k, way in enumerate(next(iter(seeds.values()))["result"]["ways"]):
            seconds = [r["cost"]["seconds"][way["way"]] for r in seeds.values()]
            memory = records.get(f"bench/memory/{k}", {}).get("cost", {}).get("peak_rss_kib", "-")
            rows.append([size, names.get(way["way"], way["way"]), way["made"], way["fits"], way["fits_avoided"], f"{1000 * median(seconds):.2f}", memory])
    print("Median time from the counts to the written answer, over the seeds. Memory is that of a")
    print("process that only does this, once, with the larger number of rows.\n")
    table(["rows", "way", "programs made", "fits", "fits avoided", "ms", "peak KiB"], rows)
    print("Mean difference in time within a seed, in ms. Above zero, the last way is faster.\n")
    pairs = [(size, len(seeds), *(estimate(differences(seeds, one, "Children"), 1000, 3) for one in ("Each", "Tables", "Keys"))) for size, seeds in cells.items()]
    table(["rows", "seeds", "each program minus last", "each truth table minus last", "each pair of groups minus last"], pairs)


def show_solver(records):
    print("## Search for symmetries\n")
    rows = []
    for name, r in records.items():
        if not name.startswith("bench/solver/"):
            continue
        kind, n = name.split("/")[2:]
        if not r["result"]:
            rows.append([kind, n, r["status"], *["-"] * 7])
            continue
        s, plain = r["cost"]["seconds"], r["result"]["plain"]
        rows.append([kind, n, r["status"], r["result"]["orbits"], r["result"]["generators"], r["result"]["nodes"], f"{1000 * s['total']:.2f}",
                     plain["steps"], f"{1000 * s['plain']:.2f}" + ("" if plain["complete"] else " (stopped)"), r["cost"]["peak_rss_kib_without_plain"]])
    if not rows:
        print("No records.\n")
        return
    print("From the edges to the written generators. The plain search sharpens the colors only once, at")
    print("the start. Its steps are not the same as nodes. If it was stopped, its time is no result.\n")
    table(["graph", "points", "status", "orbits", "generators", "nodes", "ms", "steps, plain", "ms, plain", "peak KiB"], rows)


def show_models(records):
    """Programs on more inputs: what each way made or counted, and its time."""
    print("## Wider programs\n")
    kinds = {"whole": ("all programs of one wiring on 8 inputs", "fits"), "climb": ("one gate at a time, from 8 starts", "counts_of_all_rows")}
    for kind, (what, counted) in kinds.items():
        cells = defaultdict(list)
        for name, r in records.items():
            if name.startswith(f"models/{kind}/") and r["status"] == "complete":
                cells["/".join(name.split("/")[2:-1])].append(r)
        if not cells:
            print(f"No records for {what}.\n")
            continue
        print(f"{what[0].upper()}{what[1:]}. Medians over the seeds.\n")
        rows = []
        for cell, runs in cells.items():
            for k, way in enumerate(runs[0]["result"]["ways"]):
                seconds = [r["cost"]["seconds"][way["way"]] for r in runs]
                rows.append([cell, len(runs), way["way"], f"{median(r['result']['ways'][k][counted] for r in runs):.0f}", f"{1000 * median(seconds):.2f}"])
        table(["case", "seeds", "way", counted.replace("_", " "), "ms"], rows)


def show_partitions(records):
    """The 15 ways to group four inputs. The loss is the exact expected one, not that of a sample."""
    cells = defaultdict(list)
    for name, r in records.items():
        if name.startswith("models/partitions/") and r["status"] == "complete":
            cells[r["settings"]["task"], r["settings"]["train"]].append(r["result"]["expected_loss"])
    print("## One of 15 ways to group four inputs\n")
    if not cells:
        print("No records.\n")
        return
    print("Mean expected loss in bits. The chosen one has the lowest loss on validation rows.\n")
    rows = [[*key, len(c), *(f"{mean(x[k] for x in c):.4f}" for k in ("chosen", "finest", "best_in_truth")), estimate([x["finest"] - x["chosen"] for x in c])] for key, c in cells.items()]
    table(["task", "rows", "seeds", "chosen", "finest", "best in truth", "finest minus chosen"], rows)


def losses(record):
    """The test loss in bits of each model of a learner record, and which was selected."""
    models = (record.get("result") or {}).get("models")
    if not isinstance(models, dict):
        return None
    out = {}
    for name, model in models.items():
        test = model.get("test") if isinstance(model, dict) else None
        if isinstance(test, dict) and isinstance(test.get("bits"), (int, float)):
            out[name] = test["bits"]
    known = (record["result"].get("oracle") or {}).get("true_wiring")
    if known:
        out["true_wiring"] = known["test"]["bits"]
    return out or None


def learners(records):
    """Learner records with a result, by task, inputs and training rows, and then by seed."""
    cells, unread = defaultdict(dict), []
    for name, r in records.items():
        if not name.startswith("learners/") or r["status"] != "complete":
            continue
        s = r["settings"].get("rows")
        if not isinstance(s, dict):
            continue  # `learners/witness` has no samples
        if losses(r) is None or not all(key in s for key in ("task", "inputs", "train", "seed")):
            unread.append(name)
            continue
        cells[s["task"], s["inputs"], s["train"]][s["seed"]] = r
    return dict(sorted(cells.items())), unread


def loss(record, name):
    return losses(record).get(record["result"].get("selected") if name == "selected" else name)


def gaps(cell, one, other):
    """Loss of `one` minus loss of `other` for each seed that has both."""
    both = [(loss(r, one), loss(r, other)) for _, r in sorted(cell.items())]
    return [a - b for a, b in both if a is not None and b is not None]


def show_learners(records):
    print("## Models chosen from samples\n")
    cells, unread = learners(records)
    for name in unread:
        print(f"not read, as it has another form: {name}")
    if not cells:
        print("No records that can be read.\n")
        return
    for task in sorted({key[0] for key in cells}):
        print(f"### {task}\n")
        mine = {key: cell for key, cell in cells.items() if key[0] == task}
        names = [name for name in MODELS if any(name in losses(r) for cell in mine.values() for r in cell.values())]
        print("Median test loss in bits for each answer:\n")
        middle = lambda cell, name: (lambda v: f"{median(v):.4f}" if v else "-")([x for r in cell.values() if (x := loss(r, name)) is not None])
        table(["inputs", "training rows", "seeds", *names, "selected"], [[d, n, len(c), *(middle(c, m) for m in names), middle(c, "selected")] for (_, d, n), c in mine.items()])
        print("Loss of each model minus that of the selected one, mean within a seed, and in how many")
        print("seeds the selected one is better:\n")
        against = lambda c, m: (lambda v: f"{estimate(v)}, {sum(x > 0 for x in v)} of {len(v)}" if v else "-")(gaps(c, m, "selected"))
        table(["inputs", "training rows", *names], [[d, n, *(against(c, m) for m in names)] for (_, d, n), c in mine.items()])
        chosen = lambda c: ", ".join(f"{name} {k}" for name, k in Counter(r["result"].get("selected") for r in c.values()).most_common())
        found = lambda c: (lambda v: f"{sum(v)} of {len(v)}" if v else "-")([r["result"]["recovery"]["from_rows"]["whole"] for r in c.values() if "recovery" in r["result"]])
        table(["inputs", "training rows", "what was selected", "seeds where the whole tree was found"], [[d, n, chosen(c), found(c)] for (_, d, n), c in mine.items()])
        whole = lambda c, *path: median(functools.reduce(dict.get, path, r["cost"]) for r in c.values())
        table(["inputs", "training rows", "seconds for all of a case", "peak KiB of its process"], [[d, n, f"{whole(c, 'process_seconds'):.2f}", f"{whole(c, 'peak_rss_kib'):.0f}"] for (_, d, n), c in mine.items()])
        print("Median bytes, seconds to fit, and share of test rows whose key was not seen in training:\n")
        rows = []
        for (_, d, n), c in mine.items():
            for name in names[:-1] if "true_wiring" in names else names:
                models = [r["result"]["models"][name] for r in c.values()]
                unseen = [m["unseen_test_rows"] for m in models if "unseen_test_rows" in m]
                seconds = median(r["cost"]["seconds"]["fitting"][name] for r in c.values())
                rows.append([d, n, name, f"{median(m['bytes'] for m in models):.0f}", f"{seconds:.3f}", f"{median(unseen):.4f}" if unseen else "-"])
        table(["inputs", "training rows", "model", "bytes", "seconds", "not seen"], rows)


def show_headline(records):
    """One row for each task and size, with the comparisons that the report rests on."""
    cells, _ = learners(records)
    if not cells:
        return
    print("## All tasks in one table\n")
    print("Median test loss in bits. `true` is the gate learner with the true tree, which cannot be selected.")
    print("Found: seeds where the whole true tree was proposed from rows, and from exact profiles.\n")
    rows = []
    for (task, d, n), c in cells.items():
        middle = lambda name: (lambda v: f"{median(v):.4f}" if v else "-")([x for r in c.values() if (x := loss(r, name)) is not None])
        trees = [r["result"]["recovery"] for r in c.values() if "recovery" in r["result"]]
        found = f"{sum(x['from_rows']['whole'] for x in trees)}, {sum(x['from_exact_profiles']['whole'] for x in trees)}" if trees else "-"
        chosen = ", ".join(f"{name} {k}" for name, k in Counter(r["result"]["selected"] for r in c.values()).most_common())
        shown = ("constant", "count", "fixed", "proposed", "tree", "true_wiring", "selected")
        rows.append([task, d, n, *map(middle, shown), chosen, found, estimate(gaps(c, "fixed", "selected")), estimate(gaps(c, "tree", "selected"))])
    table(["task", "inputs", "rows", "constant", "count", "fixed", "proposed", "tree", "true", "selected", "chosen", "found", "fixed minus selected", "tree minus selected"], rows)


WAYS = ["profiles", "up to a factor", "layer by layer", "no symmetry"]


def show_later(plan, records):
    """What was added after the full run. It has its own seeds and decides nothing there."""
    done = {name: r for name, r in records.items() if r["status"] == "complete"}
    seconds, bits = defaultdict(list), defaultdict(list)
    for name, r in done.items():
        part = name.split("/")
        if part[1] == "search":
            seconds[r["settings"]["rows"]].append(r["cost"]["seconds"])
        elif part[1] == "trees":
            s = r["settings"]
            bits[s["task"], s["inputs"], s["train"]].append(r["result"])
    print("## What was expected\n")
    quick = {n: [x["gates up to flips first"] - x["all, in floats"] for x in c] for n, c in seconds.items()}
    gap = lambda task, one, other: [r["test_bits"][one] - r["test_bits"][other] for r in bits[task, 32, 65536]]
    same, wider, names = gap("shuffled", "no symmetry", "profiles"), {t: gap(t, "profiles", "no symmetry") for t in ("biased", "xor_first")}, gap("negated", "profiles", "up to a factor")
    whole = not complete(records, plan["cases"])
    say = lambda good: ("as expected" if good else "NOT as expected") if whole else "not all cases are complete"
    table(["what", "found", "result"], [
        ["quick_search", "; ".join(f"{n} rows: {estimate(v, 1000, 3)} ms" for n, v in quick.items()), say(all(interval(v)[0] > 0 for v in quick.values()))],
        ["no_symmetry_needed", f"{estimate(same)} bits", say(interval(same)[1] < 0.01)],
        ["no_symmetry_wider", "; ".join(f"{t}: {estimate(v)} bits" for t, v in wider.items()), say(all(interval(v)[0] > 0 for v in wider.values()))],
        ["names_of_values", f"{estimate(names)} bits", say(interval(names)[0] > 0)],
    ])
    for name, text in plan["criteria"].items():
        print(f"- `{name}`: {text}")
    print("\n## Search on four bits, with quick scores\n")
    ways = [way["way"] for way in next(r for name, r in done.items() if "/search/" in name)["result"]["ways"]]
    counted = {n: [r["result"]["ways"] for name, r in done.items() if "/search/" in name and r["settings"]["rows"] == n] for n in seconds}
    table(["rows", "way", "scores in floats", "exact scores, median", "ms, median"], [
        [n, way, counted[n][0][k]["scores_in_floats"], f"{median(w[k]['exact_scores'] for w in counted[n]):.0f}", f"{1000 * median(x[way] for x in c):.2f}"] for n, c in seconds.items() for k, way in enumerate(ways)])
    print("## A better plain search for symmetries\n")
    print("All three with the same clock. A search that was stopped has no result.\n")
    end = lambda r, name: f"{1000 * r['cost']['seconds'][name]:.2f}" + ("" if r["result"][name]["complete"] else " (stopped)")
    table(["graph", "points", "package, ms", "plain search of the run, ms", "better plain search, ms", "its steps"], [
        [*name.split("/")[2:], f"{1000 * r['cost']['seconds']['package']:.2f}", end(r, "plain"), end(r, "better"), r["result"]["better"]["steps"]] for name, r in done.items() if "/solver/" in name])
    print("## Other ways to propose a tree\n")
    print("Seeds of 20 where the whole true tree was found:\n")
    table(["task", "inputs", "rows", *WAYS], [[*key, *(sum(r["found"][way] for r in c) for way in WAYS)] for key, c in bits.items()])
    print("Median test loss in bits. `selected` is the model that the rule of the full run takes, with `profiles`.\n")
    others = ["true wiring", "fixed", "tree", "deeper tree"]
    table(["task", "inputs", "rows", *WAYS, *others, "selected"], [
        [*key, *(f"{median(r['test_bits'][name] for r in c):.4f}" for name in WAYS + others), f"{median(r['test_bits'][r['selected']] for r in c):.4f}"] for key, c in bits.items()])
    print("Mean difference in test loss within a seed:\n")
    table(["task", "inputs", "rows", *(f"profiles minus {way}" for way in WAYS[1:])], [
        [*key, *(estimate([r["test_bits"]["profiles"] - r["test_bits"][way] for r in c]) for way in WAYS[1:])] for key, c in bits.items()])


def planned(plan, *parts):
    return [case for case in plan["cases"] if all(part in case for part in parts)]


def decisions(plan, records, wrong):
    """One row for each criterion of the manifest. Without all of its records, none is passed."""
    rows, full = [], plan["stage"] == "full"

    def needs(names, wanted, extra=()):
        """Not passed if a case is not in the plan or has no full result."""
        bad = [f"{name}: not planned" for name in wanted if name not in plan["cases"]] + complete(records, names) + list(extra)
        return "all complete" if not bad else f"{len(bad)} not complete, first {bad[0]}", "pass" if not bad else "FAIL"

    solver = ["oracle/generators", "oracle/solver/named", "oracle/solver/many", "oracle/solver/stopped"]
    failed = [f"{r['id']}: {r['status']}" for r in records.values() if r["status"] in ("failed", "timed_out") and r["id"].split("/")[0] in ("oracle", "demo", "bench")]
    rows.append(["solver", *needs(solver, solver, failed)])
    quotients = ["oracle/quotients", "oracle/counts", "oracle/nested", "oracle/mutations"]
    rows.append(["quotients", *needs(quotients, quotients)])

    answers = ["oracle/four-bits", "demo/first", "demo/second", "demo/crossing"]
    found, verdict = needs(answers, answers)
    if verdict == "pass":
        r = records["oracle/four-bits"]["result"]
        sizes = [w for name in answers[1:] for w in records[name]["result"]["ways"][-1:]]
        good = r["keys"] == 260 and r["agree"] and all(w["made"] <= 512 and w["fits"] <= 260 for w in sizes)
        found, verdict = f"{r['keys']} keys, {r['made']} made, {r['fits']} fits, same answers", "pass" if good else "FAIL"
    rows.append(["search_answers", found, verdict])

    cells, names = searches(records), planned(plan, "bench/search/")
    bad = complete(records, names)
    if not names or bad or not cells:
        rows.append(["search_speed", bad[0] if bad else "no records", "FAIL" if bad else "no data"])
    else:
        lows = {size: interval(differences(seeds, "Keys", "Children"))[0] for size, seeds in cells.items()}
        text = "; ".join(f"{size} rows: {estimate(differences(seeds, 'Keys', 'Children'), 1000, 3)} ms" for size, seeds in cells.items())
        rows.append(["search_speed", text, "pass" if all(low > 0 for low in lows.values()) else "FAIL"])

    cells, _ = learners(records)
    cell = cells.get(("shuffled", 32, 65536), {})
    values = gaps(cell, "fixed", "selected")
    if not cell:
        rows.append(["selection", "no records for 32 shuffled inputs and 65536 rows", "FAIL" if full and planned(plan, "learners/") else "no data"])
    else:
        text = f"{estimate(values)} bits, {len(values)} of {SEEDS} seeds" if values else "no loss for the fixed wiring"
        beats = lambda name: (lambda v: f"{sum(x > 0 for x in v)} of {len(v)}")(gaps(cell, name, "selected"))
        text += f"; better than `fixed` in {beats('fixed')} seeds and than `tree` in {beats('tree')}"
        rows.append(["selection", text, "pass" if len(values) == SEEDS and interval(values)[0] > 0 else "FAIL"])
    noise = {key: gaps(cell, "selected", "constant") for key, cell in cells.items() if key[0] == "random"}
    if not noise:
        rows.append(["random_labels", "no records", "no data"])
    else:
        text = "; ".join(f"{d} inputs, {n} rows: {median(v):.4f}" if v else f"{d} inputs, {n} rows: -" for (_, d, n), v in noise.items())
        good = all(v and median(v) <= 0.01 and (not full or len(v) == SEEDS) for v in noise.values())
        rows.append(["random_labels", text, "pass" if good else "FAIL"])
    rows.append(["test_rows", *needs(["oracle/labels", "oracle/proposal"], ["oracle/labels", "oracle/proposal"])])
    lost = complete(records, plan["cases"])
    rows.append(["missing", f"{len(lost)} of {len(plan['cases'])} cases without a full result", "listed above" if lost else "none"])
    if wrong:
        rows.append(["files", wrong[0], "FAIL"])
    print("## Decisions\n")
    if not full:
        print("This is a pilot, so nothing is decided by it.\n")
    if plan["machine"].get("cases_fixed_before") != "true":
        print("The cases were not fixed before this run, so it is a trial.\n")
    table(["criterion", "found", "result"], rows)
    for name, text in plan["criteria"].items():
        print(f"- `{name}`: {text}")
    print()


def freeze(path):
    """The only thing here that writes. It refuses to change what is fixed already."""
    target = HERE / "manifest.json"
    plan = json.loads(target.read_text())
    cases = Path(path).read_text().split("\n")
    cases = [case for case in cases if case]
    if plan["frozen"]:
        sys.exit("manifest.json is fixed already")
    if not cases or len(set(cases)) != len(cases):
        sys.exit("there are no cases, or one is there twice")
    plan |= {"frozen": True, "cases": cases}
    target.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"{len(cases)} cases are fixed. Build again before the run, as the program holds this file.")


def shorter(value, digits=9):
    """The same with rounded numbers."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: shorter(x, digits) for key, x in value.items()}
    return [shorter(x, digits) for x in value] if isinstance(value, list) else value


def small(record):
    """What the tables need of a record. The rest comes back with `symmetry -- one CASE`."""
    r = {key: record[key] for key in ("id", "status", "refusal", "settings", "result", "cost") if key in record}
    result = r["result"] = dict(r["result"] or {})
    if isinstance(result.get("models"), dict):
        few = lambda m: {"bytes": m["bytes"], "test": {"bits": m["test"]["bits"]}} | ({"unseen_test_rows": m["unseen_test_rows"]} if "unseen_test_rows" in m else {})
        r["settings"] = {"rows": r["settings"]["rows"]}
        known = result["oracle"].get("true_wiring")
        r["result"] = {"models": {name: few(m) for name, m in result["models"].items()}, "selected": result["selected"], "oracle": {"true_wiring": few(known)} if known else {}}
        if "recovery" in result:
            r["result"]["recovery"] = {name: {"whole": x["whole"]} for name, x in result["recovery"].items()}
        r["cost"] = {key: r["cost"][key] for key in ("peak_rss_kib", "process_seconds")} | {"seconds": {"fitting": r["cost"]["seconds"]["fitting"]}}
    for name in ("groupings", "answer", "orders", "finer_and_next_coarser", "neither_is_finer"):
        result.pop(name, None)
    return shorter(r)


def keep(directory, new):
    """Write what [`small`] keeps. The hash of the whole records stays, to tell the run by."""
    plan, records, wrong = load(directory)
    if wrong or list(records) != plan["cases"]:
        sys.exit("only a whole run can be kept")
    text = "".join(json.dumps(small(r), separators=(",", ":")) + "\n" for r in records.values()).encode()
    new.mkdir(parents=True)
    (new / "manifest.json").write_bytes((directory / "manifest.json").read_bytes())
    (new / "records.jsonl.gz").write_bytes(gzip.compress(text, 9, mtime=0))
    end = json.loads((directory / "summary.json").read_text()) | {"kept": hashlib.sha256(text).hexdigest()}
    (new / "summary.json").write_text(json.dumps(end, indent=2) + "\n")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--keep":
        return keep(Path(sys.argv[2]), Path(sys.argv[3]))
    if len(sys.argv) == 3 and sys.argv[1] == "--freeze":
        return freeze(sys.argv[2])
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    plan, records, wrong = load(Path(sys.argv[1]))
    print(f"# {plan['stage']} run, {len(records)} of {len(plan['cases'])} cases have a record\n")
    for what in wrong:
        print(f"WRONG: {what}")
    if plan["not_built"]:
        print(f"without cases, as they are not built: {', '.join(plan['not_built'])}")
    for name in plan["cases"]:
        if name not in records:
            print(f"missing: {name}")
        elif records[name]["status"] != "complete":
            why = records[name].get("refusal") or {}
            print(f"{records[name]['status']}: {name}: {why.get('code')}: {why.get('detail')}")
    print()
    if plan["stage"] == "later":
        show_later(plan, records)
    else:
        decisions(plan, records, wrong)
        show_headline(records)
        show_search(records)
        show_solver(records)
        show_partitions(records)
        show_models(records)
        show_learners(records)
    # Bad files are an error. A criterion that is not met is a result.
    if wrong or any(name not in records for name in plan["cases"]):
        sys.exit("the files of this run are not whole")


main()
