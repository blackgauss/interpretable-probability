#!/usr/bin/env python3
"""Tables and the decision table from a run of compile_exactly.

    python3 summarize.py DIRECTORY
    python3 summarize.py --pack RUN AGAIN OUT

DIRECTORY is what `run` or `pilot` wrote. Nothing is taken from anywhere else. What a run had to
do and the criteria are in its `manifest.json`.

`--pack` makes the small directory `evidence`, which gives the same tables. RUN is the run that
decides. From AGAIN, a second run, it only takes the totals and what `follow` wrote. What came
after the decision table was fixed is in the last part of the page, and changes nothing before it.

Every number here is one of these. Measured: times and memory. Counted: operations, tables and
bits, in a run of their own. An estimate is always called one. A path that could not do a case has
no time, and nothing is called faster than it.

The exit code is 1 if a run is missing or there twice, if a path broke, was stopped or gave a
wrong answer, if a check did not accept a plan, or if a file has changed. A path that says that a
case is too large for it is not a fault, and is listed.
"""

import hashlib
import json
import lzma
import shutil
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

NETWORKS = ("network", "fitted")
PACKED = "records.json.xz"
FIELDS = ["id", "path", "status", "refusal", "compared_with", "checked", "counts", "kept", "kept_count", "all_count", "peak_kib", "start_kib", "load"]
# The proofs that are kept as examples: two questions about each of three models, and others.
SHOWN = [f"{name}.json" for name in (
    "coins_biased_w2_s0_first", "coins_biased_w2_s0_both", "coins_copied_w2_s0_both", "coins_apart_w2_s0_both",
    "hierarchy_plain_w4_s1_root", "hierarchy_plain_w4_s1_child", "network_mixed_w4_s1_left", "network_mixed_w4_s1_both",
    "network_stable_w4_s4_left", "repeat_plain_w64_s5_end", "repeat_noisy_w15_s4_end", "shared_plain_w2_s4_both", "fitted_switches_w4_s4_corner")]
PARTS = ["plan", "write", "verify", "first", "hundred"]


# ---------------------------------------------------------------- reading

def read(directory):
    here = directory / "manifest.json"
    manifest = json.loads((here if here.exists() else directory.parent / "manifest.json").read_text())
    machine = json.loads((directory / "machine.json").read_text())
    if (directory / PACKED).exists():
        return manifest, machine, unpack(json.loads(lzma.open(directory / PACKED).read()), manifest), 0
    records, torn = [], 0
    for line in (directory / "records.jsonl").read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            torn += 1
    return manifest, machine, records, torn


def changed(directory):
    """Files whose sum is not the one in hashes.txt. None if the run did not get to the end."""
    sums = directory / "hashes.txt"
    if not sums.exists():
        return None
    out = []
    for line in sums.read_text().splitlines():
        want, name = line.split(maxsplit=1)
        path = directory / name.lstrip("*")
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
            out.append(name)
    return out


def pack(records):
    """One list for each field, which is much shorter when it is packed. Left out are the answers,
    whose sums are in the proofs of the run, and what follows from the name of a case."""
    out = {name: [r[name] for r in records] for name in FIELDS}
    out["model_entries"] = [r["estimate"]["model_entries"] if r["path"] == "plan" and r["estimate"] else None for r in records]
    return out | {f"times {part}": [r["times"] and r["times"][part] for r in records] for part in PARTS}


def unpack(columns, manifest):
    out = []
    for k in range(len(columns["id"])):
        record = {name: columns[name][k] for name in FIELDS}
        family, variant, width, seed, ask = record["id"].split("/")
        times = {part: columns[f"times {part}"][k] for part in PARTS}
        out.append(record | {
            "family": family, "variant": variant, "width": int(width[1:]), "seed": int(seed[1:]), "ask": ask,
            "general": record["path"].startswith("plan") or record["path"] in manifest["criteria"]["general_baselines"],
            "estimate": {"model_entries": columns["model_entries"][k]},
            "times": None if times["plan"] is None else times,
        })
    return out


def outcome(record):
    """In one word, how a path did. What it cannot do is kept apart from what went wrong."""
    if record["status"] != "refused":
        return {"ok": "ok", "timed_out": "stopped", "failed": "FAILED", "wrong": "WRONG", "skipped": "skipped"}[record["status"]]
    code = record["refusal"]["code"]
    return {"too_large": "too large", "too_long": "too long", "unsupported": "unsupported"}.get(code, "REFUSED")


OUTCOMES = ["ok", "too large", "too long", "unsupported", "skipped", "stopped", "REFUSED", "FAILED", "WRONG"]
FAULTS = ["stopped", "REFUSED", "FAILED", "WRONG"]


# ---------------------------------------------------------------- writing

def table(head, rows):
    if not rows:
        print("Nothing here.\n")
        return
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    print()


def clock(nanoseconds):
    for unit, size in (("s", 1e9), ("ms", 1e6), ("us", 1e3)):
        if nanoseconds >= size:
            value = nanoseconds / size
            return f"{value:.0f} {unit}" if value >= 99.95 else f"{value:.3g} {unit}"
    return f"{nanoseconds:.0f} ns"


def spread(values, show=str):
    """The median, and the range if there is one."""
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    low, high = min(values), max(values)
    middle = median(values)
    middle = int(middle) if middle == int(middle) else middle
    return show(middle) if low == high else f"{show(middle)} ({show(low)} to {show(high)})"


def counted(records, field):
    return spread([r["counts"][field] if r.get("counts") else None for r in records])


# ---------------------------------------------------------------- what a path takes

def totals(record, uses, checking=True):
    """What it takes to get ready and be used once or 100 times: one number for each sample.
    None if it was not measured. A plan is also written down and checked."""
    times = record.get("times")
    if record["status"] != "ok" or not times:
        return None
    parts = [times["plan"], times["first" if uses == 1 else "hundred"]]
    if checking and record["path"].startswith("plan"):
        parts += [times["write"], times["verify"]]
    if not all(parts):
        return None
    return [sum(sample) for sample in zip(*parts)]


def middle(record, uses, checking=True):
    all_samples = totals(record, uses, checking) if record else None
    return median(all_samples) if all_samples else None


def versus(paths, baselines, uses):
    """Compare a plan with the fastest general baseline: `yes`, `no`, or why it cannot be said.

    A baseline that was stopped or broke might have been faster, so there is no `yes` then.

    If 100 uses of a baseline would have taken too long, 100 times its fastest single use is a
    guess at them. It can only stand in the way of a `yes`, and never make one."""
    plan = middle(paths.get("plan"), uses)
    able = [paths[b] for b in baselines if b in paths and paths[b]["status"] == "ok"]
    known = [(middle(b, uses), b["path"]) for b in able if middle(b, uses) is not None]
    guessed = [(median(b["times"]["plan"]) + 100 * min(b["times"]["first"]), b["path"]) for b in able if middle(b, uses) is None and b.get("times")]
    best = min(known, default=(None, None))
    if plan is None:
        return "not measured", plan, best
    if not able:
        return "no baseline", plan, best
    if not known:
        return "not measured", plan, best
    if plan >= best[0]:
        return "no", plan, best
    ended = [b for b in baselines if b in paths and outcome(paths[b]) in FAULTS]
    if ended or guessed and min(guessed)[0] <= plan:
        return "not shown", plan, best
    return "yes", plan, best


# ---------------------------------------------------------------- the parts of the report

def complete(manifest, records, torn):
    wanted = Counter((case, path) for case, paths in manifest["runs"].items() for path in paths)
    there = Counter((r["id"], r["path"]) for r in records)
    missing = sorted(wanted - there)
    twice = sorted(k for k, n in there.items() if n > 1)
    strange = sorted(set(there) - set(wanted))
    print("## Is everything there?\n")
    print(f"{len(records)} records for {sum(wanted.values())} planned runs of {len(manifest['runs'])} cases: "
          f"{len(missing)} missing, {len(twice)} there more than once, {len(strange)} not planned, {torn} cut off.\n")
    for what, keys in (("missing", missing), ("more than once", twice), ("not planned", strange)):
        for case, path in keys[:20]:
            print(f"- {what}: `{case}`, {path}")
        if len(keys) > 20:
            print(f"- {what}: and {len(keys) - 20} more")
    if missing or twice or strange:
        print()
    return not (missing or twice or strange or torn)


def outcomes(records):
    print("## What each path could do\n")
    print("`too large` and `too long`: the path said no before it started. `unsupported`: it does not")
    print("know how. `stopped`: not done at the time limit. The words in capitals are faults.\n")
    groups = defaultdict(Counter)
    for r in records:
        path = "plan without a rule" if r["path"].startswith("plan without") else r["path"]
        groups[r["family"], path][outcome(r)] += 1
    used = [o for o in OUTCOMES if any(c[o] for c in groups.values())]
    table(["family", "path", *used], [[f, p, *(c[o] or "" for o in used)] for (f, p), c in groups.items()])
    lost = defaultdict(set)
    for r in records:
        if outcome(r) not in ("ok", *FAULTS):
            lost[r["family"], r["variant"], r["path"], outcome(r)].add(r["width"])
    if lost:
        print("Where a path said no:\n")
        table(["family", "variant", "path", "why", "widths"], [[*k, ", ".join(map(str, sorted(v)))] for k, v in lost.items()])
    faults = [r for r in records if outcome(r) in FAULTS]
    for r in faults:
        print(f"- {outcome(r)}: `{r['id']}`, {r['path']}: {r['refusal']['why'] if r['refusal'] else ''}")
    unaccepted = [r for r in records if r["status"] == "ok" and r["path"].startswith("plan") and r["checked"] != "accepted"]
    for r in unaccepted:
        print(f"- the check did not accept `{r['id']}`, {r['path']}: {r['checked']}")
    if faults or unaccepted:
        print()
    return faults, unaccepted


def by_case(records):
    out = defaultdict(dict)
    for r in records:
        out[r["family"], r["variant"], r["width"], r["seed"], r["ask"]][r["path"]] = r
    return out


def grouped(cases):
    """The cases that only differ in the seed."""
    out = defaultdict(dict)
    for (family, variant, width, seed, ask), paths in cases.items():
        out[family, variant, width, ask][seed] = paths
    return out


def plan_of(paths):
    plan = paths.get("plan")
    return plan if plan and plan["status"] == "ok" else None


def automatic(cases):
    """Whether the question alone changes what is kept, and what each rule is good for."""
    print("## What a question keeps\n")
    print("The same model with different questions. Nodes of a finite model, or units of a network,")
    print("over all seeds. `differ` says in how many models each question keeps something else.\n")
    models = defaultdict(dict)
    for (family, variant, width, seed, ask), paths in cases.items():
        if plan_of(paths):
            models[family, variant, width, seed][ask] = plan_of(paths)
    rows, good = defaultdict(list), defaultdict(list)
    for (family, variant, width, seed), asks in models.items():
        if family not in ("product", "hierarchy", "network") or len(asks) < 2:
            continue
        differ = len({p["kept"] for p in asks.values()}) == len(asks)
        rows[family, variant, width].append((differ, asks))
        good[family].append(differ)
    show = []
    for (family, variant, width), all_seeds in rows.items():
        asks = list(all_seeds[0][1])
        kept = "; ".join(f"{a}: {spread([s[1][a]['kept_count'] for s in all_seeds if a in s[1]])}" for a in asks)
        show.append([family, variant, width, spread([s[1][asks[0]]["all_count"] for s in all_seeds]), kept, f"{sum(s[0] for s in all_seeds)} of {len(all_seeds)}"])
    table(["family", "variant", "width", "in all", "kept", "differ"], show)

    print("## What each rule saves\n")
    print("Multiplications that were counted, with all rules and with one switched off. For a network,")
    print("over all points. The ratio is for each seed, and below 1 the rule makes more work.\n")
    without = defaultdict(list)
    for (family, variant, width, seed, ask), paths in cases.items():
        plan = plan_of(paths)
        for name, other in paths.items():
            if name.startswith("plan without") and plan and other["status"] == "ok":
                without[family, variant, width, ask, name.removeprefix("plan without ")].append((plan, other))
    show, restored = [], defaultdict(list)
    for (family, variant, width, ask, rule), pairs in without.items():
        many, few = ([p[k]["counts"]["multiplications"] for p in pairs] for k in (1, 0))
        ratio = [m / f if f else None for m, f in zip(many, few)]
        more = [b["kept_count"] > a["kept_count"] for a, b in pairs]
        relevant = "slice_outputs" if family == "network" else "drop_unused"
        if rule == relevant and family in ("product", "hierarchy", "network") and ask not in ("both", "all", "root"):
            restored[family] += more
        show.append([family, variant, width, ask, rule, spread(few), spread(many), spread(ratio, lambda x: f"{x:.2f}"), f"{sum(more)} of {len(more)}"])
    table(["family", "variant", "width", "question", "rule off", "with it", "without it", "ratio", "keeps more without"], show)
    return good, restored


def scale(groups, criteria):
    print("## Finite models\n")
    print("Counted. A gate is a table of the model that was read.\n")
    rows, product, root = [], [], []
    for (family, variant, width, ask), seeds in groups.items():
        plans = [p for p in map(plan_of, seeds.values()) if p]
        if family in (*NETWORKS, "coins", "repeat") or not plans:
            continue
        rows.append([family, variant, width, ask, counted(plans, "nodes"), counted(plans, "largest_table"), counted(plans, "peak_entries"),
                     counted(plans, "additions"), counted(plans, "multiplications"), counted(plans, "denominator_bits"), spread([int(p["estimate"]["model_entries"]) for p in plans])])
        if width != 1024 or variant != "plain":
            continue
        if family == "product":
            leaves = {"first": 1, "ends": 2}[ask]
            product += [p["kept_count"] == leaves and p["counts"]["nodes"] == leaves and p["counts"]["largest_table"] <= 2 ** leaves for p in plans]
        if family == "hierarchy" and ask == "root":
            most = criteria["root_multiplications_per_gate"]
            root += [p["counts"]["largest_table"] <= criteria["root_largest_table"] and p["counts"]["nodes"] == 2 * width - 1
                     and p["counts"]["multiplications"] <= most * width for p in plans]
    table(["family", "variant", "width", "question", "gates", "largest table", "most numbers at once", "additions", "multiplications", "longest bottom, bits", "numbers in the model"], rows)
    return product, root


def repeats(groups, criteria):
    print("## Repeated steps\n")
    print("Counted. `vector` is the way by hand that carries the chances along, and `closed` the formula.\n")
    rows, few = [], []
    for (family, variant, width, ask), seeds in groups.items():
        plans = [p for p in map(plan_of, seeds.values()) if p]
        if family != "repeat" or not plans:
            continue
        hand, closed, one = ([s[name] for s in seeds.values() if s.get(name, {}).get("status") == "ok"] for name in ("by hand", "closed form", "plan without square"))
        rows.append([variant, width, counted(plans, "compositions"), counted(one, "compositions"), counted(plans, "multiplications"), counted(one, "multiplications"),
                     counted(hand, "multiplications"), counted(closed, "multiplications"), counted(plans, "denominator_bits"), counted(hand, "denominator_bits")])
        if width == 1024 and variant == "plain":
            few += [p["counts"]["compositions"] <= criteria["compositions_at_1024_steps"] for p in plans]
    table(["variant", "steps", "compositions", "without squaring", "multiplications", "without squaring", "vector", "closed", "longest bottom, bits", "vector, bits"], rows)
    return few


def networks(groups, criteria, confirm):
    print("## Networks\n")
    print("Multiplications that were counted, over all points of a case. `as given` leaves out weights and")
    print("inputs that are 0, as the library does. `sliced` also leaves out what the question does not reach, and")
    print("knows nothing about the box. The share is the plan over the smaller of these two, for each seed.\n")
    rows, half = [], {}
    limit = Fraction(criteria["network_multiplications_at_most"])
    for (family, variant, width, ask), seeds in groups.items():
        if family not in NETWORKS:
            continue
        against = criteria["network_against"]
        pairs = {s: (plan_of(p), *(p[name] for name in against), p.get("by hand")) for s, p in seeds.items()
                 if plan_of(p) and all(p.get(name, {}).get("status") == "ok" for name in against)}
        if not pairs:
            continue
        share = {s: Fraction(a["counts"]["multiplications"], min(b["counts"]["multiplications"], c["counts"]["multiplications"])) for s, (a, b, c, _) in pairs.items()}
        plans = [p[0] for p in pairs.values()]
        rows.append([family, variant, width, ask, counted(plans, "multiplications"), counted([p[1] for p in pairs.values()], "multiplications"),
                     counted([p[2] for p in pairs.values()], "multiplications"), counted([p[3] for p in pairs.values() if p[3]], "multiplications"), spread([float(x) for x in share.values()], lambda x: f"{x:.2f}"),
                     spread([p["kept_count"] for p in plans]), plans[0]["all_count"], counted(plans, "denominator_bits")])
        if f"{family}/{variant}/w{width}" == criteria["network_case"]:
            half[ask] = [share.get(s) is not None and share[s] <= limit for s in confirm]
    table(["family", "variant", "width", "question", "plan", "as given", "sliced", "by hand", "share", "units kept", "of", "longest bottom, bits"], rows)
    return half


def speed(groups, manifest):
    """The times, and for each case whether the plan is faster on both seeds that were kept back."""
    confirm, baselines = manifest["seeds"]["confirm"], manifest["criteria"]["general_baselines"]
    names = lambda best: sorted({b[1] for b in best if b[1]})
    print("## Times\n")
    print("Measured: medians over the seeds of the median over the samples of a seed, with the range over the")
    print("seeds. Planning, writing and checking are for the plan and are done once. For a network, one use is one point,")
    print("and the check goes through all points of the case.\n")
    rows = []
    for (family, variant, width, ask), seeds in groups.items():
        plans = [p for p in map(plan_of, seeds.values()) if p and p.get("times")]
        if family == "coins" or not plans:
            continue
        part = lambda name: spread([median(p["times"][name]) if p["times"][name] else None for p in plans], clock)
        rows.append([family, variant, width, ask, part("plan"), part("write"), part("verify"), part("first"), part("hundred")])
    table(["family", "variant", "width", "question", "plan", "write", "check", "one use", "100 uses"], rows)

    print("How far the seven samples of a single median are apart, highest over lowest, over all records:\n")
    noise = defaultdict(list)
    for seeds in groups.values():
        for paths in seeds.values():
            for r in paths.values():
                for name, samples in (r.get("times") or {}).items():
                    if samples and min(samples) > 0 and sum(samples) > 7_000:
                        noise[name].append(max(samples) / min(samples))
    table(["part", "median", "highest"], [[name, f"{median(v):.2f}", f"{max(v):.1f}"] for name, v in noise.items()])

    rows, verdicts = [], defaultdict(list)
    for uses in (1, 100):
        for (family, variant, width, ask), seeds in groups.items():
            if family == "coins":
                continue
            found = {s: versus(paths, baselines, uses) for s, paths in seeds.items()}
            ways = [f[0] for s, f in sorted(found.items()) if s in confirm]
            both = "yes" if len(ways) == len(confirm) and set(ways) == {"yes"} else "no result yet" if not ways else ", ".join(ways)
            verdicts[family, variant].append((width, ask, uses, both == "yes", bool(ways)))
            hands = [min((middle(p, uses) for name, p in paths.items() if not p["general"] and middle(p, uses) is not None), default=None) for paths in seeds.values()]
            alone = [middle(paths.get("plan"), uses, checking=False) for paths in seeds.values()]
            rows.append([family, variant, width, ask, uses, spread([f[1] for f in found.values()], clock), spread(alone, clock),
                         spread([f[2][0] for f in found.values()], clock), ", ".join(names([f[2] for f in found.values()])) or "-", spread(hands, clock), both])
    print("### Against the fastest general way\n")
    print("Totals for one use and for 100 uses, over all seeds: with getting ready and, for the plan, with writing and")
    print("checking it. `unchecked` is the plan without those two. The fastest general way is chosen for each seed. The")
    print("last column is for the seeds that were kept back only, and is what the decision goes by. `not shown`: a")
    print("general way that was stopped, or was too slow to be used 700 times, might still be faster. A diagram looks for its order again")
    print("in each use, as the library has no way to keep it. A `yes` compares whole programs. Whether a rule is the reason")
    print("can be seen from the counts: where nothing was saved, only the code that runs the plan is faster.\n")
    table(["family", "variant", "width", "question", "uses", "plan", "unchecked", "fastest general", "which", "fastest by hand", "faster on both"], rows)
    return verdicts


def baselines(groups, manifest):
    hands = ["by hand", "every leaf", "whole numbers", "closed form"]
    for title, names in (("Each general way", manifest["criteria"]["general_baselines"]), ("Each way by hand", hands)):
        print(f"### {title} on its own\n")
        print("Totals for one use, over all seeds. Empty if it could not do the case.\n")
        rows = []
        for (family, variant, width, ask), seeds in groups.items():
            cells = [spread([middle(p.get(n), 1) for p in seeds.values()], clock) for n in names]
            if family != "coins" and set(cells) != {"-"}:
                rows.append([family, variant, width, ask, *("" if c == "-" else c for c in cells)])
        table(["family", "variant", "width", "question", *names], rows)


def memory(groups, manifest):
    print("## Memory\n")
    print("Measured: the most resident memory of a new process after one run, in KiB. The start is with the")
    print("program and the model already there. The highest over the seeds.\n")
    rows = []
    paths = ["plan", *manifest["criteria"]["general_baselines"], "by hand"]
    for (family, variant, width, ask), seeds in groups.items():
        if family == "coins":
            continue
        top = lambda name, field: max((p[name][field] or 0 for p in seeds.values() if name in p and p[name].get(field)), default="")
        rows.append([family, variant, width, ask, top("plan", "start_kib"), *(top(p, "peak_kib") for p in paths)])
    table(["family", "variant", "width", "question", "start", *paths], rows)


def shares(good):
    return f"{sum(good)} of {len(good)}"


def verdict(good, enough=True):
    return "no result" if not good or not enough else "pass" if all(good) else "FAIL"


def decisions(manifest, records, whole, faults, unaccepted, good, restored, product, root, few, half, verdicts):
    confirm = manifest["seeds"]["confirm"]
    seen = {r["seed"] for r in records}
    ready = set(confirm) <= seen
    print("## Decision table\n")
    if not ready:
        print("The seeds that were kept back are not in this run, so nothing here is final.\n")
    compared = [r for r in records if r["compared_with"]]
    plans = [r for r in records if r["path"].startswith("plan") and r["status"] == "ok"]
    alone = [r for r in plans if not r["compared_with"]]
    unable = [r for r in records if r["path"].startswith("plan") and outcome(r) in ("unsupported", "too large", "too long")]
    wrong = [r for r in faults if r["status"] == "wrong"]
    correct = "FAIL" if wrong or [r for r in unaccepted if r["checked"].startswith("rejected")] else "no result" if not plans else "incomplete" if faults or unaccepted or unable or alone or not whole else "pass"
    rows = [["Is it correct?", "all comparisons agree, all plans are accepted",
             f"{len(compared) - len(wrong)} of {len(compared)} comparisons agree; {len(plans) - len(unaccepted)} of {len(plans)} plans accepted; {len(alone)} plans with nothing to compare with; "
             f"{len(unable)} plans refused; {len(faults) - len(wrong)} other faults. Wrong proofs are tested by `check`, and are not in these records", correct]]
    for family in ("product", "hierarchy", "network"):
        rows.append([f"Is it automatic? {family}", "each question keeps something else, and without the rule more is kept",
                     f"{shares(good[family])} models; {shares(restored[family])} runs without the rule", verdict(good[family] + restored[family], good[family] and restored[family])])
    rows.append(["Does finite execution scale? product, 1,024", "only the leaves that are asked for", f"{shares(product)} runs", verdict(product)])
    rows.append(["Does finite execution scale? root, 1,024", "at most 8 entries, 2,047 gates, work in proportion", f"{shares(root)} runs", verdict(root)])
    rows.append(["Does repetition help? 1,024 steps", f"at most {manifest['criteria']['compositions_at_1024_steps']} compositions", f"{shares(few)} runs", verdict(few)])
    for ask, passed in half.items():
        rows.append([f"Does network simplification help? {ask}", "at most half of the multiplications of either baseline, on each seed that was kept back", f"{shares(passed)} seeds", verdict(passed, ready)])
    if not half:
        rows.append(["Does network simplification help?", "at most half of the multiplications, on each seed that was kept back", "not run", "no result"])
    for (family, variant), found in verdicts.items():
        wins = [f"w{width} {ask} at {uses}" for width, ask, uses, yes, _ in found if yes]
        sizes = {(width, ask) for width, ask, *_ in found}
        won = {(width, ask) for width, ask, _, yes, _ in found if yes}
        ends = "no result" if not all(f[4] for f in found) else "yes" if won == sizes else "in part" if won else "no"
        rows.append([f"Is it worth using? {family}, {variant}", "faster in total than every general way, at 1 or 100 uses, on both seeds", f"{len(won)} of {len(sizes)} questions: {', '.join(wins) or 'none'}", ends])
    table(["question", "condition", "found", "result"], rows)


# ---------------------------------------------------------------- after the decision table was fixed

def second(records, again_records):
    """What of a second run is kept: the totals, and whether all that is not a time is the same."""
    first = {(r["id"], r["path"]): r for r in records}
    fixed = ["status", "refusal", "answer_sum", "checked", "counts", "kept", "estimate"]
    rows = []
    for r in again_records:
        old = first.get((r["id"], r["path"]))
        rows.append([r["id"], r["path"], r["status"], bool(old) and all(old[f] == r[f] for f in fixed), middle(r, 1), middle(r, 100)])
    return rows


def wins(cases, total, baselines, seeds):
    """The questions, with the uses, for which the plan has the lower total on all these seeds."""
    seen = defaultdict(list)
    for (family, variant, width, seed, ask), paths in cases.items():
        if family == "coins" or seed not in seeds:
            continue
        for uses in (1, 100):
            plan = total(paths, "plan", uses)
            others = [x for x in (total(paths, b, uses) for b in baselines) if x is not None]
            seen[family, variant, width, ask, uses].append(plan is not None and bool(others) and plan < min(others))
    return {k for k, v in seen.items() if len(v) == len(seeds) and all(v)}


def spread_ratio(values):
    return spread(values, lambda x: f"{x:.2f}" if x < 10 else f"{x:.0f}")


def afterwards(directory, manifest, cases, groups):
    """A second run and stronger ways, if they are there. None of this is part of the decision."""
    lines = None
    for name, opened in (("follow.jsonl", open), ("follow.jsonl.xz", lambda p: lzma.open(p, "rt"))):
        if (directory / name).exists():
            lines = [json.loads(line) for line in opened(directory / name)]
    again = json.loads(lzma.open(directory / "again.json.xz").read()) if (directory / "again.json.xz").exists() else None
    if lines is None and again is None:
        return
    confirm, general = manifest["seeds"]["confirm"], manifest["criteria"]["general_baselines"]
    print("## After the decision table was fixed\n")
    print("Nothing here was planned before the seeds that were kept back were used, and nothing here changes")
    print("the table above. It asks how far the results in it can be trusted.\n")
    # as in the decision table, with its rule for what was too slow to measure
    frozen = set()
    for (family, variant, width, ask), seeds in groups.items():
        for uses in (1, 100):
            if family != "coins" and all(s in seeds and versus(seeds[s], general, uses)[0] == "yes" for s in confirm):
                frozen.add((family, variant, width, ask, uses))
    kinds = list(dict.fromkeys((f, v) for f, v, *_ in groups if f != "coins"))
    held, left = None, None
    if again is not None:
        held = the_second_run(again, frozen, confirm, general)
    if lines is not None:
        left = stronger_ways(lines, frozen, confirm, groups)
    print("### What is left of `Is it worth using?`\n")
    print("Questions, with 1 and 100 uses counted apart. `in the run`: a `yes` in the run. `again`: and the plan was")
    print("faster in the second run too. `stronger`: and it was faster than each of the stronger ways as well.\n")
    rows = []
    for kind in kinds:
        of = lambda some: "" if some is None else sum(k[:2] == kind for k in some)
        rows.append([*kind, 2 * len([g for g in groups if g[:2] == kind]), of(frozen), of(held), of(left if held is None or left is None else left & held)])
    table(["family", "variant", "in all", "in the run", "again", "stronger"], rows)


def the_second_run(again, frozen, confirm, general):
    by = {(r[0], r[1]): r for r in again}
    print("### A second run\n")
    print(f"{len(again)} records; {sum(r[3] for r in again)} have the same status, answer, counts, estimate and kept parts as in the run.\n")
    cases = defaultdict(dict)
    for r in again:
        family, variant, width, seed, ask = r[0].split("/")
        cases[family, variant, int(width[1:]), int(seed[1:]), ask][r[1]] = r
    total = lambda paths, name, uses: paths[name][4 if uses == 1 else 5] if name in paths else None
    now = wins(cases, total, general, confirm)
    for title, some in (("In the run only", frozen - now), ("In the second run only", now - frozen)):
        print(f"{title}: {', '.join('/'.join(map(str, k[:2])) + f'/w{k[2]} {k[3]} at {k[4]}' for k in sorted(some)) or 'none'}.\n")
    return frozen & now


def stronger_ways(lines, frozen, confirm, groups):
    asked = {}
    for line in lines:
        if "id" in line:
            family, variant, width, seed, ask = line["id"].split("/")
            asked[family, variant, int(width[1:]), int(seed[1:]), ask] = {w["way"]: w for w in line["ways"]}
    others = ["eliminate", "reached diagram", "eliminate, squared", "sliced, whole"]
    name = {1: "one", 100: "hundred"}
    def total(ways, way, uses, unchecked=False):
        found = ways.get(way, {}).get(name[uses] + ("_unchecked" if unchecked else ""))
        return found[1] if found else None
    print("### Against stronger ways\n")
    print(f"{len(asked)} cases. All ways of a case took turns in one process. Each total is the median of seven samples, and here")
    print("the median over the seeds that were kept back. `faster` is for both of them. The ways are described in `stronger.rs`.\n")
    rows = []
    keys = list(dict.fromkeys((f, v, w, a) for f, v, w, s, a in asked))
    for f, v, w, a in keys:
        for uses in (1, 100):
            seeds = [asked[f, v, w, s, a] for s in confirm if (f, v, w, s, a) in asked]
            cell = lambda way, unchecked=False: spread([total(x, way, uses, unchecked) for x in seeds], clock).split(" (")[0]
            best = [min(t for t in (total(x, o, uses) for o in others) if t is not None) for x in seeds]
            plans = [total(x, "plan", uses) for x in seeds]
            fast = "-" if None in plans else "yes" if all(p < b for p, b in zip(plans, best)) else "no" if all(p >= b for p, b in zip(plans, best)) else "one of two"
            rows.append([f, v, w, a, uses, cell("plan"), cell("plan", True), *(cell(o) for o in others), cell("plan, whole"),
                         spread_ratio([p / b for p, b in zip(plans, best) if p is not None]), fast])
    table(["family", "variant", "width", "question", "uses", "plan", "unchecked", *others, "plan, whole", "plan over best", "faster"], rows)

    print("### Squaring in whole numbers\n")
    print("One use, all seeds: getting ready and the use. The same program with and without squaring.\n")
    rows = []
    for f, v, w, a in keys:
        both = [(total(x, "eliminate", 1), total(x, "eliminate, squared", 1)) for (*k, s, b), x in asked.items() if (*k, b) == (f, v, w, a) and "eliminate, squared" in x]
        if both:
            rows.append([v, w, spread([b[0] for b in both], clock), spread([b[1] for b in both], clock), spread_ratio([b[0] / b[1] for b in both])])
    table(["variant", "steps", "one by one", "squared", "ratio"], rows)

    print("### When a smaller network pays off\n")
    print("Both networks in whole numbers, on the seeds that were kept back. One use is a hundredth of what 100 uses take")
    print("beyond getting ready. The last columns say after how many uses the plan has caught up with `sliced, whole`.\n")
    rows = []
    for f, v, w, a in keys:
        if f not in NETWORKS:
            continue
        each, late, early = [[], []], [], []
        for s in confirm:
            x = asked[f, v, w, s, a]
            use = [(total(x, n, 100) - total(x, n, 1)) / 99 for n in ("sliced, whole", "plan, whole")]
            each[0].append(use[0]), each[1].append(use[1])
            for out, unchecked in ((late, False), (early, True)):
                behind = total(x, "plan, whole", 1, unchecked) - total(x, "sliced, whole", 1)
                out.append(f"{max(1, behind / (use[0] - use[1])):.0f}" if use[0] > use[1] else "never")
        rows.append([f, v, w, a, spread(each[0], clock), spread(each[1], clock), ", ".join(late), ", ".join(early)])
    table(["family", "variant", "width", "question", "sliced, one use", "plan, one use", "caught up after", "without writing and checking"], rows)

    print("### Turning a proof into text and reading it back\n")
    print("The totals of the run leave this out. Here it is, over all seeds, next to the total for one use.\n")
    rows, lost = [], []
    for f, v, w, a in keys:
        some = [x["plan"] for (*k, s, b), x in asked.items() if (*k, b) == (f, v, w, a)]
        rows.append([f, v, w, a, spread([p["one"][1] for p in some], clock), spread([p["text"][1] for p in some], clock)])
        for uses in (1, 100):
            if (f, v, w, a, uses) in frozen:
                found = [versus(groups[f, v, w, a][s], ["eager", "interpret", "diagram", "as given", "sliced"], uses) for s in confirm]
                if any(plan + asked[f, v, w, s, a]["plan"]["text"][1] >= best[0] for s, (_, plan, best) in zip(confirm, found)):
                    lost.append(f"{f}/{v}/w{w} {a} at {uses}")
    table(["family", "variant", "width", "question", "plan, one use", "text and back"], rows)
    print(f"A `yes` of the run that this would undo: {', '.join(lost) or 'none'}.\n")

    print("### What the rules do not find\n")
    print("Equal steps, given as one `repeat` and written one after the other:\n")
    show = lambda x: [str(x["squared"]).lower(), x["multiplications"], x["compositions"]]
    table(["steps", "squared", "multiplications", "compositions", "written out: squared", "multiplications", "compositions"],
          [[x["written_out"], *show(x["as_repeat"]), *show(x["one_by_one"])] for x in lines if "written_out" in x])
    print("Hidden units that never change sign on the box, by all regions of the network, and those that the bounds of the")
    print("planner find. Five seeds together.\n")
    table(["network", "hidden units", "never change sign", "found"], [[x["stable"], x["units"], x["never_change_sign"], x["found"]] for x in lines if "stable" in x])
    fast = lambda x, uses: total(x, "plan", uses) is not None and total(x, "plan", uses) < min(t for t in (total(x, o, uses) for o in others) if t is not None)
    return {(*k, uses) for *k, uses in frozen if all(fast(asked[k[0], k[1], k[2], s, k[3]], uses) for s in confirm)}


def close(cases, groups, manifest):
    """Each `yes` whose samples overlap with those of the fastest baseline on both seeds."""
    confirm, general = manifest["seeds"]["confirm"], manifest["criteria"]["general_baselines"]
    out = []
    for (family, variant, width, ask), seeds in groups.items():
        for uses in (1, 100):
            if family == "coins" or not all(s in seeds for s in confirm):
                continue
            found = [versus(seeds[s], general, uses) for s in confirm]
            if all(f[0] == "yes" for f in found) and all(
                    max(totals(seeds[s]["plan"], uses)) >= min(totals(seeds[s][f[2][1]], uses)) for s, f in zip(confirm, found)):
                out.append(f"{family}/{variant}/w{width} {ask} at {uses}")
    print("### Too close to call\n")
    print("A `yes` for which some sample of the plan was slower than some sample of the fastest general way, on both seeds:")
    print(f"{', '.join(out) or 'none'}.\n")


def write_evidence(run, again, out):
    """The small directory. The sums in it are of its own files; those of the run are packed."""
    manifest, _, records, _ = read(run)
    out.mkdir(parents=True)
    (out / "proofs").mkdir()
    squeeze = lambda name, text: (out / name).write_bytes(lzma.compress(text.encode(), preset=9 | lzma.PRESET_EXTREME))
    dense = lambda value: json.dumps(value, separators=(",", ":"))
    squeeze(PACKED, dense(pack(records)))
    squeeze("again.json.xz", dense(second(records, read(again)[2])))
    squeeze("follow.jsonl.xz", (again / "follow.jsonl").read_text())
    squeeze("run_hashes.txt.xz", (run / "hashes.txt").read_text())
    shutil.copy(run / "machine.json", out / "machine.json")
    shutil.copy(again / "machine.json", out / "machine_again.json")
    for name in SHOWN:
        shutil.copy(run / "proofs" / name, out / "proofs" / name)
    files = ["../manifest.json", *sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())]
    (out / "hashes.txt").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in files))
    print(f"{sum(p.stat().st_size for p in out.rglob('*') if p.is_file())} bytes in {out}")


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--pack":
        return write_evidence(*map(Path, sys.argv[2:]))
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    directory = Path(sys.argv[1])
    manifest, machine, records, torn = read(directory)
    print("# Results\n")
    here = directory / "manifest.json"
    here = here if here.exists() else directory.parent / "manifest.json"
    sources = hashlib.sha256(json.dumps(machine["sources"], sort_keys=True).encode()).hexdigest()
    print(f"State of the manifest: {manifest['state']}. sha256 of `manifest.json`: `{hashlib.sha256(here.read_bytes()).hexdigest()}`.")
    print(f"{machine['cpu']}, {machine['system']}, {machine['toolchain']}, release build: {machine['release_build']}, {machine['threads_used']} thread.")
    print(f"Revision `{machine['revision']}`, and the files of the experiment together `{sources[:16]}`.")
    load = [r["load"] for r in records if r["load"] is not None]
    print(f"Processes running or waiting on the machine meanwhile: {spread(load, lambda x: f'{x:.1f}')}.\n")
    odd = changed(directory)
    if odd is None:
        print("The run did not get to the end: there are no sums of its files.\n")
    elif odd:
        print(f"CHANGED after the run: {', '.join(odd)}\n")
    whole = complete(manifest, records, torn)
    faults, unaccepted = outcomes(records)
    # a record that is there twice must not count twice
    cases = by_case(records)
    groups = grouped(cases)
    criteria = manifest["criteria"]
    good, restored = automatic(cases)
    product, root = scale(groups, criteria)
    few = repeats(groups, criteria)
    half = networks(groups, criteria, manifest["seeds"]["confirm"])
    verdicts = speed(groups, manifest)
    baselines(groups, manifest)
    memory(groups, manifest)
    decisions(manifest, records, whole, faults, unaccepted, good, restored, product, root, few, half, verdicts)
    if manifest["state"] == "frozen":
        close(cases, groups, manifest)
        afterwards(directory, manifest, cases, groups)
    if not whole or faults or unaccepted or odd is None or odd:
        sys.exit(1)


main()
