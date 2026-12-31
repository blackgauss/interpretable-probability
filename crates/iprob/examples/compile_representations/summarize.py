#!/usr/bin/env python3
"""Tables, plots and the decision gates from a run of `compile_representations`.

    python3 summarize.py DIRECTORY [PLOTS]
    python3 summarize.py --pack DIRECTORY SMALL

DIRECTORY is what `run`, `pilot` or `explore` wrote, or what `--pack` made of one of these. That has all that this page needs and no proofs, and
its times have five digits. Nothing is taken from anywhere else, not even the criteria, which are in its
`manifest.json`. The page goes to the standard output and the plots, as SVG, to PLOTS or else to DIRECTORY/plots.
Only the standard library is used.

A time is the median over the timed rounds, with the smallest and the largest next to it. A total is everything but making the
model and reading it, and for the compiler it has the proof and its check. Sizes without timed rounds have one process that also counted
memory. Its times are shown with a `~` and decide nothing. A way is faster than another only if its median total is at
least 20 % lower on every seed.

To be refused, stopped at the limit, broken, not tried and wrong are five different ends and are never put together. The exit code is
1 if something is missing, there twice, changed or wrong, or if a certificate was rejected.
"""

import hashlib
import json
import lzma
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import median

OUTSIDE = ("generate", "parse", "oracle")
COMPILER = ("on", "off", "auto")
# ways that are no baseline: parts of the compiler, what knows more, what is only for tiny models, and what answers nothing
NO_BASELINE = COMPILER + ("maps, whole", "maps, short", "maps, left", "residues", "enumerate", "read")
HUNDRED = " x100"
PASSED, FAILED, OPEN = "passed", "not passed", "not decided"


def base(way):
    return way.removesuffix(HUNDRED)


# ---------------------------------------------------------------- reading

# what a record and one of its stages have if nothing else is said
LINE = dict.fromkeys(("answer", "answer_sum", "certificate_bytes", "checked", "choice", "compared_with", "declined", "free_kib", "joint_bits", "load", "model_sum", "operations", "outside",
                      "reduced", "swap_kib", "tables", "whole_ns", "why", "widest")) | {"status": "ok", "stages": {}, "round": 0}
STAGE = dict.fromkeys(("bits", "cpu_ns", "largest_allocation", "largest_table", "live_bytes", "numbers", "peak_kib", "rows")) | {"assignments": 0, "record_bytes": 0, "wall_ns": 0}


PACKED = "records.json.xz"


def records(directory):
    """All records, packed or not. A line that cannot be read is given as its number."""
    if (directory / PACKED).exists():
        for line in json.loads(lzma.decompress((directory / PACKED).read_bytes())):
            timed = line.pop("timed", {})
            yield line
            for k in range(len(timed.get("whole_ns", ()))):
                stages = {s: {"wall_ns": all[k]} for s, all in timed.items() if s != "whole_ns"}
                yield {"id": line["id"], "way": line["way"], "uses": line["uses"], "round": k + 1, "stages": stages, "whole_ns": timed["whole_ns"][k], "compared_with": line.get("compared_with") or ("answer_sum" in line and line["way"] or None)}
        return
    for number, text in enumerate((directory / "records.jsonl").read_text().splitlines(), 1):
        try:
            yield json.loads(text)
        except json.JSONDecodeError:
            yield number


def around(lines):
    """What the machine did beside: the median and the worst of the load, the free memory and the swap in use."""
    return {field: [median(seen), pick(seen)] for field, pick in (("load", max), ("free_kib", min), ("swap_kib", max)) if (seen := [line[field] for line in lines if line.get(field) is not None])}


def pack(directory, small):
    """All that the page needs, without what is `None` or 0, and with five digits for each time. A timed round that did not end well cannot be packed."""
    digits = lambda v: int(float(f"{v:.5g}"))
    out, lines = {}, list(records(directory))
    for line in lines:
        key = line["id"], line["way"]
        if line["round"]:
            assert line["status"] == "ok" and not line["why"], key
            timed = out[key].setdefault("timed", {})
            for name, ns in [(s, c["wall_ns"]) for s, c in line["stages"].items()] + [("whole_ns", line["whole_ns"])]:
                timed.setdefault(name, []).append(digits(ns))
            continue
        top = {f: max(line["stages"], key=lambda s: line["stages"][s][f] or 0, default=None) for f in ("live_bytes", "peak_kib")}
        stages = {s: {"wall_ns": digits(c["wall_ns"])} | {f: c[f] for f in ("assignments", "numbers", "bits") if c[f] is not None} | {f: c[f] for f in top if top[f] == s and c[f]} for s, c in line["stages"].items()}
        kept = {f: line[f] for f in ("id", "way", "uses", "status", "why", "reduced", "declined", "tables", "widest", "joint_bits", "checked", "certificate_bytes", "compared_with")}
        # one sum of all answers for each case is enough, as the others were compared with it
        kept |= {"stages": stages, "whole_ns": line["whole_ns"] and digits(line["whole_ns"]), "answer_sum": None if line["compared_with"] else line["answer_sum"],
                 "choice": {"why": line["choice"]["why"]} if line["choice"] and base(line["way"]) == "auto" else None,
                 "operations": line["operations"] and {f: line["operations"][f] for f in ("largest_table", "peak_entries")},
                 "outside": line["outside"] and {"peak_kib": line["outside"]["peak_kib"]}}
        out[key] = {f: v for f, v in kept.items() if v is not None}
    small.mkdir(parents=True)
    machine = json.loads((directory / "machine.json").read_text()) | {
        "around": around(lines), "packed_from": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in ("hashes.txt", "records.jsonl")}}
    files = {"manifest.json": (directory / "manifest.json").read_bytes(), "machine.json": (json.dumps(machine, indent=2, sort_keys=True) + "\n").encode(),
             PACKED: lzma.compress(json.dumps(list(out.values()), separators=(",", ":")).encode(), preset=9 | lzma.PRESET_EXTREME)}
    for name, data in files.items():
        (small / name).write_bytes(data)
    (small / "hashes.txt").write_text("".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()))
    print(f"{sum(map(len, files.values()))} bytes in {small}")


def planned(manifest, part):
    """Every case with what it is, its ways and the number of timed rounds, as the program has it."""
    out, largest = {}, manifest.get("largest", {})
    for shape, some in manifest[part].items():
        ways = manifest["ways"].get(shape, manifest["ways"].get(shape.split("/")[0], []))
        for size, seed, ask in product(some["sizes"], some["seeds"], some["asks"]):
            own = [w for w in ways if (not w.endswith(HUNDRED) or size in some.get("hundred", ())) and (w != "enumerate" or size in some.get("tiny", ()))
                   and all(size <= largest.get(key, size) for key in (w, f"{w} for {ask}", f"{w} for {shape}"))]
            rounds = manifest["samples"] if size in some.get("timed", ()) else 0
            out[f"{shape}/n{size}/s{seed}/{ask}"] = shape, size, seed, ask, own, rounds
    return out


class Run:
    def __init__(self, directory):
        self.faults, sums = [], directory / "hashes.txt"
        if not sums.exists():
            self.faults.append("the run is not finished: there is no `hashes.txt`")
        else:
            for line in sums.read_text().splitlines():
                want, name = line.split("  ", 1)
                file = directory / name
                if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest() != want:
                    self.faults.append(f"`{name}` has changed since the run, or is gone")
        self.manifest, self.machine = (json.loads((directory / name).read_text()) for name in ("manifest.json", "machine.json"))
        self.cases = planned(self.manifest, "pilot" if self.machine["pilot"] else "confirm")
        self.lines, self.trips = {}, {}
        trip = self.manifest["tripwires"]
        for line in records(directory):
            if isinstance(line, int):
                self.faults.append(f"line {line} of the records cannot be read")
                continue
            line = LINE | line
            line["stages"] = {s: STAGE | c for s, c in line["stages"].items()}
            key = line["id"], line["way"], line["round"]
            if line["id"] == trip["case"] and line["way"] in trip["ends"]:
                self.trips[line["way"]] = line
                continue
            if key in self.lines:
                self.faults.append(f"{key} is there twice")
            self.lines[key] = line
        want = set()
        for case, (*_, ways, rounds) in self.cases.items():
            for way in ways:
                want.add((case, way, 0))
                if self.end(case, way) == "ok":
                    want |= {(case, way, r) for r in range(1, rounds + 1)}
        self.missing = sorted(want - set(self.lines))
        self.faults += [f"missing: {case}, {way}, round {r}" for case, way, r in self.missing]
        self.faults += [f"not planned: {key}" for key in sorted(set(self.lines) - want)]
        for (case, way, r), line in self.lines.items():
            if line["status"] == "wrong" or (line["checked"] or "").startswith("rejected"):
                self.faults.append(f"wrong: {case}, {way}, round {r}: {line['why'] or line['checked']}")

    def first(self, case, way):
        return self.lines.get((case, way, 0))

    def end(self, case, way):
        """How a way ended in round 0."""
        line = self.first(case, way)
        return line["status"] if line else None

    def times(self, case, way, stages=None, of=None):
        """The total of each timed round in ns, or `None` if it has none or one of them did not end well."""
        rounds = self.cases[case][5]
        lines = [self.lines.get((case, way, r)) for r in range(1, rounds + 1)]
        if not lines or any(line is None or line["status"] != "ok" for line in lines):
            return None
        return [of(line) if of else total(line, stages) for line in lines]

    def time(self, case, way, stages=None, of=None):
        all = self.times(case, way, stages, of)
        return median(all) if all else None

    def groups(self):
        """The cases that differ only in the seed."""
        out = defaultdict(list)
        for case, (shape, size, _, ask, *_) in self.cases.items():
            out[shape, ask, size].append(case)
        return out

    def strongest(self, case, hundred=False):
        """The fastest way for this case that got the same input and shares nothing with the compiler."""
        ways = [w for w in self.cases[case][4] if w.endswith(HUNDRED) == hundred and base(w) not in NO_BASELINE]
        return min(((t, w) for w in ways if (t := self.time(case, w)) is not None), default=(None, None))


def generated(line):
    """The total with making the laws in it."""
    return total(line) + line["stages"].get("generate", STAGE)["wall_ns"]


def total(line, stages=None):
    return sum(c["wall_ns"] for s, c in line["stages"].items() if (s in stages if stages else s not in OUTSIDE))


def most(line, field, stages=None):
    """The most of a counter over the stages, or `None` if this machine did not have it."""
    all = [c[field] for s, c in line["stages"].items() if c[field] is not None and (stages is None or s in stages)]
    return max(all, default=None)


def peak_kib(line):
    """The most memory of the process: what was seen from outside every few ms, or what it read about itself if it was gone too soon for that."""
    return max((v for v in ((line["outside"] or {}).get("peak_kib"), most(line, "peak_kib")) if v), default=None)


# ---------------------------------------------------------------- the page

def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join("" if cell is None else str(cell) for cell in row) + " |")
    print()


def short(ns):
    if ns is None:
        return "-"
    for size, unit in ((1e9, "s"), (1e6, "ms"), (1e3, "us")):
        if ns >= size:
            return f"{ns / size:.3g} {unit}"
    return f"{ns:.0f} ns"


def ratio(new, old):
    if not new or not old:
        return "-"
    more = max(new / old, old / new)
    return ("" if old >= new else "1/") + (f"{more:.0f}x" if more >= 10 else f"{more:.1f}x")


def cell(run, cases, way):
    """The time of a way over all seeds of a group, or how it ended."""
    times = [run.time(c, way) for c in cases]
    if all(times):
        all_rounds = [t for c in cases for t in run.times(c, way)]
        return f"{short(median(times))} ({short(min(all_rounds))}-{short(max(all_rounds))})"
    ends = Counter(run.end(c, way) for c in cases)
    if set(ends) == {"ok"}:
        return "~" + short(median(total(run.first(c, way)) for c in cases))
    return ", ".join(f"{end} {n}" for end, n in ends.items() if end) or "-"


def faster(run, cases, way, other, of=None):
    """Whether `way` is at least 20 % faster than `other(case)` on every seed. `None` if a time is missing."""
    least = 1 - run.manifest["criteria"]["faster_by"]
    pairs = [(run.time(c, way, of=of), other(c)) for c in cases]
    if any(a is None or b is None for a, b in pairs):
        return None
    return all(a <= least * b for a, b in pairs)


def gates(run):
    """One line for each claim of the brief: what the criteria say about what is in the records."""
    crit, out = run.manifest["criteria"], []
    ok = [(key, line) for key, line in run.lines.items() if line["status"] == "ok"]
    wrong = [key for key, line in run.lines.items() if line["status"] == "wrong"]
    pairs = [(key, line["compared_with"]) for key, line in ok if line["compared_with"]]
    own = [key for key, _ in pairs if base(key[1]) in COMPILER + ("maps, whole",)]
    same = sum(key[1] == other for key, other in pairs)
    made = [line["checked"] for (_, way, r), line in ok if r == 0 and base(way) in COMPILER]
    unchecked = sum(c != "accepted" for c in made)
    # a proof about the model as given has nothing of the new rule in it, and may be too large for the old checker
    open_maps = [key for key, line in ok if key[2] == 0 and base(key[1]) in COMPILER and line["reduced"] and line["checked"] != "accepted"]
    plain = sorted({f"{case} {way}" for (case, way, r), line in ok if r == 0 and base(way) in COMPILER and not line["reduced"] and line["checked"] != "accepted"})
    alone = [c for c, about in run.cases.items() if any(run.end(c, w) == "ok" for w in COMPILER) and not any(run.end(c, w) == "ok" and base(w) not in COMPILER + ("maps, whole", "read") for w in about[4])]
    verdict = FAILED if wrong else OPEN if open_maps or alone or run.missing else PASSED
    out.append(("Exact execution", verdict, f"{len(pairs)} answers compared, {len(wrong)} wrong. {len(own)} of them are of the compiler or its maps, for {len({key[:2] for key in own})} different pairs of case and way, {same} are later rounds of the way that is compared with, and the rest are of other direct ways. {len(made) - unchecked} of {len(made)} certificates accepted, {unchecked} not checked, {len(open_maps)} of them with maps{': without maps ' + ', '.join(plain) if plain else ''}. {len(alone)} cases with nothing to compare with. Wrong records are tried by `check`, not here"))

    want, bad, seen = crit["widths"], [], 0
    for case, (shape, size, _, ask, *_) in run.cases.items():
        width = want.get(shape, {}).get(ask)
        line = run.first(case, "on")
        if width is None or line is None:
            continue
        if line["status"] != "ok":
            bad.append(f"{case}: {line['status']}")
        elif line["widest"][0] != width:
            bad.append(f"{case}: {line['widest'][0]} blocks and not {width}")
        else:
            seen += 1
    declined = [run.first(c, "auto") for c, about in run.cases.items() if about[1] >= crit["incompressible"].get(about[0], math.inf)]
    declined = [line for line in declined if line and line["status"] == "ok"]
    useful = declined and not any(line["reduced"] for line in declined)
    out.append(("Automatic discovery", FAILED if bad or (declined and not useful) else PASSED if seen and useful else OPEN,
                f"{seen} cases have the width of their question, {len(bad)} do not{': ' + bad[0] if bad else ''}. `auto` declined {sum(not line['reduced'] for line in declined)} of {len(declined)} random models that are large enough to count"))

    trips = all(json.dumps(run.trips.get(w, {}).get("status")) == json.dumps(end) for w, end in run.manifest["tripwires"]["ends"].items())
    visited = sum(c["assignments"] for _, line in run.lines.items() for s, c in line["stages"].items() if s != "oracle")
    reached = {}
    for shape, asks in crit["scale"].items():
        sizes = [size for (s, ask, size), cases in run.groups().items() if s == shape and ask in asks and all((line := run.first(c, "on")) and line["status"] == "ok" and line["checked"] == "accepted" for c in cases)]
        reached[shape] = max(sizes, default=0)
    good = trips and visited == 0 and all(n >= crit["scale_size"] for n in reached.values())
    tried = all(any(about[0] == shape and about[1] >= crit["scale_size"] for about in run.cases.values()) for shape in crit["scale"])
    also = sorted({way for case, (shape, size, _, ask, ways, _) in run.cases.items() if ask in crit["scale"].get(shape, ()) and size >= crit["scale_size"] for way in ways if base(way) == way and way not in NO_BASELINE and run.end(case, way) == "ok"})
    out.append(("Scale without enumeration", PASSED if good else FAILED if tried else OPEN,
                f"largest size with every certificate accepted: {', '.join(f'{s} {n}' for s, n in reached.items())}. {visited} points of whole models were asked for. This number only sees code that asks, so it cannot show a walk that does not, and this part of the gate cannot fail. The attempts that have to be stopped {'were' if trips else 'were NOT all'}. Direct ways that got as far: {', '.join(also) or 'none'}"))

    for uses in ("", HUNDRED):
        wins, shown = defaultdict(list), 0
        for (shape, ask, size), cases in run.groups().items():
            for name, way, other in (("on over off", "on", lambda c: run.time(c, "off" + uses)), ("on over the strongest direct way", "on", lambda c: run.strongest(c, bool(uses))[0]),
                                     ("maps, whole over the strongest direct way", "maps, whole", lambda c: run.strongest(c, bool(uses))[0])):
                if (won := faster(run, cases, way + uses, other)) is not None:
                    shown += 1
                    if won:
                        wins[name].append(f"{shape}/n{size}/{ask}")
        text = ". ".join(f"{name}: {', '.join(wins[name]) or 'nowhere'}" for name in ("on over off", "on over the strongest direct way", "maps, whole over the strongest direct way"))
        out.append((f"Speed, {'100 answers with new laws' if uses else 'one answer'}", OPEN if not shown else PASSED if set(wins["on over the strongest direct way"]) & set(wins["on over off"]) else FAILED, text))
    out.append(("Learned search", FAILED if "learned" in run.manifest else OPEN, run.manifest.get("learned", "not part of a run")))
    out.append(("Reusable package", OPEN, "nothing in a run can show this"))
    return out


def gains(run, cases, way, other):
    """How many times faster `way` is than `other`, from the seed with the least to the one with the most."""
    pairs = [(run.time(c, way), run.time(c, other)) for c in cases]
    return "-" if any(a is None or b is None for a, b in pairs) else "{:.2f} to {:.2f}".format(*(pick(b / a for a, b in pairs) for pick in (min, max)))


def clocks(run, ways):
    """Where a way with maps wins with 100 answers, by three ways to take the time."""
    def won(way, of):
        direct = lambda c: min((t for w in run.cases[c][4] if w.endswith(HUNDRED) and base(w) not in NO_BASELINE and (t := run.time(c, w, of=of))), default=None)
        return [f"{shape}/n{size}/{ask}" for (shape, ask, size), cases in sorted(run.groups().items()) if faster(run, cases, way + HUNDRED, direct, of)]
    print("**What counts as time matters.** Where a way is at least 20 % faster than every direct way on every seed, for 100 answers. This is no gate.\n")
    kinds = ("the total of the manifest", None), ("with making the laws", generated), ("from start to end", lambda line: line["whole_ns"])
    table(["way", "time", "how many", "where"], [[way, name, len(all := won(way, of)), ", ".join(all)] for way in ways for name, of in kinds])


def explored(run):
    """What `explore` was made for."""
    rows, sums, deep = [], [], []
    mid = lambda cases, way: short(median(t)) if all(t := [run.time(c, way) for c in cases]) else "-"
    for (shape, ask, size), cases in sorted(run.groups().items()):
        ways = run.cases[cases[0]][4]
        name = f"{shape} {ask}"
        for uses in ("", HUNDRED) if "short" in ways and run.cases[cases[0]][5] else ():
            old, new = "maps, whole" + uses, "maps, short" + uses
            best = Counter(run.strongest(c, bool(uses))[1] for c in cases)
            strongest = [run.strongest(c, bool(uses))[0] for c in cases]
            won = [("yes" if faster(run, cases, way, lambda c: run.strongest(c, bool(uses))[0]) else "no") for way in (old, new)]
            rows.append([name, size, 100 if uses else 1, *(mid(cases, way + uses) for way in ("whole", "maps, whole", "short", "maps, short")), ", ".join(map(base, best)), short(median(strongest)),
                         gains(run, cases, old, "short" + uses), gains(run, cases, new, "short" + uses), *won])
        if "maps, left" in ways:
            lines = {way: [run.first(c, way) for c in cases] for way in ("maps, whole", "maps, left")}
            tell = lambda way: mid(cases, way) if all(line["status"] == "ok" for line in lines[way]) else ", ".join(sorted({line["why"].split("; ")[0] for line in lines[way]}))
            largest = lambda way: max((line["tables"][1] for line in lines[way] if line["tables"]), default="-")
            sums.append([name, size, largest("maps, whole"), largest("maps, left"), tell("maps, whole"), tell("maps, left"), mid(cases, "wrapped"), mid(cases, "count")])
        if shape == "tree/comb":
            deep.append([size, *(", ".join(f"{end} {n}" for end, n in Counter(run.end(c, way) for c in cases).items()) for way in ways), next((line["why"] for c in cases if (line := run.first(c, "on"))["why"]), None)])
    print("## Numbers of 128 bits for as long as they fit\n\n`short` is `whole` with such numbers, and `maps, short` has them on the smaller tables. Both gains are against `short`, from the worst seed to the best. The last two columns say whether the way is at least 20 % faster than the strongest direct way on every seed. `ahead` has no form with 128 bits.\n")
    table(["question", "size", "answers", "whole", "maps, whole", "short", "maps, short", "strongest", "its time", "gain of maps, whole", "gain of maps, short", "maps, whole wins", "maps, short wins"], rows)
    clocks(run, ["maps, whole", "maps, short"])
    print("## Adding from the left and in a balanced order\n\nBoth on the classes that were found, with the evaluator `whole` and without a proof. Then the two streams.\n")
    table(["question", "size", "largest table, balanced", "largest table, left", "balanced", "left", "wrapped", "count"], sums)
    print("## Trees that are as deep as they are long\n")
    table(["leaves", *run.manifest["ways"]["tree/comb"], "why"], deep)


def page(run):
    machine = run.machine
    other = run.manifest.get("explore")
    print(f"# {'Exploration' if other else 'Pilot' if machine['pilot'] else 'Run'} of compile_representations\n")
    if other:
        print(run.manifest["about"] + "\n")
    elif machine["pilot"]:
        print("This is a pilot. It decides nothing.\n")
    print(f"{len(run.cases)} cases, {len(run.lines)} processes. {machine['cpu']}, {machine['toolchain']}, revision {str(machine['revision'])[:10]} with {len(machine['changed_since_the_revision'] or [])} new or changed files.")
    beside = machine.get("around") or around([*run.trips.values(), *run.lines.values()])
    if "load" in beside:
        print("Load of the machine: median {:.1f}, at most {:.1f}, on {} threads.".format(*beside["load"], machine["threads_of_the_machine"]))
    for name, field, worst in (("Free memory", "free_kib", "least"), ("Swap in use", "swap_kib", "most")):
        if field in beside:
            print("{}: median {:.0f} MiB, {} {:.0f} MiB.".format(name, beside[field][0] / 1024, worst, beside[field][1] / 1024))
    print()
    if other:
        explored(run)
    else:
        print("## Gates\n")
        table(["claim", "gate", "what the records say"], gates(run))
        clocks(run, ["maps, whole"])
    if run.faults:
        print(f"## {len(run.faults)} faults\n")
        print("\n".join(f"- {fault}" for fault in run.faults[:40]) + ("\n- ..." if len(run.faults) > 40 else "") + "\n")

    groups = run.groups()
    timed = {key: cases for key, cases in groups.items()}
    for uses, title in (("", "One answer, everything from the start"), (HUNDRED, "100 answers with new laws")):
        rows = []
        for (shape, ask, size), cases in sorted(timed.items(), key=lambda g: (g[0][0], g[0][1], g[0][2])):
            if not any(way + uses in run.cases[c][4] for c in cases for way in ("on", "maps, whole")):
                continue
            best = [run.strongest(c, bool(uses)) for c in cases]
            names = Counter(w for _, w in best if w)
            on, best_time = [run.time(c, "on" + uses) for c in cases], [t for t, _ in best]
            maps = [run.time(c, "maps, whole" + uses) for c in cases]
            mid = lambda all: median(all) if all and None not in all else None
            rows.append([f"{shape} {ask}", size, ratio(mid(on), mid(best_time)), ratio(mid(maps), mid(best_time)), ", ".join(names) or "-", short(mid(best_time)),
                         *(cell(run, cases, way + uses) for way in ("maps, whole", "on", "off")), *([cell(run, cases, "auto")] if not uses else [])])
        if rows:
            print(f"## {title}\n\nThe first two ratios are against the strongest direct way: above 1x the compiler is faster. `maps, whole` has no proof of its sums, as the direct ways have none.\n")
            table(["question", "size", "on", "maps, whole", "strongest", "its time", "maps, whole", "on", "off", *(["auto"] if not uses else [])], rows)

    print("## All direct ways, median over the seeds\n\nNone of them has a proof. `residues` was told the hidden orders and counts for nothing.\n")
    direct = ("whole", "short", "tree", "compose", "ahead", "count", "capped", "wrapped", "residues", "enumerate")
    rows = []
    for ((shape, ask, size), cases), uses in ((group, uses) for uses in ("", HUNDRED) for group in sorted(groups.items())):
        def one(way):
            if not any(way + uses in run.cases[c][4] for c in cases):
                return None
            lines = [run.first(c, way + uses) for c in cases]
            if any(line is None or line["status"] != "ok" for line in lines):
                return ", ".join(sorted({line["status"] for line in lines if line}))
            timed = [run.time(c, way + uses) for c in cases]
            return short(median(timed)) if all(timed) else "~" + short(median(total(line, stages=("discover", "plan", "execute", "oracle")) for line in lines))
        if any(cells := [one(way) for way in direct]):
            rows.append([f"{shape} {ask}", size, 100 if uses else 1, *cells])
    table(["question", "size", "answers", *direct], rows)

    gaps = [((line["whole_ns"] - sum(c["wall_ns"] for c in line["stages"].values())), line["whole_ns"]) for (_, way, r), line in run.lines.items() if r > 0 and line["whole_ns"] and not way.endswith(HUNDRED)]
    if gaps:
        print(f"**Do the stages add up?** In {len(gaps)} timed processes with one answer the stages leave out {short(median(g for g, _ in gaps))} in the median and {short(max(g for g, _ in gaps))} at most, "
              f"{100 * median(g / w for g, w in gaps):.1f} % of the time from start to end in the median and {100 * max(g / w for g, w in gaps):.1f} % at most. That is the time between stages and the look at clock and memory.\n")

    print("## Where the time goes, median over the seeds, in ms\n")
    stages = ("discover", "plan", "execute", "write", "check")
    rows = []
    for (shape, ask, size), cases in sorted(groups.items()):
        for way in ("on", "off"):
            lines = [run.lines.get((c, way, 1)) or run.first(c, way) for c in cases]
            if all(line and line["status"] == "ok" for line in lines):
                rows.append([f"{shape} {ask}", size, way, *(f"{median(line['stages'].get(s, {'wall_ns': 0})['wall_ns'] for line in lines) / 1e6:.3g}" for s in stages)])
    table(["question", "size", "way", *stages], rows)

    print("## What was held, from round 0\n\nThe points of the whole model are those of all draws together. `live` is the most bytes in use at once in any stage, and `peak` the most memory of the process, seen from outside and by itself. `tables` is the most numbers in one table as given and in the model that was run, and `largest step` the most in one that was worked out. `visits` are points of the whole model. An empty place was not measured: the direct ways do not count what they read, and their fractions only show in the answer.\n")
    rows = []
    for (shape, ask, size), cases in sorted(groups.items()):
        for way in ("on", "off", "auto", "whole", "wrapped"):
            lines = [run.first(c, way) for c in cases if way in run.cases[c][4]]
            if lines and all(line and line["status"] == "ok" for line in lines):
                top = lambda f: max((v for line in lines if (v := f(line)) is not None), default=None)
                mib = lambda v, unit: None if v is None else f"{v / unit:.3g}"
                rows.append([f"{shape} {ask}", size, f"2^{top(lambda l: l['joint_bits'])}", way, top(lambda l: l["widest"] and l["widest"][0]), (lambda t: t and f"{t[0] or '-'} / {t[1]}")(top(lambda l: l["tables"])), top(lambda l: (l["operations"] or {}).get("largest_table")),
                             top(lambda l: (l["operations"] or {}).get("peak_entries")), top(lambda l: sum(c["assignments"] for s, c in l["stages"].items() if s != "oracle")), top(lambda l: sum(n for c in l["stages"].values() if (n := c["numbers"]) is not None) or None), top(lambda l: most(l, "bits")),
                             mib(top(lambda l: l["certificate_bytes"]), 1024), mib(top(lambda l: most(l, "live_bytes")), 1 << 20), mib(top(peak_kib), 1024)])
    table(["question", "size", "points", "way", "blocks", "tables", "largest step", "numbers at once", "visits", "numbers read", "bits", "proof KiB", "live MiB", "peak MiB"], rows)

    print("## Where it starts to pay\n\nHow many answers with new laws it takes until what is done once is paid back, from the runs with 100. For `on` the proof and its check count as done once. The number is for the median over the seeds.\n")
    rows = []
    for (shape, ask, size), cases in sorted(groups.items()):
        parts = lambda way: [(run.time(c, way, stages=("discover", "plan", "write", "check")), run.time(c, way, stages=("execute",))) for c in cases]
        def split(way):
            all = parts(way)
            return None if any(a is None or b is None for a, b in all) else (median(a for a, _ in all), median(b for _, b in all) / run.manifest["calls"])
        best = Counter(run.strongest(c, True)[1] for c in cases).most_common(1)[0][0]
        for new, old in (("maps, whole" + HUNDRED, best), *([("maps, short" + HUNDRED, best)] if other else []), ("on" + HUNDRED, best), ("on" + HUNDRED, "off" + HUNDRED)):
            a, b = split(new), old and split(old)
            if a and b:
                gain = b[1] - a[1]
                rows.append([f"{shape} {ask}", size, base(new), base(old), short(a[0]), short(b[0]), short(a[1]), short(b[1]), "never" if gain <= 0 and a[0] >= b[0] else max(1, math.ceil((a[0] - b[0]) / gain)) if gain > 0 else "1, and not for long"])
    table(["question", "size", "new", "old", "once, new", "once, old", "each, new", "each, old", "pays from"], rows)

    print("## What `auto` did\n")
    rows = []
    for ((shape, ask, size), cases), uses in ((group, uses) for group in sorted(groups.items()) for uses in ("", HUNDRED)):
        lines = [run.first(c, "auto" + uses) for c in cases]
        if all(line and line["status"] == "ok" for line in lines):
            took = sum(bool(line["reduced"]) for line in lines)
            pairs = [(run.time(c, "auto" + uses), run.time(c, "on" + uses), run.time(c, "off" + uses)) for c in cases]
            regret = max((a / min(x for x in (b, c) if x) for a, b, c in pairs if a and (b or c)), default=None)
            why = lines[0]["declined"] or (lines[0]["choice"] or {}).get("why") or ""
            rows.append([f"{shape} {ask}", size, 100 if uses else 1, f"{took} of {len(lines)}", f"{regret:.2f}" if regret else "-", why[:110]])
    table(["question", "size", "answers", "took the maps", "most time over the better of on and off", "why, for the first seed"], rows)

    print("## Ways that gave no answer\n")
    ends = defaultdict(list)
    for (case, way, r), line in run.lines.items():
        if line["status"] not in ("ok", "wrong"):
            shape, size, _, ask, *_ = run.cases[case]
            why = re.sub(r"\d{3,}|2\^\d+|n\d+(?=/)", "..", (line["why"] or "").split("\n")[0][:100].replace("; the limit is 1000000", ""))
            ends[line["status"], shape + " " + ask, way, why].append(size)
    table(["end", "question", "way", "sizes", "why"], [[end, q, way, ", ".join(map(str, sorted(set(sizes)))), why] for (end, q, way, why), sizes in sorted(ends.items())])
    print("The attempts that have to be stopped: " + "; ".join(f"`{way}` {line['status']}, {(line['why'] or '').splitlines()[0][:120]}" for way, line in sorted(run.trips.items())) + "\n")


# ---------------------------------------------------------------- plots

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
# a colour belongs to a way, in every plot
COLOURS = {"on": "#257de0", "off": "#f47230", "maps, whole": "#00b894", "strongest direct": "#6a4ce2", "all points": "#666666"}


def plot(title, axis, lines, unit):
    """Lines over the size, both axes in powers. `lines` maps a name to its `(size, value)`. The names stand at the ends."""
    wide, high, left, right, top, bottom = 720, 420, 74, 150, 54, 48
    points = [p for line in lines.values() for p in line if p[1] and p[1] > 0]
    if len({x for x, _ in points}) < 2:
        return None
    xs = sorted({x for x, _ in points})
    low, up = math.floor(math.log10(min(y for _, y in points))), math.ceil(math.log10(max(y for _, y in points)))
    up = max(up, low + 1)
    x = lambda v: left + (wide - left - right) * (math.log2(v) - math.log2(xs[0])) / (math.log2(xs[-1]) - math.log2(xs[0]))
    y = lambda v: high - bottom - (high - top - bottom) * (math.log10(v) - low) / (up - low)
    text = lambda px, py, words, more="": f'<text x="{px:.1f}" y="{py:.1f}" font-size="12" fill="{SOFT}" {more}>{words}</text>'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide} {high}" font-family="system-ui, sans-serif" role="img"><title>{title}</title>', f'<rect width="{wide}" height="{high}" fill="#ffffff"/>',
           f'<text x="16" y="24" font-size="15" fill="{INK}">{title}</text>', text(16, 42, axis)]
    step = max(1, math.ceil((up - low) / 6))
    for p in range(low, up + 1, step):
        out += [f'<line x1="{left}" x2="{wide - right}" y1="{y(10 ** p):.1f}" y2="{y(10 ** p):.1f}" stroke="{GRID}"/>', text(left - 8, y(10 ** p) + 4, unit(p), 'text-anchor="end"')]
    out += [text(x(v), high - bottom + 18, v, 'text-anchor="middle"') for v in xs] + [text((left + wide - right) / 2, high - 10, "size", 'text-anchor="middle"')]
    ends = []
    for name, line in lines.items():
        line = sorted((a, b) for a, b in line if b and b > 0)
        if not line:
            continue
        colour = COLOURS[name]
        out.append(f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="{" ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in line)}"/>')
        out += [f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="4" fill="{colour}" stroke="#ffffff" stroke-width="2"><title>{name}, size {a}: {b:.4g}</title></circle>' for a, b in line]
        ends.append([y(line[-1][1]), name if line[-1][0] == xs[-1] else f"{name}, to {line[-1][0]}", colour])
    # names that would lie on each other are moved apart
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 16)
    for py, name, colour in ends:
        out += [f'<circle cx="{wide - right + 16}" cy="{py:.1f}" r="4" fill="{colour}"/>', f'<text x="{wide - right + 26}" y="{py + 4:.1f}" font-size="12" fill="{INK}">{name}</text>']
    return "\n".join(out + ["</svg>"])


def plots(run, directory):
    groups, made = run.groups(), []
    power = lambda p: f"10^{p}" if abs(p) > 3 else f"{10 ** p:g}"
    for shape, ask in sorted({(s, a) for s, a, _ in groups}):
        own = {size: cases for (s, a, size), cases in groups.items() if (s, a) == (shape, ask)}
        def over(value):
            out = []
            for size, cases in own.items():
                all = [value(c) for c in cases]
                if all and None not in all:
                    out.append((size, median(all)))
            return out
        first = lambda c, way: line if (line := run.first(c, way)) and line["status"] == "ok" else None
        def any_time(c, way):
            return run.time(c, way) or (total(line) if (line := first(c, way)) else None)
        def direct(c):
            ways = [w for w in run.cases[c][4] if base(w) == w and w not in NO_BASELINE]
            return min((t for w in ways if (t := any_time(c, w))), default=None)
        ms = lambda t: t and t / 1e6
        time = {way: over(lambda c: ms(any_time(c, way))) for way in ("on", "off", "maps, whole")} | {"strongest direct": over(lambda c: ms(direct(c)))}
        peak = lambda c, way: (line := first(c, way)) and (kib := peak_kib(line)) and kib / 1024
        fastest = lambda c: min(((any_time(c, w), w) for w in run.cases[c][4] if base(w) == w and w not in NO_BASELINE and any_time(c, w)), default=(None, None))[1]
        memory = {way: over(lambda c: peak(c, way)) for way in ("on", "off", "maps, whole")} | {"strongest direct": over(lambda c: (w := fastest(c)) and peak(c, w))}
        held = {way: over(lambda c: (line := first(c, way)) and (line["operations"] or {}).get("peak_entries")) for way in ("on", "off")}
        for kind, title, axis, lines in (("time", "Time for one answer", "ms, with proof and check for on and off", time), ("memory", "Peak memory of the process", "MiB, limit 512", memory)):
            made.append((f"{shape}/{ask}/{kind}", plot(f"{title}: {shape}, {ask}", axis, lines, power)))
        # the points of the whole model do not fit on an axis with the rest unless that shows how long the numbers are
        bits = {name: [(n, math.log2(v)) for n, v in line if v] for name, line in held.items()} | {"all points": over(lambda c: (line := first(c, "on") or first(c, "off")) and line["joint_bits"])}
        made.append((f"{shape}/{ask}/held", plot(f"Numbers held at once, and points of the whole model: {shape}, {ask}", "log2 of how many", bits, power)))
    directory.mkdir(parents=True, exist_ok=True)
    names = []
    for name, svg in made:
        if svg:
            names.append(name.replace("/", "_") + ".svg")
            (directory / names[-1]).write_text(svg + "\n")
    print(f"{len(names)} plots: {', '.join(names)}")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--pack":
        return pack(Path(sys.argv[2]), Path(sys.argv[3]))
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    directory = Path(sys.argv[1])
    run = Run(directory)
    page(run)
    plots(run, Path(sys.argv[2]) if len(sys.argv) == 3 else directory / "plots")
    sys.exit(1 if run.faults else 0)


if __name__ == "__main__":
    main()
