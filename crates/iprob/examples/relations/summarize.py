#!/usr/bin/env python3
"""Tables and the decision table from a run of `relations`.

    python3 summarize.py DIRECTORY

DIRECTORY is what `run` or `pilot` wrote. `records.jsonl` may be packed with gzip, as in
`evidence`, and `hashes.txt` is still about what is inside. Nothing is taken from anywhere else, not even the
criteria, which are in its `manifest.json`. Only the standard library is used.

Measured: times and memory. Counted: work, in a process of its own. A time is the median of seven
rounds, with the fastest and the slowest one. A total with ~ has 100 times one use in it, as 100
uses were not timed. A way that has no time is never faster, and nothing is called faster than it.

The exit code is 1 if a case is missing or there twice, if a way broke or gave a wrong answer, if a
plan was rejected, or if a file has changed. To be refused or stopped at a limit is not a fault,
and is listed. `verify` works out every answer again, which this does not.
"""

import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

FILES = ("machine.json", "manifest.json", "records.jsonl")
SHAPES = {"product": ("one", "two", "spread", "quarter", "dense", "even"), "parts": ("chain", "islands")}
WORK = ("scanned", "visited", "multiplications", "additions")
# Pairs that are not under `shown` in the manifest. They were chosen after the run was seen, and no rule uses these ratios.
LATER = [("index", "graph"), ("index", "dense"), ("rows", "arrow"), ("whole", "compiler"), ("rows, whole", "compiler"), ("rows, whole", "dense"), ("rows", "compiler, index")]
FASTER, SLOWER, CLOSE, NONE = "faster", "slower", "not shown", "no time"


# ---------------------------------------------------------------- reading

def read(directory):
    """The files of a run, and what is wrong with them."""
    faults = []
    packed = lambda name: directory / f"{name}.gz"
    texts = {name: gzip.decompress(packed(name).read_bytes()) if packed(name).exists() else (directory / name).read_bytes() for name in FILES}
    sums = "".join(f"{hashlib.sha256(texts[name]).hexdigest()}  {name}\n" for name in FILES)
    here = directory / "hashes.txt"
    if not here.exists():
        faults.append("the run is not finished: there is no `hashes.txt`")
    elif here.read_text() != sums:
        faults.append("a file has changed since the run")
    machine, manifest = json.loads(texts["machine.json"]), json.loads(texts["manifest.json"])
    records = {}
    for k, line in enumerate(texts["records.jsonl"].decode().splitlines(), 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            faults.append(f"line {k} of the records is not JSON")
            continue
        key = record["id"], record["way"]
        if key in records:
            faults.append(f"{key[0]}: {key[1]}: there twice")
        records[key] = record
    return manifest, machine, records, faults


def part(manifest, family, pilot):
    return manifest["pilot" if pilot else "confirm_parts" if family == "parts" else "confirm"]


def complete(manifest, machine, records, pilot):
    """What is missing, broken or wrong."""
    faults, left = [], set(records)
    for family, shapes in SHAPES.items():
        some = part(manifest, family, pilot)
        for shape in shapes:
            for size in some["sizes"]:
                for seed in some["seeds"]:
                    for way in machine["ways"][family]:
                        key = f"{family}/{shape}/n{size}/s{seed}", way
                        left.discard(key)
                        if key not in records:
                            faults.append(f"{key[0]}: {way}: missing")
    faults += [f"{case}: {way}: this was not to be done" for case, way in sorted(left)]
    for (case, way), r in records.items():
        if r["status"] not in ("ok", "refused", "timed_out"):
            faults.append(f"{case}: {way}: {r['status']}: {(r['refusal'] or {}).get('why')}")
        if (r["checked"] or "").startswith("rejected"):
            faults.append(f"{case}: {way}: the plan was {r['checked']}")
        if r["status"] == "ok" and len(r["times"]["one"]) != manifest["samples"]:
            faults.append(f"{case}: {way}: not {manifest['samples']} samples")
    sums = defaultdict(set)
    for (case, _), r in records.items():
        if r["answer_sum"]:
            sums[case].add(r["answer_sum"])
    return faults + [f"{case}: the ways do not agree" for case, all in sums.items() if len(all) > 1]


# ---------------------------------------------------------------- numbers

def totals(record, uses, calls):
    """Getting ready and then so many uses, for each round, and whether that is partly an
    extrapolation. `None` if the way did not get to the end."""
    if record is None or record["status"] != "ok":
        return None
    times = record["times"]
    ready = times["plan"] or times["index"]
    if uses == 1:
        return [a + b for a, b in zip(ready, times["one"])], False
    if uses != calls:
        raise SystemExit(f"{uses} uses were not measured, only 1 and {calls}")
    if len(times["hundred"]) == len(ready):
        return [a + b for a, b in zip(ready, times["hundred"])], False
    return [a + calls * b for a, b in zip(ready, times["one"])], True


class Rule:
    """When a way counts as faster, from the manifest."""

    def __init__(self, criteria):
        self.least, self.near = Fraction(criteria["faster_if_at_most"]), Fraction(criteria["as_good_if_at_most"])
        self.rounds, self.blind = criteria["rounds_won_at_least"], Fraction(criteria["blind_if_below"])

    def seed(self, new, old):
        """The verdict for one seed. Rounds are taken two and two, as they were next to each other."""
        ratio = Fraction(median(new)) / Fraction(median(old))
        if ratio <= self.least and sum(a < b for a, b in zip(new, old)) >= self.rounds:
            return FASTER
        if ratio >= 1 / self.least and sum(a > b for a, b in zip(new, old)) >= self.rounds:
            return SLOWER
        return CLOSE

    def all(self, pairs):
        """The verdict for a regime. `pairs` has the totals of both ways for each seed, or `None`."""
        gone = [k for k in (0, 1) if any(p[k] is None for p in pairs)]
        if gone or not pairs:
            return NONE + {(0,): ": first", (1,): ": second", (0, 1): ": both", (): ""}[tuple(gone)]
        found = Counter(self.seed(new, old) for new, old in pairs)
        for one in (FASTER, SLOWER):
            if found[one] == len(pairs):
                return one
        return f"{CLOSE} ({found[FASTER]} faster, {found[SLOWER]} slower, of {len(pairs)})"

    def could_show(self, pairs):
        """How small the ratio of the medians has to be so that all seeds are faster, if the rounds
        vary as they did. Both ways are first made equal in the median."""
        def one(new, old):
            ratios = sorted(Fraction(b) / Fraction(a) for a, b in zip(new, old))
            return min(self.least, ratios[len(ratios) - self.rounds] * Fraction(median(new)) / Fraction(median(old)))
        return min(one(new, old) for new, old in pairs)


def short(ns):
    for size, unit in ((1e9, "s"), (1e6, "ms"), (1e3, "us")):
        if ns >= 0.9995 * size:
            return f"{ns / size:,.0f} {unit}" if ns >= 99.95 * size else f"{ns / size:.3g} {unit}"
    return f"{ns:.0f} ns"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    print()


# ---------------------------------------------------------------- the page

class Run:
    def __init__(self, manifest, machine, records):
        self.pilot = machine["pilot"]
        self.manifest, self.machine, self.records = manifest, machine, records
        self.rule = Rule(manifest["criteria"])

    def regimes(self, family):
        some = part(self.manifest, family, self.pilot)
        return [(shape, size, [f"{family}/{shape}/n{size}/s{seed}" for seed in some["seeds"]]) for shape in SHAPES[family] for size in some["sizes"]]

    def totals(self, case, way, uses):
        return totals(self.records.get((case, way)), uses, self.manifest["calls"])

    def pairs(self, cases, new, old, uses):
        some = lambda way, case: (found := self.totals(case, way, uses)) and found[0]
        return [(some(new, case), some(old, case)) for case in cases]

    def compare(self, cases, new, old, uses):
        return self.rule.all(self.pairs(cases, new, old, uses))

    def against(self, cases, new, old, uses):
        """The verdict in full: how many times as long the first way takes, as the median over seeds,
        and if nothing was shown, what could have been."""
        pairs = self.pairs(cases, new, old, uses)
        said = self.rule.all(pairs)
        if said.startswith(NONE):
            return said
        said += f", {float(median(Fraction(median(a)) / Fraction(median(b)) for a, b in pairs)):.2f} times"
        if CLOSE not in said:
            return said
        could = self.rule.could_show(pairs)
        return said + f", needs {float(could):.2f}" + (" (blind)" if could < self.rule.blind else "")

    def as_good(self, cases, new, old, uses):
        pairs = self.pairs(cases, new, old, uses)
        if any(None in pair for pair in pairs):
            return NONE
        return "yes" if all(Fraction(median(a)) <= self.rule.near * Fraction(median(b)) for a, b in pairs) else "no"

    def cell(self, cases, way, uses):
        """The median over the seeds of the medians, and the fastest and slowest round of all."""
        found = [self.totals(case, way, uses) for case in cases]
        if None in found or not found:
            ends = Counter((self.records.get((case, way)) or {"status": "missing"})["status"] for case in cases)
            return ", ".join(f"{n} {name}" for name, n in ends.items())
        every = [t for samples, _ in found for t in samples]
        mark = "~" if any(guess for _, guess in found) else ""
        return f"{mark}{short(median(median(t) for t, _ in found))} ({short(min(every))} to {short(max(every))})"

    def times(self, family):
        ways = self.machine["ways"][family]
        for uses in self.manifest["criteria"]["uses"]:
            print(f"### {family}: getting ready and {uses} use{'s' * (uses != 1)}\n")
            table(["shape", "size", *ways], [[shape, size, *(self.cell(cases, way, uses) for way in ways)] for shape, size, cases in self.regimes(family)])

    def split(self, family):
        """Each part of the time on its own, and memory."""
        print(f"### {family}: each part, as the median over seeds and rounds\n")
        rows = []
        for shape, size, cases in self.regimes(family):
            for way in self.machine["ways"][family]:
                done = [r for case in cases if (r := self.records.get((case, way))) and r["status"] == "ok"]
                if not done:
                    continue
                some = lambda name: short(median(all)) if (all := [t for r in done for t in r["times"][name]]) else "-"
                middle = lambda pick: f"{median(pick(r) for r in done):.0f}"
                rows.append([shape, size, way, *(some(k) for k in ("index", "plan", "check", "one", "hundred")),
                             middle(lambda r: r["prepare_work"]["index_bytes"] + r["use_work"]["index_bytes"]),
                             middle(lambda r: r["peak_kib"]), middle(lambda r: r["peak_kib"] - r["start_kib"]), done[0]["output"]])
        table(["shape", "size", "way", "index", "plan", "check", "one", "hundred", "index bytes", "peak KiB", "of it for one use", "numbers in the answer"], rows)

    def work(self, family):
        print(f"### {family}: work of getting ready and one use, median over seeds\n")
        rows = []
        for shape, size, cases in self.regimes(family):
            for way in self.machine["ways"][family]:
                if found := self.counted(cases, way):
                    rows.append([shape, size, way, *(f"{found[name]:.0f}" for name in WORK)])
        table(["shape", "size", "way", *WORK], rows)

    def counted(self, cases, way):
        done = [r for case in cases if (r := self.records.get((case, way))) and r["status"] == "ok"]
        return done and {name: median(r["prepare_work"][name] + r["use_work"][name] for r in done) for name in WORK}

    def kind(self, cases, new, old, wins):
        """Which counts are lower, and if it pays off only later. This is not where the time goes: a
        cheaper test for 0 changes no count."""
        a, b = self.counted(cases, new), self.counted(cases, old)
        if not a or not b:
            return "-"
        out = []
        if a["multiplications"] + a["additions"] < b["multiplications"] + b["additions"]:
            out.append("arithmetic")
        if a["visited"] < b["visited"] or a["scanned"] < b["scanned"]:
            out.append("traversal")
        if wins and 1 not in wins:
            out.append("amortization")
        return ", ".join(out) or "none: the same work is done in a cheaper way"

    def decide(self, sound):
        """The decision table. The rules are in the manifest."""
        rules = self.manifest["criteria"]
        new, old = rules["compiler"]["new"], rules["compiler"]["old"]
        cheap = rules["compiler"]["cheap"]
        lists, simple, graph = rules["lists"]["new"], rules["lists"]["simple"], rules["direct"]["old"]
        there = self.machine["ways"]["product"]
        if gone := [way for way in (new, old, cheap, lists, *simple, graph) if way not in there]:
            print(f"### Decision table\n\nNo table: this run does not have {', '.join(f'`{way}`' for way in gone)}. Nothing is recommended for the compiler.\n")
            return
        rows, going = [], []
        for shape, size, cases in self.regimes("product"):
            uses = rules["uses"]
            faster = {n: self.compare(cases, new, old, n) for n in uses}
            wins = [n for n in uses if faster[n] == FASTER]
            for n in uses:
                fair = self.compare(cases, new, cheap, n)
                against = {way: self.compare(cases, lists, way, n) for way in simple}
                if not sound:
                    what = "nothing: the run has faults"
                elif n not in wins:
                    what = "leave the compiler as it is"
                elif fair == FASTER and all(v == FASTER for v in against.values()):
                    what = "lists in the compiler"
                    going.append(f"{shape} {size}")
                else:
                    what = "a simpler change: " + " or ".join(dict.fromkeys([cheap] * (fair != FASTER) + [way for way, v in against.items() if v != FASTER]))
                rows.append([shape, size, n, self.against(cases, new, old, n), self.against(cases, new, cheap, n), *against.values(), self.as_good(cases, lists, graph, n),
                             self.kind(cases, new, old, wins) if n in wins else "-", what])
        print("### Decision table\n")
        table(["shape", "size", "uses", f"`{new}` against `{old}`", f"`{new}` against `{cheap}`", *(f"`{lists}` against `{way}`" for way in simple), f"`{lists}` as good as `{graph}`",
               "what is counted less", "by the rule"], rows)
        print("The rule is only about lists. It does not ask if whole numbers are faster than the compiler, and `dense` is not the loop of the compiler.\n")
        print("Lists in the compiler: " + (", ".join(dict.fromkeys(going)) or "for no regime") + ".\n")

    def shown(self, family, some, title):
        """Two ways at a time, so that each step from one to the next has its own verdict."""
        there = self.machine["ways"][family]
        pairs = [pair for pair in some if all(way in there for way in pair)]
        print(f"### {title}\n")
        rows = [[shape, size, uses, *(self.against(cases, *pair, uses) for pair in pairs)]
                for shape, size, cases in self.regimes(family) for uses in self.manifest["criteria"]["uses"]]
        table(["shape", "size", "uses", *(f"`{new}` against `{old}`" for new, old in pairs)], rows)


def main(directory):
    manifest, machine, records, faults = read(directory)
    pilot = machine["pilot"]
    faults += complete(manifest, machine, records, pilot)
    if not pilot and manifest["frozen"] is not True:
        faults.append("the manifest of a full run has to be frozen")
    print("# Relations: " + ("a pilot, which decides nothing" if pilot else "the full run") + "\n")
    print(f"{machine['cpu']}, {machine['threads_of_the_machine']} threads of which {machine['threads_used']} was used, {machine['system']}, "
          f"{machine['toolchain']}, {'release' if machine['release_build'] else 'NOT a release'} build. Program {str(machine['program'])[:12]}.\n")
    ends = Counter(r["status"] for r in records.values())
    print(f"{len(records)} records: " + ", ".join(f"{n} {name}" for name, n in sorted(ends.items())) + ".")
    loads = [r["load"] for r in records.values() if r["load"] is not None]
    if loads:
        print(f"Load of the machine: {min(loads):.1f} to {max(loads):.1f}, median {median(loads):.1f}.")
    print(f"\n## Faults\n\n" + ("\n".join(f"- {fault}" for fault in faults) or "None.") + "\n")
    said = defaultdict(list)
    for (case, way), r in records.items():
        if r["status"] in ("refused", "timed_out"):
            said[way, r["status"], r["refusal"]["why"]].append(case)
        for why in r["left_out"]:
            said[way, "left out", why].append(case)
        if (r["checked"] or "accepted") != "accepted":
            said[way, "check", r["checked"]].append(case)
    print("## Refused, stopped or left out\n")
    print("\n".join(f"- `{way}`: {what} in {len(cases)}, such as {cases[0]}: {why}" for (way, what, why), cases in said.items()) or "Nothing.")
    run = Run(manifest, machine, records)
    print()
    for family in SHAPES:
        print(f"## {family}\n")
        run.times(family)
        run.split(family)
        run.work(family)
    print("## Decisions\n\nThe rules, as fixed in the manifest:\n")
    print("\n".join(f"{k}. {rule}" for k, rule in enumerate(manifest["criteria"]["rules"], 1)) + "\n")
    if pilot:
        print("**This is a pilot. The tables show that the rules can be used, and decide nothing.**\n")
    run.decide(not faults)
    for family in SHAPES:
        run.shown(family, manifest["criteria"]["shown"][family], f"{family}: the first way against the second")
    print("## Looked at after the run\n\nNo rule uses these ratios. The pairs were chosen when the times were known.\n")
    run.shown("product", LATER, "product: more pairs")
    return 1 if faults else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
