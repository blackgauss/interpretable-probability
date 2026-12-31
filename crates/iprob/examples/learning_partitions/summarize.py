#!/usr/bin/env python3
"""Tables and the decision gates from a run of `learning_partitions`.

    python3 summarize.py DIRECTORY

DIRECTORY is what `run` or `pilot` wrote. Nothing is taken from anywhere else, not even the
criteria, which are in its `manifest.json`. Only the standard library is used.

A cloud is one unit. Two ways are compared on the same clouds, and an interval comes from drawing
clouds again within each shape and size. A time is the median of seven rounds. A total is getting
ready and then 1 or 100 uses.

The exit code is 1 if a case is missing or there twice, if a file has changed, if a way broke or gave
a wrong answer, or if a proof was rejected. To be refused or stopped at a limit is not a fault, and is
listed. `verify` does every case again, which this does not.
"""

import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean as mean, median, stdev

FASTER, SLOWER, CLOSE = "faster", "slower", "not shown"
PASSED, FAILED, BLIND, UNKNOWN = "passed", "not passed", "blind", "unknown"


# ---------------------------------------------------------------- reading

def read(directory):
    """The files of a run, and what is wrong with them."""
    faults, sums = [], directory / "hashes.txt"
    if not sums.exists():
        faults.append("the run is not finished: there is no `hashes.txt`")
    else:
        listed = dict(reversed(line.split("  ", 1)) for line in sums.read_text().splitlines())
        there = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()} - {"hashes.txt"}
        faults += [f"`{name}` is in the sums and not there" for name in sorted(set(listed) - there)]
        faults += [f"`{name}` is not in the sums" for name in sorted(there - set(listed))]
        faults += [f"`{name}` has changed since the run" for name in sorted(there & set(listed))
                   if hashlib.sha256((directory / name).read_bytes()).hexdigest() != listed[name]]
    manifest, machine = (json.loads((directory / name).read_text()) for name in ("manifest.json", "machine.json"))
    records = {}
    for k, line in enumerate((directory / "records.jsonl").read_text().splitlines(), 1):
        try:
            record = json.loads(line)
            key = record["id"], record["way"]
        except (json.JSONDecodeError, KeyError):
            faults.append(f"line {k} of the records cannot be read")
            continue
        if key in records:
            faults.append(f"{key[0]}: {key[1]}: there twice")
        records[key] = record
    return manifest, machine, records, faults


def planned(manifest, pilot):
    """All cases, each with its family, shape and size, and the ways that it should have."""
    ways = manifest["ways"]
    out = {}
    for family, some in manifest["pilot" if pilot else "confirm"].items():
        first = some["seeds"]["from"]
        for shape in some["shapes"]:
            for size in some["sizes"]:
                for seed in range(first, first + some["seeds"]["count"]):
                    out[f"{family}/{shape}/n{size}/s{seed}"] = family, shape, size, ways.get(f"{family}/{shape}", ways[family])
    return out


def complete(manifest, cases, records):
    """What is missing, broken or wrong."""
    want = {(case, way) for case, (*_, ways) in cases.items() for way in ways}
    faults = [f"{case}: {way}: missing" for case, way in sorted(want - set(records))]
    faults += [f"{case}: {way}: this was not to be done" for case, way in sorted(set(records) - want)]
    sums = defaultdict(set)
    for (case, way), r in records.items():
        if r["status"] not in ("ok", "refused", "timed_out"):
            faults.append(f"{case}: {way}: {r['status']}: {(r['refusal'] or {}).get('why')}")
        if "rejected" in (r["checked"] or ""):
            faults.append(f"{case}: {way}: the proof was {r['checked']}")
        if case.startswith("cost/") and r["status"] == "ok" and any(len(r["times"].get(t, ())) != manifest["samples"] for t in ("prepare", "one")):
            faults.append(f"{case}: {way}: not {manifest['samples']} samples")
        if r["answer_sum"] and not case.startswith("cloud/"):
            sums[case].add(r["answer_sum"])
    return faults + [f"{case}: the ways do not agree" for case, all in sums.items() if len(all) > 1]


# ---------------------------------------------------------------- the page

def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    print()


def short(ns):
    for size, unit in ((1e9, "s"), (1e6, "ms"), (1e3, "us")):
        if ns >= size:
            return f"{ns / size:.3g} {unit}"
    return f"{ns:.0f} ns"


def some(names, most=6):
    names = list(names)
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


class Clouds:
    """What was learned. Every number is about whole clouds."""

    def __init__(self, manifest, cases, records):
        self.rules, self.records, self.manifest = manifest["criteria"]["learning"], records, manifest
        self.cases = {case: about for case, about in cases.items() if about[0] == "cloud"}

    def ok(self, case, way):
        r = self.records.get((case, way))
        return r if r and r["status"] == "ok" else None

    def groups(self, case):
        """The true number of groups, or `None` if no way got to an end."""
        return next((r["counts"]["true_groups"] for way in self.cases[case][3] if (r := self.ok(case, way)) and "true_groups" in r["counts"]), None)

    def part(self, name):
        """Clouds with at least two groups: all, those with a number of groups that was not in training, or
        those of shapes that were not."""
        trained, shapes = self.rules["groups_in_training"], self.manifest["train"]["cloud"]["shapes"]
        holds = {"all": lambda case: True, "other numbers of groups": lambda case: self.groups(case) not in trained,
                 "other shapes": lambda case: self.cases[case][1] not in shapes}[name]
        return [case for case in self.cases if (self.groups(case) or 0) > 1 and holds(case)]

    def differences(self, clouds, new, old, metric="ari"):
        """New minus old for each cloud, by shape and size, and the clouds where one of them has nothing."""
        out, gone = defaultdict(list), [case for case in self.cases if self.groups(case) is None]
        for case in clouds:
            a, b = self.ok(case, new), self.ok(case, old)
            if a and b and metric in a["metrics"] and metric in b["metrics"]:
                out[self.cases[case][1:3]].append(a["metrics"][metric] - b["metrics"][metric])
            else:
                gone.append(case)
        return dict(out), gone

    def interval(self, parts):
        """The mean over shapes and sizes, each with the same weight, and an interval with 95% of the means if
        clouds are drawn again. The draws are the same each time."""
        draw, lists = random.Random(1), list(parts.values())
        again = sorted(sum(sum(draw.choices(one, k=len(one))) / len(one) for one in lists) / len(lists) for _ in range(self.rules["draws"]))
        cut = len(again) // 40
        return mean(map(mean, lists)), again[cut], again[-1 - cut]

    def against(self, clouds, new, old):
        """The verdict on one pair of ways, and what it rests on."""
        parts, gone = self.differences(clouds, new, old)
        if not parts:
            return UNKNOWN, "no cloud has both"
        at, low, high = self.interval(parts)
        all = [d for one in parts.values() for d in one]
        said = f"{at:+.3f} ({low:+.3f} to {high:+.3f}), {len(all)} clouds: {sum(d > 0 for d in all)} better, {sum(d < 0 for d in all)} worse"
        if gone:
            return UNKNOWN, f"{said}; {len(gone)} clouds have no result, such as {gone[0]}"
        if low > 0 and at >= self.rules["least_gain"]:
            return PASSED, said
        # it could be as large as what matters, and could be nothing
        if low <= 0 and high > self.rules["matters"]:
            return BLIND, said
        return FAILED, said

    def needed(self, clouds, new, old):
        """How many clouds show a gain that matters in 4 of 5 runs, if they vary as these did."""
        all = [d for one in self.differences(clouds, new, old)[0].values() for d in one]
        if len(all) < 2:
            return "-"
        return max(2, math.ceil(7.85 * (stdev(all) / self.rules["matters"]) ** 2))

    def split(self, way):
        """How often a cloud with one group is split."""
        clouds = [case for case in self.cases if self.groups(case) == 1]
        done = [r["counts"]["groups"] > 1 for case in clouds if (r := self.ok(case, way)) and "groups" in r["counts"]]
        if not done or len(done) < len(clouds):
            return UNKNOWN, f"{len(done)} of {len(clouds)} clouds with one group have a result"
        share, n = sum(done) / len(done), len(done)
        # the upper end of the 95% interval of Wilson
        z = 1.96
        high = (share + z * z / 2 / n + z * math.sqrt(share * (1 - share) / n + z * z / 4 / n / n)) / (1 + z * z / n)
        said = f"{sum(done)} of {n} split, up to {high:.2f} is possible"
        if share > self.rules["split_at_most"]:
            return FAILED, said
        return (PASSED if high <= self.rules["split_blind_above"] else BLIND), said

    def gate(self, name):
        """One gate of the manifest. All its lines have to pass."""
        gate, rows = self.rules["gates"][name], []
        for part in gate["parts"]:
            clouds = self.part(part)
            for old in gate["rivals"]:
                rows.append((f"`{gate['new']}` against `{old}`, {part}", *self.against(clouds, gate["new"], old), self.needed(clouds, gate["new"], old)))
        if gate.get("one_group"):
            rows.append((f"`{gate['new']}` on clouds with one group", *self.split(gate["new"]), "-"))
        if least := gate.get("could_help_at_least"):
            # a revision can only be shown to help where a better candidate was there to be found
            parts, _ = self.differences(self.part("all"), gate["new"], gate["rivals"][0], "best_ari")
            could = sum(d > self.rules["least_gain"] for one in parts.values() for d in one)
            rows.append((f"clouds where `{gate['new']}` has a better candidate than `{gate['rivals'][0]}`", PASSED if could >= least else BLIND, f"{could}, and at least {least} are needed", "-"))
        found = {row[1] for row in rows}
        return next((v for v in (UNKNOWN, FAILED, BLIND) if v in found), PASSED), rows

    def show(self):
        if not self.cases:
            return
        print("## Clouds\n\nThe mean over clouds. ARI, regret and errors are for clouds with at least two groups.\n")
        ways, rows = self.manifest["ways"]["cloud"], []
        for way in ways:
            many = [r for case in self.part("all") if (r := self.ok(case, way))]
            every = [r for case in self.cases if (r := self.ok(case, way))]
            number = lambda all, kind, name, pick=float: f"{mean(found):.3f}" if (found := [pick(r[kind][name]) for r in all if name in r[kind]]) else "-"
            weights = Counter(r["weights"] or "none" for r in every)
            rows.append([way, f"{len(every)} of {len(self.cases)}", number(many, "metrics", "ari"), number(many, "metrics", "best_ari"), number(many, "metrics", "regret"),
                         number(many, "metrics", "count_error", abs), self.split(way)[1], number(every, "metrics", "expected_loss"), number(every, "metrics", "loss"),
                         number(every, "counts", "joins_undone"), number(every, "metrics", "ari_gain_of_undone"), some(weights)])
        table(["way", "clouds", "ARI", "best candidate", "regret", "error of the count, without sign", "one group", "expected loss", "loss", "joins undone", "ARI gained by that", "weights"], rows)
        print("### ARI by shape\n")
        places = sorted({about[1:3] for about in self.cases.values()}, key=lambda p: (self.manifest["ways"] and p))
        cell = lambda way, place: f"{mean(found):.3f}" if (found := [r["metrics"]["ari"] for case, about in self.cases.items() if about[1:3] == place and (r := self.ok(case, way)) and "ari" in r["metrics"]]) else "-"
        table(["shape", "points", *ways], [[*place, *(cell(way, place) for way in ways)] for place in places])
        print("### Candidates, median over clouds\n")
        names = ("histories", "proposed", "unique", "scored", "retained")
        middle = lambda way, name: f"{median(found):.0f}" if (found := [r["counts"][name] for case in self.cases if (r := self.ok(case, way)) and name in r["counts"]]) else "-"
        peak = lambda way: f"{max(found)}" if (found := [r["peak_kib"] for case in self.cases if (r := self.ok(case, way)) and r["peak_kib"]]) else "-"
        table(["way", *names, "largest peak KiB"], [[way, *(middle(way, name) for name in names), peak(way)] for way in ways])


class Cost:
    """What a way takes. A regime is one shape and one size, with all its seeds."""

    def __init__(self, manifest, cases, records):
        self.rules, self.records, self.manifest = manifest["criteria"]["cost"], records, manifest
        self.regimes = defaultdict(list)
        for case, (family, shape, size, _) in cases.items():
            if family == "cost":
                self.regimes[shape, size].append(case)

    def ways(self, shape):
        return self.manifest["ways"].get(f"cost/{shape}", self.manifest["ways"]["cost"])

    def total(self, case, way, uses, proven):
        """The total of each round. What was stopped has the time after which it was, so that is the least."""
        r = self.records.get((case, way))
        if not r or r["status"] != "ok":
            return None
        t, n = r["times"], self.manifest["samples"]
        needs = (["prepare", "prove", "check"] if uses == 1 else ["prepare", "plan", "hundred", "proofs"]) if proven else ["prepare", "one" if uses == 1 else "hundred"] + ["plan"] * ("plan" in t)
        if any(name not in ("hundred", "proofs") and len(t.get(name, ())) != n for name in needs):
            return None
        stop = self.rules["stopped_after_ns"]
        if any(len(t.get(name, ())) != n for name in needs):
            return [stop] * n, True
        return [sum(parts) for parts in zip(*(t[name] for name in needs))], False

    def seed(self, new, old):
        """The verdict for one seed. Rounds are taken two and two, as they were next to each other."""
        if new[1] and old[1]:
            return CLOSE
        ratio, least = Fraction(median(new[0])) / Fraction(median(old[0])), Fraction(self.rules["faster_if_at_most"])
        if ratio <= least and sum(a < b for a, b in zip(new[0], old[0])) >= self.rules["rounds_won_at_least"] and not new[1]:
            return FASTER
        if ratio >= 1 / least and sum(a > b for a, b in zip(new[0], old[0])) >= self.rules["rounds_won_at_least"] and not old[1]:
            return SLOWER
        return CLOSE

    def against(self, cases, new, old, uses, proven):
        pairs = [(self.total(case, new, uses, proven), self.total(case, old, uses, False)) for case in cases]
        if any(a is None or b is None for a, b in pairs):
            return UNKNOWN, None
        found = Counter(self.seed(a, b) for a, b in pairs)
        ratio = float(median(Fraction(median(a[0])) / Fraction(median(b[0])) for a, b in pairs))
        return next((v for v in (FASTER, SLOWER) if found[v] == len(pairs)), CLOSE), ratio

    def gate(self, name):
        """For each regime and number of uses, whether the new way is faster than every rival in every seed."""
        gate, rows, won = self.rules["gates"][name], [], []
        for (shape, size), cases in self.regimes.items():
            if gate["new"] not in self.ways(shape):
                continue
            for uses in self.rules["uses"]:
                found = {old: self.against(cases, gate["new"], old, uses, gate["with_proofs"]) for old in gate["rivals"]}
                known = {old: v for old, v in found.items() if v[1] is not None}
                fell = any("blocks: " in why for case in cases for why in (self.records.get((case, gate["new"])) or {"left_out": []})["left_out"])
                if fell:
                    verdict = "no: the blocks were refused"
                elif gate["must_have"] not in known:
                    verdict = UNKNOWN
                elif all(v[0] == FASTER for v in known.values()):
                    verdict = "yes"
                    won.append(f"{shape} {size}, {uses} use{'s' * (uses != 1)}")
                else:
                    verdict = "no"
                strongest = max(known, key=lambda old: known[old][1]) if known else "-"
                cell = lambda v: v[0] if v[1] is None else f"{v[0]}, {v[1]:.3g}"
                rows.append([shape, size, uses, *(cell(found[old]) for old in gate["rivals"]), strongest, verdict])
        return won, rows

    def show(self):
        if not self.regimes:
            return
        print("## Cost\n")
        for uses in self.rules["uses"]:
            for proven in (False, True):
                ways = [way for way in self.manifest["ways"]["cost"] + ["generated", "generated, indexed"] if not proven or "compiler" in way]
                print(f"### Getting ready and {uses} use{'s' * (uses != 1)}{', with all proofs and their checks' * proven}\n\nThe median over seeds, and the fastest and slowest round of all. `>` was stopped.\n")

                def cell(cases, way):
                    found = [self.total(case, way, uses, proven) for case in cases]
                    if None in found:
                        ends = Counter((self.records.get((case, way)) or {"status": "-"})["status"] for case in cases)
                        return "-" if set(ends) == {"-"} else "no check" if set(ends) == {"ok"} else some(f"{n} {name}" for name, n in ends.items())
                    every = [t for one, _ in found for t in one]
                    return (">" * any(stopped for _, stopped in found)) + f"{short(median(median(t) for t, _ in found))} ({short(min(every))} to {short(max(every))})"
                table(["shape", "points", *ways], [[shape, size, *(cell(cases, way) for way in ways)] for (shape, size), cases in self.regimes.items()])
        print("### Each part, the median over seeds and rounds\n")
        rows, parts = [], self.manifest["times"]
        for (shape, size), cases in self.regimes.items():
            for way in self.ways(shape):
                done = [r for case in cases if (r := self.records.get((case, way))) and r["status"] == "ok"]
                if not done:
                    continue
                time = lambda name: short(median(all)) if (all := [t for r in done for t in r["times"].get(name, ())]) else "-"
                count = lambda name: f"{median(all):.0f}" if (all := [r["counts"][name] for r in done if name in r["counts"]]) else "-"
                more = [r["peak_kib"] - r["start_kib"] for r in done if r["peak_kib"] and r["start_kib"]]
                rows.append([shape, size, way, *map(time, parts), *map(count, ("proposed", "scored", "retained", "multiplications", "additions", "longest_bits", "output")),
                             max((r["peak_kib"] or 0) for r in done), f"{median(more):.0f}" if more else "-"])
        table(["shape", "points", "way", *parts, "proposed", "scored", "retained", "products", "sums", "longest number, bits", "numbers in all answers", "largest peak KiB", "of it for one use"], rows)


def correctness(cases, records, faults):
    """The first gate. What was stopped is not known to be right."""
    ends = Counter(r["status"] for r in records.values())
    rows = []
    for family in ("observed", "cost"):
        mine = {key: r for key, r in records.items() if cases.get(key[0], ("",))[0] == family}
        compared = sum(r["compared_with"] is not None and r["status"] == "ok" for r in mine.values())
        proofs = Counter("not checked" if r["checked"] != "accepted" else "accepted for the first questions" if any(why.startswith("check: ") for why in r["left_out"]) else "accepted" for r in mine.values() if r["checked"])
        stopped = [f"{case}: {way}" for (case, way), r in mine.items() if r["status"] in ("timed_out", "refused")]
        rows.append([family, len(mine), compared, some(f"{n} {name}" for name, n in proofs.items()) or "-", f"{len(stopped)}{': ' * bool(stopped)}{some(stopped, 3)}"])
    verdict = FAILED if faults else UNKNOWN if ends["timed_out"] or any(row[4] != "0" for row in rows) else PASSED
    return verdict, rows


def main(directory):
    manifest, machine, records, faults = read(directory)
    pilot = machine["pilot"]
    cases = planned(manifest, pilot)
    faults += complete(manifest, cases, records)
    if not pilot and (manifest["frozen"] is not True or manifest["open"]):
        faults.append("the manifest of a full run has to be frozen, with nothing open")
    print("# Learning partitions: " + ("a pilot, which decides nothing" if pilot else "the full run") + "\n")
    revision = "no known revision" if machine["revision"] is None else f"revision {machine['revision'][:12]} with {machine['changed_since_the_revision']} changed files"
    print(f"{machine['cpu']}, {machine['threads_of_the_machine']} threads of which {machine['threads_used']} was used, {machine['system']}, {machine['toolchain']}, "
          f"{'release' if machine['release_build'] else 'NOT a release'} build, {revision}, program {str(machine['program'])[:12]}.\n")
    ends = Counter(r["status"] for r in records.values())
    print(f"{len(records)} records: {some(f'{n} {name}' for name, n in sorted(ends.items()))}.")
    if loads := [r["load"] for r in records.values() if r["load"] is not None]:
        print(f"Load of the machine: {min(loads):.1f} to {max(loads):.1f}, median {median(loads):.1f}.")
    print("\n## Faults\n\n" + ("\n".join(f"- {fault}" for fault in faults) or "None.") + "\n")
    said = defaultdict(list)
    for (case, way), r in records.items():
        if r["status"] in ("refused", "timed_out"):
            said[way, r["status"], r["refusal"]["why"]].append(case)
        for why in r["left_out"]:
            # the two states are others in each case
            said[way, "left out", re.sub(r"\b\d+ and \d+\b", "K and L", why)].append(case)
        if (r["checked"] or "accepted") != "accepted":
            said[way, "check", r["checked"]].append(case)
    print("## Refused, stopped or left out\n")
    print("\n".join(f"- `{way}`: {what} in {len(all)}, such as {all[0]}: {why}" for (way, what, why), all in said.items()) or "Nothing.")
    print()
    clouds, cost = Clouds(manifest, cases, records), Cost(manifest, cases, records)
    clouds.show()
    cost.show()

    rules = manifest["criteria"]
    print("## Decision gates\n\nThe rules, as fixed in the manifest:\n")
    print("\n".join(f"{k}. {rule}" for k, rule in enumerate(rules["rules"], 1)) + "\n")
    if pilot:
        print("**This is a pilot. The tables show that the rules can be used, and decide nothing.**\n")
    verdict, rows = correctness(cases, records, faults)
    found = {"correctness": verdict}
    print(f"### Correctness: {verdict}\n")
    table(["family", "records", "equal to another way", "proofs", "no answer"], rows)
    for name in rules["learning"]["gates"]:
        found[name], rows = clouds.gate(name) if clouds.cases else (UNKNOWN, [])
        print(f"### Learning, `{name}`: {found[name]}\n")
        table(["what", "verdict", "ARI gained, with an interval of 95% over clouds", f"clouds needed to see {rules['learning']['matters']}"], rows)
    for name, gate in rules["cost"]["gates"].items():
        won, rows = cost.gate(name)
        found[name] = PASSED if won else FAILED if rows else UNKNOWN
        print(f"### Cost, `{name}`: {found[name]}{' for ' * bool(won)}{some(won, 50)}\n\nThe total of `{gate['new']}`{', with proofs,' * gate['with_proofs']} against each other way, and how many times as long it takes, as the median over seeds.\n")
        table(["shape", "points", "uses", *(f"against `{old}`" for old in gate["rivals"]), "strongest", "faster than all"], rows)
    print("### Placement\n\nEach line stands alone. Nothing is moved because something else passed.\n")
    lines = []
    for one in rules["placement"]:
        needs = {name: found[name] for name in one["needs"]}
        go = not pilot and not faults and all(v == PASSED for v in needs.values())
        lines.append([one["what"], one["where"], some(f"{name}: {v}" for name, v in needs.items()), one.get("also", "-"), "nothing: a pilot" if pilot else "nothing: the run has faults" if faults else "propose it" if go else "leave it in the example"])
    table(["what", "where it would go", "gates", "also needed, and not decided here", "decision"], lines)
    return 1 if faults else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
