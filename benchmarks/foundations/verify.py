"""Run with the installed Python client from the workspace root."""

import json
import os
import subprocess
import sys
import tempfile
import warnings
from fractions import Fraction as Q
from pathlib import Path

import iprob

cli = os.environ.get("IPROB_TABULAR", "iprob-tabular")
compiler = Path("target/debug/examples/compile_representations")
base = Path(__file__).resolve().parent


def run(*args):
    return json.loads(subprocess.check_output(args))


def replay(root, query, expected):
    program = root / "event.json"
    program.write_text(json.dumps(query))
    result = run(compiler, "expression", program, "on")
    assert [Q(q) for q in result["answer"]["table"]["rows"][0]] == [
        1 - expected,
        expected,
    ]
    proof = root / "proof"
    proof.write_text(result["proof"])
    subprocess.run([compiler, "replay", proof], check=True, capture_output=True)
    lines = result["proof"].splitlines()
    last = json.loads(lines[-1])
    last["answer"]["table"]["rows"][0] = ["0", "0"]
    lines[-1] = json.dumps(last, separators=(",", ":"))
    proof.write_text("\n".join(lines) + "\n")
    assert subprocess.run(
        [compiler, "replay", proof], check=False, capture_output=True
    ).returncode


def check(root):
    subprocess.run([sys.executable, base / "fixture.py", root], check=True)
    rust = run("target/release/examples/cohort", root)
    data = root / "cohort.csv"
    rows = iprob.read_csv(data)
    report = iprob.split(
        data, group="person", time="day", boundaries=(72, 96), weight="count"
    )
    assert report == run(
        cli,
        "split-report",
        data,
        "shares",
        "0.6",
        "0.2",
        "--group",
        "person",
        "--time",
        "day",
        "--weight",
        "count",
    )
    assert report["stats"] == rust["stats"]
    assert sorted(
        i for name in ("train", "validation", "test", "excluded") for i in report[name]
    ) == list(range(len(rows)))
    for name, lo, hi in (("train", 0, 72), ("validation", 72, 96), ("test", 96, 120)):
        ids = sorted(report[name])
        assert ids == [
            i
            for i, x in enumerate(rows)
            if lo <= int(x["person"]) // 12 <= int(x["day"]) < hi
        ]
        assert iprob.read_csv(root / f"{name}.csv") == [
            {k: v for k, v in rows[i].items() if k not in ("person", "day")}
            for i in ids
        ]
    train, val, test = [
        root / f"{name}.csv" for name in ("train", "validation", "test")
    ]
    opts = {"weight": "count", "validation": val, "validation_weight": "count"}
    selected = iprob.classifier(depth=6).fit(train, "y", **opts)
    path = root / "selected.json"
    selected.save(path)
    loaded = iprob.load(path)
    direct = root / "cli.json"
    info = run(
        cli,
        "fit",
        train,
        "y",
        direct,
        "--depth",
        "6",
        "--weight",
        "count",
        "--validation",
        val,
        "--validation-weight",
        "count",
    )
    assert info == loaded.summary_ and direct.read_bytes() == path.read_bytes()
    depth = info["model"]["depth"]
    assert depth == rust["depth"]
    full = iprob.classifier(depth=6).fit(train, "y", weight="count")
    models = {"constant": full.simplified(0), "full": full, "selected": loaded}
    observed = iprob.read_csv(test)
    for name, model in models.items():
        with warnings.catch_warnings(record=True) as warn:
            warnings.simplefilter("always")
            ps = model.predict_exact(test)
            assert "unseen" in str(warn[0].message)
        loss = sum(
            int(x["count"]) * (p[1] - int(x["y"])) ** 2
            for x, p in zip(observed, ps, strict=True)
        ) / sum(int(x["count"]) for x in observed)
        assert loss * 2 == model.loss(test, weight="count") == Q(rust[name])
    pred = run(cli, "predict", direct, test, "--exact", "--diagnostics")
    assert len(pred["diagnostics"]) == rust["diagnostics"]
    assert pred["predictions"] == [[str(x) for x in pair] for pair in ps]
    assert (
        run(cli, "loss", direct, test, "--weight", "count")["loss"] == rust["selected"]
    )
    # Check membership and aggregate from original CSV, independently of stored routing.
    support = loaded.explain(test)["evidence"]["components"][0]
    source = iprob.read_csv(train)
    ids = [i for i, x in enumerate(source) if x["risk"] == observed[0]["risk"]]
    assert depth == 1 and support["rows"] == ids
    mass = sum(int(source[i]["count"]) for i in ids)
    successes = sum(int(source[i]["count"]) * int(source[i]["y"]) for i in ids)
    assert Q(support["mass"]) == mass and Q(successes, mass) == ps[0][1]
    assert loaded.describe(test) == rust["description"]
    u = {
        "classes": ["1", "0"],
        "actions": ["ignore", "act"],
        "values": [[-9, 0], [0, -1]],
    }
    utility = root / "utility.json"
    utility.write_text(json.dumps(u))
    for name, table in [("accuracy", None), ("custom", u)]:
        detail = loaded.value_of_information(
            test, "proxy", weight="count", utility=table, details=True
        )
        assert all(detail[k] == v for k, v in rust[name].items())
    assert (
        run(
            cli,
            "value",
            direct,
            test,
            "proxy",
            "--utility",
            utility,
            "--weight",
            "count",
            "--details",
        )
        == detail
    )
    query = loaded.event_program(test, "1")
    assert (
        query
        == run(cli, "event", direct, test, "0", "1")
        == json.loads((root / "rust-event.json").read_text())
    )
    replay(root, query, ps[0][1])
    # Flip only test labels and recompute the split and fit from scratch.
    for i in report["test"]:
        rows[i]["y"] = str(1 - int(rows[i]["y"]))
    again = iprob.split(
        rows, group="person", time="day", boundaries=(72, 96), weight="count"
    )
    assert report == again

    def subset(name):
        return [
            {k: v for k, v in rows[i].items() if k not in ("person", "day")}
            for i in sorted(again[name])
        ]

    repeated = iprob.classifier(depth=6).fit(
        subset("train"),
        "y",
        validation=subset("validation"),
        weight="count",
        validation_weight="count",
    )
    repeated.save(root / "repeat.json")
    assert path.read_bytes() == (root / "repeat.json").read_bytes()
    assert run(cli, "predict", base / "legacy.json", base / "legacy.csv") == json.loads(
        (base / "legacy-predictions.json").read_text()
    )
    rust["rows"] = len(rows)
    rust["positives"] = sum(int(row["y"]) for row in iprob.read_csv(data))
    rust["history"] = info["depths"]
    print(json.dumps(rust, indent=2))


with tempfile.TemporaryDirectory() as tmp:
    check(Path(tmp))
