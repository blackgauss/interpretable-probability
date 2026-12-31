"""Capture on the base revision and verify on a candidate build."""

import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent / "baseline"
target = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "target"


def run(exe, *args):
    return subprocess.check_output([target / exe, *map(str, args)])


def check(name, blob):
    p = out / name
    if "--capture" in sys.argv:
        p.write_bytes(blob)
    else:
        assert p.read_bytes() == blob, name


with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    x = p / "x"
    t = p / "t"
    x.write_text(
        "x,w\n" + "".join(f"{i % 6 + 100 * (i // 6)},{i + 1}/3\n" for i in range(12))
    )
    t.write_text("x,y\n" + "".join(f"{i},{i // 6}\n" for i in range(12)))
    c = "release/iprob-clustering"
    b = "release/iprob-tabular"
    m = p / "tree"
    check(
        "cluster.json",
        run(c, "fit", x, "--weight", "w", "--k", 3, "--save", p / "cluster"),
    )
    check("cluster.model", (p / "cluster").read_bytes())
    check("inspect.json", run(c, "inspect", out / "cluster.model", "--test", x))
    check("tree.json", run(b, "fit", t, "y", m, "--min-leaf", 1))
    check("tree.model", m.read_bytes())
    check("predict.json", run(b, "predict", out / "tree.model", t, "--exact"))
    check("loss.json", run(b, "loss", m, t))
    check("event.json", run(b, "event", m, t, 1, "0"))
    compiler = "debug/examples/compile_representations"
    v = json.loads(run(compiler, "expression", out / "event.json", "on"))
    check("proof.txt", v["proof"].encode())
    run(compiler, "replay", out / "proof.txt")
    print(v["answer"])
    for args in [
        (c, "fit", x, "--weight", "w", "--k", 3),
        (b, "predict", m, t, "--exact"),
    ]:
        ts = []
        for _ in range(15):
            start = time.perf_counter()
            run(*args)
            ts.append((time.perf_counter() - start) * 1000)
        print(args[0], statistics.median(ts))
