"""Exercise the experimental representation compiler on actual fitted mixtures."""

import json
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

cli = Path("target/release/iprob-tabular")
compiler = Path("target/debug/examples/compile_representations")


def run(*args):
    return json.loads(subprocess.check_output(args))


def check(root):
    data = root / "train.csv"
    model = root / "fit.json"
    data.write_text(
        "x,z,y\n" + "".join(f"{i % 4},{i % 3},{'abc'[i % 3]}\n" for i in range(60))
    )
    run(cli, "fit", data, "y", model, "--trees", "4", "--min-leaf", "2")
    probs = run(cli, "predict", model, data, "--exact")["predictions"]
    program, proof = root / "expr.json", root / "record.txt"
    for label in "abc":
        query = run(cli, "event", model, data, "3", label)
        expected = Fraction(probs[3]["abc".index(label)])
        assert expected == Fraction(query["expected"])
        program.write_text(json.dumps(query))
        for mode in ("off", "on", "auto"):
            start = time.monotonic()
            result = run(compiler, "expression", program, mode)
            elapsed = time.monotonic() - start
            answer = result["answer"]["table"]["rows"][0]
            assert list(map(Fraction, answer)) == [1 - expected, expected]
            proof.write_text(result["proof"])
            subprocess.run(
                [compiler, "replay", proof], stdout=subprocess.DEVNULL, check=True
            )
            print(label, mode, expected, len(result["proof"]), round(elapsed * 1000, 2))
            if mode == "on":
                lines = proof.read_text().splitlines()
                payload = json.loads(lines[-1])
                payload["answer"]["table"]["rows"][0] = ["0", "0"]
                lines[-1] = json.dumps(payload, separators=(",", ":"))
                proof.write_text("\n".join(lines) + "\n")
                assert subprocess.run(
                    [compiler, "replay", proof], check=False, capture_output=True
                ).returncode
    # Malformed laws must be refused, not normalized by the verifier.
    query["expr"]["then"][0]["table"]["rows"][0][0] = "2"
    program.write_text(json.dumps(query))
    assert subprocess.run(
        [compiler, "expression", program, "on"], check=False, capture_output=True
    ).returncode


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory))
