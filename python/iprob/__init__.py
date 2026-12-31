"""Python client for the native iprob-tabular CLI. No fallback learner."""

import csv
import json
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def read_csv(path):
    """Return a list of records, preserving decimal spellings and missing cells."""
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames
        if not names or len(set(names)) != len(names):
            raise ValueError("missing or duplicate header")
        data = list(reader)
        if any(None in row or None in row.values() for row in data):
            raise ValueError("ragged CSV")
        return data


def _table(path, rows):
    if isinstance(rows, (str, os.PathLike)):
        return Path(rows)
    if hasattr(rows, "to_csv"):
        rows.to_csv(path, index=False)
        return path
    if isinstance(rows, dict):
        rows = [rows]
    rows = iter(rows)
    first = next(rows, None)
    if not first:
        raise ValueError("expected at least one non-empty record")
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    return path


def _call(*args):
    exe = os.environ.get("IPROB_TABULAR", "iprob-tabular")
    result = subprocess.run(
        [exe, *map(str, args)], check=False, text=True, capture_output=True
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"native exit {result.returncode}")
    return (
        result.stdout.rstrip() if args[0] == "describe" else json.loads(result.stdout)
    )


class Estimator:
    """Accept CSV paths, record sequences or DataFrames. Classes are strings."""

    def __init__(self, regression=False, **params):
        self.regression = regression
        self.params = params
        self._bytes = None

    def fit(self, data, target, *, validation=None):
        args = ["--regression"] if self.regression else []
        for key, value in self.params.items():
            if key not in {
                "depth",
                "min_leaf",
                "trees",
                "prior",
                "tolerance",
                "seed",
                "max_cells",
            }:
                raise ValueError(f"unknown parameter {key}")
            args.extend(["--" + key.replace("_", "-"), value])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = _table(root / "fit.csv", data)
            if validation is not None:
                args.extend(["--validation", _table(root / "valid.csv", validation)])
            file = root / "model.json"
            self.summary_ = _call("fit", train, target, file, *args)
            self._bytes = file.read_bytes()
            self.classes_ = self.summary_["classes"]
        return self

    def _model(self):
        if self._bytes is None:
            raise ValueError("fit or load a model first")
        return self._bytes

    def _apply(self, command, data, *args):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "model.json"
            file.write_bytes(self._model())
            return _call(command, file, _table(root / "data.csv", data), *args)

    def predict_exact(self, data):
        rows = self._apply("predict", data, "--exact")["predictions"]
        return [[Fraction(x) for x in row] for row in rows]

    def predict_proba(self, data):
        if self.regression:
            raise TypeError("regression returns a conditional mean")
        return self._apply("predict", data)["predictions"]

    def predict(self, data):
        if self.regression:
            return [float(row[0]) for row in self.predict_exact(data)]
        return [self.classes_[row.index(max(row))] for row in self.predict_exact(data)]

    def explain(self, data, index=0):
        return self._apply("explain", data, index)

    def describe(self, data, index=0):
        return self._apply("describe", data, index)

    def value_of_information(self, reference, field):
        """Expected accuracy gain of observing field under the reference population."""
        return Fraction(self._apply("value", reference, field)["gain"])

    def simplified(self, depth):
        """Pool leaf statistics at a shallower depth without retraining."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit.json"
            reduced = Path(tmp) / "small.json"
            self.save(path)
            _call("simplify", path, depth, reduced)
            return load(reduced)

    def event_program(self, data, label, index=0):
        """Finite experiment for the compiler after routing a single observation."""
        return self._apply("event", data, index, label)

    def representations(self):
        return json.loads(self._model())["model"]["trees"]

    def learning_history(self):
        return self.summary_["model"]["history"]

    def save(self, path):
        data = self._model()
        with open(path, "xb") as stream:
            stream.write(data)


def load(path):
    obj = Estimator()
    obj._bytes = Path(path).read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "model.json"
        model.write_bytes(obj._bytes)
        obj.summary_ = _call("inspect", model)
    obj.classes_ = obj.summary_["classes"]
    obj.regression = not obj.classes_
    return obj


def classifier(**params):
    return Estimator(False, **params)


def regressor(**params):
    return Estimator(True, **params)


def split(data, train, validation=0, *, group=None, time=None, seed=71):
    """Return zero-based index lists. Sizes count whole blocks, not percentages."""
    if time is not None and group is not None:
        raise ValueError("choose one split policy")
    mode = "time" if time is not None else "group" if group is not None else "shuffle"
    with tempfile.TemporaryDirectory() as tmp:
        path = _table(Path(tmp) / "data.csv", data)
        return _call("split", path, mode, time or group or "-", train, validation, seed)
