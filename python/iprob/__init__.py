"""Python client for the native iprob CLIs. No fallback learner."""

import csv
import json
import os
import subprocess
import tempfile
import warnings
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


def _call(*args, program="tabular"):
    exe = os.environ.get(f"IPROB_{program.upper()}", f"iprob-{program}")
    result = subprocess.run(
        [exe, *map(str, args)], check=False, text=True, capture_output=True
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"native exit {result.returncode}")
    if result.stderr.strip():
        warnings.warn(result.stderr.strip(), UserWarning, stacklevel=3)
    return (
        result.stdout.rstrip() if args[0] == "describe" else json.loads(result.stdout)
    )


class Estimator:
    """Accept CSV paths, record sequences or DataFrames. Classes are strings."""

    def __init__(self, regression=False, **params):
        self.regression = regression
        self.params = params
        self._bytes = None

    def fit(
        self, data, target, *, validation=None, weight=None, validation_weight=None
    ):
        args = ["--regression"] if self.regression else []
        if weight is not None:
            args.extend(["--weight", weight])
        if validation_weight is not None:
            args.extend(["--validation-weight", validation_weight])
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

    def _predict(self, data, strict, *, exact=False, diagnostics=False):
        args = []
        if strict:
            args.append("--strict")
        if exact:
            args.append("--exact")
        if diagnostics:
            args.append("--diagnostics")
        return self._apply("predict", data, *args)

    def diagnostics(self, data):
        """Unseen and missing cells, their source rows and fallback behavior."""
        return self._predict(data, False, exact=True, diagnostics=True)["diagnostics"]

    def predict_exact(self, data, *, strict=False):
        rows = self._predict(data, strict, exact=True)["predictions"]
        return [[Fraction(x) for x in row] for row in rows]

    def predict_proba(self, data, *, strict=False):
        if self.regression:
            raise TypeError("regression returns a conditional mean")
        return self._predict(data, strict)["predictions"]

    def predict(self, data, *, strict=False):
        rows = self.predict_exact(data, strict=strict)
        if self.regression:
            return [float(row[0]) for row in rows]
        return [self.classes_[row.index(max(row))] for row in rows]

    def explain(self, data, index=0):
        return self._apply("explain", data, index)

    def describe(self, data, index=0):
        return self._apply("describe", data, index)

    def loss(self, data, *, weight=None):
        """Exact held-out MSE or sum of class-coordinate Brier losses."""
        args = ["--weight", weight] if weight is not None else []
        return Fraction(self._apply("loss", data, *args)["loss"])

    def value_of_information(
        self,
        reference,
        field,
        *,
        utility=None,
        weight=None,
        details=False,
        metric="utility",
    ):
        """Gain over discarding the field under fitted laws. Utility is a dict with
        classes, actions and values (class rows by action columns). Defaults to
        accuracy. Brier reduction uses one coordinate for binary classification.
        With details=True returns both gains, action indices and conditional laws.
        """
        if metric not in ("utility", "brier"):
            raise ValueError("expected utility or brier")
        args = [field]
        if weight is not None:
            args.extend(["--weight", weight])
        if details:
            args.append("--details")
        with tempfile.TemporaryDirectory() as tmp:
            if utility is not None:
                path = Path(tmp) / "utility.json"
                table = dict(utility)
                if "values" not in table:
                    raise ValueError("utility requires values")
                table["values"] = [[str(x) for x in row] for row in table["values"]]
                path.write_text(json.dumps(table), encoding="utf8")
                args.extend(["--utility", path])
            result = self._apply("value", reference, *args)
        if details:
            return result
        return Fraction(result["gain" if metric == "utility" else "brier_reduction"])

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

    def learning_history(self, *, details=False):
        """Exact loss strings by default. Request details for decimal and selection marks."""
        if details:
            model = self.summary_["model"]
            return {
                "depths": self.summary_["depths"],
                **{
                    k: model[k]
                    for k in (
                        "best_loss",
                        "selected_depth",
                        "manual",
                        "depth",
                        "tolerance",
                    )
                },
            }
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


def split(
    data,
    train=None,
    validation=0,
    *,
    group=None,
    time=None,
    seed=71,
    shares=None,
    boundaries=None,
    weight=None,
    report=False,
):
    """Partition row indices. Integer sizes count blocks. For shares use
    shares=(0.6,0.2) or fractional train and validation. Numeric boundaries
    start validation and test, or just test with one cut. Combined group/time
    always reports excluded rows and realized sizes.
    """
    if sum(x is not None for x in (train, shares, boundaries)) != 1:
        raise ValueError("supply exactly one of train, shares or boundaries")
    if train is None and validation != 0:
        raise ValueError("specify validation within shares or boundaries")
    flags = ["--seed", seed]
    for key, val in [("--group", group), ("--time", time), ("--weight", weight)]:
        if val is not None:
            flags.extend([key, val])
    if boundaries is not None:
        if len(boundaries) not in (1, 2):
            raise ValueError("expected one or two boundaries")
        mode = "boundaries"
        train, validation = (
            boundaries[0],
            boundaries[1] if len(boundaries) == 2 else "-",
        )
    elif shares is not None:
        mode = "shares"
        train, validation = shares
    elif isinstance(train, int) and isinstance(validation, int):
        mode = "counts"
    else:
        if any(isinstance(x, int) and x != 0 for x in (train, validation)):
            raise ValueError("cannot mix counts and shares")
        mode = "shares"
    with tempfile.TemporaryDirectory() as tmp:
        path = _table(Path(tmp) / "data.csv", data)
        if (
            mode == "counts"
            and not report
            and weight is None
            and (group is None or time is None)
        ):
            kind = (
                "time"
                if time is not None
                else "group"
                if group is not None
                else "shuffle"
            )
            return _call(
                "split", path, kind, time or group or "-", train, validation, seed
            )
        result = _call("split-report", path, mode, train, validation, *flags)
        if report or weight is not None or (group is not None and time is not None):
            return result
        return {k: result[k] for k in ("train", "validation", "test")}


class Clustering:
    """A replayable native fit. Indices always refer to the fitting order."""

    def __init__(self, record, result):
        self._bytes = record
        self._result = result

    @property
    def status(self):
        return self._result["status"]

    def evaluation(self):
        """Original validation evidence. Later manual choices are separate."""
        from copy import deepcopy

        return deepcopy(self._result.get("evaluation"))

    def assignments(self):
        return self._result["assignments"].copy()

    def information(self):
        """Finite partition as lists of members, in first occurrence order."""
        groups = [[] for _ in range(self._result["groups"])]
        for i, g in enumerate(self.assignments()):
            groups[g].append(i)
        return groups

    def alternatives(self):
        """Return all proposals, including duplicate partitions under different metrics."""
        from copy import deepcopy

        return deepcopy(self._result["candidates"])

    def summary(self):
        return {
            k: v
            for k, v in self._result.items()
            if k not in ("assignments", "candidates", "predictions")
        }

    def describe(self):
        s = self.summary()
        return f"{s['selected']} ({self.status}) with {s['groups']} group(s), masses {s['mass']}. {s['reason']} {s['support']}"

    def _run(self, *options, query=None, change=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.json"
            model.write_bytes(self._bytes)
            args = ["inspect", model, *options]
            if query is not None:
                args.extend(["--test", _table(root / "test.csv", query)])
            if change:
                args.extend(["--save", root / "updated.json"])
            out = _call(*args, program="clustering")
            if change:
                return Clustering((root / "updated.json").read_bytes(), out)
            return out

    def predict(self, data):
        """Assign by the nearest training point, ties by earliest fit row."""
        return self._run(query=data)["predictions"]

    def hierarchy(self):
        """Native spanning forests and geometry, indexed by candidate family."""
        data = self._run("--details")
        return {k: data[k] for k in ("geometry", "families", "minimum")}

    def explain(self, i):
        return self._run("--row", i)["observation"]

    def explain_pair(self, i, j):
        return self._run("--pair", i, j)["pair"]

    def select(self, name):
        return self._run("--select", name, change=True)

    def simplified(self, name="trivial"):
        return self._run("--simplify", name, change=True)

    def observe_pair(self, i, j, *, same, reliability):
        """Return a new decision using external evidence. Same must be Boolean."""
        if not isinstance(same, bool):
            raise TypeError("same must be Boolean")
        return self._run(
            "--observe", i, j, "same" if same else "different", reliability, change=True
        )

    def save(self, path):
        with open(path, "xb") as stream:
            stream.write(self._bytes)


def cluster(
    data,
    *,
    weight=None,
    k=16,
    scales=8,
    max_checks=80_000_000,
    ridge=True,
    evaluate=None,
    folds=None,
    raw=False,
    budget=None,
):
    """Discover partitions of numeric columns in their supplied units."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "model.json"
        args = [
            "fit",
            _table(root / "input.csv", data),
            "--k",
            k,
            "--scales",
            scales,
            "--max-checks",
            max_checks,
            "--save",
            model,
        ]
        if weight is not None:
            args.extend(["--weight", weight])
        if not ridge:
            args.append("--no-ridge")
        if evaluate is not None:
            args.extend(["--evaluate", evaluate])
            if folds is not None:
                path = root / "folds.json"
                path.write_text(json.dumps(folds))
                args.extend(["--folds", path])
            if raw:
                args.append("--raw")
            if budget is not None:
                args.extend(["--budget", budget])
        elif raw or folds is not None or budget is not None:
            raise ValueError("supply evaluate to set evaluation options")
        result = _call(*args, program="clustering")
        return Clustering(model.read_bytes(), result)


def load_cluster(path):
    """Replay a saved clustering. Supply only trusted fit records."""
    record = Path(path).read_bytes()
    result = _call("inspect", path, program="clustering")
    return Clustering(record, result)


def evaluate_representations(data, target, **options):
    """Return the refitted tree and its native validation and test evidence."""
    for name in ["tolerance"]:
        if name in options:
            options[name] = str(options[name])
    if options.get("boundaries") is not None:
        options["boundaries"] = list(map(str, options["boundaries"]))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = root / "options.json"
        config.write_text(json.dumps(options, allow_nan=False))
        model = root / "tree.json"
        report = _call(
            "evaluate", _table(root / "data.csv", data), target, config, model
        )
        return load(model), report


def replay_evaluation(data, model, report):
    """Refit on the supplied original table and reject any evidence mismatch."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model.save(root / "model")
        (root / "report").write_text(json.dumps(report, allow_nan=False))
        return _call(
            "replay-evaluation",
            _table(root / "data.csv", data),
            root / "report",
            root / "model",
        )
