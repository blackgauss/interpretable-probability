"""Run against a fresh install with the CLI on PATH."""

import functools
import operator
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import iprob


class TestClient(unittest.TestCase):
    def test_classifier(self):
        train = [{"x": i, "label": name} for i, name in enumerate(["a", "b", "c"])]
        model = iprob.classifier(min_leaf=1).fit(train, "label")
        self.assertEqual(model.predict(train), ["a", "b", "c"])
        self.assertEqual(model.predict_proba(train)[1], [1 / 6, 2 / 3, 1 / 6])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            again = iprob.load(path)
            self.assertEqual(again.predict_exact(train), model.predict_exact(train))
            self.assertEqual(
                again.explain(train, 1)["evidence"]["prediction"], ["1/6", "2/3", "1/6"]
            )
            with self.assertRaises(FileExistsError):
                again.save(path)

    def test_regression(self):
        model = iprob.regressor().fit([{"x": 1, "y": 0.1}, {"x": 1, "y": 0.3}], "y")
        self.assertEqual(model.predict_exact({"x": 2}), [[Fraction(1, 5)]])
        with self.assertRaises(TypeError):
            model.predict_proba({"x": 1})

    def test_value(self):
        data = [{"x": i, "y": i} for i in range(2)]
        fit = iprob.classifier(min_leaf=1).fit(data, "y")
        self.assertIn("excluded 1", fit.describe(data))
        self.assertEqual(fit.value_of_information(data, "x"), Fraction(1, 2))
        self.assertEqual(fit.simplified(0).value_of_information(data, "x"), 0)
        self.assertEqual(fit.event_program(data, "1", 1)["expected"], "1")

    def test_grouping(self):
        data = [{"id": i // 2} for i in range(8)]
        parts = iprob.split(data, 2, 1, group="id")
        self.assertEqual(
            sorted(functools.reduce(operator.iadd, parts.values(), [])), list(range(8))
        )
        self.assertEqual(len({data[i]["id"] for i in parts["train"]}), 2)

    def test_bad_schema(self):
        with self.assertRaises(ValueError):
            iprob.classifier().fit([{"a": "a"}], "label")


if __name__ == "__main__":
    unittest.main()
