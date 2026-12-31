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

    def test_decisions(self):
        data = [
            {"x": x, "copy": x, "n": w, "y": i}
            for x, counts in enumerate([[49, 1], [43, 7]])
            for i, w in enumerate(counts)
        ]
        model = iprob.classifier().fit(
            data, "y", weight="n", validation=data, validation_weight="n"
        )
        u = {
            "classes": ["1", "0"],
            "actions": ["ignore", "act"],
            "values": [[-9, 0], [0, -1]],
        }

        def gain(**opts):
            return model.value_of_information(data, "copy", weight="n", **opts)

        self.assertEqual(gain(), 0)
        self.assertEqual(gain(metric="brier"), Fraction(9, 2500))
        self.assertEqual(gain(utility=u), Fraction(1, 5))
        details = gain(utility=u, details=True)
        self.assertFalse(details["used_in_splits"])
        self.assertTrue(details["laws_differ"])
        self.assertTrue(details["improves_decision"])
        self.assertEqual(details["optimal_actions"], [0])
        self.assertEqual(model.learning_history(details=True)["selected_depth"], 1)
        for invalid in [
            {"classes": ["0", "0"]},
            {"values": [[0], [1]]},
            {"actions": ["a", "a"]},
        ]:
            with self.assertRaises(ValueError):
                gain(utility=u | invalid)
        self.assertEqual(model.loss(data, weight="n"), Fraction(14, 100))
        with self.assertRaises(ValueError):
            iprob.classifier().fit(data, "y", weight="y")

    def test_unknown(self):
        model = iprob.classifier(min_leaf=1).fit(
            [{"app": "x", "y": 0}, {"app": "y", "y": 1}], "y"
        )
        row = {"app": "z"}
        with self.assertWarnsRegex(UserWarning, "unseen"):
            self.assertEqual(model.predict(row), ["1"])
        with self.assertWarns(UserWarning):
            self.assertEqual(model.diagnostics(row)[0]["field"], "app")
        with self.assertRaises(ValueError):
            model.predict(row, strict=True)
        self.assertIn("app is not x", model.describe(row))

    def test_splits(self):
        data = [{"g": x, "t": i} for i, x in enumerate("aabbacddae")]
        kw = {"group": "g", "time": "t"}
        result = iprob.split(data, 0.4, 0.3, **kw)
        self.assertEqual(result, iprob.split(data, boundaries=(4, 7), **kw))
        self.assertEqual(result["excluded"], [4, 7, 8])
        self.assertEqual(result["test"], [9])
        with self.assertRaises(ValueError):
            iprob.split(data, 1, 0.2, **kw)

    def test_bad_schema(self):
        with self.assertRaises(ValueError):
            iprob.classifier().fit([{"a": "a"}], "label")


if __name__ == "__main__":
    unittest.main()
