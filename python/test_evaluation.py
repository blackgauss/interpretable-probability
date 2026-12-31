"""End-to-end tests against the installed CLI client."""

import tempfile
import unittest
from pathlib import Path

import iprob


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.data = [
            {
                "x": i % 4,
                "g": i // 4,
                "t": i // 4,
                "w": "1/2" if i % 2 else 1,
                "y": i % 4 >= 2,
            }
            for i in range(120)
        ]

    def test_replay(self):
        data = [{k: v for k, v in row.items() if k != "t"} for row in self.data]
        m, e = iprob.evaluate_representations(
            data, "y", weight="w", group="g", depth=3, folds=3, draws=100
        )
        self.assertEqual(e["selected"], 1)
        self.assertFalse(m.summary_["model"]["manual"])
        self.assertEqual(m.summary_["model"]["selected_depth"], 1)
        self.assertTrue(m.simplified(0).summary_["model"]["manual"])
        self.assertEqual(e["test_selected_minus_original"]["delta"], "0")
        self.assertEqual(e["candidates"][1]["validation_loss"], "0")
        self.assertEqual(iprob.replay_evaluation(data, m, e), e)
        for f in e["folds"]:
            self.assertFalse(
                {data[i]["g"] for i in f["train"]}
                & {data[i]["g"] for i in f["validation"]}
            )
        self.assertEqual(
            e["candidates"][1]["stability_first_two_fits"]["disagreement"], "0"
        )
        e["selected"] = 0
        with self.assertRaises(ValueError):
            iprob.replay_evaluation(data, m, e)

    def test_future(self):
        rows = self.data + [{"x": 0, "t": 25, "g": 1, "w": 1, "y": False}]

        def run():
            return iprob.evaluate_representations(
                rows,
                "y",
                weight="w",
                group="g",
                time="t",
                boundaries=[18, 24],
                min_leaf=1,
            )

        m, e = run()
        self.assertEqual(e["split"]["excluded"], [120])
        self.assertEqual(m.predict_exact([{"x": 3}])[0][1], 1)
        for i in e["split"]["test"]:
            rows[i]["y"] = not rows[i]["y"]
        n, f = run()
        self.assertEqual(m.summary_, n.summary_)
        self.assertEqual(e["folds"], f["folds"])
        self.assertNotEqual(
            e["candidates"][1]["test_loss"], f["candidates"][1]["test_loss"]
        )
        with self.assertRaises(ValueError):
            iprob.replay_evaluation(rows, m, e)

    def test_native_selection(self):
        data = [{"x": i / 10 + 50 * (i // 30), "y": (i * i) % 7} for i in range(60)]
        m = iprob.cluster(
            data, evaluate="guarded", folds=[list(range(j, 60, 3)) for j in range(3)]
        )
        e = m.evaluation()
        self.assertEqual(e["choices"]["guarded"], m.summary()["selected"])
        self.assertEqual(len(e["splits"]), 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evaluated.json"
            m.save(path)
            new = iprob.load_cluster(path)
            self.assertEqual(new.evaluation(), e)
            self.assertEqual(m.predict(data), m.assignments())
            self.assertEqual(new.predict(data), m.predict(data))
        with self.assertRaises(ValueError):
            iprob.cluster(data, evaluate="guarded", budget=10)
        with self.assertRaises(ValueError):
            iprob.cluster(data, folds=[[0], [1]])


if __name__ == "__main__":
    unittest.main()
