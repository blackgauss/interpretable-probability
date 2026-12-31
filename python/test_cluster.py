"""Installed client checks including native replays and weighted assignments."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import iprob


class TestCluster(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"x": i % 6 + 100 * (i // 6), "y": 0, "w": f"{i + 1}/3"} for i in range(12)
        ]
        self.model = iprob.cluster(self.rows, k=3, weight="w")

    def test_schema_and_mass(self):
        m = self.model
        self.assertEqual(m.assignments(), [0] * 6 + [1] * 6)
        self.assertEqual(m.information(), [list(range(6)), list(range(6, 12))])
        self.assertEqual(m.summary()["mass"], ["7", "19"])
        self.assertEqual(m.predict([{"y": 0, "x": 102}]), [1])
        self.assertEqual(m.explain(0)["mass"], "1/3")
        with self.assertRaises(ValueError):
            m.predict([{"y": 0}])
        with self.assertRaises(ValueError):
            m.explain(12)
        with self.assertRaises(ValueError):
            iprob.cluster(self.rows, max_checks=1)

    def test_alternatives(self):
        m = self.model
        self.assertEqual(sum(Fraction(c["weight"]) for c in m.alternatives()), 1)
        self.assertTrue(m.hierarchy()["families"])
        self.assertTrue(m.explain_pair(0, 5)["same"])
        self.assertFalse(m.explain_pair(0, 6)["same"])
        flat = m.simplified()
        self.assertEqual(flat.assignments(), [0] * 12)
        self.assertEqual(
            flat.select(m.summary()["selected"]).assignments(), m.assignments()
        )
        updated = m.observe_pair(1, 9, same=True, reliability=1)
        self.assertEqual(updated.status, "updated")
        self.assertEqual(updated.assignments(), [0] * 12)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "clustering.json"
            updated.save(path)
            self.assertEqual(iprob.load_cluster(path).summary(), updated.summary())
            with self.assertRaises(FileExistsError):
                updated.save(path)


if __name__ == "__main__":
    unittest.main()
