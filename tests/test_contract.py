import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import neural_v1 as neural
import predict


class ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline_bundle, cls.baseline_cuts = predict.load()
        cls.neural_state = neural.load_saved()

    def test_empty_input_returns_human(self):
        for bad in ("", "   ", "\n\t"):
            q_base, _ = predict.route(bad, self.baseline_bundle, self.baseline_cuts)
            q_nn, _ = neural.route_message(bad, self.neural_state)
            self.assertEqual(q_base, "HUMAN")
            self.assertEqual(q_nn, "HUMAN")

    def test_nonsense_input_returns_human(self):
        nonsense = "xqzvplmokn zzzqqqwww 998877665544"
        q_base, _ = predict.route(nonsense, self.baseline_bundle, self.baseline_cuts)
        q_nn, _ = neural.route_message(nonsense, self.neural_state)
        self.assertEqual(q_base, "HUMAN")
        self.assertEqual(q_nn, "HUMAN")

    def test_prediction_file_has_one_row_per_message(self):
        sample_rows = [
            {"id": "T1", "text": "my card was stolen and I see strange charges"},
            {"id": "T2", "text": ""},
            {"id": "T3", "text": "what is the transfer fee"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            in_csv = Path(tmp) / "in.csv"
            out_base = Path(tmp) / "base.csv"
            out_nn = Path(tmp) / "nn.csv"
            with in_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "text"])
                w.writeheader()
                w.writerows(sample_rows)

            predict.route_file(in_csv, out_base, self.baseline_bundle, self.baseline_cuts)
            neural.route_file(in_csv, out_nn, self.neural_state)

            for out_path in (out_base, out_nn):
                with out_path.open("r", encoding="utf-8", newline="") as f:
                    preds = list(csv.DictReader(f))
                self.assertEqual([r["id"] for r in preds], ["T1", "T2", "T3"])
                self.assertEqual(len(preds), len(sample_rows))

    def test_saved_model_reloads_and_matches(self):
        msg = "I lost my card and someone used it"
        b2, c2 = predict.load()
        n2 = neural.load_saved()

        self.assertEqual(
            predict.route(msg, self.baseline_bundle, self.baseline_cuts),
            predict.route(msg, b2, c2),
        )
        q1, p1 = neural.route_message(msg, self.neural_state)
        q2, p2 = neural.route_message(msg, n2)
        self.assertEqual(q1, q2)
        self.assertAlmostEqual(p1, p2, places=6)


if __name__ == "__main__":
    unittest.main()
