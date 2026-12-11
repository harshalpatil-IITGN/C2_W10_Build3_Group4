import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import neural_plan as plan


class NeuralPlanTest(unittest.TestCase):
    def test_vocabulary_comes_only_from_supplied_training_rows(self):
        training = [{"text": "My card was stolen"}]
        vocab = plan.vocabulary(training)
        plan.encode("unseen validation term", vocab, False)
        self.assertEqual(vocab, plan.vocabulary(training))
        self.assertEqual(plan.encode("unseen", vocab, False), [1])

    def test_character_buckets_are_fixed_for_unseen_words(self):
        vocab = plan.vocabulary([{"text": "card"}])
        ids = plan.encode("unrecognised", vocab, True)
        self.assertEqual(ids, plan.encode("unrecognised", vocab, True))
        self.assertEqual(ids[0], 1)
        self.assertTrue(all(len(vocab) + 2 <= x < len(vocab) + 2 + plan.CHAR_BUCKETS for x in ids[1:]))

    def test_fraud_guard_and_oos_have_priority(self):
        rows = [{"id": "1", "text": "card charge"}]
        qprob = np.array([[0.21, 0.60, 0.19, 0, 0, 0, 0]])
        self.assertEqual(plan.decisions(rows, qprob, 0.5, 0.2, None), ["HUMAN"])
        self.assertEqual(plan.decisions(rows, qprob, 0.5, 0.2, 0.2), ["FRAUD"])
        self.assertEqual(plan.decisions(rows, qprob, 0.5, 0.2, 0.2, np.array([0.7])), ["HUMAN"])


if __name__ == "__main__":
    unittest.main()
