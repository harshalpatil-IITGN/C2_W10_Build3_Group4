import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from early_stopping import EarlyStopping


def run(losses, **kwargs):
    """Feed losses in order; return (epoch it stopped at or None, the stopper)."""
    stopper = EarlyStopping(**kwargs)
    for epoch, loss in enumerate(losses, start=1):
        if stopper.step(loss, epoch):
            return epoch, stopper
    return None, stopper


class EarlyStoppingTest(unittest.TestCase):
    def test_stops_after_patience_epochs_without_improvement(self):
        stopped, s = run([1.0, 0.8, 0.7, 0.71, 0.72, 0.73, 0.5], patience=3)
        self.assertEqual(stopped, 6)
        self.assertEqual(s.best_epoch, 3)
        self.assertAlmostEqual(s.best_loss, 0.7)

    def test_keeps_going_while_loss_improves(self):
        stopped, s = run([1.0, 0.9, 0.8, 0.7], patience=2)
        self.assertIsNone(stopped)
        self.assertEqual(s.best_epoch, 4)

    def test_improvement_resets_the_counter(self):
        stopped, _ = run([1.0, 1.1, 0.9, 1.0, 0.8, 0.9], patience=2)
        self.assertIsNone(stopped)

    def test_min_delta_ignores_tiny_gains(self):
        stopped, s = run([1.0, 0.9995, 0.999, 0.9985], patience=2, min_delta=0.01)
        self.assertEqual(stopped, 3)
        self.assertEqual(s.best_epoch, 1)

    def test_equal_loss_is_not_an_improvement(self):
        stopped, _ = run([0.5, 0.5, 0.5], patience=2)
        self.assertEqual(stopped, 3)

    def test_rejects_patience_below_one(self):
        with self.assertRaises(ValueError):
            EarlyStopping(patience=0)


if __name__ == "__main__":
    unittest.main()
