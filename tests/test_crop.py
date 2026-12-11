import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from crop_advisory.data import generate_dataset, CROPS, FEATURES
from crop_advisory.model import SoftmaxRegression
from crop_advisory.advisory import advise


class TestData(unittest.TestCase):
    def test_dataset_shape_and_labels(self):
        X, y = generate_dataset(n_per_crop=50, seed=1)
        self.assertEqual(X.shape, (50 * len(CROPS), len(FEATURES)))
        self.assertEqual(set(y), set(CROPS))

    def test_physical_ranges(self):
        X, _ = generate_dataset(n_per_crop=100, seed=1)
        self.assertTrue((X[:, 5] >= 3.5).all() and (X[:, 5] <= 9.5).all())
        self.assertTrue((X[:, 4] <= 100).all())
        self.assertTrue((X[:, 0:3] >= 0).all())

    def test_reproducible_with_seed(self):
        X1, y1 = generate_dataset(n_per_crop=10, seed=3)
        X2, y2 = generate_dataset(n_per_crop=10, seed=3)
        np.testing.assert_array_equal(X1, X2)
        self.assertEqual(y1, y2)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = generate_dataset(n_per_crop=200, seed=42)
        cls.model = SoftmaxRegression(epochs=300).fit(X, y)
        cls.X, cls.y = X, y

    def test_predicts_known_crops(self):
        preds = self.model.predict(self.X[:20])
        self.assertTrue(all(p in CROPS for p in preds))

    def test_probabilities_sum_to_one(self):
        proba = self.model.predict_proba(self.X[:5])
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_training_accuracy_reasonable(self):
        preds = self.model.predict(self.X)
        acc = np.mean([p == t for p, t in zip(preds, self.y)])
        self.assertGreater(acc, 0.75)

    def test_loss_decreases(self):
        hist = self.model.loss_history_
        self.assertLess(hist[-1], hist[0])

    def test_rice_like_input_recommends_rice(self):
        # Centre of the rice profile.
        x = [[80, 45, 40, 24, 82, 6.5, 220]]
        self.assertEqual(self.model.predict(x)[0], "rice")


class TestAdvisory(unittest.TestCase):
    def test_acidic_soil_flagged(self):
        notes = advise({"N": 80, "P": 45, "K": 40, "temperature": 24,
                        "humidity": 60, "ph": 5.0, "rainfall": 100})
        self.assertTrue(any("acidic" in n for n in notes))

    def test_low_nutrients_flagged(self):
        notes = advise({"N": 10, "P": 5, "K": 5, "temperature": 24,
                        "humidity": 60, "ph": 6.5, "rainfall": 100})
        text = " ".join(notes)
        self.assertIn("Nitrogen is low", text)
        self.assertIn("Phosphorus is low", text)
        self.assertIn("Potassium is low", text)


if __name__ == "__main__":
    unittest.main()
