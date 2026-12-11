"""CLI: recommend a crop from soil/weather values.

Example:
  python recommend.py --N 80 --P 45 --K 40 --temperature 24 \
      --humidity 82 --ph 6.5 --rainfall 220
Trains on the synthetic dataset first if no saved model exists.
"""

import argparse
import os

from crop_advisory.advisory import advise
from crop_advisory.data import FEATURES
from crop_advisory.model import SoftmaxRegression

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models",
                          "crop_model.npz")


def load_or_train():
    if os.path.exists(MODEL_PATH):
        return SoftmaxRegression.load(MODEL_PATH)
    from crop_advisory.data import generate_dataset
    X, y = generate_dataset()
    model = SoftmaxRegression().fit(X, y)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for f in FEATURES:
        ap.add_argument(f"--{f}", type=float, required=True)
    args = ap.parse_args()
    features = {f: getattr(args, f) for f in FEATURES}

    model = load_or_train()
    proba = model.predict_proba([[features[f] for f in FEATURES]])[0]
    ranked = sorted(zip(model.classes_, proba), key=lambda t: -t[1])

    print("Top crop recommendations:")
    for crop, p in ranked[:3]:
        print(f"  {crop:10s} {p * 100:5.1f}%")
    print("\nSoil advisory:")
    for note in advise(features):
        print(f"  - {note}")
    print("\nNote: model trained on synthetic demo data; retrain on real "
          "soil-test data before farm use.")


if __name__ == "__main__":
    main()
