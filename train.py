"""Generate the synthetic dataset, train, evaluate on a held-out split.

Usage: python train.py
Writes data/crop_dataset.csv, models/crop_model.npz,
results/metrics.json (accuracy, macro-F1, per-class precision/recall,
confusion matrix) and prints a summary. README numbers come from here.
"""

import json
import os

import numpy as np

from crop_advisory.data import generate_dataset, save_csv, CROPS
from crop_advisory.model import SoftmaxRegression


def metrics(y_true, y_pred, classes):
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    per_class, f1s = {}, []
    for i, c in enumerate(classes):
        tp = cm[i, i]
        precision = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        recall = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        f1s.append(f1)
        per_class[c] = {"precision": round(float(precision), 4),
                        "recall": round(float(recall), 4),
                        "f1": round(float(f1), 4),
                        "support": int(cm[i, :].sum())}
    return {
        "accuracy": round(float(np.trace(cm) / cm.sum()), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }


def main():
    X, y = generate_dataset(n_per_crop=400, seed=42)
    rng = np.random.default_rng(7)
    order = rng.permutation(len(y))
    split = int(0.8 * len(y))
    train_idx, test_idx = order[:split], order[split:]
    X_train, y_train = X[train_idx], [y[i] for i in train_idx]
    X_test, y_test = X[test_idx], [y[i] for i in test_idx]

    model = SoftmaxRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    result = metrics(y_test, y_pred, sorted(CROPS))
    result.update({
        "dataset": "synthetic (see crop_advisory/data.py)",
        "n_samples": len(y), "n_train": len(y_train),
        "n_test": len(y_test), "crops": CROPS,
        "final_train_loss": round(model.loss_history_[-1], 4),
    })

    for d in ("data", "models", "results"):
        os.makedirs(d, exist_ok=True)
    save_csv("data/crop_dataset.csv", X, y)
    model.save("models/crop_model.npz")
    with open("results/metrics.json", "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps({k: result[k] for k in
                      ("accuracy", "macro_f1", "n_samples", "n_test",
                       "final_train_loss")}, indent=2))
    for crop, m in result["per_class"].items():
        print(f"{crop:10s} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} (n={m['support']})")


if __name__ == "__main__":
    main()
