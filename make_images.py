"""Generate README images from actual training results.

Run train.py first. Usage: python make_images.py
Writes docs/images/*.png from results/metrics.json + the saved model.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from crop_advisory.data import FEATURES, generate_dataset
from crop_advisory.model import SoftmaxRegression

OUT = os.path.join(os.path.dirname(__file__), "docs", "images")
os.makedirs(OUT, exist_ok=True)


def confusion_matrix():
    with open("results/metrics.json") as fh:
        m = json.load(fh)
    cm = np.array(m["confusion_matrix"])
    classes = m["classes"]
    fig, ax = plt.subplots(figsize=(8, 6.4))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=40, ha="left")
    ax.set_yticklabels(classes)
    ax.set_xlabel("predicted crop")
    ax.set_ylabel("actual crop")
    thresh = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    fontsize=9,
                    color="white" if cm[i, j] > thresh else "#333")
    ax.set_title(f"Confusion matrix, held-out test split "
                 f"(n={m['n_test']}, accuracy {m['accuracy']:.1%})\n"
                 "synthetic dataset - see README")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=160)
    plt.close(fig)


def feature_importance():
    model = SoftmaxRegression.load("models/crop_model.npz")
    importance = np.abs(model.W_).mean(axis=1)
    order = np.argsort(importance)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh([FEATURES[i] for i in order], importance[order],
            color="#2e7d32")
    ax.set_xlabel("mean |weight| across crop classes (standardised "
                  "features)")
    ax.set_title("Feature importance of the trained softmax model")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=160)
    plt.close(fig)


def crop_profiles():
    X, y = generate_dataset(n_per_crop=400, seed=42)
    crops = sorted(set(y))
    rain = FEATURES.index("rainfall")
    hum = FEATURES.index("humidity")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for crop in crops:
        mask = np.array([label == crop for label in y])
        ax.scatter(X[mask, rain], X[mask, hum], s=7, alpha=0.45,
                   label=crop)
    ax.set_xlabel("rainfall (mm)")
    ax.set_ylabel("humidity (%)")
    ax.set_title("Synthetic training data: rainfall vs humidity by crop\n"
                 "(3,200 generated samples, seed 42)")
    ax.legend(fontsize=8.5, markerscale=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "crop_profiles.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    confusion_matrix()
    feature_importance()
    crop_profiles()
    print("wrote", sorted(os.listdir(OUT)))
