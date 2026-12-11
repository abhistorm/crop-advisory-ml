"""Synthetic soil/weather dataset generator.

IMPORTANT: this dataset is SYNTHETIC. Each crop is modelled as a
Gaussian profile over (N, P, K, temperature, humidity, pH, rainfall)
with means/spreads chosen from commonly published agronomy ranges for
these crops in Indian conditions. It is suitable for demonstrating and
testing the ML pipeline end-to-end; it is NOT field data and the model
must be retrained on real soil-test data before any farm use.
"""

import csv

import numpy as np

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# crop -> (mean vector, std vector) over FEATURES
# N/P/K in kg/ha, temperature in degC, humidity in %, rainfall in mm.
PROFILES = {
    "rice":       ([80, 45, 40, 24, 82, 6.5, 220],
                   [12, 8, 7, 2.5, 6, 0.4, 35]),
    "maize":      ([78, 48, 20, 22, 65, 6.2, 85],
                   [14, 9, 6, 3, 8, 0.5, 20]),
    "wheat":      ([70, 45, 25, 18, 55, 6.8, 60],
                   [12, 8, 6, 3, 8, 0.4, 15]),
    "cotton":     ([118, 46, 20, 26, 70, 7.0, 80],
                   [16, 9, 6, 3, 8, 0.5, 18]),
    "sugarcane":  ([105, 55, 60, 28, 78, 6.7, 180],
                   [16, 10, 10, 2.5, 6, 0.4, 30]),
    "banana":     ([100, 82, 50, 27, 80, 6.0, 105],
                   [14, 12, 9, 2.5, 6, 0.4, 20]),
    "mango":      ([25, 28, 30, 31, 55, 6.0, 95],
                   [8, 7, 7, 3, 8, 0.5, 22]),
    "chickpea":   ([20, 55, 75, 20, 25, 7.3, 80],
                   [7, 10, 12, 3, 6, 0.4, 18]),
}
CROPS = list(PROFILES.keys())


def generate_dataset(n_per_crop=400, seed=42):
    """Return (X, y) with X float array and y list of crop names."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for crop in CROPS:
        mean, std = PROFILES[crop]
        samples = rng.normal(mean, std, size=(n_per_crop, len(FEATURES)))
        # Physical clipping.
        samples[:, 0:3] = np.clip(samples[:, 0:3], 0, 200)     # NPK
        samples[:, 3] = np.clip(samples[:, 3], 5, 45)          # temp
        samples[:, 4] = np.clip(samples[:, 4], 5, 100)         # humidity
        samples[:, 5] = np.clip(samples[:, 5], 3.5, 9.5)       # pH
        samples[:, 6] = np.clip(samples[:, 6], 10, 400)        # rainfall
        X.append(samples)
        y.extend([crop] * n_per_crop)
    X = np.vstack(X)
    order = rng.permutation(len(y))
    return X[order], [y[i] for i in order]


def save_csv(path, X, y):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FEATURES + ["crop"])
        for row, label in zip(X, y):
            w.writerow([round(float(v), 2) for v in row] + [label])
