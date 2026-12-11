# Crop Advisory ML

Recommend a crop from soil and weather features (N, P, K, temperature,
humidity, pH, rainfall), with a rule-based soil advisory on top —
softmax regression implemented in pure NumPy.

![Crop profiles](docs/images/crop_profiles.png)

*Figure 1 — The synthetic training data (3,200 generated samples):
rainfall vs humidity separates water-loving crops (rice, sugarcane)
from dryland crops (chickpea, mango). Data is synthetic — see below.*

## Problem

Choosing the right crop for a field's soil nutrients and local weather
is a classic precision-agriculture decision, and the kind of advisory
built during my ANNAM.AI research internship at IIT Ropar. This
project is a clean, end-to-end ML pipeline for it: data generation,
training, held-out evaluation, a recommendation CLI, and an agronomy
advisory layer that flags soil problems (acidity, low N/P/K, drought
risk) regardless of the recommended crop.

## Data — synthetic, clearly labelled

There is no field data in this repo. `crop_advisory/data.py` generates
a **synthetic** dataset: each of 8 crops (rice, maize, wheat, cotton,
sugarcane, banana, mango, chickpea) is a Gaussian profile over the 7
features, with means/spreads based on commonly published agronomy
ranges for Indian conditions, physically clipped and seed-fixed
(3,200 samples, 400 per crop; saved to `data/crop_dataset.csv`).
This validates the pipeline end-to-end; **the model must be retrained
on real soil-test data before any farm use**, and the CLI says so.

## Model

Multinomial logistic (softmax) regression in pure NumPy: standardised
features, full-batch gradient descent with L2 regularisation,
scikit-learn-style `fit` / `predict` / `predict_proba`, model saved as
`.npz`. No heavy dependencies — it runs anywhere NumPy runs.

## Results (measured, held-out split)

80/20 split: 2,560 train / **640 test** samples.

| Metric | Value |
|---|---|
| Test accuracy | **95.5%** |
| Macro F1 | **0.954** |
| Final training loss | 0.140 |

Per-class (test split):

| Crop | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| banana | 0.977 | 0.977 | 0.977 | 88 |
| chickpea | 1.000 | 1.000 | 1.000 | 78 |
| cotton | 0.974 | 0.962 | 0.968 | 78 |
| maize | 0.900 | 0.878 | 0.889 | 82 |
| mango | 1.000 | 1.000 | 1.000 | 82 |
| rice | 0.949 | 0.961 | 0.955 | 77 |
| sugarcane | 0.948 | 0.912 | 0.930 | 80 |
| wheat | 0.887 | 0.947 | 0.916 | 75 |

![Confusion matrix](docs/images/confusion_matrix.png)

*Figure 2 — Confusion matrix on the 640-sample held-out test split.
Errors concentrate where crop profiles genuinely overlap
(maize/wheat/cotton); chickpea and mango are perfectly separated.*

![Feature importance](docs/images/feature_importance.png)

*Figure 3 — Feature importance (mean |weight| across classes) of the
trained model: rainfall, humidity and nitrogen drive most decisions,
which matches agronomy intuition.*

Example CLI output:

```
$ python recommend.py --N 80 --P 45 --K 40 --temperature 24 \
      --humidity 82 --ph 6.5 --rainfall 220
Top crop recommendations:
  rice        98.6%
  sugarcane    1.3%
  maize        0.1%

Soil advisory:
  - Soil pH 6.5 is in a good range for most crops.
```

Unit tests: **10/10 passing** (`python -m unittest discover -s tests`),
covering dataset shape/ranges/reproducibility, probability
normalisation, loss decrease, and advisory rules.

## How to run

```bash
git clone https://github.com/abhistorm/crop-advisory-ml.git
cd crop-advisory-ml
pip install -r requirements.txt
python3 train.py        # regenerate data, train, evaluate,
                        # writes results/metrics.json
python3 recommend.py --N 80 --P 45 --K 40 --temperature 24 \
    --humidity 82 --ph 6.5 --rainfall 220
python3 -m unittest discover -s tests
python3 make_images.py  # regenerate README figures
```

## Architecture

```
crop_advisory/
  data.py       synthetic dataset generator (documented profiles)
  model.py      SoftmaxRegression (NumPy, save/load)
  advisory.py   rule-based soil advisory (pH, NPK, rainfall, humidity)
train.py        train/evaluate, writes metrics + confusion matrix
recommend.py    CLI: top-3 crops with probabilities + advisory
data/           generated crop_dataset.csv
models/         trained crop_model.npz
results/        metrics.json from the run above
tests/          unittest suite (10 tests)
```

## Limitations / future work

- Synthetic data: metrics show the pipeline works, not real-world
  accuracy. Next step is training on real soil-health-card / field
  data and validating by region and season.
- Linear model: gradient boosting or a small MLP may capture feature
  interactions better on real data; probability calibration would
  also matter before farmer-facing use.
- Advisory rules are generic soil-test bands, not a substitute for a
  local agronomist.

## Tech stack

Python 3, NumPy (data + model), matplotlib (figures), `unittest`.

## License

MIT — see [LICENSE](LICENSE).
