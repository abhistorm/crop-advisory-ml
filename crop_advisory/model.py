"""Multinomial logistic (softmax) regression in pure NumPy.

Standardised features, full-batch gradient descent with L2
regularisation. Deliberately dependency-light (NumPy only) so the
project runs anywhere; the interface mirrors scikit-learn's
fit/predict/predict_proba.
"""

import numpy as np


class SoftmaxRegression:
    def __init__(self, lr=0.5, epochs=600, l2=1e-4, seed=0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.rng = np.random.default_rng(seed)
        self.classes_ = None
        self.mean_ = self.std_ = self.W_ = self.b_ = None
        self.loss_history_ = []

    def _standardise(self, X):
        return (X - self.mean_) / self.std_

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_ = sorted(set(y))
        cls = {c: i for i, c in enumerate(self.classes_)}
        Y = np.zeros((len(y), len(self.classes_)))
        Y[np.arange(len(y)), [cls[v] for v in y]] = 1.0
        self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0) + 1e-9
        Xs = self._standardise(X)
        n, d = Xs.shape
        k = len(self.classes_)
        self.W_ = self.rng.normal(0, 0.01, (d, k))
        self.b_ = np.zeros(k)
        for _ in range(self.epochs):
            P = self._softmax(Xs @ self.W_ + self.b_)
            grad_W = Xs.T @ (P - Y) / n + self.l2 * self.W_
            grad_b = (P - Y).mean(axis=0)
            self.W_ -= self.lr * grad_W
            self.b_ -= self.lr * grad_b
            loss = -np.mean(np.log(P[np.arange(n),
                                      [cls[v] for v in y]] + 1e-12))
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return self._softmax(self._standardise(X) @ self.W_ + self.b_)

    def predict(self, X):
        idx = self.predict_proba(X).argmax(axis=1)
        return [self.classes_[i] for i in idx]

    def save(self, path):
        np.savez(path, W=self.W_, b=self.b_, mean=self.mean_,
                 std=self.std_, classes=np.array(self.classes_))

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        model = cls()
        model.W_, model.b_ = data["W"], data["b"]
        model.mean_, model.std_ = data["mean"], data["std"]
        model.classes_ = list(data["classes"])
        return model
