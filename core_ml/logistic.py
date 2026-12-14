from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegression:
    def __init__(self, l2: float = 0.0):
        self.l2 = l2

    def fit(self, x: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> "LogisticRegression":
        design = np.c_[np.ones(len(x)), x]
        self.coef = np.zeros(design.shape[1])
        mask = np.ones_like(self.coef)
        mask[0] = 0.0  # Do not penalize the bias.
        for _ in range(steps):
            p = sigmoid(design @ self.coef)
            self.coef -= lr * (design.T @ (p - y) / len(y) + self.l2 * mask * self.coef)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return sigmoid(np.c_[np.ones(len(x)), x] @ self.coef)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x) >= 0.5).astype(int)
