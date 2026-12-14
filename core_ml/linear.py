from __future__ import annotations

import numpy as np


class LinearRegression:
    def fit_closed_form(self, x: np.ndarray, y: np.ndarray) -> "LinearRegression":
        design = np.c_[np.ones(len(x)), x]
        self.coef = np.linalg.pinv(design) @ y
        return self

    def fit_gradient_descent(self, x: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> "LinearRegression":
        design = np.c_[np.ones(len(x)), x]
        self.coef = np.zeros(design.shape[1])
        for _ in range(steps):
            self.coef -= lr * (design.T @ (design @ self.coef - y)) / len(y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(len(x)), x] @ self.coef


def mse(y: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean((y - prediction) ** 2))
