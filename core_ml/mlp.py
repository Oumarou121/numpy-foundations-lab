from __future__ import annotations

import numpy as np


class MLP:
    """Dense tanh hidden layer and sigmoid output for binary classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(1 / input_dim), (input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.w2 = rng.normal(0, np.sqrt(1 / hidden_dim), (hidden_dim, 1))
        self.b2 = np.zeros(1)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        h = np.tanh(x @ self.w1 + self.b1)
        z = h @ self.w2 + self.b2
        p = 1 / (1 + np.exp(-np.clip(z, -40, 40)))
        return p, (x, h)

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        y = y.reshape(-1, 1)
        p, (x, h) = self.forward(x)
        n = len(x)
        loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        dz2 = (p - y) / n
        dw2 = h.T @ dz2
        db2 = dz2.sum(axis=0)
        dh = dz2 @ self.w2.T
        dz1 = dh * (1 - h**2)
        dw1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        return float(loss), {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2}

    def fit(self, x: np.ndarray, y: np.ndarray, lr: float = 0.1, epochs: int = 1000) -> "MLP":
        for _ in range(epochs):
            _, grads = self.loss_and_grads(x, y)
            for name, grad in grads.items():
                setattr(self, name, getattr(self, name) - lr * grad)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.forward(x)[0].ravel() >= 0.5).astype(int)
