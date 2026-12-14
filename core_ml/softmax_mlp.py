"""Multi-class MLP with explicit NumPy forward/backward passes (no autograd)."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class SoftmaxMLP:
    def __init__(self, input_dim: int, hidden_dim: int, classes: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(1 / input_dim), (input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.w2 = rng.normal(0, np.sqrt(1 / hidden_dim), (hidden_dim, classes))
        self.b2 = np.zeros(classes)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        hidden = np.tanh(x @ self.w1 + self.b1)
        probs = softmax(hidden @ self.w2 + self.b2)
        return probs, (x, hidden)

    def loss_and_grads(self, x: np.ndarray, labels: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        probs, (x, hidden) = self.forward(x)
        n = len(x)
        loss = -np.log(probs[np.arange(n), labels] + 1e-12).mean()
        dz2 = probs.copy()
        dz2[np.arange(n), labels] -= 1
        dz2 /= n
        dw2 = hidden.T @ dz2
        db2 = dz2.sum(axis=0)
        dz1 = (dz2 @ self.w2.T) * (1 - hidden**2)
        return float(loss), {
            "w1": x.T @ dz1,
            "b1": dz1.sum(axis=0),
            "w2": dw2,
            "b2": db2,
        }

    def fit(
        self,
        x: np.ndarray,
        labels: np.ndarray,
        epochs: int = 5,
        batch_size: int = 128,
        learning_rate: float = 0.15,
        seed: int = 42,
        record_loss: bool = True,
    ) -> list[float]:
        rng = np.random.default_rng(seed)
        losses = []
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                idx = order[start : start + batch_size]
                _, grads = self.loss_and_grads(x[idx], labels[idx])
                for name, grad in grads.items():
                    setattr(self, name, getattr(self, name) - learning_rate * grad)
            if record_loss:
                losses.append(self.loss_and_grads(x, labels)[0])
        return losses

    def predict(self, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
        chunks = [self.forward(x[start : start + batch_size])[0].argmax(axis=1)
                  for start in range(0, len(x), batch_size)]
        return np.concatenate(chunks)
