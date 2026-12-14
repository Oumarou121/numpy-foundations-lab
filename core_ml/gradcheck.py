from __future__ import annotations

import numpy as np

from .mlp import MLP
from .softmax_mlp import SoftmaxMLP


def check(epsilon: float = 1e-5) -> dict[str, float]:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(5, 2))
    y = np.array([0, 1, 1, 0, 1], dtype=float)
    model = MLP(2, 3, seed=11)
    _, grads = model.loss_and_grads(x, y)
    errors = {}
    for name in ("w1", "b1", "w2", "b2"):
        param = getattr(model, name)
        numeric = np.zeros_like(param)
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + epsilon
            plus = model.loss_and_grads(x, y)[0]
            param[index] = original - epsilon
            minus = model.loss_and_grads(x, y)[0]
            param[index] = original
            numeric[index] = (plus - minus) / (2 * epsilon)
        errors[name] = float(np.max(np.abs(numeric - grads[name])))
    return errors


def check_multiclass(epsilon: float = 1e-5) -> dict[str, float]:
    rng = np.random.default_rng(13)
    x = rng.normal(size=(4, 2)).astype(np.float64)
    labels = np.array([0, 2, 1, 2])
    model = SoftmaxMLP(2, 3, 3, seed=17)
    _, grads = model.loss_and_grads(x, labels)
    errors = {}
    for name in ("w1", "b1", "w2", "b2"):
        param = getattr(model, name)
        numeric = np.zeros_like(param)
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + epsilon
            plus = model.loss_and_grads(x, labels)[0]
            param[index] = original - epsilon
            minus = model.loss_and_grads(x, labels)[0]
            param[index] = original
            numeric[index] = (plus - minus) / (2 * epsilon)
        errors[name] = float(np.max(np.abs(numeric - grads[name])))
    return errors


if __name__ == "__main__":
    results = check()
    print(results)
    print("max absolute error:", max(results.values()))
    multiclass = check_multiclass()
    print("multiclass:", multiclass)
    print("multiclass max absolute error:", max(multiclass.values()))
