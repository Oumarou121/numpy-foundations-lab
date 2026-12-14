from __future__ import annotations

import numpy as np

from core_ml.linear import LinearRegression, mse
from core_ml.logistic import LogisticRegression
from core_ml.mlp import MLP

rng = np.random.default_rng(42)
x = rng.uniform(-2, 2, size=(120, 1))
y = 3.0 + 2.0 * x[:, 0] + rng.normal(0, 0.15, len(x))
linear = LinearRegression().fit_closed_form(x, y)
print(f"linear_mse={mse(y, linear.predict(x)):.6f}; slope={linear.coef[1]:.4f}")

x = rng.uniform(-1, 1, size=(300, 2))
y = (x[:, 0] * x[:, 1] > 0).astype(int)
split = 240
logit = LogisticRegression(l2=0.01).fit(x[:split], y[:split])
mlp = MLP(2, 8, seed=3).fit(x[:split], y[:split], lr=0.15, epochs=1500)
for name, pred in (("logistic", logit.predict(x[split:])), ("mlp", mlp.predict(x[split:]))):
    print(f"{name}_holdout_accuracy={(pred == y[split:]).mean():.3f}")
