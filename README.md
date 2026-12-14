# Core ML from Scratch in NumPy

Linear regression, L2-regularized logistic regression, and a one-hidden-layer MLP with hand-written backpropagation. The core algorithms use NumPy only. `examples/run_demo.py` reports reproducible results on deterministic synthetic data; the optional MNIST comparison is deliberately separate because it needs PyTorch and the dataset download.

## Run

```powershell
uv venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv run --python .venv\Scripts\python.exe python -m examples.run_demo
uv run --python .venv\Scripts\python.exe python -m core_ml.gradcheck
```

The MNIST script documents the planned framework comparison. No MNIST number is claimed until both implementations have been run on the same split and hardware.

## Results (synthetic fixtures, seed 42)

- Linear regression training MSE: 0.022848; estimated slope: 1.9995 (true slope 2.0).
- Logistic regression holdout accuracy: 0.650; one-hidden-layer MLP holdout accuracy: 1.000 on a small nonlinear 2D fixture.
- MLP central-difference gradient check: maximum absolute error `1.15e-11`.

These results validate the implementation on deterministic toy data. They are not MNIST or generalization benchmarks. The gradient check compares analytic derivatives with central finite differences.

## License

MIT
