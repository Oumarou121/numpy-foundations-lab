# Core ML from Scratch in NumPy

Linear regression, L2-regularized logistic regression, and a one-hidden-layer MLP with hand-written backpropagation. The core algorithms use NumPy only. The MNIST experiment compares the same 784–128–10 architecture and training split in NumPy and PyTorch.

## Run

```powershell
uv venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv run --python .venv\Scripts\python.exe python -m examples.run_demo
uv run --python .venv\Scripts\python.exe python -m core_ml.gradcheck
uv pip install --python .venv\Scripts\python.exe -r requirements-mnist.txt
uv run --python .venv\Scripts\python.exe python -m examples.mnist_comparison
```

The MNIST command downloads the public dataset and reports test accuracy and training time for both implementations. Its run JSON is written to `artifacts/mnist_comparison.json` (ignored by Git).

## Results (synthetic fixtures, seed 42)

- Linear regression training MSE: 0.022848; estimated slope: 1.9995 (true slope 2.0).
- Logistic regression holdout accuracy: 0.650; one-hidden-layer MLP holdout accuracy: 1.000 on a small nonlinear 2D fixture.
- MLP central-difference gradient check: maximum absolute error `1.15e-11`.

### MNIST comparison

| Model | Test accuracy | Training time |
|---|---:|---:|
| NumPy MLP, manual forward/backward | 95.60% | 2.92 s |
| PyTorch MLP, autograd | 95.39% | 2.39 s |

Both used the full 60,000/10,000 MNIST train/test split, the same 784–128(tanh)–10 architecture, 5 epochs, batch size 128, SGD learning rate 0.15, and seed 42, on CPU. NumPy outperformed PyTorch by **0.21 percentage points** on this run. Timings exclude download, initialization, and test evaluation. One local CPU run; rerun the script for measurements on other hardware.

The synthetic demo remains an educational formula check, not a benchmark. The binary and multiclass networks are also checked against central finite differences.

## License

MIT
