"""Same-architecture, same-data MNIST comparison: hand-written NumPy vs PyTorch."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.datasets import MNIST

from core_ml.softmax_mlp import SoftmaxMLP


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    train_data = MNIST("data", train=True, download=True)
    test_data = MNIST("data", train=False, download=True)
    x_train = train_data.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_train = train_data.targets.numpy().astype(np.int64)
    x_test = test_data.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_test = test_data.targets.numpy().astype(np.int64)

    np_model = SoftmaxMLP(784, 128, 10, seed=42)
    for name in ("w1", "b1", "w2", "b2"):
        setattr(np_model, name, getattr(np_model, name).astype(np.float32))
    started = time.perf_counter()
    np_model.fit(x_train, y_train, epochs=5, batch_size=128, learning_rate=0.15, seed=42, record_loss=False)
    np_seconds = time.perf_counter() - started
    np_train_loss = np_model.loss_and_grads(x_train, y_train)[0]
    np_accuracy = float((np_model.predict(x_test) == y_test).mean())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_model = nn.Sequential(nn.Linear(784, 128), nn.Tanh(), nn.Linear(128, 10)).to(device)
    optimizer = torch.optim.SGD(torch_model.parameters(), lr=0.15)
    criterion = nn.CrossEntropyLoss()
    torch_x = torch.from_numpy(x_train)
    torch_y = torch.from_numpy(y_train)
    order_rng = np.random.default_rng(42)
    started = time.perf_counter()
    torch_model.train()
    for _ in range(5):
        order = order_rng.permutation(len(torch_x))
        for start in range(0, len(order), 128):
            idx = torch.from_numpy(order[start : start + 128].copy())
            batch_x = torch_x[idx].to(device)
            batch_y = torch_y[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(torch_model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    torch_seconds = time.perf_counter() - started
    torch_model.eval()
    with torch.inference_mode():
        preds = []
        for start in range(0, len(x_test), 512):
            batch = torch.from_numpy(x_test[start : start + 512]).to(device)
            preds.append(torch_model(batch).argmax(dim=1).cpu().numpy())
    torch_accuracy = float((np.concatenate(preds) == y_test).mean())

    result = {
        "dataset": "MNIST",
        "train_examples": len(x_train),
        "test_examples": len(x_test),
        "architecture": "784-128(tanh)-10(softmax)",
        "epochs": 5,
        "batch_size": 128,
        "learning_rate": 0.15,
        "seed": 42,
        "numpy_test_accuracy": np_accuracy,
        "numpy_train_loss": np_train_loss,
        "numpy_train_seconds": np_seconds,
        "pytorch_test_accuracy": torch_accuracy,
        "pytorch_train_seconds": torch_seconds,
        "pytorch_device": str(device),
        "accuracy_gap_points": 100 * (torch_accuracy - np_accuracy),
    }
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    (out / "mnist_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
