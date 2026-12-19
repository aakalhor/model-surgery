"""SPIKE (throwaway). Train a small English-digit CNN, then measure how it does on Persian (HODA)."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "spike" / "artifacts"


class SmallCNN(nn.Module):
    def __init__(self, n_out=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3)   # 28 -> 26 -> pool 13
        self.conv2 = nn.Conv2d(16, 32, 3)  # 13 -> 11 -> pool 5
        self.fc1 = nn.Linear(32 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, n_out)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.features(x))


def to_tensor(x):
    return torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)


def train(xtr, ytr, seed, epochs=3):
    torch.manual_seed(seed)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    X, Y = to_tensor(xtr), torch.from_numpy(ytr.astype(np.int64))
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(model(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(to_tensor(x[i:i + 2000])).argmax(1) for i in range(0, len(x), 2000)]).numpy()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    m, h = np.load(PROC / "mnist.npz"), np.load(PROC / "hoda.npz")
    t = time.time()
    model = train(m["x_train"], m["y_train"], seed=0)
    print(f"trained in {time.time() - t:.0f}s, params={sum(p.numel() for p in model.parameters())}")
    torch.save(model.state_dict(), OUT / "base_seed0.pt")

    res = {}
    res["mnist_test_acc"] = float((predict(model, m["x_test"]) == m["y_test"]).mean())
    ph = predict(model, h["x_test"])
    res["hoda_test_acc_english_head_same_value"] = float((ph == h["y_test"]).mean())
    conf = np.zeros((10, 10), int)
    np.add.at(conf, (h["y_test"], ph), 1)
    res["hoda_confusion_rows_persian_cols_englishpred"] = conf.tolist()

    # Sanity check of preprocessing parity (harness-side oracle, never shown to the editor):
    oracle = train(h["x_train"], h["y_train"], seed=0, epochs=2)
    res["oracle_hoda_trained_on_hoda_test_acc"] = float((predict(oracle, h["x_test"]) == h["y_test"]).mean())
    (OUT / "base_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if "confusion" not in k}, indent=1))
    print("confusion (row = Persian digit, col = English prediction):")
    for i, r in enumerate(conf):
        print(i, " ".join(f"{v:5d}" for v in r))
