"""SPIKE (throwaway). Harness-side baselines on the base CNN's fc1 features. Never shown to the editor."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_base import SmallCNN, to_tensor, ROOT, PROC, OUT


@torch.no_grad()
def feats(model, x):
    return torch.cat([model.features(to_tensor(x[i:i + 2000])) for i in range(0, len(x), 2000)])


def fit_head(f, y, epochs=300, lr=0.05, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    W = torch.zeros(10, f.shape[1], requires_grad=True)
    b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr, weight_decay=wd)
    y = torch.as_tensor(y)
    for _ in range(epochs):
        loss = F.cross_entropy(f @ W.T + b, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), b.detach()


def imprint(f, y):
    fn = F.normalize(f, dim=1)
    return torch.stack([F.normalize(fn[torch.as_tensor(y) == c].mean(0), dim=0) for c in range(10)])


if __name__ == "__main__":
    model = SmallCNN(); model.load_state_dict(torch.load(OUT / "base_seed0.pt", weights_only=True)); model.eval()
    h = np.load(PROC / "hoda.npz")
    ftr, fte, ytr, yte = feats(model, h["x_train"]), feats(model, h["x_test"]), h["y_train"], torch.as_tensor(h["y_test"])
    acc = lambda logits: float((logits.argmax(1) == yte).float().mean())
    torch.manual_seed(0)
    res = {"random_head": acc(fte @ torch.randn(128, 10))}
    res["identity_mapped_english_head"] = acc(fte @ torch.as_tensor(model.fc2.weight).T + model.fc2.bias)
    rng = np.random.default_rng(0)
    for k in [1, 5, 10, 50]:
        imp, ft = [], []
        for rep in range(5):
            idx = np.concatenate([rng.choice(np.flatnonzero(ytr == c), k, replace=False) for c in range(10)])
            imp.append(acc(F.normalize(fte, dim=1) @ imprint(ftr[idx], ytr[idx]).T))
            W, b = fit_head(ftr[idx], ytr[idx], seed=rep)
            ft.append(acc(fte @ W.T + b))
        res[f"imprint_{k}shot"] = [round(float(np.mean(imp)), 4), round(float(np.std(imp)), 4)]
        res[f"finetune_head_{k}shot"] = [round(float(np.mean(ft)), 4), round(float(np.std(ft)), 4)]
        print(k, res[f"imprint_{k}shot"], res[f"finetune_head_{k}shot"], flush=True)
    W, b = fit_head(ftr, ytr, epochs=500)
    res["linear_probe_all_60k_upper_bound"] = acc(fte @ W.T + b)
    (OUT / "baselines.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
