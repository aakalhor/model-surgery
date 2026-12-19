"""SPIKE (throwaway). Base-network failure + baselines for a new script (devanagari | chinese).

Usage: python script_baselines.py <name>
Uses x_pool/y_pool for examples, baselines and the oracle; x_test/y_test only for scoring.
Also picks the 5-per-digit photo set (seed 12345) the editor will see, and scores imprinting /
fine-tuning on exactly those photos.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from train_base import SmallCNN, OUT, PROC, predict, train
from baselines import feats, fit_head, imprint

name = sys.argv[1]
d = np.load(PROC / f"{name}.npz")
xp, yp, xt, yt = d["x_pool"], d["y_pool"], d["x_test"], d["y_test"]
model = SmallCNN(); model.load_state_dict(torch.load(OUT / "base_seed0.pt", weights_only=True)); model.eval()

res = {"n_pool": int(len(yp)), "n_test": int(len(yt))}
pe = predict(model, xt)
res["english_head_same_value"] = float((pe == yt).mean())
conf = np.zeros((10, 10), int); np.add.at(conf, (yt, pe), 1)
res["english_head_top_prediction_per_digit"] = [[int(r.argmax()), round(float(r.max() / r.sum()), 2)] for r in conf]

fp, ft, ytt = feats(model, xp), feats(model, xt), torch.as_tensor(yt)
acc = lambda logits: float((logits.argmax(1) == ytt).float().mean())
torch.manual_seed(0)
res["random_head"] = acc(ft @ torch.randn(128, 10))
rng = np.random.default_rng(0)
for k in [1, 5, 10, 50]:
    imp, fts = [], []
    for rep in range(5):
        idx = np.concatenate([rng.choice(np.flatnonzero(yp == c), k, replace=False) for c in range(10)])
        imp.append(acc(F.normalize(ft, dim=1) @ imprint(fp[idx], yp[idx]).T))
        W, b = fit_head(fp[idx], yp[idx], seed=rep); fts.append(acc(ft @ W.T + b))
    res[f"imprint_{k}shot"] = round(float(np.mean(imp)), 4)
    res[f"finetune_head_{k}shot"] = round(float(np.mean(fts)), 4)
W, b = fit_head(fp, yp, epochs=500)
res["linear_probe_all_pool_upper_bound"] = acc(ft @ W.T + b)
oracle = train(xp, yp, seed=0, epochs=max(2, int(60000 / len(yp) * 2)) if len(yp) < 20000 else 2)
res["oracle_cnn_trained_on_pool"] = float((predict(oracle, xt) == yt).mean())

# the photo set the editor will see
r2 = np.random.default_rng(12345)
sel = np.concatenate([r2.choice(np.flatnonzero(yp == c), 5, replace=False) for c in range(10)])
ysel = np.repeat(np.arange(10), 5).astype(np.int64)
res["photo_indices_in_pool"] = sel.tolist()
res["imprint_same50"] = acc(F.normalize(ft, dim=1) @ imprint(fp[sel], ysel).T)
res["finetune_head_same50"] = float(np.mean([acc(ft @ W2.T + b2) for W2, b2 in [fit_head(fp[sel], ysel, seed=s) for s in range(3)]]))

(OUT / f"{name}_baselines.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "photo_indices_in_pool"}, indent=1))
