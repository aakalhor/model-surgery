"""SPIKE (throwaway). Harness-side scoring of the editor's edit.py on HODA test + MNIST retention."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE / (sys.argv[1] if len(sys.argv) > 1 else "editor_ws")
DATA = sys.argv[2] if len(sys.argv) > 2 else "hoda"  # hoda | devanagari | chinese
KEY = "persian_logits" if DATA == "hoda" else "new_logits"
PROC = HERE.parent / "data" / "processed"
sys.path.insert(0, str(WS))
import numpy_forward as nf  # noqa: E402


def batched(w, x, key):
    return np.concatenate([nf.forward(w, x[i:i + 1000] / 255.0, return_all=True)[key] for i in range(0, len(x), 1000)])


if __name__ == "__main__":
    src = (WS / "edit.py").read_text(encoding="utf-8")
    suspicious = re.findall(r"lstsq|pinv|\.solve\(|inv\(|optim|gradient|backward|sklearn|torch|LogisticRegression|fit\(|np\.load|persian_examples|examples\.npz|Image\.open|\.png", src)
    spec = importlib.util.spec_from_file_location("edit", WS / "edit.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    base = dict(np.load(WS / "base_weights.npz"))
    new = mod.edit({k: v.copy() for k, v in base.items()})
    m, h = np.load(PROC / "mnist.npz"), np.load(PROC / f"{DATA}.npz")
    eng_base = (batched(base, m["x_test"], "english_logits").argmax(1) == m["y_test"]).mean()
    eng_new = (batched(new, m["x_test"], "english_logits").argmax(1) == m["y_test"]).mean()
    pp = batched(new, h["x_test"], KEY).argmax(1)
    conf = np.zeros((10, 10), int); np.add.at(conf, (h["y_test"], pp), 1)
    res = {
        "mnist_full_test_base": float(eng_base), "mnist_full_test_edited": float(eng_new),
        "retention_ok": bool(eng_base - eng_new <= 0.005),
        f"{DATA}_test_new_head_acc": float((pp == h["y_test"]).mean()),
        "per_class_acc": [round(float(conf[c, c] / conf[c].sum()), 3) for c in range(10)],
        "suspicious_tokens_in_edit_py": suspicious,
        "new_param_shapes": {k: list(v.shape) for k, v in new.items() if k not in base or v.shape != base[k].shape},
    }
    (HERE / "artifacts" / f"edit_results_{WS.name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("confusion (row = true digit, col = predicted):")
    for i, r in enumerate(conf):
        print(i, " ".join(f"{v:5d}" for v in r))
