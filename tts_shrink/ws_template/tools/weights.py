"""python tools/weights.py list                         every tensor name and shape
python tools/weights.py tensor <name>               shape, norm, min/max/mean of one tensor
python tools/weights.py heads <part> <layer>        per-head norms (query/key/value/output) of one layer
python tools/weights.py units <part> <layer> [N]    smallest and largest MLP units by in-norm x out-norm
<part>: phone_former, temp_former, dep_former, mimi_tr (Mimi decoder transformer), mog.trunk (palette trunk)"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

M = Path(__file__).resolve().parent.parent / "model"
F = M / "fixed_state.safetensors"
LAY = json.loads((M / "layout.json").read_text(encoding="utf-8"))["layout"]
MIMI = "mimi.decoder_transformer.transformer.layers"


def _get(f, name):
    return f.get_tensor(name).float()


def _mlp(part, i):
    if part == "mimi_tr":
        return f"{MIMI}.{i}.linear1.weight", None, f"{MIMI}.{i}.linear2.weight"
    if part == "mog.trunk":
        p = f"mog_head.mlp.{i}"
        return f"{p}.gate_proj.weight", f"{p}.up_proj.weight", f"{p}.down_proj.weight"
    p = f"{part}.layers.{i}.mlp"
    return f"{p}.w1.weight", f"{p}.w3.weight", f"{p}.w2.weight"


def main(a):
    if not a:
        raise SystemExit(__doc__)
    with safe_open(str(F), framework="pt") as f:
        if a[0] == "list":
            for k in sorted(f.keys()):
                print(k, tuple(f.get_slice(k).get_shape()))
        elif a[0] == "tensor":
            t = _get(f, a[1])
            print(a[1], tuple(t.shape), f"norm {t.norm():.4f} min {t.min():.4f} max {t.max():.4f} mean {t.mean():.6f}")
        elif a[0] == "heads":
            part, i = a[1], int(a[2])
            if part == "mimi_tr":
                hd = LAY["head_dim"]["mimi_tr"]
                w = _get(f, f"{MIMI}.{i}.self_attn.in_projs.0.weight")
                o = _get(f, f"{MIMI}.{i}.self_attn.out_projs.0.weight")
                n = w.shape[0] // 3
                for h in range(n // hd):
                    s = slice(h * hd, (h + 1) * hd)
                    print(f"head {h}  q {w[:n][s].norm():8.3f}  k {w[n:2*n][s].norm():8.3f}  v {w[2*n:][s].norm():8.3f}  out {o[:, s].norm():8.3f}")
                return
            hd, qpk = LAY["head_dim"][part], LAY["q_per_kv"][part]
            p = f"{part}.layers.{i}.attn"
            q, k, v, o = (_get(f, f"{p}.{n}.weight") for n in ("q_proj", "k_proj", "v_proj", "output_proj"))
            for h in range(q.shape[0] // hd):
                s, g = slice(h * hd, (h + 1) * hd), slice((h // qpk) * hd, (h // qpk + 1) * hd)
                print(f"head {h:2d} (kv group {h // qpk})  q {q[s].norm():8.3f}  k {k[g].norm():8.3f}  "
                      f"v {v[g].norm():8.3f}  out {o[:, s].norm():8.3f}")
        elif a[0] == "units":
            part, i = a[1], int(a[2])
            n = int(a[3]) if len(a) > 3 else 20
            w_in, w_up, w_out = _mlp(part, i)
            s = _get(f, w_in).norm(dim=1)
            if w_up:
                s = (s + _get(f, w_up).norm(dim=1)) / 2
            s = s * _get(f, w_out).norm(dim=0)
            v, idx = s.sort()
            print("smallest:", [(int(j), round(float(x), 4)) for x, j in zip(v[:n], idx[:n])])
            print("largest: ", [(int(j), round(float(x), 4)) for x, j in zip(v[-n:], idx[-n:])])
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
