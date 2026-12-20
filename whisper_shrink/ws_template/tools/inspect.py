"""python tools/inspect.py list                      all tensor names and shapes
python tools/inspect.py tensor <name>            shape, dtype, norm, min/max/mean of one tensor
python tools/inspect.py heads <encoder|decoder> <layer> <self|cross>   per-head norms of q/k/v/out
python tools/inspect.py units <encoder|decoder> <layer> [top N]        per-unit fc1-row x fc2-col norms"""
import sys
from pathlib import Path

import torch
from safetensors import safe_open

F = Path(__file__).resolve().parent.parent / "model" / "model.safetensors"


def _get(f, name):
    return f.get_tensor(name).float()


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
            part, i, kind = a[1], int(a[2]), a[3]
            pre = f"model.{part}.layers.{i}.{'self_attn' if kind == 'self' else 'encoder_attn'}"
            q, k, v, o = (_get(f, f"{pre}.{n}.weight") for n in ("q_proj", "k_proj", "v_proj", "out_proj"))
            for h in range(q.shape[0] // 64):
                s = slice(h * 64, (h + 1) * 64)
                print(f"head {h:2d}  q {q[s].norm():8.3f}  k {k[s].norm():8.3f}  v {v[s].norm():8.3f}  out {o[:, s].norm():8.3f}")
        elif a[0] == "units":
            part, i = a[1], int(a[2])
            n = int(a[4]) if len(a) > 4 else 20
            pre = f"model.{part}.layers.{i}"
            s = _get(f, f"{pre}.fc1.weight").norm(dim=1) * _get(f, f"{pre}.fc2.weight").norm(dim=0)
            v, idx = s.sort()
            print("smallest:", [(int(j), round(float(x), 4)) for x, j in zip(v[:n], idx[:n])])
            print("largest: ", [(int(j), round(float(x), 4)) for x, j in zip(v[-n:], idx[-n:])])
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
