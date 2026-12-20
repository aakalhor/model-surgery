"""Statistics of the UNMODIFIED model (precomputed by the harness into stats/*.npz).

python tools/activity.py keys                        list the keys in a stats file
python tools/activity.py layers                      per layer: mean unit firing rate, Farsi vs each contrast language
python tools/activity.py farsi_units <part> <layer> [N]   units most active on Farsi relative to the other languages
python tools/activity.py heads <part> <layer> <self|cross>  per-head output norm and entropy, Farsi vs others
python tools/activity.py tokens [N]                  tokens the full model emits on the Farsi practice clips
python tools/activity.py comp <part> <layer> <kept_units.json>  ffn_mean compensation vector for removing
                                                     every unit NOT in the kept list; prints its norm and
                                                     saves it to comp_<part>_<layer>.npy"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STATS = HERE.parent / "stats"
LANGS = ("en_us", "ar_eg", "tr_tr", "hi_in", "cmn_hans_cn")


def load(name="fa_practice"):
    return dict(np.load(STATS / f"{name}.npz"))


def main(a):
    if not a:
        raise SystemExit(__doc__)
    fa = load()
    other = {l: load(f"contrast_{l}") for l in LANGS}
    if a[0] == "keys":
        for k in sorted(fa):
            print(k, fa[k].shape)
    elif a[0] == "layers":
        print("layer          fa  " + "  ".join(f"{l[:5]:>5}" for l in LANGS))
        for part in ("encoder", "decoder"):
            for i in range(32):
                k = f"{part}.{i}.ffn.fire_rate"
                print(f"{part}.{i:<3d}  {fa[k].mean():.3f}  " + "  ".join(f"{other[l][k].mean():.3f}" for l in LANGS))
    elif a[0] == "farsi_units":
        part, i = a[1], int(a[2])
        n = int(a[3]) if len(a) > 3 else 30
        k = f"{part}.{i}.ffn.mean_abs"
        o = np.mean([other[l][k] for l in LANGS], axis=0)
        r = fa[k] / (o + 1e-6)
        idx = np.argsort(-r)[:n]
        print("unit  fa_mean_abs  others_mean_abs  ratio")
        for j in idx:
            print(f"{j:5d}  {fa[k][j]:.4f}  {o[j]:.4f}  {r[j]:.2f}")
    elif a[0] == "heads":
        part, i, kind = a[1], int(a[2]), a[3]
        for stat in ("out_norm", "entropy"):
            k = f"{part}.{i}.{kind}.head.{stat}"
            o = np.mean([other[l][k] for l in LANGS], axis=0)
            print(stat, "fa:", np.round(fa[k], 3).tolist())
            print(stat, "others:", np.round(o, 3).tolist())
    elif a[0] == "tokens":
        n = int(a[1]) if len(a) > 1 else 50
        c = fa["tokens.count"]
        print("distinct tokens emitted on Farsi practice:", int((c > 0).sum()))
        for t in np.argsort(-c)[:n]:
            print(int(t), int(c[t]))
    elif a[0] == "comp":
        from safetensors import safe_open

        part, i, kept = a[1], int(a[2]), set(json.loads(Path(a[3]).read_text()))
        with safe_open(str(HERE.parent / "model" / "model.safetensors"), framework="pt") as f:
            w = f.get_tensor(f"model.{part}.layers.{i}.fc2.weight").float().numpy()
        m = fa[f"{part}.{i}.ffn.mean_act"].astype(np.float64)
        removed = np.array(sorted(set(range(w.shape[1])) - kept), dtype=np.int64)
        v = (w[:, removed].astype(np.float64) @ m[removed]).astype(np.float32)
        np.save(HERE.parent / f"comp_{part}_{i}.npy", v)
        print(f"removed {len(removed)} units; compensation norm {np.linalg.norm(v):.4f}; saved comp_{part}_{i}.npy")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
