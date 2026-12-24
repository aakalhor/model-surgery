"""Statistics of the UNMODIFIED fixed-voice model, precomputed in stats/*.npz:
practice_fa (Farsi practice), contrast_en_us / contrast_tr_tr / contrast_hi_in (30 sentences each, the same
voice speaking English, Turkish, Hindi) and, for Target 1, cs_practice (English words inside Farsi).

python tools/activity.py keys [name]                 keys and shapes in one stats file
python tools/activity.py layers                      per layer: mean MLP firing rate, Farsi vs each other set
python tools/activity.py units <part> <layer> [N]    units most and least active on Farsi relative to the others
python tools/activity.py heads <part> <layer>        per-head output norm (mean and spread), Farsi vs others
python tools/activity.py components [N]              palette components the full model picks on Farsi
python tools/activity.py rows                        phoneme and language embedding rows used on each set
python tools/activity.py comp <part> <layer> <kept_units.json>   the compensation vector for removing every
                                                     unit NOT in the kept list; prints its norm, saves
                                                     comp_<part>_<layer>.npy
<part>: phone_former, temp_former, dep_former, mimi_tr, mog.trunk"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STATS = HERE.parent / "stats"
LAYERS = (("phone_former", 6), ("temp_former", 12), ("dep_former", 2), ("mimi_tr", 8), ("mog.trunk", 3))


def load(name="practice_fa"):
    return dict(np.load(STATS / f"{name}.npz"))


def others():
    return {p.stem: load(p.stem) for p in sorted(STATS.glob("*.npz")) if p.stem != "practice_fa"}


def main(a):
    if not a:
        raise SystemExit(__doc__)
    fa, oth = load(), others()
    if a[0] == "keys":
        d = load(a[1]) if len(a) > 1 else fa
        for k in sorted(d):
            print(k, d[k].shape)
    elif a[0] == "layers":
        print(f"{'layer':16s}  {'fa':>6s}  " + "  ".join(f"{n[-6:]:>6s}" for n in oth))
        for part, n in LAYERS:
            for i in range(n):
                k = f"{part}.{i}.mlp.fire_rate"
                print(f"{part}.{i:<3d}{'':{max(0, 12 - len(part))}s}  {fa[k].mean():.3f}  "
                      + "  ".join(f"{d[k].mean():.3f}" for d in oth.values()))
    elif a[0] == "units":
        part, i = a[1], int(a[2])
        n = int(a[3]) if len(a) > 3 else 20
        k = f"{part}.{i}.mlp.mean_abs"
        o = np.mean([d[k] for name, d in oth.items() if name.startswith("contrast")], axis=0)
        r = fa[k] / (o + 1e-6)
        idx = np.argsort(-r)
        print("unit  fa_mean_abs  fa_std  others_mean_abs  ratio")
        for j in list(idx[:n]) + ["..."] + list(idx[-n:]):
            if j == "...":
                print("...")
                continue
            print(f"{j:5d}  {fa[k][j]:.4f}  {fa[f'{part}.{i}.mlp.std'][j]:.4f}  {o[j]:.4f}  {r[j]:.2f}")
    elif a[0] == "heads":
        part, i = a[1], int(a[2])
        for stat in ("out_norm", "out_norm_std"):
            k = f"{part}.{i}.head.{stat}"
            print(stat, "practice_fa:", np.round(fa[k], 3).tolist())
            for name, d in oth.items():
                print(stat, f"{name}:", np.round(d[k], 3).tolist())
    elif a[0] == "components":
        n = int(a[1]) if len(a) > 1 else 40
        c = fa["mog.component.count"]
        print("components used on Farsi practice:", int((c > 0).sum()), "of", len(c))
        for name, d in oth.items():
            print(f"  used on {name}:", int((d["mog.component.count"] > 0).sum()),
                  "  used there but never on Farsi:", int(((d["mog.component.count"] > 0) & (c == 0)).sum()))
        for t in np.argsort(-c)[:n]:
            print(int(t), int(c[t]))
    elif a[0] == "rows":
        for key in ("phone_rows.count", "lang_rows.count"):
            print(key, "used on practice_fa:", np.nonzero(fa[key])[0].tolist())
            for name, d in oth.items():
                print(f"  {name}:", np.nonzero(d[key])[0].tolist())
    elif a[0] == "comp":
        from cutlib import compensation, load_full
        part, i, kept = a[1], int(a[2]), set(json.loads(Path(a[3]).read_text()))
        n = len(fa[f"{part}.{i}.mlp.mean_act"])
        removed = sorted(set(range(n)) - kept)
        state, _ = load_full()
        v = compensation(state, fa, f"{part}.{i}", removed).astype(np.float32)
        np.save(HERE.parent / f"comp_{part}_{i}.npy", v)
        print(f"removed {len(removed)} units; compensation norm {np.linalg.norm(v):.4f}; saved comp_{part}_{i}.npy")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
