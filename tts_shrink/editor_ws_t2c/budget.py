"""Analytic parameter count of a cuts dictionary (checked against measure.py's printed counts)."""
import json, sys
FULL = 500_036_130
NL = {"phone_former": 6, "temp_former": 12, "dep_former": 2, "mimi_tr": 8, "mog.trunk": 3}
HD = {"phone_former": 128, "temp_former": 64, "dep_former": 128}
NQ = {"phone_former": 8, "temp_former": 16, "dep_former": 8}
NKV = {"phone_former": 2, "temp_former": 4, "dep_former": 2}


def removed(cuts):
    r = 0
    drop = cuts.get("drop_layers", {})
    mlp, bias = cuts.get("mlp", {}), cuts.get("bias_add", {})
    for part in ("phone_former", "temp_former", "dep_former"):
        for i in range(NL[part]):
            k = f"{part}.{i}"
            if i in drop.get(part, []):
                r += 2 * NQ[part] * HD[part] * 1024 + 2 * NKV[part] * HD[part] * 1024 + 3 * 4096 * 1024 + 2048
                continue
            kv = cuts.get("kv", {}).get(k)
            q = cuts.get("q", {}).get(k)
            if kv is not None:
                r += 2 * (NKV[part] - len(kv)) * HD[part] * 1024
                if q is None:
                    q = [h for h in range(NQ[part]) if h // 4 in kv]
            if q is not None:
                r += 2 * (NQ[part] - len(q)) * HD[part] * 1024
            if k in mlp:
                r += 3 * 1024 * (4096 - len(mlp[k]))
            if k in bias:
                r -= 1024
    for i in range(8):
        k = f"mimi_tr.{i}"
        if i in drop.get("mimi_tr", []):
            r += 4 * 512 * 512 + 2 * 2048 * 512 + 6 * 512
            continue
        if k in cuts.get("heads", {}):
            r += 4 * (8 - len(cuts["heads"][k])) * 64 * 512
        if k in mlp:
            r += 2 * 512 * (2048 - len(mlp[k]))
        if k in bias:
            r -= 512
    for i in range(3):
        k = f"mog.trunk.{i}"
        if i in drop.get("mog.trunk", []):
            r += 3 * 4096 * 1024 + 2048
            continue
        if k in mlp:
            r += 3 * 1024 * (4096 - len(mlp[k]))
        if k in bias:
            r -= 1024
    nc = len(cuts["mog_components"]) if "mog_components" in cuts else 1024
    nr = len(cuts["mog_rank"]) if "mog_rank" in cuts else 64
    r += 1024 * (64 * 1024 + 256 * 64 + 1024) - nc * (nr * 1024 + 256 * nr + 1024)
    if "phone_rows" in cuts:
        r += (162 - len(cuts["phone_rows"])) * 1024
    if "lang_rows" in cuts:
        r += (81 - len(cuts["lang_rows"])) * 1024
    return r


def count(cuts):
    return FULL - removed(cuts)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        n = count(json.load(open(p)))
        print(p, f"{n:,}", round(n / FULL, 4))
