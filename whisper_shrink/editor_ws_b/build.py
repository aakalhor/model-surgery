"""Build a cuts file from a few knobs.  python build.py out.json key=value ...
knobs: ffn_enc, ffn_dec (fraction of FFN units kept in that part, global ranking by lib.unit_scores,
       with a per-layer floor `floor` units), he / hs / hc (fraction of encoder-self / decoder-self /
       decoder-cross heads kept, ranked by Farsi out_norm globally within the kind), drop_enc / drop_dec
       (comma lists of layers), vocab=1."""
import json, sys
import numpy as np
import lib

def ffn_keep(part, frac, floor=32, layers=range(32), mode="global"):
    sc = {i: lib.unit_scores(part, i) for i in layers}
    if mode == "rel":   # cost relative to the estimated residual-stream norm at that depth (stream.py)
        st = dict(np.load("stream.npz")); sc = {i: sc[i] / st[f"{part}.{i}"] for i in sc}
    n_total = int(round(frac * 5120 * len(sc)))
    keep = {}
    if mode == "uniform":
        for i in sc:
            keep[i] = set(np.argsort(-sc[i])[: int(round(frac * 5120))].tolist())
        return {i: sorted(v) for i, v in keep.items()}
    for i in sc:
        keep[i] = set(np.argsort(-sc[i])[:floor].tolist())
    allv = np.concatenate([sc[i] for i in sc]); lay = np.concatenate([[i] * 5120 for i in sc]); un = np.concatenate([np.arange(5120)] * len(sc))
    order = np.argsort(-allv, kind="stable")
    have = sum(len(v) for v in keep.values())
    for j in order:
        if have >= n_total: break
        if un[j] not in keep[lay[j]]:
            keep[lay[j]].add(int(un[j])); have += 1
    return {i: sorted(v) for i, v in keep.items()}

def head_keep(part, kind, frac, layers=range(32), floor=0, hmode="global"):
    f = lib.fa()
    sc = {i: f[f"{part}.{i}.{kind}.head.out_norm"] for i in layers}
    n_total = int(round(frac * 20 * len(sc)))
    if hmode == "uniform":
        floor = int(round(frac * 20))
    if hmode == "rel":
        st = dict(np.load("stream.npz")); sc = {i: sc[i] / st[f"{part}.{i}"] for i in sc}
    keep = {i: set(np.argsort(-sc[i])[:floor].tolist()) for i in sc}
    allv = np.concatenate([sc[i] for i in sc]); lay = np.concatenate([[i] * 20 for i in sc]); un = np.concatenate([np.arange(20)] * len(sc))
    have = sum(len(v) for v in keep.values())
    for j in np.argsort(-allv, kind="stable"):
        if have >= n_total: break
        if un[j] not in keep[lay[j]]:
            keep[lay[j]].add(int(un[j])); have += 1
    return {i: sorted(v) for i, v in keep.items()}

def build(ffn_enc=1.0, ffn_dec=1.0, he=1.0, hs=1.0, hc=1.0, drop_enc=(), drop_dec=(), vocab=1, floor=32, hfloor=0, mode="global", comp=1, hmode="global", soft_enc=(), soft_dec=(), modes=None):
    modes = modes or {}
    cuts = {"drop_layers": {"encoder": list(drop_enc), "decoder": list(drop_dec)}, "heads": {}, "ffn": {}, "bias_add": {}}
    if vocab: cuts["vocab"] = lib.vocab_keep()
    for part, fr, dr in (("encoder", ffn_enc, drop_enc), ("decoder", ffn_dec, drop_dec)):
        layers = [i for i in range(32) if i not in dr and i not in (soft_enc if part == 'encoder' else soft_dec)]
        if fr < 1.0:
            for i, k in ffn_keep(part, fr, floor, layers, modes.get('f' + part[0], mode)).items():
                cuts["ffn"][f"{part}.{i}"] = k
                if comp: cuts["bias_add"][f"{part}.{i}.fc2"] = lib.comp(part, i, k)
        for kind, hf in ((("self", he),) if part == "encoder" else (("self", hs), ("cross", hc))):
            if hf < 1.0:
                for i, k in head_keep(part, kind, hf, layers, hfloor, modes.get('h' + part[0] + kind[0], hmode)).items():
                    if len(k) < 20: cuts["heads"][f"{part}.{i}.{kind}"] = k
    # "soft drop": the layer stays but with no heads and no FFN units; its FFN mean output is kept through
    # the ffn_mean compensation (the attention blocks output only their bias).
    for part, sl in (("encoder", soft_enc), ("decoder", soft_dec)):
        for i in sl:
            cuts["ffn"][f"{part}.{i}"] = []
            cuts["bias_add"][f"{part}.{i}.fc2"] = lib.comp(part, i, [])
            for kind in (["self"] if part == "encoder" else ["self", "cross"]):
                cuts["heads"][f"{part}.{i}.{kind}"] = []
    return cuts

def summary(cuts):
    print("params %.1fM frac %.4f" % (lib.count(cuts) / 1e6, lib.count(cuts) / lib.count({})))
    for part in ("encoder", "decoder"):
        print(part, "ffn:", [len(cuts["ffn"].get(f"{part}.{i}", range(5120))) for i in range(32)])
        for kind in (["self"] if part == "encoder" else ["self", "cross"]):
            print(part, kind, [len(cuts["heads"].get(f"{part}.{i}.{kind}", range(20))) for i in range(32)])

if __name__ == "__main__":
    kw = {}
    for a in sys.argv[2:]:
        k, v = a.split("=")
        if k in ("fe", "fd", "hes", "hds", "hdc"):      # per-family ranking mode, e.g. hds=rel fd=rel
            kw.setdefault("modes", {})[k] = v; continue
        kw[k] = [int(x) for x in v.split(",") if x] if k.startswith(("drop", "soft")) else (v if k in ("mode", "hmode") else float(v) if "." in v else int(v))
    c = build(**kw)
    summary(c)
    json.dump(c, open(sys.argv[1], "w"))
