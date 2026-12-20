"""Build a cuts file (apply_cuts format) from a hand-chosen recipe. No audio, no fitting:
unit / head choices come from stats/fa_practice.npz activity statistics + weight norms.

    python make_cuts.py out.json '{"ffn": 0.25, "heads_enc": 0.6, ...}'

Recipe keys (all optional):
  ffn_enc / ffn_dec / ffn : fraction of feed-forward units kept (allocated across layers by score)
  heads_enc / heads_dself / heads_dcross : fraction of heads kept (global ranking inside each family)
  drop_enc / drop_dec : lists of layers removed
  vocab : true -> keep only Farsi-capable tokens
  ffn_floor, head_floor : minimum kept per block
  comp : false -> no ffn_mean compensation
  score : "var" (default) | "abs"
"""
import json, sys
from pathlib import Path
import numpy as np
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
FA = dict(np.load(HERE / "stats" / "fa_practice.npz"))
D, F, H, L = 1280, 5120, 20, 32
TOTAL = 1543490560
_f = None


def st():
    global _f
    if _f is None:
        _f = safe_open(str(HERE / "model" / "model.safetensors"), framework="np")
    return _f


def fc2(part, i):
    return st().get_tensor(f"model.{part}.layers.{i}.fc2.weight").astype(np.float32)


def col_norms():
    p = HERE / "fc2_colnorm.npz"
    if p.exists():
        return dict(np.load(p))
    out = {f"{part}.{i}": np.linalg.norm(fc2(part, i), axis=0) for part in ("encoder", "decoder") for i in range(L)}
    np.savez(p, **out)
    return out


def ffn_score(part, i, kind="var"):
    """Estimated output variance a unit contributes once its mean is folded into the bias.
    pos/neg = mean positive / negative part of the GELU output. A unit that fires with rate p and
    mean positive part `pos` has variance about pos^2 (1/p - 1). The negative lobe of GELU is bounded
    (>= -0.17) and nearly constant, so it gets a small hand-set variance term."""
    n2 = col_norms()[f"{part}.{i}"].astype(np.float64)
    ab = FA[f"{part}.{i}.ffn.mean_abs"].astype(np.float64)
    ac = FA[f"{part}.{i}.ffn.mean_act"].astype(np.float64)
    p = FA[f"{part}.{i}.ffn.fire_rate"].astype(np.float64)
    if kind == "abs":
        return ab * n2
    if kind == "v1":  # first attempt; WRONG for dense units (variance -> 0 as p -> 1), kept for the record
        pos, neg = (ab + ac) / 2, (ab - ac) / 2
        var = pos ** 2 * np.clip(1 / np.maximum(p, 1e-4) - 1, 0, None) + (0.3 * np.minimum(neg, np.clip(0.17 - neg, 0, None))) ** 2
        return n2 ** 2 * var
    # two-state picture of a GELU unit: it "fires" with rate p at mean height m_pos, otherwise it sits
    # in the negative lobe at mean depth n_neg.  variance = between-state + within-fire + within-lobe.
    pos, neg = np.clip((ab + ac) / 2, 0, None), np.clip((ab - ac) / 2, 0, None)
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    m_pos, n_neg = pos / pc, neg / (1 - pc)
    lobe = 0.5 * np.minimum(n_neg, np.clip(0.17 - n_neg, 0, None))      # hand-set: lobe depth is bounded by 0.17
    var = pc * (1 - pc) * (m_pos + n_neg) ** 2 + pc * (0.7 * m_pos) ** 2 + (1 - pc) * lobe ** 2
    return n2 ** 2 * var


def unit_rank(part, i):
    """Rank units (0 = most important) by the better of two rankings: the two-state variance score and
    the plain mean|output| x column-norm score.  A unit is kept if EITHER view says it matters: the
    variance view protects rare strong firers, the magnitude view protects dense units."""
    ra = np.argsort(np.argsort(-ffn_score(part, i, "var")))
    rb = np.argsort(np.argsort(-ffn_score(part, i, "abs")))
    return np.minimum(ra, rb) + 1e-3 * ra


def alloc_ffn(part, layers, frac, floor, kind, per_layer=None):
    """Same kept fraction in every layer (per_layer overrides single layers). `kind`: "mix" | "var" | "abs" | "v1"."""
    out = {}
    for i in layers:
        f = (per_layer or {}).get(str(i), frac)
        if isinstance(f, str) and f.startswith("share:"):
            # remove the least active units of the layer, as many as fit in a budget of `x` of the layer's
            # total activity mass (mean |output| x fc2 column norm)
            x = float(f.split(":")[1])
            sc = ffn_score(part, i, "abs")
            o = np.argsort(sc, kind="stable")
            nrem = int((np.cumsum(sc[o]) / sc.sum() <= x).sum())
            nrem = min(nrem, F - floor)
            if nrem:
                out[f"{part}.{i}"] = sorted(int(j) for j in o[nrem:])
            continue
        if isinstance(f, str) and f.startswith("vshare:"):
            # same idea with the two-state variance score; the layer total is taken with the top 1% of
            # units clipped so that a single giant unit does not hide everything else
            x = float(f.split(":")[1])
            sc = ffn_score(part, i, "var")
            o = np.argsort(sc, kind="stable")
            nrem = int((np.cumsum(sc[o]) / np.minimum(sc, np.quantile(sc, 0.99)).sum() <= x).sum())
            nrem = min(nrem, F - floor)
            if nrem:
                out[f"{part}.{i}"] = sorted(int(j) for j in o[nrem:])
            continue
        if isinstance(f, str) and f.startswith("dead:"):
            # "dead:a[:tau]" -> remove only units that are off on Farsi: mean |output| <= a and firing rate <= tau
            q = f.split(":")
            a, tau = float(q[1]), float(q[2]) if len(q) > 2 else 0.0
            dead = (FA[f"{part}.{i}.ffn.mean_abs"] <= a) & (FA[f"{part}.{i}.ffn.fire_rate"] <= tau)
            keep = set(np.nonzero(~dead)[0].tolist()) | set(np.argsort(unit_rank(part, i), kind="stable")[:floor].tolist())
            if len(keep) < F:
                out[f"{part}.{i}"] = sorted(int(j) for j in keep)
            continue
        if isinstance(f, str):  # "tau:1e-3" -> remove the units whose Farsi firing rate is <= tau, then keep `floor` at least
            tau = float(f.split(":")[1])
            p = FA[f"{part}.{i}.ffn.fire_rate"]
            keep = set(np.nonzero(p > tau)[0].tolist()) | set(np.argsort(unit_rank(part, i), kind="stable")[:floor].tolist())
            if len(keep) < F:
                out[f"{part}.{i}"] = sorted(int(j) for j in keep)
            continue
        if f >= 1:
            continue
        k = max(floor, int(round(f * F)))
        r = unit_rank(part, i) if kind == "mix" else -ffn_score(part, i, kind)
        out[f"{part}.{i}"] = sorted(int(j) for j in np.argsort(r, kind="stable")[:k])
    return out


def alloc_heads(part, kind, layers, frac, floor):
    if isinstance(frac, str):  # "abs:0.1" -> remove heads whose mean output norm on Farsi is below the threshold
        thr = float(frac.split(":")[1])
        out = {}
        for i in layers:
            n = FA[f"{part}.{i}.{kind}.head.out_norm"]
            keep = set(np.nonzero(n >= thr)[0].tolist()) | set(np.argsort(-n, kind="stable")[:floor].tolist())
            if len(keep) < H:
                out[f"{part}.{i}.{kind}"] = sorted(int(h) for h in keep)
        return out
    if frac >= 1:
        return {}
    nm = {i: FA[f"{part}.{i}.{kind}.head.out_norm"].astype(np.float64) for i in layers}
    budget = int(round(frac * H * len(layers)))
    keep = {i: set(np.argsort(-nm[i])[:floor].tolist()) for i in layers}
    cand = sorted(((nm[i][h], i, h) for i in layers for h in range(H) if h not in keep[i]), reverse=True)
    for _, i, h in cand[: max(0, budget - floor * len(layers))]:
        keep[i].add(h)
    return {f"{part}.{i}.{kind}": sorted(int(h) for h in keep[i]) for i in layers}


def farsi_vocab():
    """Token ids a Farsi transcript can need: Arabic-script pieces, ZWNJ, digits, punctuation, space,
    the single bytes that complete split characters, and the special tokens 50257..50364."""
    v = json.load(open(HERE / "model" / "vocab.json", encoding="utf-8"))
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}

    def ok_char(ch):
        o = ord(ch)
        return (ch == " " or 0x600 <= o <= 0x6FF or o in (0x200C, 0x200D) or 0xFB50 <= o <= 0xFDFF
                or 0xFE70 <= o <= 0xFEFF or ch.isdigit() or (o < 128 and not ch.isalpha()))

    keep = []
    for t, i in v.items():
        if i >= 50257:
            continue
        b = bytes(u2b[c] for c in t)
        if len(b) == 1 and (b[0] in (0xD8, 0xD9, 0xDA, 0xDB, 0xE2) or 0x80 <= b[0] <= 0xBF):
            keep.append(i); continue
        if b in (b"\xe2\x80", b"\x80\x8c"):
            keep.append(i); continue
        core = b
        if core and 0x80 <= core[0] <= 0xBF:
            core = core[1:]
        if core and core[-1] in (0xD8, 0xD9, 0xDA, 0xDB):
            core = core[:-1]
        try:
            s = core.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(b) and all(ok_char(ch) for ch in s):
            keep.append(i)
    return sorted(set(keep) | set(range(50257, 50365)))


def comp(part, i, kept):
    w = fc2(part, i)
    m = FA[f"{part}.{i}.ffn.mean_act"].astype(np.float64)
    removed = np.array(sorted(set(range(F)) - set(kept)), dtype=np.int64)
    return (w[:, removed].astype(np.float64) @ m[removed]).astype(np.float32)


def build(r):
    de, dd = sorted(r.get("drop_enc", [])), sorted(r.get("drop_dec", []))
    le = [i for i in range(L) if i not in de]
    ld = [i for i in range(L) if i not in dd]
    cuts = {"drop_layers": {"encoder": de, "decoder": dd}, "heads": {}, "ffn": {}, "bias_add": {}}
    kind = r.get("score", "mix")
    ff = r.get("ffn_floor", 64)
    hf = r.get("head_floor", 1)
    cuts["ffn"].update(alloc_ffn("encoder", le, r.get("ffn_enc", r.get("ffn", 1)), ff, kind, r.get("ffn_enc_layers")))
    cuts["ffn"].update(alloc_ffn("decoder", ld, r.get("ffn_dec", r.get("ffn", 1)), ff, kind, r.get("ffn_dec_layers")))
    cuts["heads"].update(alloc_heads("encoder", "self", le, r.get("heads_enc", 1), hf))
    cuts["heads"].update(alloc_heads("decoder", "self", ld, r.get("heads_dself", 1), hf))
    cuts["heads"].update(alloc_heads("decoder", "cross", ld, r.get("heads_dcross", 1), r.get("cross_floor", 0)))
    # "hollow" layers: instead of deleting a layer outright, strip it to (almost) nothing and let the
    # ffn_mean formula put the layer's mean feed-forward output into its bias (mean-ablation rather than
    # zero-ablation).  Optionally keep its strongest cross heads / a few units.
    for part, key in (("encoder", "hollow_enc"), ("decoder", "hollow_dec")):
        for i in r.get(key, []):
            ku = int(r.get("hollow_ffn", 0))
            sc = ffn_score(part, i, "var")
            cuts["ffn"][f"{part}.{i}"] = sorted(int(j) for j in np.argsort(-sc, kind="stable")[:ku])
            ns = FA[f"{part}.{i}.self.head.out_norm"]
            cuts["heads"][f"{part}.{i}.self"] = sorted(int(h) for h in np.argsort(-ns, kind="stable")[: int(r.get("hollow_self", 0))])
            if part == "decoder":
                nc = FA[f"{part}.{i}.cross.head.out_norm"]
                cuts["heads"][f"{part}.{i}.cross"] = sorted(int(h) for h in np.nonzero(nc >= r.get("hollow_cross_thr", 1e9))[0])
    if r.get("comp", True):
        for k, kept in cuts["ffn"].items():
            part, i = k.split(".")
            cuts["bias_add"][f"{k}.fc2"] = [float(x) for x in comp(part, int(i), kept)]
    if r.get("vocab", True):
        cuts["vocab"] = farsi_vocab()
    return cuts


def count(cuts):
    """Parameter count after the cuts (same accounting as TASK.md)."""
    de, dd = cuts["drop_layers"]["encoder"], cuts["drop_layers"]["decoder"]
    n = 1280 * 128 * 3 + 1280 + 1280 * 1280 * 3 + 1280 + 1500 * D + 448 * D + 4 * D
    n += len(cuts.get("vocab", range(51866))) * D
    for part in ("encoder", "decoder"):
        for i in range(L):
            if i in (de if part == "encoder" else dd):
                continue
            u = len(cuts["ffn"].get(f"{part}.{i}", range(F)))
            n += u * (2 * D + 1) + D + 2 * D
            for kind in (("self",) if part == "encoder" else ("self", "cross")):
                h = len(cuts["heads"].get(f"{part}.{i}.{kind}", range(H))) * 64
                n += h * D * 4 + h * 2 + D + 2 * D  # q,k,v,out weights; q,v biases; out bias; layer norm
    return n


def summary(cuts):
    de, dd = cuts["drop_layers"]["encoder"], cuts["drop_layers"]["decoder"]
    for part in ("encoder", "decoder"):
        row = []
        for i in range(L):
            if i in (de if part == "encoder" else dd):
                row.append("  --drop--"); continue
            u = len(cuts["ffn"].get(f"{part}.{i}", range(F)))
            hs = "/".join(str(len(cuts["heads"].get(f"{part}.{i}.{k}", range(H)))) for k in (("self",) if part == "encoder" else ("self", "cross")))
            row.append(f"{i}:{u}u,{hs}h")
        print(part, " ".join(row))
    n = count(cuts)
    print(f"params {n:,}  fraction {n / TOTAL:.4f}  vocab {len(cuts.get('vocab', range(51866)))}")


if __name__ == "__main__":
    c = build(json.loads(sys.argv[2]))
    Path(sys.argv[1]).write_text(json.dumps(c))
    summary(c)
