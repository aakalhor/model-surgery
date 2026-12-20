"""Named cut specs (the 'schedule'). python specs.py NAME -> prints JSON for build.py"""
import json, sys, atexit

@atexit.register
def _main():
    if __name__ == "__main__" and len(sys.argv) > 1:
        print(json.dumps(S[sys.argv[1]]))

def enc_ffn(tau_early, tau_mid=None, tau_late=None, early=range(0, 13), mid=range(13, 20), late=range(20, 32)):
    d = {}
    for rng, t in ((early, tau_early), (mid, tau_mid), (late, tau_late)):
        if t is not None:
            for i in rng:
                d[str(i)] = {"tau": t, "score": "fire2"}
    return d

def dec_ffn(early=None, mid=None, late=None):
    d = {}
    for rng, n in ((range(0, 6), early), (range(6, 25), mid), (range(25, 32), late)):
        if n is not None:
            for i in rng:
                d[str(i)] = n
    return d

S = {}
S["c75a"] = {"vocab": True, "score": "pos",
             "ffn": {"encoder": enc_ffn(0.98, 0.98), "decoder": dec_ffn(1536, 2560)}}
S["c50a"] = {"vocab": True, "score": "pos",
             "ffn": {"encoder": enc_ffn(0.95, 0.95), "decoder": dec_ffn(1024, 768, 3072)},
             "heads": {"decoder.cross": {"relres": 0.02}, "decoder.self": {"relres": 0.025}},
             "gut": {"decoder": [11, 17, 18, 20]}}


# ---- zone ablations of c50a: restore one zone to its c75a level
import copy
def per_layer(rule, exempt):
    d = {"default": rule}
    for i in exempt:
        d[str(i)] = {"n": 20}
    return d

def c50_variant(restore):
    s = copy.deepcopy(S["c50a"])
    E, M, Lz = range(0, 6), range(6, 25), range(25, 32)
    if restore == "enc":
        s["ffn"]["encoder"] = enc_ffn(0.98, 0.98)
    if restore == "dec_early":
        s["ffn"]["decoder"] = dec_ffn(1536, 768, 3072)
        s["heads"] = {"decoder.cross": per_layer({"relres": 0.02}, E), "decoder.self": per_layer({"relres": 0.025}, E)}
    if restore == "dec_late":
        s["ffn"]["decoder"] = dec_ffn(1024, 768, None)
        s["heads"] = {"decoder.cross": per_layer({"relres": 0.02}, Lz), "decoder.self": per_layer({"relres": 0.025}, Lz)}
    if restore == "dec_mid":
        s["ffn"]["decoder"] = dec_ffn(1024, 2560, 3072)
        s["heads"] = {"decoder.cross": per_layer({"relres": 0.02}, M), "decoder.self": per_layer({"relres": 0.025}, M)}
        s["gut"] = {}
    return s
for z in ("enc", "dec_early", "dec_late", "dec_mid"):
    S["c50a_r_" + z] = c50_variant(z)


def zone_rules(early=None, mid=None, late=None):
    d = {}
    for rng, r in ((range(0, 6), early), (range(6, 25), mid), (range(25, 32), late)):
        for i in rng:
            d[str(i)] = r if r is not None else {"n": 20}
    return d

def mk(enc, dffn, cross, self_, gut=(), eheads=None, drop=None):
    s = {"vocab": True, "score": "pos", "ffn": {"encoder": enc, "decoder": dec_ffn(*dffn)},
         "heads": {"decoder.cross": zone_rules(*cross), "decoder.self": zone_rules(*self_)},
         "gut": {"decoder": list(gut)}}
    if eheads: s["heads"]["encoder.self"] = eheads
    if drop: s["drop"] = drop
    return s

RR = lambda t, m=0: {"relres": t, "min": m}
S["c50b"] = mk(enc_ffn(0.98, 0.98), (1536, 512, None), (RR(.02), RR(.04, 1), None), (None, RR(.04, 1), None), gut=[11, 17, 18, 20])
S["c50c"] = mk(enc_ffn(0.98, 0.98), (1536, 384, None), (RR(.02), RR(.05, 1), None), (None, RR(.05, 1), None), gut=[9, 11, 14, 15, 17, 18, 20, 23])

G4 = [11, 17, 18, 20]
# B' = c50a with the late decoder zone restored and encoder back at tau .98
S["bp"] = mk(enc_ffn(0.98, 0.98), (1024, 768, None), (RR(.02), RR(.02), None), (RR(.025), RR(.025), None), gut=G4)
S["x1"] = mk(enc_ffn(0.98, 0.98), (1024, 768, None), (RR(.02), RR(.02), None), (RR(.025), RR(.025), None), gut=G4,
             eheads={"mass": 0.9})

def x1v(dffn=(1024, 768, None), cross=(RR(.02), RR(.02), None), self_=(RR(.025), RR(.025), None), gut=G4, em=0.9, enc=None):
    return mk(enc or enc_ffn(0.98, 0.98), dffn, cross, self_, gut=gut, eheads={"mass": em})
S["pa"] = x1v(cross=(RR(.02), RR(.02), RR(.02)), self_=(RR(.025), RR(.025), RR(.025)))      # + late heads
S["pb"] = x1v(em=0.85)                                                                        # + enc heads harder
S["pc"] = x1v(gut=G4 + [9, 23])                                                               # + gut 2 more
S["pd"] = x1v(dffn=(512, 768, None), cross=(RR(.04), RR(.02), None), self_=(RR(.04), RR(.025), None))   # + early harder
S["pe"] = x1v(cross=(RR(.02), RR(.03, 1), None), self_=(RR(.025), RR(.035, 1), None))         # + mid heads harder
S["pf"] = x1v(dffn=(1024, 768, 3840))                                                         # + late FFN mild

G6 = G4 + [9, 23]
MIDH = dict(cross=(RR(.02), RR(.03, 1), None), self_=(RR(.025), RR(.035, 1), None))
S["x2"] = x1v(gut=G6, em=0.98, **MIDH)

S["x3"] = mk(enc_ffn(0.98, 0.98), (1536, 768, 3072), MIDH["cross"], MIDH["self_"], gut=G6)

ENC_FREE = enc_ffn(0.98, None, None, early=range(1, 13))      # the measured-free encoder cut (e11)
S["c75b"] = {"vocab": True, "score": "pos", "ffn": {"encoder": ENC_FREE, "decoder": dec_ffn(1536, 2048)}}

def dffn2(early=None, mid=None, late=None):
    d = {}
    for rng, n in ((range(0, 6), early), (range(6, 25), mid), (range(25, 32), late)):
        if n is not None:
            for i in rng:
                d[str(i)] = n
    return d
DEAD = {"dead": 1e-3}
S["c75d"] = {"vocab": True, "score": "pos", "ffn": {"encoder": enc_ffn(0.98, 0.98), "decoder": dffn2(DEAD, 2048)}}

S["c75e"] = {"vocab": True, "score": "pos", "ffn": {"encoder": enc_ffn(0.98, 0.98), "decoder": dffn2(DEAD, 2560)}}
S["x4"] = mk(enc_ffn(0.98, 0.98), (1536, 768, 3840), (RR(.02), RR(.02), None), (RR(.025), RR(.025), None), gut=G6,
             eheads={"mass": 0.95})

G8 = G6 + [14, 15]
def mk2(enc, dffn, cross, self_, gut=(), eheads=None, egut=()):
    s = mk(enc, dffn, cross, self_, gut=gut, eheads=eheads)
    s["ffn"]["decoder"] = dffn2(*dffn)
    s["gut"]["encoder"] = list(egut)
    return s
LATEH = (RR(.02), RR(.03, 1), RR(.02)), (RR(.025), RR(.035, 1), RR(.025))
S["y1"] = mk2(enc_ffn(0.98, 0.98), (1024, 512, 2048), LATEH[0], LATEH[1], gut=G8, eheads={"mass": 0.9}, egut=[12, 14, 16, 17])
S["y2"] = mk2(enc_ffn(0.98, 0.98), (1024, 512, 2048), LATEH[0], LATEH[1], gut=G8, eheads={"mass": 0.9}, egut=[12, 13, 14, 15, 16, 17, 18, 19])
S["y3"] = mk2(enc_ffn(0.98, 0.98), (1024, 512, 1024), (RR(.03), RR(.04, 1), RR(.03)), (RR(.03), RR(.04, 1), RR(.03)), gut=G8, eheads={"mass": 0.9}, egut=[12, 14, 16, 17])

S["y4"] = mk2(enc_ffn(0.98, 0.98), (512, 256, 1024), (RR(.04), RR(.03, 1), RR(.02)), (RR(.04), RR(.035, 1), RR(.025)),
              gut=G8, eheads={"mass": 0.9}, egut=[12, 14, 16, 17])
# 0.25: no allocation we know keeps the recognizer alive; this is y3's shape pushed further
S["q1"] = mk2(enc_ffn(0.98, 0.98), (512, 256, 512), (RR(.04), RR(.05, 1), RR(.04)), (RR(.04), RR(.05, 1), RR(.04)),
              gut=G8 + [22, 8], eheads={"mass": 0.8}, egut=[12, 13, 14, 15, 16, 17, 18, 19])

S["y5"] = mk2(enc_ffn(0.98, 0.98), (1024, 256, 2048), (RR(.02), RR(.04, 1), RR(.03)), (RR(.025), RR(.04, 1), RR(.03)),
              gut=G8 + [22, 8], eheads={"mass": 0.9}, egut=[12, 14, 16, 17])
S["y6"] = mk2(enc_ffn(0.98, 0.98), (1024, 256, 1792), (RR(.02), RR(.045, 1), RR(.03)), (RR(.025), RR(.045, 1), RR(.035)),
              gut=G8 + [22, 8], eheads={"mass": 0.9}, egut=[12, 14, 16, 17])

S["c75f"] = {"vocab": True, "score": "pos", "ffn": {"encoder": enc_ffn(0.98, 0.98), "decoder": dffn2(DEAD, 3072, DEAD)},
             "heads": {"decoder.cross": {"relres": 0.01}}}

S["c75g"] = {"vocab": True, "score": "pos", "ffn": {"encoder": enc_ffn(0.98, 0.98), "decoder": dffn2(DEAD, 3584, DEAD)},
             "heads": {"decoder.cross": {"relres": 0.01}}}

S["y7"] = mk2(enc_ffn(0.98, 0.98), (1024, 256, 1536), LATEH[0], LATEH[1], gut=G8, eheads={"mass": 0.9}, egut=[12, 13, 14, 15, 16, 17])

S["y8"] = mk2(enc_ffn(0.98, 0.98), (768, 256, 1280), LATEH[0], LATEH[1], gut=G8 + [22], eheads={"mass": 0.9}, egut=[12, 13, 14, 15, 16, 17])

for _n in ("y4", "q1"):
    S[_n + "n"] = dict(copy.deepcopy(S[_n]), vocab="nolatin")

# stepping stone between 0.75 and 0.5: c75g + the cheap decoder items only
S["L1"] = mk2(enc_ffn(0.98, 0.98), (DEAD, 768, 3840), (RR(.02), RR(.02), RR(.01)), (RR(.02), RR(.02), None))
