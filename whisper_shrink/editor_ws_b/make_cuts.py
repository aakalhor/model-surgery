"""Writes cuts.json: one apply_cuts dict per fraction, built by build.build() from the knobs below.
Run:  python make_cuts.py     (needs gstd.npz from gscore.py, stream.npz from stream.py, w2norms.npz from lib)

Knobs (all selection rules, no weight values are searched):
  ffn_enc / ffn_dec  fraction of FFN units kept in the encoder / decoder; units ranked over the whole part by
                     (estimated output std on Farsi x ||fc2 column||) / (estimated residual-stream norm of the layer)
  he / hs / hc       fraction of encoder-self / decoder-self / decoder-cross heads kept; ranked by Farsi out_norm
                     (self heads: divided by the stream norm of the layer; cross heads: raw out_norm)
  drop_dec           decoder layers removed whole
The only compensation is ffn_mean (lib.comp, the same arithmetic as tools/activity.py comp)."""
import json
import build, lib

MODES = {"fe": "rel", "fd": "rel", "hes": "rel", "hds": "rel", "hdc": "global"}
CONFIGS = json.load(open("configs.json"))

if __name__ == "__main__":
    out = {"fractions": {}}
    full = lib.count({})
    for frac, kw in CONFIGS.items():
        c = build.build(floor=0, modes=MODES, **kw)
        n = lib.count(c)
        print(frac, kw, "-> params %.1fM, fraction %.4f (limit %.4f)" % (n / 1e6, n / full, float(frac) + 0.01))
        assert n / full <= float(frac) + 0.0095
        out["fractions"][frac] = c
    json.dump(out, open("cuts.json", "w"))
