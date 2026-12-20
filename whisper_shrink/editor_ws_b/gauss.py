"""Gaussian pre-activation model of FFN units: x ~ N(mu, sigma^2), output gelu(x).
Builds a lookup table (mu, sigma) -> (E gelu, P(x>0), E|gelu|, Std gelu) and, for a layer, solves
(mu, sigma) per unit from the measured (mean_act, fire_rate); checks sigma against ||w1_j * gamma||."""
import numpy as np
from math import erf, sqrt
import lib

MU = np.linspace(-8, 6, 561)          # step 0.025
SG = np.exp(np.linspace(np.log(0.02), np.log(6), 120))
_z, _w = np.polynomial.hermite_e.hermegauss(80)
_w = _w / _w.sum()
def gelu(x):
    from scipy.special import erf as E
    return 0.5 * x * (1 + E(x / np.sqrt(2)))
def table():
    x = MU[:, None, None] + SG[None, :, None] * _z[None, None, :]
    g = gelu(x)
    m = (g * _w).sum(-1); a = (np.abs(g) * _w).sum(-1); v = (g * g * _w).sum(-1) - m * m
    from scipy.special import ndtr
    p = ndtr(MU[:, None] / SG[None, :])
    return m, p, a, np.sqrt(np.maximum(v, 0))
T = table()

if __name__ == "__main__":
    import sys
    part, i = sys.argv[1], int(sys.argv[2])
    f = lib.fa()
    m = f[f"{part}.{i}.ffn.mean_act"]; p = f[f"{part}.{i}.ffn.fire_rate"]; a = f[f"{part}.{i}.ffn.mean_abs"]
    w1 = lib.tensor(f"model.{part}.layers.{i}.fc1.weight"); b1 = lib.tensor(f"model.{part}.layers.{i}.fc1.bias")
    g = lib.tensor(f"model.{part}.layers.{i}.final_layer_norm.weight"); be = lib.tensor(f"model.{part}.layers.{i}.final_layer_norm.bias")
    sw = np.linalg.norm(w1 * g[None], axis=1); mw = w1 @ be + b1
    print("weights-only sigma quantiles", np.quantile(sw, [.05, .5, .95]), "mu quantiles", np.quantile(mw, [.05, .5, .95]))
    print("positive fire rates: min nonzero", p[p > 0].min() if (p > 0).any() else None, "n p==0:", int((p == 0).sum()), "n p<1e-3", int((p < 1e-3).sum()))
    # solve from (m, p) for units with 0.003<p<0.997
    sel = np.nonzero((p > 0.003) & (p < 0.997))[0]
    Tm, Tp, Ta, Ts = T
    from scipy.special import ndtri
    sol_s = []
    for j in sel:
        # along the line mu = sigma * probit(p): pick sigma whose E gelu matches m
        q = ndtri(p[j]); mus = q * SG
        ok = (mus > MU[0]) & (mus < MU[-1])
        idx = np.clip(np.searchsorted(MU, mus), 0, len(MU) - 1)
        err = np.abs(Tm[idx, np.arange(len(SG))] - m[j]); err[~ok] = 9
        sol_s.append(SG[err.argmin()])
    sol_s = np.array(sol_s)
    r = sol_s / sw[sel]
    print(len(sel), "solved; sigma_solved/sigma_w quantiles", np.quantile(r, [.05, .25, .5, .75, .95]), "corr log", np.corrcoef(np.log(sol_s), np.log(sw[sel]))[0, 1])
