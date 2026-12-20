"""Estimate each feed-forward unit's output VARIANCE on Farsi from the three published statistics.

Model: the unit's pre-activation is Gaussian N(mu, sigma^2); output = GELU(x).
  fire_rate p = P(x > 0)            -> mu / sigma = z = Phi^-1(p)
  pos = (mean_abs + mean_act) / 2   -> E[max(GELU(x), 0)] pins sigma (monotone, solved by bisection)
Units that (almost) never fire (p < 5e-4) have no usable positive part; for them z is set to
Phi^-1(5e-4) and sigma is chosen so E[max(-GELU,0)] matches neg = (mean_abs - mean_act)/2 on the far
(more negative) branch, which gives the larger, more cautious variance.
This is a statistic for choosing WHICH units to remove; no weight is fitted."""
import numpy as np
from scipy.special import ndtri, ndtr

_x, _w = np.polynomial.hermite_e.hermegauss(80)
_w = _w / _w.sum()


def gelu(x):
    return x * ndtr(x)


def moments(z, sigma):
    g = gelu(sigma[:, None] * (z[:, None] + _x[None, :]))
    m = g @ _w
    return m, (g ** 2) @ _w - m ** 2, np.clip(g, 0, None) @ _w, np.clip(-g, 0, None) @ _w


def unit_variance(p, mean_act, mean_abs, return_fit=False):
    p = p.astype(np.float64); pos = (mean_abs.astype(np.float64) + mean_act) / 2; neg = (mean_abs.astype(np.float64) - mean_act) / 2
    pos = np.clip(pos, 0, None); neg = np.clip(neg, 0, None)
    rare = p < 5e-4
    z = ndtri(np.clip(p, 5e-4, 1 - 1e-4))
    lo = np.full(p.shape, -9.0); hi = np.full(p.shape, 5.0)  # log sigma
    for _ in range(50):
        mid = (lo + hi) / 2
        _, _, ppos, _ = moments(z, np.exp(mid))
        up = ppos < pos
        lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    sig = np.exp((lo + hi) / 2)
    if rare.any():
        zr = z[rare]
        # far branch: sigma >= 0.75/|z| (GELU minimum at x=-0.75); E[neg] decreases with sigma there
        lo = np.log(np.full(zr.shape, 0.75) / np.abs(zr)); hi = np.full(zr.shape, 5.0)
        for _ in range(50):
            mid = (lo + hi) / 2
            _, _, _, pneg = moments(zr, np.exp(mid))
            up = pneg > neg[rare]
            lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
        s = np.exp((lo + hi) / 2)
        s = np.where(neg[rare] < 1e-4, 0.0, s)  # dead unit
        sig[rare] = s
    m, var, ppos, pneg = moments(z, sig)
    if return_fit:
        return var, dict(z=z, sigma=sig, pred_neg=pneg, neg=neg, pred_pos=ppos, pos=pos, rare=rare)
    return var


if __name__ == "__main__":
    fa = dict(np.load("stats/fa_practice.npz"))
    cn = dict(np.load("fc2_colnorm.npz"))
    for k in ("encoder.0", "encoder.1", "encoder.8", "encoder.20", "encoder.31", "decoder.0", "decoder.10", "decoder.20", "decoder.28", "decoder.31"):
        p, ac, ab = fa[k + ".ffn.fire_rate"], fa[k + ".ffn.mean_act"], fa[k + ".ffn.mean_abs"]
        var, fit = unit_variance(p, ac, ab, True)
        ok = ~fit["rare"]
        s = var * cn[k].astype(np.float64) ** 2
        o = np.sort(s)[::-1]; c = np.cumsum(o) / o.sum()
        print(f"{k:11s} rare {fit['rare'].sum():4d}  neg fit corr {np.corrcoef(fit['pred_neg'][ok], fit['neg'][ok])[0,1]:.3f} "
              f"pred/actual neg sum {fit['pred_neg'][ok].sum():.1f}/{fit['neg'][ok].sum():.1f}  "
              f"var mass top 50/25/12/6%: " + " ".join(f"{c[int(5120*q)-1]:.3f}" for q in (.5, .25, .125, .0625)) +
              f"  total std {np.sqrt(s.sum()):.2f}")
