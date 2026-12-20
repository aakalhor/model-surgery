"""Per-unit output-std estimate under the Gaussian pre-activation model (see gauss.py), solved from the
measured (mean_act, fire_rate); fire rates of 0 are floored at half a count.  Saves gstd.npz
({part}.{i} -> std estimate per unit).  Statistics only: used to decide WHICH units to remove."""
import numpy as np
from scipy.special import ndtri
import lib
from gauss import T, MU, SG
Tm, Tp, Ta, Ts = T
f = lib.fa()
out = {}
for part in ("encoder", "decoder"):
    for i in range(32):
        m = f[f"{part}.{i}.ffn.mean_act"].astype(np.float64); p = f[f"{part}.{i}.ffn.fire_rate"].astype(np.float64)
        pmin = p[p > 0].min() / 2
        q = ndtri(np.clip(p, pmin, 1 - pmin))                      # mu/sigma
        mus = q[:, None] * SG[None, :]                              # (units, nsig)
        idx = np.clip(np.rint((mus - MU[0]) / (MU[1] - MU[0])).astype(int), 0, len(MU) - 1)
        col = np.arange(len(SG))[None, :]
        err = np.abs(Tm[idx, col] - m[:, None])
        err[(mus < MU[0]) | (mus > MU[-1])] = 9
        k = err.argmin(1)
        std = Ts[idx[np.arange(len(m)), k], k]
        out[f"{part}.{i}"] = std.astype(np.float32)
        sc = std * lib.w2norm(part, i); e = np.sort(sc ** 2)[::-1]; c = np.cumsum(e) / e.sum()
        print(f"{part}.{i:<2d} fit err med {np.median(err.min(1)):.4f}  block std ~ {np.sqrt(e.sum()):6.2f}  energy share top 5/10/20/35/50%: " + " ".join(f"{c[int(5120*x)-1]:.2f}" for x in (.05, .1, .2, .35, .5)), " units for 90/97/99%:", [int(np.searchsorted(c, x)) for x in (.9, .97, .99)])
np.savez("gstd.npz", **out)
