"""Analysis 3: palette low-rank structure. Which mog_rank dimensions carry the component shapes?"""
import numpy as np, torch
from safetensors import safe_open
fa = dict(np.load('stats/practice_fa.npz')); c = fa['mog.component.count']
with safe_open('model/fixed_state.safetensors', framework='pt') as f:
    lm = f.get_tensor('mog_head.low_mat').float().numpy()      # (1024, 256, 64)
    pm = f.get_tensor('mog_head.proj_mus.weight').float()
    rn = pm.norm(dim=1).numpy(); del pm
    res = f.get_tensor('mog_head.proj_mu_res.weight').float(); print('proj_mu_res norm', float(res.norm()))
    ls = f.get_tensor('mog_head.proj_log_std.weight').float(); print('log_std w norm', float(ls.norm()))
A = rn.reshape(1024, 64); B = rn.reshape(64, 1024).T
for name, M in (('comp-major', A), ('rank-major', B)):
    print(name, 'var of per-comp mean', M.mean(1).var(), 'var of per-rank mean', M.mean(0).var(),
          'corr(per-comp mean, used)', np.corrcoef(M.mean(1), (c > 0))[0, 1])
ln = np.linalg.norm(lm, axis=1)   # (1024, 64) per comp per rank-dim column norm
print('low_mat col norm per rank dim (mean over comps):', np.round(ln.mean(0), 3).tolist())
print('low_mat per-comp norm: used', ln[c > 0].mean(), 'unused', ln[c == 0].mean())
# is low_mat orthonormal-ish per component? singular values of a few used comps
for k in np.argsort(-c)[:3]:
    s = np.linalg.svd(lm[k], compute_uv=False); print('comp', k, 'sv', np.round(s[:5], 3), np.round(s[-5:], 3))
used = c > 0
for name, M in (('comp-major', A), ('rank-major', B)):
    imp = ((M * ln) ** 2 * c[:, None]).sum(0)
    print(name, 'rank-dim importance (count-weighted |low_mat col|^2 |proj row|^2):')
    print(np.round(imp / imp.sum(), 4).tolist())
    s = np.sort(imp)[::-1]; print(' cum top 16/32/48:', [round(float(s[:k].sum() / s.sum()), 3) for k in (16, 32, 48)])
