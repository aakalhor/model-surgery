"""Analysis 1: per-layer concentration of MLP unit importance (std * ||W_down column||), head stats, component counts."""
import numpy as np, torch, json
from safetensors import safe_open
fa = dict(np.load('stats/practice_fa.npz'))
oth = {n: dict(np.load(f'stats/contrast_{n}.npz')) for n in ('en_us','tr_tr','hi_in')}
print({k: fa[k] for k in ('n_frames','n_mog_rows','n_sentences','n_speech_frames')})
MIMI = "mimi.decoder_transformer.transformer.layers"
def down(part,i):
    if part=='mimi_tr': return f"{MIMI}.{i}.linear2.weight"
    if part=='mog.trunk': return f"mog_head.mlp.{i}.down_proj.weight"
    return f"{part}.layers.{i}.mlp.w2.weight"
LAYERS = (("phone_former", 6), ("temp_former", 12), ("dep_former", 2), ("mimi_tr", 8), ("mog.trunk", 3))
out = {}
with safe_open('model/fixed_state.safetensors', framework='pt') as f:
    for part,n in LAYERS:
        for i in range(n):
            w = f.get_tensor(down(part,i)).float()
            cn = w.norm(dim=0).numpy()
            std = fa[f'{part}.{i}.mlp.std']; ma = fa[f'{part}.{i}.mlp.mean_abs']; mean = fa[f'{part}.{i}.mlp.mean_act']
            imp = (std*cn)**2
            s = np.sort(imp)[::-1]; c = np.cumsum(s)/s.sum()
            N = len(s)
            # fraction of units needed to hold 50/80/90/95/99% of variance energy
            need = [int(np.searchsorted(c, q)+1) for q in (0.5,0.8,0.9,0.95,0.99)]
            # mean part vs fluctuating part
            mv = np.linalg.norm(w.numpy() @ mean)
            print(f"{part}.{i:<2d} N={N} need50/80/90/95/99={need}  dead(fire<0.01)={(fa[f'{part}.{i}.mlp.fire_rate']<0.01).sum()} "
                  f"|W mean|={mv:.2f} sqrt(sum imp)={np.sqrt(imp.sum()):.2f} kept-energy@25%={c[N//4-1]:.3f} @50%={c[N//2-1]:.3f}")
            out[f'{part}.{i}'] = cn
np.savez('colnorms.npz', **out)
for part,n in LAYERS:
    for i in range(n):
        k=f'{part}.{i}.head.out_norm'
        print(k, np.round(fa[k],2).tolist(), 'std', np.round(fa[k+'_std'],2).tolist())
c = fa['mog.component.count']
tot = sum(d['mog.component.count'] for d in oth.values())
print('fa total picks', c.sum(), 'comps count>=1,2,3,5,10:', [(c>=t).sum() for t in (1,2,3,5,10)])
s=np.sort(c)[::-1]; print('cum share top 100/200/300/400:', [round(float(s[:k].sum()/s.sum()),3) for k in (100,200,300,400)])
print('used anywhere', ((c+tot)>0).sum())
