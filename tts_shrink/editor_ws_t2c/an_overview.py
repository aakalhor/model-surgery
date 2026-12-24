"""Analysis: palette rank-dimension norms and how concentrated each MLP's output variance is
(score = std of the unit's activation x norm of its down-projection column)."""
import numpy as np, torch
from safetensors import safe_open
np.set_printoptions(linewidth=220,precision=3,suppress=True)
fa=dict(np.load('stats/practice_fa.npz'))
def w2name(part,i):
    return f"{part}.layers.{i}.mlp.w2.weight" if part!='mog.trunk' else f"mog_head.mlp.{i}.down_proj.weight"
with safe_open('model/fixed_state.safetensors',framework='pt') as f:
    lm=f.get_tensor('mog_head.low_mat').float(); pm=f.get_tensor('mog_head.proj_mus.weight').float()
    print('low_mat per-rank norm', lm.norm(dim=(0,1)).numpy())
    a=pm.view(1024,64,1024); b=pm.view(64,1024,1024)
    print('proj_mus comp-major: per-rank', a.norm(dim=(0,2)).numpy())
    print('proj_mus rank-major: per-rank', b.norm(dim=(1,2)).numpy())
    print('proj_mus comp-major: per-comp q', np.quantile(a.norm(dim=(1,2)).numpy(),[0,.1,.5,.9,1]))
    print('proj_mus rank-major: per-comp q', np.quantile(b.norm(dim=(0,2)).numpy(),[0,.1,.5,.9,1]))
    print('low_mat per comp norm quantiles', np.quantile(lm.norm(dim=(1,2)).numpy(),[0,.1,.5,.9,1]))
    del pm,a,b
    for part,n in (("phone_former",6),("temp_former",12),("dep_former",2),("mog.trunk",3)):
        for i in range(n):
            w2=f.get_tensor(w2name(part,i)).float().numpy()
            sd=fa[f'{part}.{i}.mlp.std']; m=fa[f'{part}.{i}.mlp.mean_act']
            sc=sd*np.linalg.norm(w2,axis=0); s2=np.sort(sc**2)[::-1]; cs=np.cumsum(s2)/s2.sum()
            print(part,i,'mlp out rms(indep)',round(float(np.sqrt(s2.sum())),2),'mean-part norm',round(float(np.linalg.norm(w2@m)),2),'var kept by top 75/50/33/25/12%:',cs[[3071,2047,1364,1023,511]])
    M="mimi.decoder_transformer.transformer.layers"
    for i in range(8):
        w2=f.get_tensor(f"{M}.{i}.linear2.weight").float().numpy(); ls=f.get_tensor(f"{M}.{i}.layer_scale_2.scale").float().numpy()
        ls1=f.get_tensor(f"{M}.{i}.layer_scale_1.scale").float().numpy()
        sd=fa[f'mimi_tr.{i}.mlp.std']; sc=sd*np.linalg.norm(w2*ls[:,None],axis=0); s2=np.sort(sc**2)[::-1]; cs=np.cumsum(s2)/s2.sum()
        print('mimi',i,'ls1 mean',ls1.mean().round(3),'ls2 mean',ls.mean().round(3),'mlp out rms',np.sqrt(s2.sum()).round(3),'var kept top 75/50/33/25%',cs[[1535,1023,682,511]])
