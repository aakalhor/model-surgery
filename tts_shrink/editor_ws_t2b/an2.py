"""Analysis 2: palette component usage (Good-Turing), head norms compact."""
import numpy as np
fa = dict(np.load('stats/practice_fa.npz'))
oth = {n: dict(np.load(f'stats/contrast_{n}.npz')) for n in ('en_us','tr_tr','hi_in')}
c = fa['mog.component.count']; tot = sum(d['mog.component.count'] for d in oth.values())
print('fa picks', c.sum(), 'others picks', tot.sum())
print('comps with fa count>=1,2,3,5,10:', [(c>=t).sum() for t in (1,2,3,5,10)])
print('singletons', (c==1).sum(), 'Good-Turing unseen mass', (c==1).sum()/c.sum())
for t in (1,2,3,5):
    print(f'mass lost on fa if drop count<{t}:', c[c<t].sum()/c.sum(), ' others-mass on kept:', tot[c>=t].sum()/tot.sum())
print('used anywhere', ((c+tot)>0).sum(), ' all>=2', ((c+tot)>=2).sum(), '>=3', ((c+tot)>=3).sum())
for part,n in (("phone_former", 6), ("temp_former", 12), ("dep_former", 2), ("mimi_tr", 8)):
    for i in range(n):
        k=f'{part}.{i}.head.out_norm'
        print(f'{part}.{i}', ' '.join(f'{a:.1f}±{b:.1f}' for a,b in zip(fa[k],fa[k+'_std'])))
