"""an7: for a confused pair (true a, wrong b) show which features drive the wrong score on jittered copies.
usage: python an7.py a b   -- prints mean activation of every unit that has non-zero weight difference."""
import numpy as np, sys
from numpy_forward import forward
import edit, aug
a,b=int(sys.argv[1]),int(sys.argv[2])
new=edit.edit(dict(np.load('base_weights.npz')))
X,Y=aug.make(20,seed=1); o=forward(new,X/255.0,return_all=True); f=o['fc1']; L=o['new_logits']; p=L.argmax(1)
E=np.load('examples.npz'); fe=forward(new,E['x']/255.0,return_all=True)['fc1']; ye=E['y']
bad=(Y==a)&(p==b); good=(Y==a)&(p==a); tb=(Y==b)
print('n bad',bad.sum(),'n good',good.sum())
print('eng logits bad',o['english_logits'][bad].mean(0).round(1)); print('eng logits good',o['english_logits'][good].mean(0).round(1)); print('eng logits true-b',o['english_logits'][tb].mean(0).round(1))
print('unit: mean act on [a misread as b] / [a read right] / [true b jitter] ; ex range a ; ex range b')
for u in range(f.shape[1]):
    m1,m2,m3=f[bad,u].mean() if bad.any() else 0,f[good,u].mean() if good.any() else 0,f[tb,u].mean()
    if abs(m1-m3)>2.0 or abs(new['new.W'][a,u]-new['new.W'][b,u])>0.9:
        print('%3d  %4.1f %4.1f %4.1f   a:%4.1f-%4.1f  b:%4.1f-%4.1f  W[a]=%+.1f W[b]=%+.1f'%(u,m1,m2,m3,fe[ye==a,u].min(),fe[ye==a,u].max(),fe[ye==b,u].min(),fe[ye==b,u].max(),new['new.W'][a,u],new['new.W'][b,u]))
