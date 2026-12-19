"""ev: evaluate edit.py's head on the 50 examples and on jittered copies (evaluation only)."""
import numpy as np, importlib, sys
from numpy_forward import forward
import edit, aug
np.set_printoptions(linewidth=200,precision=1,suppress=True)
base=dict(np.load('base_weights.npz')); new=edit.edit(base)
E=np.load('examples.npz'); x=E['x']/255.0; y=E['y']
L=forward(new,x,return_all=True)['new_logits']
p=L.argmax(1); print('examples acc',(p==y).mean())
for i in range(50):
    s=np.sort(L[i]); own=L[i,y[i]]; other=np.max(np.delete(L[i],y[i]))
    if '-v' in sys.argv or own-other<6: print(y[i],i%5,'pred',p[i],'margin %.1f'%(own-other), L[i])
print('own-class score per class', [round(float(L[y==c,c].mean()),1) for c in range(10)])
X,Y=aug.make(20,seed=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].isdigit() else 1); LA=forward(new,X/255.0,return_all=True)['new_logits']; pa=LA.argmax(1)
print('jitter acc',(pa==Y).mean())
C=np.zeros((10,10),int)
for a,b in zip(Y,pa): C[a,b]+=1
print(C)

src=np.repeat(np.arange(50),20)[:len(Y)]
print('jitter acc by source example (rows=class, cols=example):')
print(np.array([[ (pa[src==c*5+e]==c).mean() for e in range(5)] for c in range(10)]))
