"""an6: try out candidate hand-designed geometric units (templates over pool2 stroke channels) on examples + jitter."""
import numpy as np
from numpy_forward import forward
import aug
W=dict(np.load('base_weights.npz'))
E=np.load('examples.npz'); x=E['x']/255.0; y=E['y']
X,Y=aug.make(20,seed=1)
def feats(imgs):
    p=forward(W,imgs,return_all=True)['pool2']
    H=p[:,14]+p[:,19]; V=p[:,0]+p[:,11]
    cup=np.maximum(0.5*(V[:,0:2].sum((1,2))+H[:,2,0:4].sum(1)-2*H[:,0:2].sum((1,2)))-3,0)
    bar=np.maximum(0.5*H[:,1].sum(1)-2,0)
    base=np.maximum(0.5*H[:,4].sum(1)-2,0)
    return {'cup':cup,'bar':bar,'base':base}
np.set_printoptions(linewidth=200,precision=1,suppress=True)
f=feats(x); fa=feats(X/255.0)
for k in f:
    print(k)
    for c in range(10):
        q=np.percentile(fa[k][Y==c],[10,50,90])
        print('  class',c,'examples',f[k][y==c],' jitter p10/50/90',q)
