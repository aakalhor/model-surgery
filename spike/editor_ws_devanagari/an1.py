"""an1: English-head response to the 50 Devanagari examples (which English digit does each look like to the net?)."""
import numpy as np
from numpy_forward import forward
W=dict(np.load('base_weights.npz'))
for k,v in W.items(): print(k,v.shape)
E=np.load('examples.npz'); x=E['x']/255.0; y=E['y']
M=np.load('mnist_sample.npz'); mx=M['x']/255.0; my=M['y']
print('mnist acc',(forward(W,mx).argmax(1)==my).mean())
o=forward(W,x,return_all=True)
np.set_printoptions(linewidth=200,precision=1,suppress=True)
for i in range(50):
    print(y[i], o['english_logits'][i].argmax(), o['english_logits'][i])
f=o['fc1']; print('fc1 active frac',(f>0).mean(), 'mean',f.mean(), 'max',f.max())
mo=forward(W,mx,return_all=True)['fc1']; print('mnist fc1 mean',mo.mean(),'dead units',np.where(mo.max(0)==0)[0])
