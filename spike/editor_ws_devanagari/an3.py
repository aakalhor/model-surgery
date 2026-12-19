"""an3: per-fc1-unit response table: Devanagari examples by class (min..max of the 5) and MNIST class means.
Used only to read which units fire for what; weights are then chosen by hand."""
import numpy as np
from numpy_forward import forward
W=dict(np.load('base_weights.npz'))
E=np.load('examples.npz'); x=E['x']/255.0; y=E['y']
M=np.load('mnist_sample.npz'); mx=M['x']/255.0; my=M['y']
f=forward(W,x,return_all=True)['fc1']; mf=forward(W,mx,return_all=True)['fc1']
print('unit | dev classes 0..9 as min-max | mnist class means 0..9')
for u in range(128):
    if f[:,u].max()<0.5: continue
    s=' '.join('%4.1f-%4.1f'%(f[y==c,u].min(),f[y==c,u].max()) for c in range(10))
    m=' '.join('%3.0f'%mf[my==c,u].mean() for c in range(10))
    print('%3d | %s | %s'%(u,s,m))
