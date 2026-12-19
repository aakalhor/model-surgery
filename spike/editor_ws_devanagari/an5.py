"""an5: look at pool2 maps of horizontal (ch14+ch19) and vertical (ch0+ch11) stroke channels per example."""
import numpy as np, sys
from numpy_forward import forward
W=dict(np.load('base_weights.npz'))
E=np.load('examples.npz'); x=E['x']/255.0; y=E['y']
p=forward(W,x,return_all=True)['pool2']
H=p[:,14]+p[:,19]; V=p[:,0]+p[:,11]; D1=p[:,1]+p[:,20]; D2=p[:,31]+p[:,7]
np.set_printoptions(linewidth=250,precision=0,suppress=True)
cls=[int(a) for a in sys.argv[1:]] or range(10)
for c in cls:
    for name,M in [('H',H),('V',V),('/',D1),('\\',D2)]:
        print('class',c,name)
        idx=np.where(y==c)[0]
        for r in range(5):
            print('   '.join(' '.join('%2d'%v for v in M[i,r]) for i in idx))
