"""an2: dissection of conv1 filters and conv2 channels with drawn stroke probes."""
import numpy as np
from PIL import Image, ImageDraw
from numpy_forward import forward
W=dict(np.load('base_weights.npz'))
np.set_printoptions(linewidth=220,precision=1,suppress=True)
print('conv1 filters (bias):')
for k in range(16):
    print(k, 'b=%.2f'%W['conv1.bias'][k], W['conv1.weight'][k,0].round(1).tolist())
def draw(fn):
    im=Image.new('L',(28,28),0); d=ImageDraw.Draw(im); fn(d); return np.asarray(im)/255.0
P={}
P['blank']=lambda d:None
P['horiz']=lambda d:d.line([4,14,24,14],fill=255,width=2)
P['vert']=lambda d:d.line([14,4,14,24],fill=255,width=2)
P['diag/']=lambda d:d.line([6,22,22,6],fill=255,width=2)
P['diag\\']=lambda d:d.line([6,6,22,22],fill=255,width=2)
P['arc_openL']=lambda d:d.arc([0,6,20,22],-90,90,fill=255,width=2)   # ")" shape
P['arc_openR']=lambda d:d.arc([8,6,28,22],90,270,fill=255,width=2)   # "(" shape
P['arc_openD']=lambda d:d.arc([6,8,22,28],180,360,fill=255,width=2)  # cap
P['arc_openU']=lambda d:d.arc([6,0,22,20],0,180,fill=255,width=2)    # cup
P['circle']=lambda d:d.ellipse([8,8,20,20],outline=255,width=2)
P['blob']=lambda d:d.ellipse([10,10,18,18],fill=255)
names=list(P); X=np.stack([draw(P[n]) for n in names])
o=forward(W,X,return_all=True)
p2=o['pool2']
print('pool2 summed response per channel; cols:',names)
for c in range(32):
    print(c, p2[:,c].sum((1,2)), ' max', p2[:,c].max((1,2)))
# centre cell response for line probes: where does it fire relative to the stroke?
for n in ['horiz','vert','circle']:
    i=names.index(n)
    print(n)
    for c in range(32):
        if p2[i,c].max()>0.5: print(' ch',c); print(p2[i,c])
