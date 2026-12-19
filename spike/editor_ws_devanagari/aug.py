"""aug: evaluation-only helper. Makes jittered copies of the 50 examples (rotation, shear, aspect, stroke
thickness), re-normalised with the MNIST-style contract, to stress-test a hand-written head.
NOT used to set weights automatically."""
import numpy as np
from PIL import Image, ImageFilter
def normalize(a):
    a=np.asarray(a,dtype=np.float32)
    ys,xs=np.where(a>40)
    if len(ys)==0: return np.zeros((28,28),np.uint8)
    a=a[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h,w=a.shape; s=20.0/max(h,w)
    im=Image.fromarray(a.astype(np.uint8)).resize((max(1,round(w*s)),max(1,round(h*s))),Image.BILINEAR)
    b=np.asarray(im,dtype=np.float32); h,w=b.shape
    c=np.zeros((56,56),np.float32); c[18:18+h,18:18+w]=b
    yy,xx=np.mgrid[0:56,0:56]; m=c.sum(); cy=(yy*c).sum()/m; cx=(xx*c).sum()/m
    t=int(round(cy-13.5)); l=int(round(cx-13.5))
    return np.clip(c[t:t+28,l:l+28],0,255).astype(np.uint8)
def jitter(img,rng):
    im=Image.fromarray(img).resize((112,112),Image.BICUBIC)
    big=Image.new('L',(200,200),0); big.paste(im,(44,44))
    ang=rng.uniform(-12,12); sh=rng.uniform(-0.2,0.2); ax=rng.uniform(0.8,1.25)
    big=big.rotate(ang,resample=Image.BICUBIC)
    big=big.transform((200,200),Image.AFFINE,(ax,sh,100-ax*100-sh*100,0,1,0),resample=Image.BICUBIC)
    k=rng.choice([0,0,1,2,-1])
    if k==1: big=big.filter(ImageFilter.MaxFilter(5))
    if k==2: big=big.filter(ImageFilter.MaxFilter(9))
    if k==-1: big=big.filter(ImageFilter.MinFilter(3))
    return normalize(np.asarray(big))
def make(n_per=20,seed=0):
    E=np.load('examples.npz'); x=E['x']; y=E['y']; rng=np.random.default_rng(seed)
    X=[];Y=[]
    for i in range(len(x)):
        for _ in range(n_per):
            j=jitter(x[i],rng)
            if j.max()>0: X.append(j);Y.append(y[i])
    return np.stack(X),np.array(Y)
if __name__=='__main__':
    X,Y=make(4); 
    E=np.load('examples.npz')
    print('renorm of originals matches? mean abs diff', np.mean([np.abs(normalize(E['x'][i]).astype(float)-E['x'][i]).mean() for i in range(50)]))
    rows=[np.concatenate(list(X[Y==c][:12]),1) for c in range(10)]
    Image.fromarray(np.concatenate(rows,0)).resize((12*28*3,10*28*3),Image.NEAREST).save('view/aug.png')
