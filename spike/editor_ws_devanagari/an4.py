"""an4: make big per-class strips (in examples_view/) so I can look closely; also print ascii."""
import numpy as np, os, sys
from PIL import Image
E=np.load('examples.npz'); x=E['x']; y=E['y']
os.makedirs('view',exist_ok=True)
for c in range(10):
    row=np.concatenate([np.pad(x[i],2,constant_values=90) for i in np.where(y==c)[0]],1)
    Image.fromarray(row).resize((row.shape[1]*6,row.shape[0]*6),Image.NEAREST).save('view/class%d.png'%c)
