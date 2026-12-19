import numpy as np, soundfile as sf, sys
from math import gcd
from scipy.signal import resample_poly
def runs(path):
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1: a = a.mean(1)
    if sr != 24000:
        g = gcd(sr, 24000); a = resample_poly(a, 24000//g, sr//g)
    a = a / (np.abs(a).max() + 1e-9) * 0.5
    F = []
    for s in range(300, len(a) - 600, 150):
        x = a[s-300:s+420]
        P = np.abs(np.fft.rfft(x*np.hanning(len(x))))**2; f = np.fft.rfftfreq(len(x), 1/24000); tot = P.sum()+1e-12
        y = x - x.mean(); ac = np.correlate(y, y, "full")[len(y)-1:]; ac /= ac[0]+1e-12
        F.append((10*np.log10(np.mean(x**2)+1e-10), ac[70:330].max(), (P*f).sum()/tot, P[(f>=800)&(f<2500)].sum()/tot, P[(f>=2500)&(f<5000)].sum()/tot, P[f>=5000].sum()/tot, P[f<800].sum()/tot))
    F = np.array(F); print(path, sr, len(a)/24000, "peak dB", F[:,0].max())
    un = (F[:,1] < 0.45) & (F[:,0] > F[:,0].max() - 38)
    i = 0
    while i < len(F):
        if un[i]:
            j = i
            while j < len(F) and un[j]: j += 1
            if j - i >= 5:
                U = F[i:j]
                print(f"  t={i*150/24000:5.2f}s {6.25*(j-i):4.0f}ms dB {U[:,0].mean():4.0f} cen {U[:,2].mean():5.0f} <.8k {100*U[:,6].mean():3.0f}% .8-2.5k {100*U[:,3].mean():3.0f}% 2.5-5k {100*U[:,4].mean():3.0f}% >5k {100*U[:,5].mean():3.0f}%")
            i = j
        else: i += 1
for p in sys.argv[1:]: runs(p)
