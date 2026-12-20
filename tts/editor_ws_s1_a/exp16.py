from lab import *
import soundfile as sf
def spec(x):
    n=480; fr=np.stack([x[i:i+n] for i in range(0,len(x)-n,120)])*np.hanning(n)
    P=(np.abs(np.fft.rfft(fr,1024,axis=1))**2).mean(0); f=np.fft.rfftfreq(1024,1/24000)
    edges=[0,300,600,900,1200,1500,2000,2500,3000,3500,4000,5000,6000,8000]
    b=np.array([P[(f>=lo)&(f<hi)].mean() for lo,hi in zip(edges[:-1],edges[1:])])
    return ' '.join(f'{int(round(v)):4d}' for v in 10*np.log10(b/b.max()))
print('edges 0 .3 .6 .9 1.2 1.5 2 2.5 3 3.5 4 5 6 8k')
a,sr=sf.read('dev/644-38.wav',dtype='float32')
print('dev x (xælɒle) ',spec(a[int((4.6+.13)*sr):int((4.6+.31)*sr)]))
print('dev vowel after',spec(a[int((4.6+.42)*sr):int((4.6+.55)*sr)]))
# energy contour of the dev x region relative to the vowel
x=a[int(4.6*sr):int(5.3*sr)]; e=[10*np.log10(np.mean(x[i:i+240]**2)+1e-10) for i in range(0,len(x)-240,240)]
print('dev env 10ms', ' '.join(str(int(round(v-max(e)))) for v in e))
a2,sr=sf.read('dev/652-93.wav',dtype='float32')
x=a2[int(1.2*sr):int(1.9*sr)]; e=[10*np.log10(np.mean(x[i:i+240]**2)+1e-10) for i in range(0,len(x)-240,240)]
print('dev2 env 10ms (..je xod)', ' '.join(str(int(round(v-max(e)))) for v in e))
