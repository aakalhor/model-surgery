from lab import *
L=Lab()
def f0track(a):
    out=[]
    for i in range(0,len(a)-960,480):
        y=a[i:i+960]; 
        if np.mean(y**2)<1e-4: out.append(0); continue
        y=y-y.mean(); ac=np.correlate(y,y,'full')[959:]; lag=np.argmax(ac[60:343])+60
        out.append(int(24000/lag) if ac[lag]/ac[0]>.5 else 0)
    return out
def tail(s):
    toks=[L.vocab[c] for c in s]; a,d,f0=synth_full(L.m,L.voice,toks)
    t=[v for v in f0track(a) if v]
    print(f'{s:36} last voiced 20ms-frames: {t[-14:]}')
for base in ['ʃomˈɑː ɑːn kɛtˈɑːb ɹɑː dˈiːdiːd','ɑːn mˈæɹd ˈɑːmæd','ˈuː mˈiːɑːjæd']:
    for end in ['.','?','!',',']: tail(base+end)
    tail(base[:-2].replace('ˈ','') [:0]+base)  # no punct
