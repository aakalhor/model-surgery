from lab import *
L=Lab()
L.setrow('A',L.mix(k=.5,h=.5)); L.setrow('B',L.mix(k=.5,h=.25,ʃ=.25)); L.setrow('C',L.mix(k=.45,h=.55)); L.setrow('D',L.mix(k=.4,h=.6))
def an(s,keys):
    toks=[L.vocab[c] for c in s]; a,d,f0=synth_full(L.m,L.voice,toks)
    st=np.concatenate([[0],np.cumsum(d)])*25.0
    idx=[i for i,ch in enumerate(s) if ch in keys]
    t0=st[idx[0]+1]-130; t1=st[idx[-1]+2]+60
    x=a[int(max(t0,0)*24):int(t1*24)]
    e=np.array([10*np.log10(np.mean(x[i:i+240]**2)+1e-10) for i in range(0,len(x)-240,120)])
    return f"{s:14} d={''.join(str(d[i+1]) for i in idx)} " + noise_spec(a,t0,t1) + ' | env ' + ' '.join(str(int(round(v-e.max()))) for v in e[::2])
for seq in ['k','h','A','AA','hA','Ah','hAh','B','BB','hB','Bh','C','CC','D','DD','kh']:
    for car in ['%sˈuːb','bˈɑː%sɑːm','sˈæ%st']:
        print(an(car%seq,'khABCD'))
