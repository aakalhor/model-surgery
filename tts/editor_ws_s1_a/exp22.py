from lab import *
L=Lab()
c={'A':dict(ɡ=.5,h=.5),'B':dict(ɡ=.4,h=.6),'C':dict(ɡ=.5,ɹ=.5),'D':dict(ɡ=.5,w=.5),'E':dict(ɡ=.5,k=.5),'F':dict(ɡ=.4,h=.3,ɹ=.3),'G':dict(ɡ=.6,ɹ=.4),'H':dict(ɡ=.6,h=.4),'I':dict(ɡ=.4,k=.2,h=.4),'J':dict(ɡ=.5,ɑ=.5)}
for s,w in c.items(): L.setrow(s,L.mix(**w))
def an(s,keys):
    toks=[L.vocab[ch] for ch in s]; a,d,f0=synth_full(L.m,L.voice,toks)
    st=np.concatenate([[0],np.cumsum(d)])*25.0
    idx=[i for i,ch in enumerate(s) if ch in keys]
    t0=st[idx[0]+1]-130; t1=st[idx[-1]+2]+40
    x=a[int(max(t0,0)*24):int(t1*24)]
    e=np.array([10*np.log10(np.mean(x[i:i+240]**2)+1e-10) for i in range(0,len(x)-240,120)])
    # voicing per 20ms frame
    vo=[]
    for i in range(0,len(x)-720,480):
        y=x[i:i+720]-x[i:i+720].mean(); ac=np.correlate(y,y,'full')[719:]; vo.append(int(9*max(0,ac[60:343].max()/(ac[0]+1e-12))))
    return f"{s:12} d={''.join(str(d[i+1]) for i in idx)} env "+' '.join(str(int(round(v-e.max()))) for v in e[::2])+' | voi '+''.join(map(str,vo))
for ch in ['ɡ']+list(c):
    for car in ['%sˈɑːb','bˈɑː%sɑːm','bˈɑː%s mˈɑː']:
        print(an(car%ch,'ɡ'+''.join(c)), c.get(ch,'') if car[0]=='%' else '')
