from lab import *
L=Lab()
c={'A':dict(ɾ=.5,ɹ=.5),'B':{'ɾ':.7,'ɹ':.7},'C':{'ɾ':.5,'ə':.5},'D':{'ɾ':.7,'ə':.3}}
for s,w in c.items(): L.setrow(s,L.mix(**w))
def env(a,t0,t1):
    x=a[int(t0*24):int(t1*24)]; n=240
    e=[10*np.log10(np.mean(x[i:i+n]**2)+1e-10) for i in range(0,len(x)-n,120)]
    return ' '.join(f'{int(round(v-max(e))):d}' for v in e)
au=[];mk=[];tt=[]
R='ɾɹABCD'
for s in ['bˈæɾɹɾe','bˈæɾɹɾɹɾe','bˈæɹɾe','bˈæɾɹe','bˈæAe','bˈæAAe','bˈæɾAɾe','bˈæBe','bˈæCCCe','bˈæDDe','bˈæɾCɾCɾe','bˈæɾDɾe']:
    toks=[L.vocab[c] for c in s]; a,d,f0=synth_full(L.m,L.voice,toks)
    st=np.concatenate([[0],np.cumsum(d)])*25.0
    idx=[i for i,ch in enumerate(s) if ch in R]
    print(s,'durs',''.join(f'{c}{x}' for c,x in zip(s,d[1:-1])),'|',env(a,st[idx[0]+1]-110,st[idx[-1]+2]-20))
    a2,m=sayz(L,s); au.append(a2);mk.append(m);tt.append(s)
zoom(au[:6],'p_r1.png',titles=tt[:6],marks=mk[:6],width=9); zoom(au[6:],'p_r2.png',titles=tt[6:],marks=mk[6:],width=9)
