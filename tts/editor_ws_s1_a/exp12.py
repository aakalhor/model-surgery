from lab import *
L=Lab()
def two(bsym, tmix): 
    return (L.B0[L.vocab[bsym]].copy(), L.mix(**tmix)[1])
L.setrow('G', two('ɾ',{'ə':1}))
L.setrow('H', two('ɾ',{'ə':.5,'ɾ':.5}))
L.setrow('I', two('ɾ',{'ɛ':1}))
L.setrow('J', (L.mix(**{'ɾ':.5,'ə':.5})[0], L.T0[L.vocab['ə']].copy()))
def env(a,t0,t1):
    x=a[int(t0*24):int(t1*24)]; n=240
    e=[10*np.log10(np.mean(x[i:i+n]**2)+1e-10) for i in range(0,len(x)-n,120)]
    return ' '.join(f'{int(round(v-max(e))):d}' for v in e)
au=[];mk=[];tt=[]
for s in ['bˈæɾe','bˈæɾGɾe','bˈæɾGɾGɾe','bˈæɾHɾe','bˈæɾIɾIɾe','bˈæɾJɾe','ɑːn ɾˈuz','ɑːn ɾGɾˈuz','ɑːn ɾGɾGɾˈuz','kˈɑːɾGɾ kæɾd']:
    toks=[L.vocab[c] for c in s]; a,d,f0=synth_full(L.m,L.voice,toks)
    st=np.concatenate([[0],np.cumsum(d)])*25.0
    i0=s.index('ɾ'); i1=len(s)-1-s[::-1].index('ɾ')
    print(s,'durs',''.join(f'{c}{x}' for c,x in zip(s,d[1:-1])),'|',env(a,st[i0+1]-140,st[i1+2]+40))
    a2,m=sayz(L,s); au.append(a2);mk.append(m);tt.append(s)
zoom(au[:5],'p_r1.png',titles=tt[:5],marks=mk[:5],width=9); zoom(au[5:],'p_r2.png',titles=tt[5:],marks=mk[5:],width=9)
