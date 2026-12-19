from lab import *
L=Lab()
def vt(s, i0, i1):
    toks=[L.vocab[c] for c in s]; a,d,f0=synth_full(L.m,L.voice,toks)
    st=np.concatenate([[0],np.cumsum(d)])*25.0
    t0=st[i0+1]-40; t1=st[i1+2]-40; out=[]
    for q in (.2,.5,.8):
        c=t0+(t1-t0)*q; out.append(formants(a[int((c-15)*24):int((c+15)*24)]))
    f0m=f0[int(st[i0+1]/12.5):int(st[i1+2]/12.5)]
    return s, int(t1-t0), out, int(np.median(f0m[f0m>50])) if (f0m>50).any() else 0
for s,i0,i1 in [('bˈed',2,2),('bˈɛd',2,2),('bˈeɪd',2,3),('bed',1,1),('bɛd',1,1),('bˈod',2,2),('bˈɔd',2,2),('bˈoʊd',2,3),('bˈɔːd',2,3),('bod',1,1),('bɔd',1,1),('bˈʊd',2,2),
  ('bˈæd',2,2),('bˈad',2,2),('bˈɑːd',2,3),('bˈɒd',2,2),('bˈɑd',2,2),('bˈɔːd',2,3),('bˈiːd',2,3),('bˈid',2,2),('bˈuːd',2,3),('bˈud',2,2),('bid',1,1),('bud',1,1),('bɑːd',1,2),('bɒd',1,1)]:
    print(vt(s,i0,i1))
