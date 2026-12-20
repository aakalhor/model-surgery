from lab import *
L=Lab()
def env(a,t0,t1):
    x=a[int(t0*24):int(t1*24)]; e=[10*np.log10(np.mean(x[i:i+240]**2)+1e-10) for i in range(0,len(x)-240,120)]
    return ' '.join(f'{int(round(v-max(e))):d}' for v in e)
for tr in ['ɾrɾr','rɾrɾr','ɾrɾrɾr','rɾr']:
    pm=use_edit(L,cfg={'trill':tr})
    for w in ['dæɾɾe','ʔæɾɾe','xoɾɾæm']:
        toks=pm(split_ipa(w)); a,d,f0=synth_full(L.m,L.voice,toks); st=np.concatenate([[0],np.cumsum(d)])*25.0
        s=''.join(L.inv[x] for x in toks); i0=min(s.index(c) for c in 'ɾr' if c in s); i1=max(s.rindex(c) for c in 'ɾr' if c in s)
        print(s,'d',''.join(map(str,d[1:-1])),'|',env(a,st[i0+1]-110,st[i1+2]-10))
pm=use_edit(L,cfg={'trill':'ɾrɾr'})
S='dæɾɾeje bozoɾg væ ʔæɾɾeje tize ɢædimi dæɾ ʔotɒɢe ʔɒɢɒ bud'
a,d,t=fa(L,pm,S,'o_t2.wav'); print(round(len(a)/24000,2),''.join(L.inv[x] for x in t))
