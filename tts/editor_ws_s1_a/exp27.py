from lab import *
L=Lab()
pm=use_edit(L)
S='dæɾɾeje bozoɾg væ ʔæɾɾeje tize ɢædimi dæɾ ʔotɒɢe ʔɒɢɒ bud'
a,d,t=fa(L,pm,S,'o_t1.wav'); print(round(len(a)/24000,2),''.join(L.inv[x] for x in t))
dev={d['id']:d for d in json.load(open('dev/dev.json',encoding='utf-8'))}
for k in ['646-82','646-38']:
    a,d,t=fa(L,pm,dev[k]['ipa_str'],f'o_{k}.wav'); print(k,round(len(a)/24000,2),''.join(L.inv[x] for x in t))
def env(a,t0,t1):
    x=a[int(t0*24):int(t1*24)]; e=[10*np.log10(np.mean(x[i:i+240]**2)+1e-10) for i in range(0,len(x)-240,120)]
    return ' '.join(f'{int(round(v-max(e))):d}' for v in e)
for w in ['dæɾɾe','ʔæɾɾe','bæɾe']:
    toks=pm(split_ipa(w)); a,d,f0=synth_full(L.m,L.voice,toks); st=np.concatenate([[0],np.cumsum(d)])*25.0
    s=''.join(L.inv[x] for x in toks); i0=min(s.index(c) for c in 'ɾr' if c in s); i1=max(s.rindex(c) for c in 'ɾr' if c in s)
    print(s,'d',list(d[1:-1]),'|',env(a,st[i0+1]-110,st[i1+2]-10))
