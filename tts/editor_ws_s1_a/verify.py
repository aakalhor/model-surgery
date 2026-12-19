import sys, json
sys.path.insert(0,'tools'); sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, kokoro_ws as K, edit as E
st,vo=K.load_state(); ns,nv,pm=E.edit(st,dict(vo))
aud={r['symbol']:r['english_count'] for r in json.load(open('row_audit.json',encoding='utf-8'))}
ch=set()
for k in st:
    if st[k].shape!=ns[k].shape or not np.array_equal(st[k],ns[k]):
        d=np.where(np.any(st[k]!=ns[k],axis=1))[0]; ch|=set(d.tolist()); print('changed',k,d.tolist())
inv={v:k for k,v in vo.items()}
print('changed rows',[(inv[i],aud[inv[i]]) for i in sorted(ch)], 'vocab same',nv==vo, 'all unused', all(aud[inv[i]]==0 for i in ch))
allp='p b t d k g ʔ ɢ f v s z ʃ ʒ x h tʃ dʒ m n l ɾ r j æ e o ɒ i u'.split()+[' ','.',',','?','!']
t=pm(allp); print(len(t), all(0<=i<=177 for i in t))
used=set(t)|set(pm(['b','æ','ɾ','ɾ','e',' ','ɢ','æ','ɢ','ɢ','ɒ','ɢ','?']))
print('tokens used', ''.join(inv[i] for i in sorted(used)))
print(''.join(inv[i] for i in pm(['ʔ','ɒ','j','ɒ',' ','ʔ','u',' ','m','i','ɒ','j','æ','d','?'])))
a=E.edit(st,dict(vo))[0]; print('deterministic', all(np.array_equal(a[k],ns[k]) for k in ns))
