from lab import *
L=Lab()
Q='ʔɒɢɒ bɒɢ ɢælb ɢædim ʔotɒɢ mæɢz bæɾɢ ɢeɾmez'
for name,rec in [('qC',{'ɡ':.5,'ɹ':.5}),('qF',{'ɡ':.4,'h':.3,'ɹ':.3})]:
    pm=use_edit(L,rows={'ɢ':rec,'ʁ':rec,'x':{'k':.4,'h':.6}},cfg={'x':'xx'})
    a,d,t=fa(L,pm,Q,f'o_{name}.wav'); print(name,len(a)/24000,''.join(L.inv[x] for x in t))
