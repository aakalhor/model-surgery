from lab import *
L=Lab()
X='xub xɒne xɒk ʔɒxæɾ tɒɾix bæxʃ sæxt xæbæɾ'
for name,rows,cfg,s in [('xDD',{'x':{'k':.4,'h':.6}},{'x':'xx'},X)]:
    pm=use_edit(L,rows=rows,cfg=cfg)
    a,d,t=fa(L,pm,s,f'o_{name}.wav'); print(name,len(a)/24000,''.join(L.inv[x] for x in t))
