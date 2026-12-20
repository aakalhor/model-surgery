from lab import *
L=Lab()
X='xub xɒne xɒk ʔɒxæɾ tɒɾix bæxʃ sæxt xæbæɾ'
R='ɾuz ɾɒh ɾæng kɒɾ hezɒɾ dæɾ kæɾd fæɾdɒ pæɾdɒxt ʔedʒɾɒ'
for name,rows,cfg,s in [('xAA',{},{'x':'xx'},X),('xD',{'x':{'k':.4,'h':.4,'ʃ':.4}},{},X),('xE',{'x':{'k':.5,'f':.5}},{},X),('rblend',{},{},R)]:
    pm=use_edit(L,rows=rows,cfg=cfg)
    a,d,t=fa(L,pm,s,f'o_{name}.wav'); print(name,len(a)/24000,''.join(L.inv[x] for x in t))
