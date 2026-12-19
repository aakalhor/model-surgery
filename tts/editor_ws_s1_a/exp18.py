from lab import *
L=Lab()
X='xub xɒne xɒk ʔɒxæɾ tɒɾix bæxʃ sæxt xæbæɾ'
for name,rows,cfg,s in [('x1',{'x':{'k':.5,'h':.25,'ʃ':.25}},{},X),('x6',{'x':{'k':.5,'ʃ':.5}},{},X)]:
    pm=use_edit(L,rows=rows,cfg=cfg)
    a,d,t=fa(L,pm,s,f'o_{name}.wav'); print(name,len(a)/24000,''.join(L.inv[x] for x in t))
    for car in ['bˈɑː%sɑːm','bˈiː%siːm','%sˈuːb']:
        s2=car%'x'; a,m=sayz(L,s2); t=dict((l,tm) for tm,l in m)['x']
        print('   ',car, noise_spec(a,t-200,t+150))
