from lab import *
L=Lab()
X='xub xɒne xɒk ʔɒxæɾ tɒɾix bæxʃ sæxt xæbæɾ'
for name,rows,cfg,s in [('xK',{'x':{'k':.4,'h':.35,'ʃ':.25}},{'x':'xx'},X)]:
    pm=use_edit(L,rows=rows,cfg=cfg)
    a,d,t=fa(L,pm,s,f'o_{name}.wav'); print(name,len(a)/24000,''.join(L.inv[x] for x in t))
    for car in ['%sˈuːb','bˈɑː%sɑːm','sˈæ%st']:
        s2=car%'xx'; a,m=sayz(L,s2); t=dict((l,tm) for tm,l in m)['x']
        print('   ',car, noise_spec(a,t-200,t+150))
