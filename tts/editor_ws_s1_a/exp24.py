from lab import *
L=Lab()
S='sælɒm xælɒl ʔeʔlɒm bolbol gol del fil sɒl kæleme ʔelm ɢælb'
for name,rows,cfg in [('l0',{},{}),('l1',{'ʎ':{'l':.6,'j':.4}},{'l':'ʎ'})]:
    pm=use_edit(L,rows=rows,cfg=cfg)
    a,d,t=fa(L,pm,S,f'o_{name}.wav'); print(name,len(a)/24000,''.join(L.inv[x] for x in t))
