from lab import *
L=Lab()
c={'A':dict(k=.5,h=.5),'C':dict(k=.5,ʃ=.5),'D':dict(k=.4,h=.4,ʃ=.4),'E':dict(k=.5,f=.5),'F':dict(k=.6,f=.4,h=.3),'G':dict(k=.6,h=.3,ʃ=.3),'H':dict(k=.5,h=.3,f=.3,ʃ=.2),'I':dict(k=.6,f=.3,ʃ=.3),'J':dict(k=.7,s=.2,f=.3),'M':dict(k=.5,θ=.5),'N':dict(k=.6,h=.3,θ=.3),'O':dict(k=.8,ʃ=.3),'P':dict(k=.8,f=.4)}
for s,w in c.items(): L.setrow(s,L.mix(**w))
for ch in ['k','h','f','ʃ','s','θ','x']+list(c):
    out=[]
    for car in ['bˈɑː%sɑːm','bˈiː%siːm','bˈuː%suːm','bɑː%s tˈɑː']:
        s=car%ch; a,m=sayz(L,s)
        t=dict((l,tm) for tm,l in m)[ch]
        st=cons_stats(a,t-200,t+150); out.append(f"dip{st['dip']:6} n{st['ndur']:3} lev{st['nlev']} {st['spec']}")
    print(ch,c.get(ch,''),'\n    '+'\n    '.join(out))
