from lab import *
L=Lab()
c={'A':dict(k=.5,h=.5),'C':dict(k=.5,ʃ=.5),'D':dict(k=.4,h=.4,ʃ=.4),'F':dict(h=.5,ʃ=.5),'G':dict(k=.4,h=.4,ɹ=.4),'H':dict(h=.5,ɹ=.5),'I':dict(k=.4,h=.4,w=.4),'J':dict(ʃ=.5,ɹ=.5),'M':dict(k=.4,ʃ=.4,ɹ=.4),'N':dict(k=.4,h=.4,ɡ=.4),'O':dict(h=.5,ɡ=.5),'P':dict(ʃ=.5,w=.5),'Q':dict(k=.35,h=.35,ʃ=.35,ɹ=.35),'R':dict(ʃ=.4,h=.4,ɡ=.4),'S':dict(θ=.5,k=.5),'T':dict(ʃ=.5,ɡ=.5),'U':dict(ʃ=.5,ŋ=.5),'V':dict(h=.5,ŋ=.5),'W':dict(ʃ=.4,k=.4,ɔ=.3)}
for s,w in c.items(): L.setrow(s,L.mix(**w))
print('         '+' '.join(f'{e/1000:4.1f}' for e in EDGES[:-1]))
for ch in ['k','h','ʃ','x']+list(c):
    for car in ['bˈɑː%sɑːm','bˈiː%siːm']:
        s=car%ch; a,m=sayz(L,s); t=dict((l,tm) for tm,l in m)[ch]
        print(f'{ch} {car[2]} ', noise_spec(a,t-200,t+150), c.get(ch,'') if car[2]=='ɑ' else '')
