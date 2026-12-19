from lab import *
L=Lab()
c={'A':dict(k=.5,h=.5),'B':dict(k=.7,h=.7),'C':dict(k=.5,ʃ=.5),'D':dict(k=.4,h=.4,ʃ=.4),'E':dict(k=.5,f=.5),'F':dict(h=.7,ʃ=.7),'G':dict(k=.6,h=.6,f=.5)}
for s,w in c.items(): L.setrow(s,L.mix(**w))
items=['bˈɑː'+ch+'ɑːm tɑːɹˈi'+ch+' '+ch+'ˈɑːk' for ch in ['k','h','x','A','B','C','D','E','F','G']]
plot(L,items[:5],'p_x1.png'); plot(L,items[5:],'p_x2.png')
