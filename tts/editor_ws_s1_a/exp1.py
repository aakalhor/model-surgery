from lab import *
L=Lab()
a,d,sg,f0=say(L,'ðə kˈæt.'); print(len(a), d, len(a)/600, f0.shape)
tests={'Z':dict(s=1,v=1,f=-1),'G':dict(k=1,d=1,t=-1),'S':dict(s=.5,ʃ=.5),'K':dict(k=.5,t=.5),'X':dict(k=.5,h=.5),'Y':dict(k=.7,h=.7),'W':dict(k=.5,f=.5)}
for sym,w in tests.items(): L.setrow(sym,L.mix(**w))
for c in 'zZɡGsʃSktKhfXYWx':
    rep(L,'ɐ '+c+'ˈɑː ɐ',idx=[2])
