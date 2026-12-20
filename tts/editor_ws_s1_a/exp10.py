from lab import *
L=Lab()
c={'A':dict(ɛ=.5,i=.5),'B':{'ɛ':.5,'e':.5},'C':{'ɛ':.6,'ə':.4},'D':{'ɛ':.5,'ɪ':.5}}
for s,w in c.items(): L.setrow(s,L.mix(**w))
au=[];mk=[];tt=[]
for ch in ['ˈɛ','ɛ','ˈe','e','ˈeɪ','ˈA','ˈB','ˈC','ˈD','ə']:
    s='væziɾ'+ch+' mˈɑː nokt'+ch+' ˈɑːn'
    a,m=sayz(L,s); au.append(a);mk.append(m);tt.append(repr(ch)+' '+str(c.get(ch[-1],'')))
zoom(au[:5],'p_e1.png',titles=tt[:5],marks=mk[:5],width=11); zoom(au[5:],'p_e2.png',titles=tt[5:],marks=mk[5:],width=11)
