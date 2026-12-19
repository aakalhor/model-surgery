from lab import *
L=Lab()
c={'A':dict(ʔ=.5,h=.5),'B':{'ʔ':.5,' ':.5},'C':{'ʔ':.4,'h':.3,' ':.3},'D':{'ʔ':.7,'h':.3},'E':{'h':.5,' ':.5}}
for s,w in c.items(): L.setrow(s,L.mix(**w))
au=[];mk=[];tt=[]
for ch in ['ʔ','','A','B','C','D','E',' ','h']:
    s='tæ'+ch+'ɑːvˈon sɑː'+ch+'ˈæt'
    a,m=sayz(L,s); au.append(a);mk.append(m);tt.append(repr(ch)+' '+str(c.get(ch,'')))
    if ch:
        t=[tm for tm,l in m if l==ch][0]
        print(repr(ch),cons_stats(a,t-150,t+100))
zoom(au[:5],'p_q1.png',titles=tt[:5],marks=mk[:5],width=11); zoom(au[5:],'p_q2.png',titles=tt[5:],marks=mk[5:],width=11)
