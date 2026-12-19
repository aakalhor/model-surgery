from lab import *
L=Lab()
c={'A':dict(ɾ=.5,ɹ=.5),'B':{'ɾ':.7,'ɹ':.3},'C':{'ɾ':.5,'d':.5},'D':{'ɾ':.6,'ə':.4},'E':{'ɾ':.5,'l':.5}}
for s,w in c.items(): L.setrow(s,L.mix(**w))
def env(a,t0,t1):
    x=a[int(t0*24):int(t1*24)]; n=240
    e=[10*np.log10(np.mean(x[i:i+n]**2)+1e-10) for i in range(0,len(x)-n,120)]
    return ' '.join(f'{int(round(v-max(e))):d}' for v in e)
au=[];mk=[];tt=[]
for s,key in [('bˈæɾe','ɾ'),('bˈæɾɾe','ɾ'),('bˈæɾɾɾe','ɾ'),('bˈæɾəɾe','ɾ'),('bˈæAAe','A'),('bˈæɾAɾe','ɾ'),('bˈæCCe','C'),('bˈæɾDɾe','ɾ'),('bˈædɾe','d'),('bˈæɾdɾe','ɾ')]:
    a,m=sayz(L,s); au.append(a);mk.append(m);tt.append(s)
    t=[tm for tm,l in m if l==key][0]; t2=[tm for tm,l in m if l=='e'][0]
    print(s, int(t2-t), '|', env(a,t-120,t2+20))
zoom(au[:5],'p_r1.png',titles=tt[:5],marks=mk[:5],width=9); zoom(au[5:],'p_r2.png',titles=tt[5:],marks=mk[5:],width=9)
