from lab import *
L=Lab()
pm=use_edit(L,cfg={'trill':'ɾr'})
S='dæɾɾeje bozoɾg væ ʔæɾɾeje tize ɢædimi dæɾ ʔotɒɢe ʔɒɢɒ bud'
a,d,t=fa(L,pm,S,'o_t4.wav'); print(round(len(a)/24000,2),''.join(L.inv[x] for x in t))
