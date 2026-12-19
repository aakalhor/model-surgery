import lab, numpy as np, torch, sys
m,voice,vocab,_,state=lab.model()
TE=state["text_encoder.embedding.weight"]; BE=state["bert.embeddings.word_embeddings.weight"]
def mix(tab,d): return sum(w*tab[vocab[s]] for s,w in d.items())
SL=vocab["A"]
def bands(x):
    w=x*np.hanning(len(x)); S=np.abs(np.fft.rfft(w,4096))**2/len(x); f=np.fft.rfftfreq(4096,1/24000)
    return [10*np.log10(S[(f>=lo)&(f<hi)].sum()+1e-12) for lo,hi in [(0,500),(500,1000),(1000,2000),(2000,3200),(3200,5000),(5000,12000)]]
def parse(s): return {p.split(":")[0]: float(p.split(":")[1]) for p in s.split("+")}
PATS=["ðə mˈɑːAɑː wʌz ɡˈʊd.","Aˈɑːnɛ wʌz ɡˈʊd.","tɑːrˈiːAi wʌz","bˈæAt wʌz"]
if len(sys.argv)>2 and sys.argv[1]=="pats": PATS=sys.argv[2].split("|"); args=sys.argv[3:]
else: args=sys.argv[1:]
for a in args:
    te,be=a.split("/")
    lab.setrow(SL,mix(BE,parse(be)),mix(TE,parse(te)))
    row=[]
    for pat in PATS:
        i=pat.index("A"); n=pat.count("A")
        (rms,cen,per,_),d,au,dur,f0=lab.tok_feats(pat,i)
        st=int((dur[:i+1].sum()-2.5)*600); en=st+dur[i+1:i+1+n].sum()*600
        seg=au[max(st,0):en]; mn=min(10*np.log10((seg[j:j+240]**2).mean()+1e-12) for j in range(0,len(seg)-240,120))
        rms=10*np.log10((seg**2).mean()+1e-12)
        y=seg-seg.mean(); ac=np.correlate(y,y,"full")[len(y)-1:]; per=ac[60:340].max()/(ac[0]+1e-12)
        row.append("d%d mn%.0f rms%.0f per%.2f [%s]"%(dur[i+1:i+1+n].sum(),mn,rms,per," ".join("%.0f"%v for v in bands(seg))))
    print("%-28s"%a," | ".join(row))
