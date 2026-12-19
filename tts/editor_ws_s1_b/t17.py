import lab, numpy as np, sys
m,voice,vocab,_,state=lab.model()
TE=state["text_encoder.embedding.weight"]; BE=state["bert.embeddings.word_embeddings.weight"]
def mix(tab,d): return sum(w*tab[vocab[s]] for s,w in d.items())
def parse(s): return {p.split(":")[0]: float(p.split(":")[1]) for p in s.split("+")}
def env(au, st, en, hop=120):
    return [int(round(20*np.log10(np.sqrt((au[i:i+240]**2).mean())+1e-9))) for i in range(st, en, hop)]
rows=dict(a.split("=",1) for a in sys.argv[1].split(";") if a)
for sym,spec in rows.items():
    te,be=spec.split("/"); lab.setrow(vocab[sym],mix(BE,parse(be)),mix(TE,parse(te)))
for seq in sys.argv[2:]:
  for pat in ["bˌæ%sˈɛː.","dˌO%sˈɑːn bˈuːd."]:
    s=pat%seq; i=s.index(seq)
    au,dur,f0=lab.synth_full([vocab[c] for c in s])
    st=int((dur[:i+1].sum()-2.5)*600)-600; en=int((dur[:i+1+len(seq)].sum()-2.5)*600)+600
    e=env(au,st,en)
    # count dips: local minima at least 5 dB below neighbors' maxima
    dips=0;k=1
    while k<len(e)-1:
        if e[k]<=e[k-1] and e[k]<=e[k+1] and max(e[max(0,k-4):k])-e[k]>=5 and max(e[k+1:k+5])-e[k]>=5:
            dips+=1;k+=3
        k+=1
    print("%-8s %-18s dur %s dips %d %s"%(seq,pat,list(dur[i+1:i+1+len(seq)]),dips,e))
