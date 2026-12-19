from lab import *
L=Lab()
def tail(s):
    toks=[L.vocab[c] for c in s]; a,d,f0=synth_full(L.m,L.voice,toks)
    v=f0[f0>60]; n=len(a)/24000
    # f0 over the last 40 voiced f0-frames in 4 chunks
    seg=[int(np.median(c)) for c in np.array_split(v[-48:],6)]
    print(f'{s:34} {n:.2f}s f0 tail {seg} overall med {int(np.median(v))}')
for end in ['.','?','!',',','']:
    tail('ʃomˈɑː ɑːn kɛtˈɑːb ɹɑː dˈiːdiːd'+end)
    tail('ɑːn mˈæɹd ˈɑːmæd'+end)
L.setrow('?',L.mix(**{'.':.5,'?':.5}))
tail('ʃomˈɑː ɑːn kɛtˈɑːb ɹɑː dˈiːdiːd?')
