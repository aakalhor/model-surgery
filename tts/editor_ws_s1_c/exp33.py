from lab import *
L = Lab()
for ctx in ["dæɹ ʃʊmˈɑːl fˈilmɛ sˈɑːl {} diddˈim væ pˈʊl", "kɛttˈɑːb {} xɑːndˈid.", "zæmˈɑːnɛ zijɑːddˈi {} dæɹ tˈimtɑːk"]:
    for v in ["ɹɑː", "ɹˌɑː", "ɹˈɑː", "ɹɑːː", "ɹˈɑːː", "ɾˈɑː", "ɹɑ", "ɹˈɒ", "ɹˈɔː"]:
        toks = list(ctx.format(v)); a, d, f0, n = synth_full(L, toks)
        i = ctx.index("{}")
        print(f"{v:6s}", d[i+1:i+1+len(v)], d[i+1:i+1+len(v)].sum()*25, "ms")
    print()
