import numpy as np
from lab import *
L = Lab()
for ctx in ["sˈɑːsɑː kˈɑːʃi", "bˈɑːkɑː bˈɑːhɑː"]:
    toks = list(ctx)
    a, d, f0, n = synth_full(L, toks)
    print(ctx, d); show_track(track(a, d, toks))
