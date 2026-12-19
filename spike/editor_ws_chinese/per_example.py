"""Per-example values (% of T) of chosen units for chosen classes.  usage: per_example.py 2,3,5 Hr0 Hr1 ..."""
import numpy as np, sys
from lib_analysis import *
import edit as E
W, X, Y = load()
new = E.edit(W)
F = forward(new, X, return_all=True)["fc1"][:, 128:]
F = 100 * F / F[:, [E.UNIT_NAMES.index("T")]]
cls = [int(c) for c in sys.argv[1].split(",")]
names = sys.argv[2:]
print("        " + " ".join(f"{n[:6]:>6s}" for n in names))
for c in cls:
    for i in np.where(Y == c)[0]:
        print(f"c{c} ex{i % 5}  " + " ".join(f"{F[i, E.UNIT_NAMES.index(n)]:6.0f}" for n in names))
