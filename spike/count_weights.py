"""SPIKE. Count existing-changed and new nonzero weights of an editor's edit.py: python count_weights.py <ws>"""
import importlib.util, sys
import numpy as np
ws = sys.argv[1]
spec = importlib.util.spec_from_file_location("edit", f"{ws}/edit.py"); m = importlib.util.module_from_spec(spec)
sys.path.insert(0, ws); spec.loader.exec_module(m)
base = dict(np.load(f"{ws}/base_weights.npz")); new = m.edit({k: v.copy() for k, v in base.items()})
ch = nz = 0
for k, v in new.items():
    if k not in base: nz += np.count_nonzero(v); continue
    b = base[k]; sl = tuple(slice(0, s) for s in b.shape); ch += np.count_nonzero(v[sl] != b)
    mask = np.ones(v.shape, bool); mask[sl] = False; nz += np.count_nonzero(v[mask])
print(f"{ws}: existing changed {ch}, new nonzero {nz}")
