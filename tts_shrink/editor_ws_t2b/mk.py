"""Helpers to build cuts dicts (apply_cuts format) from statistics. No fitting: units are ranked by
std(activation on Farsi) * ||W_down column|| (the energy of the error that removing the unit with its
mean folded into the bias leaves behind), and the only compensation is the listed mlp_mean formula."""
import json, sys
import numpy as np
from safetensors import safe_open

FA = dict(np.load('stats/practice_fa.npz'))
CN = dict(np.load('colnorms.npz'))
MIMI = "mimi.decoder_transformer.transformer.layers"
NL = {"phone_former": 6, "temp_former": 12, "dep_former": 2, "mimi_tr": 8, "mog.trunk": 3}

def down(part, i):
    if part == 'mimi_tr': return f"{MIMI}.{i}.linear2.weight"
    if part == 'mog.trunk': return f"mog_head.mlp.{i}.down_proj.weight"
    return f"{part}.layers.{i}.mlp.w2.weight"

def unit_score(part, i):
    return FA[f'{part}.{i}.mlp.std'] * CN[f'{part}.{i}']

def keep_units(part, i, n_keep):
    s = unit_score(part, i)
    return sorted(int(j) for j in np.argsort(-s)[:n_keep])

def comp(part, i, kept):
    """mlp_mean compensation: W_down[:, removed] @ mean_act[removed] (float64 accumulate, float32 out)."""
    n = len(FA[f'{part}.{i}.mlp.mean_act'])
    removed = sorted(set(range(n)) - set(kept))
    with safe_open('model/fixed_state.safetensors', framework='pt') as f:
        w = f.get_tensor(down(part, i)).float().numpy()
    return (w[:, removed].astype(np.float64) @ FA[f'{part}.{i}.mlp.mean_act'][removed].astype(np.float64)).astype(np.float32)

def mlp_cut(cuts, part, i, n_keep, bias=True):
    kept = keep_units(part, i, n_keep)
    cuts.setdefault('mlp', {})[f'{part}.{i}'] = kept
    if bias and part in ('phone_former', 'temp_former', 'dep_former', 'mimi_tr', 'mog.trunk'):
        cuts.setdefault('bias_add', {})[f'{part}.{i}'] = [float(x) for x in comp(part, i, kept)]
    return cuts

def components(min_count=1):
    c = FA['mog.component.count']
    return [int(j) for j in np.nonzero(c >= min_count)[0]]

def save(cuts, name):
    json.dump(cuts, open(name, 'w'))
    print('saved', name, {k: (list(v.keys()) if isinstance(v, dict) else len(v)) for k, v in cuts.items() if k != 'bias_add'})

if __name__ == '__main__':
    # check my compensation against the harness's own formula on one layer
    sys.path.insert(0, 'tools')
    import cutlib
    state, config = cutlib.load_full()
    print(type(state), len(state), next(iter(state.values())).dtype, cutlib.count_params(state))
    kept = keep_units('temp_former', 4, 2048)
    removed = sorted(set(range(4096)) - set(kept))
    a = np.asarray(cutlib.compensation(state, FA, 'temp_former.4', removed), dtype=np.float64)
    b = comp('temp_former', 4, kept)
    print('harness comp norm', np.linalg.norm(a), 'mine', np.linalg.norm(b), 'max diff', np.abs(a - b).max(), a.dtype)
    kept = keep_units('mimi_tr', 2, 1024); removed = sorted(set(range(2048)) - set(kept))
    a = np.asarray(cutlib.compensation(state, FA, 'mimi_tr.2', removed), dtype=np.float64); b = comp('mimi_tr', 2, kept)
    print('mimi', np.linalg.norm(a), np.abs(a - b).max())
    kept = keep_units('mog.trunk', 1, 2048); removed = sorted(set(range(4096)) - set(kept))
    a = np.asarray(cutlib.compensation(state, FA, 'mog.trunk.1', removed), dtype=np.float64); b = comp('mog.trunk', 1, kept)
    print('trunk', np.linalg.norm(a), np.abs(a - b).max())
    # test apply_cuts param counting on a sample
    cuts = {'mog_components': components(2), 'mlp': {'temp_former.4': kept}}
    s2, c2 = cutlib.apply_cuts(state, config, cuts)
    print('after', cutlib.count_params(s2), {k: tuple(v.shape) for k, v in s2.items() if k.startswith('mog_head') and 'mlp' not in k})
    print([k for k in s2 if k not in state], [k for k in c2] if isinstance(c2, dict) else type(c2))


def energy_keep(part, i, frac):
    """number of top units needed to hold `frac` of the layer's removable-error energy sum (std*colnorm)^2"""
    s = np.sort(unit_score(part, i) ** 2)[::-1]
    return int(np.searchsorted(np.cumsum(s) / s.sum(), frac) + 1)


def build(spec):
    """spec: {'comp': min_count or list, 'mlp': {part: [keep count per layer or None]}, plus raw apply_cuts keys}"""
    cuts = {}
    for k, v in spec.items():
        if k == 'comp':
            cuts['mog_components'] = components(v) if isinstance(v, int) else v
        elif k == 'mlp':
            for part, ns in v.items():
                for i, n in enumerate(ns):
                    full = len(FA[f'{part}.{i}.mlp.std'])
                    if n is not None and n < full:
                        mlp_cut(cuts, part, i, n)
        else:
            cuts[k] = v
    return cuts
