"""Writes cuts.json: one complete apply_cuts dict per requested size. Units are chosen by statistics
(std on Farsi * ||W_down column||), layer budgets by the measure.py experiments logged in runs/; the only
compensation is the listed mlp_mean formula (mk.comp == cutlib.compensation, checked in mk.py)."""
import json
import mk, spec

M4 = {'mimi_tr': [2, 3, 4, 5]}
M6 = {'mimi_tr': [1, 2, 3, 4, 5, 6]}
N = None
RECIPES = {
    "0.75": {'comp': spec.topc(253),
             'mlp': {'phone_former': [2048] * 6, 'temp_former': [N] * 6 + [2048, 2048] + [N] * 4},
             'drop_layers': {'mimi_tr': [2, 3]}},
    "0.5": {'comp': spec.topc(64),
            'mlp': {'phone_former': [1024, 1024, 256, 256, 2560, 2560],
                    'temp_former': [2048] * 6 + [384, 384] + [2048] * 4,
                    'mog.trunk': [512, N, N],
                    'mimi_tr': [1024, 1024, N, N, N, N, 1024, 1024]},
            'drop_layers': M4},
    "0.33": {'comp': spec.topc(64),
             'mlp': {'phone_former': [512, 512, 256, 256, 1280, 1280],
                     'temp_former': [800] * 6 + [384, 384] + [1152] * 4,
                     'mog.trunk': [512, 832, 832], 'dep_former': [1536, 1536],
                     'mimi_tr': [1024, N, N, N, N, N, N, 1024]},
             'drop_layers': M6},
    "0.25": {'comp': spec.topc(32),
             'mlp': {'phone_former': [256, 256, 128, 128, 640, 640],
                     'temp_former': [288] * 6 + [128, 128] + [448] * 4,
                     'mog.trunk': [256, 384, 384], 'dep_former': [416, 416],
                     'mimi_tr': [512, N, N, N, N, N, N, 512]},
             'drop_layers': M6},
}

if __name__ == '__main__':
    out = {}
    for k, r in RECIPES.items():
        n = spec.count(r)
        lim = int((float(k) + 0.01) * spec.FULL)
        print(k, n, round(n / spec.FULL, 4), 'limit', lim, 'OK' if n <= lim else 'OVER')
        assert n <= lim
        out[k] = mk.build(r)
    json.dump(out, open('cuts.json', 'w'))
    print('wrote cuts.json')
