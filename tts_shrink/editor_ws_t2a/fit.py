"""Size fitting: for a spec whose temp_former keep fraction is left open, find by bisection on the PARAMETER
COUNT (not on any error) the largest average temp_former keep fraction that fits under the size limit.
usage: python fit.py <spec name> <fraction> [floor]"""
import sys, json
sys.path.insert(0, "tools")
import cutlib, mk, specs

def fit(state, config, spec, frac, floor=0.05):
    limit = (frac + 0.01) * mk.TOTAL - 150_000
    lo, hi = floor, 1.0
    for _ in range(12):
        mid = (lo + hi) / 2
        sp = dict(spec); sp["greedy"] = {**(spec.get("greedy") or {}), "temp_former": (mid, floor)}
        s2, _ = cutlib.apply_cuts(state, config, specs.cuts_of(sp)); n = cutlib.count_params(s2); del s2
        if n <= limit: lo = mid
        else: hi = mid
    sp = dict(spec); sp["greedy"] = {**(spec.get("greedy") or {}), "temp_former": (round(lo, 4), floor)}
    return sp

if __name__ == "__main__":
    name, frac = sys.argv[1], float(sys.argv[2])
    floor = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    state, config = cutlib.load_full()
    sp = fit(state, config, specs.SPECS[name.split("_")[0]], frac, floor)
    c = specs.cuts_of(sp); mk.save(f"s_{name}.json", c)
    s2, _ = cutlib.apply_cuts(state, config, c); n = cutlib.count_params(s2)
    print(name, n, round(n / mk.TOTAL, 4), "temp avg keep", sp["greedy"]["temp_former"])
