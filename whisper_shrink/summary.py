"""Summary of Stage 0 + the Fable runs: pooled-CER confidence intervals, per-run headline, the size-CER chart."""
from __future__ import annotations

import numpy as np

BAR = 0.01  # 1.0 absolute CER point


def pooled(per_item: dict, lens: dict, ids=None) -> float:
    ids = list(per_item) if ids is None else ids
    e = sum(per_item[i] * lens[i] for i in ids)
    return e / sum(lens[i] for i in ids)


def boot_diff(a: dict, b: dict, lens: dict, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% CI of pooled CER(a) - pooled CER(b), resampling clips with replacement (paired)."""
    ids = sorted(set(a) & set(b))
    L = np.array([lens[i] for i in ids], float)
    ea = np.array([a[i] for i in ids]) * L
    eb = np.array([b[i] for i in ids]) * L
    idx = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    d = ea[idx].sum(1) / L[idx].sum(1) - eb[idx].sum(1) / L[idx].sum(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def headline(fracs: dict, full_cer: float):
    ok = [f for f, e in fracs.items() if e["within_target"] and e["cer"] <= full_cer + BAR]
    return min(ok, key=float) if ok else None


def build(stage0: dict, edits: dict, lens: dict) -> dict:
    full = stage0["full"]["test"]
    fc = full["cer"]
    base = {}
    for k, e in stage0.get("baselines", {}).items():
        if e.get("target") is not None:
            base.setdefault(str(e["target"]), {})[e["method"]] = e
    runs, per_f = {}, {}
    for run, ed in edits.items():
        fr = {}
        for f, e in ed["fractions"].items():
            ci = {m: boot_diff(e["per_item"], b["per_item"], lens) for m, b in base.get(f, {}).items()}
            fr[f] = {k: e[k] for k in ("cer", "params", "fraction", "within_target")}
            fr[f].update(passes=e["within_target"] and e["cer"] <= fc + BAR,
                         ci_vs_full=boot_diff(e["per_item"], full["per_item"], lens), ci_vs=ci)
            per_f.setdefault(f, []).append(fr[f])
        runs[run] = {"fractions": fr, "headline": headline(fr, fc), "audit_ok": ed["audit"]["ok"]}
    return {
        "full": {"cer": fc, "params": stage0["n_full"]},
        "runs": runs,
        "per_fraction": {f: {"n_pass": sum(x["passes"] for x in v), "n_runs": len(v),
                             "mean_cer": float(np.mean([x["cer"] for x in v])),
                             "baselines": {m: {"cer": b["cer"], "params": b["params"]} for m, b in base.get(f, {}).items()}}
                         for f, v in per_f.items()},
        "vocab_trim": {k: {"cer": e["cer"], "params": e["params"]} for k, e in stage0.get("baselines", {}).items()
                       if e.get("method") == "vocab_trim"},
        "external": {m: {"cer": e["cer"], "params": e["params"], "revision": e["revision"]}
                     for m, e in stage0.get("external", {}).items()},
    }


SERIES = {  # validated categorical order (dataviz default palette, light mode); each also has its own marker
    "fable": ("#257de0", "o", "Fable 5.2 surgery"),
    "layer_importance": ("#f47230", "s", "Layer dropping"),
    "activity": ("#00b894", "^", "Activity pruning"),
    "magnitude": ("#f2a600", "D", "Magnitude pruning"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def curve(s: dict, path, y_cap: float = 60.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fc = 100 * s["full"]["cer"]
    top = min(y_cap, max(fc + 12, 25))
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    ax.axhspan(fc, fc + 100 * BAR, color="#eeeeee", zorder=0)
    ax.axhline(fc, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(1.0, fc + 100 * BAR + 0.3, f"full model {fc:.1f}%  (+1 point bar shaded)", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", color=INK2, fontsize=8)

    def clip(y):
        return min(y, top - 0.6)

    fr = sorted(s["per_fraction"], key=float)
    for m in ("layer_importance", "activity", "magnitude"):
        col, mk, name = SERIES[m]
        pts = sorted((s["per_fraction"][f]["baselines"][m]["params"] / 1e9, 100 * s["per_fraction"][f]["baselines"][m]["cer"])
                     for f in fr if m in s["per_fraction"][f]["baselines"])
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, [clip(y) for y in ys], color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.5, label=name, zorder=3)
        for x, y in pts:
            if y > top - 0.6:
                ax.annotate(f"{y:.0f}%", (x, top - 0.6), xytext=(0, -12), textcoords="offset points",
                            ha="center", fontsize=7, color=INK2)
    col, mk, name = SERIES["fable"]
    first = True
    for run, r in s["runs"].items():
        pts = sorted((e["params"] / 1e9, 100 * e["cer"]) for e in r["fractions"].values())
        xs, ys = zip(*pts)
        ax.plot(xs, [clip(y) for y in ys], color=col, lw=1, alpha=0.45, zorder=4)
        ax.scatter(xs, [clip(y) for y in ys], color=col, marker=mk, s=55, edgecolors="white", linewidths=1.5,
                   zorder=5, label=f"{name} (3 runs)" if first else None)
        first = False
        for x, y in pts:
            if y > top - 0.6:
                ax.annotate(f"{y:.0f}%", (x, top - 0.6), xytext=(6, -3), textcoords="offset points", fontsize=7, color=INK2)
    for m, e in s["external"].items():
        x, y = e["params"] / 1e9, 100 * e["cer"]
        ax.scatter([x], [clip(y)], marker="X", s=60, color=INK2, edgecolors="white", linewidths=1, zorder=5)
        ax.annotate(f"{m.split('/')[-1]} {y:.0f}%", (x, clip(y)), xytext=(6, 4), textcoords="offset points",
                    fontsize=7.5, color=INK2)
    for k, e in s.get("vocab_trim", {}).items():
        ax.scatter([e["params"] / 1e9], [100 * e["cer"]], marker="P", s=60, color=INK2, edgecolors="white", zorder=5)
        ax.annotate("vocab trim only", (e["params"] / 1e9, 100 * e["cer"]), xytext=(-6, -12), textcoords="offset points",
                    ha="right", fontsize=7.5, color=INK2)
    ax.scatter([], [], marker="X", color=INK2, label="OpenAI's smaller Whisper models")
    ax.set_xlim(0, 1.65)
    ax.set_ylim(0, top)
    ax.set_xlabel("Parameters kept (billions)", color=INK)
    ax.set_ylabel("Farsi character error rate, FLEURS test (%)", color=INK)
    ax.set_title("Shrinking Whisper large-v3 to Farsi without training", loc="left", color=INK, fontsize=11)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
