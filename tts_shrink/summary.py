"""[main env] Summary of the speech-generator shrink: per-run results on the 150 Farsi test sentences,
paired bootstrap CIs against the full model and the baselines, and the two charts.

python -m tts_shrink.summary      writes tts_shrink/artifacts/summary.json, curve_t2.png and spk_t2.png"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tts_shrink.paths import ART, OUT

BAR_CER, BAR_SPK = 0.01, 0.05  # pass: CER <= full + 1 point and similarity >= full - 0.05
SCORES = OUT / "scores"


def boot_diff(a: dict, b: dict, lens: dict, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% CI of pooled CER(a) - pooled CER(b), resampling sentences with replacement (paired)."""
    ids = sorted(set(a) & set(b))
    L = np.array([lens[i] for i in ids], float)
    ea, eb = np.array([a[i] for i in ids]) * L, np.array([b[i] for i in ids]) * L
    idx = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    d = (ea[idx].sum(1) - eb[idx].sum(1)) / L[idx].sum(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _passes(e: dict, full: dict) -> bool:
    return bool(e["within_target"] and e["cer"] <= full["cer"] + BAR_CER and e["spk"] >= full["spk"] - BAR_SPK)


def build(full: dict, edits: dict, base: dict, lens: dict) -> dict:
    """full: cer/spk/params/per_item. edits: run -> {audit, fractions}. base: fraction -> method -> cer/spk/params/per_item."""
    runs, per_f = {}, {}
    for run, ed in edits.items():
        ok = bool(ed["audit"]["ok"])
        fr = {}
        for f, e in ed["fractions"].items():
            fr[f] = {k: e[k] for k in ("cer", "spk", "params", "fraction", "within_target")}
            fr[f].update(passes=ok and _passes(e, full), rtf=e.get("rtf"), first_audio_s=e.get("first_audio_s"),
                         en_rate=e.get("en_rate"),
                         ci_vs_full=boot_diff(e["per_item"], full["per_item"], lens),
                         ci_vs={m: boot_diff(e["per_item"], b["per_item"], lens) for m, b in base.get(f, {}).items()})
            per_f.setdefault(f, []).append(fr[f])
        ok_f = [f for f, e in fr.items() if e["passes"]]
        runs[run] = {"fractions": fr, "audit_ok": ok,
                     "headline": min(ok_f, key=lambda f: fr[f]["params"]) if ok_f else None}
    return {
        "full": {k: full[k] for k in ("cer", "spk", "params")},
        "bar": {"cer": full["cer"] + BAR_CER, "spk": full["spk"] - BAR_SPK},
        "runs": runs,
        "per_fraction": {f: {"n_pass": sum(x["passes"] for x in v), "n_runs": len(v),
                             "mean_cer": float(np.mean([x["cer"] for x in v])),
                             "mean_spk": float(np.mean([x["spk"] for x in v])),
                             "baselines": {m: {k: b[k] for k in ("cer", "spk", "params")} for m, b in base.get(f, {}).items()}}
                         for f, v in sorted(per_f.items(), key=lambda kv: -float(kv[0]))},
    }


def _cache(prefix: str) -> dict:
    """Newest draw-0 test_fa score cache whose name starts with prefix."""
    fs = sorted(SCORES.glob(f"{prefix}__test_fa__*__d0.json"), key=lambda p: p.stat().st_mtime)
    return json.loads(fs[-1].read_text(encoding="utf-8"))


def load_inputs():
    from tts.eval.asr import _norm_fa
    from tts_shrink.eval import _sents

    s0 = json.loads((ART / "stage0.json").read_text(encoding="utf-8"))
    lens = {s["id"]: max(1, len(_norm_fa(s["text"]))) for s in _sents("test_fa")}
    ft = s0["full"]["test_fa"]
    full = {"cer": ft["cer"], "spk": ft["spk"], "params": ft["params"], "per_item": _cache("full")["fa"]["per_item"]}
    base = {}
    for name, b in s0["baselines_t2"].items():
        if b.get("fraction_target") is None:
            continue
        f = f"{b['fraction_target']:g}"
        t = b["test_fa"]
        base.setdefault(f, {})[b["method"]] = {"cer": t["cer"], "spk": t["spk"], "params": b["params"],
                                               "per_item": _cache(f"base_{name}")["fa"]["per_item"]}
    edits = {}
    for r in "abc":
        e = json.loads((ART / f"edit_editor_ws_t2{r}.json").read_text(encoding="utf-8"))
        fr = {}
        for f, v in e["fractions"].items():  # per-item scores are stored per draw; the study uses draw 0 only
            v = dict(v)
            for k in ("per_item", "spk_per_item"):
                if set(v[k]) == {"0"}:
                    v[k] = v[k]["0"]
            fr[f"{float(f):g}"] = v
        edits[r] = {"audit": e["audit"], "fractions": fr}
    pt = [b for b in s0["baselines_t2"].values() if b["method"] == "palette_trim"][0]
    return full, edits, base, lens, {"palette_trim": {"cer": pt["test_fa"]["cer"], "spk": pt["test_fa"]["spk"],
                                                      "params": pt["params"]}, "noise_floor": s0["floor"],
                                     "kokoro": s0.get("kokoro")}


SERIES = {  # validated categorical order (dataviz default palette, light mode), each with its own marker
    "fable": ("#257de0", "o", "Fable 5.2 surgery"),
    "layer_importance": ("#f47230", "s", "Layer dropping (60 tries)"),
    "activity": ("#00b894", "^", "Activity pruning"),
    "magnitude": ("#f2a600", "D", "Magnitude pruning"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _chart(s: dict, path: Path, key: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cer = key == "cer"
    sc = 100 if cer else 1
    full, bar = sc * s["full"][key], sc * s["bar"][key]
    top, bot = (25.0, 0.0) if cer else (1.0, 0.0)
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    lo, hi = (full, bar) if cer else (bar, full)
    ax.axhspan(lo, hi, color="#eeeeee", zorder=0)
    ax.axhline(full, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    lab = f"full model {full:.1f}%" if cer else f"full model {full:.2f}"
    ax.text(0.01, (bar + 0.4) if cer else (bar - 0.02), lab + "; shaded = inside the pass bar",
            transform=ax.get_yaxis_transform(), ha="left", va="bottom" if cer else "top", color=INK2, fontsize=8)

    def clip(y):
        return min(y, top - 0.4) if cer else y

    if cer:
        ax.axhline(top - 0.4, color="#cccccc", lw=1, zorder=1)
        ax.text(0.99, top - 0.8, "top line = off the scale (12% to 370%)",
                transform=ax.get_yaxis_transform(), ha="right", va="top", color=INK2, fontsize=8)
    fx = s["full"]["params"] / 1e6
    ax.scatter([fx], [full], marker="o", s=60, color=INK, edgecolors="white", linewidths=1.5, zorder=6)
    ax.annotate("full model", (fx, full), xytext=(0, 10 if cer else -14), textcoords="offset points",
                ha="center", fontsize=7.5, color=INK2)
    for m in ("layer_importance", "activity", "magnitude"):
        col, mk, name = SERIES[m]
        pts = sorted((b["baselines"][m]["params"] / 1e6, sc * b["baselines"][m][key])
                     for b in s["per_fraction"].values() if m in b["baselines"])
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, [clip(y) for y in ys], color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.5, label=name, zorder=3)
    col, mk, name = SERIES["fable"]
    for i, (run, r) in enumerate(s["runs"].items()):
        xs, ys = zip(*sorted((e["params"] / 1e6, sc * e[key]) for e in r["fractions"].values()))
        ax.plot(xs, [clip(y) for y in ys], color=col, lw=1, alpha=0.45, zorder=4)
        ax.scatter(xs, [clip(y) for y in ys], color=col, marker=mk, s=55, edgecolors="white", linewidths=1.5,
                   zorder=5, label=f"{name} (3 runs)" if i == 0 else None)
    passing = [(e["params"], sc * e[key]) for r in s["runs"].values() for e in r["fractions"].values() if e["passes"]]
    if passing:
        x, y = min(passing)
        ax.annotate(f"smallest passing: {x / s['full']['params']:.0%} of the weights", (x / 1e6, y),
                    xytext=(60, 55) if cer else (70, -70), textcoords="offset points", ha="left", fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(100, 520)
    ax.set_ylim(bot, top)
    ax.set_xlabel("Weights kept (millions); full fixed-voice model = 500M", color=INK)
    ax.set_ylabel("Farsi character error rate, 150 FLEURS test sentences (%)" if cer
                  else "Voice similarity to the prompt (150 test sentences)", color=INK)
    ax.set_title("Shrinking VoXtream3 to one Farsi voice without training" + ("" if cer else ": voice"),
                 loc="left", color=INK, fontsize=11)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, fontsize=8, loc="center right" if cer else "lower right", bbox_to_anchor=(1.0, 0.62) if cer else None)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    full, edits, base, lens, extra = load_inputs()
    s = build(full, edits, base, lens)
    s.update(extra)
    (ART / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    _chart(s, ART / "curve_t2.png", "cer")
    _chart(s, ART / "spk_t2.png", "spk")
    for run, r in s["runs"].items():
        print(run, "smallest passing:", r["headline"])
    for f, v in s["per_fraction"].items():
        print(f, f"{v['n_pass']}/{v['n_runs']} pass, mean CER {100 * v['mean_cer']:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
