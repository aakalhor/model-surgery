"""Stage 0 numbers, one resumable step at a time: python -m tts.run_stage0 <step>
steps: ref | naive | closed_form | grad_train | grad_rows | summary"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ART = Path(__file__).resolve().parent / "artifacts"
SUMMARY = ART / "stage0_summary.json"
DETAIL = ART / "stage0_detail.json"
GRAD_ROWS = ART / "grad_rows_rows.npz"
OUT = Path(__file__).resolve().parent / "out" / "stage0"
GRAD_STEPS, GRAD_LR = 300, 1e-3  # lr from the dev-loss sweep (grad_sweep); 1e-2 is not reproducible on GPU


def _store(key, value, detail=None):
    s = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}
    s[key] = value
    SUMMARY.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    if detail is not None:
        d = json.loads(DETAIL.read_text(encoding="utf-8")) if DETAIL.exists() else {}
        d[key] = detail
        DETAIL.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def _short(r):
    return {k: r[k] for k in ("cer_test", "pairs_acc", "pairs_acc_by_contrast", "en_wer", "en_wer_base", "en_ok")}


def _eval_both(name, system):
    from tts.eval.run_eval import evaluate

    for scorer in ("whisper", "ctc"):
        r = evaluate(system, scorer, out_dir=OUT / name if scorer == "whisper" else None)
        _store(f"{name}/{scorer}", _short(r), r)
        print(name, scorer, _short(r))


def _paired(a: dict, b: dict, fn):
    """Per-item CERs are keyed by sentence id; pair them by id (both must cover the same 100 items)."""
    if set(a) != set(b):
        raise ValueError("per-item results cover different sentences")
    ks = sorted(a)
    return fn([a[k] for k in ks], [b[k] for k in ks])


def _grad_rows_system(base):
    from tts.baselines.closed_form import TARGETS, closed_form_system
    from tts.baselines.common import make_map
    from tts.kokoro_io import build_from_state
    from tts.system import System

    cf = closed_form_system(base)
    state = cf.base.model_state()
    with np.load(GRAD_ROWS) as z:
        for name in base.table_names:
            for s in TARGETS:
                state[name][cf.base.vocab[s]] = z[f"{name}|{s}"]
    new = build_from_state(cf.base, state, cf.base.vocab)
    from tts.baselines.naive import naive_map
    return System("grad_rows", new, naive_map(new, {s: new.vocab[s] for s in TARGETS}))


def main(step):
    from tts.kokoro_io import load_base

    if step == "ref":
        from tts.eval.run_eval import base_english_wer, reference_points
        for scorer in ("whisper", "ctc"):
            r = reference_points(scorer)
            _store(f"real/{scorer}", {"cer_test": r["cer_real"]}, r)
            print("real", scorer, r["cer_real"])
        _store("en_wer_base", base_english_wer())
    elif step == "naive":
        from tts.baselines.naive import naive_system
        _eval_both("naive", naive_system(load_base()))
    elif step == "rule_map":
        from tts.baselines.naive import rule_map_system
        _eval_both("rule_map", rule_map_system(load_base()))
    elif step == "as_is":
        from tts.baselines.naive import as_is_system
        _eval_both("as_is", as_is_system(load_base()))
    elif step == "closed_form":
        from tts.baselines.closed_form import closed_form_fit, closed_form_system
        base = load_base()
        fit = closed_form_fit(base)
        _store("closed_form/fit", {"lam": fit["lam"], "loo_cos": fit["loo_cos"]})
        _eval_both("closed_form", closed_form_system(base))
    elif step == "grad_train":
        # resumable: each call runs at most 50 optimizer steps (keeps every call under 10 minutes)
        from tts.baselines.closed_form import TARGETS, closed_form_system
        from tts.baselines.grad_rows import ctc_items, fit_rows
        base = load_base()
        cf = closed_form_system(base)
        rows = [cf.base.vocab[t] for t in TARGETS]
        state, hist = fit_rows(cf.base, ctc_items(cf, "ctc"), rows, "ctc", steps=GRAD_STEPS, lr=GRAD_LR, seed=0,
                               ckpt=ART.parent / "out" / "grad_rows_ckpt.pt", chunk=50, keep_best=True)
        print("grad_rows progress", len(hist) - 1, "/", GRAD_STEPS, "loss", round(hist[0], 4), "->", round(hist[-1], 4))
        if len(hist) == GRAD_STEPS + 1:
            np.savez(GRAD_ROWS, **{f"{n}|{t}": state[n][cf.base.vocab[t]] for n in base.table_names for t in TARGETS})
            _store("grad_rows/train", {"steps": GRAD_STEPS, "lr": GRAD_LR, "loss_first": hist[0], "loss_last": hist[-1],
                                       "loss_min": min(hist), "best_step": int(np.argmin(hist)),
                                       "rows_kept": "lowest dev loss (keep_best)"}, {"hist": hist})
            print("grad_rows DONE")
    elif step == "grad_sweep":
        from tts.baselines.closed_form import TARGETS, closed_form_system
        from tts.baselines.grad_rows import ctc_items, fit_rows
        base = load_base()
        cf = closed_form_system(base)
        items = ctc_items(cf, "ctc")
        for lr in (float(x) for x in sys.argv[2:]):
            _, hist = fit_rows(cf.base, items, [cf.base.vocab[t] for t in TARGETS], "ctc", steps=40, lr=lr, seed=0)
            tail = float(np.mean(hist[-10:]))
            _store(f"grad_rows/sweep/{lr:g}", {"loss_first": hist[0], "loss_last10_mean": tail}, {"hist": hist})
            print("sweep", lr, round(hist[0], 4), "->", round(tail, 4))
    elif step == "grad_rows":
        _eval_both("grad_rows", _grad_rows_system(load_base()))
    elif step == "stage1":
        from tts.eval.pairs import pair_stats, scorable_pairs
        from tts.eval.run_eval import paired_bootstrap
        runs = {r: json.loads((ART / f"edit_results_editor_ws_s1_{r}.json").read_text(encoding="utf-8")) for r in "abc"}
        s0 = json.loads(SUMMARY.read_text(encoding="utf-8"))
        d0 = json.loads(DETAIL.read_text(encoding="utf-8"))
        BASES = ("naive", "as_is", "rule_map", "closed_form", "grad_rows")
        n_by_c = {}
        for p in scorable_pairs():
            n_by_c[p.contrast] = n_by_c.get(p.contrast, 0) + 2
        out = {"runs": {}, "baselines": {}, "real": {k: s0[f"real/{k}"]["cer_test"] for k in ("whisper", "ctc")}}
        for b in BASES:
            out["baselines"][b] = {k: s0[f"{b}/{k}"]["cer_test"] for k in ("whisper", "ctc")}
        for r, d in runs.items():
            P = d["parts"]
            out["runs"][r] = {
                "cer": {k: P[k]["cer_test"] for k in ("whisper", "ctc")},
                "pairs_acc": {k: P[k]["pairs_acc"] for k in ("whisper", "ctc")},
                "map_vs_rows": d.get("map_vs_rows"),
                "english_rows_changed": d["english_rows_changed"],
                "english_audio_identical": d["english_audio_identical"],
                "english_wer_ok": P["whisper"]["en_ok"] and P["ctc"]["en_ok"],
                "audit": d["audit"], "deterministic": d["deterministic"], "asr_calls": d["asr_calls"],
                "vs_baselines_whisper_ci95": {b: _paired(P["whisper"]["cer_test_per_item"],
                                                         d0[f"{b}/whisper"]["cer_test_per_item"], paired_bootstrap)
                                              for b in BASES},
            }
        cw = [out["runs"][r]["cer"]["whisper"] for r in "abc"]
        out["fable_mean"] = {k: float(np.mean([out["runs"][r]["cer"][k] for r in "abc"])) for k in ("whisper", "ctc")}
        out["fable_min_max_whisper"] = [min(cw), max(cw)]
        sounds = {"ɢ (ق/غ, untrained row)": ["ɢ/g", "ɢ/k"], "x (خ, row trained in PL-BERT)": ["x/k", "x/h"],
                  "ʔ (ع/ء)": ["ʔ/none"]}
        pairs = {}
        for snd, cs in sounds.items():
            pairs[snd] = {}
            for k in ("whisper", "ctc"):
                corr = sum(round(runs[r]["parts"][k]["pairs_acc_by_contrast"][c] * n_by_c[c]) for r in "abc" for c in cs)
                n = 3 * sum(n_by_c[c] for c in cs)
                pairs[snd][k] = pair_stats(corr, n)
        pairs["trill (ر doubled)"] = "listening test only: کُرّه/کَره are spelled identically without diacritics"
        out["pairs_built_sounds_pooled_3_runs"] = pairs
        every = all(out["runs"][r]["vs_baselines_whisper_ci95"][b][1] < 0 for r in "abc" for b in BASES)
        out["success_bars"] = {
            "every_run_below_every_baseline_ci95": every,
            "per_baseline_all_runs_below": {b: all(out["runs"][r]["vs_baselines_whisper_ci95"][b][1] < 0 for r in "abc")
                                            for b in BASES},
            "pairs_above_chance_every_built_sound_p05_both_recognizers": {
                snd: all(v[k]["p_one_sided"] < 0.05 for k in ("whisper", "ctc")) for snd, v in pairs.items() if isinstance(v, dict)},
            "english_held_per_run": {r: out["runs"][r]["english_rows_changed"] == 0 and out["runs"][r]["english_audio_identical"]
                                     and out["runs"][r]["english_wer_ok"] for r in "abc"},
            "note": "grad_rows had 3 x tokens and no ɢ or r tokens in the 31 s of dev audio to learn from",
        }
        (ART / "stage1_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"fable_mean": out["fable_mean"], "baselines": out["baselines"],
                          "success_bars": out["success_bars"]}, ensure_ascii=False, indent=1))
    elif step == "rating":
        from tts.baselines.closed_form import closed_form_system
        from tts.baselines.naive import naive_system
        from tts.kokoro_io import build_from_state
        from tts.rating_sheet import build_rating_sheet
        from tts.score_edit import _load_edit
        from tts.system import System
        base = load_base()
        best = sys.argv[2]
        st, voc, pm = _load_edit(Path(__file__).resolve().parent / f"editor_ws_s1_{best}" / "edit.py")(base.model_state(), dict(base.vocab))
        fable = System(f"fable_{best}", build_from_state(base, st, voc), pm)
        print(build_rating_sheet([naive_system(base), closed_form_system(base), _grad_rows_system(base), fable]))
    elif step == "summary":
        s = json.loads(SUMMARY.read_text(encoding="utf-8"))
        rows = ["real", "naive", "as_is", "rule_map", "closed_form", "grad_rows"]
        print(f"{'system':12s} {'CER whisper':>12s} {'CER ctc':>8s} {'pairs':>6s} {'en_ok':>6s}")
        for r in rows:
            w, c = s.get(f"{r}/whisper", {}), s.get(f"{r}/ctc", {})
            print(f"{r:12s} {w.get('cer_test', float('nan')):12.3f} {c.get('cer_test', float('nan')):8.3f} "
                  f"{w.get('pairs_acc', float('nan')):6.3f} {str(w.get('en_ok', '-')):>6s}")
        checks = {
            "real_below_naive": s["real/whisper"]["cer_test"] < s["naive/whisper"]["cer_test"],
            "all_en_ok": all(s[f"{r}/{k}"]["en_ok"] for r in rows[1:] for k in ("whisper", "ctc")),
            "pairs_scored": all(len(json.loads(DETAIL.read_text(encoding="utf-8"))[f"{r}/whisper"]
                                       ["pairs_acc_by_contrast"]) > 0 for r in rows[1:]),
        }
        _store("checks", checks)
        print(checks)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
