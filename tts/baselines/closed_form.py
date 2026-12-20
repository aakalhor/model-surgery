"""Baseline 2 (no LLM): ridge regression from articulatory features to v0.19's token rows, fit on the
symbols English uses, predicts rows for the Persian sounds English never uses (x, ɢ, r)."""
from __future__ import annotations

import numpy as np

from tts.baselines.common import make_map, used_symbols
from tts.kokoro_io import Base, build_from_state
from tts.system import System

PLACES = ("bilabial", "labiodental", "dental", "alveolar", "postalveolar", "palatal", "velar", "uvular", "glottal")
MANNERS = ("stop", "fricative", "nasal", "approximant", "lateral", "tap", "trill")
OTHER = ("voiced", "rounded", "rhotic", "vowel", "close", "mid", "open", "front", "central", "back", "lax", "reduced")
NAMES = PLACES + MANNERS + OTHER


def _f(*tags):
    v = np.zeros(len(NAMES), dtype=np.float64)
    for t in tags:
        v[NAMES.index(t)] = 1
    return v


def _c(place, manner, voiced=False, *extra):
    return _f(place, manner, *(("voiced",) if voiced else ()), *extra)


def _v(height, back, rounded=False, *extra):
    return _f("vowel", "voiced", height, back, *(("rounded",) if rounded else ()), *extra)


FEATURES: dict[str, np.ndarray] = {
    "p": _c("bilabial", "stop"), "b": _c("bilabial", "stop", True),
    "t": _c("alveolar", "stop"), "d": _c("alveolar", "stop", True),
    "k": _c("velar", "stop"), "ɡ": _c("velar", "stop", True), "g": _c("velar", "stop", True),
    "ʔ": _c("glottal", "stop"), "ɢ": _c("uvular", "stop", True), "q": _c("uvular", "stop"),
    "f": _c("labiodental", "fricative"), "v": _c("labiodental", "fricative", True),
    "θ": _c("dental", "fricative"), "ð": _c("dental", "fricative", True),
    "s": _c("alveolar", "fricative"), "z": _c("alveolar", "fricative", True),
    "ʃ": _c("postalveolar", "fricative"), "ʒ": _c("postalveolar", "fricative", True),
    "x": _c("velar", "fricative"), "h": _c("glottal", "fricative"),
    "m": _c("bilabial", "nasal", True), "n": _c("alveolar", "nasal", True), "ŋ": _c("velar", "nasal", True),
    "l": _c("alveolar", "lateral", True), "ɹ": _c("alveolar", "approximant", True, "rhotic"),
    "ɾ": _c("alveolar", "tap", True), "r": _c("alveolar", "trill", True, "rhotic"),
    "j": _c("palatal", "approximant", True), "w": _c("velar", "approximant", True, "rounded"),
    "i": _v("close", "front"), "ɪ": _v("close", "front", False, "lax"),
    "e": _v("mid", "front"), "ɛ": _v("mid", "front", False, "lax"),
    "æ": _v("open", "front"), "a": _v("open", "front"),
    "ɐ": _v("open", "central", False, "reduced"), "ə": _v("mid", "central", False, "reduced"),
    "ɚ": _v("mid", "central", False, "reduced", "rhotic"), "ɜ": _v("mid", "central", False, "lax"),
    "ᵻ": _v("close", "central", False, "reduced"), "ʌ": _v("mid", "back", False, "lax"),
    "u": _v("close", "back", True), "ʊ": _v("close", "back", True, "lax"),
    "o": _v("mid", "back", True), "ɔ": _v("mid", "back", True, "lax"),
    "ɑ": _v("open", "back"), "ɒ": _v("open", "back", True),
}
TARGETS = ("x", "ɢ", "r")  # Persian sounds with no English-used row (ASCII g = the used ɡ)
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def _ridge(X, Y, lam):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    A[-1, -1] -= lam  # do not shrink the bias
    return np.linalg.solve(A, Xb.T @ Y)


def _predict(W, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ W


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def closed_form_fit(base: Base) -> dict:
    sd = base.model_state()
    tabs = [sd[n].astype(np.float64) for n in base.table_names]
    syms = sorted(s for s in used_symbols() if s in FEATURES)
    X = np.stack([FEATURES[s] for s in syms])
    Ys = [t[[base.vocab[s] for s in syms]] for t in tabs]
    best = None
    for lam in LAMBDAS:
        cs = []
        for i in range(len(syms)):
            keep = np.arange(len(syms)) != i
            for Y in Ys:
                W = _ridge(X[keep], Y[keep], lam)
                cs.append(_cos(_predict(W, X[i:i + 1])[0], Y[i]))
        score = float(np.mean(cs))
        if best is None or score > best[1]:
            best = (lam, score)
    lam = best[0]
    Ws = [_ridge(X, Y, lam) for Y in Ys]
    # ridge shrinks predictions toward the mean row; put each predicted row at the median norm of the
    # trained (English-used) rows of its table, so the new rows are as loud as real ones
    med = [float(np.median(np.linalg.norm(t[[base.vocab[u] for u in used_symbols()]], axis=1))) for t in tabs]
    pred = {}
    for s in TARGETS:
        vs = [_predict(W, FEATURES[s][None])[0] for W in Ws]
        pred[s] = tuple(v * (m / np.linalg.norm(v)) for v, m in zip(vs, med))
    return {"lam": lam, "loo_cos": best[1], "fit_symbols": syms, "pred": pred}


def closed_form_system(base: Base) -> System:
    fit = closed_form_fit(base)
    state = base.model_state()
    for s, vecs in fit["pred"].items():
        for name, v in zip(base.table_names, vecs):
            state[name][base.vocab[s]] = v.astype(state[name].dtype)
    new = build_from_state(base, state, base.vocab)
    own = {s: base.vocab[s] for s in TARGETS}
    from tts.baselines.naive import naive_map
    return System("closed_form", new, naive_map(new, own))
