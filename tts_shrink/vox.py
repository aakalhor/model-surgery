"""[venv_vox] Fixed-voice VoXtream3: build, voice.pt, strip what one voice never runs, speak, generate a set.

Run from the repo root with data/raw/venv_vox/Scripts/python.exe (VoXtream3 is importable only there).
CLI: python -m tts_shrink.vox gen --system NAME --set SET [--cuts cuts.json] [--draw D] [--cap cap.json]
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from tts_shrink.bakeoff import vox_setup  # pinned weights, safe speaker encoder, bundled espeak
from tts_shrink.paths import DATA, PROMPT, ensure_free

SR = vox_setup.SR
VOICE = DATA / "voice.pt"


def build_generator():
    return vox_setup.build_generator()


def make_voice(g, path: Path = VOICE, force: bool = False) -> dict:
    """Mimi codes + speaker embedding of the female prompt, encoded once (needs the unstripped model)."""
    if path.exists() and not force:
        v = torch.load(path, map_location="cpu", weights_only=True)
    else:
        codes, spk = g.encode_prompt(PROMPT)
        v = {"codes": codes.detach().cpu(), "spk": spk.detach().cpu()}
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(v, path)
    return v


def _encoding(g, voice: dict):
    dev = g.ctx.device
    return voice["codes"].to(dev), voice["spk"].to(dev)


def _codebook_axis(codes: torch.Tensor, n: int) -> torch.Tensor:
    """codes as (num_codebooks, T)."""
    c = codes.squeeze()
    if c.dim() != 2:
        raise ValueError(f"unexpected prompt code shape {tuple(codes.shape)}")
    return c if c.shape[0] == n else c.T


def _compact_audio_input(self, audio_emb, audio_tokens, prompt_lens=None):
    """`Model._audio_input` for the fixed prompt: the latent of each tail codebook is read from
    the rows the prompt uses (`prompt_rows`, via `prompt_map`), summed in the original order."""
    cfg = self.config
    first = cfg.num_codebooks - cfg.mog_input_codebooks
    head = audio_emb[:, :first].sum(dim=1)
    special = audio_tokens[:, first:]
    valid = (special < cfg.mog_codebook_size).all(dim=1)
    tokens = special.clamp_max(cfg.mog_codebook_size - 1)
    latent = 0
    for i in range(tokens.shape[1]):
        latent = latent + self.prompt_rows[i][self.prompt_map[i][tokens[:, i]]]
    proj = self.mog_input_proj(latent.to(head.dtype)).to(head.dtype)
    special = (special.amax(dim=1) - cfg.mog_codebook_size).clamp_min(0)
    tail = self.mog_input_special(special).to(head.dtype)
    return head + torch.where(valid.unsqueeze(-1), proj, tail)


def strip_fixed_voice(g, voice: dict) -> int:
    """Remove everything one fixed voice never runs; returns N_fixed. Idempotent."""
    if getattr(g, "_fixed_voice", False):
        return count_system(g)
    m, cfg = g.model, g.model.config
    first = cfg.num_codebooks - cfg.mog_input_codebooks          # 4: codebooks with embeddings
    num_ar = cfg.mog_ar_levels                                    # 3: AR levels read when generating
    codes = _codebook_axis(voice["codes"], cfg.num_codebooks)
    # compact table of the tail-codebook rows the prompt uses (levels first-1 .. num_codebooks-2)
    rows, maps = [], []
    for c in range(first, cfg.num_codebooks):
        table = m.mog_codebooks[c - 1]
        used = torch.unique(codes[c].clamp_max(cfg.mog_codebook_size - 1).to(table.device))
        rows.append(table[used])
        mp = torch.zeros(cfg.mog_codebook_size, dtype=torch.int32, device=table.device)
        mp[used] = torch.arange(len(used), dtype=torch.int32, device=table.device)
        maps.append(mp)
    k = max(r.shape[0] for r in rows)
    m.register_buffer("prompt_rows", torch.stack([torch.cat([r, r.new_zeros(k - r.shape[0], r.shape[1])]) for r in rows]))
    m.register_buffer("prompt_map", torch.stack(maps))
    m.mog_codebooks = m.mog_codebooks[:num_ar].clone()
    m._audio_input = types.MethodType(_compact_audio_input, m)
    m.prepare_mog_decoding()
    # Mimi: decoding reads rvq_first and rvq_rest.output_proj only
    mi = g.mimi
    mi.encoder = None
    mi.encoder_transformer = None
    mi.downsample = None
    q = mi.quantizer
    q.rvq_rest.vq = None
    q.rvq_rest.input_proj = None
    q.rvq_first.input_proj = None
    # prompt-side models
    g.ctx.mimi_prompt = None
    g.ctx.spk_enc = None
    g.ctx.sidon_se = None
    g.ctx.vad = None
    g._fixed_voice, g._voice = True, voice
    gc.collect()
    torch.cuda.empty_cache()
    return count_system(g)


def _persistent(module) -> dict:
    return {} if module is None else module.state_dict()


def count_system(g) -> int:
    """Unique stored tensors the fixed-voice system reads: the generator and the Mimi model."""
    seen, n = set(), 0
    for sd in (_persistent(g.model), _persistent(g.mimi)):
        for t in sd.values():
            key = (t.data_ptr(), t.numel())
            if key in seen or not t.is_floating_point() and t.numel() <= 1:
                continue
            seen.add(key)
            n += t.numel()
    return n


_LATIN = re.compile(r"[A-Za-z]")
_DETECTOR = None


def text_input(g, text: str, lang: str = "fa"):
    """What generate_stream gets: a Farsi sentence with Latin letters is split into language pieces by
    VoXtream3's own LanguageDetector (prior: Farsi), as its app does; any other text goes as it is."""
    global _DETECTOR
    if lang != "fa" or not _LATIN.search(text):
        return text
    if _DETECTOR is None:
        from voxtream.utils.text.language_detection import LanguageDetector
        _DETECTOR = LanguageDetector(model_languages=g.languages)
    d = _DETECTOR.detect(text, prior="fa")
    if d.error:
        raise ValueError(f"language detection failed for {text!r}: {d.error}")
    return d.spans


def speak(g, text, seed: int, voice: dict | None, lang: str = "fa", cap_s: float | None = None,
          rate=None) -> tuple[np.ndarray, dict]:
    """One utterance with seed `seed`; `voice=None` encodes the prompt file (unstripped model only)."""
    torch.manual_seed(seed)
    kw = dict(prompt_audio_path=PROMPT, text=text_input(g, text, lang), language=lang, speaking_rate=rate)
    if voice is not None:
        kw["prompt_encoding"] = _encoding(g, voice)
    t0, first, frames, n, capped = time.time(), None, [], 0, False
    for f, _ in g.generate_stream(**kw):
        if first is None:
            first = time.time() - t0
        frames.append(f)
        n += len(f)
        if cap_s is not None and n / SR >= cap_s:
            capped = True
            break
    a = np.concatenate(frames) if frames else np.zeros(0, np.float32)
    return a.astype(np.float32), {"gen_s": time.time() - t0, "first_audio_s": first, "stopped_by_cap": capped}


def seed_for(i: int, draw: int) -> int:
    return 1000 + i + 10000 * draw


def generate_set(g, sents, out_dir: Path, voice: dict, draw: int = 0, cap: dict | None = None) -> list[dict]:
    """Write <id>.wav per sentence (resumable: existing clips are kept) and manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "manifest.json"
    done = {r["id"]: r for r in json.loads(mpath.read_text(encoding="utf-8"))} if mpath.exists() else {}
    man = []
    for i, s in enumerate(sents):
        if s["id"] in done and (out_dir / f"{s['id']}.wav").exists():
            man.append(done[s["id"]])
            continue
        a, info = speak(g, s["text"], seed_for(i, draw), voice, cap_s=(cap or {}).get(s["id"]))
        sf.write(out_dir / f"{s['id']}.wav", a, SR)
        man.append({"id": s["id"], "audio_s": round(len(a) / SR, 3), "gen_s": round(info["gen_s"], 3),
                    "first_audio_s": None if info["first_audio_s"] is None else round(info["first_audio_s"], 3),
                    "stopped_by_cap": info["stopped_by_cap"]})
        mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")
    mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def sets() -> dict:
    from tts_shrink import sentences as S
    d = {"test_fa": S.test_fa, "practice_fa": S.practice_fa, "cs_test": S.cs_test, "cs_practice": S.cs_practice}
    for lang in S.CONTRAST:
        d[f"contrast_{lang}"] = (lambda l=lang: S.contrast()[l])
    return d


def run_shrink(shrink_py: Path, state: dict, config: dict, fraction: float) -> tuple[dict, dict]:
    """Call shrink(state, config, fraction) from an editor's shrink.py, with its folder importable."""
    import copy
    import importlib.util
    import sys
    p = Path(shrink_py).resolve()
    for name in [n for n in sys.modules if n == "tools" or n.startswith("tools.") or n == "cutlib"]:
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location(f"editor_shrink_{abs(hash(str(p)))}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(p.parent))
    try:
        spec.loader.exec_module(mod)
        return mod.shrink(dict(state), copy.deepcopy(config), fraction)
    finally:
        sys.path.remove(str(p.parent))


def fixed_generator(cuts: Path | None = None, shrink: Path | None = None, fraction: float | None = None):
    """The fixed-voice system, optionally with a cut (cuts.json) or an editor's shrink.py at `fraction`."""
    g = build_generator()
    voice = make_voice(g)
    strip_fixed_voice(g, voice)
    if cuts is not None or shrink is not None:
        from tts_shrink import load
        state, config = load.load_full_state(g)
        if cuts is not None:
            state, config = load.apply_cuts(state, config, json.loads(Path(cuts).read_text(encoding="utf-8")))
        if shrink is not None:
            state, config = run_shrink(shrink, state, config, fraction)
        load.install(g, state, config)
    return g, voice


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("save-fixed")
    p = sub.add_parser("gen")
    p.add_argument("--system", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--cuts", type=Path)
    p.add_argument("--shrink", type=Path)
    p.add_argument("--fraction", type=float)
    p.add_argument("--draw", type=int, default=0)
    p.add_argument("--cap", type=Path)
    p.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "save-fixed":
        from tts_shrink import load
        g, voice = fixed_generator()
        state, config = load.load_full_state(g)
        load.save_fixed_state(state, config, DATA / "fixed_state.safetensors", DATA / "fixed_layout.json")
        print(load.count_params(state))
        return 0
    ensure_free(2.0)
    out = a.out or DATA / "clips" / a.system / a.set / f"d{a.draw}"
    g, voice = fixed_generator(a.cuts, a.shrink, a.fraction)
    cap = json.loads(a.cap.read_text(encoding="utf-8")) if a.cap else None
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    man = generate_set(g, sets()[a.set](), out, voice, draw=a.draw, cap=cap)
    info = {"params": count_system(g), "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "n": len(man), "wall_s": round(time.time() - t0, 1)}
    (out / "system.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
