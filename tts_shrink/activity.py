"""[venv_vox] Activity statistics of the UNMODIFIED fixed-voice VoXtream3, and the one compensation formula.

Generation runs with the study's seeds and CUDA graphs off (hooks don't run inside replayed graphs).
Frame-level parts (temp_former, dep_former, palette trunk and components, Mimi decoder transformer)
count only frames whose decoded audio has speech (`frame_has_speech`); the phoneme transformer and
the embedding tables count every row. Keys use original layer indices:

  <part>.mlp.{mean_act,mean_abs,std,fire_rate}  [units]   input of the MLP's down projection
  <part>.head.{out_norm,out_norm_std}           [heads]   norm of each head's output-projection share
  mog.component.count [1024], phone_rows.count [162], lang_rows.count [81]
  n_speech_frames, n_frames, n_mog_rows, n_sentences
with <part> in phone_former.i, temp_former.i, dep_former.i, mimi_tr.i, mog.trunk.i (no heads).
fire_rate = share of rows with |activation| > FIRE.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tts_shrink.paths import DATA

FIRE = 0.01
STATS = DATA / "stats"
CHECKPOINT_EVERY = 4  # sentences; a stopped run resumes from its last checkpoint


def _down_weight_key(part: str) -> str:
    name, i = part.rsplit(".", 1)
    if name == "mimi_tr":
        return f"mimi.decoder_transformer.transformer.layers.{i}.linear2.weight"
    if name == "mog.trunk":
        return f"mog_head.mlp.{i}.down_proj.weight"
    return f"{name}.layers.{i}.mlp.w2.weight"


def compensation(state: dict, stats: dict, part: str, removed: list[int]) -> np.ndarray:
    """bias_add for removing MLP units `removed` (original indices) of `part`: the mean output they
    would have added on the statistics' frames, W_down[:, removed] @ mean_act[removed]."""
    W = state[_down_weight_key(part)].double()
    m = torch.tensor(np.asarray(stats[f"{part}.mlp.mean_act"], dtype=np.float64)[removed])
    return (W[:, removed].cpu() @ m).numpy()


FORMULAS = {"mlp_mean": compensation}


class _Acc:
    """Sums per key; per-frame contributions wait in `pending` until the frame's speech flag is known."""

    def __init__(self):
        self.tot = defaultdict(lambda: None)
        self.pending = defaultdict(list)      # bucket -> [(key, dict of sums)]

    def add(self, bucket, key, sums):
        if bucket is None:
            self._commit(key, sums)
        else:
            self.pending[bucket].append((key, sums))

    def _commit(self, key, sums):
        cur = self.tot[key]
        self.tot[key] = sums if cur is None else {k: cur[k] + v for k, v in sums.items()}

    def settle(self, keep):
        for bucket, items in self.pending.items():
            if keep(bucket):
                for key, sums in items:
                    self._commit(key, sums)
        self.pending.clear()


def _mlp_sums(x: torch.Tensor) -> dict:
    x = x.reshape(-1, x.shape[-1]).float()
    return {"s": x.sum(0), "a": x.abs().sum(0), "q": (x * x).sum(0), "f": (x.abs() > FIRE).float().sum(0),
            "n": torch.tensor(float(x.shape[0]), device=x.device)}


def _head_sums(x: torch.Tensor, W: torch.Tensor, n_heads: int) -> dict:
    x = x.reshape(-1, x.shape[-1]).float()
    hd = x.shape[-1] // n_heads
    norms = torch.stack([(x[:, h * hd:(h + 1) * hd] @ W[:, h * hd:(h + 1) * hd].float().T).norm(dim=-1)
                         for h in range(n_heads)], dim=1)
    return {"s": norms.sum(0), "q": (norms * norms).sum(0), "n": torch.tensor(float(x.shape[0]), device=x.device)}


def collect(sents, cache_name: str | None, g=None, voice=None, lang: str = "fa") -> dict[str, np.ndarray]:
    """Statistics over `sents` spoken by the unmodified fixed-voice system; cached as STATS/<cache_name>.npz."""
    if cache_name is not None and (STATS / f"{cache_name}.npz").exists():
        return dict(np.load(STATS / f"{cache_name}.npz"))
    from moshi.utils.compile import no_cuda_graph
    from voxtream.utils.generator.runtime import frame_has_speech
    from tts_shrink import vox

    if g is None:
        g, voice = vox.fixed_generator()
    if getattr(g, "_installed", False):
        raise RuntimeError("activity statistics come from the unmodified model only")
    m = g.model
    acc = _Acc()
    cur = {"bucket": None, "step": -1, "mimi": -1}
    hooks = []

    def frame_bucket():
        return cur["bucket"]

    def mlp_hook(part):
        def f(_m, inp, bucket_fn):
            acc.add(bucket_fn(), f"{part}.mlp", _mlp_sums(inp[0]))
        return f

    def reg(module, fn):
        hooks.append(module.register_forward_pre_hook(fn))

    for p in ("phone_former", "temp_former", "dep_former"):
        bfn = (lambda: None) if p == "phone_former" else frame_bucket
        for i, layer in enumerate(getattr(m, p).layers):
            reg(layer.mlp.w2, lambda mod, inp, part=f"{p}.{i}", b=bfn: acc.add(b(), f"{part}.mlp", _mlp_sums(inp[0])))
            a = layer.attn
            reg(a.output_proj, lambda mod, inp, part=f"{p}.{i}", b=bfn, n=a.num_heads:
                acc.add(b(), f"{part}.head", _head_sums(inp[0], mod.weight, n)))
    trunk = [l for l in m.mog_head.mlp if hasattr(l, "gate_proj")]
    for i, l in enumerate(trunk):
        reg(l.down_proj, lambda mod, inp, part=f"mog.trunk.{i}": acc.add(frame_bucket(), f"{part}.mlp", _mlp_sums(inp[0])))

    def comp_hook(mod, inp, out):
        idx = out.float().argmax(-1).reshape(-1)
        acc.add(frame_bucket(), "mog.component", {"c": torch.bincount(idx, minlength=out.shape[-1]).float(),
                                                    "n": torch.tensor(float(idx.numel()), device=idx.device)})
    hooks.append(m.mog_head.proj_logits.register_forward_hook(comp_hook))

    def mimi_bucket():
        return ("mimi", cur["mimi"])
    mt = g.mimi.decoder_transformer.transformer
    hooks.append(g.mimi.decoder_transformer.register_forward_pre_hook(
        lambda mod, inp: cur.__setitem__("mimi", cur["mimi"] + 1)))
    for i, layer in enumerate(mt.layers):
        reg(layer.linear2, lambda mod, inp, part=f"mimi_tr.{i}": acc.add(mimi_bucket(), f"{part}.mlp", _mlp_sums(inp[0])))
        sa = layer.self_attn
        reg(sa.out_projs[0], lambda mod, inp, part=f"mimi_tr.{i}", n=sa.num_heads:
            acc.add(mimi_bucket(), f"{part}.head", _head_sums(inp[0], mod.weight, n)))

    def ids_hook(name, size):
        def f(mod, inp):
            ids = inp[0].reshape(-1)
            acc.add(None, name, {"c": torch.bincount(ids, minlength=size).float()[:size]})
        return f
    reg(m.phone_embeddings, ids_hook("phone_rows", m.phone_embeddings.weight.shape[0]))
    reg(m.lang_embeddings, ids_hook("lang_rows", m.lang_embeddings.weight.shape[0]))

    orig_frame = m.generate_frame

    def generate_frame(*args, **kw):
        tokens = args[1] if len(args) > 1 else kw["audio_tokens"]
        cur["step"] += 1
        cur["bucket"] = ("gen", cur["step"]) if tokens.shape[2] == 1 else ("prompt", cur["step"])
        try:
            return orig_frame(*args, **kw)
        finally:
            cur["bucket"] = None
    m.generate_frame = generate_frame

    n_speech = n_frames = done = 0
    ckpt = STATS / "_parts" / f"{cache_name}.npz" if cache_name is not None else None
    if ckpt is not None and ckpt.exists():
        z = dict(np.load(ckpt))
        done, n_speech, n_frames = int(z.pop("_done")), int(z.pop("_n_speech")), int(z.pop("_n_frames"))
        for name, v in z.items():
            key, field = name.split("|")
            acc.tot[key] = {**(acc.tot[key] or {}), field: torch.from_numpy(v).to("cuda")}
    try:
        with no_cuda_graph(), torch.no_grad():
            for i, s in enumerate(sents):
                if i < done:
                    continue
                cur.update(step=-1, mimi=-1)
                torch.manual_seed(vox.seed_for(i, 0))
                chunks = [f for f, _ in g.generate_stream(prompt_audio_path=vox.PROMPT, text=vox.text_input(g, s["text"], lang), language=lang,
                                                           prompt_encoding=vox._encoding(g, voice))]
                speech = [frame_has_speech(c) for c in chunks]
                gen_steps = sorted(k for kind, k in acc.pending if kind == "gen")
                # generated frame number j (in order) is decoded audio chunk j
                order = {k: j for j, k in enumerate(gen_steps)}

                def keep(bucket):
                    kind, k = bucket
                    if kind == "gen":
                        j = order[k]
                    elif kind == "mimi":
                        j = k
                    else:
                        return False
                    return j < len(speech) and speech[j]
                acc.settle(keep)
                n_speech += sum(speech)
                n_frames += len(speech)
                if ckpt is not None and (i + 1) % CHECKPOINT_EVERY == 0 and i + 1 < len(sents):
                    ckpt.parent.mkdir(parents=True, exist_ok=True)
                    flat = {f"{k}|{f}": v.detach().cpu().numpy() for k, t in acc.tot.items() for f, v in t.items()}
                    np.savez(ckpt.with_suffix(".tmp.npz"), _done=i + 1, _n_speech=n_speech, _n_frames=n_frames, **flat)
                    ckpt.with_suffix(".tmp.npz").replace(ckpt)
    finally:
        for h in hooks:
            h.remove()
        m.generate_frame = orig_frame

    out: dict[str, np.ndarray] = {}
    for key, t in acc.tot.items():
        if key.endswith(".mlp"):
            n = t["n"].clamp_min(1)
            mean = t["s"] / n
            out[f"{key}.mean_act"] = mean
            out[f"{key}.mean_abs"] = t["a"] / n
            out[f"{key}.std"] = (t["q"] / n - mean * mean).clamp_min(0).sqrt()
            out[f"{key}.fire_rate"] = t["f"] / n
        elif key.endswith(".head"):
            n = t["n"].clamp_min(1)
            mean = t["s"] / n
            out[f"{key}.out_norm"] = mean
            out[f"{key}.out_norm_std"] = (t["q"] / n - mean * mean).clamp_min(0).sqrt()
        elif key == "mog.component":
            out["mog.component.count"] = t["c"]
            out["n_mog_rows"] = t["n"]
        else:
            out[f"{key}.count"] = t["c"]
    out = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in out.items()}
    out.update(n_speech_frames=np.asarray(n_speech), n_frames=np.asarray(n_frames), n_sentences=np.asarray(len(sents)))
    if cache_name is not None:
        STATS.mkdir(parents=True, exist_ok=True)
        np.savez(STATS / f"{cache_name}.npz", **out)
        if ckpt.exists():
            ckpt.unlink()
    return out


def main(argv=None) -> int:
    """python -m tts_shrink.activity <set> [<set>…]: cache statistics for the named sets."""
    import sys
    from tts_shrink import sentences as S, vox
    names = argv or sys.argv[1:]
    g, voice = vox.fixed_generator()
    lang_of = {"en_us": "en", "tr_tr": "tr", "hi_in": "hi"}
    for name in names:
        if name.startswith("contrast_"):
            code = name[len("contrast_"):]
            sents, lang = S.contrast()[code], lang_of[code]
        else:
            sents, lang = vox.sets()[name](), "fa"
        st = collect(sents, name, g=g, voice=voice, lang=lang)
        print(name, int(st["n_speech_frames"]), "speech frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
