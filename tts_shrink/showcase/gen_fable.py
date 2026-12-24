"""Regenerate the listening-page sentences (same seeds as scoring, draw 0) for Fable's shrunk models."""
import json, gc
from pathlib import Path
import soundfile as sf
import torch
from tts_shrink import vox
from tts_shrink.eval import _sents
IDX = [8, 26, 86, 111, 105]  # same sentences as gen_baselines.py
OUT = Path("tts_shrink/out/showcase_shrink")

WS = Path("tts_shrink")
SYSTEMS = {"fable_a_0.75": ("editor_ws_t2a", 0.75), "fable_b_0.75": ("editor_ws_t2b", 0.75),
           "fable_c_0.75": ("editor_ws_t2c", 0.75), "fable_c_0.70": ("editor_ws_t2c", 0.70),
           "fable_a_0.65": ("editor_ws_t2a", 0.65), "fable_a_0.5": ("editor_ws_t2a", 0.5)}
caps = json.loads(Path("tts_shrink/out/caps/test_fa__d0.json").read_text(encoding="utf-8"))
sents = _sents("test_fa")
for name, (ws, frac) in SYSTEMS.items():
    d = OUT / name
    if all((d / f"{sents[i]['id']}.wav").exists() for i in IDX):
        continue
    d.mkdir(parents=True, exist_ok=True)
    g, voice = vox.fixed_generator(shrink=WS / ws / "shrink.py", fraction=frac)
    for i in IDX:
        s = sents[i]
        a, _ = vox.speak(g, s["text"], vox.seed_for(i, 0), voice, cap_s=caps.get(s["id"]))
        sf.write(d / f"{s['id']}.wav", a, vox.SR)
    print(name, "done", vox.count_system(g), flush=True)
    del g; gc.collect(); torch.cuda.empty_cache()
