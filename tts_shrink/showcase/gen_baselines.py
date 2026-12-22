"""Regenerate a few test sentences per system (same seeds as scoring, draw 0) for the listening page."""
import json, sys
from pathlib import Path
import soundfile as sf
from tts_shrink import vox
from tts_shrink.eval import _sents

IDX = [8, 26, 86, 111, 105]
CUTS = Path("tts_shrink/out/baseline_cuts")
SYSTEMS = {"full": None, "base_t2_palette_trim": CUTS / "t2_palette_trim.json",
           "base_t2_layer_importance_0.75": CUTS / "t2_layer_importance_0.75.json",
           "base_t2_activity_0.75": CUTS / "t2_activity_0.75.json",
           "base_t2_activity_0.5": CUTS / "t2_activity_0.5.json",
           "base_t2_magnitude_0.75": CUTS / "t2_magnitude_0.75.json"}
OUT = Path("tts_shrink/out/showcase_shrink")
caps = json.loads(Path("tts_shrink/out/caps/test_fa__d0.json").read_text(encoding="utf-8"))
sents = _sents("test_fa")
for name, cuts in SYSTEMS.items():
    d = OUT / name
    if all((d / f"{sents[i]['id']}.wav").exists() for i in IDX):
        continue
    d.mkdir(parents=True, exist_ok=True)
    g, voice = vox.fixed_generator(cuts)
    for i in IDX:
        s = sents[i]
        a, _ = vox.speak(g, s["text"], vox.seed_for(i, 0), voice, cap_s=None if name == "full" else caps.get(s["id"]))
        sf.write(d / f"{s['id']}.wav", a, vox.SR)
    print(name, "done", vox.count_system(g), flush=True)
    del g
    import gc, torch; gc.collect(); torch.cuda.empty_cache()
