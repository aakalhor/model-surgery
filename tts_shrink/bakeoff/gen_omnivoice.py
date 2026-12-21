"""OmniVoice (k2-fsa), voice-clone mode with the VoXtream3 Persian prompts, language fa, default decoding."""
import json, time
import numpy as np, soundfile as sf, torch
from omnivoice import OmniVoice
from tts_shrink.bakeoff.common import OUT, sentences
from tts_shrink.bakeoff.prompts import prompts

D = "data/raw/omnivoice"
torch.manual_seed(0)
model = OmniVoice.from_pretrained(D, device_map="cuda:0", dtype=torch.float16, attn_implementation="sdpa")
n = sum(p.numel() for p in model.parameters())
meta = {"attn": "sdpa", "model": "k2-fsa/OmniVoice", "revision": open(D + "/REVISION").read().strip(), "params": n, "sr": 24000, "times": {}}
for g, (pa, pt) in prompts().items():
    d = OUT / "omnivoice" / g; d.mkdir(parents=True, exist_ok=True)
    vp = model.create_voice_clone_prompt(ref_audio=pa, ref_text=pt); torch.cuda.empty_cache()
    for i, s in enumerate(sentences()):
        if (d / f"{i:02d}.wav").exists(): continue
        t = time.time(); torch.manual_seed(i)
        w = model.generate(text=s["text"], language="fa", voice_clone_prompt=vp)[0]
        meta["times"][f"{g}/{i:02d}"] = time.time() - t
        sf.write(d / f"{i:02d}.wav", w, 24000)
    print(g, "done")
(OUT / "omnivoice" / "meta.json").write_text(json.dumps(meta, indent=1))
print("params", n)
