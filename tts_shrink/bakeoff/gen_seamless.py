"""SeamlessM4T v2 large, text-to-speech path only, Persian (pes). Picks one low- and one high-pitched vocoder speaker."""
import json, sys, time
import numpy as np, soundfile as sf, torch
from transformers import AutoProcessor, SeamlessM4Tv2ForTextToSpeech
from tts_shrink.bakeoff.common import OUT, sentences, median_f0

D = "data/raw/seamless_m4t_v2"
proc = AutoProcessor.from_pretrained(D)
model = SeamlessM4Tv2ForTextToSpeech.from_pretrained(D, dtype=torch.float16).to("cuda").eval()
n_params = sum(p.numel() for p in model.parameters())
S = sentences()

def say(text, spk):
    inp = proc(text=text, src_lang="pes", return_tensors="pt").to("cuda")
    with torch.no_grad():
        wav = model.generate(**inp, tgt_lang="pes", speaker_id=spk)[0]
    return wav.float().cpu().numpy().squeeze()

sr = model.config.sampling_rate
pick = {}
for spk in range(0, 40, 4):
    pick[spk] = median_f0(say(S[0]["text"], spk), sr)
print("pitch by speaker", {k: round(v) for k, v in pick.items()})
voiced = {k: v for k, v in pick.items() if v > 0}
voices = {"male": min(voiced, key=voiced.get), "female": max(voiced, key=voiced.get)}
meta = {"model": "facebook/seamless-m4t-v2-large", "revision": open(D + "/REVISION").read().strip(),
        "params_tts_path": n_params, "sr": sr, "voices": voices, "times": {}}
for g, spk in voices.items():
    d = OUT / "seamless" / g; d.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(S):
        t = time.time(); w = say(s["text"], spk); meta["times"][f"{g}/{i:02d}"] = time.time() - t
        sf.write(d / f"{i:02d}.wav", w / max(1e-6, np.abs(w).max()) * 0.9, sr)
    print(g, "done")
(OUT / "seamless" / "meta.json").write_text(json.dumps(meta, indent=1))
print("params", n_params, "voices", voices)
