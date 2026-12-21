"""VoXtream3 (herimor) under data/raw/venv_vox. Pinned local weights; speaker encoder built from the pinned
PalabraAI/redimnet2 code with its checkpoint read by torch.load(weights_only=True) instead of torch.hub."""
import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # torch.compile needs Triton, which this Windows setup lacks
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch

R = Path("data/raw")
sys.path.insert(0, str(next((R / "redimnet2_src").glob("redimnet2-*"))))
from redimnet2.redimnet2 import ReDimNet2Wrap
import voxtream.utils.generator.setup as setup
import voxtream.generator as gen
from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
from voxtream.resources import find_file
from tts_shrink.bakeoff.common import OUT, sentences
from tts_shrink.bakeoff.prompts import prompts

LOCAL = {("kyutai/moshiko-pytorch-bf16", "tokenizer-e351c8d8-checkpoint125.safetensors"):
         str(R / "voxtream3/mimi/tokenizer-e351c8d8-checkpoint125.safetensors")}
def _hf(repo, name, **kw):
    if (repo, name) not in LOCAL: raise RuntimeError(f"unpinned download refused: {repo}/{name}")
    return LOCAL[(repo, name)]
setup.hf_hub_download = _hf

def _spk(config, device, dtype):
    d = torch.load(R / "redimnet2_w/b3-vb2+vox2+cnc2_v0-lm.pt", map_location="cpu", weights_only=True)
    m = ReDimNet2Wrap(**d["model_config"]); r = m.load_state_dict(d["state_dict"])
    assert not r.missing_keys and not r.unexpected_keys
    m = m.to(device, dtype=dtype); m.spec.float(); m.bn.float(); return m.eval()
setup.load_speaker_encoder = gen.load_speaker_encoder = _spk

import os, espeakng_loader
os.environ["ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()  # the wheel's DLL: shared() then equals bundled(), with its data
import voxtream.utils.text.phonemizer as ph  # no espeak-ng CLI on PATH; library mode uses the bundled espeakng_loader DLL
assert ph._LibESpeak.bundled() is not None  # load the wheel's DLL with its own data first, so shared() reuses it
assert ph.ESpeak.library_available()
ph.ESpeak._ESPEAK_LIB, ph.ESpeak._ESPEAK_VER = "espeak-ng", "bundled"
ph.ESpeak.is_available = classmethod(lambda cls: True)  # only checks for the CLI on PATH; library mode does not use it

cfg = json.load(open(find_file("configs/generator.json")))
cfg.update(gguf=False, model_weight_path=str(R / "voxtream3/model.safetensors"),
           model_config_path=str(R / "voxtream3/config.json"), phoneme_vocab_path=str(R / "voxtream3/phoneme_vocab.json"))
config = SpeechGeneratorConfig(**cfg)
spk_rate = json.load(open(find_file("configs/speaking_rate.json")))
torch.manual_seed(0)
g_ = SpeechGenerator(config, spk_rate)
n = sum(p.numel() for p in g_.model.parameters())
meta = {"model": "herimor/voxtream3", "revision": open(R / "voxtream3/REVISION").read().strip(), "params_generator": n, "sr": config.mimi_sr, "times": {}}
for g, (pa, pt) in prompts().items():
    d = OUT / "voxtream" / g; d.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(sentences()):
        if (d / f"{i:02d}.wav").exists(): continue
        t = time.time(); torch.manual_seed(i)
        frames = [f for f, _ in g_.generate_stream(prompt_audio_path=Path(pa), text=s["text"], language="fa")]
        meta["times"][f"{g}/{i:02d}"] = time.time() - t
        sf.write(d / f"{i:02d}.wav", np.concatenate(frames), config.mimi_sr)
    print(g, "done", flush=True)
(OUT / "voxtream" / "meta.json").write_text(json.dumps(meta, indent=1))
print("params", n)
