"""VoXtream3 setup shared by the demo: pinned local weights, safe speaker-encoder load, bundled espeak."""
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


def build_generator() -> SpeechGenerator:
    return SpeechGenerator(config, spk_rate)


def __getattr__(name):  # `from vox_setup import g_` builds one shared generator on first use
    if name == "g_":
        globals()["g_"] = build_generator()
        return globals()["g_"]
    raise AttributeError(name)


SR = config.mimi_sr
ASSETS = Path(find_file("assets/audio/english_female.flac")).parent
