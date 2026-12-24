"""[main env] Build the 'after Fable' listening page: transcribe new clips, make mp3s, write data.json."""
import json, shutil, subprocess
from pathlib import Path
from tts_shrink.eval import _sents
from tts_shrink.score import farsi_cer

IDX = [8, 26, 86, 111, 105]
SRC = Path("tts_shrink/out/showcase_shrink")
SITE = Path("tts_shrink/out/showcase_after")
# key, label, method, test-set CER %, voice (None = not scored yet)
SYSTEMS = [
    ("full", "Full VoXtream3", "original", 3.8, 0.908),
    ("fable_a_0.75", "Fable run a", "surgery, no training", 4.09, 0.915),
    ("fable_b_0.75", "Fable run b", "surgery, no training", 4.33, 0.914),
    ("fable_c_0.75", "Fable run c", "surgery, no training", 4.22, 0.916),
    ("base_t2_layer_importance_0.75", "Best standard method", "layer dropping, 60 tries", 9.2, 0.661),
    ("base_t2_activity_0.75", "Standard method", "activity pruning", 12.7, 0.852),
    ("fable_c_0.70", "Fable run c", "surgery, no training", 4.39, 0.911),
    ("fable_a_0.65", "Fable run a", "surgery, no training", 4.92, 0.907),
    ("fable_a_0.5", "Fable run a", "surgery, no training", 7.53, 0.866),
]
FULL = 500036130
sents = [_sents("test_fa")[i] for i in IDX]
asr_p = SRC / "asr.json"
asr = json.loads(asr_p.read_text(encoding="utf-8"))
for key, *_ in SYSTEMS:
    if key not in asr:
        asr[key] = farsi_cer(SRC / key, sents)
        print(key, round(asr[key]["cer"] * 100, 1), flush=True)
asr_p.write_text(json.dumps(asr, ensure_ascii=False, indent=1), encoding="utf-8")

params = {}
for line in Path("tts_shrink/out/showcase_shrink/params.txt").read_text().splitlines():
    k, v = line.split(); params[k] = int(v)
(SITE / "a").mkdir(parents=True, exist_ok=True)
data = {"systems": [], "sentences": []}
for key, label, method, cer, spk in SYSTEMS:
    n = params[key]
    data["systems"].append({"key": key, "label": label, "method": method, "params": n,
                            "pct": round(100 * n / FULL, 1), "mb": round(n * 2 / 2**20),
                            "cer150": cer, "spk150": spk})
for s in sents:
    clips = {}
    for key, *_ in SYSTEMS:
        mp3 = SITE / "a" / f"{key}__{s['id']}.mp3"
        if not mp3.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(SRC / key / f"{s['id']}.wav"),
                            "-b:a", "64k", str(mp3)], check=True)
        clips[key] = {"src": f"a/{mp3.name}", "cer": round(100 * asr[key]["per_item"][s["id"]], 1),
                      "hyp": asr[key]["hyp"][s["id"]]}
    data["sentences"].append({"id": s["id"], "text": s["text"], "clips": clips})
(SITE / "data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
print("ok", len(data["systems"]), "systems")
