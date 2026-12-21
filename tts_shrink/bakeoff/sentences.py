"""Pick 20 FLEURS fa_ir dev sentences for the TTS bake-off: not in the Whisper test or practice sets, 6-25 words."""
import json, random
from pathlib import Path
from whisper_shrink import data

OUT = Path(__file__).parent / "sentences.json"

def main():
    banned = {x["sent"] for x in data.test_items()} | {x["sent"] for x in data.practice_items()}
    seen, pool = set(), []
    for r in data._rows("fa_ir", "dev"):
        if r["sent"] in banned or r["sent"] in seen:
            continue
        n = len(r["text"].split())
        if 6 <= n <= 25:
            seen.add(r["sent"]); pool.append(r)
    pick = random.Random(20261221).sample(pool, 20)
    OUT.write_text(json.dumps(pick, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(pool), "eligible;", "wrote", len(pick))
    for p in pick[:3]: print(p["text"])

if __name__ == "__main__":
    main()
