import json
P = "data/raw/voxtream3_prompts"
def prompts():
    meta = {json.loads(l)["file_name"]: json.loads(l) for l in open(f"{P}/metadata.jsonl", encoding="utf-8")}
    return {g: (f"{P}/fa/{g}.flac", meta[f"fa/{g}.flac"]["text"]) for g in ("male", "female")}
