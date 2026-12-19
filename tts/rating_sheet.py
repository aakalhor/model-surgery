"""Blind naturalness sheet for Amirali: test sentences spoken by each system plus the real recording,
under shuffled file names. The key is written OUTSIDE the folder that gets opened."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import soundfile as sf

from tts.data_mana import load_clip, split_items
from tts.kokoro_io import synth

OUT = Path(__file__).resolve().parent / "out" / "rating"


def build_rating_sheet(systems, n: int = 20, seed: int = 20261218, root: Path = OUT) -> Path:
    rng = random.Random(seed)
    items = rng.sample(split_items("test"), n)
    folder = Path(root) / "listen"
    folder.mkdir(parents=True, exist_ok=True)
    clips = []
    for it in items:
        clips.append(("real", it, load_clip(it["id"], 24000)))
        for s in systems:
            clips.append((s.name, it, synth(s.base, s.phoneme_map(it["ipa"])).audio))
    rng.shuffle(clips)
    key, rows = {}, []
    for k, (name, it, audio) in enumerate(clips):
        f = f"clip_{k + 1:03d}.wav"
        sf.write(folder / f, audio, 24000)
        key[f] = {"system": name, "item": it["id"]}
        rows.append({"file": f, "sentence": it["text"], "naturalness_1to5": "", "understood_1to5": "", "notes": ""})
    with (folder / "ratings.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (folder / "README.txt").write_text(
        "Listen to each clip and fill ratings.csv.\n"
        "naturalness_1to5: 1 = robotic/foreign, 5 = sounds like a native speaker.\n"
        "understood_1to5: 1 = could not follow, 5 = understood every word.\n"
        "Some clips are real recordings. Rate every clip on its own.\n", encoding="utf-8")
    (Path(root) / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder
