"""Fetch every downloaded input into data/raw/, pinned to the revisions the experiments used.
Each source goes in its own directory; free disk space is checked before every file (review I8).

    python -m tts.fetch_data            # everything
    python -m tts.fetch_data asr_en     # one source

The Harvard sentences are committed (tts/data/harvard.txt). After fetching ManaTTS, run
`python -m tts.data_mana` to extract the clips and splits."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from tts.data_mana import ensure_free

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

SOURCES = [
    {"dir": "kokoro019", "repo": "hexgrad/Kokoro-82M", "rev": "af66a3715e", "type": "model", "gb": 0.4,
     "files": ["kokoro-v0_19.pth", "config.json", "voices/af_bella.pt", "istftnet.py", "kokoro.py", "models.py",
               "plbert.py", "README.md"]},
    {"dir": "homoge2pe", "repo": "MahtaFetrat/Homo-GE2PE-Persian", "rev": "9587f1e7966e41eaa0c514453cff7fb89db3473e",
     "type": "model", "gb": 0.6, "files": ["homo-ge2pe.zip", "LICENSE.txt"], "unzip": {"homo-ge2pe.zip": "model"}},
    {"dir": "manatts", "repo": "MahtaFetrat/Mana-TTS", "rev": "698f7f7b", "type": "dataset", "gb": 1.0,
     "files": ["dataset/dataset_part_067.parquet"]},
    {"dir": "asr_ctc_fa", "repo": "jonatasgrosman/wav2vec2-large-xlsr-53-persian", "rev": "234714078a", "type": "model",
     "gb": 1.3, "files": ["pytorch_model.bin", "config.json", "preprocessor_config.json", "special_tokens_map.json",
                          "vocab.json"]},
    {"dir": "asr_whisper_fa", "repo": "BuzzASR/persian", "rev": "3903cb82fd", "type": "model", "gb": 3.2,
     "files": ["model.safetensors", "added_tokens.json", "config.json", "generation_config.json", "merges.txt",
               "normalizer.json", "preprocessor_config.json", "special_tokens_map.json", "tokenizer_config.json",
               "vocab.json"]},
    {"dir": "asr_en", "repo": "facebook/wav2vec2-base-960h", "rev": "22aad52d43", "type": "model", "gb": 0.4,
     "files": ["model.safetensors", "config.json", "feature_extractor_config.json", "preprocessor_config.json",
               "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]},
]


def _unzip(path: Path, dest: Path) -> None:
    with zipfile.ZipFile(path) as z:
        for m in z.namelist():  # refuse path traversal from a downloaded archive
            if Path(m).is_absolute() or ".." in Path(m).parts:
                raise ValueError(f"unsafe path in {path.name}: {m}")
        z.extractall(dest)


def fetch(names=None, downloader=None, extract=_unzip) -> None:
    if downloader is None:
        from huggingface_hub import hf_hub_download as downloader
    for src in SOURCES:
        if names and src["dir"] not in names:
            continue
        dest = RAW / src["dir"]
        dest.mkdir(parents=True, exist_ok=True)
        for f in src["files"]:
            ensure_free(src["gb"])
            p = downloader(repo_id=src["repo"], filename=f, revision=src["rev"], repo_type=src["type"], local_dir=str(dest))
            if f in src.get("unzip", {}):
                extract(Path(p), dest / src["unzip"][f])


if __name__ == "__main__":
    fetch(sys.argv[1:] or None)
