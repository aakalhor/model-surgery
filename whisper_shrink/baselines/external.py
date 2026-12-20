"""OpenAI's own smaller Whisper models, scored on the same test set with the same greedy loop."""
from __future__ import annotations

import shutil

import torch

from whisper_shrink import data, eval as ev, load
from whisper_shrink.fetch import ROOT, ensure_free

MODELS = ("openai/whisper-medium", "openai/whisper-small", "openai/whisper-base", "openai/whisper-large-v3-turbo")
PATTERNS = ["model.safetensors", "*.json", "merges.txt", "vocab.json", "normalizer.json"]


def score(model_id: str, revision: str, items=None, keep_files: bool = False) -> dict:
    from huggingface_hub import snapshot_download
    from transformers import WhisperForConditionalGeneration

    items = data.test_items() if items is None else items
    name = model_id.split("/")[-1]
    d = ROOT / "external" / name
    ensure_free(3.5)
    snapshot_download(model_id, revision=revision, local_dir=d, allow_patterns=PATTERNS)
    try:
        m = WhisperForConditionalGeneration.from_pretrained(str(d), torch_dtype=torch.float16, use_safetensors=True)
        sw = load.ShrunkWhisper(m.to("cuda").eval(), None, "cuda", model_dir=d)
        n = sum(p.numel() for p in m.parameters())
        r = ev.score_set(sw, items, f"external_{name}_{revision[:8]}")
        r.update(model=model_id, revision=revision, params=n)
        del sw, m
        torch.cuda.empty_cache()
        return r
    finally:
        if not keep_files:
            shutil.rmtree(d, ignore_errors=True)
