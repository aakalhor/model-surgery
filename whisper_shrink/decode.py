"""Greedy decoding used for EVERY system: forced <|fa|> transcribe prompt, argmax over the system's kept
vocabulary, stop at <|endoftext|> or after 225 new tokens."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from whisper_shrink.load import MODEL_DIR

MAX_NEW = 225
EOT = 50257


@lru_cache(maxsize=None)
def tokenizer(model_dir: str = str(MODEL_DIR)):
    from transformers import WhisperTokenizerFast

    return WhisperTokenizerFast.from_pretrained(model_dir)


@lru_cache(maxsize=None)
def extractor(model_dir: str = str(MODEL_DIR)):
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor.from_pretrained(model_dir)


def prompt_ids(model_dir: str = str(MODEL_DIR)) -> list[int]:
    t = tokenizer(model_dir)
    return [t.convert_tokens_to_ids(x) for x in
            ("<|startoftranscript|>", "<|fa|>", "<|transcribe|>", "<|notimestamps|>")]


def special_ids() -> list[int]:
    return list(range(EOT, len(tokenizer())))


def features(audios: list[np.ndarray], device: str = "cuda", model_dir: str = str(MODEL_DIR)) -> torch.Tensor:
    f = extractor(model_dir)(audios, sampling_rate=16000, return_tensors="pt").input_features
    return f.to(device, torch.float16)


def ids_to_text(ids: list[int], model_dir: str = str(MODEL_DIR)) -> str:
    return tokenizer(model_dir).decode(ids, skip_special_tokens=True).strip()


@torch.no_grad()
def greedy_ids(sw, feats: torch.Tensor, max_new: int = MAX_NEW, use_cache: bool = True) -> list[list[int]]:
    """Original-vocabulary token ids per clip (prompt and EOT excluded)."""
    m = sw.model
    b = feats.shape[0]
    enc = m.model.encoder(feats).last_hidden_state
    prompt = prompt_ids(str(getattr(sw, "model_dir", MODEL_DIR)))
    seq = sw.to_pos(torch.tensor([prompt] * b, device=feats.device))
    # a cut vocabulary may have lost <|endoftext|>: then nothing stops early and MAX_NEW ends the clip
    eot_pos = sw.to_pos(torch.tensor([[EOT]], device=feats.device))[0, 0] if (sw.inv is None or EOT in sw.inv) else -1
    done = torch.zeros(b, dtype=torch.bool, device=feats.device)
    out: list[list[int]] = [[] for _ in range(b)]
    past = None
    for step in range(max_new):
        if use_cache:
            inp = seq if past is None else seq[:, -1:]
            start = 0 if past is None else seq.shape[1] - 1
        else:
            inp, start = seq, 0
        pos = torch.arange(start, start + inp.shape[1], device=feats.device).unsqueeze(0).expand(b, -1)
        r = m.model.decoder(input_ids=inp, encoder_hidden_states=enc, past_key_values=past,
                            use_cache=use_cache, position_ids=pos)
        if use_cache:
            past = r.past_key_values
        nxt = m.proj_out(r.last_hidden_state[:, -1]).argmax(-1)
        orig = sw.to_orig(nxt).tolist()
        for i in range(b):
            if not done[i]:
                if nxt[i] == eot_pos:
                    done[i] = True
                else:
                    out[i].append(int(orig[i]))
        if bool(done.all()):
            break
        seq = torch.cat([seq, nxt[:, None]], dim=1)
    return out
