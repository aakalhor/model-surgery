"""Pinned downloads: Whisper large-v3 and FLEURS splits. Run with `python -I -m whisper_shrink.run fetch`."""
from __future__ import annotations

import shutil
import tarfile
from pathlib import Path, PurePosixPath

from tts.data_mana import ensure_free  # noqa: F401  (re-exported)

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "data" / "whisper_shrink"
WHISPER = ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1")
FLEURS = ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
MODEL_FILES = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
               "added_tokens.json", "special_tokens_map.json", "preprocessor_config.json")


def _download(repo: str, filename: str, revision: str, repo_type: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download(repo_id=repo, filename=filename, revision=revision, repo_type=repo_type,
                          local_dir=dest.parent / ".dl")
    shutil.move(src, dest)
    return dest


def _extract(tar_path: Path, out_dir: Path, keep: set[str] | None = None) -> None:
    """Extract wav members flat into out_dir (only names in `keep` if given), then delete the tarball."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as t:
        for m in t:
            p = PurePosixPath(m.name)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"unsafe tar member {m.name!r}")
            if not m.isfile() or (keep is not None and p.name not in keep):
                continue
            with t.extractfile(m) as src, open(out_dir / p.name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    Path(tar_path).unlink()


def fetch_model() -> Path:
    d = ROOT / "whisper-large-v3"
    for f in MODEL_FILES:
        if not (d / f).exists():
            if f == "model.safetensors":
                ensure_free(3.5)
            try:
                _download(WHISPER[0], f, WHISPER[1], "model", d / f)
            except Exception as e:  # merges.txt etc. may be absent in some revisions
                if f == "model.safetensors" or f == "config.json":
                    raise
                print("skip", f, type(e).__name__)
    return d


def fetch_fleurs(lang: str, split: str, keep: set[str] | None = None) -> Path:
    d = ROOT / "fleurs" / lang / split
    tsv = d / f"{split}.tsv"
    if not tsv.exists():
        _download(FLEURS[0], f"data/{lang}/{split}.tsv", FLEURS[1], "dataset", tsv)
    have = {p.name for p in d.glob("*.wav")}
    want = keep if keep is not None else None
    if want is not None and want <= have:
        return d
    if want is None and (d / ".complete").exists():
        return d
    ensure_free(1.5)
    tp = _download(FLEURS[0], f"data/{lang}/audio/{split}.tar.gz", FLEURS[1], "dataset", d / f"{split}.tar.gz")
    _extract(tp, d, keep)
    if want is None:
        (d / ".complete").touch()
    return d
