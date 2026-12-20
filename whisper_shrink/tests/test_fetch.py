import io
import shutil
import tarfile
from collections import namedtuple

import pytest

from whisper_shrink import fetch


def _tar(path, names):
    with tarfile.open(path, "w:gz") as t:
        for n in names:
            data = b"RIFF0000"
            info = tarfile.TarInfo(n)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def test_ensure_free_raises_when_short(monkeypatch):
    U = namedtuple("U", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: U(100e9, 99e9, 1e9))
    with pytest.raises(RuntimeError):
        fetch.ensure_free(2)


def test_extract_subset_only_keeps_named(tmp_path):
    tp = tmp_path / "a.tar.gz"
    _tar(tp, ["dev/a.wav", "dev/b.wav", "dev/c.wav"])
    out = tmp_path / "out"
    fetch._extract(tp, out, keep={"b.wav"})
    assert sorted(p.name for p in out.iterdir()) == ["b.wav"]
    assert not tp.exists()


def test_extract_rejects_path_traversal(tmp_path):
    tp = tmp_path / "bad.tar.gz"
    _tar(tp, ["../x.wav"])
    with pytest.raises(ValueError):
        fetch._extract(tp, tmp_path / "out")
