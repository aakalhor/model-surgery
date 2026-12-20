import tts.fetch_data as fd


def test_ensure_free_runs_before_every_download(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(fd, "ensure_free", lambda gb: events.append(("free", gb)))
    monkeypatch.setattr(fd, "RAW", tmp_path)

    def fake_dl(repo_id, filename, revision, repo_type, local_dir):
        events.append(("dl", repo_id, filename, revision))
        return str(tmp_path / filename)

    fd.fetch(downloader=fake_dl, extract=lambda *a: None)
    dls = [e for e in events if e[0] == "dl"]
    assert len(dls) == sum(len(s["files"]) for s in fd.SOURCES)
    for i, e in enumerate(events):
        if e[0] == "dl":
            assert events[i - 1][0] == "free", e
    assert all(len(e[3]) >= 7 for e in dls)  # every download pinned to a commit
