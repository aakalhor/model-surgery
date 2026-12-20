from tts.env_check import env_report


def test_env_report_has_cuda_and_espeak():
    r = env_report()
    assert r["cuda"] is True
    assert "3070" in (r["gpu"] or "")
    assert r["espeak_ok"] is True
    assert r["free_gb"] > 10
