"""Environment check for the Persian TTS experiment."""
import shutil


def espeak_phonemize(text: str, language: str = "en-us") -> str:
    import espeakng_loader
    from phonemizer import phonemize
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    return phonemize(text, language=language, backend="espeak", strip=True,
                     preserve_punctuation=True, with_stress=True)


def env_report() -> dict:
    import torch

    cuda = torch.cuda.is_available()
    try:
        espeak_ok = bool(espeak_phonemize("hello").strip())
    except Exception:
        espeak_ok = False
    return {
        "torch": torch.__version__,
        "cuda": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "espeak_ok": espeak_ok,
        "free_gb": shutil.disk_usage("C:/").free / 1e9,
    }


if __name__ == "__main__":
    print(env_report())
