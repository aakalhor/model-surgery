import gc

import pytest
import torch


@pytest.fixture(scope="session")
def full():
    """One copy of the 3 GB model for the whole run (RAM and GPU are tight on this machine)."""
    from whisper_shrink import load

    return load.load_full()


@pytest.fixture(scope="session")
def sw(full):
    from whisper_shrink import load

    return load.load_shrunk(*full)


@pytest.fixture(autouse=True, scope="module")
def _free_between_modules():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
