import gc

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "vox: needs VoXtream3; run with the venv_vox python")


@pytest.fixture(autouse=True, scope="module")
def _free_between_modules():
    yield
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
