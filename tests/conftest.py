import warnings

import pytest

warnings.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def _no_grad():
    import torch

    with torch.no_grad():
        yield
