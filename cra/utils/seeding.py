"""Deterministic per-item seeds, identical across models, shards and reruns."""
from __future__ import annotations

import hashlib
import random

import numpy as np


def stable_int(*parts: object, bits: int = 63) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") & ((1 << bits) - 1)


def item_rng(*parts: object) -> np.random.Generator:
    return np.random.default_rng(stable_int(*parts))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # analysis-only environments
        pass
