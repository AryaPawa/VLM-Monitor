"""Capture selected attention rows without switching the model to eager attention.

We wrap the registered "sdpa" attention function. When a decoder layer's attention module
carries a `_cra_capture` request, the wrapper recomputes softmax(q_r K^T * scale) for the
requested query rows r only (with the causal mask), averages over heads, and stores it.
The layer's output still comes from the original SDPA kernel, so outputs are unchanged.
This is how FastV's layer-(K-1) ranking and the discarded-evidence-mass (DEM) features are
read at negligible cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

_INSTALLED = False


@dataclass
class CaptureRequest:
    rows: torch.Tensor  # 1-D LongTensor of query positions to capture
    result: torch.Tensor | None = field(default=None)  # [len(rows), S] float32, head-averaged


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def compute_rows(query: torch.Tensor, key: torch.Tensor, rows: torch.Tensor, scaling: float) -> torch.Tensor:
    """Head-averaged causal attention probabilities for the given query rows (batch 1)."""
    if query.shape[0] != 1:
        raise ValueError("attention capture supports batch size 1 only")
    n_rep = query.shape[1] // key.shape[1]
    k = _repeat_kv(key, n_rep).float()  # [1,H,S,d]
    q = query[:, :, rows, :].float()  # [1,H,R,d]
    scores = torch.matmul(q, k.transpose(-1, -2)) * scaling  # [1,H,R,S]
    s = k.shape[2]
    key_idx = torch.arange(s, device=scores.device)
    causal = key_idx[None, :] > rows.to(scores.device)[:, None]  # [R,S]
    scores = scores.masked_fill(causal[None, None], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return probs.mean(dim=1)[0]  # [R,S]


def install() -> None:
    """Idempotently wrap the sdpa attention function."""
    global _INSTALLED
    if _INSTALLED:
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    orig = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def sdpa_with_capture(module, query, key, value, attention_mask, **kwargs):
        req = getattr(module, "_cra_capture", None)
        if req is not None:
            scaling = kwargs.get("scaling")
            if scaling is None:
                scaling = query.shape[-1] ** -0.5
            req.result = compute_rows(query, key, req.rows, float(scaling))
        return orig(module, query, key, value, attention_mask, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_with_capture
    _INSTALLED = True
