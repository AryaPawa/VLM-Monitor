"""Visual-token compression operators (plan v2, Section 9).

All operators act on the projected visual tokens V [N, D] that the LLM would receive, in
the LLM's raster order over the token grid (gh x gw). They return the tokens to place in
the sequence, their position ids, and bookkeeping used by the analysis:

  kept_orig : original token indices that survive (selection operators) or, for pooling,
              the representative (centre) token of each pooled cell
  resid     : per original token, how much of it is lost, in [0, 1]
              (selection: 1 dropped / 0 kept; pooling: ||v - pooled(v)|| / ||v||, clipped to 1)

Position ids: by default every surviving token keeps its ORIGINAL position id (1-D for
LLaVA, 3-D M-RoPE for Qwen), and pooled tokens take the position of their cell's centre
token. Text after the image keeps its original positions. This makes pruning a pure
erasure of tokens, and is the only consistent choice for M-RoPE models.

FastV is applied inside the LLM (see adapters.py); here it only returns its spec.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from cra.utils.seeding import item_rng

POOL_FACTORS = {0.5: (1, 2), 0.25: (2, 2), 0.111: (3, 3)}
OPERATORS = ("identity", "random", "pool", "divprune", "fastv", "resolution")


@dataclass
class FastVSpec:
    K: int  # prune before decoder layer K, using attention captured at layer K-1
    keep_k: int  # number of visual tokens kept from layer K on
    kept_orig: torch.Tensor | None = None  # filled by the forward pass at prefill, then fixed


@dataclass
class OpResult:
    vis: torch.Tensor  # [k, D]
    deepstack: list[torch.Tensor] | None  # Qwen3-VL: per-layer [k, D]
    pos: torch.Tensor  # [k] (1-D rope) or [3, k] (M-RoPE)
    kept_orig: torch.Tensor  # [k] long
    resid: np.ndarray  # [N] float32 in [0, 1]
    fastv: FastVSpec | None = None


def keep_count(budget: float, n: int) -> int:
    return max(1, min(n, int(round(budget * n))))


def _select(vis, deepstack, pos, idx: torch.Tensor, n: int) -> OpResult:
    idx = torch.sort(idx).values
    resid = np.ones(n, dtype=np.float32)
    resid[idx.cpu().numpy()] = 0.0
    ds = [d[idx] for d in deepstack] if deepstack is not None else None
    p = pos[..., idx]
    return OpResult(vis=vis[idx], deepstack=ds, pos=p, kept_orig=idx, resid=resid)


def op_identity(vis, deepstack, pos, grid, **_) -> OpResult:
    n = vis.shape[0]
    idx = torch.arange(n, device=vis.device)
    return OpResult(vis=vis, deepstack=deepstack, pos=pos, kept_orig=idx, resid=np.zeros(n, dtype=np.float32))


def op_random(vis, deepstack, pos, grid, budget: float, item_key: str, **_) -> OpResult:
    n = vis.shape[0]
    k = keep_count(budget, n)
    perm = item_rng("random-drop", item_key).permutation(n)  # nested across budgets
    idx = torch.as_tensor(perm[:k], dtype=torch.long, device=vis.device)
    return _select(vis, deepstack, pos, idx, n)


def divprune_indices(vis: torch.Tensor, k: int) -> torch.Tensor:
    """Greedy max-min diversity selection (DivPrune, Alvar et al. 2025), cosine distance."""
    x = torch.nn.functional.normalize(vis.float(), dim=-1)
    dist = 1.0 - x @ x.T  # [N, N]
    n = dist.shape[0]
    sel = torch.empty(k, dtype=torch.long, device=vis.device)
    if n == 1:
        sel[0] = 0
        return sel
    # first pick: the token whose nearest other token is farthest away
    scores = torch.topk(dist, 2, dim=0, largest=False).values[1, :]
    sel[0] = torch.argmax(scores)
    min_d = dist[sel[0]].clone()
    min_d[sel[0]] = -math.inf
    for i in range(1, k):
        nxt = torch.argmax(min_d)
        sel[i] = nxt
        min_d = torch.minimum(min_d, dist[nxt])
        # a picked token must never be picked again: with exact duplicates (or rounding, where
        # 1 - cos(x, x) is not exactly 0) its distance can tie with or beat the unpicked tokens
        min_d[nxt] = -math.inf
    return sel


def op_divprune(vis, deepstack, pos, grid, budget: float, **_) -> OpResult:
    n = vis.shape[0]
    k = keep_count(budget, n)
    return _select(vis, deepstack, pos, divprune_indices(vis, k), n)


def pool_cells(gh: int, gw: int, fr: int, fc: int) -> list[tuple[list[int], int]]:
    """Return [(member raster indices, centre raster index)] in pooled raster order."""
    cells = []
    for i in range(math.ceil(gh / fr)):
        r0, r1 = i * fr, min(gh, (i + 1) * fr)
        for j in range(math.ceil(gw / fc)):
            c0, c1 = j * fc, min(gw, (j + 1) * fc)
            members = [r * gw + c for r in range(r0, r1) for c in range(c0, c1)]
            centre = (r0 + (r1 - r0 - 1) // 2) * gw + (c0 + (c1 - c0 - 1) // 2)
            cells.append((members, centre))
    return cells


def op_pool(vis, deepstack, pos, grid, budget: float, **_) -> OpResult:
    gh, gw = grid
    n = vis.shape[0]
    if gh * gw != n:
        raise ValueError(f"grid {grid} does not match {n} visual tokens")
    if budget not in POOL_FACTORS:
        raise ValueError(f"pooling budget must be one of {sorted(POOL_FACTORS)}, got {budget}")
    fr, fc = POOL_FACTORS[budget]
    cells = pool_cells(gh, gw, fr, fc)
    pooled, centres, ds_pooled = [], [], [[] for _ in (deepstack or [])]
    resid = np.zeros(n, dtype=np.float32)
    vf = vis.float()
    for members, centre in cells:
        m = torch.as_tensor(members, device=vis.device)
        p = vf[m].mean(0)
        pooled.append(p)
        centres.append(centre)
        err = (vf[m] - p).norm(dim=-1) / vf[m].norm(dim=-1).clamp_min(1e-12)
        resid[members] = err.clamp(0, 1).cpu().numpy()
        for li, d in enumerate(deepstack or []):
            ds_pooled[li].append(d[m].float().mean(0))
    centres_t = torch.as_tensor(centres, dtype=torch.long, device=vis.device)
    out_vis = torch.stack(pooled).to(vis.dtype)
    ds = [torch.stack(x).to(deepstack[0].dtype) for x in ds_pooled] if deepstack is not None else None
    return OpResult(vis=out_vis, deepstack=ds, pos=pos[..., centres_t], kept_orig=centres_t, resid=resid)


def op_fastv(vis, deepstack, pos, grid, budget: float, K: int = 2, **_) -> OpResult:
    res = op_identity(vis, deepstack, pos, grid)
    res.fastv = FastVSpec(K=int(K), keep_k=keep_count(budget, vis.shape[0]))
    return res


def apply_operator(name: str, vis, deepstack, pos, grid, budget: float, item_key: str, K: int = 2) -> OpResult:
    if name in ("identity", "resolution") or (budget >= 1.0 and name != "fastv"):
        # resolution acts on the image before encoding; the token set is then kept whole
        return op_identity(vis, deepstack, pos, grid)
    fn = {"random": op_random, "pool": op_pool, "divprune": op_divprune, "fastv": op_fastv}.get(name)
    if fn is None:
        raise ValueError(f"unknown operator {name}; choose from {OPERATORS}")
    return fn(vis, deepstack, pos, grid, budget=budget, item_key=item_key, K=K)
