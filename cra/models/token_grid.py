"""Map an object mask onto a model's visual-token grid (plan v2, P3 primary axis).

The mask is pushed through the model's OWN image processor (same resize / crop / pad), so
the mapping is exact for every model without re-implementing its geometry. Because the
processor is affine per pixel (resize is linear, normalisation is affine), we process
three images -- the mask, an all-black and an all-white image -- and recover per-pixel
coverage as (p_mask - p_black) / max(p_white - p_black). Padding regions get 0.

Returns coverage per LLM visual token in the LLM's raster order, in [0, 1].
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _coverage_pixels(pm: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Fraction of each processed pixel's area that is object.

    Normalise by the interior white-minus-black step (a constant: 1/std), NOT by the local
    p1 - p0: at a pad/image boundary the local step shrinks with the image weight, and a
    local ratio would call a mostly-padding pixel fully covered.
    """
    den = float(np.max(p1 - p0))
    if den <= 1e-6:
        return np.zeros_like(pm, dtype=np.float32)
    return np.clip((pm - p0) / den, 0.0, 1.0).astype(np.float32)


def object_token_coverage(processor, family: str, mask: np.ndarray, merge_size: int = 2,
                          pad_to_square: bool = False) -> np.ndarray:
    """mask: HxW bool/uint8 in the ORIGINAL image geometry.

    pad_to_square must match the adapter (LLaVA-1.5 pads with the mean colour); the padded
    region is identical in all three images, so its coverage is 0 by construction.
    """
    m = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if m.ndim == 3:
        m = m[..., 0]
    h, w = m.shape
    imgs = [Image.fromarray(np.stack([m] * 3, -1)),
            Image.fromarray(np.zeros((h, w, 3), np.uint8)),
            Image.fromarray(np.full((h, w, 3), 255, np.uint8))]
    if pad_to_square:
        from cra.models.adapters import expand2square, mean_fill

        imgs = [expand2square(im, mean_fill(processor)) for im in imgs]
    ip = processor.image_processor
    outs = [ip(images=[im], return_tensors="pt") for im in imgs]
    pvs = [o["pixel_values"].float().cpu().numpy() for o in outs]

    if family == "llava":
        pm, p0, p1 = (p[0, 0] for p in pvs)  # channel 0, [H', W']
        cov = _coverage_pixels(pm, p0, p1)
        ps = processor.patch_size if getattr(processor, "patch_size", None) else 14
        gh, gw = cov.shape[0] // ps, cov.shape[1] // ps
        cov = cov[: gh * ps, : gw * ps].reshape(gh, ps, gw, ps).mean(axis=(1, 3))
        return cov.reshape(-1).astype(np.float32)

    # Qwen: rows of pixel_values are patches ordered (t, h/m, w/m, m, m); each row is
    # (C, T, P, P) flattened. Consecutive m*m rows form one LLM token.
    thw = outs[0]["image_grid_thw"].cpu().numpy()[0]
    c = 3
    tp = int(getattr(ip, "temporal_patch_size", 2))
    p = int(getattr(ip, "patch_size", 14))
    rows = [x.reshape(x.shape[0], c, tp, p, p)[:, 0, 0] for x in pvs]  # channel 0, frame 0
    cov_rows = _coverage_pixels(rows[0], rows[1], rows[2]).mean(axis=(1, 2))  # [n_patches]
    mm = merge_size * merge_size
    if cov_rows.shape[0] % mm != 0 or cov_rows.shape[0] != int(np.prod(thw)):
        raise ValueError("unexpected Qwen patch layout")
    return cov_rows.reshape(-1, mm).mean(axis=1).astype(np.float32)


def kept_fraction(coverage: np.ndarray, resid: np.ndarray, operator: str,
                  kept_orig: np.ndarray | None = None, pool_cells=None) -> float:
    """Coverage-weighted fraction of the object that survives compression.

    selection operators (random, divprune, fastv): mass on kept tokens / total mass.
    pool: mass lying in pooled cells where the object covers >= 50% of the cell
          ("not diluted below one token"), pre-registered in prereg/G0_preregistration.md.
    identity / resolution: 1.0 by definition (resolution is analysed on its own grid).
    """
    total = float(coverage.sum())
    if total <= 0:
        return float("nan")
    if operator in ("identity", "resolution"):
        return 1.0
    if operator == "pool":
        if pool_cells is None:
            raise ValueError("pool_cells required for the pooling operator")
        kept = 0.0
        for members, _ in pool_cells:
            cmean = float(coverage[members].mean())
            if cmean >= 0.5:
                kept += float(coverage[members].sum())
        return kept / total
    kept_mask = resid < 0.5
    return float(coverage[kept_mask].sum()) / total
