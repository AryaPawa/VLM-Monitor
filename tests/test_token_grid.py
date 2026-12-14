"""The object-mask -> visual-token mapping with the REAL image-processor configurations
of LLaVA-1.5 (CLIP 336, patch 14) and Qwen2.5-VL / Qwen3-VL (patch 14/16, merge 2)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from cra.models.adapters import expand2square, mean_fill
from cra.models.operators import pool_cells
from cra.models.token_grid import kept_fraction, object_token_coverage

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def llava_proc():
    from transformers import CLIPImageProcessor

    ip = CLIPImageProcessor(size={"shortest_edge": 336}, crop_size={"height": 336, "width": 336},
                            image_mean=CLIP_MEAN, image_std=CLIP_STD, do_center_crop=True)
    return SimpleNamespace(image_processor=ip, patch_size=14)


def qwen_proc(patch: int):
    from transformers import Qwen2VLImageProcessor

    ip = Qwen2VLImageProcessor(patch_size=patch, merge_size=2, temporal_patch_size=2,
                               min_pixels=4 * 28 * 28, max_pixels=1024 * 28 * 28,
                               image_mean=CLIP_MEAN, image_std=CLIP_STD)
    return SimpleNamespace(image_processor=ip)


def test_llava_square_left_half():
    mask = np.zeros((336, 336), np.uint8)
    mask[:, :168] = 1
    cov = object_token_coverage(llava_proc(), "llava", mask).reshape(24, 24)
    assert np.allclose(cov[:, :12], 1.0, atol=1e-3)
    assert np.allclose(cov[:, 12:], 0.0, atol=1e-3)


def test_llava_pad_to_square_keeps_whole_frame():
    # wide image: centre-crop would cut the left object out; padding keeps it
    mask = np.zeros((300, 600), np.uint8)
    mask[:, :60] = 1  # leftmost 10%
    p = llava_proc()
    crop = object_token_coverage(p, "llava", mask)
    pad = object_token_coverage(p, "llava", mask, pad_to_square=True).reshape(24, 24)
    assert crop.sum() < 1e-3  # cropped away entirely
    # 600px -> 336: 60px -> 33.6px = 2.4 token columns; rows 6..17 hold the image
    assert pad[:, :2][6:18].min() > 0.95
    assert pad[:6].max() < 0.02 and pad[18:].max() < 0.02  # padding rows: only resize blur
    assert abs(pad.sum() - 2.4 * 12) < 1.5


@pytest.mark.parametrize("patch", [14, 16])
def test_qwen_quadrant(patch):
    unit = patch * 2
    h, w = unit * 6, unit * 8  # exact multiple: no resize
    mask = np.zeros((h, w), np.uint8)
    mask[: h // 2, : w // 2] = 1
    p = qwen_proc(patch)
    p.image_processor.min_pixels = p.image_processor.max_pixels = None
    p.image_processor.size = {"shortest_edge": unit * unit * 4, "longest_edge": unit * unit * 4096}
    cov = object_token_coverage(p, "qwen2_5_vl", mask, merge_size=2)
    assert cov.shape == (6 * 8,)
    g = cov.reshape(6, 8)
    assert np.allclose(g[:3, :4], 1.0, atol=1e-3)
    assert g.sum() == pytest.approx(12.0, abs=1e-2)


def test_kept_fraction_rules():
    cov = np.zeros(16, np.float32)
    cov[[0, 1, 4, 5]] = 1.0  # a 2x2 object in a 4x4 grid
    resid = np.ones(16, np.float32)
    resid[[0, 1]] = 0.0
    assert kept_fraction(cov, resid, "random") == pytest.approx(0.5)
    cells = pool_cells(4, 4, 2, 2)
    assert kept_fraction(cov, resid, "pool", pool_cells=cells) == pytest.approx(1.0)  # one full cell
    cov2 = np.zeros(16, np.float32)
    cov2[[5]] = 1.0  # a single token: diluted to 25% of its cell
    assert kept_fraction(cov2, resid, "pool", pool_cells=cells) == pytest.approx(0.0)
    assert kept_fraction(cov, resid, "identity") == 1.0
    assert np.isnan(kept_fraction(np.zeros(16, np.float32), resid, "random"))


def test_expand2square_centres():
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    out = expand2square(img, (1, 2, 3))
    assert out.size == (40, 40)
    a = np.array(out)
    assert tuple(a[0, 0]) == (1, 2, 3) and tuple(a[20, 20]) == (255, 0, 0)
    assert mean_fill(llava_proc()) == (123, 117, 104)
