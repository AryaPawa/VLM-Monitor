"""One inference path for LLaVA-1.5, Qwen2.5-VL and Qwen3-VL with token compression.

Why a custom path: compression must act on the projected visual tokens (and, for
Qwen3-VL, on the DeepStack features with the SAME indices), position ids must be kept
consistent (M-RoPE), and FastV must drop tokens between decoder layers. We therefore:

  1. run the stock processor and vision tower (`encode`),
  2. apply an operator to the visual tokens (`cra.models.operators`),
  3. run the stock decoder layers ourselves (`_run`), mirroring the stock text-model loop:
     rotary embeddings once, layers with a causal SDPA mask, DeepStack injection after the
     first layers (Qwen3-VL), final norm, lm_head,
  4. decode greedily (or by sampling) with our own minimal KV cache (`KVCache`). The
     cache stores, per decoder layer, exactly the keys/values that layer saw at prefill
     (for FastV, layers >= K only hold the kept tokens), so a cached decode step computes
     the same function as re-running the whole sequence (`use_cache=False`, kept as the
     reference and checked in tests/test_adapters.py).

`verify_identity.py` checks that step 3 with the identity operator reproduces the stock
model's logits and greedy answers (plan v2 Exp 0 gate: "100% outputs identical").
Batch size is 1 by design (no padding logic, exact per-item timing).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from cra.models import attention_capture
from cra.models.operators import FastVSpec, OpResult

FAMILIES = ("llava", "qwen2_5_vl", "qwen3_vl")


class KVCache:
    """Minimal per-layer key/value cache (batch 1). The HF attention modules only call
    `update(key, value, layer_idx, cache_kwargs)`. Layers may hold different lengths (FastV),
    which is why the stock DynamicCache bookkeeping is not used."""

    def __init__(self):
        self.k: dict[int, torch.Tensor] = {}
        self.v: dict[int, torch.Tensor] = {}

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx in self.k:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], key], dim=2)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], value], dim=2)
        else:
            self.k[layer_idx], self.v[layer_idx] = key, value
        return self.k[layer_idx], self.v[layer_idx]

    def lengths(self) -> dict[int, int]:
        return {i: int(k.shape[2]) for i, k in self.k.items()}

    def truncate(self, lengths: dict[int, int]) -> None:
        """Roll back to a previous state (used to reuse one prefill for several samples)."""
        for i, n in lengths.items():
            self.k[i] = self.k[i][:, :, :n]
            self.v[i] = self.v[i][:, :, :n]


# --------------------------------------------------------------------------- data
@dataclass
class Encoded:
    input_ids: torch.Tensor  # [T]
    text_embeds: torch.Tensor  # [T, D]
    vis: torch.Tensor  # [N, D]
    deepstack: list[torch.Tensor] | None  # Qwen3-VL: per-layer [N, D]
    vis_start: int
    vis_end: int  # exclusive
    pos: torch.Tensor  # [T] (LLaVA) or [3, T] (Qwen)
    grid: tuple[int, int]
    encode_ms: float = 0.0


@dataclass
class RunOut:
    logits: torch.Tensor  # [V] float32, next-token logits at the last position
    hidden_last: torch.Tensor | None  # [nL, D] residual stream at hidden_layers, last position
    hidden_vis: torch.Tensor | None  # [nL, D] mean over the visual tokens present at that layer
    attn: dict[int, torch.Tensor] = field(default_factory=dict)  # layer -> [N_orig_vis] last-row attention
    fastv_kept: torch.Tensor | None = None


@dataclass
class GenOut:
    text: str
    token_ids: list[int]
    token_probs: list[float]  # prob of each chosen token (incl. EOS if generated)
    first_entropy: float
    first_top_prob: float
    p_yes: float
    p_no: float
    hidden_last: torch.Tensor | None
    hidden_ans: torch.Tensor | None
    hidden_vis: torch.Tensor | None
    attn: dict[int, torch.Tensor]
    kept_orig: torch.Tensor
    resid: np.ndarray
    n_vis_kept: int
    seq_len: int
    prefill_ms: float
    n_forwards: int


def set_pixel_budget(processor, min_pixels: int | None, max_pixels: int | None) -> None:
    """Make the Qwen pixel limits effective for slow and fast image processors alike."""
    ip = getattr(processor, "image_processor", None)
    if ip is None or (min_pixels is None and max_pixels is None):
        return
    size = dict(getattr(ip, "size", None) or {})
    if "longest_edge" in size or "shortest_edge" in size or hasattr(ip, "max_pixels"):
        if min_pixels is not None:
            size["shortest_edge"] = int(min_pixels)
            if hasattr(ip, "min_pixels"):
                ip.min_pixels = int(min_pixels)
        if max_pixels is not None:
            size["longest_edge"] = int(max_pixels)
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = int(max_pixels)
        ip.size = size


def expand2square(img: Image.Image, fill: tuple[int, int, int]) -> Image.Image:
    """LLaVA-1.5's own evaluation preprocessing (image_aspect_ratio='pad'): pad the short side
    with the image-processor mean colour, centred, before the CLIP resize/crop."""
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    out = Image.new(img.mode, (side, side), fill)
    out.paste(img, ((side - w) // 2, (side - h) // 2))
    return out


def mean_fill(processor) -> tuple[int, int, int]:
    mean = getattr(processor.image_processor, "image_mean", None) or [0.5, 0.5, 0.5]
    return tuple(int(round(x * 255)) for x in mean[:3])


# ------------------------------------------------------------------------ adapter
class VLMAdapter:
    def __init__(self, model, processor, family: str, device: torch.device | str, spec: dict | None = None):
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family}")
        attention_capture.install()
        self.model = model.eval()
        self.processor = processor
        self.family = family
        self.device = torch.device(device)
        self.spec = spec or {}
        cfg = model.config
        self.text_model = model.model.language_model
        self.text_cfg = self.text_model.config
        if getattr(self.text_cfg, "_attn_implementation", "sdpa") != "sdpa":
            raise ValueError("load the model with attn_implementation='sdpa' (needed for causal masking + capture)")
        self.layers = self.text_model.layers
        self.n_layers = len(self.layers)
        self.lm_head = model.lm_head
        self.embed = model.get_input_embeddings()
        self.dtype = self.embed.weight.dtype
        self.image_token_id = getattr(cfg, "image_token_id", None)
        if self.image_token_id is None:
            self.image_token_id = getattr(cfg, "image_token_index")
        self.tokenizer = processor.tokenizer
        self.eos_ids = self._eos_ids()
        self.yes_ids, self.no_ids = self._yes_no_ids()
        self.pad_to_square = bool(self.spec.get("pad_to_square", False))

    def prepare_image(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        if self.pad_to_square:
            image = expand2square(image, mean_fill(self.processor))
        return image

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, spec: dict, device: str, revision: str | None = None) -> "VLMAdapter":
        from transformers import AutoProcessor

        family = spec["family"]
        if family == "llava":
            from transformers import LlavaForConditionalGeneration as M
        elif family == "qwen2_5_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration as M
        else:
            from transformers import Qwen3VLForConditionalGeneration as M
        dtype = getattr(torch, spec.get("dtype", "bfloat16"))
        kw = {"revision": revision} if revision else {}
        proc_kw = {}
        if "min_pixels" in spec:
            proc_kw["min_pixels"] = int(spec["min_pixels"])
        if "max_pixels" in spec:
            proc_kw["max_pixels"] = int(spec["max_pixels"])
        processor = AutoProcessor.from_pretrained(spec["hf_id"], **kw, **proc_kw)
        set_pixel_budget(processor, proc_kw.get("min_pixels"), proc_kw.get("max_pixels"))
        model = M.from_pretrained(spec["hf_id"], torch_dtype=dtype, attn_implementation="sdpa", **kw)
        model.to(device)
        return cls(model, processor, family, device, spec)

    def _eos_ids(self) -> set[int]:
        ids: set[int] = set()
        gc = getattr(self.model, "generation_config", None)
        e = getattr(gc, "eos_token_id", None) if gc is not None else None
        if isinstance(e, int):
            ids.add(e)
        elif isinstance(e, (list, tuple)):
            ids.update(int(x) for x in e)
        if self.tokenizer.eos_token_id is not None:
            ids.add(int(self.tokenizer.eos_token_id))
        return ids

    def _yes_no_ids(self) -> tuple[list[int], list[int]]:
        def first_ids(variants):
            out = []
            for v in variants:
                toks = self.tokenizer.encode(v, add_special_tokens=False)
                if toks:
                    out.append(int(toks[0]))
            return sorted(set(out))

        yes = first_ids(["Yes", "yes", "YES", " Yes", " yes"])
        no = first_ids(["No", "no", "NO", " No", " no"])
        overlap = set(yes) & set(no)
        if overlap:  # a tokenizer that splits both words into a shared first piece
            yes = [i for i in yes if i not in overlap]
            no = [i for i in no if i not in overlap]
        return yes, no

    # ------------------------------------------------------------------ encode
    @torch.inference_mode()
    def encode(self, image: Image.Image, prompt: str) -> Encoded:
        t0 = time.perf_counter()
        image = self.prepare_image(image)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt")
        input_ids = inputs["input_ids"][0].to(self.device)
        mm = self.model.model
        deepstack = None
        if self.family == "llava":
            pv = inputs["pixel_values"].to(self.device, self.dtype)
            feats = mm.get_image_features(
                pixel_values=pv,
                vision_feature_layer=self.model.config.vision_feature_layer,
                vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
            )
            if isinstance(feats, (list, tuple)):
                feats = torch.cat([f.reshape(-1, f.shape[-1]) for f in feats], 0)
            vis = feats.reshape(-1, feats.shape[-1])
            side = int(round(math.sqrt(vis.shape[0])))
            if side * side != vis.shape[0]:
                raise ValueError(f"LLaVA visual tokens {vis.shape[0]} are not a square grid")
            grid = (side, side)
            pos = torch.arange(input_ids.shape[0], device=self.device)
        else:
            pv = inputs["pixel_values"].to(self.device, self.dtype)
            thw = inputs["image_grid_thw"].to(self.device)
            out = mm.get_image_features(pv, thw)
            if self.family == "qwen3_vl":
                embeds, deepstack = out
                deepstack = [d.reshape(-1, d.shape[-1]) for d in deepstack]
            else:
                embeds = out
            vis = torch.cat(list(embeds), 0) if isinstance(embeds, (list, tuple)) else embeds
            merge = int(self.model.config.vision_config.spatial_merge_size)
            t, h, w = (int(x) for x in thw[0].tolist())
            if t != 1:
                raise ValueError("single still images only (grid t must be 1)")
            grid = (h // merge, w // merge)
            ones = torch.ones_like(input_ids)[None]
            pos3, _ = mm.get_rope_index(input_ids=input_ids[None], image_grid_thw=thw, attention_mask=ones)
            pos = pos3[:, 0, :]  # [3, T]
        vis = vis.to(self.dtype)
        vis_idx = (input_ids == self.image_token_id).nonzero().flatten()
        n = vis.shape[0]
        if vis_idx.numel() != n:
            raise ValueError(f"{vis_idx.numel()} image placeholder tokens but {n} visual features")
        s, e = int(vis_idx[0]), int(vis_idx[-1]) + 1
        if e - s != n:
            raise ValueError("image placeholder tokens are not contiguous")
        if grid[0] * grid[1] != n:
            raise ValueError(f"grid {grid} does not match {n} visual tokens")
        text_embeds = self.embed(input_ids)
        return Encoded(input_ids, text_embeds, vis, deepstack, s, e, pos, grid,
                       encode_ms=(time.perf_counter() - t0) * 1e3)

    # ---------------------------------------------------------------- assemble
    def visual_positions(self, enc: Encoded) -> torch.Tensor:
        return enc.pos[..., enc.vis_start : enc.vis_end]

    def assemble(self, enc: Encoded, op: OpResult, contiguous_positions: bool = False):
        pre, post = enc.text_embeds[: enc.vis_start], enc.text_embeds[enc.vis_end :]
        embeds = torch.cat([pre, op.vis.to(self.dtype), post], 0)
        pos = torch.cat([enc.pos[..., : enc.vis_start], op.pos, enc.pos[..., enc.vis_end :]], -1)
        if contiguous_positions:
            if self.family != "llava":
                raise ValueError("contiguous positions are only defined for 1-D RoPE (LLaVA)")
            pos = torch.arange(embeds.shape[0], device=self.device)
        k = op.vis.shape[0]
        vis_mask = torch.zeros(embeds.shape[0], dtype=torch.bool, device=self.device)
        vis_mask[pre.shape[0] : pre.shape[0] + k] = True
        return embeds, pos, vis_mask, op.kept_orig.clone(), op.deepstack

    # ------------------------------------------------------------------ forward
    @torch.inference_mode()
    def _run(self, embeds, pos, vis_mask, vis_orig, deepstack, fastv: FastVSpec | None,
             capture_layers: tuple[int, ...] = (), hidden_layers: tuple[int, ...] = (),
             n_orig_vis: int | None = None, cache: KVCache | None = None) -> RunOut:
        h = embeds[None]
        pos_ids = pos[None] if pos.dim() == 1 else pos[:, None, :]
        cos, sin = self.text_model.rotary_emb(h, pos_ids)
        s = h.shape[1]
        cap_layers = set(capture_layers)
        if fastv is not None and fastv.kept_orig is None:
            if not 1 <= fastv.K <= self.n_layers - 1:
                raise ValueError(f"FastV K must be in [1, {self.n_layers - 1}]")
            cap_layers.add(fastv.K - 1)
        requests = {}
        for li in cap_layers:
            req = attention_capture.CaptureRequest(rows=torch.tensor([s - 1], device=self.device))
            self.layers[li].self_attn._cra_capture = req
            requests[li] = req
        hid_last, hid_vis = {}, {}
        vis_mask = vis_mask.clone()
        vis_mask0, vis_orig0 = vis_mask.clone(), vis_orig.clone()
        if fastv is not None and any(li >= fastv.K for li in capture_layers):
            raise ValueError("attention capture layers must be below the FastV layer K")
        try:
            for li, layer in enumerate(self.layers):
                if fastv is not None and li == fastv.K:
                    if fastv.kept_orig is None:
                        a = requests[fastv.K - 1].result[0]  # [S]
                        a_vis = a[vis_mask]
                        k = min(fastv.keep_k, a_vis.numel())
                        top = torch.topk(a_vis.float(), k).indices
                        fastv.kept_orig = torch.sort(vis_orig[top]).values
                    keep_vis = torch.isin(vis_orig, fastv.kept_orig)
                    seq_keep = ~vis_mask
                    seq_keep[vis_mask] = keep_vis
                    idx = seq_keep.nonzero().flatten()
                    h = h[:, idx]
                    cos, sin = cos[..., idx, :], sin[..., idx, :]
                    vis_mask = vis_mask[idx]
                    vis_orig = vis_orig[keep_vis]
                    if deepstack is not None:
                        deepstack = [d[keep_vis] for d in deepstack]
                if li in hidden_layers:
                    hid_last[li] = h[0, -1].float()
                    if vis_mask.any():
                        hid_vis[li] = h[0, vis_mask].float().mean(0)
                out = layer(h, attention_mask=None, position_ids=None, past_key_values=cache,
                            use_cache=cache is not None, cache_position=None, position_embeddings=(cos, sin))
                h = out[0] if isinstance(out, tuple) else out
                if deepstack is not None and li < len(deepstack):
                    h = h.clone()
                    h[0, vis_mask] = h[0, vis_mask] + deepstack[li].to(h.dtype)
        finally:
            for li in cap_layers:
                self.layers[li].self_attn._cra_capture = None
        hn = self.text_model.norm(h)
        if self.n_layers in hidden_layers:
            hid_last[self.n_layers] = hn[0, -1].float()
            if vis_mask.any():
                hid_vis[self.n_layers] = hn[0, vis_mask].float().mean(0)
        logits = self.lm_head(hn[:, -1]).float()[0]
        attn = {}
        n_orig = int(n_orig_vis) if n_orig_vis is not None else int(vis_mask0.sum())
        for li in capture_layers:
            r = requests[li].result[0]  # [S] over the sequence entering layer li (no drop yet)
            vec = torch.zeros(n_orig, device=self.device)
            vec[vis_orig0] = r[vis_mask0]
            attn[li] = vec
        order = sorted(hidden_layers)
        hl = torch.stack([hid_last[i] for i in order]) if order else None
        hv = torch.stack([hid_vis[i] for i in order]) if order and all(i in hid_vis for i in order) else None
        return RunOut(logits=logits, hidden_last=hl, hidden_vis=hv, attn=attn,
                      fastv_kept=fastv.kept_orig if fastv is not None else None)

    @torch.inference_mode()
    def _step(self, tok: int, pos_new: torch.Tensor, cache: KVCache,
              hidden_layers: tuple[int, ...] = ()) -> tuple[torch.Tensor, torch.Tensor | None]:
        """One cached decode step for a new (text) token. No visual token is added, so there
        is no DeepStack injection and no FastV drop; every layer attends to its own cache."""
        h = self.embed(torch.tensor([tok], device=self.device))[None].to(self.dtype)  # [1,1,D]
        pos_ids = pos_new.reshape(1, 1) if pos_new.dim() == 0 else pos_new.reshape(-1, 1, 1)
        cos, sin = self.text_model.rotary_emb(h, pos_ids)
        hid = {}
        for li, layer in enumerate(self.layers):
            if li in hidden_layers:
                hid[li] = h[0, -1].float()
            out = layer(h, attention_mask=None, position_ids=None, past_key_values=cache,
                        use_cache=True, cache_position=None, position_embeddings=(cos, sin))
            h = out[0] if isinstance(out, tuple) else out
        hn = self.text_model.norm(h)
        if self.n_layers in hidden_layers:
            hid[self.n_layers] = hn[0, -1].float()
        logits = self.lm_head(hn[:, -1]).float()[0]
        order = sorted(hidden_layers)
        return logits, (torch.stack([hid[i] for i in order]) if order else None)

    # ---------------------------------------------------------------- generate
    @staticmethod
    def _choose(logits: torch.Tensor, sample: dict | None, gen: torch.Generator | None) -> int:
        if sample is None:
            return int(torch.argmax(logits))
        t = float(sample.get("temperature", 1.0))
        top_p = float(sample.get("top_p", 1.0))
        probs = torch.softmax(logits / max(t, 1e-6), -1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            keep = torch.cumsum(sp, -1) - sp < top_p
            keep[0] = True
            probs = torch.zeros_like(probs).scatter(0, si[keep], sp[keep])
            probs = probs / probs.sum()
        return int(torch.multinomial(probs.cpu(), 1, generator=gen).item())

    @torch.inference_mode()
    def _prefill(self, enc: Encoded, op: OpResult, capture_layers, hidden_layers, contiguous_positions, use_cache):
        embeds, pos, vis_mask, vis_orig, deepstack = self.assemble(enc, op, contiguous_positions)
        n_orig = enc.vis_end - enc.vis_start
        fastv = copy.copy(op.fastv) if op.fastv is not None else None
        if fastv is not None:
            fastv.kept_orig = None
        cache = KVCache() if use_cache else None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        out = self._run(embeds, pos, vis_mask, vis_orig, deepstack, fastv, capture_layers,
                        hidden_layers, n_orig_vis=n_orig, cache=cache)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t0) * 1e3
        state = dict(embeds=embeds, pos=pos, vis_mask=vis_mask, vis_orig=vis_orig, deepstack=deepstack,
                     fastv=fastv, n_orig=n_orig, cache=cache)
        return out, prefill_ms, state

    def _decode(self, first: RunOut, st: dict, max_new_tokens: int, hidden_layers, sample, gen,
                want_answer_hidden: bool):
        """Decode from a prefill. Returns (tokens, probs, hidden_ans, n_forwards)."""
        out_logits = first.logits
        tokens, probs, hidden_ans, n_fwd = [], [], None, 0
        pos = st["pos"]
        last_pos = pos[..., -1]
        embeds, vis_mask = st["embeds"], st["vis_mask"]
        for step in range(max_new_tokens):
            probs_t = torch.softmax(out_logits, -1)
            tok = self._choose(out_logits, sample, gen)
            tokens.append(tok)
            probs.append(float(probs_t[tok]))
            if tok in self.eos_ids:
                break
            need_next = (step + 1 < max_new_tokens) or (step == 0 and want_answer_hidden)
            if not need_next:
                break
            last_pos = last_pos + 1
            hl = hidden_layers if step == 0 else ()
            if st["cache"] is not None:
                out_logits, hid = self._step(tok, last_pos, st["cache"], hl)
            else:  # reference path: re-run the whole sequence
                e = self.embed(torch.tensor([tok], device=self.device))
                embeds = torch.cat([embeds, e.to(embeds.dtype)], 0)
                pos = torch.cat([pos, last_pos[..., None]], -1)
                vis_mask = torch.cat([vis_mask, torch.zeros(1, dtype=torch.bool, device=self.device)])
                ro = self._run(embeds, pos, vis_mask, st["vis_orig"], st["deepstack"], st["fastv"], (), hl,
                               n_orig_vis=st["n_orig"])
                out_logits, hid = ro.logits, ro.hidden_last
            n_fwd += 1
            if step == 0:
                hidden_ans = hid
            if step + 1 >= max_new_tokens:
                break
        return tokens, probs, hidden_ans, n_fwd

    @torch.inference_mode()
    def generate(self, enc: Encoded, op: OpResult, max_new_tokens: int,
                 capture_layers: tuple[int, ...] = (), hidden_layers: tuple[int, ...] = (),
                 sample: dict | None = None, seed: int = 0, want_answer_hidden: bool = True,
                 contiguous_positions: bool = False, use_cache: bool = True) -> GenOut:
        first, prefill_ms, st = self._prefill(enc, op, capture_layers, hidden_layers, contiguous_positions, use_cache)
        gen = torch.Generator().manual_seed(int(seed)) if sample is not None else None
        tokens, probs, hidden_ans, n_fwd = self._decode(first, st, max_new_tokens, hidden_layers, sample, gen,
                                                        want_answer_hidden)
        p0 = torch.softmax(first.logits, -1)
        first_entropy = float(-(p0 * torch.log(p0.clamp_min(1e-30))).sum())
        p_yes = float(p0[self.yes_ids].sum()) if self.yes_ids else float("nan")
        p_no = float(p0[self.no_ids].sum()) if self.no_ids else float("nan")
        text = self.tokenizer.decode([t for t in tokens if t not in self.eos_ids], skip_special_tokens=True)
        fastv, n_orig = st["fastv"], st["n_orig"]
        if fastv is not None:
            kept = fastv.kept_orig
            resid = np.ones(n_orig, dtype=np.float32)
            resid[kept.cpu().numpy()] = 0.0
        else:
            kept, resid = op.kept_orig, op.resid
        return GenOut(
            text=text.strip(), token_ids=tokens, token_probs=probs, first_entropy=first_entropy,
            first_top_prob=float(p0.max()), p_yes=p_yes, p_no=p_no,
            hidden_last=first.hidden_last, hidden_ans=hidden_ans, hidden_vis=first.hidden_vis,
            attn=first.attn, kept_orig=kept, resid=resid,
            n_vis_kept=int(kept.numel()) if fastv is not None else int(op.vis.shape[0]),
            seq_len=int(st["embeds"].shape[0]), prefill_ms=prefill_ms, n_forwards=1 + n_fwd,
        )

    @torch.inference_mode()
    def sample_texts(self, enc: Encoded, op: OpResult, max_new_tokens: int, sample: dict,
                     seeds: list[int], use_cache: bool = True) -> list[str]:
        """Several sampled answers from ONE prefill (self-consistency). Each sample uses its own
        generator seed, so the result equals separate `generate(..., sample, seed)` calls."""
        first, _, st = self._prefill(enc, op, (), (), False, use_cache)
        base = st["cache"].lengths() if st["cache"] is not None else None
        texts = []
        for sd in seeds:
            if base is not None:
                st["cache"].truncate(base)
            gen = torch.Generator().manual_seed(int(sd))
            tokens, _, _, _ = self._decode(first, st, max_new_tokens, (), sample, gen, False)
            texts.append(self.tokenizer.decode([t for t in tokens if t not in self.eos_ids],
                                               skip_special_tokens=True).strip())
        return texts

    @torch.inference_mode()
    def stock_last_logits(self, image: Image.Image, prompt: str) -> torch.Tensor:
        """Reference: the unmodified HF forward on the same prompt (identity check)."""
        image = self.prepare_image(image)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        inputs.pop("token_type_ids", None)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        out = self.model(**inputs, use_cache=False)
        return out.logits[0, -1].float()

    def greedy_generation_config(self, max_new_tokens: int):
        """A plain greedy GenerationConfig for the stock reference.

        `model.generate(do_sample=False)` still applies every OTHER logits processor in the
        checkpoint's generation_config.json. Qwen2.5-VL-7B-Instruct ships
        repetition_penalty=1.05, which divides the logit of every token already in the context
        (prompt included) and flips near-tie digits in long numbers: that, not our path, made
        the 15 Dec identity gate fail on 4 PlotQA items. Our decode is plain argmax, so the
        reference must be too. Only the special-token ids are inherited."""
        from transformers import GenerationConfig

        src = self.model.generation_config
        return GenerationConfig(
            max_new_tokens=int(max_new_tokens), do_sample=False, num_beams=1,
            temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, no_repeat_ngram_size=0,
            eos_token_id=src.eos_token_id, pad_token_id=src.pad_token_id, bos_token_id=src.bos_token_id,
        )

    def generation_config_overrides(self) -> dict:
        """Non-greedy settings in the checkpoint's generation_config (reported, never used)."""
        gc = self.model.generation_config
        keys = ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty", "no_repeat_ngram_size",
                "length_penalty", "num_beams")
        return {k: getattr(gc, k, None) for k in keys if getattr(gc, k, None) is not None}

    @torch.inference_mode()
    def stock_generate(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        image = self.prepare_image(image)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        inputs.pop("token_type_ids", None)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        # use_model_defaults=False: otherwise transformers >= 4.50 copies the checkpoint's
        # do_sample / repetition_penalty back over every value left at its library default
        ids = self.model.generate(**inputs, generation_config=self.greedy_generation_config(max_new_tokens),
                                  use_model_defaults=False)
        new = ids[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new, skip_special_tokens=True).strip()
