"""GPU worker: run every cell of an experiment for one model, one shard of the items.

    python -m cra.runner.run_cells --exp configs/g0.yaml --model qwen25vl_7b --shard 0 --num-shards 3

A cell = (task, operator, budget). For each cell the worker:
  * reads the committed chunks of that cell and skips items already done (resume),
  * takes its share of the remaining items (owner = stable hash of item_id mod num_shards),
  * runs encode -> compress -> generate -> score, plus the M1b extras on the fixed subset
    (K-sample self-consistency and P(True)) for full-budget cells,
  * commits results every `chunk_size` items (crash-safe, see cra.utils.chunkstore).
Re-running the same command after a crash or a SLURM time-out continues where it stopped.
Changing --num-shards between runs is safe.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cra.data.tasks import Item, build_prompt, load_manifest, normalize_answer, parse_yes_no, ptrue_prompt, score_answer
from cra.models.operators import POOL_FACTORS, apply_operator, pool_cells
from cra.models.token_grid import kept_fraction, object_token_coverage
from cra.utils.chunkstore import ChunkStore, pack_ragged
from cra.utils.config import load_models, load_paths, load_yaml
from cra.utils.logging import log
from cra.utils.seeding import seed_everything, stable_int

MAX_ERROR_RATE = 0.02
STALE_TMP_S = 600  # a chunk takes seconds to write; older tmp files belong to a killed writer


def cell_name(cell: dict) -> str:
    b = cell["budget"]
    return f"{cell['task']}__{cell['operator']}__b{int(round(b * 1000)):04d}"


def hidden_layer_ids(n_layers: int, fracs: list[float]) -> tuple[int, ...]:
    return tuple(sorted({max(1, min(n_layers, math.floor(f * n_layers + 0.5))) for f in fracs}))


def attn_layer_ids(n_layers: int, spec: list) -> tuple[int, ...]:
    out = set()
    for s in spec:
        if isinstance(s, int):
            out.add(s)
        elif s == "L/4":
            out.add(n_layers // 4)
        elif s == "L/2":
            out.add(n_layers // 2)
        else:
            raise ValueError(f"bad attention layer spec {s}")
    return tuple(sorted(x for x in out if 0 <= x < n_layers))


def extras_subset(items_by_task: dict[str, list[Item]], n: int, seed: int) -> set[str]:
    """Fixed M1b subset: the n items with the smallest seeded hash (same for all models)."""
    all_ids = [it.item_id for its in items_by_task.values() for it in its]
    ranked = sorted(all_ids, key=lambda i: stable_int(seed, "m1b-subset", i))
    return set(ranked[:n])


def _sync(device) -> None:
    if getattr(device, "type", str(device)).startswith("cuda"):
        torch.cuda.synchronize(device)


def resize_for_resolution(img: Image.Image, scale: float) -> Image.Image:
    s = math.sqrt(scale)
    w, h = img.size
    return img.resize((max(28, int(round(w * s))), max(28, int(round(h * s)))), Image.BICUBIC)


def answer_key(item: Item, text: str) -> str:
    return parse_yes_no(text) if item.task == "pope_adv" else normalize_answer(text)


class EncodeCache:
    """Vision-encoder outputs of the current task, reused by every cell of that task.

    Token-level operators act after the vision encoder, so all cells of a task except `resolution`
    start from the same encoded image; encoding it once saves 20-40% of an item's time (G0 timings).
    The tensors are the ones the encoder returned (nothing downstream writes to them), so outputs are
    bit-identical with and without the cache. Items are kept until `max_bytes` is reached and never
    evicted: cells visit items in the same order, so evicting would turn every later lookup into a miss.
    CRA_ENCODE_CACHE_GB sets the limit (default 16; 0 switches the cache off)."""

    def __init__(self, max_bytes: int):
        self.max_bytes, self.bytes, self.task, self.store = max_bytes, 0, None, {}

    def get(self, task: str, item_id: str):
        if task != self.task:
            self.task, self.bytes, self.store = task, 0, {}
        return self.store.get(item_id)

    def put(self, item_id: str, enc) -> None:
        tensors = [enc.input_ids, enc.text_embeds, enc.vis, enc.pos, *(enc.deepstack or [])]
        size = sum(t.numel() * t.element_size() for t in tensors)
        if self.bytes + size <= self.max_bytes:
            self.store[item_id] = enc
            self.bytes += size


class Worker:
    def __init__(self, exp: dict, model_key: str, adapter, data_dir: Path, results_dir: Path, shard: int, num_shards: int):
        self.exp, self.model_key, self.ad = exp, model_key, adapter
        self.data_dir, self.results_dir = data_dir, results_dir
        self.shard, self.num_shards = shard, num_shards
        self.hidden_layers = hidden_layer_ids(adapter.n_layers, exp["capture"]["hidden_layers_frac"])
        self.attn_layers = attn_layer_ids(adapter.n_layers, exp["capture"]["attn_layers"])
        self.fastv_K = int(exp.get("fastv_K", 2))
        self.enc_cache = EncodeCache(int(float(os.environ.get("CRA_ENCODE_CACHE_GB", "16")) * 2**30))
        self.merge = 1
        if adapter.family != "llava":
            self.merge = int(adapter.model.config.vision_config.spatial_merge_size)

    # ------------------------------------------------------------------ one item
    def process(self, item: Item, cell: dict, do_extras: bool):
        ad, exp = self.ad, self.exp
        task, operator, budget = cell["task"], cell["operator"], float(cell["budget"])
        abstain = bool(exp["abstain_option"][task])
        max_new = int(exp["generation"]["max_new_tokens"][task])
        cacheable = operator != "resolution"  # resolution changes the encoder's input
        enc = self.enc_cache.get(task, item.item_id) if cacheable else None
        img = None
        if enc is None or do_extras:
            img = Image.open(self.data_dir / item.image_path).convert("RGB")
        if operator == "resolution":
            img = resize_for_resolution(img, budget)
        if enc is None:
            enc = ad.encode(img, build_prompt(item, abstain))
            if cacheable:
                self.enc_cache.put(item.item_id, enc)
        n_vis = enc.vis_end - enc.vis_start
        # operator time (DivPrune's greedy selection, pooling), outside encode_ms and prefill_ms; FastV
        # prunes inside the forward pass, so its cost is in prefill_ms. Synchronised so the GPU work counts.
        _sync(ad.device)
        t_op = time.perf_counter()
        op = apply_operator(operator, enc.vis, enc.deepstack, ad.visual_positions(enc), enc.grid,
                            budget, item.item_id, K=self.fastv_K)
        _sync(ad.device)
        op_ms = (time.perf_counter() - t_op) * 1e3
        capture = self.attn_layers if (operator == "identity" or budget >= 1.0) and operator != "fastv" else ()
        g = ad.generate(enc, op, max_new, capture_layers=capture, hidden_layers=self.hidden_layers,
                        want_answer_hidden=True)
        sc = score_answer(item, g.text, abstain)

        # object coverage on this model's token grid (POPE "yes" items with a COCO mask)
        cov = np.zeros(0, np.float32)
        obj_kept, obj_tokens = float("nan"), float("nan")
        mp = item.meta.get("mask_path") if item.meta else None
        if mp:
            mask = np.array(Image.open(self.data_dir / mp))
            if operator == "resolution":
                mask = np.array(Image.fromarray(mask).resize(img.size, Image.NEAREST))
            cov = object_token_coverage(ad.processor, ad.family, mask, self.merge, ad.pad_to_square)
            if cov.shape[0] != n_vis:
                raise ValueError(f"coverage grid {cov.shape[0]} != visual tokens {n_vis}")
            cells = None
            if operator == "pool" and budget < 1.0:
                fr, fc = POOL_FACTORS[budget]
                cells = pool_cells(enc.grid[0], enc.grid[1], fr, fc)
            obj_kept = kept_fraction(cov, g.resid, operator if budget < 1.0 else "identity", g.kept_orig.cpu().numpy(), cells)
            obj_tokens = float(cov.sum())

        gen_probs = g.token_probs
        content_probs = [p for t, p in zip(g.token_ids, gen_probs, strict=True) if t not in ad.eos_ids] or gen_probs[:1]
        rec = {
            "item_id": item.item_id, "task": task, "cluster_id": item.cluster_id, "model": self.model_key,
            "operator": operator, "budget": budget, "question": item.question, "gold": item.answers,
            "answerable": item.answerable, "pred": g.text, "pred_norm": sc.pred_norm, "correct": bool(sc.correct),
            "abstained": bool(sc.abstained), "failure": int(sc.failure), "failure_type": sc.failure_type,
            # a failure the model did not announce: abstentions ("unanswerable") are visible in the output,
            # so undetected-failure metrics (pU) count only these (G0 labels showed Qwen3-VL abstaining on
            # 62-75% of answerable items at 11%)
            "silent_failure": int(sc.failure and sc.failure_type != "abst"),
            "soft_acc": sc.soft_acc,
            "first_top_prob": g.first_top_prob, "first_entropy": g.first_entropy,
            "first_tok_prob": gen_probs[0] if gen_probs else float("nan"),
            "min_tok_prob": float(min(content_probs)) if content_probs else float("nan"),
            "mean_tok_logprob": float(np.mean(np.log(np.clip(content_probs, 1e-30, 1)))) if content_probs else float("nan"),
            "seq_logprob": float(np.sum(np.log(np.clip(content_probs, 1e-30, 1)))) if content_probs else float("nan"),
            "p_yes": g.p_yes, "p_no": g.p_no, "n_gen_tokens": len(g.token_ids),
            "n_vis_full": int(n_vis), "n_vis_kept": int(g.n_vis_kept), "seq_len": int(g.seq_len),
            # encode_ms is the time measured when this image was encoded (once per task, see EncodeCache)
            "prefill_ms": g.prefill_ms, "encode_ms": enc.encode_ms, "op_ms": op_ms, "n_forwards": g.n_forwards,
            "obj_kept_frac": obj_kept, "obj_area_tokens": obj_tokens,
            # absolute evidence left: object tokens that survive (G0 labels: the miss rate tracks this
            # count, not the fraction); for `resolution` it is the object's area on the reduced grid
            "obj_tokens_left": obj_kept * obj_tokens if np.isfinite(obj_kept) and np.isfinite(obj_tokens) else float("nan"),
            "has_answer_hidden": g.hidden_ans is not None, "grid": list(enc.grid),
            "meta": {k: v for k, v in (item.meta or {}).items() if k in ("object", "polarity", "state", "config", "answer_type", "mask_status", "relabelled")},
            "error": None,
        }
        if do_extras:
            rec.update(self.extras(item, img, enc, op, g.text, max_new, abstain))
        nL = len(self.hidden_layers)
        d = g.hidden_last.shape[-1]
        zeros = torch.zeros(nL, d)
        arrays = {
            "hid_last": g.hidden_last.cpu(),
            "hid_ans": (g.hidden_ans if g.hidden_ans is not None else zeros).cpu(),
            "hid_vis": (g.hidden_vis if g.hidden_vis is not None else zeros).cpu(),
            "attn": torch.stack([g.attn[li] for li in capture]).cpu().numpy() if capture else np.zeros(0, np.float32),
            "resid": g.resid, "cov": cov, "kept": g.kept_orig.cpu().numpy().astype(np.int32),
        }
        return rec, arrays

    def extras(self, item, img, enc, op, greedy_text, max_new, abstain) -> dict:
        sc_cfg = self.exp["extras"]["self_consistency"]
        key = answer_key(item, greedy_text)
        seeds = [stable_int(self.exp["seed"], "sc", item.item_id, k) for k in range(int(sc_cfg["k"]))]
        texts = self.ad.sample_texts(enc, op, max_new, {"temperature": sc_cfg["temperature"], "top_p": sc_cfg["top_p"]},
                                     seeds)  # one shared prefill for all k samples
        answers = [answer_key(item, t) for t in texts]
        agree = float(np.mean([a == key for a in answers]))
        _, counts = np.unique(np.array(answers + [key]), return_counts=True)
        p = counts / counts.sum()
        out = {"sc_agree": agree, "sc_entropy": float(-(p * np.log(p)).sum()), "sc_answers": answers}
        if self.exp["extras"].get("ptrue", True):
            enc2 = self.ad.encode(img, ptrue_prompt(item, greedy_text))
            op2 = apply_operator("identity", enc2.vis, enc2.deepstack, self.ad.visual_positions(enc2), enc2.grid, 1.0, item.item_id)
            g2 = self.ad.generate(enc2, op2, 1, want_answer_hidden=False)
            s = g2.p_yes + g2.p_no
            out["ptrue"] = float(g2.p_yes / s) if s > 0 else float("nan")
        return out

    # ------------------------------------------------------------------ one cell
    def run_cell(self, cell: dict, items: list[Item], extras_ids: set[str], limit: int | None, max_chunks: int | None) -> dict:
        name = cell_name(cell)
        store = ChunkStore(self.results_dir / self.model_key / name)
        # own files only (other shards are live), and only stale ones (a duplicate job of this shard)
        removed = store.cleanup_tmp(self.shard, min_age_s=STALE_TMP_S)
        done = store.done_ids()
        todo_all = [it for it in items if it.item_id not in done]
        if limit is not None:
            allowed = {it.item_id for it in items[:limit]}
            todo_all = [it for it in todo_all if it.item_id in allowed]
        # ownership by a stable hash (not by position in the to-do list), so shards that start at
        # different times, or reruns with a different --num-shards, never skip or double items
        mine = [it for it in todo_all if stable_int("shard", it.item_id) % self.num_shards == self.shard]
        log("cell_start", model=self.model_key, cell=name, n_items=len(items), done=len(done), todo_total=len(todo_all),
            todo_mine=len(mine), shard=self.shard, num_shards=self.num_shards, removed_tmp=removed)
        do_extras_cell = bool(cell.get("extras", False))
        chunk = int(self.exp.get("chunk_size", 32))
        n_err, n_ok, t0, chunks_written = 0, 0, time.time(), 0
        for c0 in range(0, len(mine), chunk):
            recs, arrs = [], []
            for it in mine[c0 : c0 + chunk]:
                try:
                    rec, a = self.process(it, cell, do_extras_cell and it.item_id in extras_ids)
                    n_ok += 1
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as e:  # a bad item is recorded and skipped, a bad cell aborts
                    n_err += 1
                    log("item_error", item=it.item_id, cell=name, error=repr(e), tb=traceback.format_exc(limit=3))
                    rec = {"item_id": it.item_id, "task": it.task, "cluster_id": it.cluster_id, "model": self.model_key,
                           "operator": cell["operator"], "budget": float(cell["budget"]), "error": repr(e)}
                    a = None
                    if n_ok + n_err >= 50 and n_err / (n_ok + n_err) > MAX_ERROR_RATE:
                        raise RuntimeError(f"error rate {n_err}/{n_ok + n_err} exceeds {MAX_ERROR_RATE:.0%} in {name}") from e
                recs.append(rec)
                arrs.append(a)
            store.write_chunk(recs, self._stack(arrs, recs), self.shard)
            chunks_written += 1
            done_mine = min(c0 + chunk, len(mine))
            rate = done_mine / max(time.time() - t0, 1e-9)
            log("chunk_committed", cell=name, done_mine=done_mine, todo_mine=len(mine), items_per_s=round(rate, 3),
                eta_min=round((len(mine) - done_mine) / max(rate, 1e-9) / 60, 1), errors=n_err)
            if max_chunks is not None and chunks_written >= max_chunks:
                log("max_chunks_reached", cell=name)
                return {"cell": name, "stopped_early": True}
        log("cell_done", cell=name, ok=n_ok, errors=n_err, minutes=round((time.time() - t0) / 60, 2))
        return {"cell": name, "ok": n_ok, "errors": n_err}

    def _stack(self, arrs: list, recs: list[dict]) -> dict[str, np.ndarray]:
        """Stack per-item arrays; failed items get zero rows / empty ragged entries."""
        nL = len(self.hidden_layers)
        ref = next((a for a in arrs if a is not None), None)
        d = ref["hid_last"].shape[-1] if ref is not None else 1
        out = {}
        for k in ("hid_last", "hid_ans", "hid_vis"):
            # float32: mid-layer residual streams can exceed the float16 range (massive activations)
            out[k] = np.stack([(a[k].numpy() if a is not None else np.zeros((nL, d))) for a in arrs]).astype(np.float32)
        for k, dt in (("attn", np.float16), ("resid", np.float16), ("cov", np.float16), ("kept", np.int32)):
            flat, off = pack_ragged([(a[k] if a is not None else np.zeros(0)) for a in arrs], dt)
            out[f"rg_{k}"], out[f"rg_{k}__off"] = flat, off
        out["ok"] = np.array([a is not None for a in arrs], dtype=bool)
        return out


def build_adapter(model_key: str, device: str, tiny: str | None):
    if tiny:
        from tests.tiny_models import tiny_adapter

        return tiny_adapter(tiny)
    from cra.models.adapters import VLMAdapter

    spec = load_models()[model_key]
    lock_path = load_paths()["data_dir"] / "models_lock.json"
    rev = None
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        rev = lock.get(model_key, {}).get("sha")
    return VLMAdapter.load(spec, device, revision=rev)


def load_items(exp: dict, data_dir: Path) -> dict[str, list[Item]]:
    tasks = sorted({c["task"] for c in exp["cells"]})
    out = {}
    for t in tasks:
        items = load_manifest(data_dir / "manifests" / f"{t}.jsonl")
        items.sort(key=lambda it: stable_int(exp["seed"], "order", it.item_id))  # fixed, shard-independent order
        out[t] = items
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cells", nargs="*", default=None, help="restrict to these cell names")
    ap.add_argument("--limit-per-cell", type=int, default=None, help="first N items of each cell (smoke tests)")
    ap.add_argument("--max-chunks", type=int, default=None, help="stop each cell after N chunks (tests)")
    ap.add_argument("--tiny", default=None, help="CPU test: use a tiny random model of this family")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be in [0, --num-shards)")

    exp = load_yaml(args.exp)
    paths = load_paths()
    data_dir = Path(args.data_dir) if args.data_dir else paths["data_dir"]
    results_dir = Path(args.results_dir) if args.results_dir else paths["results_dir"] / exp["name"]
    seed_everything(int(exp["seed"]))
    torch.set_grad_enabled(False)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False  # keep numerics stable across reruns
    items_by_task = load_items(exp, data_dir)
    extras_ids = extras_subset(items_by_task, int(exp["extras"]["n_items"]), int(exp["seed"]))
    t0 = time.time()
    ad = build_adapter(args.model, args.device, args.tiny)
    log("model_loaded", model=args.model, family=ad.family, n_layers=ad.n_layers, seconds=round(time.time() - t0, 1),
        device=args.device, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    w = Worker(exp, args.model, ad, data_dir, results_dir, args.shard, args.num_shards)
    log("capture_layers", hidden=w.hidden_layers, attn=w.attn_layers, fastv_K=w.fastv_K)
    summary = []
    for cell in exp["cells"]:
        if args.cells and cell_name(cell) not in args.cells:
            continue
        if cell.get("models") and args.model not in cell["models"]:
            continue
        summary.append(w.run_cell(cell, items_by_task[cell["task"]], extras_ids, args.limit_per_cell, args.max_chunks))
    log("worker_done", model=args.model, shard=args.shard, summary=summary)


if __name__ == "__main__":
    main()
