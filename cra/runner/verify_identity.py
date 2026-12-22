"""Exp 0 gate: our compressed-inference path must reproduce the stock model at 100% budget.

    python -m cra.runner.verify_identity --model qwen3vl_8b --n-per-task 30

Checks, per model, on n items per task (full budget):
  1. last-position logits of our path (identity operator) vs the stock HF forward:
     top-1 agreement and max |logit difference|
  2. greedy answer text of our path vs stock `model.generate`
  3. FastV with keep_k = N (nothing dropped) gives the same logits as the identity path (<= 1e-2)
  4. token counts (visual tokens per image) and prefill time, for the 15 Dec token/latency pilot
PASS if top-1 agreement >= 0.98, answer agreement >= 0.97 and check 3 holds
(bf16 kernels may legitimately differ in the last bits, hence not 100%).
Writes results/exp0_identity/<model>.json and exits non-zero on FAIL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cra.data.tasks import build_prompt, load_manifest, normalize_answer
from cra.models.operators import FastVSpec, apply_operator
from cra.runner.run_cells import build_adapter
from cra.utils.config import load_paths, load_yaml
from cra.utils.logging import log
from cra.utils.seeding import stable_int

TOP1_MIN, ANSWER_MIN = 0.98, 0.97


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--exp", default="configs/g0.yaml")
    ap.add_argument("--n-per-task", type=int, default=30)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tiny", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    exp = load_yaml(args.exp)
    paths = load_paths()
    data_dir = Path(args.data_dir) if args.data_dir else paths["data_dir"]
    ad = build_adapter(args.model, args.device, args.tiny)
    rows = []
    for task in ("pope_adv", "gqa", "answerability"):
        mf = data_dir / "manifests" / f"{task}.jsonl"
        if not mf.exists():
            log("verify_skip_task", task=task, reason="manifest missing")
            continue
        items = sorted(load_manifest(mf), key=lambda it: stable_int("verify", it.item_id))[: args.n_per_task]
        abstain = bool(exp["abstain_option"][task])
        max_new = int(exp["generation"]["max_new_tokens"][task])
        for it in items:
            img = Image.open(data_dir / it.image_path).convert("RGB")
            prompt = build_prompt(it, abstain)
            enc = ad.encode(img, prompt)
            op = apply_operator("identity", enc.vis, enc.deepstack, ad.visual_positions(enc), enc.grid, 1.0, it.item_id)
            ours = ad.generate(enc, op, max_new, want_answer_hidden=False)
            emb, pos, vm, vo, ds = ad.assemble(enc, op)
            ours_logits = ad._run(emb, pos, vm, vo, ds, None).logits
            ref_logits = ad.stock_last_logits(img, prompt)
            ref_text = ad.stock_generate(img, prompt, max_new)
            n = enc.vis_end - enc.vis_start
            fv = ad._run(emb, pos, vm, vo, ds, FastVSpec(K=int(exp.get("fastv_K", 2)), keep_k=n)).logits
            rows.append({
                "item_id": it.item_id, "task": task, "n_vis": int(n), "seq_len": int(emb.shape[0]),
                "top1_equal": bool(int(ours_logits.argmax()) == int(ref_logits.argmax())),
                "max_abs_logit_diff": float((ours_logits - ref_logits).abs().max()),
                "answer_equal": normalize_answer(ours.text) == normalize_answer(ref_text),
                "ours": ours.text, "stock": ref_text,
                "fastv_keepall_max_diff": float((fv - ours_logits).abs().max()),
                "prefill_ms": ours.prefill_ms, "encode_ms": enc.encode_ms,
            })
    if not rows:
        raise SystemExit("no manifests found; run python -m cra.data.download --all first")
    top1 = float(np.mean([r["top1_equal"] for r in rows]))
    ans = float(np.mean([r["answer_equal"] for r in rows]))
    fv_ok = max(r["fastv_keepall_max_diff"] for r in rows) <= 1e-2  # identical up to kernel noise
    by_task = {}
    for t in sorted({r["task"] for r in rows}):
        rt = [r for r in rows if r["task"] == t]
        by_task[t] = {"n": len(rt), "vis_tokens_mean": float(np.mean([r["n_vis"] for r in rt])),
                      "vis_tokens_min": int(min(r["n_vis"] for r in rt)), "vis_tokens_max": int(max(r["n_vis"] for r in rt)),
                      "prefill_ms_median": float(np.median([r["prefill_ms"] for r in rt]))}
    report = {"model": args.model, "n": len(rows), "top1_agreement": top1, "answer_agreement": ans,
              "max_abs_logit_diff_median": float(np.median([r["max_abs_logit_diff"] for r in rows])),
              "fastv_keepall_identical": fv_ok, "by_task": by_task,
              # what the checkpoint's generation_config would add on top of greedy decoding; both
              # our path and the stock reference ignore it (adapters.greedy_generation_config)
              "checkpoint_generation_config_ignored": ad.generation_config_overrides(),
              "pass": bool(top1 >= TOP1_MIN and ans >= ANSWER_MIN and fv_ok), "rows": rows}
    out = Path(args.out) if args.out else paths["results_dir"] / "exp0_identity" / f"{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("identity_check", model=args.model, top1=top1, answers=ans, fastv_keepall_identical=fv_ok,
        passed=report["pass"], report=str(out))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
