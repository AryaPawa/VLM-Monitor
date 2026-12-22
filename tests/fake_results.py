"""Write merged G0 cells with a PLANTED effect, to validate the statistics end to end.

effect=True : the hidden state carries information about failure that output confidence lacks
              (and, at 11%, DEM carries removed-evidence information).
effect=False: the hidden state is only a noisier copy of what confidence already knows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cra.runner.run_cells import cell_name
from cra.utils.chunkstore import pack_ragged

N_VIS, N_LAYERS, DIM = 16, 4, 48


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def write_cell(cdir: Path, recs: list[dict], H: np.ndarray, attn: list, resid: list) -> None:
    m = cdir / "merged"
    m.mkdir(parents=True, exist_ok=True)
    order = np.argsort([r["item_id"] for r in recs])
    recs = [recs[i] for i in order]
    H = H[order]
    attn = [attn[i] for i in order]
    resid = [resid[i] for i in order]
    arrays = {"item_ids": np.array([r["item_id"] for r in recs]), "hid_last": H.astype(np.float16),
              "hid_ans": H.astype(np.float16), "hid_vis": H.astype(np.float16), "ok": np.ones(len(recs), bool)}
    for k, lst, dt in (("attn", attn, np.float16), ("resid", resid, np.float16),
                       ("cov", [np.zeros(0)] * len(recs), np.float16), ("kept", [np.zeros(0)] * len(recs), np.int32)):
        arrays[f"rg_{k}"], arrays[f"rg_{k}__off"] = pack_ragged(lst, dt)
    np.savez(m / "arrays.npz", **arrays)
    with open(m / "records.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def make_fake_model(results_dir: Path, model: str, exp: dict, effect: bool, n_per_task: dict, seed: int) -> None:
    rng = np.random.default_rng(seed)
    base = {}
    for task, n in n_per_task.items():
        z = rng.normal(size=n)  # what confidence can see
        u = rng.normal(size=n)  # what only the hidden state can see (if effect)
        att = rng.dirichlet(np.ones(N_VIS) * 0.5, size=n) * 0.6
        base[task] = (z, u, att)
    for c in exp["cells"]:
        task, op, b = c["task"], c["operator"], float(c["budget"])
        z, u, att = base[task]
        n = z.size
        compressed = b < 1.0
        resid = (rng.random((n, N_VIS)) < 0.85).astype(float) if compressed else np.zeros((n, N_VIS))
        dem = (att * resid).sum(1) / att.sum(1)
        logit = -1.0 + 1.2 * z + (1.2 * u if effect else 0.0) + (2.5 * (dem - dem.mean()) if (compressed and effect) else 0.0)
        y = (rng.random(n) < _sigmoid(logit)).astype(int)
        conf = _sigmoid(-1.0 * z + rng.normal(scale=0.7, size=n))
        H = rng.normal(size=(n, N_LAYERS, DIM))
        H[:, 2, 0] += 1.5 * z + rng.normal(scale=1.0, size=n)
        if effect:
            H[:, 2, 1] += 2.0 * u
        recs = []
        for i in range(n):
            kept = float(rng.random()) if (task == "pope_adv" and i % 2 == 0) else None
            if compressed and kept is not None and effect and y[i] == 1:
                kept = kept * 0.3
            recs.append({
                "item_id": f"{task}:{i}", "task": task, "cluster_id": f"{task}:c{i // 2}", "model": model,
                "operator": op, "budget": b, "question": "q", "gold": ["a"], "answerable": True, "pred": "a",
                "pred_norm": "yes" if i % 3 else "no", "correct": bool(1 - y[i]), "abstained": False,
                "failure": int(y[i]), "failure_type": "wrong" if y[i] else "none",
                "first_top_prob": float(conf[i]), "first_entropy": float(-np.log(conf[i])),
                "first_tok_prob": float(conf[i]), "min_tok_prob": float(conf[i] * 0.9),
                "mean_tok_logprob": float(np.log(conf[i])), "seq_logprob": float(np.log(conf[i])),
                "p_yes": float(conf[i]) if task == "pope_adv" else float("nan"),
                "p_no": float(1 - conf[i]) if task == "pope_adv" else float("nan"),
                "n_gen_tokens": 2, "n_vis_full": N_VIS, "n_vis_kept": N_VIS, "seq_len": 40, "obj_kept_frac": kept,
                "error": None,
                **({"sc_agree": float(_sigmoid(-z[i] + rng.normal())), "ptrue": float(conf[i])}
                   if (c.get("extras") and i % 3 == 0) else {}),
            })
        attn_list = [np.stack([att[i], att[i] * 0.5, att[i] * 0.25]) for i in range(n)] if not compressed else [np.zeros(0)] * n
        write_cell(results_dir / model / cell_name(c), recs, H, attn_list, [resid[i] for i in range(n)])
