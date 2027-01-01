"""Exp 2 inputs: the Exp 1 cache of one model as arrays that are aligned item by item over all configurations.

A cell that ran without an error can still be wrong (a smoke merge, a cell of another operator, copied files), so
every cell is checked for what it SHOULD contain before anything is computed. `check_model` runs the same checks
without scoring anything, before the pre-registration is committed.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from cra.analysis.crossfit import dev_mask
from cra.analysis.g0_corrected import features
from cra.runner.run_cells import cell_name


SIGNALS = ("first_tok_prob", "min_tok_prob", "mean_tok_logprob", "first_entropy", "p_yes", "p_no")


class BadCell(ValueError):
    pass


def configurations(exp: dict, model: str) -> list[tuple[str, float]]:
    """(operator, budget) of this model, full budget first. Every configuration must exist for every task."""
    cells = [c for c in exp["cells"] if model in c.get("models", [model])]
    tasks, cfgs = {c["task"] for c in cells}, {}
    for c in cells:
        cfgs.setdefault((c["operator"], float(c["budget"])), set()).add(c["task"])
    for k, t in cfgs.items():
        if t != tasks:
            raise BadCell(f"configuration {k} has no cell for {sorted(tasks - t)}")
    full = ("identity", 1.0)
    return [full] + sorted((k for k in cfgs if k != full), key=lambda k: (-k[1], k[0]))


def tasks_of(exp: dict) -> list[str]:
    return sorted({c["task"] for c in exp["cells"]})


def config_name(cfg: tuple[str, float]) -> str:
    return f"{cfg[0]}_{round(cfg[1] * 100)}"


def merged_dir(mdir: Path, task: str, cfg: tuple[str, float]) -> Path:
    return mdir / cell_name({"task": task, "operator": cfg[0], "budget": cfg[1]}) / "merged"


def read_cell(mdir: Path, task: str, cfg: tuple[str, float], pre: dict, full: dict[str, dict] | None) -> dict[str, dict]:
    """Records by item id; raises BadCell unless they are what this cell must contain.  full = the full-budget cell."""
    p, where = merged_dir(mdir, task, cfg) / "records.jsonl", f"{mdir.name}/{task}/{config_name(cfg)}"
    if not p.exists():
        raise BadCell(f"{where}: missing {p}")
    with open(p, encoding="utf-8") as f:
        recs = {r["item_id"]: r for r in map(json.loads, filter(str.strip, f))}
    n = (pre.get("n_items") or {}).get(task)
    if n is not None and len(recs) != n:
        raise BadCell(f"{where}: {len(recs)} rows, expected {n} (a smoke merge?)")
    wrong = [r["item_id"] for r in recs.values()
             if (r["model"], r["task"], r["operator"]) != (mdir.name, task, cfg[0]) or abs(float(r["budget"]) - cfg[1]) > 1e-9]
    if wrong:
        raise BadCell(f"{where}: {len(wrong)} rows belong to another model, task or configuration, e.g. {wrong[0]}")
    ok = [r for r in recs.values() if not r.get("error")]
    if len(ok) < (1 - float(pre["max_dropped_fraction"])) * len(recs):
        raise BadCell(f"{where}: {len(recs) - len(ok)} rows with an error")
    if any(int(r["failure"]) != int(not r["correct"]) for r in ok):
        raise BadCell(f"{where}: failure and correct disagree")
    if full is not None:
        if set(recs) != set(full):
            raise BadCell(f"{where}: other items than the full-budget cell")
        pairs = [(r, full[r["item_id"]]) for r in ok if not full[r["item_id"]].get("error")]
        if any(r["question"] != q["question"] or r["cluster_id"] != q["cluster_id"] or r["gold"] != q["gold"] for r, q in pairs):
            raise BadCell(f"{where}: question, image or gold answer differs from the full-budget cell")
        ratio = np.mean([r["n_vis_kept"] / q["n_vis_full"] for r, q in pairs]) / cfg[1]
        lo, hi = pre["kept_ratio_bounds"]
        if not lo <= ratio <= hi:
            raise BadCell(f"{where}: the model saw {ratio:.2f} x the nominal number of tokens")
        # all signals together: one saturated confidence (0.99999994, 1.0) is often equal in two honest runs
        same = np.mean([all(r.get(k) == q.get(k) for k in SIGNALS) for r, q in pairs])
        if same > float(pre["max_same_as_full"]):
            raise BadCell(f"{where}: {same:.0%} of the items have the same signals as at full budget (copied or uncompressed cell?)")
    return recs


def failure_group(r: dict) -> str:
    """Failure type within the task (plan v2, Section 8). POPE failures are split by the true answer."""
    if r["task"] == "pope_adv":
        return "pope_adv:" + ("missed_object" if str(r["gold"][0]).lower() == "yes" else "invented_object")
    return f"{r['task']}:{r['failure_type']}"


def success_group(r: dict) -> str:
    if r["task"] == "pope_adv":
        return "pope_adv:" + str(r["gold"][0]).lower()
    return f"{r['task']}:{'abstained' if r.get('abstained') else 'answered'}"


class Cache:
    """Everything Exp 2 reads for one model. Axis 0 = configuration (0 = full budget), axis 1 = item."""

    weight = None  # one factor per column of X, after standardising; None = all 1. Only cra.fair.question sets it.

    def __init__(self, mdir: Path, exp: dict, pre: dict):
        self.mdir, self.pre, self.cfgs, self.tasks = mdir, pre, configurations(exp, mdir.name), tasks_of(exp)
        by_task: dict[str, list[dict]] = {}
        for t in self.tasks:
            full = read_cell(mdir, t, self.cfgs[0], pre, None)
            by_task[t] = [full] + [read_cell(mdir, t, c, pre, full) for c in self.cfgs[1:]]
        self.item_ids, self.n_dropped = [], 0
        for t in self.tasks:
            keep = [i for i in sorted(by_task[t][0]) if not any(cell[i].get("error") for cell in by_task[t])]
            self.n_dropped += len(by_task[t][0]) - len(keep)
            self.item_ids += keep
        n_all = sum(len(by_task[t][0]) for t in self.tasks)
        if self.n_dropped > float(pre["max_dropped_fraction"]) * n_all:
            raise BadCell(f"{mdir.name}: {self.n_dropped} of {n_all} items have an error in some configuration")
        recs = [[by_task[i.split(":", 1)[0]][c][i] for i in self.item_ids] for c in range(len(self.cfgs))]
        self.task = np.array([r["task"] for r in recs[0]])
        self.cluster = np.array([r["cluster_id"] for r in recs[0]])
        self.dev = dev_mask(self.cluster, float(pre["dev_fraction"]), int(pre["seed"]))
        self.y = np.array([[int(r["failure"]) for r in row] for row in recs])
        self.group = np.array([[failure_group(r) if r["failure"] else success_group(r) for r in row] for row in recs])
        self.X = self.encode(recs)
        self.T = np.column_stack([self.task == t for t in self.tasks]).astype(float)

    def encode(self, recs: list[list[dict]]) -> np.ndarray:
        """What the monitors without the hidden state see, [configuration, item, column]; recs[configuration][item].
        One encoding for all configurations: a frozen monitor must find the same columns everywhere."""
        flat = [r for row in recs for r in row]
        X = features(flat, np.array([r["task"] for r in flat]), int(self.pre["min_group_rows"]) * len(recs))["lin"]["output"]
        return X.reshape(len(recs), len(recs[0]), -1)

    def hidden(self, rows: np.ndarray, layer: int | None = None) -> np.ndarray:
        """Final-prompt-token states [configuration, item in rows, (layer,) width] of the selected items."""
        out = []
        for cfg in self.cfgs:
            parts = []
            for t in self.tasks:
                want = [i for i, k in zip(self.item_ids, rows, strict=True) if k and i.startswith(t + ":")]
                p = merged_dir(self.mdir, t, cfg) / "arrays.npz"
                if not p.exists():
                    raise BadCell(f"missing {p}: this monitor needs the hidden states, not only the records")
                with np.load(p, allow_pickle=False) as z:
                    pos = {str(i): j for j, i in enumerate(z["item_ids"])}
                    if not set(want) <= set(pos):
                        raise BadCell(f"{p}: items are missing")
                    idx = np.array([pos[i] for i in want], int)
                    if not z["ok"][idx].all():
                        raise BadCell(f"{p}: an item without an error has no hidden state")
                    H = z["hid_last"]
                    parts.append((H[idx] if layer is None else H[idx, layer]).astype(np.float32))
            out.append(np.concatenate(parts))
        H = np.stack(out)
        if not np.isfinite(H).all():
            raise BadCell(f"{self.mdir.name}: hidden states contain NaN or infinity")
        if (np.abs(H).reshape(len(H), H.shape[1], -1).max(2) == 0).any():
            raise BadCell(f"{self.mdir.name}: an item has an all-zero hidden state")
        for c in range(1, len(H)):
            if (H[c].reshape(H.shape[1], -1) == H[0].reshape(H.shape[1], -1)).all(1).mean() > float(self.pre["max_same_as_full"]):
                raise BadCell(f"{self.mdir.name}: hidden states of {config_name(self.cfgs[c])} equal those of full budget")
        return H


def _hidden_shape(p: Path) -> tuple:
    with zipfile.ZipFile(p) as z, z.open("hid_last.npy") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return read(f)[0]


def check_model(mdir: Path, exp: dict, pre: dict) -> dict:
    """All problems of one model at once, without scoring anything and without loading a hidden state."""
    problems, no_arrays, shapes = [], 0, set()
    cfgs = configurations(exp, mdir.name)
    for t in tasks_of(exp):
        full = None
        for cfg in cfgs:
            try:
                recs = read_cell(mdir, t, cfg, pre, full)
                full = recs if cfg == cfgs[0] else full
            except (BadCell, KeyError, json.JSONDecodeError) as e:
                problems.append(f"{t}/{config_name(cfg)}: {e!r}" if not isinstance(e, BadCell) else str(e))
                continue
            p = merged_dir(mdir, t, cfg) / "arrays.npz"
            if not p.exists():
                no_arrays += 1
                continue
            s = _hidden_shape(p)
            shapes.add(s[1:])
            if s[0] != len(recs):
                problems.append(f"{t}/{config_name(cfg)}: {s[0]} hidden states for {len(recs)} records")
    if len(shapes) > 1:
        problems.append(f"hidden states have different shapes: {sorted(shapes)}")
    return {"cells": len(cfgs) * len(tasks_of(exp)), "problems": problems, "cells_without_arrays": no_arrays}
