"""Exp 1: the 15-configuration design, TextVQA scoring, and reuse of G0 cells."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image as PILImage

from cra.data.tasks import Item, load_manifest, score_answer, vqa_accuracy
from cra.models.operators import OPERATORS, POOL_FACTORS
from cra.runner.reuse_cells import cell_settings, copy_cell, derived_fields, reusable_cells
from cra.runner.run_cells import cell_name
from cra.utils.config import load_yaml
from tests.synthetic_data import make_data_dir

REPO = Path(__file__).resolve().parents[1]
MODELS = ("llava15_7b", "qwen25vl_7b", "qwen3vl_8b")


def run(*args):
    r = subprocess.run([sys.executable, "-m", *args], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def test_textvqa_vqa_accuracy():
    gold = ["stop"] * 7 + ["halt"] * 2 + ["exit"]
    assert vqa_accuracy("stop", gold) == 1.0
    # 2 humans said "halt": each leave-one-out subset has 2 (or 1) matches -> mean of min(1, m/3)
    assert abs(vqa_accuracy("halt", gold) - (8 * (2 / 3) + 2 * (1 / 3)) / 10) < 1e-9
    assert vqa_accuracy("exit", gold) < 0.5 and vqa_accuracy("go", gold) == 0.0
    it = Item("textvqa:1", "textvqa", "x.png", "q", gold, True, "c")
    s = score_answer(it, "Halt.", False)
    assert s.correct and s.failure == 0 and abs(s.soft_acc - 0.6) < 1e-9
    s = score_answer(it, "exit", False)
    assert not s.correct and s.failure_type == "wrong" and s.soft_acc < 0.5


def test_exp1_has_15_configurations_per_model_and_task():
    exp = load_yaml(REPO / "configs/exp1.yaml")
    names = [cell_name(c) for c in exp["cells"]]
    assert len(names) == len(set(names))
    tasks = {c["task"] for c in exp["cells"]}
    assert tasks == {"pope_adv", "gqa", "textvqa", "answerability"}
    for c in exp["cells"]:
        assert c["operator"] in OPERATORS
        if c["operator"] == "pool":
            assert c["budget"] in POOL_FACTORS
    for m in MODELS:
        for t in tasks:
            cfgs = [(c["operator"], c["budget"]) for c in exp["cells"]
                    if c["task"] == t and (not c.get("models") or m in c["models"])]
            ops = Counter(op for op, _ in cfgs)
            assert ops["identity"] == 1
            for op in ("random", "pool", "divprune", "fastv"):
                assert sorted(b for o, b in cfgs if o == op) == [0.111, 0.25, 0.5], (m, t, op)
            # resolution changes the token count only on the Qwen models (LLaVA always resizes to 336 px)
            assert ops["resolution"] == (0 if m == "llava15_7b" else 2)
            assert len(cfgs) == (13 if m == "llava15_7b" else 15)


def test_every_g0_cell_is_reusable_in_exp1():
    g0, e1 = load_yaml(REPO / "configs/g0.yaml"), load_yaml(REPO / "configs/exp1.yaml")
    for m in MODELS:
        pairs = reusable_cells(g0, e1, m)
        assert len(pairs) == len(g0["cells"]) == 12
        assert {cell_name(s) for s, _ in pairs} == {cell_name(c) for c in g0["cells"]}
    # any setting that changes a cell's output blocks reuse
    e2 = json.loads(json.dumps(e1))
    e2["generation"]["max_new_tokens"]["gqa"] = 16
    e2["capture"]["hidden_layers_frac"] = [0.5, 1.0]
    assert reusable_cells(g0, e2, "qwen3vl_8b") == []
    e3 = json.loads(json.dumps(e1))
    e3["abstain_option"]["pope_adv"] = True
    assert {s["task"] for s, _ in reusable_cells(g0, e3, "qwen3vl_8b")} == {"gqa", "answerability"}
    assert cell_settings(g0, g0["cells"][0])["key"] == ("pope_adv", "identity", 1000)


def test_derived_fields_match_the_runner():
    r = {"item_id": "a", "failure": 1, "failure_type": "abst", "obj_kept_frac": 0.25, "obj_area_tokens": 8.0}
    d = derived_fields(r)
    assert d["silent_failure"] == 0 and d["soft_acc"] is None and d["obj_tokens_left"] == 2.0
    assert np.isnan(d["op_ms"])
    d = derived_fields({"item_id": "b", "failure": 1, "failure_type": "wrong", "obj_kept_frac": float("nan"),
                        "obj_area_tokens": float("nan")})
    assert d["silent_failure"] == 1 and np.isnan(d["obj_tokens_left"])
    assert derived_fields({"item_id": "c", "error": "boom"}) == {"item_id": "c", "error": "boom"}


def test_reuse_copies_g0_cells_and_gpu_runs_only_the_rest(tmp_path):
    data = make_data_dir(tmp_path / "data", n_per_task=6)
    src_exp = load_yaml(REPO / "tests/e2e_exp.yaml")
    src_exp["cells"] = [c for c in src_exp["cells"] if c["task"] in ("pope_adv", "gqa") and c["operator"] in
                        ("identity", "random")]
    dst_exp = json.loads(json.dumps(src_exp))
    dst_exp["name"] = "e2e_dst"
    dst_exp["cells"] += [{"task": "pope_adv", "operator": "pool", "budget": 0.5}]
    sp, dp = tmp_path / "src.yaml", tmp_path / "dst.yaml"
    sp.write_text(yaml.safe_dump(src_exp), encoding="utf-8")
    dp.write_text(yaml.safe_dump(dst_exp), encoding="utf-8")
    sres, dres = tmp_path / "res_src", tmp_path / "res_dst"
    common = ["--model", "tiny_llava", "--tiny", "llava", "--device", "cpu", "--data-dir", str(data)]
    run("cra.runner.run_cells", "--exp", str(sp), *common, "--results-dir", str(sres))
    run("cra.runner.reuse_cells", "--src", str(sp), "--dst", str(dp), "--model", "tiny_llava",
        "--src-results-dir", str(sres), "--dst-results-dir", str(dres))
    run("cra.runner.reuse_cells", "--src", str(sp), "--dst", str(dp), "--model", "tiny_llava",
        "--src-results-dir", str(sres), "--dst-results-dir", str(dres))  # idempotent
    r = run("cra.runner.run_cells", "--exp", str(dp), *common, "--results-dir", str(dres))
    started = [json.loads(l) for l in r.stdout.splitlines() + r.stderr.splitlines()
               if l.startswith("{") and '"cell_start"' in l]
    todo = {e["cell"]: e["todo_mine"] for e in started}
    assert todo.pop("pope_adv__pool__b0500") == 6 and set(todo.values()) == {0}, todo
    for args in (("--exp", str(sp), "--results-dir", str(sres)), ("--exp", str(dp), "--results-dir", str(dres))):
        run("cra.runner.merge", *args, "--model", "tiny_llava", "--data-dir", str(data))
    for c in src_exp["cells"]:
        a = [json.loads(l) for l in open(sres / "tiny_llava" / cell_name(c) / "merged" / "records.jsonl", encoding="utf-8")]
        b = [json.loads(l) for l in open(dres / "tiny_llava" / cell_name(c) / "merged" / "records.jsonl", encoding="utf-8")]
        assert [x["pred"] for x in a] == [x["pred"] for x in b]
        za = np.load(sres / "tiny_llava" / cell_name(c) / "merged" / "arrays.npz")
        zb = np.load(dres / "tiny_llava" / cell_name(c) / "merged" / "arrays.npz")
        assert np.array_equal(za["hid_last"], zb["hid_last"])
    # a destination cell that a GPU job already wrote is never mixed with copied chunks
    res = copy_cell(sres / "tiny_llava" / "pope_adv__identity__b1000", dres / "tiny_llava" / "pope_adv__pool__b0500")
    assert res["status"] == "skipped_destination_has_other_chunks"


def test_frontier_rates_use_the_full_budget_cell_item_by_item(tmp_path):
    from cra.analysis.exp1_frontier import build

    exp = {"cells": [{"task": "pope_adv", "operator": "identity", "budget": 1.0},
                     {"task": "pope_adv", "operator": "resolution", "budget": 0.25}]}

    def rec(i, correct, gold, n_full, n_kept, left=float("nan")):
        return {"item_id": f"p:{i}", "task": "pope_adv", "correct": correct, "gold": [gold], "abstained": False,
                "failure": int(not correct), "failure_type": "none" if correct else "wrong",
                "silent_failure": int(not correct), "n_vis_full": n_full, "n_vis_kept": n_kept,
                "obj_tokens_left": left, "prefill_ms": 10.0, "encode_ms": 5.0, "op_ms": 0.1}

    full = [rec(0, True, "yes", 400, 400), rec(1, True, "no", 400, 400), rec(2, False, "yes", 200, 200),
            rec(3, True, "yes", 400, 400)]
    # resolution: the record's own n_vis_full is the reduced image's count, so it must not be the denominator
    low = [rec(0, False, "yes", 100, 100, 0.0), rec(1, True, "no", 100, 100), rec(2, True, "yes", 50, 50, 2.0),
           rec(3, True, "yes", 100, 100, 3.0)]
    for c, recs in zip(exp["cells"], (full, low)):
        d = tmp_path / "m" / cell_name(c) / "merged"
        d.mkdir(parents=True)
        (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    rows = {r["operator"]: r for r in build(exp, tmp_path, ["m"])}
    r = rows["resolution"]
    assert abs(r["token_frac"] - 0.25) < 1e-9 and r["acc"] == 75.0
    assert abs(r["new_fail"] - 100 / 3) < 1e-9 and r["fixed"] == 100.0
    assert abs(r["yes_acc"] - 200 / 3) < 1e-9 and r["no_acc"] == 100.0 and r["miss_0_tokens"] == 100.0
    assert rows["identity"]["token_frac"] == 1.0 and rows["identity"]["new_fail"] == 0.0


def test_frontier_derives_fields_missing_from_g0_records(tmp_path):
    from cra.analysis.exp1_frontier import cell_row, read_records

    p = tmp_path / "records.jsonl"
    recs = [{"item_id": "a", "task": "gqa", "correct": False, "failure": 1, "failure_type": "wrong"},
            {"item_id": "b", "task": "gqa", "correct": False, "failure": 1, "failure_type": "abst", "abstained": True}]
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    assert cell_row(read_records(p), None)["silent_failure"] == 50.0  # not 0 because the field is absent


def test_encode_cache_encodes_each_image_once_per_task_and_changes_nothing(tmp_path, monkeypatch):
    import torch

    from cra.runner.run_cells import Worker
    from tests.tiny_models import tiny_adapter

    data = make_data_dir(tmp_path / "data", n_per_task=4)
    exp = load_yaml(REPO / "tests/e2e_exp.yaml")
    items = {t: load_manifest(data / "manifests" / f"{t}.jsonl") for t in ("pope_adv", "gqa")}
    ops = [("identity", 1.0), ("random", 0.25), ("pool", 0.5), ("divprune", 0.25), ("fastv", 0.25), ("resolution", 0.25)]
    ad = tiny_adapter("qwen3_vl")
    calls = []
    encode = ad.encode
    monkeypatch.setattr(ad, "encode", lambda *a: calls.append(1) or encode(*a))
    out, n_calls = {}, {}
    for gb in ("16", "0"):
        monkeypatch.setenv("CRA_ENCODE_CACHE_GB", gb)
        w = Worker(exp, "m", ad, data, tmp_path / gb, 0, 1)
        calls.clear()
        with torch.no_grad():
            out[gb] = [w.process(it, {"task": t, "operator": o, "budget": b}, False)
                       for t in items for o, b in ops for it in items[t]]
        n_calls[gb] = len(calls)
    assert n_calls == {"16": 2 * 4 * 2, "0": 2 * 4 * 6}  # once per task for five operators, plus resolution
    for (ra, aa), (rb, ab) in zip(out["16"], out["0"], strict=True):
        assert all(json.dumps(ra[k]) == json.dumps(rb[k]) for k in ra if not k.endswith("_ms"))
        assert all(np.array_equal(np.asarray(aa[k]), np.asarray(ab[k])) for k in aa)


def test_merge_stops_the_chain_when_a_smoke_cell_is_broken(tmp_path):
    data = make_data_dir(tmp_path / "data", n_per_task=8)
    for line in (data / "manifests" / "textvqa.jsonl").read_text(encoding="utf-8").splitlines():
        (data / json.loads(line)["image_path"]).unlink(missing_ok=True)
    exp = load_yaml(REPO / "tests/e2e_exp.yaml")
    exp["cells"] = [c for c in exp["cells"] if c["task"] == "textvqa" and c["operator"] == "identity"]
    ep = tmp_path / "e.yaml"
    ep.write_text(yaml.safe_dump(exp), encoding="utf-8")
    args = ["--exp", str(ep), "--model", "tiny_llava", "--data-dir", str(data), "--results-dir", str(tmp_path / "res")]
    run("cra.runner.run_cells", *args, "--tiny", "llava", "--device", "cpu")  # under 50 items: the shard itself exits 0
    r = subprocess.run([sys.executable, "-m", "cra.runner.merge", *args], cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "cells with item errors" in r.stderr


def _local_textvqa(root: Path, n: int = 6) -> Path:
    """A dataset folder like the real one: the card declares three splits, each with its own parquet file."""
    from datasets import Dataset, Features, Image, Sequence, Value

    feats = Features({"question_id": Value("int64"), "image_id": Value("string"), "question": Value("string"),
                      "answers": Sequence(Value("string")), "image": Image()})
    sizes = {"train": 3, "validation": n, "test": 2}
    for split, k in sizes.items():
        rows = {"question_id": list(range(k)), "image_id": [f"{split}{i // 2}" for i in range(k)],
                "question": [f"what is {i}?" for i in range(k)], "answers": [["stop"] * 10] * k,
                "image": [PILImage.new("RGB", (32, 24), (i, 0, 0)) for i in range(k)]}
        (root / "data").mkdir(parents=True, exist_ok=True)
        Dataset.from_dict(rows, features=feats).to_parquet(root / "data" / f"{split}-00000-of-00001.parquet")
    card = {"dataset_info": {"splits": [{"name": s, "num_bytes": 1, "num_examples": k} for s, k in sizes.items()]},
            "configs": [{"config_name": "default",
                         "data_files": [{"split": s, "path": f"data/{s}-*"} for s in sizes]}]}
    (root / "README.md").write_text("---\n" + yaml.safe_dump(card) + "---\n", encoding="utf-8")
    return root


def test_textvqa_download_when_the_card_declares_more_splits_than_are_loaded(tmp_path, monkeypatch):
    """Quartz, 22 Dec: ExpectedMoreSplitsError {'train', 'test'}, because only the validation files are fetched."""
    from cra.data import download

    monkeypatch.setattr(download, "TEXTVQA_HF", str(_local_textvqa(tmp_path / "repo")))
    monkeypatch.setattr(download, "TEXTVQA_VAL_ROWS", 6)
    monkeypatch.setattr(download, "TEXTVQA_N", 4)
    info = download.prepare_textvqa(tmp_path / "data")
    items = load_manifest(tmp_path / "data" / "manifests" / "textvqa.jsonl")
    assert info["n_validation"] == 6 and len(items) == 4
    assert all((tmp_path / "data" / it.image_path).exists() and "validation" in it.image_path for it in items)
    # the library's row-count check is off, so ours must catch a short download
    monkeypatch.setattr(download, "TEXTVQA_VAL_ROWS", 7)
    with pytest.raises(ValueError, match="has 6 rows, expected 7"):
        download.prepare_textvqa(tmp_path / "data2")
    assert not (tmp_path / "data2" / "manifests" / "textvqa.jsonl").exists()


def test_merge_survives_a_bad_item_that_is_alone_in_its_chunk(tmp_path):
    """A chunk with only errored items has no hidden size to copy; it must not break the cell's merge."""
    import torch

    from cra.runner.merge import merge_cell
    from cra.runner.run_cells import Worker
    from cra.utils.chunkstore import ChunkStore

    w = Worker.__new__(Worker)
    w.hidden_layers = (1, 2)
    good = {**{k: torch.ones(2, 8) for k in ("hid_last", "hid_ans", "hid_vis")},
            **{k: np.ones(3) for k in ("attn", "resid", "cov", "kept")}}
    store = ChunkStore(tmp_path / "cell")
    bad = [{"item_id": "a", "error": "boom"}]  # sorts first: the shape must come from a good row, not from row 0
    store.write_chunk(bad, w._stack([None], bad), 0)
    ok = [{"item_id": i, "correct": True, "failure": 0, "error": None} for i in ("b", "c")]
    store.write_chunk(ok, w._stack([good, good], ok), 1)
    s = merge_cell(tmp_path / "cell", ["a", "b", "c"])
    assert (s["n_rows"], s["n_errors"], s["n_missing"]) == (3, 1, 0)
    z = np.load(tmp_path / "cell" / "merged" / "arrays.npz")
    assert z["hid_last"].shape == (3, 2, 8) and z["ok"].tolist() == [False, True, True]
    assert not z["hid_last"][0].any() and z["hid_last"][1:].all()
