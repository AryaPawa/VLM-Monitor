"""Hidden-object test: image-set geometry, balance, runner compatibility, analysis and decision rule."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cra.analysis.bootstrap import StratifiedWeightedAUROC
from cra.analysis.metrics import stratified_auroc
from cra.data.tasks import load_manifest, score_answer, write_manifest
from cra.occlusion import analyze, build, sheet
from cra.runner.run_cells import cell_name
from cra.utils.chunkstore import pack_ragged
from cra.utils.config import load_yaml

REPO = Path(__file__).resolve().parents[1]
EXP = load_yaml("configs/occlusion.yaml")
CFG = EXP["occlusion"]
LEVELS = CFG["levels"]


def ellipse(h, w, cy, cx, ry, rx):
    y, x = np.mgrid[:h, :w]
    return ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1


def make_plan(iid: int, h=120, w=160):
    rng = np.random.default_rng(iid)
    ma = ellipse(h, w, 60 + rng.integers(-15, 15), 35, 18, 14)
    mb = ellipse(h, w, 60 + rng.integers(-15, 15), 120, 13, 20)
    rects = build.plan_pair(ma, mb, CFG, rng)
    assert rects is not None
    return {"image_id": iid, "file": f"{iid}.jpg", "size": [w, h], "A": "cat", "B": "dog", "absent": "cup", "_mA": ma, "_mB": mb,
            "rects": {f"{n}{lv}": list(r) for (n, lv), r in rects.items()}}


def test_patches_hide_the_right_share_and_never_touch_the_other_object():
    for iid in range(20):
        p = make_plan(iid)
        sizes = {(r[2] - r[0], r[3] - r[1]) for r in p["rects"].values()}
        assert len(sizes) == 1  # one patch size per image, for both objects and every level
        for name, r in p["rects"].items():
            assert 0 <= r[0] < r[2] <= p["size"][0] and 0 <= r[1] < r[3] <= p["size"][1]
            me, other = (p["_mA"], p["_mB"]) if name[0] == "A" else (p["_mB"], p["_mA"])
            assert build.hidden_fraction(other, r) == 0.0
            f, lv = build.hidden_fraction(me, r), int(name[1:])
            assert f == 1.0 if lv == 100 else abs(f - lv / 100) <= CFG["level_tol"]


def test_rect_sums_match_brute_force():
    m = np.random.default_rng(0).random((17, 23)) > 0.6
    xs, ys = np.arange(0, 23 - 5 + 1), np.arange(0, 17 - 4 + 1)
    s = build.rect_sums(build.integral(m), xs, ys, 5, 4)
    assert all(s[i, j] == m[y:y + 4, x:x + 5].sum() for i, y in enumerate(ys) for j, x in enumerate(xs))


def test_impossible_pairs_are_refused():
    h, w = 100, 100
    a = ellipse(h, w, 50, 45, 20, 20)
    assert build.plan_pair(a, ellipse(h, w, 50, 60, 20, 20), CFG, np.random.default_rng(0)) is None  # overlapping boxes
    big = np.zeros((h, w), bool)
    big[:, :45] = True
    assert build.plan_pair(big, ellipse(h, w, 50, 80, 8, 8), CFG, np.random.default_rng(0)) is None  # patch over 30%


def test_patch_changes_only_its_rectangle():
    img = np.random.default_rng(0).integers(0, 255, (30, 40, 3), dtype=np.uint8)
    out = build.apply_patch(img, (5, 6, 15, 20), CFG["fill_rgb"])
    diff = np.zeros((30, 40), bool)
    diff[6:20, 5:15] = True
    assert (out[~diff] == img[~diff]).all() and (out[diff] == CFG["fill_rgb"]).all()


def test_items_are_balanced_and_scored_like_pope():
    items = [it for i in range(6) for it in build.items_for(make_plan(i), LEVELS)]
    assert len(items) == 6 * 16 and len({it.item_id for it in items}) == len(items)
    build.check_balance(items)
    with pytest.raises(AssertionError):
        build.check_balance([it for it in items if it.item_id != "occ:0:A50:A"])
    absent = [it for it in items if it.meta["state"] == "absent"]
    assert len(absent) == 12 and all(it.answers == ["no"] for it in absent)
    assert score_answer(absent[0], "No.", False).correct and not score_answer(items[0], "No.", False).correct
    assert build.question("apple") == "Is there an apple in the image?" and build.question("cat") == "Is there a cat in the image?"


class FakeCoco:
    """Enough of pycocotools.COCO for select_images."""

    def __init__(self, n=12):
        self.imgs = {i: {"id": i, "file_name": f"{i}.jpg", "height": 120, "width": 160} for i in range(n)}
        self.names = {1: "cat", 2: "dog", 3: "cup", 4: "person", 5: "bowl"}
        self.dataset, self.masks = {"annotations": []}, {}
        for i in range(n):
            for c, m in ((1, ellipse(120, 160, 60, 35, 18, 14)), (2, ellipse(120, 160, 60, 120, 13, 20))):
                self.add(i, c, m)
            self.add(i, 4, ellipse(120, 160, 15, 80, 10, 14))
        self.add(0, 1, ellipse(120, 160, 100, 80, 8, 8))  # image 0: a second cat
        self.add(1, 3, ellipse(120, 160, 105, 80, 2, 2))  # a tiny cup, so that cup and cat co-occur

    def add(self, i, c, m):
        k = len(self.masks)
        self.masks[k] = m
        self.dataset["annotations"].append({"id": k, "image_id": i, "category_id": c, "area": float(m.sum()), "iscrowd": 0})

    def getCatIds(self):
        return sorted(self.names)

    def loadCats(self, ids):
        return [{"id": i, "name": self.names[i]} for i in ids]

    def annToMask(self, a):
        return self.masks[a["id"]].astype(np.uint8)


def test_selection_rules():
    cfg = {**CFG, "n_images": 100, "max_questions_per_category": 7}
    plans, why = build.select_images(FakeCoco(), exclude={3}, cfg=cfg)
    ids = [p["image_id"] for p in plans]
    assert 3 not in ids and 0 not in ids  # excluded (POPE) image; image with two instances of the category
    assert len(ids) == 7 and why["fewer_than_two_objects"] >= 1  # the category cap stops the rest
    assert all({p["A"], p["B"]} == {"cat", "dog"} and p["absent"] == "cup" for p in plans)  # never "person"
    again, _ = build.select_images(FakeCoco(), exclude={3}, cfg=cfg)
    assert [(p["image_id"], p["rects"]) for p in again] == [(p["image_id"], p["rects"]) for p in plans]


def write_set(root: Path, n: int) -> list:
    """A complete image set as `build` writes it, without COCO."""
    out, items = root / "occlusion", []
    rng = np.random.default_rng(0)
    for i in range(n):
        p = make_plan(i)
        raw = out / "raw" / p["file"]
        raw.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(raw, format="PNG")
        build.render(p, out / "raw", out, CFG["fill_rgb"])
        items += build.items_for(p, LEVELS)
    write_manifest(out / "manifests" / "pope_adv.jsonl", items)
    return items


def run(*args, ok=True):
    r = subprocess.run([sys.executable, "-m", *args], cwd=REPO, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout[-3000:] + r.stderr[-3000:]
    return r


@pytest.mark.parametrize("family", ["llava", "qwen2_5_vl", "qwen3_vl"])
def test_unchanged_runner_runs_the_set(tmp_path, family):
    items = write_set(tmp_path, 2)
    common = ["--exp", "configs/occlusion.yaml", "--model", family, "--data-dir", str(tmp_path / "occlusion"),
              "--results-dir", str(tmp_path / "res")]
    for s in ("0", "1"):
        run("cra.runner.run_cells", *common, "--tiny", family, "--device", "cpu", "--shard", s, "--num-shards", "2")
    run("cra.runner.merge", *common, "--num-shards", "2")
    by_id = {it.item_id: it for it in items}
    for c in EXP["cells"]:
        r = analyze.Rows(tmp_path / "res" / family / cell_name(c))
        assert len(r.recs) == len(items) and r.n_errors == 0
        assert [x["meta"]["state"] for x in r.recs] == [by_id[x["item_id"]].meta["state"] for x in r.recs]
        assert r.contrast.sum() == 24 and r.y.sum() == 12 and np.isfinite(r.O).all()
        assert all((x["obj_area_tokens"] > 0) == (x["meta"]["state"] != "absent") for x in r.recs)


# ------------------------------------------------------------------ analysis on synthetic results
def fake_model(res: Path, model: str, effect: str, n_img: int = 150, d: int = 48, seed: int = 0):
    """Merged cells with a known truth. effect: "hidden" = the hidden state carries the evidence label;
    "output" = only the output carries it, and the hidden state just copies the output; "none"."""
    rng = np.random.default_rng(seed)
    plan = {"image_id": 0, "A": "cat", "B": "dog", "absent": "cup"}
    items = [it for i in range(n_img) for it in build.items_for({**plan, "image_id": i}, LEVELS)]
    items.sort(key=lambda it: it.item_id)
    w = rng.normal(size=d)
    w /= np.linalg.norm(w)
    for c in EXP["cells"]:
        recs, H = [], []
        for it in items:
            hid, lv = it.meta["state"] == "hidden", it.meta["level"] / 100
            lean = (-3 if it.meta["state"] == "absent" else 2.0) - (3 * lv * hid) * (effect != "none") + rng.normal() * 1.5
            py = 1 / (1 + np.exp(-lean))
            h = rng.normal(size=(4, d))
            h[2] += w * (0.8 * lean + (3 * hid * lv if effect == "hidden" else 0))
            H.append(h)
            ans = "yes" if lean > 0 else "no"
            top = max(py, 1 - py)
            recs.append({"item_id": it.item_id, "task": "pope_adv", "cluster_id": it.cluster_id, "pred_norm": ans, "error": None,
                         "correct": ans == it.answers[0], "failure": int(ans != it.answers[0]), "p_yes": py * 0.99, "p_no": (1 - py) * 0.99,
                         "first_tok_prob": top, "min_tok_prob": top, "mean_tok_logprob": float(np.log(top)),
                         "first_entropy": float(-(top * np.log(top) + (1 - top) * np.log(1 - top + 1e-12))),
                         "obj_kept_frac": float(rng.random()) if it.meta["state"] != "absent" else float("nan"),
                         "meta": {k: it.meta[k] for k in ("object", "polarity", "state", "config")}})
        m = res / model / cell_name(c) / "merged"
        m.mkdir(parents=True)
        (m / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        flat, off = pack_ragged([np.zeros(0)] * len(recs), np.float16)
        np.savez(m / "arrays.npz", item_ids=np.array([r["item_id"] for r in recs]), ok=np.ones(len(recs), bool),
                 hid_last=np.stack(H).astype(np.float32), rg_attn=flat, rg_attn__off=off)


@pytest.fixture(scope="module")
def committed(tmp_path_factory):
    p = tmp_path_factory.mktemp("prereg") / "p.md"
    p.write_text("# x\nStatus: COMMITTED (test)\n", encoding="utf-8")
    csv = p.with_name("check.csv")
    csv.write_text("item_id,still_visible\n" + "".join(f"occ:{i}:A100:A,{'yes' if i < 5 else 'no'}\n" for i in range(100)),
                   encoding="utf-8")
    return ["--prereg-md", str(p), "--human-check", str(csv)]


@pytest.mark.parametrize("effect,expect", [("hidden", ("SUPPORTED",)), ("output", ("NOT SUPPORTED",)),
                                           ("none", ("NOT SUPPORTED", "INCONCLUSIVE"))])  # 150 images: wide intervals
def test_analysis_recovers_the_truth(tmp_path, committed, effect, expect):
    base = ["--results-dir", str(tmp_path), *committed]
    for i, m in enumerate(("mA", "mB", "mC")):
        fake_model(tmp_path, m, effect, seed=i)
        run("cra.occlusion.analyze", "--model", m, "--n-boot", "300", *base)
    run("cra.occlusion.analyze", "--decide", *base)
    d = json.loads((tmp_path / "analysis" / "occlusion_decision.json").read_text(encoding="utf-8"))
    assert set(d["endpoints"]) == {"O1_full", "O2_11pct"}
    assert all(r["status"].split(" (")[0] in expect for r in d["endpoints"].values()), d
    r = json.loads((tmp_path / "analysis" / "occlusion_mA.json").read_text(encoding="utf-8"))
    n, n_checked = (r[k]["O1_full"]["n_images"] for k in ("endpoints", "endpoints_human_checked"))
    assert 0 < n - n_checked <= 5 and d["human_check"]["n_flagged"] == 5  # flagged images leave the sensitivity analysis
    full = r["cells"]["pope_adv__identity__b1000"]
    if effect == "hidden":
        assert r["choices"]["layer"] == 2  # where the signal was planted
        s = full["score_shift"]["M2f_fusion"]
        assert s["hidden|100"] > s["hidden|50"] > 0.2 and abs(s["intact|100"]) < 0.25
    if effect == "output":  # without the same-answer condition, the output alone separates the two well
        assert full["same_level_only_auroc"]["M1f_output"] > 0.75


def test_nothing_is_scored_before_prereg_and_human_check(tmp_path, committed):
    draft, csv = tmp_path / "p.md", tmp_path / "c.csv"
    draft.write_text("Status: DRAFT\n", encoding="utf-8")
    assert "ready to score" in run("cra.occlusion.analyze", "--check-only", *committed).stdout
    r = run("cra.occlusion.analyze", "--check-only", "--prereg-md", str(draft), *committed[2:], ok=False)
    assert "not committed" in r.stderr
    head = "item_id,still_visible\n"
    for text, why in ((None, "0 of 100"), (head + "".join(f"occ:{i}:A100:A,no\n" for i in range(60)) + "occ:99:A100:A,\n", "60 of 100"),
                      (head + "".join(f"occ:{i}:A100:A,{'unsure' if i < 11 else 'no'}\n" for i in range(100)), "has to be rebuilt")):
        if text:
            csv.write_text(text, encoding="utf-8")
        r = run("cra.occlusion.analyze", "--check-only", *committed[:2], "--human-check", str(csv), ok=False)
        assert why in r.stderr


def test_vectorised_bootstrap_equals_reference():
    rng = np.random.default_rng(3)
    n = 400
    y, st = rng.integers(0, 2, n), rng.choice(["a", "b", "c"], n)
    s, cl = np.round(rng.normal(size=n) + 0.5 * y, 1), np.array([f"c{i}" for i in rng.integers(0, 60, n)])  # with ties
    cb = analyze.ClusterBoot(cl, 25, seed=1)
    got = analyze.boot_auroc(y, s, st, cl, cb)
    ref = StratifiedWeightedAUROC(y, s, st)
    assert np.allclose(got, [ref(w[cb.index(cl)]) for w in cb.counts])
    ones = analyze.ClusterBoot(cl, 1, seed=1)
    ones.counts[:] = 1
    assert np.isclose(analyze.boot_auroc(y, s, st, cl, ones)[0], stratified_auroc(y, s, st))


def test_human_check_page(tmp_path):
    items = write_set(tmp_path, 4)
    page_items = sheet.sample(items, 3, seed=1)
    assert len({it.cluster_id for it in page_items}) == 3 and all(it.item_id.split(":")[2][1:] == "100" for it in page_items)
    page = sheet.make_page(tmp_path / "occlusion", page_items)
    assert page.count('class="row"') == 3 and "__ROWS__" not in page


def test_only_the_preregistered_item_list_is_accepted(tmp_path):
    items = [it for it in build.items_for(make_plan(1), LEVELS)]
    f = tmp_path / "m.jsonl"
    write_manifest(f, items)
    good = hashlib.sha256(f.read_bytes()).hexdigest()
    build.check_frozen(f, good)
    write_manifest(f, items[1:])
    with pytest.raises(SystemExit, match="not the pre-registered"):
        build.check_frozen(f, good)
