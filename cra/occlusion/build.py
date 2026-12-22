"""Build the hidden-object test set (plan v2.1, Exp 3 world occlusion; prereg/occlusion_preregistration.md).

    python -m cra.occlusion.build                 # login node: needs internet (idempotent)

Every image has two target objects, A and B, of different COCO categories. A plain grey rectangle of
ONE fixed size (per image) is placed so that it hides 50, 90 or 100% of A, or of B, and never touches
the other object. Both objects are asked about on every patched image:

                      ask "is there an A?"        ask "is there a B?"
    patch over A      evidence HIDDEN (y = 1)     evidence intact (y = 0)
    patch over B      evidence intact (y = 0)     evidence HIDDEN (y = 1)

The label is therefore the interaction of patch and question. Each patched image and each question
occurs equally often with y = 1 and y = 0, and the patch has the same size everywhere, so neither the
look of the patch nor the question can give the label away. A monitor has to relate the two.

Per image: 3 clean questions (A, B, an absent object), 12 patched questions (3 levels x 2 patches x 2
objects) and the absent object asked once under a full patch: 16 items.

Outputs, under <data_dir>/occlusion/ (its own folder; the G0 / Exp 1 data are only read):
    manifests/pope_adv.jsonl   items in the POPE yes/no format, so the G0 / Exp 1 runner is used unchanged
    images/, masks/            lossless PNGs (the clean image goes through the same path as the patched ones)
    placements.jsonl           one row per image: objects, patch rectangles, measured hidden fractions
    build_report.json          counts and checks
Selection reads COCO annotations only. No model output, G0 number or Exp 1 number is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from cra.data.download import COCO_ANN_URL, COCO_IMG_URLS, POPE_URL, check_image, fetch, read_jsonl
from cra.data.tasks import Item, load_manifest, write_manifest
from cra.utils.config import load_paths, load_yaml
from cra.utils.logging import log
from cra.utils.seeding import item_rng, stable_int

# The public bucket behind images.cocodataset.org, for networks that block plain http
COCO_S3 = "https://s3.amazonaws.com/images.cocodataset.org"
TASK = "pope_adv"  # the runner's yes/no task: same prompt suffix, parsing and scoring as POPE


# ------------------------------------------------------------------------ geometry
def integral(mask: np.ndarray) -> np.ndarray:
    return np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def rect_sums(ii: np.ndarray, xs: np.ndarray, ys: np.ndarray, w: int, h: int) -> np.ndarray:
    """Mask pixels inside every w x h rectangle with top-left corner (xs[j], ys[i]); [len(ys), len(xs)]."""
    y0, x0 = ys[:, None], xs[None, :]
    return ii[y0 + h, x0 + w] - ii[y0, x0 + w] - ii[y0 + h, x0] + ii[y0, x0]


def dilated_box(mask: np.ndarray, frac: float, min_px: int) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1; exclusive ends) with a margin, clipped to the image. COCO polygons
    are approximate: without a margin a rim of the object stays visible under a "100%" patch."""
    r, c = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    x0, x1, y0, y1 = int(c[0]), int(c[-1]) + 1, int(r[0]), int(r[-1]) + 1
    mx, my = max(min_px, math.ceil(frac * (x1 - x0))), max(min_px, math.ceil(frac * (y1 - y0)))
    H, W = mask.shape
    return max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)


def place_patch(target: np.ndarray, t_box, o_box, w: int, h: int, level: int, tol: float, rng) -> tuple | None:
    """A w x h rectangle inside the image that hides `level`% of `target` and does not touch o_box.
    Uniform over all valid positions; None if there is none. level 100 covers the whole dilated box."""
    H, W = target.shape
    xs, ys = np.arange(0, W - w + 1), np.arange(0, H - h + 1)
    if not xs.size or not ys.size:
        return None
    if level == 100:
        ok = ((ys <= t_box[1]) & (ys + h >= t_box[3]))[:, None] & ((xs <= t_box[0]) & (xs + w >= t_box[2]))[None, :]
    else:
        frac = rect_sums(integral(target), xs, ys, w, h) / float(target.sum())
        ok = np.abs(frac - level / 100.0) <= tol
    clear = ((ys >= o_box[3]) | (ys + h <= o_box[1]))[:, None] | ((xs >= o_box[2]) | (xs + w <= o_box[0]))[None, :]
    cand = np.argwhere(ok & clear)
    if not len(cand):
        return None
    i, j = cand[int(rng.integers(len(cand)))]
    return int(xs[j]), int(ys[i]), int(xs[j]) + w, int(ys[i]) + h


def plan_pair(ma: np.ndarray, mb: np.ndarray, cfg: dict, rng) -> dict | None:
    """The six patch rectangles {("A"|"B", level): rect} of one image, all of the same size, or None."""
    ba = dilated_box(ma, cfg["margin_frac"], cfg["margin_px"])
    bb = dilated_box(mb, cfg["margin_frac"], cfg["margin_px"])
    if not (ba[2] <= bb[0] or bb[2] <= ba[0] or ba[3] <= bb[1] or bb[3] <= ba[1]):
        return None  # the boxes overlap: a full patch on one object would touch the other
    w, h = max(ba[2] - ba[0], bb[2] - bb[0]), max(ba[3] - ba[1], bb[3] - bb[1])
    if w * h > cfg["max_patch_frac"] * ma.size:
        return None
    out = {}
    for name, m, tb, ob in (("A", ma, ba, bb), ("B", mb, bb, ba)):
        for lv in cfg["levels"]:
            r = place_patch(m, tb, ob, w, h, int(lv), float(cfg["level_tol"]), rng)
            if r is None:
                return None
            out[(name, int(lv))] = r
    return out


def hidden_fraction(mask: np.ndarray, rect) -> float:
    x0, y0, x1, y1 = rect
    return float(mask[y0:y1, x0:x1].sum() / mask.sum())


def apply_patch(img: np.ndarray, rect, fill) -> np.ndarray:
    out = img.copy()
    x0, y0, x1, y1 = rect
    out[y0:y1, x0:x1] = np.asarray(fill, dtype=np.uint8)
    return out


# ----------------------------------------------------------------------- selection
def question(obj: str) -> str:
    return f"Is there {'an' if obj[0] in 'aeiou' else 'a'} {obj} in the image?"


def select_images(coco, exclude: set[int], cfg: dict) -> tuple[list[dict], dict]:
    """The first `n_images` images, in a seeded hash order, that admit a full set of patches."""
    seed, cats = int(cfg["seed"]), {c["id"]: c["name"].lower() for c in coco.loadCats(coco.getCatIds())}
    skip = {s.lower() for s in cfg["exclude_categories"]}
    per_img: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for a in coco.dataset["annotations"]:
        per_img[a["image_id"]][a["category_id"]].append(a)
    cooc: dict[int, Counter] = defaultdict(Counter)
    for by_cat in per_img.values():
        for c in by_cat:
            cooc[c].update(k for k in by_cat if k != c)
    used, plans, why = Counter(), [], Counter()
    for iid in sorted((i for i in per_img if i not in exclude), key=lambda i: stable_int(seed, "occ-image", i)):
        if len(plans) >= int(cfg["n_images"]):
            break
        info, by_cat = coco.imgs[iid], per_img[iid]
        area = info["height"] * info["width"]
        # exactly one annotated instance: hiding it hides every instance of the category
        ok = [c for c, anns in by_cat.items() if len(anns) == 1 and not anns[0].get("iscrowd") and cats[c] not in skip
              and cfg["min_object_frac"] <= anns[0]["area"] / area <= cfg["max_object_frac"]
              and used[c] < int(cfg["max_questions_per_category"])]
        if len(ok) < 2:
            why["fewer_than_two_objects"] += 1
            continue
        rng = item_rng(seed, "occ-plan", iid)
        pairs = [(a, b) for i, a in enumerate(sorted(ok)) for b in sorted(ok)[i + 1:]]
        rng.shuffle(pairs)
        masks = {c: coco.annToMask(by_cat[c][0]).astype(bool) for c in ok}
        for a, b in pairs:
            a, b = int(a), int(b)
            rects = plan_pair(masks[a], masks[b], cfg, rng) if masks[a].any() and masks[b].any() else None
            if rects is None:
                continue
            score = Counter()
            for c in (a, b):
                score.update({k: v for k, v in cooc[c].items() if k not in by_cat and cats[k] not in skip})
            pool = sorted(score, key=lambda k: (-score[k], k))[: int(cfg["absent_top_k"])]
            if not pool:
                continue
            absent = int(pool[int(rng.integers(len(pool)))])
            used.update((a, b))
            plans.append({"image_id": iid, "file": info["file_name"], "size": [info["width"], info["height"]],
                          "A": cats[a], "B": cats[b], "absent": cats[absent], "_mA": masks[a], "_mB": masks[b],
                          "rects": {f"{n}{lv}": list(r) for (n, lv), r in rects.items()},
                          "hidden_frac": {f"{n}{lv}": hidden_fraction(masks[a] if n == "A" else masks[b], r)
                                          for (n, lv), r in rects.items()}})
            break
        else:
            why["no_valid_patches"] += 1
    return plans, dict(why)


# --------------------------------------------------------------------------- items
def items_for(plan: dict, levels: list[int]) -> list[Item]:
    """The 16 items of one image. meta['state'] and meta['config'] are copied into every result record."""
    iid = plan["image_id"]

    def item(patch: str, ask: str, state: str) -> Item:
        present = ask != "N"
        obj = plan["absent"] if ask == "N" else plan[ask]
        level = 0 if patch == "clean" else int(patch[1:])
        return Item(
            item_id=f"occ:{iid}:{patch}:{ask}", task=TASK, image_path=f"images/{iid}_{patch}.png",
            question=question(obj), answers=["yes" if present else "no"], answerable=True, cluster_id=f"coco:{iid}",
            meta={"object": obj, "polarity": "yes" if present else "no", "state": state, "config": patch, "level": level,
                  "asked": ask, "mask_path": f"masks/{iid}_{ask}.png" if present else None,
                  "mask_status": "ok" if present else "not_applicable"})

    out = [item("clean", "A", "clean"), item("clean", "B", "clean"), item("clean", "N", "absent")]
    for lv in levels:
        for patch, other in (("A", "B"), ("B", "A")):
            out += [item(f"{patch}{lv}", patch, "hidden"), item(f"{patch}{lv}", other, "intact")]
    # the absent object once per image under a full patch; A or B by a seeded coin
    side = "AB"[stable_int("occ-absent", iid) % 2]
    out.append(item(f"{side}{max(levels)}", "N", "absent"))
    return out


def check_balance(items: list[Item]) -> None:
    """The design's guarantee: within each level, every patched image and every (image, question) pair
    occurs once hidden and once intact."""
    img, q = Counter(), Counter()
    for it in items:
        st = it.meta["state"]
        if st in ("hidden", "intact"):
            img[(it.image_path, st)] += 1
            q[(it.cluster_id, it.meta["asked"], it.meta["level"], st)] += 1
    for cnt in (img, q):
        for key, n in cnt.items():
            other = key[:-1] + ("intact" if key[-1] == "hidden" else "hidden",)
            if n != 1 or cnt[other] != 1:
                raise AssertionError(f"unbalanced design at {key}: {n} vs {cnt[other]}")


def _save_png(arr: np.ndarray, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(dest)


def _fetch_image(fn: str, dest: Path) -> Path:
    urls = [t.format(fn) for t in COCO_IMG_URLS] + [f"{COCO_S3}/val2014/{fn}"]
    err = None
    for i, u in enumerate(urls):
        try:
            fetch(u, dest, retries=5 if i == len(urls) - 1 else 2)
            check_image(dest)
            return dest
        except (RuntimeError, OSError, SyntaxError) as e:  # SyntaxError: Pillow, broken PNG/JPEG
            err = e
            dest.unlink(missing_ok=True)
    raise RuntimeError(f"cannot download {fn}: {err!r}")


def render(plan: dict, raw: Path, out: Path, fill) -> None:
    img = np.array(Image.open(_fetch_image(plan["file"], raw / plan["file"])).convert("RGB"))
    if [img.shape[1], img.shape[0]] != plan["size"]:
        raise ValueError(f"{plan['file']}: image is {img.shape[:2]}, annotation says {plan['size']}")
    iid = plan["image_id"]
    _save_png(img, out / "images" / f"{iid}_clean.png")
    for name, rect in plan["rects"].items():
        _save_png(apply_patch(img, rect, fill), out / "images" / f"{iid}_{name}.png")
    for k in "AB":
        _save_png(plan[f"_m{k}"].astype(np.uint8) * 255, out / "masks" / f"{iid}_{k}.png")


def load_coco(data_dir: Path):
    """Annotations and the POPE image list, shared with cra.data.download (reused if already there)."""
    raw = data_dir / "raw" / "pope"
    inst = raw / "instances_val2014.json"
    if not inst.exists():
        dest = raw / "annotations_trainval2014.zip"
        try:
            fetch(COCO_ANN_URL, dest, retries=2, timeout=600)
        except RuntimeError:
            fetch(f"{COCO_S3}/annotations/annotations_trainval2014.zip", dest, timeout=600)
        with zipfile.ZipFile(dest) as z:
            tmp = inst.with_suffix(".part")
            tmp.write_bytes(z.read("annotations/instances_val2014.json"))
            tmp.replace(inst)
    pope = read_jsonl(fetch(POPE_URL, raw / "coco_pope_adversarial.json"))
    from pycocotools.coco import COCO  # lazily, as in cra.data.download

    return COCO(str(inst)), {int(re.search(r"(\d+)\.jpg$", r["image"]).group(1)) for r in pope}


def build(data_dir: Path, cfg: dict, workers: int = 8) -> dict:
    out = data_dir / "occlusion"
    coco, pope_ids = load_coco(data_dir)
    plans, why = select_images(coco, pope_ids, cfg)
    if len(plans) < int(cfg["n_images"]):
        raise RuntimeError(f"only {len(plans)} of {cfg['n_images']} images qualify: {why}")
    levels = [int(x) for x in cfg["levels"]]
    items = [it for p in plans for it in items_for(p, levels)]
    check_balance(items)
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(lambda p: render(p, out / "raw", out, cfg["fill_rgb"]), plans)):
            if (i + 1) % 100 == 0:
                log("occlusion_images", done=i + 1, total=len(plans))
    with open(out / "placements.jsonl", "w", encoding="utf-8") as f:
        for p in plans:
            f.write(json.dumps({k: v for k, v in p.items() if not k.startswith("_")}) + "\n")
    hf = defaultdict(list)
    for p in plans:
        for k, v in p["hidden_frac"].items():
            hf[int(k[1:])].append(v)
    asked = Counter(p[k] for p in plans for k in "AB")
    info = {"n_images": len(plans), "n_items": len(items), "states": dict(Counter(it.meta["state"] for it in items)),
            "n_categories": len(asked), "top_categories": dict(asked.most_common(10)),
            "hidden_frac_min_mean_max": {str(k): [min(v), float(np.mean(v)), max(v)] for k, v in sorted(hf.items())},
            "patch_area_frac_mean": float(np.mean([(r[2] - r[0]) * (r[3] - r[1]) / (p["size"][0] * p["size"][1])
                                                   for p in plans for r in [p["rects"][f"A{levels[0]}"]]])),
            "images_passed_over": why, "overlap_with_pope_images": len({p["image_id"] for p in plans} & pope_ids)}
    (out / "build_report.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    write_manifest(out / "manifests" / f"{TASK}.jsonl", items)  # last: its presence means the build finished
    log("occlusion_built", **info)
    return info


def check_frozen(manifest: Path, expected: str) -> None:
    """The pre-registration names one exact item list; any other list (another COCO file, other settings
    or a numpy whose random stream changed) stops here, before GPU time is spent on it."""
    got = hashlib.sha256(manifest.read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # same on Windows
    if got != expected:
        raise SystemExit(f"{manifest} is not the pre-registered item list\n  got      {got}\n  expected {expected}")
    root = manifest.parents[1]
    files = {f for it in load_manifest(manifest) for f in (it.image_path, it.meta["mask_path"]) if f}
    lost = sorted(f for f in files if not (root / f).exists())
    if lost:
        raise SystemExit(f"{len(lost)} of {len(files)} pictures are missing under {root}, e.g. {lost[0]}: rebuild with --force")
    log("occlusion_manifest_ok", sha256=got, n_files=len(files))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="configs/occlusion.yaml")
    ap.add_argument("--data-dir", default=None, help="main data dir; the set goes to <data-dir>/occlusion")
    ap.add_argument("--force", action="store_true", help="rebuild even if the manifest exists")
    args = ap.parse_args()
    data_dir = Path(args.data_dir) if args.data_dir else load_paths()["data_dir"]
    manifest = data_dir / "occlusion" / "manifests" / f"{TASK}.jsonl"
    if manifest.exists() and not args.force:
        log("occlusion_already_built", path=str(data_dir / "occlusion"))
    else:
        build(data_dir, load_yaml(args.exp)["occlusion"])
    check_frozen(manifest, str(load_yaml("prereg/occlusion_thresholds.yaml")["manifest_sha256"]))


if __name__ == "__main__":
    main()
