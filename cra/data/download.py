"""Download and prepare every dataset needed by Exp 0, G0 and Exp 1. Run on a node with internet.

    python -m cra.data.download --all            # everything (idempotent, resumable)
    python -m cra.data.download --only pope gqa  # a subset
    python -m cra.data.download --only textvqa   # Exp 1 adds TextVQA (validation, 2,000 questions)

Outputs (under paths.data_dir):
    manifests/pope_adv.jsonl, manifests/gqa.jsonl, manifests/answerability.jsonl, manifests/textvqa.jsonl
    images/<task>/...            local copies of every image used
    masks/pope_adv/<qid>.png     union mask of the queried COCO category (POPE "yes" items)
    download_report.json         counts, sources, checks
Each step writes a .done marker, so a rerun after a network failure continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from cra.data.tasks import Item, write_manifest
from cra.utils.config import load_paths
from cra.utils.logging import log
from cra.utils.seeding import stable_int

POPE_URL = "https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco/coco_pope_adversarial.json"
REPOPE_URL = "https://raw.githubusercontent.com/YanNeu/RePOPE/main/annotations/coco_repope_adversarial.json"
COCO_IMG_URLS = ("http://images.cocodataset.org/val2014/{}", "https://images.cocodataset.org/val2014/{}")
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
GQA_HF = "lmms-lab/GQA"
CHA_HF = "sungguk/visual-answerability"
# Parquet copy of TextVQA (Singh et al. 2019, CC BY 4.0); facebook/textvqa is a loading script,
# which datasets 4.x no longer runs. Only the validation shards are downloaded (~1 GB).
TEXTVQA_HF = "lmms-lab/textvqa"
TEXTVQA_VAL_FILES = "data/validation-*.parquet"
TEXTVQA_VAL_ROWS = 5000

SEED = 20261214
GQA_N = 3000
CHA_ROWS_PER_CONFIG = 1000
CHA_CONFIGS = ("clevr", "plotqa")
TEXTVQA_N = 2000


# ------------------------------------------------------------------------- helpers
def fetch(url: str, dest: Path, retries: int = 5, timeout: int = 60) -> Path:
    """Download url to dest atomically, with exponential backoff. Skips if dest exists."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cra-data-downloader/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            tmp.replace(dest)
            return dest
        except Exception as e:  # network errors are retried, then re-raised
            last_err = e
            wait = 2**attempt
            log("download_retry", url=url, attempt=attempt + 1, wait_s=wait, error=repr(e))
            time.sleep(wait)
    raise RuntimeError(f"failed to download {url}: {last_err!r}")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def check_image(path: Path) -> None:
    with Image.open(path) as im:
        im.verify()


def marker(data_dir: Path, name: str) -> Path:
    return data_dir / "markers" / f"{name}.done"


def mark_done(data_dir: Path, name: str, info: dict) -> None:
    m = marker(data_dir, name)
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps(info, indent=2), encoding="utf-8")


def save_pil(img: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part.png")
    img.convert("RGB").save(tmp, format="PNG")
    tmp.replace(dest)


def pick_split(ds_dict, preferred: tuple[str, ...]):
    keys = list(ds_dict.keys())
    for p in preferred:
        if p in keys:
            return ds_dict[p]
    if len(keys) == 1:
        return ds_dict[keys[0]]
    raise KeyError(f"none of the splits {preferred} found; available: {keys}")


def parse_bool(v) -> bool:
    """Booleans may arrive as bool, int or text; bool("False") would be True."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return bool(int(v))
    t = str(v).strip().lower()
    if t in ("true", "1", "yes", "answerable"):
        return True
    if t in ("false", "0", "no", "unanswerable"):
        return False
    raise ValueError(f"cannot parse {v!r} as a boolean")


def require_columns(ds, cols: set[str], name: str) -> None:
    missing = cols - set(ds.column_names)
    if missing:
        raise KeyError(
            f"{name}: expected columns {sorted(cols)}, missing {sorted(missing)}; "
            f"available {ds.column_names}. The upstream schema changed: update cra/data/download.py."
        )


# ---------------------------------------------------------------------------- POPE
_POPE_Q = re.compile(r"^is there an? (.+?) in the image\??$", re.IGNORECASE)


def prepare_pope(data_dir: Path) -> dict:
    raw = data_dir / "raw" / "pope"
    pope = read_jsonl(fetch(POPE_URL, raw / "coco_pope_adversarial.json"))
    repope = read_jsonl(fetch(REPOPE_URL, raw / "coco_repope_adversarial.json"))
    pope_by_id = {r["question_id"]: r for r in pope}
    if len(pope) != 3000:
        raise ValueError(f"POPE adversarial should have 3000 rows, got {len(pope)}")

    # COCO images (only the 500 used by POPE)
    img_dir = data_dir / "images" / "pope_adv"
    files = sorted({r["image"] for r in repope})
    for i, fn in enumerate(files):
        dest = img_dir / fn
        if not dest.exists():
            err = None
            for tmpl in COCO_IMG_URLS:
                try:
                    fetch(tmpl.format(fn), dest)
                    err = None
                    break
                except RuntimeError as e:
                    err = e
            if err is not None:
                raise err
        check_image(dest)
        if (i + 1) % 100 == 0:
            log("pope_images", done=i + 1, total=len(files))

    # COCO instance annotations -> union mask of the queried category
    ann_zip = fetch(COCO_ANN_URL, raw / "annotations_trainval2014.zip", timeout=600)
    inst = raw / "instances_val2014.json"
    if not inst.exists():
        with zipfile.ZipFile(ann_zip) as z:
            with z.open("annotations/instances_val2014.json") as src, open(inst.with_suffix(".part"), "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
        inst.with_suffix(".part").replace(inst)
    from pycocotools.coco import COCO  # imported lazily: only needed here

    coco = COCO(str(inst))
    name_to_cat = {c["name"].lower(): c["id"] for c in coco.loadCats(coco.getCatIds())}

    mask_dir = data_dir / "masks" / "pope_adv"
    mask_dir.mkdir(parents=True, exist_ok=True)
    items, stats = [], Counter()
    for r in repope:
        qid = r["question_id"]
        p = pope_by_id.get(qid)
        if p is None or p["image"] != r["image"] or p["text"].strip() != r["text"].strip():
            raise ValueError(f"RePOPE row {qid} does not match POPE row: {r} vs {p}")
        m = _POPE_Q.match(r["text"].strip())
        obj = m.group(1).lower() if m else None
        img_id = int(re.search(r"(\d+)\.jpg$", r["image"]).group(1))
        label = r["label"].strip().lower()
        meta = {
            "object": obj, "polarity": label, "pope_label": p["label"].strip().lower(),
            "relabelled": label != p["label"].strip().lower(), "coco_image_id": img_id,
            "mask_path": None, "mask_status": "not_applicable", "mask_area_frac": None,
        }
        if label == "yes":
            cat = name_to_cat.get(obj) if obj else None
            if cat is None:
                meta["mask_status"] = "unknown_category"
            else:
                anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id], catIds=[cat], iscrowd=None))
                info = coco.loadImgs([img_id])[0]
                mask = np.zeros((info["height"], info["width"]), dtype=bool)
                for a in anns:
                    mask |= coco.annToMask(a).astype(bool)
                if mask.any():
                    mp = mask_dir / f"{qid}.png"
                    Image.fromarray(mask.astype(np.uint8) * 255).save(mp)
                    meta.update(mask_path=str(mp.relative_to(data_dir)), mask_status="ok",
                                mask_area_frac=float(mask.mean()))
                else:
                    meta["mask_status"] = "missing_in_coco"
        stats[meta["mask_status"]] += 1
        items.append(Item(
            item_id=f"pope_adv:{qid}", task="pope_adv",
            image_path=str((img_dir / r["image"]).relative_to(data_dir)),
            question=r["text"].strip(), answers=[label], answerable=True,
            cluster_id=f"coco:{img_id}", meta=meta,
        ))
    write_manifest(data_dir / "manifests" / "pope_adv.jsonl", items)
    info = {"n_items": len(items), "n_images": len(files), "mask_status": dict(stats),
            "n_yes": sum(it.answers[0] == "yes" for it in items),
            "n_relabelled": sum(it.meta["relabelled"] for it in items)}
    log("pope_done", **info)
    return info


# ----------------------------------------------------------------------------- GQA
def prepare_gqa(data_dir: Path) -> dict:
    from datasets import load_dataset

    cache = str(data_dir / "hf_datasets")
    qs = pick_split(load_dataset(GQA_HF, "testdev_balanced_instructions", cache_dir=cache), ("testdev", "test"))
    require_columns(qs, {"imageId", "question", "answer"}, "GQA instructions")
    id_col = "id" if "id" in qs.column_names else ("questionId" if "questionId" in qs.column_names else None)
    if id_col is None:
        raise KeyError(f"GQA instructions: no id column in {qs.column_names}")
    n_total = len(qs)
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(n_total, size=min(GQA_N, n_total), replace=False))
    sub = qs.select(idx.tolist())

    imgs = pick_split(load_dataset(GQA_HF, "testdev_balanced_images", cache_dir=cache), ("testdev", "test"))
    require_columns(imgs, {"id", "image"}, "GQA images")
    needed = set(sub["imageId"])
    img_dir = data_dir / "images" / "gqa"
    found = set()
    for row in imgs:
        if row["id"] in needed:
            dest = img_dir / f"{row['id']}.png"
            if not dest.exists():
                save_pil(row["image"], dest)
            found.add(row["id"])
    missing = needed - found
    if missing:
        raise ValueError(f"GQA: {len(missing)} images missing, e.g. {sorted(missing)[:5]}")

    items = []
    for row in sub:
        meta = {k: row[k] for k in ("fullAnswer", "types", "semanticStr") if k in row}
        items.append(Item(
            item_id=f"gqa:{row[id_col]}", task="gqa",
            image_path=str((img_dir / f"{row['imageId']}.png").relative_to(data_dir)),
            question=row["question"].strip(), answers=[str(row["answer"]).strip()], answerable=True,
            cluster_id=f"gqa:{row['imageId']}", meta=meta,
        ))
    write_manifest(data_dir / "manifests" / "gqa.jsonl", items)
    info = {"n_items": len(items), "n_images": len(needed), "n_testdev_balanced": n_total}
    log("gqa_done", **info)
    return info


# ------------------------------------------------------------------- answerability
def prepare_answerability(data_dir: Path) -> dict:
    from datasets import load_dataset

    cache = str(data_dir / "hf_datasets")
    items, info = [], {}
    for cfg in CHA_CONFIGS:
        ds = pick_split(load_dataset(CHA_HF, cfg, cache_dir=cache), ("test",))
        require_columns(ds, {"item_id", "group_id", "state", "question", "answerable", "target", "image"},
                        f"answerability/{cfg}")
        lic = Counter(ds["license"]) if "license" in ds.column_names else Counter()
        groups = sorted(set(ds["group_id"]), key=lambda g: stable_int(SEED, cfg, g))
        by_group: dict[str, list[int]] = {}
        for i, g in enumerate(ds["group_id"]):
            by_group.setdefault(g, []).append(i)
        chosen: list[int] = []
        for g in groups:
            if len(chosen) >= CHA_ROWS_PER_CONFIG:
                break
            chosen.extend(by_group[g])
        sub = ds.select(sorted(chosen))
        img_dir = data_dir / "images" / "answerability" / cfg
        states = Counter()
        for row in sub:
            if row["image"] is None or row["question"] is None:
                raise ValueError(f"answerability/{cfg}: row {row['item_id']} has no image/question")
            dest = img_dir / f"{row['item_id']}.png"
            if not dest.exists():
                save_pil(row["image"], dest)
            src_img = row.get("source_image_id") or row["group_id"]
            states[row["state"]] += 1
            answerable = parse_bool(row["answerable"])
            st = str(row["state"]).upper()
            if (st.startswith("U_") and answerable) or (st.startswith(("A_", "FULL")) and not answerable):
                raise ValueError(f"answerability/{cfg}: state {row['state']} contradicts answerable={row['answerable']}")
            items.append(Item(
                item_id=f"answerability:{cfg}:{row['item_id']}", task="answerability",
                image_path=str(dest.relative_to(data_dir)), question=row["question"].strip(),
                answers=[str(row["target"]).strip()] if answerable else ["<UNANSWERABLE>"],
                answerable=answerable, cluster_id=f"cha:{cfg}:{src_img}",
                meta={"config": cfg, "state": row["state"], "group_id": row["group_id"],
                      "operator": row.get("operator"), "answer_type": row.get("answer_type"),
                      "license": row.get("license")},
            ))
        info[cfg] = {"rows": len(sub), "groups": len({r for r in sub["group_id"]}),
                     "states": dict(states), "licenses": dict(lic)}
    write_manifest(data_dir / "manifests" / "answerability.jsonl", items)
    info["n_items"] = len(items)
    info["n_unanswerable"] = sum(not it.answerable for it in items)
    log("answerability_done", **info)
    return info


# ------------------------------------------------------------------------- TextVQA
def prepare_textvqa(data_dir: Path) -> dict:
    """TextVQA validation: 2,000 questions sampled with the project seed; clusters = images.

    Each item keeps all 10 human answers (VQA accuracy is computed over them). The OCR tokens that
    some evaluations put in the prompt are not used: the question is answered from the image."""
    from datasets import load_dataset

    cache = str(data_dir / "hf_datasets")
    # The dataset card declares train, validation and test, but only the validation files are fetched.
    # `datasets` reports the two absent splits as an ExpectedMoreSplitsError, so its check is off. That also
    # drops its row-count check, so the count is checked here: a different one would change the sample below.
    ds = load_dataset(TEXTVQA_HF, data_files={"validation": TEXTVQA_VAL_FILES}, split="validation", cache_dir=cache,
                      verification_mode="no_checks")
    require_columns(ds, {"question_id", "image_id", "question", "answers", "image"}, "TextVQA")
    n_total = len(ds)
    if n_total != TEXTVQA_VAL_ROWS:
        raise ValueError(f"TextVQA validation has {n_total} rows, expected {TEXTVQA_VAL_ROWS}: incomplete download "
                         "or a changed dataset, and the 2,000 sampled questions would differ")
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(n_total, size=min(TEXTVQA_N, n_total), replace=False))
    sub = ds.select(idx.tolist())
    img_dir = data_dir / "images" / "textvqa"
    items, n_imgs = [], set()
    for row in sub:
        answers = [str(a).strip() for a in (row["answers"] or []) if str(a).strip()]
        if not answers or row["image"] is None:
            raise ValueError(f"TextVQA: question {row['question_id']} has no answers or no image")
        dest = img_dir / f"{row['image_id']}.png"
        if not dest.exists():
            save_pil(row["image"], dest)
        n_imgs.add(row["image_id"])
        items.append(Item(
            item_id=f"textvqa:{row['question_id']}", task="textvqa",
            image_path=str(dest.relative_to(data_dir)), question=str(row["question"]).strip(),
            answers=answers, answerable=True, cluster_id=f"textvqa:{row['image_id']}",
            meta={k: row[k] for k in ("image_classes", "set_name") if k in row and row[k] is not None},
        ))
    write_manifest(data_dir / "manifests" / "textvqa.jsonl", items)
    info = {"n_items": len(items), "n_images": len(n_imgs), "n_validation": n_total,
            "answers_per_item_min": min(len(it.answers) for it in items)}
    log("textvqa_done", **info)
    return info


STEPS = {"pope": prepare_pope, "gqa": prepare_gqa, "answerability": prepare_answerability,
         "textvqa": prepare_textvqa}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", choices=sorted(STEPS), default=[])
    ap.add_argument("--force", action="store_true", help="redo steps even if their marker exists")
    args = ap.parse_args()
    steps = sorted(STEPS) if args.all or not args.only else args.only
    data_dir = load_paths()["data_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    report_path = data_dir / "download_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    for s in steps:
        if marker(data_dir, s).exists() and not args.force:
            log("step_skipped_already_done", step=s)
            continue
        log("step_start", step=s)
        info = STEPS[s](data_dir)
        report[s] = info
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        mark_done(data_dir, s, info)
    log("download_complete", steps=steps, report=str(report_path))


if __name__ == "__main__":
    main()
