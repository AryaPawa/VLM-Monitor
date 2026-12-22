"""Build a small fake data_dir (manifests, images, masks) for CPU end-to-end tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from cra.data.tasks import Item, write_manifest


def make_data_dir(root: Path, n_per_task: int = 24, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    tasks = {"pope_adv": [], "gqa": [], "answerability": [], "textvqa": []}
    for t in tasks:
        for i in range(n_per_task):
            h, w = int(rng.integers(40, 90)), int(rng.integers(40, 110))
            img = (rng.random((h, w, 3)) * 255).astype(np.uint8)
            ip = root / "images" / t / f"{i}.png"
            ip.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(ip)
            cluster = f"{t}:img{i // 2}"  # two questions per image -> real clusters
            meta = {}
            if t == "pope_adv":
                yes = i % 2 == 0
                q = "is there a cat in the image ?"
                answers = ["yes" if yes else "no"]
                meta = {"object": "cat", "polarity": answers[0], "mask_path": None, "mask_status": "not_applicable"}
                if yes:
                    m = np.zeros((h, w), np.uint8)
                    y0, x0 = int(rng.integers(0, h // 2)), int(rng.integers(0, w // 2))
                    m[y0 : y0 + h // 3, x0 : x0 + w // 3] = 255
                    mp = root / "masks" / f"{i}.png"
                    Image.fromarray(m).save(mp)
                    meta.update(mask_path=str(mp.relative_to(root)), mask_status="ok")
                tasks[t].append(Item(f"{t}:{i}", t, str(ip.relative_to(root)), q, answers, True, cluster, meta))
            elif t == "gqa":
                tasks[t].append(Item(f"{t}:{i}", t, str(ip.relative_to(root)), "what color is the cat ?",
                                     ["red" if i % 3 else "blue"], True, cluster, {}))
            elif t == "textvqa":  # 10 human answers, as in TextVQA
                tasks[t].append(Item(f"{t}:{i}", t, str(ip.relative_to(root)), "what does the sign say ?",
                                     ["stop"] * 7 + ["halt"] * 3, True, cluster, {"set_name": "val"}))
            else:
                ans = i % 3 != 0
                tasks[t].append(Item(f"{t}:{i}", t, str(ip.relative_to(root)), "how many cat ?",
                                     ["2"] if ans else ["<UNANSWERABLE>"], ans, cluster,
                                     {"state": "FULL" if ans else "U_MISSING", "config": "clevr"}))
    for t, items in tasks.items():
        write_manifest(root / "manifests" / f"{t}.jsonl", items)
    return root
