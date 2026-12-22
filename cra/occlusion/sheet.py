"""A page for the 100-image human check: is the object really gone under a "100%" patch?

    python -m cra.occlusion.sheet                 # -> <data_dir>/occlusion/human_check.html

Open the page in any browser, answer for each picture, and press the button to download
human_check.csv. Commit that file as prereg/occlusion_human_check.csv: the analysis does not start
without it. The sample is fixed by the seed, and the page shows nothing about any model.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
from pathlib import Path

from PIL import Image

from cra.data.tasks import Item, load_manifest
from cra.occlusion.build import TASK
from cra.utils.config import load_paths, load_yaml
from cra.utils.seeding import stable_int

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Hidden-object check</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1000px;margin:0 auto;padding:24px 16px 120px}
.row{border-top:1px solid #8884;padding:18px 0}.pics{display:grid;grid-template-columns:1fr 1fr;gap:12px}
img{width:100%;border-radius:6px}figure{margin:0}figcaption{font-size:14px;opacity:.7}
label{margin-right:18px;cursor:pointer}.bar{position:fixed;bottom:0;left:0;right:0;background:Canvas;
border-top:1px solid #8886;padding:12px;text-align:center}button{font:inherit;padding:8px 18px}
.done{opacity:.45}</style>
<h1>Is the object really hidden?</h1>
<p>Look at the covered picture on the right. Answer <b>yes</b> if you can still see the named object, any part of it,
or another one like it anywhere in the picture. Answer <b>unsure</b> if you cannot tell. Reflections and pictures of
the object count as visible. Your answers are kept in this browser until you download them.</p>
__ROWS__
<div class="bar"><span id="n"></span> <button id="save">Download human_check.csv</button></div>
<script>
const key="occlusion-human-check",store=(()=>{try{return JSON.parse(localStorage.getItem(key))||{}}catch(e){return {}}})();
const rows=[...document.querySelectorAll(".row")];
function show(){let k=0;for(const r of rows){const v=store[r.dataset.id];r.classList.toggle("done",!!v);if(v){k++;
r.querySelector(`input[value=${v}]`).checked=true}}document.getElementById("n").textContent=`${k} of ${rows.length} answered`}
for(const r of rows)r.addEventListener("change",e=>{store[r.dataset.id]=e.target.value;
try{localStorage.setItem(key,JSON.stringify(store))}catch(e){}show()});
document.getElementById("save").addEventListener("click",()=>{const t="item_id,still_visible\\n"+rows.map(r=>
`${r.dataset.id},${store[r.dataset.id]||""}`).join("\\n")+"\\n";const a=document.createElement("a");
a.href=URL.createObjectURL(new Blob([t],{type:"text/csv"}));a.download="human_check.csv";a.click()});show();
</script></html>"""


def sample(items: list[Item], n: int, seed: int) -> list[Item]:
    """n fully covered questions, at most one per image, in a seeded order."""
    top = max(it.meta["level"] for it in items)
    pool = sorted((it for it in items if it.meta["state"] == "hidden" and it.meta["level"] == top),
                  key=lambda it: stable_int(seed, "occ-human", it.item_id))
    seen, out = set(), []
    for it in pool:
        if it.cluster_id not in seen:
            seen.add(it.cluster_id)
            out.append(it)
    return out[:n]


def data_url(path: Path, side: int = 480) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def make_page(root: Path, items: list[Item]) -> str:
    rows = []
    for i, it in enumerate(items, 1):
        iid, obj = it.item_id.split(":")[1], html.escape(it.meta["object"])
        radios = "".join(f'<label><input type="radio" name="q{i}" value="{v}"> {v}</label>' for v in ("no", "yes", "unsure"))
        rows.append(
            f'<div class="row" data-id="{it.item_id}"><p><b>{i}.</b> Can you still see any <b>{obj}</b> on the right?</p>'
            f'<div class="pics"><figure><img loading="lazy" alt="original" src="{data_url(root / "images" / f"{iid}_clean.png")}">'
            f'<figcaption>original</figcaption></figure><figure><img loading="lazy" alt="covered" '
            f'src="{data_url(root / it.image_path)}"><figcaption>covered</figcaption></figure></div><p>{radios}</p></div>')
    return PAGE.replace("__ROWS__", "\n".join(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="configs/occlusion.yaml")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n", type=int, default=int(load_yaml("prereg/occlusion_thresholds.yaml")["human_check_n"]))
    args = ap.parse_args()
    root = (Path(args.data_dir) if args.data_dir else load_paths()["data_dir"]) / "occlusion"
    items = sample(load_manifest(root / "manifests" / f"{TASK}.jsonl"), args.n, int(load_yaml(args.exp)["seed"]))
    out = root / "human_check.html"
    out.write_text(make_page(root, items), encoding="utf-8")
    print(f"{out} ({len(items)} pictures, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
