"""Download model weights into HF_HOME and record the exact commit used (models_lock.json).

    python -m cra.data.download_models --models llava15_7b qwen25vl_7b qwen3vl_8b
"""
from __future__ import annotations

import argparse
import json

from cra.utils.config import load_models, load_paths
from cra.utils.logging import log


def main() -> None:
    from huggingface_hub import HfApi, snapshot_download

    models = load_models()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llava15_7b", "qwen25vl_7b", "qwen3vl_8b"])
    args = ap.parse_args()
    paths = load_paths()
    lock_path = paths["data_dir"] / "models_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    api = HfApi()
    for key in args.models:
        spec = models[key]
        rev = spec.get("revision", "main")
        info = api.model_info(spec["hf_id"], revision=rev)
        sha = info.sha
        log("model_download_start", model=key, hf_id=spec["hf_id"], revision=rev, sha=sha)
        local = snapshot_download(
            repo_id=spec["hf_id"], revision=sha,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "tokenizer*"],
        )
        lock[key] = {"hf_id": spec["hf_id"], "requested_revision": rev, "sha": sha, "local_path": local}
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
        log("model_download_done", model=key, sha=sha, path=local)


if __name__ == "__main__":
    main()
