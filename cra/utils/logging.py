"""Structured (JSON-lines) logging to stdout so SLURM logs are greppable."""
from __future__ import annotations

import json
import os
import socket
import sys
import time


def log(event: str, **fields) -> None:
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "job": os.environ.get("SLURM_JOB_ID", ""),
        "event": event,
    }
    rec.update(fields)
    sys.stdout.write(json.dumps(rec, default=str) + "\n")
    sys.stdout.flush()
