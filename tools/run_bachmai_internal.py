#!/usr/bin/env python3
"""Run the isolated HACED-internal history-only benchmark."""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml

from src.bachmai_internal.data import save_json
from src.bachmai_internal.experiment import run


class Interrupted(BaseException):
    pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/bachmai_internal.yaml")
    p.add_argument("--output")
    p.add_argument("--models", nargs="+")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(a.output or cfg["output"])
    if a.smoke and not a.output:
        p.error("Smoke requires a separate --output")
    out.mkdir(parents=True, exist_ok=True)

    def stop(sig, frame):
        raise Interrupted(sig)

    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(2, "Experiment output already in use\n")
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            run(cfg, out, a.models, a.smoke, a.prepare_only)
        except BaseException as error:
            status = out / "status.json"
            if status.exists():
                old = json.loads(status.read_text())
                if old["status"] not in {"complete", "failed"}:
                    save_json(
                        status,
                        {
                            **old,
                            "status": "interrupted"
                            if isinstance(error, Interrupted)
                            else "failed",
                            "error_type": type(error).__name__,
                        },
                    )
            raise


if __name__ == "__main__":
    main()
