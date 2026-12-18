"""Minimal console + JSONL metric logging."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any


def setup_logger(name: str = "diffuzer", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


class MetricLogger:
    """Append metrics as JSON lines, flushing each record so crashes lose nothing."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Append so resumed runs preserve earlier history.
        self._fh = open(self.path, "a", encoding="utf-8")
        self._t0 = time.time()

    def log(self, record: dict[str, Any]) -> None:
        payload = {"wall_time": time.time() - self._t0, **record}
        self._fh.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "MetricLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
