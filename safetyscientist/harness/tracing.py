"""Structured, append-only tracing.

Every agent run writes a JSONL trace: one JSON object per event. Traces let
others reproduce and audit an evaluation -- a hard requirement for an open
research project. Keep this module dependency-free and dull on purpose.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class Tracer:
    """Append-only JSONL event log."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields) -> None:
        record = {"ts": time.time(), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class NullTracer(Tracer):
    """A tracer that records nothing -- handy for unit tests."""

    def __init__(self):  # noqa: D107  (intentionally skips path setup)
        pass

    def log(self, event: str, **fields) -> None:
        pass
