"""Append-only UTC cell timing and active package-version provenance on Drive."""

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from plantdisease.environment import active_versions


@contextmanager
def timed_cell(root: Path, cell: str, *, mode: str = "production") -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    log = root / "cell_events.jsonl"
    invocation = uuid4().hex
    started = datetime.now(UTC).isoformat()
    tick = time.perf_counter()

    def record(event: str, **details: Any) -> None:
        row = {
            "invocation_id": invocation,
            "cell": cell,
            "mode": mode,
            "event": event,
            "started_utc": started,
            "active_versions": active_versions(),
            **details,
        }
        with log.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(f"CELL {cell}: {event} UTC={details.get('ended_utc', started)}", flush=True)

    record("started")
    try:
        yield
    except BaseException as exc:
        record(
            "failed",
            ended_utc=datetime.now(UTC).isoformat(),
            duration_seconds=time.perf_counter() - tick,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    else:
        record(
            "completed",
            ended_utc=datetime.now(UTC).isoformat(),
            duration_seconds=time.perf_counter() - tick,
        )
