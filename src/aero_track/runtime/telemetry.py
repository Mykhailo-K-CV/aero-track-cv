"""Streaming JSONL telemetry writer."""

from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType
from typing import IO

from aero_track.domain.types import TelemetryRecord


class JsonlTelemetryWriter:
    """Appends one compact JSON object per line; flushes every ``flush_every`` records so a
    crash loses at most that many frames and consumers can ``tail -f`` the file."""

    def __init__(self, path: str | Path, flush_every: int = 10) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: IO[str] | None = self.path.open("w", encoding="utf-8", newline="\n")
        self._flush_every = max(1, flush_every)
        self.count = 0

    def write(self, record: TelemetryRecord) -> None:
        if self._fh is None:
            raise ValueError("telemetry writer is closed")
        self._fh.write(json.dumps(record.to_dict(), separators=(",", ":"), allow_nan=False))
        self._fh.write("\n")
        self.count += 1
        if self.count % self._flush_every == 0:
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    def __enter__(self) -> JsonlTelemetryWriter:
        return self

    def __exit__(
        self, et: type[BaseException] | None, ev: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
