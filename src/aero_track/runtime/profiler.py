"""Context-manager stage timers with mean / p50 / p95 / p99 and effective FPS."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

TOTAL = "total"


@dataclass(slots=True, frozen=True)
class StageStats:
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, float]:
        return {
            "count": self.count,
            "mean_ms": self.mean_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "max_ms": self.max_ms,
        }


class StageProfiler:
    """Rolling-window profiler. Use ``with p.stage("detect"):`` per stage and
    ``with p.frame():`` around the whole frame (feeds the ``total`` series and FPS)."""

    def __init__(
        self, window: int = 2000, clock_ns: Callable[[], int] = time.perf_counter_ns
    ) -> None:
        self._clock = clock_ns
        self._window = window
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._frame_end_ns: deque[int] = deque(maxlen=window)
        self._frame_stage_ms: dict[str, float] = {}
        self._in_frame = False

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = self._clock()
        try:
            yield
        finally:
            self.record(name, (self._clock() - t0) / 1e6)

    @contextmanager
    def frame(self) -> Iterator[None]:
        self._frame_stage_ms = {}
        self._in_frame = True
        t0 = self._clock()
        try:
            yield
        finally:
            t1 = self._clock()
            self._in_frame = False
            self._samples[TOTAL].append((t1 - t0) / 1e6)
            self._frame_stage_ms[TOTAL] = (t1 - t0) / 1e6
            self._frame_end_ns.append(t1)

    def record(self, name: str, ms: float) -> None:
        self._samples[name].append(ms)
        if self._in_frame:
            self._frame_stage_ms[name] = self._frame_stage_ms.get(name, 0.0) + ms

    @property
    def last_frame_ms(self) -> dict[str, float]:
        """Per-stage durations of the most recent frame (for telemetry)."""
        return dict(self._frame_stage_ms)

    def stats(self, name: str) -> StageStats | None:
        s = self._samples.get(name)
        if not s:
            return None
        a = np.fromiter(s, dtype=np.float64, count=len(s))
        p50, p95, p99 = np.percentile(a, [50, 95, 99])
        return StageStats(
            len(a), float(a.mean()), float(p50), float(p95), float(p99), float(a.max())
        )

    def summary(self) -> dict[str, StageStats]:
        out: dict[str, StageStats] = {}
        for name in self._samples:
            st = self.stats(name)
            if st is not None:
                out[name] = st
        return out

    @property
    def effective_fps(self) -> float:
        """Wall-clock throughput over the window (includes any waiting between frames)."""
        if len(self._frame_end_ns) < 2:
            return 0.0
        span = (self._frame_end_ns[-1] - self._frame_end_ns[0]) / 1e9
        return (len(self._frame_end_ns) - 1) / span if span > 0 else 0.0

    @property
    def processing_fps(self) -> float:
        """1000 / mean(total): the rate the pipeline could sustain if never starved."""
        st = self.stats(TOTAL)
        return 1000.0 / st.mean_ms if st and st.mean_ms > 0 else 0.0

    def report(self) -> dict[str, object]:
        return {
            "stages": {k: v.to_dict() for k, v in self.summary().items()},
            "effective_fps": self.effective_fps,
            "processing_fps": self.processing_fps,
        }

    def reset(self) -> None:
        self._samples.clear()
        self._frame_end_ns.clear()
        self._frame_stage_ms = {}
