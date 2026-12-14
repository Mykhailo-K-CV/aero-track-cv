"""Threaded capture with a true drop-oldest, never-blocking single-slot buffer.

``queue.Queue(maxsize=1).put()`` blocks the producer (or raises ``Full``) when the consumer is
slow, so the consumer ends up processing *stale* frames. :class:`LatestFrameBuffer` instead
overwrites the pending frame: ``put`` is O(1) and never blocks, and ``get`` always returns the
newest captured frame. Overwritten frames are counted in ``drop_count``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from aero_track.domain.types import U8, FramePacket


class LatestFrameBuffer:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._slot: FramePacket | None = None
        self._closed = False
        self._drop_count = 0
        self._drops_since_get = 0
        self._put_count = 0
        self._get_count = 0

    # ---- producer side
    def put(self, packet: FramePacket) -> bool:
        """Store ``packet``, replacing (dropping) any unconsumed frame. Never blocks.
        Returns True if an older frame was dropped."""
        with self._cond:
            if self._closed:
                return False
            dropped = self._slot is not None
            if dropped:
                self._drop_count += 1
                self._drops_since_get += 1
            self._slot = packet
            self._put_count += 1
            self._cond.notify()
            return dropped

    def close(self) -> None:
        """Signal end of stream; a pending frame can still be read, then ``get`` returns None."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    # ---- consumer side
    def get(self, timeout: float | None = None) -> FramePacket | None:
        """Block until a frame is available. Returns ``None`` on timeout or when closed+drained."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._slot is None:
                if self._closed:
                    return None
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
            packet, self._slot = self._slot, None
            packet.dropped_before = self._drops_since_get
            self._drops_since_get = 0
            self._get_count += 1
            return packet

    # ---- stats
    @property
    def drop_count(self) -> int:
        with self._cond:
            return self._drop_count

    @property
    def put_count(self) -> int:
        with self._cond:
            return self._put_count

    @property
    def get_count(self) -> int:
        with self._cond:
            return self._get_count

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed


ReadFn = Callable[[], U8 | None]


class CaptureThread(threading.Thread):
    """Pulls frames from ``read_fn`` (returns ``None`` at end of stream) into a buffer.

    ``pace_fps`` throttles to a nominal rate - used to emulate a live feed from a file.
    Frame ids count *every* captured frame, so gaps seen by the consumer reveal drops.
    """

    def __init__(
        self,
        read_fn: ReadFn,
        buffer: LatestFrameBuffer,
        pace_fps: float | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(name="aero-capture", daemon=True)
        self._read = read_fn
        self._buffer = buffer
        self._period_ns = int(1e9 / pace_fps) if pace_fps else 0
        self._clock = clock_ns
        self._on_exit = on_exit
        self._stop_evt = threading.Event()
        self.frames_captured = 0

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        next_t = self._clock()
        try:
            while not self._stop_evt.is_set():
                if self._period_ns:
                    wait = (next_t - self._clock()) / 1e9
                    if wait > 0 and self._stop_evt.wait(wait):
                        break
                    next_t += self._period_ns
                frame = self._read()
                if frame is None:
                    break
                ts = self._clock()
                self._buffer.put(FramePacket(self.frames_captured, frame, ts, is_live=True))
                self.frames_captured += 1
        finally:
            self._buffer.close()
            if self._on_exit is not None:
                self._on_exit()


# --------------------------------------------------------------------------- OpenCV sources
def parse_source(source: str | int) -> str | int:
    """``"0"`` -> camera index 0; anything else is a path / URL."""
    if isinstance(source, int):
        return source
    return int(source) if source.strip().isdigit() else source


def is_file_source(source: str | int) -> bool:
    return isinstance(source, str) and "://" not in source and Path(source).exists()


def open_capture(source: str | int) -> cv2.VideoCapture:
    src = parse_source(source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video source: {source!r}")
    return cap


def iter_offline(source: str | int) -> Iterator[FramePacket]:
    """Lossless, deterministic iteration (evaluation / benchmarking): timestamps come from the
    stream's frame index and fps, so tracker ``dt`` is exact and independent of compute speed."""
    cap = open_capture(source)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 1e-3 else 30.0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield FramePacket(
                idx, np.asarray(frame, dtype=np.uint8), int(idx / fps * 1e9), is_live=False
            )
            idx += 1
    finally:
        cap.release()


def start_live_capture(
    source: str | int, realtime_file: bool = False
) -> tuple[LatestFrameBuffer, CaptureThread]:
    """Open ``source`` and start a capture thread feeding a drop-oldest buffer."""
    cap = open_capture(source)
    pace: float | None = None
    if realtime_file and is_file_source(source):
        fps = cap.get(cv2.CAP_PROP_FPS)
        pace = fps if fps and fps > 1e-3 else 30.0
    buffer = LatestFrameBuffer()

    def read() -> U8 | None:
        ok, frame = cap.read()
        return np.asarray(frame, dtype=np.uint8) if ok else None

    thread = CaptureThread(read, buffer, pace_fps=pace, on_exit=cap.release)
    thread.start()
    return buffer, thread
