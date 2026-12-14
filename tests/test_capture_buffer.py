import threading
import time

import numpy as np

from aero_track.domain.types import FramePacket
from aero_track.runtime.capture import CaptureThread, LatestFrameBuffer


def pkt(i: int) -> FramePacket:
    return FramePacket(i, np.zeros((2, 2, 3), np.uint8), capture_ts_ns=i)


def test_put_never_blocks_and_drops_oldest() -> None:
    buf = LatestFrameBuffer()
    t0 = time.perf_counter()
    results = [buf.put(pkt(i)) for i in range(1000)]  # no consumer at all
    assert time.perf_counter() - t0 < 0.5
    assert results[0] is False and all(results[1:])
    assert buf.drop_count == 999 and buf.put_count == 1000
    got = buf.get(timeout=0.1)
    assert got is not None and got.frame_id == 999  # newest wins
    assert got.dropped_before == 999
    assert buf.get(timeout=0.01) is None  # slot consumed


def test_dropped_before_resets_per_get() -> None:
    buf = LatestFrameBuffer()
    buf.put(pkt(0))
    buf.put(pkt(1))
    first = buf.get(0.1)
    assert first is not None and first.dropped_before == 1
    buf.put(pkt(2))
    second = buf.get(0.1)
    assert second is not None and second.dropped_before == 0
    assert buf.drop_count == 1 and buf.get_count == 2


def test_get_blocks_until_put_and_times_out() -> None:
    buf = LatestFrameBuffer()
    assert buf.get(timeout=0.05) is None
    out: list[FramePacket | None] = []
    th = threading.Thread(target=lambda: out.append(buf.get(timeout=2.0)))
    th.start()
    time.sleep(0.05)
    buf.put(pkt(7))
    th.join(2.0)
    assert out and out[0] is not None and out[0].frame_id == 7


def test_close_wakes_consumer_and_drains_pending() -> None:
    buf = LatestFrameBuffer()
    res: list[object] = []
    th = threading.Thread(target=lambda: res.append(buf.get(timeout=5.0)))
    th.start()
    time.sleep(0.05)
    buf.close()
    th.join(2.0)
    assert res == [None]
    buf2 = LatestFrameBuffer()
    buf2.put(pkt(1))
    buf2.close()
    assert buf2.put(pkt(2)) is False  # ignored after close
    last = buf2.get(0.1)
    assert last is not None and last.frame_id == 1
    assert buf2.get(0.1) is None


def test_fast_producer_slow_consumer_always_gets_latest() -> None:
    """The failure mode of Queue(maxsize=1)+blocking put: consumer lags and sees stale frames."""
    n = 200
    frame_no = iter(range(n))

    def read() -> np.ndarray | None:
        i = next(frame_no, None)
        if i is None:
            return None
        time.sleep(0.001)  # ~1 kHz producer
        return np.full((2, 2, 3), i % 255, np.uint8)

    buf = LatestFrameBuffer()
    cap = CaptureThread(read, buf)
    cap.start()
    seen: list[FramePacket] = []
    while True:
        p = buf.get(timeout=1.0)
        if p is None:
            break
        seen.append(p)
        time.sleep(0.01)  # consumer ~10x slower than producer
    cap.join(2.0)

    ids = [p.frame_id for p in seen]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)  # strictly increasing, no stale replays
    assert ids[-1] == n - 1  # the final frame is never lost
    assert len(seen) < n and buf.drop_count > 0
    # accounting: every captured frame was either consumed or dropped
    assert len(seen) + buf.drop_count == n
    assert sum(p.dropped_before for p in seen) == buf.drop_count
    # latency of what the consumer sees stays bounded: frame ids jump ahead instead of lagging
    gaps = np.diff(ids)
    assert gaps.max() > 1
    assert all(p.is_live for p in seen)


def test_capture_thread_stop_and_pacing() -> None:
    frames = (np.zeros((2, 2, 3), np.uint8) for _ in range(10_000))
    buf = LatestFrameBuffer()
    cap = CaptureThread(lambda: next(frames, None), buf, pace_fps=200.0)
    t0 = time.perf_counter()
    cap.start()
    time.sleep(0.1)
    cap.stop()
    cap.join(2.0)
    elapsed = time.perf_counter() - t0
    assert not cap.is_alive() and buf.closed
    assert 5 <= cap.frames_captured <= int(elapsed * 200) + 15  # paced, not a 10k hot loop
    assert elapsed < 1.0


def test_timestamps_are_monotonic() -> None:
    n = 20
    src = iter(range(n))
    buf = LatestFrameBuffer()
    cap = CaptureThread(
        lambda: np.zeros((1, 1, 3), np.uint8) if next(src, None) is not None else None, buf
    )
    cap.start()
    ts = []
    while (p := buf.get(1.0)) is not None:
        ts.append(p.capture_ts_ns)
    assert ts == sorted(ts)
    assert ts[0] > 0
