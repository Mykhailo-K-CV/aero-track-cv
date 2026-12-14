"""HUD overlay: boxes, track ids, trajectory tails, forecast vectors, yaw/pitch, latency panel."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from aero_track.domain.types import U8, TrackState, TrackStatus
from aero_track.runtime.profiler import TOTAL, StageStats

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_PANEL_STAGES = ("gmc", "plan", "detect", "fuse", "track", "geometry", "viz", TOTAL)


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Stable, well-separated BGR colour per id (golden-ratio hue walk)."""
    h = (track_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def put_text(
    img: U8, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float = 0.5
) -> None:
    """Outlined (black halo) text, readable on any background."""
    cv2.putText(img, text, org, _FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, _FONT, scale, color, 1, cv2.LINE_AA)


_text = put_text  # backwards-compatible private alias


def draw_dashed_rect(
    img: U8,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash: int = 6,
) -> None:
    """Dashed rectangle (used for coasting tracks and missed GT objects)."""
    x1, y1 = pt1
    x2, y2 = pt2
    for (a, b), (c, d) in (
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ):
        n = max(abs(c - a), abs(d - b)) // dash
        m = max(n, 1)
        for k in range(0, m, 2):
            p = (a + (c - a) * k // m, b + (d - b) * k // m)
            q = (a + (c - a) * (k + 1) // m, b + (d - b) * (k + 1) // m)
            cv2.line(img, p, q, color, thickness, cv2.LINE_AA)


def draw_tracks(
    img: U8, tracks: list[TrackState], draw_tail: bool = True, draw_forecast: bool = True
) -> None:
    for t in tracks:
        col = color_for_id(t.track_id)
        x1, y1, x2, y2 = (round(float(v)) for v in t.box)
        coasting = t.status == TrackStatus.LOST or t.time_since_update > 0
        if coasting:  # dashed look for predicted-only boxes
            draw_dashed_rect(img, (x1, y1), (x2, y2), col, 1)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)

        if draw_tail and len(t.tail) > 1:
            cv2.polylines(
                img,
                [np.round(t.tail).astype(np.int32).reshape(-1, 1, 2)],
                False,
                col,
                1,
                cv2.LINE_AA,
            )

        cx, cy = t.center
        if draw_forecast and len(t.forecast_centers):
            pts = np.round(t.forecast_centers).astype(int)
            cv2.arrowedLine(
                img,
                (round(cx), round(cy)),
                (int(pts[-1, 0]), int(pts[-1, 1])),
                col,
                1,
                cv2.LINE_AA,
                tipLength=0.2,
            )
            for p in pts[: -1 : max(1, len(pts) // 5)]:
                cv2.circle(img, (int(p[0]), int(p[1])), 2, col, -1, cv2.LINE_AA)

        label = f"#{t.track_id}"
        if np.isfinite(t.yaw_deg) and np.isfinite(t.pitch_deg):
            label += f" Y{t.yaw_deg:+.1f} P{t.pitch_deg:+.1f}"
        _text(img, label, (x1, max(12, y1 - 4)), col, 0.45)


def draw_crosshair(img: U8) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(img, (cx - 12, cy), (cx + 12, cy), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 12), (cx, cy + 12), (255, 255, 255), 1, cv2.LINE_AA)


def draw_latency_panel(img: U8, stats: dict[str, StageStats], fps: float, extra: str = "") -> None:
    rows = [(k, stats[k]) for k in _PANEL_STAGES if k in stats]
    lines = [f"FPS {fps:5.1f}  {extra}".rstrip(), "stage      mean   p95 (ms)"]
    lines += [f"{k:<9} {s.mean_ms:6.1f} {s.p95_ms:6.1f}" for k, s in rows]
    pad, lh = 6, 16
    box_w = 230
    box_h = pad * 2 + lh * len(lines)
    roi = img[0:box_h, 0:box_w]
    if roi.size:
        dark = np.zeros_like(roi)
        cv2.addWeighted(dark, 0.55, roi, 0.45, 0, dst=roi)
    for i, line in enumerate(lines):
        cv2.putText(
            img,
            line,
            (pad, pad + lh * (i + 1) - 4),
            cv2.FONT_HERSHEY_PLAIN,
            1.0,
            (80, 255, 80),
            1,
            cv2.LINE_AA,
        )


def draw_angle_hud(img: U8, tracks: list[TrackState]) -> None:
    """Bottom-left readout for the track nearest the boresight (the likely gimbal target)."""
    h, w = img.shape[:2]
    cand = [t for t in tracks if np.isfinite(t.yaw_deg)]
    if not cand:
        _text(img, "NO TARGET", (10, h - 12), (0, 0, 255), 0.6)
        return
    t = min(cand, key=lambda k: (k.center[0] - w / 2) ** 2 + (k.center[1] - h / 2) ** 2)
    _text(
        img,
        f"TGT #{t.track_id}  yaw {t.yaw_deg:+6.2f} deg  pitch {t.pitch_deg:+6.2f} deg",
        (10, h - 12),
        (0, 255, 255),
        0.6,
    )
    if len(t.forecast_yaw_deg):
        n = len(t.forecast_yaw_deg)
        _text(
            img,
            f"+{n}f: yaw {t.forecast_yaw_deg[-1]:+6.2f}  pitch {t.forecast_pitch_deg[-1]:+6.2f}",
            (10, h - 34),
            (0, 200, 255),
            0.5,
        )


def draw_frame(
    img: U8,
    tracks: list[TrackState],
    stats: dict[str, StageStats] | None = None,
    fps: float = 0.0,
    *,
    hud: bool = True,
    draw_tail: bool = True,
    draw_forecast: bool = True,
    extra: str = "",
) -> U8:
    """Annotate ``img`` in place and return it."""
    draw_tracks(img, tracks, draw_tail, draw_forecast)
    if hud:
        draw_crosshair(img)
        draw_angle_hud(img, tracks)
        if stats:
            draw_latency_panel(img, stats, fps, extra)
    return img
