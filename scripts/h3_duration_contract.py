"""Explicit user-duration planning for the native 24-FPS H3 timeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


H3_FPS = 24


@dataclass(frozen=True)
class DurationPlan:
    requested_duration_seconds: float
    fps: int
    requested_frame_count: int
    h3_frame_count: int
    output_duration_seconds: float
    h3_duration_seconds: float
    h3_audio_duration_seconds: float
    tail_padding_frames: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def align_h3_frame_count(frame_count: int) -> int:
    """Return the smallest H3-valid frame count, 17*k + 5."""
    frame_count = max(5, int(frame_count))
    return frame_count + (5 - frame_count % 17) % 17


def _round_frame_count(duration_seconds: float, fps: int) -> int:
    # Explicit half-up rounding avoids Python's banker rounding at .5 frames.
    return max(1, math.floor(duration_seconds * fps + 0.5))


def plan_duration(duration_seconds: float, fps: int = H3_FPS) -> DurationPlan:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError(f"duration must be a finite positive number, got {duration_seconds!r}")
    if fps != H3_FPS:
        raise ValueError(
            f"arbitrary-duration H3 planning is defined for the native {H3_FPS}-FPS timeline, "
            f"not {fps} FPS"
        )

    requested_frames = _round_frame_count(duration_seconds, fps)
    h3_frames = align_h3_frame_count(requested_frames)
    h3_audio_frames = round((h3_frames / fps) * 40)
    return DurationPlan(
        requested_duration_seconds=float(duration_seconds),
        fps=fps,
        requested_frame_count=requested_frames,
        h3_frame_count=h3_frames,
        output_duration_seconds=requested_frames / fps,
        h3_duration_seconds=h3_frames / fps,
        h3_audio_duration_seconds=h3_audio_frames / 40.0,
        tail_padding_frames=h3_frames - requested_frames,
    )
