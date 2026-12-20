"""Frame math (pure): Wan lengths (4n+1), RIFE output counts, target clip frames."""

from __future__ import annotations

import math
from dataclasses import dataclass


def frame_count(duration_s: float, fps: int | float) -> int:
    """Frames of a clip of `duration_s` at `fps` (at least one)."""
    return max(1, int(round(duration_s * fps)))


def is_4n1(n: int) -> bool:
    return n >= 1 and (n - 1) % 4 == 0


def ceil_4n1(n: int) -> int:
    """Smallest 4k+1 >= n (Wan's VAE packs 4 frames per latent plus the first frame)."""
    if n <= 1:
        return 1
    return 4 * math.ceil((n - 1) / 4) + 1


def floor_4n1(n: int) -> int:
    if n <= 1:
        return 1
    return 4 * ((n - 1) // 4) + 1


def rife_output_frames(frames: int, multiplier: int) -> int:
    """ComfyUI-Frame-Interpolation inserts (multiplier-1) frames between each pair: (n-1)*m+1."""
    if multiplier <= 1:
        return frames
    return (frames - 1) * multiplier + 1


@dataclass(frozen=True)
class WanPlan:
    length: int  # frames Wan generates (4n+1)
    interpolated_frames: int  # after RIFE
    playback_fps: float  # rate at which the (interpolated) frames are laid out before fps conversion
    target_frames: int  # frames of the final clip at out_fps
    stretch: float  # >1 slows the footage down when Wan's maximum length is too short

    @property
    def natural_duration_s(self) -> float:
        return self.interpolated_frames / self.playback_fps


def plan_wan_clip(
    duration_s: float,
    *,
    out_fps: int = 30,
    src_fps: int = 16,
    rife_multiplier: int = 2,
    max_frames: int = 81,
    min_frames: int = 5,
) -> WanPlan:
    """How many frames Wan must generate so the clip lasts `duration_s` at `out_fps`.

    With RIFE x2 the 16 fps frames are doubled and laid out at `out_fps` (the
    ~6 % slow-down trick: 32 -> 30 fps, no judder). Without RIFE they
    play at `src_fps` and ffmpeg's fps filter duplicates frames. When even
    `max_frames` is too short, the footage is slowed down (`stretch`) to fit.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if not is_4n1(max_frames):
        raise ValueError("max_frames must be 4n+1")
    multiplier = max(1, rife_multiplier)
    playback = float(out_fps if multiplier > 1 else src_fps)
    target = frame_count(duration_s, out_fps)
    needed_out = math.ceil(duration_s * playback - 1e-9)
    # Invert (n-1)*m+1 >= needed_out.
    n = math.ceil((needed_out - 1) / multiplier) + 1 if multiplier > 1 else needed_out
    length = min(max_frames, max(ceil_4n1(n), ceil_4n1(min_frames)))
    interpolated = rife_output_frames(length, multiplier)
    natural = interpolated / playback
    stretch = max(1.0, duration_s / natural)
    return WanPlan(length=length, interpolated_frames=interpolated, playback_fps=playback, target_frames=target, stretch=stretch)
