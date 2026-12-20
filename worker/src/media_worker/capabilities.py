"""Capability decision (pure) and the probe that gathers its inputs."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from urllib.parse import urlsplit

from .gpu import VramStatus, comfy_pids, query_vram

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Probe:
    comfy_up: bool
    ffmpeg: bool
    chrome: bool
    vram: VramStatus | None
    paused: bool
    remote: bool = False  # a remote image API is configured (a key, or the mock backend)


@dataclass(frozen=True)
class Decision:
    claim: bool
    capabilities: list[str]
    state: str  # online | paused | gpu_busy
    reason: str = ""


def decide(probe: Probe, min_free_vram_mb: int) -> Decision:
    """What to advertise and whether to claim.

    - `comfyui` only while ComfyUI answers and enough VRAM is free of other
      processes; otherwise the worker still claims template/ffmpeg work and
      reports `gpu_busy`.
    - `remote_image` (keyframes from a remote image API over HTTP) whenever a key is
      configured, independent of ComfyUI and VRAM, so remote keyframes still run
      while the GPU is busy.
    - Every task needs ffmpeg, so without it nothing is claimed.
    - A pause file stops claiming altogether.
    """
    vram_ok = probe.vram is None or probe.vram.available_mb >= min_free_vram_mb
    gpu_ok = probe.comfy_up and vram_ok
    caps: list[str] = []
    if gpu_ok and probe.ffmpeg:
        caps.append("comfyui")
    if probe.ffmpeg:
        caps.append("ffmpeg")
    if probe.chrome:
        caps.append("chrome")
    if probe.remote and probe.ffmpeg:
        caps.append("remote_image")
    gpu_busy = probe.comfy_up and not vram_ok
    if probe.paused:
        return Decision(claim=False, capabilities=caps, state="paused", reason="pause file present")
    if not probe.ffmpeg:
        return Decision(claim=False, capabilities=caps, state="gpu_busy" if gpu_busy else "online", reason="ffmpeg missing")
    reason = ""
    if gpu_busy:
        reason = f"only {probe.vram.available_mb} MiB VRAM available (< {min_free_vram_mb})"
    elif not probe.comfy_up:
        reason = "ComfyUI not reachable"
    return Decision(claim=True, capabilities=caps, state="gpu_busy" if gpu_busy else "online", reason=reason)


def executable(path_or_name: str) -> bool:
    if os.path.sep in path_or_name:
        return os.path.isfile(path_or_name) and os.access(path_or_name, os.X_OK)
    return shutil.which(path_or_name) is not None


class Prober:
    """Collects a `Probe` from the machine (ComfyUI, binaries, VRAM, pause file)."""

    def __init__(self, config, comfy):
        self._config = config
        self._comfy = comfy
        self._port = urlsplit(config.comfyui_url).port or 8188

    def probe(self) -> Probe:
        cfg = self._config
        paused = cfg.pause_file.exists()
        comfy_up = self._comfy.system_stats() is not None
        vram = None
        if comfy_up and cfg.backend.kind != "mock":  # the mock backend never touches the GPU
            vram = query_vram(cfg.nvidia_smi, comfy_pids(self._port))
        return Probe(
            comfy_up=comfy_up,
            ffmpeg=executable(cfg.ffmpeg) and executable(cfg.ffprobe),
            chrome=executable(cfg.chrome),
            vram=vram,
            paused=paused,
            remote=bool(cfg.remote_image_key) or cfg.backend.remote_image == "mock",
        )
