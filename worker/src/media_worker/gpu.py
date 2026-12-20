"""GPU memory and ComfyUI process detection.

VRAM "available to ComfyUI" = total - (used by everything except ComfyUI).
Whole-GPU usage comes from `--query-gpu`, so graphics apps (games) that do not
appear in `--query-compute-apps` still count; ComfyUI's own share is taken
from the compute-apps list by pid.
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VramStatus:
    total_mb: int
    used_mb: int
    comfy_mb: int

    @property
    def others_mb(self) -> int:
        return max(0, self.used_mb - self.comfy_mb)

    @property
    def available_mb(self) -> int:
        return max(0, self.total_mb - self.others_mb)


def parse_compute_apps(text: str) -> list[tuple[int, int]]:
    """`nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits` -> [(pid, MiB)]."""
    apps: list[tuple[int, int]] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            apps.append((int(parts[0]), int(float(parts[1]))))
        except ValueError:
            continue  # "[N/A]" or "[Insufficient Permissions]"
    return apps


def parse_gpu_memory(text: str) -> tuple[int, int] | None:
    """`--query-gpu=memory.total,memory.used --format=csv,noheader,nounits` -> (total, used) of GPU 0."""
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                return int(float(parts[0])), int(float(parts[1]))
            except ValueError:
                return None
    return None


def vram_status(gpu_text: str, apps_text: str, comfy_pids: set[int]) -> VramStatus | None:
    memory = parse_gpu_memory(gpu_text)
    if memory is None:
        return None
    comfy = sum(used for pid, used in parse_compute_apps(apps_text) if pid in comfy_pids)
    return VramStatus(total_mb=memory[0], used_mb=memory[1], comfy_mb=comfy)


def query_vram(nvidia_smi: str, comfy_pids: set[int]) -> VramStatus | None:
    try:
        gpu = subprocess.run(
            [nvidia_smi, "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
        apps = subprocess.run(
            [nvidia_smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("nvidia-smi failed: %s", exc.__class__.__name__)
        return None
    return vram_status(gpu, apps, comfy_pids)


# ----- ComfyUI pid ------------------------------------------------------------------------


def listening_inodes(proc_net_tcp: str, port: int) -> set[str]:
    """Socket inodes listening on `port` from /proc/net/tcp or tcp6 content."""
    inodes: set[str] = set()
    for line in proc_net_tcp.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 10:
            continue
        local, state, inode = fields[1], fields[3], fields[9]
        try:
            local_port = int(local.rsplit(":", 1)[1], 16)
        except (IndexError, ValueError):
            continue
        if state == "0A" and local_port == port and inode != "0":
            inodes.add(inode)
    return inodes


def pids_by_port(port: int, proc_root: Path = Path("/proc")) -> set[int]:
    inodes: set[str] = set()
    for name in ("tcp", "tcp6"):
        try:
            inodes |= listening_inodes((proc_root / "net" / name).read_text(), port)
        except OSError:
            continue
    if not inodes:
        return set()
    wanted = {f"socket:[{inode}]" for inode in inodes}
    pids: set[int] = set()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            for fd in (entry / "fd").iterdir():
                try:
                    if os.readlink(fd) in wanted:
                        pids.add(int(entry.name))
                        break
                except OSError:
                    continue
        except OSError:
            continue
    return pids


def is_comfy_process(cmdline: str, cwd: str) -> bool:
    """A `python main.py` whose command line or working directory mentions ComfyUI."""
    parts = cmdline.split("\0")
    runs_main = any(p == "main.py" or p.endswith("/main.py") for p in parts)
    return runs_main and ("comfy" in cmdline.lower() or "comfy" in cwd.lower())


def pids_by_cmdline(proc_root: Path = Path("/proc")) -> set[int]:
    pids: set[int] = set()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", "replace")
            if "main.py" not in cmdline:
                continue
            try:
                cwd = os.readlink(entry / "cwd")
            except OSError:
                cwd = ""
            if is_comfy_process(cmdline, cwd):
                pids.add(int(entry.name))
        except OSError:
            continue
    return pids


def comfy_pids(port: int, proc_root: Path = Path("/proc")) -> set[int]:
    """ComfyUI's pid(s): the process listening on its port, else a `main.py` inside a ComfyUI dir."""
    return pids_by_port(port, proc_root) or pids_by_cmdline(proc_root)
