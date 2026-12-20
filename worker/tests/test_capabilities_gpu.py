from __future__ import annotations

from pathlib import Path

from media_worker.capabilities import Probe, decide
from media_worker.gpu import (
    VramStatus,
    comfy_pids,
    is_comfy_process,
    listening_inodes,
    parse_compute_apps,
    parse_gpu_memory,
    vram_status,
)

FREE = VramStatus(total_mb=12227, used_mb=600, comfy_mb=0)
BUSY = VramStatus(total_mb=12227, used_mb=10842, comfy_mb=0)


def probe(**kw) -> Probe:
    base = dict(comfy_up=True, ffmpeg=True, chrome=True, vram=FREE, paused=False)
    base.update(kw)
    return Probe(**base)


def test_ready_machine_claims_everything():
    d = decide(probe(), 10000)
    assert d.claim and d.capabilities == ["comfyui", "ffmpeg", "chrome"] and d.state == "online"


def test_busy_gpu_drops_comfyui_but_keeps_claiming():
    d = decide(probe(vram=BUSY), 10000)
    assert d.claim and d.capabilities == ["ffmpeg", "chrome"] and d.state == "gpu_busy"
    assert "MiB" in d.reason


def test_comfyui_down_means_no_comfyui_capability():
    d = decide(probe(comfy_up=False, vram=None), 10000)
    assert d.claim and d.capabilities == ["ffmpeg", "chrome"] and d.state == "online"


def test_unknown_vram_does_not_block_comfyui():
    assert "comfyui" in decide(probe(vram=None), 10000).capabilities


def test_pause_and_missing_ffmpeg_stop_claiming():
    paused = decide(probe(paused=True), 10000)
    assert not paused.claim and paused.state == "paused"
    no_ffmpeg = decide(probe(ffmpeg=False), 10000)
    assert not no_ffmpeg.claim and "comfyui" not in no_ffmpeg.capabilities


def test_no_chrome_still_claims_gpu_and_ffmpeg_work():
    assert decide(probe(chrome=False), 10000).capabilities == ["comfyui", "ffmpeg"]


def test_vram_excludes_comfyui_itself():
    status = vram_status("12227, 11500\n", "4242, 11000\n999, 300\n", {4242})
    assert status == VramStatus(12227, 11500, 11000)
    assert status.others_mb == 500 and status.available_mb == 11727
    # Graphics apps missing from the compute list still count through the whole-GPU figure.
    assert vram_status("12227, 10842\n", "12223, 9632\n", set()).available_mb == 1385


def test_nvidia_smi_parsing_tolerates_na():
    assert parse_compute_apps("123, 456\n[N/A], [N/A]\n789, 12\n") == [(123, 456), (789, 12)]
    assert parse_gpu_memory("12227, 10842\n") == (12227, 10842)
    assert parse_gpu_memory("[N/A], [N/A]") is None
    assert vram_status("", "", set()) is None


PROC_NET_TCP = """  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:1FFC 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 555001 1 0000000000000000 100 0 0 10 0
   1: 0100007F:1FFC 0100007F:C350 01 00000000:00000000 00:00000000 00000000  1000        0 555002 1 0000000000000000 20 4 30 10 -1
   2: 00000000:0016 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 12345 1 0000000000000000 100 0 0 10 0
"""


def test_listening_inodes_by_port():
    assert listening_inodes(PROC_NET_TCP, 8188) == {"555001"}
    assert listening_inodes(PROC_NET_TCP, 22) == {"12345"}
    assert listening_inodes(PROC_NET_TCP, 9999) == set()


def test_comfy_process_detection():
    assert is_comfy_process("/srv/u/ai/ComfyUI/.venv/bin/python\0main.py\0--listen\0127.0.0.1\0", "/srv/u/ai/ComfyUI")
    assert is_comfy_process("python\0main.py\0", "/opt/comfyui")
    assert not is_comfy_process("python\0main.py\0", "/srv/other-app")
    assert not is_comfy_process("python\0-m\0comfy_cli\0", "/srv/u/ai/ComfyUI")


def test_comfy_pids_from_a_fake_proc_tree(tmp_path: Path):
    root = tmp_path / "proc"
    (root / "net").mkdir(parents=True)
    (root / "net" / "tcp").write_text(PROC_NET_TCP)
    (root / "net" / "tcp6").write_text("header\n")
    fd_dir = root / "4242" / "fd"
    fd_dir.mkdir(parents=True)
    (fd_dir / "3").symlink_to("socket:[555001]")
    other = root / "77" / "fd"
    other.mkdir(parents=True)
    (other / "3").symlink_to("socket:[12345]")
    assert comfy_pids(8188, root) == {4242}


def test_remote_image_is_advertised_with_a_key_even_while_the_gpu_is_busy():
    busy = decide(probe(vram=BUSY, remote=True), 10000)
    assert busy.claim and busy.state == "gpu_busy"
    assert busy.capabilities == ["ffmpeg", "chrome", "remote_image"]
    down = decide(probe(comfy_up=False, vram=None, remote=True), 10000)
    assert down.claim and down.capabilities == ["ffmpeg", "chrome", "remote_image"]
    ready = decide(probe(remote=True), 10000)
    assert ready.capabilities == ["comfyui", "ffmpeg", "chrome", "remote_image"]


def test_remote_image_needs_a_key_and_ffmpeg():
    assert "remote_image" not in decide(probe(), 10000).capabilities
    assert "remote_image" not in decide(probe(remote=True, ffmpeg=False), 10000).capabilities
