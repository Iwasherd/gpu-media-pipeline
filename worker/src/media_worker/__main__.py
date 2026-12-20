"""Command line: `run` (the service), `check` (environment probe), `render-local` (one step on local files)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .backends import build_adapters, build_comfy
from .capabilities import Prober, decide, executable
from .client import PipelineClient
from .config import REMOTE_IMAGE_KEY_ENV, BackendConfig, Config, ConfigError, config_from_dict, load_config
from .errors import ApiError, StepError, TransientError, Unauthorized
from .loop import Worker
from .protocol import InvalidTask, expected_outputs, output_file_name, parse_task_input
from .steps import NullReporter, StepContext, run_step

log = logging.getLogger("media_worker")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # httpx logs full URLs (presigned query strings) at INFO: keep it quiet.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _adapters(config: Config):
    return build_adapters(config, user_agent=f"media-worker/{__version__}")


# ----- run ----------------------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.work_dir.mkdir(parents=True, exist_ok=True)
    client = PipelineClient(
        config.api_base_url, config.token, timeout_s=config.request_timeout_s, max_retries=config.max_retries,
        user_agent=f"media-worker/{__version__}",
    )
    comfy, chrome, remote = _adapters(config)
    worker = Worker(config, client, Prober(config, comfy), comfy=comfy, chrome=chrome, remote=remote)

    def on_signal(signum: int, _frame: Any) -> None:
        log.info("received %s: finishing up", signal.Signals(signum).name)
        worker.request_stop()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        worker.run_forever()
    finally:
        client.close()
        comfy.close()
        if remote is not None:
            remote.close()
    return 0


# ----- check --------------------------------------------------------------------------------------


def _model_files(config: Config) -> dict[str, list[str]]:
    m = config.models
    files = {
        "diffusion_models": [m.zimage_unet],
        "unet": [m.wan_high, m.wan_low, m.qwen_edit_unet, m.qwen_image_unet],
        "text_encoders": [m.zimage_clip, m.wan_clip, m.qwen_edit_clip],
        "vae": [m.zimage_vae, m.wan_vae, m.qwen_edit_vae],
        "loras": [m.qwen_edit_lora, m.qwen_image_lora] + ([m.wan_lora_high, m.wan_lora_low] if m.wan_lightning else []),
    }
    return files


def _find_model(models_dir: Path, name: str) -> bool:
    return any(models_dir.rglob(name))


def cmd_check(args: argparse.Namespace) -> int:
    config = load_config(args.config, require_token=args.ping_api)
    comfy = build_comfy(config)
    ok = True
    print(f"media-worker {__version__} (backend: {config.backend.kind}, remote image: {config.backend.remote_image})")
    print(f"api_base_url: {config.api_base_url}")
    print(f"token: {'set' if config.token else 'not set'}")
    print(f"remote api key: {'set' if config.remote_image_key else 'not set (no remote_image capability)'}")
    print(f"remote image model: {config.models.remote_image_model} (quality {config.models.remote_image_quality}, "
          f"{config.remote_image_base_url})")
    for label, binary in (("ffmpeg", config.ffmpeg), ("ffprobe", config.ffprobe), ("chrome", config.chrome), ("nvidia-smi", config.nvidia_smi)):
        found = executable(binary)
        print(f"{label}: {'ok' if found else 'MISSING'} ({binary})")
        ok &= found or label == "nvidia-smi"
    probe = Prober(config, comfy).probe()
    print(f"comfyui: {'up' if probe.comfy_up else 'down'} ({config.comfyui_url})")
    if probe.vram is not None:
        v = probe.vram
        print(f"vram: total {v.total_mb} MiB, used {v.used_mb} MiB, comfyui {v.comfy_mb} MiB, available to comfyui {v.available_mb} MiB")
    print(f"pause file: {'present' if probe.paused else 'absent'} ({config.pause_file})")
    decision = decide(probe, config.min_free_vram_mb)
    print(f"decision: claim={decision.claim} capabilities={decision.capabilities} state={decision.state}"
          + (f" ({decision.reason})" if decision.reason else ""))
    if config.comfyui_dir is not None and config.backend.kind != "mock":
        models_dir = config.comfyui_dir / "models"
        for _folder, names in _model_files(config).items():
            for name in names:
                found = _find_model(models_dir, name)
                print(f"model {name}: {'ok' if found else 'MISSING'}")
                ok &= found
        rife = list((config.comfyui_dir / "custom_nodes").glob(f"*Frame-Interpolation*/ckpts/rife/{config.models.rife_ckpt}"))
        print(f"rife checkpoint {config.models.rife_ckpt}: {'ok' if rife else 'not downloaded yet (fetched on first use)'}")
        for node in ("ComfyUI-GGUF", "ComfyUI-Frame-Interpolation"):
            present = (config.comfyui_dir / "custom_nodes" / node).is_dir()
            print(f"custom node {node}: {'ok' if present else 'MISSING'}")
            ok &= present
    if args.ping_api:
        client = PipelineClient(config.api_base_url, config.token, timeout_s=config.request_timeout_s, max_retries=1)
        try:
            client.heartbeat(decision.capabilities, __version__, decision.state)
            print("api heartbeat: ok")
        except Unauthorized:
            print("api heartbeat: 401 unauthorized (check the token)")
            ok = False
        except (ApiError, TransientError) as exc:
            print(f"api heartbeat: failed ({exc})")
            ok = False
        finally:
            client.close()
    comfy.close()
    return 0 if ok else 1


# ----- render-local ---------------------------------------------------------------------------------


def _parse_inputs(values: list[str]) -> dict[str, Path]:
    inputs: dict[str, Path] = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--input expects name=path, got {value!r}")
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"input {name}: no such file {p}")
        inputs[name] = p
    return inputs


def _local_config(path: str | None, mock: bool = False) -> Config:
    if path:
        config = load_config(path, require_token=False)
        if mock:
            config = config.with_overrides(backend=BackendConfig(kind="mock", remote_image="mock"))
        return config
    env = {REMOTE_IMAGE_KEY_ENV: os.environ[REMOTE_IMAGE_KEY_ENV]} if os.environ.get(REMOTE_IMAGE_KEY_ENV) else {}
    raw: dict[str, Any] = {"api_base_url": "http://localhost"}
    if mock:
        raw["backend"] = {"kind": "mock", "remote_image": "mock"}
    return config_from_dict(raw, env=env, require_token=False)


def cmd_render_local(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.task).read_text(encoding="utf-8"))
    kind = args.kind or raw.get("kind")
    task_input_raw = raw.get("input", raw) if isinstance(raw, dict) else raw
    if kind is None:
        raise SystemExit("task kind unknown: pass --kind or a JSON object with \"kind\" and \"input\"")
    task_input = parse_task_input(kind, task_input_raw)
    config = _local_config(args.config, args.mock)
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / ".work"
    work_dir.mkdir(parents=True, exist_ok=True)
    comfy, chrome, remote = _adapters(config)
    reporter = NullReporter(echo=lambda line: print(line, flush=True))
    ctx = StepContext(
        task_id=f"local-{int(time.time())}", task_input=task_input, inputs=_parse_inputs(args.input or []),
        work_dir=work_dir, config=config, reporter=reporter, comfy=comfy, chrome=chrome, remote=remote,
        attempt=int(raw.get("attempt", 1)) if isinstance(raw, dict) else 1,
    )
    started = time.monotonic()
    try:
        result = run_step(ctx)
    except (StepError, InvalidTask) as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1
    finally:
        comfy.close()
        if remote is not None:
            remote.close()
    written = {}
    for name in expected_outputs(task_input):
        src = result.files.get(name)
        if src is None:
            print(f"missing output {name}", file=sys.stderr)
            return 1
        dest = out_dir / output_file_name(name)
        shutil.copyfile(src, dest)
        written[name] = str(dest)
    if not args.keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)
    print(json.dumps({"outputs": written, "meta": {**result.meta, "render_s": round(time.monotonic() - started, 1)}}, indent=2))
    return 0


# ----- entry ----------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="media-worker", description="GPU media render worker")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="claim and render tasks until stopped")
    run.add_argument("--config", required=True)
    run.set_defaults(func=cmd_run)

    check = sub.add_parser("check", help="probe binaries, ComfyUI, VRAM and model files")
    check.add_argument("--config", required=True)
    check.add_argument("--ping-api", action="store_true", help="also send one idle heartbeat with the token")
    check.set_defaults(func=cmd_check)

    local = sub.add_parser("render-local", help="run one step on local files (no pipeline server)")
    local.add_argument("task", help="JSON file: {\"kind\", \"input\": TaskInput} or a bare TaskInput with --kind")
    local.add_argument("--kind", choices=["keyframe", "clip", "compose"])
    local.add_argument("--input", action="append", metavar="NAME=PATH", help="input file, e.g. keyframe=kf.png or clip:<scene_id>=a.mp4")
    local.add_argument("--out", required=True, help="output directory")
    local.add_argument("--config", help="worker config (token not needed)")
    local.add_argument("--mock", action="store_true", help="use the CPU mock backends (no ComfyUI, no remote API)")
    local.add_argument("--keep-work", action="store_true")
    local.set_defaults(func=cmd_render_local)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except InvalidTask as exc:
        print(f"invalid task: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
