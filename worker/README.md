# media-worker

The GPU worker of the media pipeline. It claims render tasks from the pipeline server over HTTP, renders them on one
machine (ComfyUI for images and video, ffmpeg, headless Chrome), uploads the results to presigned URLs and reports the
outcome. It never talks to a database or an object store directly.

The wire contract (claim, heartbeat, complete, fail, task input/output shapes) is in
[`../docs/worker-protocol.md`](../docs/worker-protocol.md). This file covers running and testing the worker.

## What it renders

| Task kind  | Output                                                                     | Needs                                                                                                           |
|------------|----------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| `keyframe` | `keyframe` (PNG)                                                           | `comfyui` (generated, local model), `remote_image` (remote model or a reference image), `chrome` (card scenes) |
| `clip`     | `clip` (MP4, silent)                                                       | `comfyui` (generated), `ffmpeg` only (image cards: Ken Burns / hold)                                            |
| `compose`  | `video`, `video_silent`, `poster`, or one `slide:<scene id>` PNG per scene | `ffmpeg`, `chrome`                                                                                              |

Scene kinds: `generated`, `device_screen` (a chroma-green device screen is tracked and replaced by an uploaded
image), `image_card`, `end_card`, `text_card`. Project formats: `video`, `slides`.

## How it behaves

- **Lease and heartbeat.** A background thread heartbeats the task lease. A `409`/`404` means the lease is gone: the
  worker stops at the next checkpoint and discards its work without reporting.
- **GPU busy.** `comfyui` is advertised only while ComfyUI answers and at least `min_free_vram_mb` of VRAM is free of
  processes other than ComfyUI. Otherwise the worker still claims `ffmpeg`, `chrome` and `remote_image` work and
  reports the state `gpu_busy`.
- **Pause.** Create the file `<state_dir>/pause` to stop claiming. Delete it to resume.
- **Retries.** Failures are classified as retryable (ComfyUI or network trouble, SIGTERM, lease timeouts) or final
  (invalid task, bad input). Seeds are derived from the task seed and the attempt, so a retry is reproducible.
- **Bounded reports.** Stage text is capped at 80 characters, errors at 2000 and completion meta at 4 KiB.
- **Capabilities.** `comfyui`, `ffmpeg`, `chrome`, `remote_image`. `remote_image` needs an API key (or the mock
  backend) and does not depend on the GPU.

## Install

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), ffmpeg and ffprobe, Chrome or Chromium. For real
rendering also ComfyUI with the models named in `deploy/worker.example.toml` and an NVIDIA GPU.

```sh
cd worker
uv sync
uv run media-worker --version
```

## Configure

Copy `deploy/worker.example.toml` to `~/.config/media-worker/worker.toml` (mode 600) and edit it. The worker token
(`<worker id>.<secret>`, shown once when the worker is created on the server) is read from `$MEDIA_WORKER_TOKEN`, the
`token` key or a `token_file`. The remote image key comes from `$MEDIA_WORKER_REMOTE_IMAGE_KEY` or
`remote_image_key_file`; it is never accepted inline in the config.

Requests use `Authorization: Worker <id>.<secret>` against `api_base_url` (for example
`https://pipeline.example.com/api/worker`).

```sh
uv run media-worker check --config ~/.config/media-worker/worker.toml            # binaries, ComfyUI, VRAM, models
uv run media-worker check --config ~/.config/media-worker/worker.toml --ping-api # plus one heartbeat with the token
uv run media-worker run   --config ~/.config/media-worker/worker.toml            # claim and render until stopped
```

`deploy/media-worker.service` and `deploy/comfyui.service` are example systemd user units. On SIGTERM the worker
aborts the running task at the next checkpoint, reports it as a retryable failure and exits.

## Mock backend (no GPU)

`[backend] kind = "mock"` replaces ComfyUI with a deterministic CPU renderer, and `remote_image = "mock"` replaces the
remote image API. The steps run unchanged: the mock reads size, prompt, seed and frame count out of the same ComfyUI
graphs the real client would submit and returns a seeded gradient with the prompt hash drawn on it. A prompt that asks
for a chroma-green device screen gets a flat green rectangle, so screen detection and tracking work on mock output.
The mock backend advertises all four capabilities and never calls `nvidia-smi`.

```toml
api_base_url = "http://localhost:8080/api/worker"

[backend]
kind = "mock"
remote_image = "mock"
```

Render one step locally, without a server:

```sh
uv run media-worker render-local task.json --out out/ --mock
uv run media-worker render-local clip-task.json --out out/ --mock --input keyframe=kf.png
```

`task.json` is `{"kind": "keyframe", "input": {...}}` where `input` has the task input shape from the protocol
document. Outputs are written to `--out` under the standard file names (`keyframe.png`, `clip.mp4`, `video.mp4`,
`video-silent.mp4`, `poster.jpg`, `slide-<id>.png`).

## Tests

```sh
uv run pytest                 # everything; tests that need ffmpeg and Chrome skip themselves when they are missing
uv run pytest -m "not media"  # pure unit tests only
uv run pytest -m media        # real ffmpeg / headless Chrome on synthetic inputs
uv run ruff check
```

No GPU, ComfyUI, network or API key is needed. The end-to-end tests in `tests/test_mock_backend.py` run
`Worker.run_once` against an in-memory pipeline API and the mock backend for keyframe, clip (generated and image
card) and compose (video and slides) tasks.

## Layout

```
src/media_worker/
  protocol.py      wire types, parsing, expected outputs, capability table
  config.py        TOML + environment configuration
  client.py        HTTP client for the pipeline API (retries, presigned transfers)
  loop.py          claim loop, lease thread, failure classification
  capabilities.py  capability decision and probe;  gpu.py: VRAM accounting
  comfy.py graphs.py   ComfyUI client and workflow graphs (Qwen-Image / Z-Image, Wan 2.2 I2V, RIFE)
  remote_image.py  remote image API client
  mock.py backends.py  CPU mock backends and the adapter factory
  steps/           keyframe, clip, compose
  screen_replace.py editplan.py imaging.py media.py chrome.py templates/
```
