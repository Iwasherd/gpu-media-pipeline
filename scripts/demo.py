#!/usr/bin/env python3
"""Drives one project through every gate against a running pipeline server.

It plays both roles: the admin (HTTP calls with the bearer token) and, as a
subprocess, a worker on the CPU mock backend. No GPU, no model files, no
network beyond the server.

    # terminal 1
    ADMIN_TOKEN=demo-admin-token-123456 cargo run --release --manifest-path server/Cargo.toml
    # terminal 2
    python3 scripts/demo.py --admin-token demo-admin-token-123456 --format video

Needs ffmpeg, ffprobe and Chrome or Chromium on PATH (the worker renders with
them), and uv for the worker's environment. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Api:
    def __init__(self, base: str, token: str):
        self.base = base.rstrip("/")
        self.token = token

    def call(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            f"{self.base}/api/admin{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "X-Actor": "demo",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            raise SystemExit(f"{method} {path} -> {error.code}: {error.read().decode()}") from None
        return json.loads(raw) if raw else {}


SCENES = [
    {
        "kind": "generated",
        "duration_s": 3.0,
        "prompt": "a lighthouse on a cliff at dusk, calm sea",
        "motion": "slow push in, waves moving",
    },
    {"kind": "generated", "duration_s": 3.0, "prompt": "a paper boat on still water, morning light"},
    {
        "kind": "text_card",
        "duration_s": 2.0,
        "overlay": {"template": "caption", "title": "Rendered on a mock backend", "lines": ["no GPU needed"]},
    },
]


def find_chrome() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit("Chrome or Chromium is required for text cards and the compose step")


def wait_for(api: Api, project_id: str, statuses: set[str], timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    last = ""
    while time.monotonic() < deadline:
        project = api.call("GET", f"/projects/{project_id}")
        render = project.get("render") or {}
        line = f"{project['status']:<17} queue={render.get('queue')} worker={render.get('worker', {}).get('state')}"
        if line != last:
            print(f"  {line}")
            last = line
        if project["status"] in statuses:
            return project
        if project["status"] == "cancelled":
            raise SystemExit("the project was cancelled")
        time.sleep(1.0)
    raise SystemExit(f"timed out waiting for {sorted(statuses)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--admin-token", default=os.environ.get("ADMIN_TOKEN"), required="ADMIN_TOKEN" not in os.environ)
    parser.add_argument("--format", choices=("video", "slides"), default="video")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for each stage")
    args = parser.parse_args()

    api = Api(args.server, args.admin_token)
    work = Path(tempfile.mkdtemp(prefix="pipeline-demo-"))
    worker_process: subprocess.Popen | None = None
    try:
        created = api.call("POST", "/workers", {"name": "demo-mock-worker"})
        print(f"worker {created['id']} registered (token shown once, kept in memory only)")
        config = work / "worker.toml"
        config.write_text(
            "\n".join(
                [
                    f'api_base_url = "{args.server.rstrip("/")}/api/worker"',
                    f'state_dir = "{work / "state"}"',
                    f'work_dir = "{work / "scratch"}"',
                    f'chrome = "{find_chrome()}"',
                    "claim_wait_s = 2",
                    "heartbeat_interval_s = 5",
                    "",
                    "[backend]",
                    'kind = "mock"',
                    'remote_image = "mock"',
                    "",
                ]
            )
        )
        env = {**os.environ, "MEDIA_WORKER_TOKEN": created["token"]}
        worker_log = (work / "worker.log").open("w")
        worker_process = subprocess.Popen(
            ["uv", "run", "--project", str(ROOT / "worker"), "media-worker", "run", "--config", str(config)],
            env=env,
            stdout=worker_log,
            stderr=subprocess.STDOUT,
        )

        project = api.call(
            "POST",
            "/projects",
            {"title": "Demo", "format": args.format, "keyframe_model": "local", "scenes": SCENES},
        )
        pid = project["id"]
        print(f"project {pid} created ({args.format}, {len(SCENES)} scenes)")
        api.call("POST", f"/projects/{pid}/submit", {"version": project["version"]})
        print("gate 1: submitted; waiting for keyframes")
        project = wait_for(api, pid, {"keyframes_review"}, args.timeout)

        api.call("POST", f"/projects/{pid}/approve-keyframes", {"version": project["version"]})
        print("gate 2: keyframes approved; waiting for the final render")
        project = wait_for(api, pid, {"final_review"}, args.timeout)

        media = project["final_media"] or {}
        print(f"  final media: {json.dumps({k: bool(v) for k, v in media.items() if k.endswith('_url')})}")
        api.call("POST", f"/projects/{pid}/approve-final", {"version": project["version"]})
        project = api.call("GET", f"/projects/{pid}")
        print(f"gate 3: approved; status={project['status']}")
        print("history:")
        for event in project["events"]:
            print(f"  {event['created_at']}  {event['kind']:<18} {event['summary']}")
    finally:
        if worker_process is not None:
            worker_process.terminate()
            try:
                worker_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker_process.kill()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
