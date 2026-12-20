# gpu-media-pipeline

A job server and a GPU worker that turn a short scene list into a finished
video or slide set, with a human approval gate between the expensive stages.

The interesting part is not the rendering; it is the **contract between a
server that owns state and a worker that owns a GPU** that may be shared with
other programs, and what makes that contract safe: leased task claims with
`FOR UPDATE SKIP LOCKED`, capability routing, fenced and idempotent results,
bounded retries, and optimistic concurrency for the reviewers.

- **Server** (`server/`, Rust, axum, sqlx): layered (domain, application,
  infrastructure, interface), a pure planning aggregate, a Postgres-backed
  leased queue, presigned object storage (S3-compatible or local disk), and an
  in-memory mode that needs nothing installed.
- **Worker** (`worker/`, Python 3.12, uv): claims tasks over HTTP, renders them
  with ComfyUI (images, image-to-video), ffmpeg and headless Chrome, uploads to
  presigned URLs. It runs on a **CPU mock backend** with no GPU, no model files
  and no network, which is what the tests and the demo use.

## How it works

```mermaid
flowchart LR
    Admin([Admin client]) -->|"/api/admin  bearer token"| API
    subgraph Server["server (Rust)"]
        API[HTTP interface] --> App[Use cases]
        App --> Domain["Domain: Board aggregate,<br/>state machine, queue rules"]
        App -->|ports| DB[("Postgres / in-memory")]
        App -->|ports| Obj[("Object store<br/>S3 / local disk")]
    end
    Worker["Worker (Python)<br/>ComfyUI, ffmpeg, Chrome"] -->|"/api/worker<br/>claim, heartbeat, complete, fail"| API
    Worker <-->|presigned GET/PUT| Obj
    Admin <-->|presigned GET/PUT| Obj
```

A project is 1 to 12 **scenes** (`generated`, `device_screen`, `image_card`,
`end_card`, `text_card`). It moves through three admin gates:

```mermaid
stateDiagram-v2
    [*] --> draft
    draft --> keyframes: submit (gate 1)
    keyframes --> keyframes_review: all keyframes settled
    keyframes_review --> keyframes: regenerate one
    keyframes_review --> rendering: approve keyframes (gate 2)
    rendering --> final_review: compose done
    final_review --> rendering: edit / re-render a clip
    final_review --> ready: approve final (gate 3)
    final_review --> keyframes_review: reject final
```

Submitting queues one **keyframe** task per scene. Approving the keyframes
queues one **clip** per scene (video) or the **compose** (slides). When the
last clip lands, the compose queues itself and produces the video, a silent
cut and a poster.

One task, end to end:

```mermaid
sequenceDiagram
    participant A as Admin
    participant S as Server
    participant P as Postgres
    participant W as Worker
    participant O as Object store
    A->>S: submit project (version 1)
    S->>P: lock project row, plan tasks, commit
    W->>S: POST /claim {capabilities, state, wait_s}
    S->>P: UPDATE ... FOR UPDATE SKIP LOCKED (lease 180 s)
    S-->>W: task + presigned input GETs + presigned output PUTs
    loop every 30 s while rendering
        W->>S: POST /tasks/{id}/heartbeat {progress, stage_code}
        S-->>W: lease extended (409 lease_lost if taken away)
    end
    W->>O: PUT outputs (keys are per attempt)
    W->>S: POST /tasks/{id}/complete {outputs, meta}
    S->>O: HEAD each output
    S->>P: lock project row, mark done, advance the project
    A->>S: GET project (progress, previews)
```

## Design decisions and trade-offs

- **Planning is a pure function; persistence is one transaction.** All render
  behaviour lives in the `Board` aggregate. The repository's `transact` locks
  the project row, runs the pure plan and writes everything at once. The
  rules are unit-tested with no database; atomicity is tested against a real
  one.
- **Leases instead of a sweeper.** An expired lease is simply claimable again,
  so there is no background job to run or fail over. The cost is that a task
  whose last attempt expired is failed lazily, on the next claim.
- **Idempotent, fenced results.** Output keys include the attempt, completing
  twice is a no-op, and a result from a task that was superseded or taken over
  is refused with `409 lease_lost`. Rendering is at-least-once; *registering*
  a result is exactly-once in effect.
- **Capability routing, not worker types.** A task stores what it needs
  (`comfyui`, `ffmpeg`, `chrome`, `remote_image`); a claim returns only tasks
  the worker's capabilities cover (`requires <@ caps`). A new capability needs
  no migration.
- **Shared-GPU awareness lives in the worker.** It subtracts VRAM held by other
  processes and drops `comfyui` when too little is free, so CPU work keeps
  flowing while GPU work waits, and it reports `gpu_busy` so a human can see
  why. Remote-API image generation is unaffected by VRAM.
- **Optimistic concurrency for people, row locks for machines.** Admin actions
  carry the project `version`; worker results take the same row lock but bump
  the version only when the project's *status* changes, so progress ticks do
  not invalidate a reviewer.
- **Media never passes through the API.** The server signs URLs and `HEAD`s the
  result. The same port has an S3 adapter, a local-disk adapter with HMAC-signed
  URLs, and an in-memory fake.
- **Small, explicit auth.** One admin token (digest compared in constant time)
  plus a per-worker token of which only the SHA-256 is stored. People are
  expected to be authenticated by a gateway that sets `X-Actor`.

More detail, including the known limits (polling long poll, orphaned objects
from abandoned attempts, no dead-letter queue): [`docs/architecture.md`](docs/architecture.md).

## Repository layout

```
server/                 Rust crate "pipeline-server"
  src/domain/             Board, state machine, queue and lease rules, validation
  src/application/        Use cases and the ports (traits) they depend on
  src/infrastructure/     Postgres, in-memory, S3, local-disk adapters; config
  src/interface/http/     axum routes, extractors, DTOs, error envelope
  src/bootstrap.rs        composition root
  migrations/             SQL schema
  tests/                  HTTP end-to-end (in-memory) and Postgres suite
worker/                 Python package "media-worker" (claim loop, steps, mock backend)
docs/                   worker-protocol.md, admin-api.md, architecture.md
scripts/demo.py         drives a project through all gates with a mock-backend worker
deploy/                 docker-compose.yml (Postgres), systemd units live in worker/deploy
```

## Run it

Requirements: Rust (stable, edition 2024), [uv](https://docs.astral.sh/uv/),
ffmpeg and ffprobe, Chrome or Chromium. No GPU.

**Zero dependencies (in-memory, local-disk objects):**

```sh
# terminal 1: the server (state is lost on exit)
ADMIN_TOKEN=demo-admin-token-123456 cargo run --release --manifest-path server/Cargo.toml

# terminal 2: registers a mock-backend worker, runs a project through every gate
python3 scripts/demo.py --admin-token demo-admin-token-123456 --format video
python3 scripts/demo.py --admin-token demo-admin-token-123456 --format slides
```

**With Postgres:**

```sh
docker compose -f deploy/docker-compose.yml up -d
export DATABASE_URL=postgres://pipeline:pipeline@127.0.0.1:55432/pipeline
ADMIN_TOKEN=demo-admin-token-123456 cargo run --release --manifest-path server/Cargo.toml
```

Migrations run at startup under an advisory lock.

**Talking to it by hand:**

```sh
T=demo-admin-token-123456
curl -s -H "Authorization: Bearer $T" -H 'X-Actor: me' -H 'Content-Type: application/json' \
  -d '{"title":"Demo","format":"video","scenes":[{"kind":"generated","duration_s":3,"prompt":"a lighthouse at dusk"}]}' \
  http://127.0.0.1:8080/api/admin/projects
```

The full API is in [`docs/admin-api.md`](docs/admin-api.md); the worker side is
[`docs/worker-protocol.md`](docs/worker-protocol.md).

### Server configuration

| variable | default | meaning |
|---|---|---|
| `ADMIN_TOKEN` | required, 16+ chars | bearer token for `/api/admin` |
| `DATABASE_URL` | unset | Postgres; unset runs the in-memory store |
| `DATABASE_MAX_CONNECTIONS` | `10` | pool size |
| `BIND_ADDR`, `PORT` | `127.0.0.1`, `8080` | listen address |
| `STORAGE` | `local` | `local` (disk, served at `/objects/*`) or `s3` |
| `LOCAL_STORAGE_DIR`, `PUBLIC_BASE_URL`, `LOCAL_SIGNING_KEY` | `./data/objects`, `http://127.0.0.1:$PORT`, random | local store (URLs die on restart without a fixed key) |
| `S3_ENDPOINT`, `S3_REGION`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_BUCKET` | | S3-compatible store (path-style) |
| `LOG_FORMAT` | `text` | `text` or `json`; filter with `RUST_LOG` |

### Running a real GPU worker

Copy [`worker/deploy/worker.example.toml`](worker/deploy/worker.example.toml),
point `api_base_url` at `http://<server>/api/worker`, put the token shown when
the worker was created in `$MEDIA_WORKER_TOKEN`, and run
`uv run media-worker run --config worker.toml`. You supply ComfyUI and the model
files named in the config; none are included here. See
[`worker/README.md`](worker/README.md) and the example systemd units.

## Tests

```sh
# Server: format, lint, unit + HTTP end-to-end tests
cd server
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test

# The Postgres suite (concurrent claims, lease expiry, fencing, rollbacks)
TEST_DATABASE_URL=postgres://pipeline:pipeline@127.0.0.1:55432/pipeline cargo test -- --ignored

# Worker: lint and tests on the CPU mock backend
cd ../worker
uv sync && uv run ruff check && uv run pytest
```

The Postgres tests are `#[ignore]`d, so a plain `cargo test` lists them as
ignored instead of passing them; with `--ignored` and no `TEST_DATABASE_URL`
they fail. Each of them runs in a throwaway schema. The worker tests need no GPU, ComfyUI,
network or API key; the ones that need ffmpeg or Chrome skip themselves when
the tool is missing. CI (`.github/workflows/ci.yml`) runs all of this and then
the demo against a real server and worker.

## What is not here

- No web UI. The admin API is plain JSON; the demo script is the reference
  client.
- No model weights. The config names open model files you download yourself.
- The S3 adapter is covered by presign-shape tests and a stub HEAD server, not
  by a live S3 endpoint in this repository's CI.
- Local-disk storage is a demo store, not a production one.

## License

Not chosen yet; see `LICENSE.TODO`.
