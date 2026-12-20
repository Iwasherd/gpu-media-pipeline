# Worker protocol

The normative contract between the pipeline server and a render worker. The
server (`server/`, Rust) owns the queue, the leases and the project state. A
worker (`worker/`, Python) owns the GPU and the render tools. They meet only
here: HTTP under `/api/worker/*`, plus presigned object URLs for media. A
worker never talks to the database or to the object store's credentials.

The admin side (projects, gates, assets, worker registry) is in
[`admin-api.md`](admin-api.md).

## Authentication

- Every call sends `Authorization: Worker <workerId>.<secret>`. `workerId` is
  a UUID, `secret` is 43 characters of base64url (32 random bytes).
- The token is shown once, when an admin creates the worker. The server stores
  only `sha256(secret)` and compares digests in constant time. An unknown id
  is compared against a zero digest, so the answer takes as long as for a
  wrong secret.
- A missing or malformed header, an unknown worker, a wrong secret and a
  revoked worker all answer `401 unauthorized`. The admin token is never
  accepted here.
- A worker may only heartbeat, complete or fail tasks it currently holds.

Errors use one envelope everywhere: `{"error": {"code": "...", "message": "..."}}`.

## Vocabulary

| name | values |
|---|---|
| `TaskKind` | `keyframe`, `clip`, `compose` |
| `TaskStatus` | `queued`, `leased`, `done`, `failed`, `cancelled` |
| `Capability` | `comfyui`, `ffmpeg`, `chrome`, `remote_image` |
| `WorkerState` (reported) | `online`, `paused`, `gpu_busy` |
| `WorkerState` (derived by the server) | `offline` (no heartbeat for 90 s), `revoked` |
| `SceneKind` | `generated`, `device_screen`, `image_card`, `end_card`, `text_card` |
| `Format` | `video` (1080x1920, 30 fps), `slides` (1080x1350) |
| `KeyframeModel` | `local` (the worker's GPU model), `remote` (an image API the worker calls) |

### Capability routing

A task stores the capabilities it requires when it is enqueued. A claim only
returns tasks whose requirements are a subset of the capabilities the worker
claimed with (`requires <@ capabilities` in SQL).

| task | scene kinds | requires |
|---|---|---|
| `keyframe` | `generated` with a reference image | `remote_image`, `ffmpeg` |
| `keyframe` | `generated` / `device_screen`, project model `local` | `comfyui`, `ffmpeg` |
| `keyframe` | `generated` / `device_screen`, project model `remote` | `remote_image`, `ffmpeg` |
| `keyframe` | `image_card`, `end_card`, `text_card` | `chrome`, `ffmpeg` |
| `clip` | `generated`, `device_screen` | `comfyui`, `ffmpeg` |
| `clip` | `image_card`, `end_card`, `text_card` | `ffmpeg` |
| `compose` | n/a | `ffmpeg`, `chrome` |

Priority among claimable tasks: `compose` < `keyframe` < `clip` (lower first),
then oldest `created_at`. Finishing a project beats starting new work, and a
cheap CPU task never waits behind a long GPU one.

## Media conventions

- Keyframe: PNG at exactly the canvas size.
- Clip: H.264 (yuv420p, `+faststart`) at the canvas size, 30 fps, no audio,
  duration within 0.25 s of the scene's `duration_s`.
- Compose, video: trims each clip per the edit, burns text overlays, joins the
  clips, then mixes the music (trim, gain, fades, loudness normalisation).
  Outputs `video` (with music when the edit has one, silent otherwise),
  `video_silent` and a `poster` JPEG. Without an edit: every scene in order,
  full clips, no music.
- Compose, slides: one PNG per scene, the approved keyframe with its overlay.
- Overlay text is never part of generated keyframes or clips, so trims and
  re-renders stay clean. Card scenes (`end_card`, `text_card`) draw their own
  text into the keyframe.

## Output keys

Deterministic per task and attempt, so a retry never overwrites earlier work:

```
pipeline/renders/{project_id}/{task_id}/a{attempt}/{file}
```

`file` is `keyframe.png`, `clip.mp4`, `video.mp4`, `video-silent.mp4`,
`poster.jpg` or `slide-{scene_id}.png`. The server chooses the keys and
presigns them; the worker never invents one.

## Calls

All bodies are JSON.

### `POST /api/worker/claim`

```json
{ "capabilities": ["comfyui", "ffmpeg", "chrome"], "version": "0.1.0",
  "wait_s": 20, "state": "online", "claim_key": "3f2a..." }
```

- `claim_key` is optional: 1 to 64 printable ASCII characters, new for every
  call and repeated unchanged when the same call is retried after a network
  error. If this worker already holds a live lease taken with that key, the
  server renews it and returns the same task and attempt instead of leasing
  another task. Without it a lost response orphans the lease for 180 s and
  costs an attempt.

- `wait_s` is 0 to 25. This is a long poll: the server re-checks about once a
  second until a task is claimable or the time is up. Callers must allow more
  than `wait_s` for the response.
- `state` is `online` (default), `paused` or `gpu_busy`. `offline` and
  `revoked` are derived and rejected with `422`.
- Every claim is also a heartbeat: it records `capabilities`, `version`,
  `state` and `last_heartbeat_at`.
- Claimable means `queued`, or `leased` with an expired lease (crash
  recovery, no sweeper process), and in both cases fewer than 3 attempts used. Claiming sets `leased`, the worker id,
  `attempts += 1`, `lease_expires_at = now + 180 s`, `progress = 0`, and takes
  the row with `FOR UPDATE SKIP LOCKED`, so concurrent claimers never block
  each other and never get the same task.
- A task that already used its third attempt is not handed out again, whether
  its lease expired or it was requeued because its worker was revoked. The
  next claim marks it `failed` with the error `lease expired` or
  `attempts exhausted` and the project reacts as for any failed task.
- `204` with no body when nothing was claimable within `wait_s`.
- `200`:

```json
{
  "id": "uuid", "kind": "keyframe", "attempt": 1,
  "project_id": "uuid", "scene_id": "uuid-or-null",
  "lease_expires_at": "RFC3339",
  "input": { "...": "TaskInput" },
  "inputs": { "asset": { "url": "https://...", "content_type": "image/png" } },
  "outputs": { "keyframe": { "key": "pipeline/renders/.../a1/keyframe.png",
                             "url": "https://... (presigned PUT)",
                             "content_type": "image/png" } }
}
```

Presigned URLs live 2 hours. The `PUT` must send exactly the listed
`content_type` as `Content-Type`. If presigning fails, the claim is undone
(back to `queued`, the attempt is not counted) and the call fails with `503`.

### TaskInput

The input is a snapshot taken when the task was enqueued, so what a worker
renders does not change if the project is edited meanwhile.

Common fields:

```json
{ "project": { "id": "uuid", "format": "video", "title": "...", "keyframe_model": "local" },
  "canvas": { "width": 1080, "height": 1920 },
  "fps": 30 }
```

- `keyframe`: adds `scene`, `scene_index`, `scene_count`, `seed` (u32) and
  `asset` (`{id, kind, content_type}` or `null`).
- `clip`: the same, plus `duration_s`.
- `compose`: adds `scenes: [{scene, clip_duration_s}]`, `edit` (or `null`) and
  `music: {asset_id, duration_s}` (or `null`).

A worker treats anything that does not match as an invalid task and reports it
with `fail`, `retryable: false`.

`scene` has `id`, `kind`, `duration_s` (1 to 10 s) and, depending on kind,
`prompt`, `motion`, `device` (`phone` or `laptop`), `asset_id` and `overlay`
(`{template, title, lines}`; templates `bubbles`, `pills`, `caption`, `none`).

`edit`: `{"clips": [{scene_id, in_s, out_s}], "music": {asset_id, start_at_s,
gain_db, fade_in_s, fade_out_s} | null}`.

Input names in `inputs`:

| task | names |
|---|---|
| `keyframe` | `asset`, when the scene references a ready asset |
| `clip` | `keyframe` (the approved keyframe); `asset` as above |
| `compose`, video | `clip:<scene_id>` for each scene in the cut; `music` when the edit has one |
| `compose`, slides | `keyframe:<scene_id>` for every scene |

Output names in `outputs`:

| task | names (content type) |
|---|---|
| `keyframe` | `keyframe` (`image/png`) |
| `clip` | `clip` (`video/mp4`) |
| `compose`, video | `video`, `video_silent` (`video/mp4`), `poster` (`image/jpeg`) |
| `compose`, slides | `slide:<scene_id>` (`image/png`) per scene |

### `POST /api/worker/heartbeat`

`{ "capabilities": [...], "version": "0.1.0", "state": "online" | "paused" | "gpu_busy" }`
answers `204`. Idle liveness: send at least every 30 s while not claiming. A
worker counts as online while its last heartbeat or claim is younger than 90 s.

### `POST /api/worker/tasks/{id}/heartbeat`

```json
{ "attempt": 1, "progress": 0.42, "stage": "wan i2v 3/4", "stage_code": "clip" }
```

`attempt` (optional, here and in `complete` and `fail`) is the `attempt` of the
claim. When present it must equal the task's current attempt, otherwise the
call is `409 lease_lost`. A stale process of an earlier attempt that shares the
worker token cannot touch a newer attempt. Workers always send it.

`progress` is 0 to 1, `stage` is at most 80 characters, `stage_code` is
optional. Answers `200 {"lease_expires_at": "RFC3339"}` and extends the lease
by 180 s from now. Send every 30 s and at stage changes.

- `409 lease_lost`: this worker no longer holds a live lease (the admin
  cancelled or superseded the task, the lease expired and someone else
  re-claimed it, it is already done). The worker must stop and discard its
  work without reporting.
- `404 not_found`: unknown task id.

`stage` is free text for logs; clients must not parse it. `stage_code` is the
stable machine code. The server drops a code it does not know (it still
accepts the heartbeat), and clients fall back to `stage` for codes they do not
know.

| `stage_code` | meaning |
|---|---|
| `prepare` | download inputs, probe media |
| `keyframe` | generate a still (model or remote API) |
| `template` | render a card or overlay from an HTML template |
| `clip` | image-to-video generation |
| `interpolate` | frame interpolation |
| `resize` | scale and crop to the canvas |
| `screen_replace` | track the device screen and insert the real screen |
| `compose` | assemble the final video, slides or layers |
| `music` | measure and mix the music track |
| `encode` | final encode or verification of an output |
| `upload` | upload outputs |

### `POST /api/worker/tasks/{id}/complete`

```json
{ "attempt": 1, "outputs": { "keyframe": "pipeline/renders/.../a1/keyframe.png" },
  "meta": { "duration_s": 3.52, "width": 1080, "height": 1920, "render_s": 41.7 } }
```

- Every output name from the claim must be present with exactly the key the
  claim assigned. The server `HEAD`s each object (it must exist and be at most
  500 MiB). Otherwise `422 output_missing`. The lease stays, so the worker may
  retry the upload and complete again. An output name the task does not have
  is `422 validation_error`.
- `meta` is optional and bounded to 4 KiB. `duration_s` (a positive number) is
  required for `clip` and for video `compose`.
- On success, in one transaction: the task is `done`, the scene's media or the
  project's final media is updated, history is appended and any project
  transition is applied (see [`architecture.md`](architecture.md)).
- Completing a task that is already `done` by the same worker answers `204`
  and changes nothing. That makes a retry after a lost response safe.
- Not the holder, or the task was cancelled or superseded: `409 lease_lost`.
  A late result from a superseded task never overwrites the current media.

Answers `204`.

### `POST /api/worker/tasks/{id}/fail`

`{ "attempt": 1, "error": "out of memory at sampling", "retryable": true }`. `error` is 1 to
2000 characters (stored truncated). Answers `200 {"requeued": true|false}`.

- `retryable` and fewer than 3 attempts: back to `queued`, worker cleared.
- Otherwise `failed`: the scene's keyframe or clip (or the compose) shows
  `failed` with the error and the project reacts.
- Not the holder: `409 lease_lost`.

## Worker runtime rules

- One task at a time. A background thread heartbeats the lease while a step
  runs.
- **GPU busy.** The GPU can be shared with other programs. Before claiming,
  the worker sums the VRAM used by processes other than its own ComfyUI. If
  less than `min_free_vram_mb` is free, it claims *without* `comfyui`, so CPU
  work (cards, ffmpeg-only clips, composes) keeps flowing, and it reports
  `gpu_busy` when nothing is claimable. `comfyui` is also only advertised
  while ComfyUI answers its health endpoint.
- **Remote image.** `remote_image` is advertised whenever an API key (or the
  mock backend) is configured, independent of VRAM, so remote keyframes keep
  flowing while the GPU is busy.
- **Pause.** A `pause` file in the worker's state directory stops claiming
  (state `paused`); the current task finishes.
- **Retries.** Network trouble, ComfyUI errors, SIGTERM and lease timeouts are
  reported as retryable. Invalid input and permanent API errors are not.
  Seeds are derived from the task seed and the attempt, so a retry is
  reproducible.
- **Shutdown.** On SIGTERM the worker aborts the task at the next checkpoint,
  reports a retryable failure and exits, so the task is requeued at once
  instead of waiting for the lease to expire.
- Models are unloaded when the worker switches between image and video model
  families, not after every task.
