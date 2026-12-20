# Admin API

The human-facing side of the server: create a project, review it at three
gates, manage uploaded assets and the worker registry. Everything is under
`/api/admin`. The worker side is [`worker-protocol.md`](worker-protocol.md).

## Authentication and attribution

- `Authorization: Bearer <ADMIN_TOKEN>` on every call. The token is compared
  as a SHA-256 digest in constant time. It must be at least 16 characters.
- `X-Actor: <name>` (optional, 1 to 80 printable characters, default `admin`)
  says who is acting. It is stored on projects, assets, workers and history
  events. The service trusts the token holder; put it behind a gateway that
  authenticates people and sets the header.

Errors: `{"error": {"code": "...", "message": "..."}}`.

| status | code | when |
|---|---|---|
| 400 | `bad_request` | malformed JSON, a bad id in the path, a bad `X-Actor` |
| 401 | `unauthorized` | missing or wrong token |
| 404 | `not_found` | unknown project, scene, asset or worker |
| 409 | `version_conflict` | the `version` in the request is stale |
| 409 | `invalid_state` | the action is not allowed in the project's status |
| 409 | `lease_lost` | (worker API) the worker does not hold the task |
| 422 | `validation_error` | the request breaks a rule (lengths, counts, kinds) |
| 422 | `upload_missing` | an asset was completed before its bytes arrived |
| 422 | `output_missing` | (worker API) a task was completed without its outputs |
| 503 | `storage_unavailable` | the object store could not presign or answer |
| 500 | `internal` | anything else; details are only in the server log |

## Optimistic concurrency

Every project has a `version`. Every state-changing admin call carries the
`version` the client last saw and answers `409 version_conflict` if it moved.
Each successful admin action, and each worker result that changes the project's
*status*, bumps it. Per-scene media updates from workers do not, so a reviewer
looking at a project is not invalidated by every render tick.

## Projects

A project is a title, a `format` (`video` or `slides`), a `keyframe_model`
(`local` or `remote`, default `local`) and 1 to 12 scenes.

| call | body | effect |
|---|---|---|
| `POST /projects` | `{title, format, keyframe_model?, scenes: [Scene]}` | creates a `draft`; `201` |
| `GET /projects` | | the 100 newest, as summaries |
| `GET /projects/{id}` | | the project with `events`, `render` and `final_media` |
| `PUT /projects/{id}/scenes` | `{version, title?, scenes}` | replaces the scenes (draft only) |
| `POST /projects/{id}/submit` | `{version}` | gate 1: queues one keyframe per scene |
| `POST /projects/{id}/scenes/{scene_id}/keyframe/regenerate` | `{version, prompt?, new_seed?}` | new keyframe for one scene; supersedes a running one |
| `POST /projects/{id}/scenes/{scene_id}/keyframe/approve` | `{version}` | approves one ready keyframe |
| `POST /projects/{id}/approve-keyframes` | `{version}` | gate 2: every keyframe must be settled; queues clips (video) or the compose (slides) |
| `POST /projects/{id}/scenes/{scene_id}/clip/rerender` | `{version, motion?, new_seed?}` | video only; cancels a running compose, which follows again by itself |
| `PUT /projects/{id}/edit` | `{version, clips, music?}` | video only, in `final_review`: the cut |
| `POST /projects/{id}/render-final` | `{version}` | queues a new compose (also retries a failed one) |
| `POST /projects/{id}/approve-final` | `{version}` | gate 3: `ready` |
| `POST /projects/{id}/reject-final` | `{version}` | back to `keyframes_review` |
| `POST /projects/{id}/cancel` | none | cancels the project and every queued or leased task |

`Scene`:

```json
{ "id": "uuid (optional; keep it to preserve render state)",
  "kind": "generated | device_screen | image_card | end_card | text_card",
  "duration_s": 3.0,
  "prompt": "image prompt (generated, device_screen)",
  "motion": "motion prompt (generated, device_screen)",
  "device": "phone | laptop (device_screen)",
  "asset_id": "uuid (device_screen, image_card required; generated: optional reference)",
  "overlay": { "template": "bubbles | pills | caption | none", "title": "...", "lines": ["..."] } }
```

Prompts and overlay text are bounded (2000 characters for prompts, 120 per
title or line, at most 4 lines). Card scenes carry text in `overlay` and take
no prompt.

`Edit` (`PUT /projects/{id}/edit`): `clips` is the cut order (scenes may be
dropped or reordered, each trimmed within the rendered clip, at least 0.5 s);
`music` is `{asset_id, start_at_s, gain_db (-30..6), fade_in_s, fade_out_s (0..10)}`
and must reference a ready audio asset.

### Status and gates

```mermaid
stateDiagram-v2
    [*] --> draft
    draft --> keyframes: submit (gate 1)
    keyframes --> keyframes_review: all keyframe tasks settled
    keyframes_review --> keyframes: regenerate a keyframe
    keyframes_review --> rendering: approve-keyframes (gate 2)
    rendering --> final_review: compose done
    final_review --> rendering: edit / rerender clip / render-final
    final_review --> ready: approve-final (gate 3)
    final_review --> keyframes_review: reject-final
    draft --> cancelled: cancel
    keyframes --> cancelled: cancel
    keyframes_review --> cancelled: cancel
    rendering --> cancelled: cancel
    final_review --> cancelled: cancel
```

`ready` and `cancelled` are terminal.

### The render view

`GET /projects/{id}` returns, once the project is submitted:

```json
{ "render": {
    "scenes": [ { "scene_id": "uuid", "seed": 123,
                  "keyframe": { "status": "ready", "url": "https://...", "progress": null,
                                "stage": null, "stage_code": null, "error": null,
                                "duration_s": null, "attempt": 1, "updated_at": "..." },
                  "clip": { "...": "same shape" } } ],
    "compose": { "...": "same shape" } ,
    "worker": { "state": "online", "last_heartbeat_at": "..." },
    "queue": { "queued": 2, "leased": 1 } },
  "final_media": { "video_url": "...", "video_silent_url": "...", "poster_url": "...",
                   "slides": [ { "scene_id": "uuid", "url": "..." } ],
                   "duration_s": 8.0, "rendered_at": "..." } }
```

Media `status` is `none`, `queued`, `rendering`, `ready`, `approved` or
`failed`. `rendering` carries live `progress`, `stage` and `stage_code` from
the worker's heartbeats. URLs are short-lived presigned GETs.

## Assets

Uploaded media that scenes and edits reference: images, screen recordings
(`video/mp4`) and audio tracks.

| call | body | effect |
|---|---|---|
| `POST /assets/upload-url` | `{filename, content_type, size_bytes, kind}` | creates a `pending` asset and a presigned `PUT` (size and type are bound into the signature); `201` |
| `POST /assets/{id}/complete` | `{duration_s?}` (optional body) | checks the object exists with the declared size, marks it `ready`; repeating it is harmless |
| `GET /assets` | | live assets, newest first |
| `DELETE /assets/{id}` | | soft delete (`204`); tasks already queued keep their object keys |

`kind` is `image` (png, jpeg, webp), `screen_recording` (mp4) or `audio`
(mpeg, wav, mp4; `duration_s` between 1 and 900 s is required on completion).
Images and recordings are limited to 200 MiB, audio to 50 MiB.

## Workers

| call | body | effect |
|---|---|---|
| `GET /workers` | | every worker with derived `state`, capabilities, version and `current_task`, plus global `queue` counts |
| `POST /workers` | `{name}` | registers a worker; the response carries `token` **once** (`201`) |
| `POST /workers/{id}/revoke` | none | idempotent; the worker's leased tasks go back to `queued` in the same transaction (attempts kept, so a task that used its last attempt fails on the next claim) and its token stops working |

`state` is `revoked`, else `offline` (no heartbeat for 90 s), else what the
worker last reported (`online`, `paused`, `gpu_busy`).

## Health

`GET /healthz` (readiness: checks the database) and `GET /livez` need no
credentials. In demo mode (local-disk storage) the server also serves
`PUT/GET /objects/{key}` for signed, expiring URLs.
