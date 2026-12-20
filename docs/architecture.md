# Architecture

## Shape of the system

A project is a list of scenes. Submitting it turns the list into a small graph
of render tasks, which GPU workers pull and run. Admins review the output at
three gates.

```mermaid
flowchart LR
    Admin([Admin client]) -->|"/api/admin  bearer token"| API
    subgraph Server["server (Rust, axum)"]
        API[interface/http] --> App[application<br/>use cases]
        App --> Domain[domain<br/>Board, queue, state machine]
        App -->|ports| Repo[(Postgres<br/>or in-memory)]
        App -->|ports| Store[(Object store<br/>S3 or local disk)]
    end
    Worker["worker (Python)<br/>ComfyUI, ffmpeg, Chrome"] -->|"/api/worker  claim, heartbeat,<br/>complete, fail"| API
    Worker <-->|"presigned GET / PUT"| Store
    Admin <-->|"presigned GET / PUT"| Store
```

Media never flows through the API. The server hands out presigned URLs, the
worker (or the browser) talks to the object store directly, and the server
only `HEAD`s the result before it believes a task is done.

## Layers (server)

Dependencies point inward: `interface` and `infrastructure` depend on
`application`, which depends on `domain`. `bootstrap` is the composition root
and the only place that knows which adapter sits behind which port.

| layer | holds | knows nothing about |
|---|---|---|
| `domain` | the project state machine, the `Board` aggregate, task and lease rules, validation, worker tokens | HTTP, SQL, clocks, randomness, storage |
| `application` | use cases (`Pipeline`), the ports (repositories, object store, clock, ids, entropy) | Postgres, S3, axum |
| `infrastructure` | Postgres, in-memory and object-store adapters, config | HTTP routing |
| `interface` | axum routes, extractors, DTOs, the error envelope | business rules |

Handlers parse a request, call exactly one use case and map the result. The
domain is unit-tested without any infrastructure (clock, ids and seeds come in
through a `RenderContext`).

## The Board: planning as a pure function

All render behaviour lives in one aggregate, `domain::board::Board`. It is
built from the locked project row, its per-scene render rows and its active
tasks, and exposes the transitions as methods (`submit`, `regenerate_keyframe`,
`approve_keyframes`, `complete`, `fail`, ...). Each method mutates the in-memory
board and records what changed. `into_changes()` then yields one write set:
the new project, the scene rows, tasks to insert or update, history events.

`RenderRepository::transact(project, expected_version, focus_task, plan)` is the
only way a render change reaches storage:

1. `SELECT ... FOR UPDATE` the project row (serialises every change to one
   project, whether it comes from an admin or a worker).
2. Optionally check the admin's `version`.
3. Load the board, run the pure `plan`, apply the write set, commit.

So "what should happen" is testable without a database (the domain tests), and
"it happens atomically" is the repository's single responsibility (the
Postgres tests). A failed plan rolls back everything.

## The leased queue

`tasks` is both the queue and the record. A task is claimed with one statement:

```sql
WITH next AS (
  SELECT id FROM tasks
  WHERE (status = 'queued'
         OR (status = 'leased' AND lease_expires_at < $now))
    AND attempts < $max
    AND requires <@ $capabilities
  ORDER BY priority, created_at, id
  LIMIT 1 FOR UPDATE SKIP LOCKED)
UPDATE tasks t SET status = 'leased', worker_id = $worker, attempts = attempts + 1,
       lease_expires_at = $now + 180s, progress = 0 ...
FROM next WHERE t.id = next.id RETURNING ...
```

- **`SKIP LOCKED`** lets many workers claim concurrently without blocking and
  without ever receiving the same row (a test claims 12 tasks from 8
  concurrent workers and asserts each is leased exactly once).
- **Leases instead of a sweeper.** A leased task whose `lease_expires_at` has
  passed is simply claimable again. There is no background job to run, fail
  over or monitor; a crashed worker costs at most one lease (180 s).
- **Heartbeats extend the lease.** A worker that is alive but slow keeps its
  task; one that stops heartbeating loses it.
- **Bounded attempts.** `attempts` counts claims, with a ceiling of 3 that the
  claim enforces for queued and expired rows alike. A lease that expires after
  the last attempt is not re-claimed. A task that is requeued after the last
  attempt (its worker was revoked) is not claimed either. The next claim (by
  anyone) fails both lazily (`lease expired`, `attempts exhausted`) and the
  project reacts as for a permanent failure. This avoids a poison task
  cycling forever and never grants a fourth attempt.
- **Attempt fencing.** Results are fenced by worker and attempt. A claim
  returns `attempt`; heartbeat, complete and fail send it back, and the server
  refuses (`lease_lost`) a number other than the stored `attempts`. A stale
  process of attempt 1 that shares the worker token with attempt 2 cannot
  extend, fail or complete it. The check sits in the same statement or
  transaction as the write. The field is optional for older workers.
- **Claim idempotency.** A claim may carry a `claim_key`. The task remembers
  the key it was leased with; a repeated call with the same key from the same
  worker, while the lease is live, renews and returns that lease instead of
  leasing another task, so a lost response neither orphans a lease for 180 s
  nor burns an attempt.
- **Capability routing** is a set-containment predicate on a `TEXT[]` column
  (`requires <@ caps`). Adding a capability needs no schema change.
- **Priority** is `compose < keyframe < clip`: finish what is nearly done
  first, and let cheap CPU work overtake long GPU jobs.

## GPU busy handling

The GPU may belong to someone else (a game, another model). The worker does
not fight for it:

- Before each claim it sums VRAM used by processes other than its own ComfyUI.
  If less than `min_free_vram_mb` is free it drops `comfyui` from the claimed
  capabilities. Cards, ffmpeg-only clips and composes keep flowing; generated
  keyframes and clips simply stay queued.
- With nothing claimable it reports `gpu_busy` on its heartbeat, which the
  admin sees on the worker list and on every project's render view.
- Remote-API keyframes (`remote_image`) do not depend on VRAM and keep flowing.
- Nothing is lost while the GPU is busy: tasks wait in `queued`, in priority
  order, and are taken the moment the capability comes back.

The decision lives in the worker (it is the only party that can see the GPU).
The server's part is routing on whatever capabilities arrive, and exposing the
reported state.

## Retries and idempotency

| situation | behaviour |
|---|---|
| worker dies mid-task | lease expires, task is re-claimed, `attempts + 1` |
| worker reports a retryable failure | back to `queued` while `attempts < 3`, else `failed` |
| worker reports a permanent failure | `failed` at once, the scene shows the error |
| worker sends `complete` twice (lost response) | second call is a no-op (`204`), no event, no version bump |
| a slow worker finishes after its lease was taken over | `409 lease_lost`; its upload is ignored |
| admin regenerates a keyframe while a task runs | the old task is `cancelled`, a new one is queued; the old worker gets `lease_lost` |
| a superseded task's result arrives | refused; it cannot overwrite the new slot |
| two active tasks for one scene and kind | impossible: partial unique index on `(project, scene, kind) WHERE status IN ('queued','leased')` |
| worker revoked | its leased tasks return to `queued` in the same transaction, attempts kept; after the last attempt the next claim fails the task (`attempts exhausted`) |
| a stale process of an earlier attempt reports | `409 lease_lost`, the attempt number does not match |
| a claim is retried after a lost response | same lease returned (same `claim_key`), no attempt burned |
| completing without uploading | `422 output_missing`, lease kept, upload and retry |

Output keys include the attempt (`.../a{attempt}/file`), so two attempts of the
same task never write to the same object. Rendering is at-least-once; what
makes it safe is that registering a result is idempotent and fenced by the
lease.

## Consistency of admin actions

Admin actions carry the project `version`; a stale one is `409`. Worker results
take the same row lock but do not check a version, and bump it only when the
project *status* changes. A reviewer is therefore only invalidated by things
that matter to the screen they are looking at, not by every progress tick.

## Object storage

`ObjectStore` is a port with `presign_put`, `presign_put_unbounded`,
`presign_get` and `head`.

- **S3 adapter** (`aws-sdk-s3`): SigV4, path-style addressing, so it works with
  AWS S3, MinIO and other S3-compatible services. Flexible checksums are disabled because an uploader
  would have to reproduce a checksum header in a presigned PUT.
- **Local adapter**: HMAC-signed expiring URLs served by the server itself
  under `/objects/*`. It exists so the whole pipeline runs on a laptop with
  nothing else installed. It is a demo store, not a production one.
- **In-memory fake** for tests.

Uploads bind the declared content type (and, for admin uploads, the size) into
the signature, and the server re-checks the size with `HEAD` before an asset
becomes `ready`.

## Trade-offs and known limits

- **Polling long poll.** `claim` re-checks the table about once a second while
  waiting. `LISTEN/NOTIFY` would cut latency but couples claim to one Postgres
  session; with a handful of workers a one-second poll is cheaper to reason
  about.
- **Lazy failure of exhausted leases** happens on the next claim. If no worker
  claims, the task stays `leased` in the table (the admin view still shows the
  worker as offline). That is fine while at least one worker polls, and wrong
  for a fully idle fleet; a periodic sweep would close it.
- **Orphaned objects.** Per-attempt keys never overwrite, so abandoned attempts
  leave objects behind. A bucket lifecycle rule on the `pipeline/renders/`
  prefix (or a janitor job) is expected.
- **One compose per project at a time**, and the compose input is a snapshot.
  Editing during a compose cancels it and a new one follows.
- **Authentication is deliberately small.** One admin token plus per-worker
  tokens. People are expected to be authenticated by a gateway in front.
- **No dead-letter queue.** A permanently failed task is visible on the scene
  and the admin decides (regenerate, re-render, cancel).
- **Clock.** Lease arithmetic uses the server's clock only; workers never send
  timestamps.
