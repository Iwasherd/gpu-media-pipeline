-- Projects, the render queue and the worker registry.
-- Design notes: docs/architecture.md. Earlier migrations are never edited.

CREATE TABLE projects (
  id UUID PRIMARY KEY,
  title TEXT NOT NULL CHECK (char_length(title) BETWEEN 1 AND 120),
  format TEXT NOT NULL CHECK (format IN ('video', 'slides')),
  keyframe_model TEXT NOT NULL DEFAULT 'local' CHECK (keyframe_model IN ('local', 'remote')),
  status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN (
    'draft', 'keyframes', 'keyframes_review', 'rendering', 'final_review', 'ready', 'cancelled'
  )),
  -- Optimistic concurrency token: every admin change (and every worker-driven
  -- status change) bumps it.
  version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
  scenes JSONB NOT NULL CHECK (jsonb_typeof(scenes) = 'array'),
  -- The cut of a video: {clips: [{scene_id, in_s, out_s}], music: {...} | null}.
  edit JSONB,
  -- Object keys of the latest finished compose.
  final_media JSONB,
  created_by TEXT NOT NULL,
  updated_by TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX projects_created_idx ON projects (created_at DESC, id DESC);

-- Append-only history of admin and system transitions.
CREATE TABLE project_events (
  id UUID PRIMARY KEY,
  project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (char_length(kind) BETWEEN 1 AND 80),
  actor_id TEXT,
  summary TEXT NOT NULL CHECK (char_length(summary) <= 300),
  seq BIGSERIAL NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX project_events_project_idx ON project_events (project_id, created_at, seq);

-- Uploaded media referenced by scenes and edits.
CREATE TABLE assets (
  id UUID PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('image', 'screen_recording', 'audio')),
  filename TEXT NOT NULL CHECK (char_length(filename) BETWEEN 1 AND 200),
  content_type TEXT NOT NULL,
  size_bytes BIGINT NOT NULL CHECK (size_bytes > 0),
  object_key TEXT NOT NULL UNIQUE,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'ready')),
  duration_s DOUBLE PRECISION,
  created_by TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  -- Soft delete: queued tasks keep the object keys they were enqueued with.
  deleted_at TIMESTAMPTZ,
  deleted_by TEXT
);

CREATE INDEX assets_live_idx ON assets (created_at DESC) WHERE deleted_at IS NULL;

-- Render workers. Only sha256(secret) is stored; the token is shown once.
CREATE TABLE workers (
  id UUID PRIMARY KEY,
  name TEXT NOT NULL CHECK (char_length(name) BETWEEN 1 AND 80),
  secret_sha256 BYTEA NOT NULL CHECK (octet_length(secret_sha256) = 32),
  capabilities TEXT[] NOT NULL DEFAULT '{}',
  version TEXT CHECK (version IS NULL OR char_length(version) <= 64),
  -- What the worker last reported; `offline` and `revoked` are derived.
  reported_state TEXT NOT NULL DEFAULT 'online'
    CHECK (reported_state IN ('online', 'paused', 'gpu_busy')),
  last_heartbeat_at TIMESTAMPTZ,
  created_by TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  revoked_at TIMESTAMPTZ,
  revoked_by TEXT
);

CREATE INDEX workers_created_idx ON workers (created_at DESC);

-- The render queue. A task is claimed with FOR UPDATE SKIP LOCKED; an expired
-- lease is claimable again (crash recovery without a sweeper).
CREATE TABLE tasks (
  id UUID PRIMARY KEY,
  project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  scene_id UUID,
  kind TEXT NOT NULL CHECK (kind IN ('keyframe', 'clip', 'compose')),
  status TEXT NOT NULL DEFAULT 'queued'
    CHECK (status IN ('queued', 'leased', 'done', 'failed', 'cancelled')),
  -- Capabilities a worker must advertise to claim the task.
  requires TEXT[] NOT NULL,
  -- compose 0 < keyframe 1 < clip 2 (lower first).
  priority SMALLINT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
  worker_id UUID REFERENCES workers(id),
  lease_expires_at TIMESTAMPTZ,
  progress DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1),
  stage TEXT CHECK (stage IS NULL OR char_length(stage) <= 80),
  -- The machine code of `stage`; not limited to today's list so that a new
  -- code needs no migration.
  stage_code TEXT CHECK (stage_code IS NULL OR char_length(stage_code) BETWEEN 1 AND 40),
  error TEXT CHECK (error IS NULL OR char_length(error) <= 2000),
  -- TaskInput snapshot taken at enqueue: what the worker renders is frozen
  -- even if the project is edited afterwards.
  input JSONB NOT NULL,
  -- Objects the claim presigns for reading: {name: {key, content_type}}.
  sources JSONB NOT NULL DEFAULT '{}',
  -- Objects the worker must upload: {name: {file, content_type}}; the key is
  -- derived from the project, task and attempt.
  outputs JSONB NOT NULL DEFAULT '{}',
  -- Bounded worker metadata sent on completion.
  meta JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  started_at TIMESTAMPTZ,
  finished_at TIMESTAMPTZ,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK ((kind = 'compose') = (scene_id IS NULL))
);

-- At most one active task per project, scene and kind.
CREATE UNIQUE INDEX tasks_one_active_idx ON tasks
  (project_id, COALESCE(scene_id, '00000000-0000-0000-0000-000000000000'::uuid), kind)
  WHERE status IN ('queued', 'leased');
CREATE INDEX tasks_claim_idx ON tasks (priority, created_at, id)
  WHERE status IN ('queued', 'leased');
CREATE INDEX tasks_project_idx ON tasks (project_id, kind, created_at DESC);
CREATE INDEX tasks_worker_idx ON tasks (worker_id) WHERE status = 'leased';

-- Per-scene render state of a project. `*_task_id` is the task that produces
-- the current (or the next) media; progress lives on the task.
CREATE TABLE scene_renders (
  project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  scene_id UUID NOT NULL,
  seed BIGINT NOT NULL CHECK (seed >= 0 AND seed <= 4294967295),
  keyframe_status TEXT NOT NULL DEFAULT 'none' CHECK (keyframe_status IN (
    'none', 'queued', 'rendering', 'ready', 'approved', 'failed'
  )),
  keyframe_key TEXT,
  keyframe_attempt INTEGER NOT NULL DEFAULT 0,
  keyframe_error TEXT CHECK (keyframe_error IS NULL OR char_length(keyframe_error) <= 2000),
  keyframe_task_id UUID,
  keyframe_updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  clip_status TEXT NOT NULL DEFAULT 'none' CHECK (clip_status IN (
    'none', 'queued', 'rendering', 'ready', 'failed'
  )),
  clip_key TEXT,
  clip_duration_s DOUBLE PRECISION,
  clip_attempt INTEGER NOT NULL DEFAULT 0,
  clip_error TEXT CHECK (clip_error IS NULL OR char_length(clip_error) <= 2000),
  clip_task_id UUID,
  clip_updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (project_id, scene_id)
);
