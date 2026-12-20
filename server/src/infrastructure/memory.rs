//! In-memory implementation of every repository port, behind one mutex.
//!
//! It serves two purposes: the unit and HTTP tests run against it without a
//! database, and `pipeline-server` starts with it when `DATABASE_URL` is not
//! set, which makes a zero-dependency demo possible. Its `transact` has the
//! same all-or-nothing semantics as the Postgres adapter: the plan runs on a
//! snapshot and its write is applied only when the plan succeeds.

use std::collections::HashMap;
use std::sync::Mutex;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::application::error::{AppError, AppResult};
use crate::application::ports::{
    AssetRepository, ObjectMeta, ObjectStore, ProjectRepository, QueueCounts, ReadinessProbe,
    RenderPlan, RenderRepository, RenderState, RepoError, RepoResult, StorageError, TaskHeartbeat,
    WorkerListing, WorkerRepository,
};
use crate::domain::asset::Asset;
use crate::domain::board::SceneRender;
use crate::domain::project::{Project, ProjectEvent, Scene};
use crate::domain::queue::{LEASE_SECS, MAX_ATTEMPTS, Task, next_stage_code};
use crate::domain::types::{Capability, StageCode, TaskKind, TaskStatus, WorkerState};
use crate::domain::worker::Worker;

#[derive(Default)]
struct State {
    projects: HashMap<Uuid, Project>,
    events: Vec<ProjectEvent>,
    renders: HashMap<(Uuid, Uuid), SceneRender>,
    tasks: Vec<Task>,
    assets: Vec<(Asset, bool)>,
    workers: HashMap<Uuid, Worker>,
    /// The idempotency key each task was last leased with (`claim`).
    claim_keys: HashMap<Uuid, String>,
}

#[derive(Default)]
pub struct MemoryStore {
    state: Mutex<State>,
}

impl MemoryStore {
    pub fn new() -> MemoryStore {
        MemoryStore::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Every task of every project (test and demo inspection).
    pub fn all_tasks(&self) -> Vec<Task> {
        self.lock().tasks.clone()
    }
}

fn other(message: impl Into<String>) -> RepoError {
    RepoError::Other(message.into())
}

/// The unique partial index of the database: one active task per project,
/// scene and kind.
fn violates_one_active(tasks: &[Task], candidate: &Task) -> bool {
    candidate.is_active()
        && tasks.iter().any(|task| {
            task.id != candidate.id
                && task.is_active()
                && task.project_id == candidate.project_id
                && task.scene_id == candidate.scene_id
                && task.kind == candidate.kind
        })
}

fn claimable(task: &Task, capabilities: &[Capability], now: DateTime<Utc>) -> bool {
    let free = task.attempts < MAX_ATTEMPTS
        && (task.status == TaskStatus::Queued
            || (task.status == TaskStatus::Leased
                && task.lease_expires_at.is_some_and(|at| at < now)));
    free && task.requires.iter().all(|c| capabilities.contains(c))
}

#[async_trait]
impl ProjectRepository for MemoryStore {
    async fn insert(&self, project: &Project, event: &ProjectEvent) -> RepoResult<()> {
        let mut state = self.lock();
        state.projects.insert(project.id, project.clone());
        state.events.push(event.clone());
        Ok(())
    }

    async fn get(&self, id: Uuid) -> RepoResult<Option<Project>> {
        Ok(self.lock().projects.get(&id).cloned())
    }

    async fn list(&self, limit: i64) -> RepoResult<Vec<Project>> {
        let mut projects: Vec<Project> = self.lock().projects.values().cloned().collect();
        projects.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(b.id.cmp(&a.id)));
        projects.truncate(usize::try_from(limit).unwrap_or(0));
        Ok(projects)
    }

    async fn history(&self, id: Uuid) -> RepoResult<Vec<ProjectEvent>> {
        Ok(self
            .lock()
            .events
            .iter()
            .filter(|event| event.project_id == id)
            .cloned()
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    async fn save_draft(
        &self,
        id: Uuid,
        expected_version: i32,
        title: &str,
        scenes: &[Scene],
        actor: &str,
        event: &ProjectEvent,
        now: DateTime<Utc>,
    ) -> RepoResult<Project> {
        let mut state = self.lock();
        let project = state.projects.get_mut(&id).ok_or(RepoError::NotFound)?;
        if project.version != expected_version {
            return Err(RepoError::VersionConflict);
        }
        project.title = title.to_string();
        project.scenes = scenes.to_vec();
        project.version += 1;
        project.updated_by = actor.to_string();
        project.updated_at = now;
        let stored = project.clone();
        state.events.push(event.clone());
        Ok(stored)
    }
}

#[async_trait]
impl AssetRepository for MemoryStore {
    async fn list(&self) -> RepoResult<Vec<Asset>> {
        let mut assets: Vec<Asset> = self
            .lock()
            .assets
            .iter()
            .filter(|(_, deleted)| !deleted)
            .map(|(asset, _)| asset.clone())
            .collect();
        assets.sort_by_key(|asset| std::cmp::Reverse(asset.created_at));
        Ok(assets)
    }

    async fn get(&self, id: Uuid) -> RepoResult<Option<Asset>> {
        Ok(self
            .lock()
            .assets
            .iter()
            .find(|(asset, deleted)| asset.id == id && !deleted)
            .map(|(asset, _)| asset.clone()))
    }

    async fn insert(&self, asset: &Asset) -> RepoResult<()> {
        self.lock().assets.push((asset.clone(), false));
        Ok(())
    }

    async fn update(&self, asset: &Asset) -> RepoResult<()> {
        let mut state = self.lock();
        let slot = state
            .assets
            .iter_mut()
            .find(|(existing, _)| existing.id == asset.id)
            .ok_or(RepoError::NotFound)?;
        slot.0 = asset.clone();
        Ok(())
    }

    async fn soft_delete(&self, id: Uuid, _actor: &str, _now: DateTime<Utc>) -> RepoResult<bool> {
        let mut state = self.lock();
        match state
            .assets
            .iter_mut()
            .find(|(asset, deleted)| asset.id == id && !deleted)
        {
            Some(slot) => {
                slot.1 = true;
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

#[async_trait]
impl RenderRepository for MemoryStore {
    async fn transact(
        &self,
        project_id: Uuid,
        expected_version: Option<i32>,
        focus_task: Option<Uuid>,
        plan: RenderPlan<'_>,
    ) -> AppResult<Project> {
        let mut state = self.lock();
        let project = state
            .projects
            .get(&project_id)
            .cloned()
            .ok_or(AppError::NotFound("project"))?;
        if expected_version.is_some_and(|version| version != project.version) {
            return Err(AppError::VersionConflict);
        }
        let scenes: Vec<SceneRender> = state
            .renders
            .values()
            .filter(|render| render.project_id == project_id)
            .cloned()
            .collect();
        let latest_compose = state
            .tasks
            .iter()
            .filter(|t| t.project_id == project_id && t.kind == TaskKind::Compose)
            .max_by_key(|t| (t.created_at, t.id))
            .map(|t| t.id);
        let tasks: Vec<Task> = state
            .tasks
            .iter()
            .filter(|t| {
                t.project_id == project_id
                    && (t.is_active() || Some(t.id) == focus_task || Some(t.id) == latest_compose)
            })
            .cloned()
            .collect();
        let write = plan(RenderState {
            project: project.clone(),
            scenes,
            tasks,
        })?;

        // Validate the whole write before applying any of it.
        let mut next_tasks = state.tasks.clone();
        for task in &write.update_tasks {
            let slot = next_tasks
                .iter_mut()
                .find(|t| t.id == task.id)
                .ok_or_else(|| AppError::Internal("update of an unknown task".into()))?;
            *slot = task.clone();
        }
        for task in &write.insert_tasks {
            if violates_one_active(&next_tasks, task) {
                return Err(AppError::Internal(
                    "tasks_one_active_idx: an active task exists for this scene and kind".into(),
                ));
            }
            next_tasks.push(task.clone());
        }
        let stored = match write.project {
            Some(mut next) => {
                if write.bump_version {
                    next.version = project.version + 1;
                } else {
                    next.version = project.version;
                }
                state.projects.insert(project_id, next.clone());
                next
            }
            None => project,
        };
        state.tasks = next_tasks;
        for scene in write.scenes {
            state
                .renders
                .insert((scene.project_id, scene.scene_id), scene);
        }
        state.events.extend(write.history);
        Ok(stored)
    }

    async fn snapshot(&self, project_id: Uuid) -> RepoResult<(Vec<SceneRender>, Vec<Task>)> {
        let state = self.lock();
        let scenes = state
            .renders
            .values()
            .filter(|render| render.project_id == project_id)
            .cloned()
            .collect();
        let latest_compose = state
            .tasks
            .iter()
            .filter(|t| t.project_id == project_id && t.kind == TaskKind::Compose)
            .max_by_key(|t| (t.created_at, t.id))
            .map(|t| t.id);
        let tasks = state
            .tasks
            .iter()
            .filter(|t| {
                t.project_id == project_id && (t.is_active() || Some(t.id) == latest_compose)
            })
            .cloned()
            .collect();
        Ok((scenes, tasks))
    }

    async fn claim(
        &self,
        worker_id: Uuid,
        capabilities: &[Capability],
        now: DateTime<Utc>,
        claim_key: Option<&str>,
    ) -> RepoResult<Option<Task>> {
        let mut state = self.lock();
        if let Some(key) = claim_key {
            let resumed = state
                .tasks
                .iter()
                .find(|task| {
                    task.is_held_by(worker_id)
                        && !task.lease_expired(now)
                        && state.claim_keys.get(&task.id).map(String::as_str) == Some(key)
                })
                .map(|task| task.id);
            if let Some(id) = resumed {
                let task = state
                    .tasks
                    .iter_mut()
                    .find(|task| task.id == id)
                    .ok_or_else(|| other("claimed task vanished"))?;
                task.lease_expires_at = Some(now + chrono::Duration::seconds(LEASE_SECS));
                task.updated_at = now;
                return Ok(Some(task.clone()));
            }
        }
        let next = state
            .tasks
            .iter()
            .filter(|task| claimable(task, capabilities, now))
            .min_by_key(|task| (task.priority, task.created_at, task.id))
            .map(|task| task.id);
        let Some(id) = next else {
            return Ok(None);
        };
        let task = state
            .tasks
            .iter_mut()
            .find(|task| task.id == id)
            .ok_or_else(|| other("claimed task vanished"))?;
        task.lease(worker_id, now);
        let leased = task.clone();
        match claim_key {
            Some(key) => state.claim_keys.insert(id, key.to_string()),
            None => state.claim_keys.remove(&id),
        };
        Ok(Some(leased))
    }

    async fn exhausted_tasks(&self, now: DateTime<Utc>) -> RepoResult<Vec<Task>> {
        Ok(self
            .lock()
            .tasks
            .iter()
            .filter(|task| task.attempts_exhausted(now))
            .cloned()
            .collect())
    }

    async fn get_task(&self, id: Uuid) -> RepoResult<Option<Task>> {
        Ok(self.lock().tasks.iter().find(|task| task.id == id).cloned())
    }

    async fn heartbeat_task(
        &self,
        id: Uuid,
        worker_id: Uuid,
        attempt: Option<i32>,
        progress: f64,
        stage: Option<&str>,
        stage_code: Option<StageCode>,
        lease_until: DateTime<Utc>,
        now: DateTime<Utc>,
    ) -> RepoResult<TaskHeartbeat> {
        let mut state = self.lock();
        let Some(task) = state.tasks.iter_mut().find(|task| task.id == id) else {
            return Ok(TaskHeartbeat::NotFound);
        };
        if !task.is_held_by_attempt(worker_id, attempt) {
            return Ok(TaskHeartbeat::LeaseLost);
        }
        task.stage_code = next_stage_code(task.stage_code, stage, stage_code);
        task.progress = progress;
        if let Some(stage) = stage {
            task.stage = Some(stage.to_string());
        }
        task.lease_expires_at = Some(lease_until);
        task.updated_at = now;
        if let Some(worker) = state.workers.get_mut(&worker_id) {
            worker.last_heartbeat_at = Some(now);
        }
        Ok(TaskHeartbeat::Extended(lease_until))
    }

    async fn release_task(&self, id: Uuid, worker_id: Uuid, now: DateTime<Utc>) -> RepoResult<()> {
        let mut state = self.lock();
        if let Some(task) = state
            .tasks
            .iter_mut()
            .find(|task| task.id == id && task.is_held_by(worker_id))
        {
            task.requeue(now);
            task.attempts = (task.attempts - 1).max(0);
        }
        Ok(())
    }

    async fn queue_counts(&self) -> RepoResult<QueueCounts> {
        let state = self.lock();
        let count = |status| state.tasks.iter().filter(|t| t.status == status).count() as i64;
        Ok(QueueCounts {
            queued: count(TaskStatus::Queued),
            leased: count(TaskStatus::Leased),
        })
    }
}

#[async_trait]
impl WorkerRepository for MemoryStore {
    async fn insert(&self, worker: &Worker) -> RepoResult<()> {
        self.lock().workers.insert(worker.id, worker.clone());
        Ok(())
    }

    async fn get(&self, id: Uuid) -> RepoResult<Option<Worker>> {
        Ok(self.lock().workers.get(&id).cloned())
    }

    async fn list(&self) -> RepoResult<Vec<WorkerListing>> {
        let state = self.lock();
        let mut workers: Vec<&Worker> = state.workers.values().collect();
        workers.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(a.id.cmp(&b.id)));
        Ok(workers
            .into_iter()
            .map(|worker| WorkerListing {
                current_task: state
                    .tasks
                    .iter()
                    .filter(|task| {
                        task.status == TaskStatus::Leased && task.worker_id == Some(worker.id)
                    })
                    .max_by_key(|task| task.updated_at)
                    .cloned(),
                worker: worker.clone(),
            })
            .collect())
    }

    async fn touch(
        &self,
        id: Uuid,
        capabilities: &[Capability],
        version: Option<&str>,
        state_reported: WorkerState,
        now: DateTime<Utc>,
    ) -> RepoResult<()> {
        if let Some(worker) = self.lock().workers.get_mut(&id) {
            worker.capabilities = capabilities.to_vec();
            worker.version = version.map(str::to_string);
            worker.reported_state = state_reported;
            worker.last_heartbeat_at = Some(now);
        }
        Ok(())
    }

    async fn revoke(
        &self,
        id: Uuid,
        _actor: &str,
        now: DateTime<Utc>,
    ) -> RepoResult<Option<Worker>> {
        let mut state = self.lock();
        let Some(worker) = state.workers.get_mut(&id) else {
            return Ok(None);
        };
        worker.revoked_at.get_or_insert(now);
        let revoked = worker.clone();
        for task in state
            .tasks
            .iter_mut()
            .filter(|task| task.status == TaskStatus::Leased && task.worker_id == Some(id))
        {
            task.requeue(now);
        }
        Ok(Some(revoked))
    }
}

#[async_trait]
impl ReadinessProbe for MemoryStore {
    async fn ready(&self) -> bool {
        true
    }
}

/// Object storage that only remembers which keys exist. Tests (and the
/// zero-dependency demo's unit of fakery) "upload" with [`MemoryObjects::put`].
#[derive(Default)]
pub struct MemoryObjects {
    objects: Mutex<HashMap<String, ObjectMeta>>,
}

impl MemoryObjects {
    pub fn new() -> MemoryObjects {
        MemoryObjects::default()
    }

    pub fn put(&self, key: &str, size_bytes: i64) {
        self.objects
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                key.to_string(),
                ObjectMeta {
                    size_bytes,
                    content_type: None,
                },
            );
    }

    pub fn keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .objects
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .keys()
            .cloned()
            .collect();
        keys.sort();
        keys
    }
}

#[async_trait]
impl ObjectStore for MemoryObjects {
    async fn presign_put(
        &self,
        key: &str,
        _content_type: &str,
        _content_length: i64,
        _ttl: std::time::Duration,
    ) -> Result<String, StorageError> {
        Ok(format!("memory://put/{key}"))
    }

    async fn presign_put_unbounded(
        &self,
        key: &str,
        _content_type: &str,
        _ttl: std::time::Duration,
    ) -> Result<String, StorageError> {
        Ok(format!("memory://put/{key}"))
    }

    async fn presign_get(
        &self,
        key: &str,
        _ttl: std::time::Duration,
    ) -> Result<String, StorageError> {
        Ok(format!("memory://get/{key}"))
    }

    async fn head(&self, key: &str) -> Result<Option<ObjectMeta>, StorageError> {
        Ok(self
            .objects
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(key)
            .cloned())
    }
}
