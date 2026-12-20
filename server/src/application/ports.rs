//! Ports: the traits the application depends on. Infrastructure implements
//! them (Postgres, S3, local disk, in-memory).

use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use uuid::Uuid;

use super::error::AppResult;
use crate::domain::asset::Asset;
use crate::domain::board::SceneRender;
use crate::domain::project::{Project, ProjectEvent, Scene};
use crate::domain::queue::Task;
use crate::domain::types::{Capability, StageCode, WorkerState};
use crate::domain::worker::Worker;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RepoError {
    #[error("not found")]
    NotFound,
    #[error("version conflict")]
    VersionConflict,
    #[error("storage error: {0}")]
    Other(String),
}

pub type RepoResult<T> = Result<T, RepoError>;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StorageError {
    #[error("object storage is not configured")]
    NotConfigured,
    #[error("{0}")]
    Failed(String),
}

// ----- Time, ids, randomness ----------------------------------------------------

pub trait Clock: Send + Sync {
    fn now(&self) -> DateTime<Utc>;
}

pub trait IdGen: Send + Sync {
    fn new_id(&self) -> Uuid;
}

pub trait Entropy: Send + Sync {
    /// 32 random bytes: the secret half of a worker token.
    fn secret(&self) -> [u8; 32];
    /// A render seed (`u32`).
    fn seed(&self) -> u32;
}

// ----- Object storage -----------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectMeta {
    pub size_bytes: i64,
    pub content_type: Option<String>,
}

/// Presigned access to media. Workers and browsers talk to the store
/// directly; the server only signs and checks.
#[async_trait]
pub trait ObjectStore: Send + Sync {
    /// A PUT URL for a client upload whose size is known (and signed).
    async fn presign_put(
        &self,
        key: &str,
        content_type: &str,
        content_length: i64,
        ttl: Duration,
    ) -> Result<String, StorageError>;
    /// A PUT URL for a worker output whose size is not known up front.
    async fn presign_put_unbounded(
        &self,
        key: &str,
        content_type: &str,
        ttl: Duration,
    ) -> Result<String, StorageError>;
    async fn presign_get(&self, key: &str, ttl: Duration) -> Result<String, StorageError>;
    /// `None` when the object does not exist.
    async fn head(&self, key: &str) -> Result<Option<ObjectMeta>, StorageError>;
}

// ----- Projects -----------------------------------------------------------------

#[async_trait]
pub trait ProjectRepository: Send + Sync {
    async fn insert(&self, project: &Project, event: &ProjectEvent) -> RepoResult<()>;
    async fn get(&self, id: Uuid) -> RepoResult<Option<Project>>;
    /// Newest first.
    async fn list(&self, limit: i64) -> RepoResult<Vec<Project>>;
    /// Oldest first.
    async fn history(&self, id: Uuid) -> RepoResult<Vec<ProjectEvent>>;
    /// Compare-and-swap on `expected_version`: stores a draft's title and
    /// scenes, bumps the version and appends `event`. `VersionConflict` when
    /// the stored version differs.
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
    ) -> RepoResult<Project>;
}

#[async_trait]
pub trait AssetRepository: Send + Sync {
    /// Live (not deleted) assets, newest first.
    async fn list(&self) -> RepoResult<Vec<Asset>>;
    async fn get(&self, id: Uuid) -> RepoResult<Option<Asset>>;
    async fn insert(&self, asset: &Asset) -> RepoResult<()>;
    async fn update(&self, asset: &Asset) -> RepoResult<()>;
    /// Soft delete: tasks already queued keep their object keys. Returns
    /// false when there was no live asset.
    async fn soft_delete(&self, id: Uuid, actor: &str, now: DateTime<Utc>) -> RepoResult<bool>;
}

// ----- Render queue --------------------------------------------------------------

/// The render state of one project, read under its row lock.
#[derive(Debug, Clone)]
pub struct RenderState {
    pub project: Project,
    pub scenes: Vec<SceneRender>,
    /// Every queued or leased task of the project, its latest compose and the
    /// focused task (whatever their status).
    pub tasks: Vec<Task>,
}

/// What a plan stores in the same transaction.
#[derive(Debug, Clone, Default)]
pub struct RenderWrite {
    /// The new project state; `None` leaves the row alone.
    pub project: Option<Project>,
    /// Bump `version` (every admin action and every worker-driven status
    /// change; not per-scene media updates, so the UI's drafts do not
    /// conflict with every render tick).
    pub bump_version: bool,
    /// Upserted by `(project_id, scene_id)`.
    pub scenes: Vec<SceneRender>,
    pub insert_tasks: Vec<Task>,
    pub update_tasks: Vec<Task>,
    pub history: Vec<ProjectEvent>,
}

/// A pure planning step run inside the repository transaction.
pub type RenderPlan<'a> = Box<dyn FnOnce(RenderState) -> AppResult<RenderWrite> + Send + 'a>;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueueCounts {
    pub queued: i64,
    pub leased: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TaskHeartbeat {
    /// The lease now runs until this instant.
    Extended(DateTime<Utc>),
    /// The worker does not hold the task (any more).
    LeaseLost,
    NotFound,
}

#[async_trait]
pub trait RenderRepository: Send + Sync {
    /// Locks the project row (`FOR UPDATE`), checks `expected_version` when
    /// given (`VersionConflict` otherwise), loads the render state, runs
    /// `plan` and applies its write, all in one transaction. Returns the
    /// project as stored afterwards. Errors from the plan roll back.
    async fn transact(
        &self,
        project_id: Uuid,
        expected_version: Option<i32>,
        focus_task: Option<Uuid>,
        plan: RenderPlan<'_>,
    ) -> AppResult<Project>;
    /// Render rows plus the active tasks and the latest compose, for reads.
    async fn snapshot(&self, project_id: Uuid) -> RepoResult<(Vec<SceneRender>, Vec<Task>)>;
    /// Leases the first claimable task whose requirements `capabilities`
    /// cover: `queued`, or `leased` with an expired lease, in both cases with
    /// fewer than `MAX_ATTEMPTS` attempts used. Priority, then age. Skips rows
    /// locked by concurrent claims.
    ///
    /// `claim_key` makes a retried claim idempotent: when `worker_id` already
    /// holds a live lease that was taken with the same key (the response was
    /// lost), that lease is renewed and returned instead of leasing another
    /// task and burning an attempt.
    async fn claim(
        &self,
        worker_id: Uuid,
        capabilities: &[Capability],
        now: DateTime<Utc>,
        claim_key: Option<&str>,
    ) -> RepoResult<Option<Task>>;
    /// Tasks nobody can finish with no attempt left: leased with an expired
    /// lease, or queued again (a revoked worker) after the last attempt.
    async fn exhausted_tasks(&self, now: DateTime<Utc>) -> RepoResult<Vec<Task>>;
    async fn get_task(&self, id: Uuid) -> RepoResult<Option<Task>>;
    /// Stores progress and extends the lease when `worker_id` holds it (and,
    /// when `attempt` is given, holds that attempt). The stage code follows
    /// `domain::queue::next_stage_code`.
    #[allow(clippy::too_many_arguments)]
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
    ) -> RepoResult<TaskHeartbeat>;
    /// Undoes a claim that could not be handed out (presigning failed): back
    /// to `queued` with the attempt not counted.
    async fn release_task(&self, id: Uuid, worker_id: Uuid, now: DateTime<Utc>) -> RepoResult<()>;
    /// Over all projects.
    async fn queue_counts(&self) -> RepoResult<QueueCounts>;
}

/// A worker with the task it currently holds.
#[derive(Debug, Clone)]
pub struct WorkerListing {
    pub worker: Worker,
    pub current_task: Option<Task>,
}

#[async_trait]
pub trait WorkerRepository: Send + Sync {
    async fn insert(&self, worker: &Worker) -> RepoResult<()>;
    async fn get(&self, id: Uuid) -> RepoResult<Option<Worker>>;
    /// Newest first.
    async fn list(&self) -> RepoResult<Vec<WorkerListing>>;
    /// Records a claim or heartbeat.
    async fn touch(
        &self,
        id: Uuid,
        capabilities: &[Capability],
        version: Option<&str>,
        state: WorkerState,
        now: DateTime<Utc>,
    ) -> RepoResult<()>;
    /// Idempotent. In the same transaction the worker's leased tasks go back
    /// to `queued` (attempts kept, so the cap still applies). `None` for an unknown worker.
    async fn revoke(&self, id: Uuid, actor: &str, now: DateTime<Utc>)
    -> RepoResult<Option<Worker>>;
}

/// Readiness of the backing stores for `/healthz`.
#[async_trait]
pub trait ReadinessProbe: Send + Sync {
    async fn ready(&self) -> bool;
}
