//! Render workers (`docs/worker-protocol.md`): authentication, the claim
//! long poll, task heartbeats, completion and failure, plus the admin's
//! worker management.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde_json::Value;
use uuid::Uuid;

use super::Pipeline;
use super::error::{AppError, AppResult};
use super::ports::{QueueCounts, TaskHeartbeat};
use super::render::RenderActor;
use crate::domain::queue::{
    ATTEMPTS_EXHAUSTED_ERROR, LEASE_EXPIRED_ERROR, LEASE_SECS, MAX_OUTPUT_BYTES, MAX_WAIT_S,
    TASK_URL_TTL_SECS, Task, parse_stage_code, validate_claim_key, validate_failure, validate_meta,
    validate_progress,
};
use crate::domain::types::{Capability, TaskStatus, WorkerState};
use crate::domain::worker::{
    Worker, encode_secret, parse_token, secret_matches, token, validate_name, validate_report,
};

/// A digest no secret matches, compared for unknown workers so the answer
/// takes as long as for a wrong secret.
const NO_SECRET: [u8; 32] = [0; 32];

/// What a worker reports in `/claim` and `/heartbeat`.
pub struct WorkerReport {
    pub capabilities: Vec<Capability>,
    pub version: Option<String>,
    pub state: WorkerState,
}

pub struct ClaimInput {
    pub report: WorkerReport,
    pub wait_s: u64,
    /// Idempotency key of the call: a worker that retries a claim after a
    /// network error sends the same key and gets the same lease back.
    pub claim_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresignedInput {
    pub url: String,
    pub content_type: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresignedOutput {
    pub key: String,
    pub url: String,
    pub content_type: String,
}

/// A leased task with its presigned inputs and outputs.
#[derive(Debug, Clone)]
pub struct ClaimedTask {
    pub task: Task,
    pub inputs: BTreeMap<String, PresignedInput>,
    pub outputs: BTreeMap<String, PresignedOutput>,
}

/// A worker as the admin sees it.
#[derive(Debug, Clone)]
pub struct WorkerInfo {
    pub worker: Worker,
    pub state: WorkerState,
    pub current_task: Option<Task>,
}

pub struct CreatedWorker {
    pub worker: WorkerInfo,
    /// `<id>.<secret>`, shown once.
    pub token: String,
}

fn lease_lost() -> AppError {
    AppError::LeaseLost("this worker no longer holds the task; stop and discard the work".into())
}

impl Pipeline {
    // ----- Admin ------------------------------------------------------------------

    pub async fn create_worker(&self, actor: &str, name: &str) -> AppResult<CreatedWorker> {
        let name = validate_name(name)?;
        let secret = encode_secret(self.entropy.secret());
        let worker = Worker::new(self.ids.new_id(), name, &secret, actor, self.clock.now());
        self.workers.insert(&worker).await?;
        Ok(CreatedWorker {
            token: token(worker.id, &secret),
            worker: WorkerInfo {
                state: worker.state(self.clock.now()),
                worker,
                current_task: None,
            },
        })
    }

    pub async fn list_workers(&self) -> AppResult<(Vec<WorkerInfo>, QueueCounts)> {
        let now = self.clock.now();
        let items = self
            .workers
            .list()
            .await?
            .into_iter()
            .map(|listing| WorkerInfo {
                state: listing.worker.state(now),
                worker: listing.worker,
                current_task: listing.current_task,
            })
            .collect();
        Ok((items, self.render.queue_counts().await?))
    }

    /// Idempotent; the worker's leased tasks go back to the queue.
    pub async fn revoke_worker(&self, actor: &str, id: Uuid) -> AppResult<WorkerInfo> {
        let worker = self
            .workers
            .revoke(id, actor, self.clock.now())
            .await?
            .ok_or(AppError::NotFound("worker"))?;
        Ok(WorkerInfo {
            state: worker.state(self.clock.now()),
            worker,
            current_task: None,
        })
    }

    // ----- Worker calls -------------------------------------------------------------

    /// `Authorization: Worker <id>.<secret>`; every failure is the same
    /// `Unauthorized`.
    pub async fn authenticate_worker(&self, token: &str) -> AppResult<Worker> {
        let Some((id, secret)) = parse_token(token) else {
            return Err(AppError::Unauthorized);
        };
        let worker = self.workers.get(id).await?;
        let digest = worker.as_ref().map_or(&NO_SECRET, |w| &w.secret_sha256);
        let matches = secret_matches(secret, digest);
        match worker {
            Some(worker) if matches && !worker.is_revoked() => Ok(worker),
            _ => Err(AppError::Unauthorized),
        }
    }

    pub async fn worker_heartbeat(&self, worker: &Worker, report: WorkerReport) -> AppResult<()> {
        let (capabilities, version) = validate_report(
            &report.capabilities,
            report.version.as_deref(),
            report.state,
        )?;
        self.workers
            .touch(
                worker.id,
                &capabilities,
                version.as_deref(),
                report.state,
                self.clock.now(),
            )
            .await?;
        Ok(())
    }

    /// Long poll: re-checks about every second for up to `wait_s` seconds.
    pub async fn claim_task(
        &self,
        worker: &Worker,
        input: ClaimInput,
    ) -> AppResult<Option<ClaimedTask>> {
        if input.wait_s > MAX_WAIT_S {
            return Err(AppError::Validation(format!(
                "wait_s must be between 0 and {MAX_WAIT_S}"
            )));
        }
        let claim_key = validate_claim_key(input.claim_key.as_deref())?;
        let report = input.report;
        let (capabilities, version) = validate_report(
            &report.capabilities,
            report.version.as_deref(),
            report.state,
        )?;
        self.workers
            .touch(
                worker.id,
                &capabilities,
                version.as_deref(),
                report.state,
                self.clock.now(),
            )
            .await?;
        for round in 0..=input.wait_s {
            self.fail_exhausted_tasks().await?;
            if let Some(task) = self
                .render
                .claim(
                    worker.id,
                    &capabilities,
                    self.clock.now(),
                    claim_key.as_deref(),
                )
                .await?
            {
                return match self.presign_task(&task).await {
                    Ok(claimed) => Ok(Some(claimed)),
                    Err(error) => {
                        let released = self
                            .render
                            .release_task(task.id, worker.id, self.clock.now())
                            .await;
                        if let Err(release_error) = released {
                            tracing::warn!(%release_error, task_id = %task.id, "could not release a claim");
                        }
                        Err(error)
                    }
                };
            }
            if round < input.wait_s {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
        Ok(None)
    }

    /// Tasks with no attempt left that nobody holds fail permanently, with
    /// the usual project reaction: an expired lease after the last attempt
    /// ("lease expired"), or a task requeued after the last attempt because
    /// its worker was revoked ("attempts exhausted"). The cap is never
    /// exceeded: a fourth attempt is not handed out.
    async fn fail_exhausted_tasks(&self) -> AppResult<()> {
        for task in self.render.exhausted_tasks(self.clock.now()).await? {
            let task_id = task.id;
            let holder = task.worker_id.unwrap_or_default();
            let reason = if task.status == TaskStatus::Queued {
                ATTEMPTS_EXHAUSTED_ERROR
            } else {
                LEASE_EXPIRED_ERROR
            };
            let result = self
                .on_board(
                    task.project_id,
                    None,
                    Some(task_id),
                    RenderActor::Worker(holder),
                    Box::new(move |board, ctx| {
                        let still_exhausted = board
                            .task(task_id)
                            .is_some_and(|task| task.attempts_exhausted(ctx.now));
                        if still_exhausted {
                            board.fail(task_id, reason, false, ctx.now);
                        }
                        Ok(())
                    }),
                )
                .await;
            if let Err(error) = result {
                tracing::warn!(%error, %task_id, "could not fail an expired lease");
            }
        }
        Ok(())
    }

    async fn presign_task(&self, task: &Task) -> AppResult<ClaimedTask> {
        let ttl = Duration::from_secs(TASK_URL_TTL_SECS);
        let mut inputs = BTreeMap::new();
        for (name, source) in &task.sources {
            let url = self.storage.presign_get(&source.key, ttl).await?;
            inputs.insert(
                name.clone(),
                PresignedInput {
                    url,
                    content_type: source.content_type.clone(),
                },
            );
        }
        let mut outputs = BTreeMap::new();
        for (name, object) in task.output_keys() {
            let url = self
                .storage
                .presign_put_unbounded(&object.key, &object.content_type, ttl)
                .await?;
            outputs.insert(
                name,
                PresignedOutput {
                    key: object.key,
                    url,
                    content_type: object.content_type,
                },
            );
        }
        Ok(ClaimedTask {
            task: task.clone(),
            inputs,
            outputs,
        })
    }

    /// Extends the lease by 180 s; returns the new expiry.
    pub async fn task_heartbeat(
        &self,
        worker: &Worker,
        task_id: Uuid,
        attempt: Option<i32>,
        progress: f64,
        stage: Option<&str>,
        stage_code: Option<&str>,
    ) -> AppResult<DateTime<Utc>> {
        let (progress, stage) = validate_progress(progress, stage)?;
        let stage_code = parse_stage_code(stage_code);
        let now = self.clock.now();
        let until = now + chrono::Duration::seconds(LEASE_SECS);
        match self
            .render
            .heartbeat_task(
                task_id,
                worker.id,
                attempt,
                progress,
                stage.as_deref(),
                stage_code,
                until,
                now,
            )
            .await?
        {
            TaskHeartbeat::Extended(at) => Ok(at),
            TaskHeartbeat::LeaseLost => Err(lease_lost()),
            TaskHeartbeat::NotFound => Err(AppError::NotFound("task")),
        }
    }

    pub async fn complete_task(
        &self,
        worker: &Worker,
        task_id: Uuid,
        attempt: Option<i32>,
        outputs: BTreeMap<String, String>,
        meta: Option<Value>,
    ) -> AppResult<()> {
        let task = self
            .render
            .get_task(task_id)
            .await?
            .ok_or(AppError::NotFound("task"))?;
        if task.status == TaskStatus::Done
            && task.worker_id == Some(worker.id)
            && attempt.is_none_or(|attempt| attempt == task.attempts)
        {
            return Ok(());
        }
        if !task.is_held_by_attempt(worker.id, attempt) {
            return Err(lease_lost());
        }
        let expected = task.output_keys();
        if let Some(name) = outputs.keys().find(|name| !expected.contains_key(*name)) {
            return Err(AppError::Validation(format!(
                "outputs.{name} is not an output of this task"
            )));
        }
        for (name, object) in &expected {
            match outputs.get(name) {
                Some(key) if *key == object.key => {}
                Some(_) => {
                    return Err(AppError::OutputMissing(format!(
                        "outputs.{name} must be the key the claim assigned"
                    )));
                }
                None => {
                    return Err(AppError::OutputMissing(format!(
                        "outputs.{name} is missing"
                    )));
                }
            }
        }
        let project = self.load_project(task.project_id).await?;
        let duration_s = validate_meta(task.kind, project.format, meta.as_ref())?;
        for (name, object) in &expected {
            match self.storage.head(&object.key).await? {
                None => {
                    return Err(AppError::OutputMissing(format!(
                        "{name} was not uploaded to its key"
                    )));
                }
                Some(meta) if meta.size_bytes > MAX_OUTPUT_BYTES => {
                    return Err(AppError::OutputMissing(format!(
                        "{name} is larger than {} MiB",
                        MAX_OUTPUT_BYTES / 1024 / 1024
                    )));
                }
                Some(_) => {}
            }
        }
        let worker_id = worker.id;
        self.on_board(
            task.project_id,
            None,
            Some(task_id),
            RenderActor::Worker(worker_id),
            Box::new(move |board, ctx| {
                let Some(current) = board.task(task_id) else {
                    return Err(lease_lost());
                };
                if current.status == TaskStatus::Done
                    && current.worker_id == Some(worker_id)
                    && attempt.is_none_or(|attempt| attempt == current.attempts)
                {
                    return Ok(());
                }
                if !current.is_held_by_attempt(worker_id, attempt) {
                    return Err(lease_lost());
                }
                board.complete(task_id, meta, duration_s, ctx)?;
                Ok(())
            }),
        )
        .await?;
        Ok(())
    }

    /// Returns whether the task went back to the queue.
    pub async fn fail_task(
        &self,
        worker: &Worker,
        task_id: Uuid,
        attempt: Option<i32>,
        error: &str,
        retryable: bool,
    ) -> AppResult<bool> {
        let error = validate_failure(error)?;
        let task = self
            .render
            .get_task(task_id)
            .await?
            .ok_or(AppError::NotFound("task"))?;
        if !task.is_held_by_attempt(worker.id, attempt) {
            return Err(lease_lost());
        }
        let worker_id = worker.id;
        let requeued = AtomicBool::new(false);
        let flag = &requeued;
        self.on_board(
            task.project_id,
            None,
            Some(task_id),
            RenderActor::Worker(worker_id),
            Box::new(move |board, ctx| {
                if !board
                    .task(task_id)
                    .is_some_and(|task| task.is_held_by_attempt(worker_id, attempt))
                {
                    return Err(lease_lost());
                }
                let again = board.fail(task_id, &error, retryable, ctx.now);
                flag.store(again, Ordering::SeqCst);
                Ok(())
            }),
        )
        .await?;
        Ok(requeued.load(Ordering::SeqCst))
    }
}
