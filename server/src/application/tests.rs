//! Use-case tests over the in-memory store, an in-memory object store and a
//! manual clock. They exercise the whole flow the HTTP layer exposes,
//! including the lease, retry and idempotency rules.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use serde_json::json;
use uuid::Uuid;

use super::assets::UploadRequest;
use super::error::AppError;
use super::ports::{Clock, Entropy, IdGen};
use super::projects::{CreateProject, SaveScenes};
use super::render::{RegenerateKeyframeInput, RerenderClipInput};
use super::workers::{ClaimInput, ClaimedTask, WorkerReport};
use super::{Pipeline, ProjectDetails, Settings};
use crate::domain::project::SceneInput;
use crate::domain::queue::{LEASE_SECS, MAX_ATTEMPTS};
use crate::domain::types::{
    AssetKind, Capability, Format, KeyframeModel, MediaStatus, ProjectStatus, SceneKind, TaskKind,
    WorkerState,
};
use crate::domain::worker::Worker;
use crate::infrastructure::memory::{MemoryObjects, MemoryStore};

struct ManualClock(Mutex<DateTime<Utc>>);

impl ManualClock {
    fn advance(&self, seconds: i64) {
        *self.0.lock().unwrap() += Duration::seconds(seconds);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> DateTime<Utc> {
        *self.0.lock().unwrap()
    }
}

struct CountingIds(AtomicU64);

impl IdGen for CountingIds {
    fn new_id(&self) -> Uuid {
        Uuid::from_u128(u128::from(self.0.fetch_add(1, Ordering::SeqCst)))
    }
}

struct CountingEntropy(AtomicU32);

impl Entropy for CountingEntropy {
    fn secret(&self) -> [u8; 32] {
        [self.0.fetch_add(1, Ordering::SeqCst) as u8; 32]
    }

    fn seed(&self) -> u32 {
        self.0.fetch_add(1, Ordering::SeqCst)
    }
}

struct Harness {
    pipeline: Pipeline,
    objects: Arc<MemoryObjects>,
    clock: Arc<ManualClock>,
}

const ALL: [Capability; 3] = [Capability::Comfyui, Capability::Ffmpeg, Capability::Chrome];
const NO_GPU: [Capability; 2] = [Capability::Ffmpeg, Capability::Chrome];

fn harness() -> Harness {
    let store = Arc::new(MemoryStore::new());
    let objects = Arc::new(MemoryObjects::new());
    let clock = Arc::new(ManualClock(Mutex::new(
        DateTime::parse_from_rfc3339("2026-01-15T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc),
    )));
    let pipeline = Pipeline {
        projects: store.clone(),
        assets: store.clone(),
        render: store.clone(),
        workers: store,
        storage: objects.clone(),
        clock: clock.clone(),
        ids: Arc::new(CountingIds(AtomicU64::new(1000))),
        entropy: Arc::new(CountingEntropy(AtomicU32::new(1))),
        settings: Settings::default(),
    };
    Harness {
        pipeline,
        objects,
        clock,
    }
}

fn scene(kind: SceneKind) -> SceneInput {
    SceneInput {
        id: None,
        kind,
        duration_s: 3.0,
        prompt: kind
            .uses_prompt()
            .then(|| "a lighthouse at dusk".to_string()),
        motion: None,
        device: None,
        asset_id: None,
        overlay: kind
            .is_text_card()
            .then(|| crate::domain::project::Overlay {
                template: crate::domain::types::OverlayTemplate::Caption,
                title: Some("The end".into()),
                lines: vec![],
            }),
    }
}

impl Harness {
    async fn project(&self, format: Format) -> ProjectDetails {
        self.pipeline
            .create_project(
                "alice",
                CreateProject {
                    title: "Demo".into(),
                    format,
                    keyframe_model: KeyframeModel::Local,
                    scenes: vec![
                        scene(SceneKind::Generated),
                        scene(SceneKind::Generated),
                        scene(SceneKind::TextCard),
                    ],
                },
            )
            .await
            .unwrap()
    }

    async fn worker(&self, name: &str) -> Worker {
        let created = self.pipeline.create_worker("alice", name).await.unwrap();
        self.pipeline
            .authenticate_worker(&created.token)
            .await
            .unwrap()
    }

    async fn claim(&self, worker: &Worker, capabilities: &[Capability]) -> Option<ClaimedTask> {
        self.claim_as(worker, capabilities, WorkerState::Online)
            .await
    }

    async fn claim_as(
        &self,
        worker: &Worker,
        capabilities: &[Capability],
        state: WorkerState,
    ) -> Option<ClaimedTask> {
        self.claim_keyed(worker, capabilities, state, None).await
    }

    async fn claim_keyed(
        &self,
        worker: &Worker,
        capabilities: &[Capability],
        state: WorkerState,
        claim_key: Option<&str>,
    ) -> Option<ClaimedTask> {
        self.pipeline
            .claim_task(
                worker,
                ClaimInput {
                    report: WorkerReport {
                        capabilities: capabilities.to_vec(),
                        version: Some("test".into()),
                        state,
                    },
                    wait_s: 0,
                    claim_key: claim_key.map(str::to_string),
                },
            )
            .await
            .unwrap()
    }

    /// Uploads every output of the claim, then completes it.
    async fn finish(&self, worker: &Worker, claimed: &ClaimedTask) -> Result<(), AppError> {
        let outputs = self.upload_outputs(claimed);
        let meta = match claimed.task.kind {
            TaskKind::Keyframe => None,
            _ => Some(json!({"duration_s": 4.0})),
        };
        self.pipeline
            .complete_task(worker, claimed.task.id, None, outputs, meta)
            .await
    }

    fn upload_outputs(&self, claimed: &ClaimedTask) -> BTreeMap<String, String> {
        claimed
            .outputs
            .iter()
            .map(|(name, output)| {
                self.objects.put(&output.key, 2048);
                (name.clone(), output.key.clone())
            })
            .collect()
    }

    /// Claims and completes tasks until the worker finds none.
    async fn drain(&self, worker: &Worker, capabilities: &[Capability]) -> Vec<TaskKind> {
        let mut done = Vec::new();
        while let Some(claimed) = self.claim(worker, capabilities).await {
            self.finish(worker, &claimed).await.unwrap();
            done.push(claimed.task.kind);
        }
        done
    }

    async fn reload(&self, project: &ProjectDetails) -> ProjectDetails {
        self.pipeline.get_project(project.project.id).await.unwrap()
    }
}

fn version(details: &ProjectDetails) -> i32 {
    details.project.version
}

fn event_kinds(details: &ProjectDetails) -> Vec<&str> {
    details.events.iter().map(|e| e.kind.as_str()).collect()
}

#[tokio::test]
async fn a_video_walks_every_gate_to_ready() {
    let h = harness();
    let worker = h.worker("gpu-1").await;
    let project = h.project(Format::Video).await;
    assert_eq!(project.project.status, ProjectStatus::Draft);

    let project = h
        .pipeline
        .submit_project("alice", project.project.id, version(&project))
        .await
        .unwrap();
    assert_eq!(project.project.status, ProjectStatus::Keyframes);

    let kinds = h.drain(&worker, &ALL).await;
    assert_eq!(kinds, vec![TaskKind::Keyframe; 3]);
    let project = h.reload(&project).await;
    assert_eq!(project.project.status, ProjectStatus::KeyframesReview);

    let project = h
        .pipeline
        .approve_keyframes("alice", project.project.id, version(&project))
        .await
        .unwrap();
    assert_eq!(project.project.status, ProjectStatus::Rendering);

    // Three clips, then the compose queues itself.
    let kinds = h.drain(&worker, &ALL).await;
    assert_eq!(
        kinds,
        [vec![TaskKind::Clip; 3], vec![TaskKind::Compose]].concat()
    );
    let project = h.reload(&project).await;
    assert_eq!(project.project.status, ProjectStatus::FinalReview);
    let media = project.final_media.as_ref().expect("final media");
    assert!(media.video_url.is_some());
    assert!(media.poster_url.is_some());

    let project = h
        .pipeline
        .approve_final("alice", project.project.id, version(&project))
        .await
        .unwrap();
    assert_eq!(project.project.status, ProjectStatus::Ready);
    let kinds = event_kinds(&project);
    assert_eq!(kinds.first(), Some(&"created"));
    assert!(kinds.contains(&"keyframes_ready"));
    assert!(kinds.contains(&"final_ready"));
    assert_eq!(kinds.last(), Some(&"final_approved"));
}

#[tokio::test]
async fn slides_skip_clips_and_compose_after_gate_two() {
    let h = harness();
    let worker = h.worker("gpu-1").await;
    let project = h.project(Format::Slides).await;
    let project = h
        .pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    h.drain(&worker, &ALL).await;
    let project = h.reload(&project).await;
    h.pipeline
        .approve_keyframes("alice", project.project.id, version(&project))
        .await
        .unwrap();
    assert_eq!(h.drain(&worker, &ALL).await, vec![TaskKind::Compose]);
    let project = h.reload(&project).await;
    assert_eq!(project.project.status, ProjectStatus::FinalReview);
    assert_eq!(project.final_media.unwrap().slides.len(), 3);
}

#[tokio::test]
async fn tasks_go_only_to_workers_with_the_capabilities() {
    let h = harness();
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();

    // A worker with the GPU reported busy advertises no ComfyUI: it can only
    // take the template-rendered text card.
    let busy = h.worker("shared-gpu").await;
    let kinds = h
        .claim_as(&busy, &NO_GPU, WorkerState::GpuBusy)
        .await
        .map(|claimed| (claimed.task.kind, claimed.task.requires.clone()))
        .expect("the text card is claimable");
    assert_eq!(kinds.0, TaskKind::Keyframe);
    assert!(!kinds.1.contains(&Capability::Comfyui));
    assert!(
        h.claim_as(&busy, &NO_GPU, WorkerState::GpuBusy)
            .await
            .is_none(),
        "the generated keyframes need ComfyUI"
    );

    let (workers, queue) = h.pipeline.list_workers().await.unwrap();
    assert_eq!(workers[0].state, WorkerState::GpuBusy);
    assert_eq!(queue.queued, 2);
    assert_eq!(queue.leased, 1);

    // Once the GPU frees up, the same worker takes them.
    let claimed = h.claim(&busy, &ALL).await.unwrap();
    assert!(claimed.task.requires.contains(&Capability::Comfyui));
}

#[tokio::test]
async fn an_expired_lease_is_reclaimed_by_another_worker() {
    let h = harness();
    let slow = h.worker("slow").await;
    let fast = h.worker("fast").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();

    let first = h.claim(&slow, &NO_GPU).await.unwrap();
    assert_eq!(first.task.attempts, 1);
    assert!(h.claim(&fast, &NO_GPU).await.is_none(), "still leased");

    h.clock.advance(LEASE_SECS + 1);
    let second = h.claim(&fast, &NO_GPU).await.unwrap();
    assert_eq!(second.task.id, first.task.id);
    assert_eq!(second.task.attempts, 2);
    // The output key is per attempt, so the two attempts cannot overwrite
    // each other.
    assert_ne!(
        first.outputs["keyframe"].key,
        second.outputs["keyframe"].key
    );

    // The slow worker lost the lease: heartbeat and result are refused.
    assert!(matches!(
        h.pipeline
            .task_heartbeat(&slow, first.task.id, None, 0.5, None, None)
            .await,
        Err(AppError::LeaseLost(_))
    ));
    assert!(matches!(
        h.finish(&slow, &first).await,
        Err(AppError::LeaseLost(_))
    ));
    h.finish(&fast, &second).await.unwrap();
}

#[tokio::test]
async fn heartbeats_keep_a_slow_task_leased() {
    let h = harness();
    let slow = h.worker("slow").await;
    let other = h.worker("other").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();

    let claimed = h.claim(&slow, &NO_GPU).await.unwrap();
    for _ in 0..4 {
        h.clock.advance(LEASE_SECS - 20);
        let until = h
            .pipeline
            .task_heartbeat(
                &slow,
                claimed.task.id,
                None,
                0.4,
                Some("working"),
                Some("prepare"),
            )
            .await
            .unwrap();
        assert!(until > h.clock.now());
        assert!(h.claim(&other, &NO_GPU).await.is_none());
    }
    h.finish(&slow, &claimed).await.unwrap();
}

#[tokio::test]
async fn a_task_that_runs_out_of_attempts_fails_with_lease_expired() {
    let h = harness();
    let worker = h.worker("flaky").await;
    let project = h.project(Format::Video).await;
    let project = h
        .pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();

    for attempt in 1..=MAX_ATTEMPTS {
        let claimed = h.claim(&worker, &NO_GPU).await.unwrap();
        assert_eq!(claimed.task.attempts, attempt);
        h.clock.advance(LEASE_SECS + 1);
    }
    // The next claim finds the exhausted lease and fails it instead.
    assert!(h.claim(&worker, &NO_GPU).await.is_none());

    let project = h.reload(&project).await;
    let render = project.render.clone().unwrap();
    let failed: Vec<_> = render
        .scenes
        .iter()
        .filter(|scene| scene.keyframe.status == MediaStatus::Failed)
        .collect();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].keyframe.error.as_deref(), Some("lease expired"));
    assert!(event_kinds(&project).contains(&"keyframe_failed"));
}

#[tokio::test]
async fn retryable_failures_requeue_until_the_attempts_run_out() {
    let h = harness();
    let worker = h.worker("w").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();

    for attempt in 1..=MAX_ATTEMPTS {
        let claimed = h.claim(&worker, &NO_GPU).await.unwrap();
        assert_eq!(claimed.task.attempts, attempt);
        let requeued = h
            .pipeline
            .fail_task(&worker, claimed.task.id, None, "out of memory", true)
            .await
            .unwrap();
        assert_eq!(requeued, attempt < MAX_ATTEMPTS, "attempt {attempt}");
    }
    assert!(h.claim(&worker, &NO_GPU).await.is_none());
    let render = h.reload(&project).await.render.unwrap();
    assert!(
        render
            .scenes
            .iter()
            .any(|scene| scene.keyframe.status == MediaStatus::Failed)
    );
}

#[tokio::test]
async fn a_permanent_failure_is_not_retried() {
    let h = harness();
    let worker = h.worker("w").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    let claimed = h.claim(&worker, &NO_GPU).await.unwrap();
    let requeued = h
        .pipeline
        .fail_task(&worker, claimed.task.id, None, "invalid input", false)
        .await
        .unwrap();
    assert!(!requeued);
    assert!(h.claim(&worker, &NO_GPU).await.is_none());
}

#[tokio::test]
async fn completing_twice_is_a_no_op() {
    let h = harness();
    let worker = h.worker("w").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    let claimed = h.claim(&worker, &NO_GPU).await.unwrap();
    h.finish(&worker, &claimed).await.unwrap();
    let before = h.reload(&project).await;
    // The worker's retry after a lost response.
    h.finish(&worker, &claimed).await.unwrap();
    let after = h.reload(&project).await;
    assert_eq!(version(&before), version(&after));
    assert_eq!(before.events.len(), after.events.len());
}

#[tokio::test]
async fn completion_needs_the_assigned_outputs_in_storage() {
    let h = harness();
    let worker = h.worker("w").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    let claimed = h.claim(&worker, &NO_GPU).await.unwrap();
    let key = claimed.outputs["keyframe"].key.clone();

    let missing = BTreeMap::new();
    assert!(matches!(
        h.pipeline
            .complete_task(&worker, claimed.task.id, None, missing, None)
            .await,
        Err(AppError::OutputMissing(_))
    ));
    // Right key, nothing uploaded.
    let outputs = BTreeMap::from([("keyframe".to_string(), key.clone())]);
    assert!(matches!(
        h.pipeline
            .complete_task(&worker, claimed.task.id, None, outputs.clone(), None)
            .await,
        Err(AppError::OutputMissing(_))
    ));
    // A key the claim did not assign.
    let forged = BTreeMap::from([("keyframe".to_string(), "pipeline/other.png".to_string())]);
    assert!(matches!(
        h.pipeline
            .complete_task(&worker, claimed.task.id, None, forged, None)
            .await,
        Err(AppError::OutputMissing(_))
    ));
    // An output the task does not have.
    let extra = BTreeMap::from([("clip".to_string(), key.clone())]);
    assert!(matches!(
        h.pipeline
            .complete_task(&worker, claimed.task.id, None, extra, None)
            .await,
        Err(AppError::Validation(_))
    ));
    h.objects.put(&key, 10);
    h.pipeline
        .complete_task(&worker, claimed.task.id, None, outputs, None)
        .await
        .unwrap();
}

#[tokio::test]
async fn clips_need_a_duration() {
    let h = harness();
    let worker = h.worker("w").await;
    let project = h.project(Format::Video).await;
    let project = h
        .pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    h.drain(&worker, &ALL).await;
    let project = h.reload(&project).await;
    h.pipeline
        .approve_keyframes("alice", project.project.id, version(&project))
        .await
        .unwrap();
    let claimed = h.claim(&worker, &ALL).await.unwrap();
    assert_eq!(claimed.task.kind, TaskKind::Clip);
    let outputs = h.upload_outputs(&claimed);
    assert!(matches!(
        h.pipeline
            .complete_task(&worker, claimed.task.id, None, outputs, None)
            .await,
        Err(AppError::Validation(_))
    ));
}

#[tokio::test]
async fn a_revoked_worker_loses_its_task_and_its_access() {
    let h = harness();
    let doomed = h.worker("doomed").await;
    let other = h.worker("other").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    let claimed = h.claim(&doomed, &NO_GPU).await.unwrap();

    h.pipeline.revoke_worker("alice", doomed.id).await.unwrap();
    // Idempotent.
    h.pipeline.revoke_worker("alice", doomed.id).await.unwrap();

    let again = h.claim(&other, &NO_GPU).await.unwrap();
    assert_eq!(again.task.id, claimed.task.id);
    assert_eq!(again.task.attempts, 2, "attempts survive the requeue");
    assert!(matches!(
        h.finish(&doomed, &claimed).await,
        Err(AppError::LeaseLost(_))
    ));
    let (workers, _) = h.pipeline.list_workers().await.unwrap();
    let revoked = workers.iter().find(|w| w.worker.id == doomed.id).unwrap();
    assert_eq!(revoked.state, WorkerState::Revoked);
}

#[tokio::test]
async fn a_stale_attempt_of_the_same_worker_cannot_touch_the_next_attempt() {
    let h = harness();
    let worker = h.worker("gpu-1").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();

    // Attempt 1 hangs; its lease runs out and the same worker (token) leases
    // attempt 2 while the stale process of attempt 1 is still alive.
    let first = h.claim(&worker, &NO_GPU).await.unwrap();
    h.clock.advance(LEASE_SECS + 1);
    let second = h.claim(&worker, &NO_GPU).await.unwrap();
    assert_eq!(first.task.id, second.task.id);
    assert_eq!((first.task.attempts, second.task.attempts), (1, 2));
    let task_id = second.task.id;

    assert!(matches!(
        h.pipeline
            .task_heartbeat(&worker, task_id, Some(1), 0.9, Some("stale"), None)
            .await,
        Err(AppError::LeaseLost(_))
    ));
    assert!(matches!(
        h.pipeline
            .fail_task(&worker, task_id, Some(1), "stale crash", false)
            .await,
        Err(AppError::LeaseLost(_))
    ));
    let outputs = h.upload_outputs(&first);
    assert!(matches!(
        h.pipeline
            .complete_task(&worker, task_id, Some(1), outputs, None)
            .await,
        Err(AppError::LeaseLost(_))
    ));

    // Attempt 2 is untouched and still works with its own number.
    let task = h.pipeline.render.get_task(task_id).await.unwrap().unwrap();
    assert_eq!(task.status, crate::domain::types::TaskStatus::Leased);
    assert_eq!(task.stage, None, "the stale heartbeat did not land");
    h.pipeline
        .task_heartbeat(&worker, task_id, Some(2), 0.5, None, None)
        .await
        .unwrap();
    let outputs = h.upload_outputs(&second);
    h.pipeline
        .complete_task(&worker, task_id, Some(2), outputs, None)
        .await
        .unwrap();
}

#[tokio::test]
async fn revoking_a_worker_never_grants_a_fourth_attempt() {
    let h = harness();
    let doomed = h.worker("doomed").await;
    let other = h.worker("other").await;
    let project = h.project(Format::Video).await;
    let project = h
        .pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();

    // Two attempts time out, the third is held by the worker that gets
    // revoked: the task is queued again with every attempt used.
    for _ in 1..MAX_ATTEMPTS {
        h.claim(&other, &NO_GPU).await.unwrap();
        h.clock.advance(LEASE_SECS + 1);
    }
    let last = h.claim(&doomed, &NO_GPU).await.unwrap();
    assert_eq!(last.task.attempts, MAX_ATTEMPTS);
    h.pipeline.revoke_worker("alice", doomed.id).await.unwrap();

    assert!(
        h.claim(&other, &NO_GPU).await.is_none(),
        "no attempt beyond the cap"
    );
    let task = h
        .pipeline
        .render
        .get_task(last.task.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(task.attempts, MAX_ATTEMPTS);
    assert_eq!(task.status, crate::domain::types::TaskStatus::Failed);
    let project = h.reload(&project).await;
    let render = project.render.clone().unwrap();
    assert!(render.scenes.iter().any(|scene| {
        scene.keyframe.status == MediaStatus::Failed
            && scene.keyframe.error.as_deref() == Some("attempts exhausted")
    }));
}

#[tokio::test]
async fn a_retried_claim_returns_the_same_lease() {
    let h = harness();
    let worker = h.worker("gpu-1").await;
    let project = h.project(Format::Video).await;
    h.pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();

    let first = h
        .claim_keyed(&worker, &ALL, WorkerState::Online, Some("call-1"))
        .await
        .unwrap();
    // The response was lost; the worker repeats the call with the same key.
    h.clock.advance(30);
    let retry = h
        .claim_keyed(&worker, &ALL, WorkerState::Online, Some("call-1"))
        .await
        .unwrap();
    assert_eq!(retry.task.id, first.task.id);
    assert_eq!(retry.task.attempts, 1, "the retry burns no attempt");
    assert_eq!(retry.outputs["keyframe"].key, first.outputs["keyframe"].key);
    assert!(retry.task.lease_expires_at > first.task.lease_expires_at);

    // A new call (new key) is a new claim and gets the next task.
    let next = h
        .claim_keyed(&worker, &ALL, WorkerState::Online, Some("call-2"))
        .await
        .unwrap();
    assert_ne!(next.task.id, first.task.id);
    // Another worker cannot resume the lease with the same key.
    let other = h.worker("gpu-2").await;
    let theirs = h
        .claim_keyed(&other, &ALL, WorkerState::Online, Some("call-1"))
        .await
        .unwrap();
    assert_ne!(theirs.task.id, first.task.id);
    assert_ne!(theirs.task.id, next.task.id);
}

#[tokio::test]
async fn worker_tokens_are_checked() {
    let h = harness();
    let created = h.pipeline.create_worker("alice", "w").await.unwrap();
    assert!(h.pipeline.authenticate_worker(&created.token).await.is_ok());

    let (id, _) = created.token.split_once('.').unwrap();
    let wrong_secret = format!("{id}.{}", "x".repeat(43));
    for bad in [
        wrong_secret.as_str(),
        "nonsense",
        "",
        &format!("{}.{}", Uuid::from_u128(99), "x".repeat(43)),
    ] {
        assert_eq!(
            h.pipeline.authenticate_worker(bad).await.unwrap_err(),
            AppError::Unauthorized,
            "{bad:?}"
        );
    }
    h.pipeline
        .revoke_worker("alice", created.worker.worker.id)
        .await
        .unwrap();
    assert_eq!(
        h.pipeline
            .authenticate_worker(&created.token)
            .await
            .unwrap_err(),
        AppError::Unauthorized
    );
}

#[tokio::test]
async fn claims_validate_the_wait_and_return_nothing_when_idle() {
    let h = harness();
    let worker = h.worker("w").await;
    assert!(h.claim(&worker, &ALL).await.is_none());
    let result = h
        .pipeline
        .claim_task(
            &worker,
            ClaimInput {
                report: WorkerReport {
                    capabilities: ALL.to_vec(),
                    version: None,
                    state: WorkerState::Online,
                },
                wait_s: 3600,
                claim_key: None,
            },
        )
        .await;
    assert!(matches!(result, Err(AppError::Validation(_))));
    // A worker cannot report a derived state.
    let result = h
        .pipeline
        .claim_task(
            &worker,
            ClaimInput {
                report: WorkerReport {
                    capabilities: ALL.to_vec(),
                    version: None,
                    state: WorkerState::Revoked,
                },
                wait_s: 0,
                claim_key: None,
            },
        )
        .await;
    assert!(matches!(result, Err(AppError::Validation(_))));
}

#[tokio::test]
async fn admin_actions_use_optimistic_versions() {
    let h = harness();
    let project = h.project(Format::Video).await;
    let id = project.project.id;
    assert_eq!(
        h.pipeline
            .submit_project("alice", id, 99)
            .await
            .unwrap_err(),
        AppError::VersionConflict
    );
    let project = h.pipeline.submit_project("alice", id, 1).await.unwrap();
    assert_eq!(version(&project), 2);
    // Replaying the stale version fails.
    assert!(h.pipeline.submit_project("alice", id, 1).await.is_err());
    assert_eq!(
        h.pipeline
            .save_scenes(
                "alice",
                id,
                SaveScenes {
                    version: 1,
                    title: None,
                    scenes: vec![scene(SceneKind::Generated)],
                }
            )
            .await
            .unwrap_err(),
        AppError::VersionConflict
    );
}

#[tokio::test]
async fn scenes_are_editable_only_in_draft() {
    let h = harness();
    let project = h.project(Format::Video).await;
    let id = project.project.id;
    let saved = h
        .pipeline
        .save_scenes(
            "alice",
            id,
            SaveScenes {
                version: 1,
                title: Some("Renamed".into()),
                scenes: vec![scene(SceneKind::Generated)],
            },
        )
        .await
        .unwrap();
    assert_eq!(saved.project.title, "Renamed");
    assert_eq!(saved.project.scenes.len(), 1);
    assert_eq!(version(&saved), 2);

    h.pipeline.submit_project("alice", id, 2).await.unwrap();
    let result = h
        .pipeline
        .save_scenes(
            "alice",
            id,
            SaveScenes {
                version: 3,
                title: None,
                scenes: vec![scene(SceneKind::Generated)],
            },
        )
        .await;
    assert!(matches!(result, Err(AppError::InvalidState(_))));
}

#[tokio::test]
async fn regenerating_a_keyframe_supersedes_the_running_task() {
    let h = harness();
    let worker = h.worker("w").await;
    let project = h.project(Format::Video).await;
    let project = h
        .pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    let scene_id = project.project.scenes[2].id;

    // The worker takes the text card; the admin regenerates it meanwhile.
    let stale = h.claim(&worker, &NO_GPU).await.unwrap();
    assert_eq!(stale.task.scene_id, Some(scene_id));
    let regenerated = h
        .pipeline
        .regenerate_keyframe(
            "alice",
            project.project.id,
            scene_id,
            RegenerateKeyframeInput {
                version: version(&project),
                prompt: None,
                new_seed: Some(true),
            },
        )
        .await;
    // A text card has no prompt to change, but a new attempt is still fine.
    let regenerated = regenerated.unwrap();

    // The superseded task cannot deliver any more, and does not overwrite
    // the new slot.
    assert!(matches!(
        h.finish(&worker, &stale).await,
        Err(AppError::LeaseLost(_))
    ));
    let fresh = h.claim(&worker, &NO_GPU).await.unwrap();
    assert_ne!(fresh.task.id, stale.task.id);
    assert_eq!(fresh.task.scene_id, Some(scene_id));
    h.finish(&worker, &fresh).await.unwrap();
    let after = h.reload(&regenerated).await;
    let slot = after
        .render
        .unwrap()
        .scenes
        .into_iter()
        .find(|scene| scene.scene_id == scene_id)
        .unwrap();
    assert_eq!(slot.keyframe.status, MediaStatus::Ready);
}

#[tokio::test]
async fn rerendering_a_clip_repeats_the_compose() {
    let h = harness();
    let worker = h.worker("w").await;
    let project = h.project(Format::Video).await;
    let project = h
        .pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    h.drain(&worker, &ALL).await;
    let project = h.reload(&project).await;
    h.pipeline
        .approve_keyframes("alice", project.project.id, version(&project))
        .await
        .unwrap();
    h.drain(&worker, &ALL).await;
    let project = h.reload(&project).await;
    assert_eq!(project.project.status, ProjectStatus::FinalReview);

    let scene_id = project.project.scenes[0].id;
    let project = h
        .pipeline
        .rerender_clip(
            "alice",
            project.project.id,
            scene_id,
            RerenderClipInput {
                version: version(&project),
                motion: Some("slow push in".into()),
                new_seed: Some(true),
            },
        )
        .await
        .unwrap();
    assert_eq!(project.project.status, ProjectStatus::Rendering);
    assert_eq!(
        h.drain(&worker, &ALL).await,
        vec![TaskKind::Clip, TaskKind::Compose]
    );
    let project = h.reload(&project).await;
    assert_eq!(project.project.status, ProjectStatus::FinalReview);
    assert_eq!(
        project.project.scenes[0].motion.as_deref(),
        Some("slow push in")
    );
}

#[tokio::test]
async fn cancelling_drops_the_queue() {
    let h = harness();
    let worker = h.worker("w").await;
    let project = h.project(Format::Video).await;
    let project = h
        .pipeline
        .submit_project("alice", project.project.id, 1)
        .await
        .unwrap();
    let running = h.claim(&worker, &NO_GPU).await.unwrap();
    let cancelled = h
        .pipeline
        .cancel_project("alice", project.project.id)
        .await
        .unwrap();
    assert_eq!(cancelled.project.status, ProjectStatus::Cancelled);
    assert!(h.claim(&worker, &ALL).await.is_none());
    assert!(matches!(
        h.finish(&worker, &running).await,
        Err(AppError::LeaseLost(_))
    ));
}

#[tokio::test]
async fn assets_are_uploaded_verified_and_soft_deleted() {
    let h = harness();
    let ticket = h
        .pipeline
        .request_upload(
            "alice",
            UploadRequest {
                filename: "Logo file.png".into(),
                content_type: "image/png".into(),
                size_bytes: 10,
                kind: AssetKind::Image,
            },
        )
        .await
        .unwrap();
    let id = ticket.asset.asset.id;
    assert!(ticket.upload_url.starts_with("memory://put/"));
    assert!(!ticket.asset.asset.object_key.contains(' '));

    // Not uploaded yet.
    assert!(matches!(
        h.pipeline.complete_upload(id, None).await,
        Err(AppError::UploadMissing(_))
    ));
    // Wrong size.
    h.objects.put(&ticket.asset.asset.object_key, 11);
    assert!(matches!(
        h.pipeline.complete_upload(id, None).await,
        Err(AppError::Validation(_))
    ));
    h.objects.put(&ticket.asset.asset.object_key, 10);
    let ready = h.pipeline.complete_upload(id, None).await.unwrap();
    assert_eq!(ready.asset.status, crate::domain::types::AssetStatus::Ready);
    // Completing again is harmless.
    h.pipeline.complete_upload(id, None).await.unwrap();

    assert_eq!(h.pipeline.list_assets().await.unwrap().len(), 1);
    h.pipeline.delete_asset("alice", id).await.unwrap();
    assert!(h.pipeline.list_assets().await.unwrap().is_empty());
    assert_eq!(
        h.pipeline.delete_asset("alice", id).await.unwrap_err(),
        AppError::NotFound("asset")
    );
}

#[tokio::test]
async fn uploads_are_validated_up_front() {
    let h = harness();
    for (content_type, size, kind) in [
        ("application/pdf", 10, AssetKind::Image),
        ("image/png", 0, AssetKind::Image),
        ("image/png", i64::MAX, AssetKind::Image),
        ("image/png", 10, AssetKind::Audio),
    ] {
        let result = h
            .pipeline
            .request_upload(
                "alice",
                UploadRequest {
                    filename: "a".into(),
                    content_type: content_type.into(),
                    size_bytes: size,
                    kind,
                },
            )
            .await;
        assert!(
            matches!(result, Err(AppError::Validation(_))),
            "{content_type} {size} {kind:?}"
        );
    }
}
