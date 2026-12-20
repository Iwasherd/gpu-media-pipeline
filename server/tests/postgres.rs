//! The Postgres adapters against a real database. Every test is `#[ignore]`d,
//! so a bare `cargo test` skips them visibly (they are listed as ignored, not
//! passed). Run them with `TEST_DATABASE_URL=... cargo test -- --ignored`
//! (any empty-ish database; every test works in its own schema). With
//! `--ignored` and no `TEST_DATABASE_URL` they fail instead of passing
//! without having tested anything.
//!
//! These cover what the in-memory store cannot prove: `FOR UPDATE SKIP
//! LOCKED` claims under real concurrency, the unique index behind
//! "one active task per scene and kind", and transactional rollback.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use pipeline::application::error::AppError;
use pipeline::application::ports::Clock;
use pipeline::application::projects::CreateProject;
use pipeline::application::workers::{ClaimInput, ClaimedTask, WorkerReport};
use pipeline::application::{Pipeline, ProjectDetails, Settings};
use pipeline::domain::project::{Overlay, SceneInput};
use pipeline::domain::queue::{LEASE_SECS, MAX_ATTEMPTS};
use pipeline::domain::types::{
    Capability, Format, KeyframeModel, MediaStatus, OverlayTemplate, ProjectStatus, SceneKind,
    TaskKind, WorkerState,
};
use pipeline::domain::worker::Worker;
use pipeline::infrastructure::memory::MemoryObjects;
use pipeline::infrastructure::postgres::{self, PgStore};
use pipeline::infrastructure::system::{OsEntropy, UuidGen};
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use sqlx::{AssertSqlSafe, Executor, PgPool};
use uuid::Uuid;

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

struct Db {
    pipeline: Pipeline,
    pool: PgPool,
    objects: Arc<MemoryObjects>,
    clock: Arc<ManualClock>,
    admin_pool: PgPool,
    schema: String,
}

impl Db {
    async fn cleanup(self) {
        self.pool.close().await;
        let _ = self
            .admin_pool
            .execute(AssertSqlSafe(format!(
                "DROP SCHEMA {} CASCADE",
                self.schema
            )))
            .await;
    }
}

const ALL: [Capability; 3] = [Capability::Comfyui, Capability::Ffmpeg, Capability::Chrome];
const NO_GPU: [Capability; 2] = [Capability::Ffmpeg, Capability::Chrome];

async fn database() -> Db {
    let url = std::env::var("TEST_DATABASE_URL")
        .expect("TEST_DATABASE_URL must point at a Postgres database (run with --ignored)");
    let schema = format!("t_{}", Uuid::new_v4().simple());
    let admin_pool = postgres::connect(&url, 1).await.expect("connect");
    admin_pool
        .execute(AssertSqlSafe(format!("CREATE SCHEMA {schema}")))
        .await
        .expect("create schema");
    let search_path = schema.clone();
    let pool = PgPoolOptions::new()
        .max_connections(16)
        .after_connect(move |connection, _| {
            let statement = format!("SET search_path TO {search_path}");
            Box::pin(async move {
                connection.execute(AssertSqlSafe(statement)).await?;
                Ok(())
            })
        })
        .connect(&url)
        .await
        .expect("connect to the test schema");
    postgres::migrate(&pool).await.expect("migrate");

    let store = Arc::new(PgStore::new(pool.clone()));
    let objects = Arc::new(MemoryObjects::new());
    let clock = Arc::new(ManualClock(Mutex::new(Utc::now())));
    let pipeline = Pipeline {
        projects: store.clone(),
        assets: store.clone(),
        render: store.clone(),
        workers: store,
        storage: objects.clone(),
        clock: clock.clone(),
        ids: Arc::new(UuidGen),
        entropy: Arc::new(OsEntropy),
        settings: Settings::default(),
    };
    Db {
        pipeline,
        pool,
        objects,
        clock,
        admin_pool,
        schema,
    }
}

fn generated() -> SceneInput {
    SceneInput {
        id: None,
        kind: SceneKind::Generated,
        duration_s: 3.0,
        prompt: Some("a lighthouse at dusk".into()),
        motion: None,
        device: None,
        asset_id: None,
        overlay: None,
    }
}

fn text_card() -> SceneInput {
    SceneInput {
        id: None,
        kind: SceneKind::TextCard,
        duration_s: 2.0,
        prompt: None,
        motion: None,
        device: None,
        asset_id: None,
        overlay: Some(Overlay {
            template: OverlayTemplate::Caption,
            title: Some("The end".into()),
            lines: vec![],
        }),
    }
}

impl Db {
    async fn project(&self, format: Format, scenes: Vec<SceneInput>) -> ProjectDetails {
        self.pipeline
            .create_project(
                "alice",
                CreateProject {
                    title: "Demo".into(),
                    format,
                    keyframe_model: KeyframeModel::Local,
                    scenes,
                },
            )
            .await
            .unwrap()
    }

    async fn submitted(&self, scenes: Vec<SceneInput>) -> ProjectDetails {
        let project = self.project(Format::Video, scenes).await;
        self.pipeline
            .submit_project("alice", project.project.id, project.project.version)
            .await
            .unwrap()
    }

    async fn worker(&self) -> Worker {
        let created = self.pipeline.create_worker("alice", "w").await.unwrap();
        self.pipeline
            .authenticate_worker(&created.token)
            .await
            .unwrap()
    }

    async fn claim(&self, worker: &Worker, caps: &[Capability]) -> Option<ClaimedTask> {
        self.claim_keyed(worker, caps, None).await
    }

    async fn claim_keyed(
        &self,
        worker: &Worker,
        caps: &[Capability],
        claim_key: Option<&str>,
    ) -> Option<ClaimedTask> {
        self.pipeline
            .claim_task(
                worker,
                ClaimInput {
                    report: WorkerReport {
                        capabilities: caps.to_vec(),
                        version: Some("test".into()),
                        state: WorkerState::Online,
                    },
                    wait_s: 0,
                    claim_key: claim_key.map(str::to_string),
                },
            )
            .await
            .unwrap()
    }

    async fn finish(&self, worker: &Worker, claimed: &ClaimedTask) -> Result<(), AppError> {
        let outputs: BTreeMap<String, String> = claimed
            .outputs
            .iter()
            .map(|(name, output)| {
                self.objects.put(&output.key, 1024);
                (name.clone(), output.key.clone())
            })
            .collect();
        let meta = (claimed.task.kind != TaskKind::Keyframe).then(|| json!({"duration_s": 4.0}));
        self.pipeline
            .complete_task(worker, claimed.task.id, None, outputs, meta)
            .await
    }

    async fn drain(&self, worker: &Worker) -> Vec<TaskKind> {
        let mut done = Vec::new();
        while let Some(claimed) = self.claim(worker, &ALL).await {
            self.finish(worker, &claimed).await.unwrap();
            done.push(claimed.task.kind);
        }
        done
    }
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn a_video_walks_every_gate_on_postgres() {
    let db = database().await;
    let worker = db.worker().await;
    let project = db
        .submitted(vec![generated(), generated(), text_card()])
        .await;
    assert_eq!(db.drain(&worker).await, vec![TaskKind::Keyframe; 3]);

    let project = db.pipeline.get_project(project.project.id).await.unwrap();
    assert_eq!(project.project.status, ProjectStatus::KeyframesReview);
    let project = db
        .pipeline
        .approve_keyframes("alice", project.project.id, project.project.version)
        .await
        .unwrap();
    assert_eq!(
        db.drain(&worker).await,
        [vec![TaskKind::Clip; 3], vec![TaskKind::Compose]].concat()
    );
    let project = db.pipeline.get_project(project.project.id).await.unwrap();
    assert_eq!(project.project.status, ProjectStatus::FinalReview);
    assert!(project.final_media.unwrap().video_url.is_some());
    let project = db
        .pipeline
        .approve_final("alice", project.project.id, project.project.version)
        .await
        .unwrap();
    assert_eq!(project.project.status, ProjectStatus::Ready);
    // Events come back in order, oldest first.
    let kinds: Vec<&str> = project.events.iter().map(|e| e.kind.as_str()).collect();
    assert_eq!(kinds.first(), Some(&"created"));
    assert_eq!(kinds.last(), Some(&"final_approved"));
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn concurrent_claims_never_lease_a_task_twice() {
    let db = database().await;
    let scenes: Vec<SceneInput> = (0..12).map(|_| generated()).collect();
    db.submitted(scenes).await;

    let mut handles = Vec::new();
    for _ in 0..8 {
        let worker = db.worker().await;
        let pipeline = db.pipeline.clone();
        handles.push(tokio::spawn(async move {
            let mut mine = Vec::new();
            loop {
                let claimed = pipeline
                    .claim_task(
                        &worker,
                        ClaimInput {
                            report: WorkerReport {
                                capabilities: ALL.to_vec(),
                                version: None,
                                state: WorkerState::Online,
                            },
                            wait_s: 0,
                            claim_key: None,
                        },
                    )
                    .await
                    .unwrap();
                match claimed {
                    Some(claimed) => mine.push(claimed.task.id),
                    None => return mine,
                }
            }
        }));
    }
    let mut seen = HashSet::new();
    let mut total = 0;
    for handle in handles {
        for id in handle.await.unwrap() {
            total += 1;
            assert!(seen.insert(id), "task {id} was leased twice");
        }
    }
    assert_eq!(total, 12);
    assert_eq!(seen.len(), 12);
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn capabilities_decide_which_tasks_a_claim_can_see() {
    let db = database().await;
    db.submitted(vec![generated(), text_card()]).await;
    let worker = db.worker().await;

    // Without ComfyUI only the template-rendered card is claimable.
    let card = db.claim(&worker, &NO_GPU).await.unwrap();
    assert!(!card.task.requires.contains(&Capability::Comfyui));
    assert!(db.claim(&worker, &NO_GPU).await.is_none());
    let generated = db.claim(&worker, &ALL).await.unwrap();
    assert!(generated.task.requires.contains(&Capability::Comfyui));
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn expired_leases_are_reclaimed_then_failed_after_the_last_attempt() {
    let db = database().await;
    let project = db.submitted(vec![text_card()]).await;
    let slow = db.worker().await;
    let fast = db.worker().await;

    let first = db.claim(&slow, &NO_GPU).await.unwrap();
    assert!(db.claim(&fast, &NO_GPU).await.is_none());
    db.clock.advance(LEASE_SECS + 1);
    let second = db.claim(&fast, &NO_GPU).await.unwrap();
    assert_eq!(second.task.id, first.task.id);
    assert_eq!(second.task.attempts, 2);
    assert!(matches!(
        db.finish(&slow, &first).await,
        Err(AppError::LeaseLost(_))
    ));

    // Run the remaining attempts out.
    db.clock.advance(LEASE_SECS + 1);
    let third = db.claim(&slow, &NO_GPU).await.unwrap();
    assert_eq!(third.task.attempts, MAX_ATTEMPTS);
    db.clock.advance(LEASE_SECS + 1);
    assert!(db.claim(&fast, &NO_GPU).await.is_none());

    let project = db.pipeline.get_project(project.project.id).await.unwrap();
    let scene = &project.render.unwrap().scenes[0];
    assert_eq!(scene.keyframe.status, MediaStatus::Failed);
    assert_eq!(scene.keyframe.error.as_deref(), Some("lease expired"));
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn a_stale_attempt_of_the_same_worker_is_fenced_in_sql() {
    let db = database().await;
    db.submitted(vec![text_card()]).await;
    let worker = db.worker().await;

    let first = db.claim(&worker, &NO_GPU).await.unwrap();
    db.clock.advance(LEASE_SECS + 1);
    let second = db.claim(&worker, &NO_GPU).await.unwrap();
    assert_eq!((first.task.attempts, second.task.attempts), (1, 2));
    let id = second.task.id;

    assert!(matches!(
        db.pipeline
            .task_heartbeat(&worker, id, Some(1), 0.9, Some("stale"), None)
            .await,
        Err(AppError::LeaseLost(_))
    ));
    assert!(matches!(
        db.pipeline
            .fail_task(&worker, id, Some(1), "stale crash", false)
            .await,
        Err(AppError::LeaseLost(_))
    ));
    let (status, attempts, stage): (String, i32, Option<String>) =
        sqlx::query_as("SELECT status, attempts, stage FROM tasks WHERE id = $1")
            .bind(id)
            .fetch_one(&db.pool)
            .await
            .unwrap();
    assert_eq!((status.as_str(), attempts, stage), ("leased", 2, None));

    db.pipeline
        .task_heartbeat(&worker, id, Some(2), 0.5, Some("fresh"), None)
        .await
        .unwrap();
    assert!(
        !db.pipeline
            .fail_task(&worker, id, Some(2), "boom", false)
            .await
            .unwrap()
    );
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn revoking_a_worker_never_grants_a_fourth_attempt_on_postgres() {
    let db = database().await;
    let project = db.submitted(vec![text_card()]).await;
    let doomed = db.worker().await;
    let other = db.worker().await;

    for _ in 1..MAX_ATTEMPTS {
        db.claim(&other, &NO_GPU).await.unwrap();
        db.clock.advance(LEASE_SECS + 1);
    }
    let last = db.claim(&doomed, &NO_GPU).await.unwrap();
    assert_eq!(last.task.attempts, MAX_ATTEMPTS);
    db.pipeline.revoke_worker("alice", doomed.id).await.unwrap();

    assert!(db.claim(&other, &NO_GPU).await.is_none());
    let (status, attempts): (String, i32) =
        sqlx::query_as("SELECT status, attempts FROM tasks WHERE id = $1")
            .bind(last.task.id)
            .fetch_one(&db.pool)
            .await
            .unwrap();
    assert_eq!((status.as_str(), attempts), ("failed", MAX_ATTEMPTS));
    let project = db.pipeline.get_project(project.project.id).await.unwrap();
    let scene = &project.render.unwrap().scenes[0];
    assert_eq!(scene.keyframe.status, MediaStatus::Failed);
    assert_eq!(scene.keyframe.error.as_deref(), Some("attempts exhausted"));
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn a_retried_claim_returns_the_same_lease_on_postgres() {
    let db = database().await;
    db.submitted(vec![generated(), generated()]).await;
    let worker = db.worker().await;

    let first = db.claim_keyed(&worker, &ALL, Some("call-1")).await.unwrap();
    db.clock.advance(30);
    let retry = db.claim_keyed(&worker, &ALL, Some("call-1")).await.unwrap();
    assert_eq!(retry.task.id, first.task.id);
    assert_eq!(retry.task.attempts, 1, "the retry burns no attempt");
    assert!(retry.task.lease_expires_at > first.task.lease_expires_at);

    let next = db.claim_keyed(&worker, &ALL, Some("call-2")).await.unwrap();
    assert_ne!(next.task.id, first.task.id);
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn the_database_allows_one_active_task_per_scene_and_kind() {
    let db = database().await;
    db.submitted(vec![text_card()]).await;
    let duplicate = sqlx::query(
        "INSERT INTO tasks (id, project_id, scene_id, kind, requires, priority, input) \
         SELECT gen_random_uuid(), project_id, scene_id, kind, requires, priority, input \
         FROM tasks LIMIT 1",
    )
    .execute(&db.pool)
    .await;
    let error = duplicate.expect_err("a second active task must be refused");
    let code = error
        .as_database_error()
        .and_then(|e| e.code().map(|c| c.to_string()));
    assert_eq!(code.as_deref(), Some("23505"), "{error}");
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn a_stale_version_rolls_everything_back() {
    let db = database().await;
    let project = db.project(Format::Video, vec![generated()]).await;
    let id = project.project.id;
    let before = db.pipeline.get_project(id).await.unwrap();
    assert_eq!(
        db.pipeline
            .submit_project("alice", id, 41)
            .await
            .unwrap_err(),
        AppError::VersionConflict
    );
    let after = db.pipeline.get_project(id).await.unwrap();
    assert_eq!(before.project.version, after.project.version);
    assert_eq!(before.events.len(), after.events.len());
    let queued: i64 = sqlx::query_scalar("SELECT count(*) FROM tasks")
        .fetch_one(&db.pool)
        .await
        .unwrap();
    assert_eq!(queued, 0);
    db.cleanup().await;
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn revoking_a_worker_requeues_its_tasks_atomically() {
    let db = database().await;
    db.submitted(vec![text_card()]).await;
    let doomed = db.worker().await;
    let other = db.worker().await;
    let claimed = db.claim(&doomed, &NO_GPU).await.unwrap();

    db.pipeline.revoke_worker("alice", doomed.id).await.unwrap();
    let again = db.claim(&other, &NO_GPU).await.unwrap();
    assert_eq!(again.task.id, claimed.task.id);
    assert_eq!(again.task.attempts, 2);
    assert!(matches!(
        db.finish(&doomed, &claimed).await,
        Err(AppError::LeaseLost(_))
    ));
    db.finish(&other, &again).await.unwrap();
    // The same result twice is a no-op.
    db.finish(&other, &again).await.unwrap();
    db.cleanup().await;
}
