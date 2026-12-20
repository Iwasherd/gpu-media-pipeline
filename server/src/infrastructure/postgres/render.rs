//! The render queue and per-scene render state (`tasks`, `scene_renders`).

use std::collections::BTreeMap;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::postgres::PgRow;
use sqlx::types::Json;
use sqlx::{Postgres, Row, Transaction};
use uuid::Uuid;

use super::projects::{insert_event, lock_project, update_project};
use super::{PgStore, db_error, get, json_column, optional_json_column, parse_enum, rejected};
use crate::application::error::{AppError, AppResult};
use crate::application::ports::{
    QueueCounts, RenderPlan, RenderRepository, RenderState, RepoResult, TaskHeartbeat,
};
use crate::domain::board::{MediaSlot, SceneRender};
use crate::domain::project::Project;
use crate::domain::queue::{LEASE_SECS, MAX_ATTEMPTS, ObjectRef, OutputSpec, Task};
use crate::domain::types::{Capability, MediaStatus, StageCode, TaskKind, TaskStatus};

macro_rules! task_columns {
    () => {
        "id, project_id, scene_id, kind, status, requires, priority, attempts, worker_id, \
         lease_expires_at, progress, stage, stage_code, error, input, sources, outputs, meta, \
         created_at, started_at, finished_at, updated_at"
    };
}
pub(super) use task_columns;

macro_rules! scene_render_columns {
    () => {
        "project_id, scene_id, seed, keyframe_status, keyframe_key, keyframe_attempt, \
         keyframe_error, keyframe_task_id, keyframe_updated_at, clip_status, clip_key, \
         clip_duration_s, clip_attempt, clip_error, clip_task_id, clip_updated_at"
    };
}

pub(super) fn capability_names(capabilities: &[Capability]) -> Vec<&'static str> {
    capabilities.iter().map(|c| c.as_str()).collect()
}

fn capabilities_from(column: &str, values: Vec<String>) -> RepoResult<Vec<Capability>> {
    values
        .iter()
        .map(|value| parse_enum(column, value, Capability::parse))
        .collect()
}

pub(super) fn task_from_row(row: &PgRow) -> RepoResult<Task> {
    let kind: String = get(row, "kind")?;
    let status: String = get(row, "status")?;
    let requires: Vec<String> = get(row, "requires")?;
    let sources: BTreeMap<String, ObjectRef> = json_column(row, "sources")?;
    let outputs: BTreeMap<String, OutputSpec> = json_column(row, "outputs")?;
    Ok(Task {
        id: get(row, "id")?,
        project_id: get(row, "project_id")?,
        scene_id: get(row, "scene_id")?,
        kind: parse_enum("kind", &kind, TaskKind::parse)?,
        status: parse_enum("status", &status, TaskStatus::parse)?,
        requires: capabilities_from("requires", requires)?,
        priority: get(row, "priority")?,
        attempts: get(row, "attempts")?,
        worker_id: get(row, "worker_id")?,
        lease_expires_at: get(row, "lease_expires_at")?,
        progress: get(row, "progress")?,
        stage: get(row, "stage")?,
        // A code this build does not know reads as none, like an unknown
        // code on the heartbeat.
        stage_code: get::<Option<String>>(row, "stage_code")?
            .as_deref()
            .and_then(StageCode::parse),
        error: get(row, "error")?,
        input: json_column(row, "input")?,
        sources,
        outputs,
        meta: optional_json_column(row, "meta")?,
        created_at: get(row, "created_at")?,
        started_at: get(row, "started_at")?,
        finished_at: get(row, "finished_at")?,
        updated_at: get(row, "updated_at")?,
    })
}

fn slot_from_row(row: &PgRow, prefix: &str) -> RepoResult<MediaSlot> {
    let column = |name: &str| format!("{prefix}_{name}");
    let status: String = get(row, &column("status"))?;
    Ok(MediaSlot {
        status: parse_enum(&column("status"), &status, MediaStatus::parse)?,
        key: get(row, &column("key"))?,
        duration_s: if prefix == "clip" {
            get(row, "clip_duration_s")?
        } else {
            None
        },
        attempt: get(row, &column("attempt"))?,
        error: get(row, &column("error"))?,
        task_id: get(row, &column("task_id"))?,
        updated_at: get(row, &column("updated_at"))?,
    })
}

fn scene_render_from_row(row: &PgRow) -> RepoResult<SceneRender> {
    let seed: i64 = get(row, "seed")?;
    Ok(SceneRender {
        project_id: get(row, "project_id")?,
        scene_id: get(row, "scene_id")?,
        seed: u32::try_from(seed).unwrap_or_default(),
        keyframe: slot_from_row(row, "keyframe")?,
        clip: slot_from_row(row, "clip")?,
    })
}

async fn load_scenes<'e, E>(executor: E, project_id: Uuid) -> RepoResult<Vec<SceneRender>>
where
    E: sqlx::Executor<'e, Database = Postgres>,
{
    sqlx::query(concat!(
        "SELECT ",
        scene_render_columns!(),
        " FROM scene_renders WHERE project_id = $1 ORDER BY created_at, scene_id"
    ))
    .bind(project_id)
    .fetch_all(executor)
    .await
    .map_err(db_error)?
    .iter()
    .map(scene_render_from_row)
    .collect()
}

/// Active tasks, the latest compose and `focus` (whatever their status).
macro_rules! board_tasks_query {
    ($lock:literal) => {
        concat!(
            "SELECT ",
            task_columns!(),
            " FROM tasks WHERE project_id = $1 \
               AND (status IN ('queued', 'leased') \
               OR id = $2 \
               OR id = (SELECT id FROM tasks WHERE project_id = $1 AND kind = 'compose' \
                        ORDER BY created_at DESC, id DESC LIMIT 1)) \
             ORDER BY created_at, id",
            $lock
        )
    };
}

async fn upsert_scene(tx: &mut Transaction<'_, Postgres>, scene: &SceneRender) -> RepoResult<()> {
    sqlx::query(concat!(
        "INSERT INTO scene_renders (",
        scene_render_columns!(),
        ") VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16) \
         ON CONFLICT (project_id, scene_id) DO UPDATE SET seed = EXCLUDED.seed, \
         keyframe_status = EXCLUDED.keyframe_status, keyframe_key = EXCLUDED.keyframe_key, \
         keyframe_attempt = EXCLUDED.keyframe_attempt, keyframe_error = EXCLUDED.keyframe_error, \
         keyframe_task_id = EXCLUDED.keyframe_task_id, \
         keyframe_updated_at = EXCLUDED.keyframe_updated_at, \
         clip_status = EXCLUDED.clip_status, clip_key = EXCLUDED.clip_key, \
         clip_duration_s = EXCLUDED.clip_duration_s, clip_attempt = EXCLUDED.clip_attempt, \
         clip_error = EXCLUDED.clip_error, clip_task_id = EXCLUDED.clip_task_id, \
         clip_updated_at = EXCLUDED.clip_updated_at"
    ))
    .bind(scene.project_id)
    .bind(scene.scene_id)
    .bind(i64::from(scene.seed))
    .bind(scene.keyframe.status.as_str())
    .bind(&scene.keyframe.key)
    .bind(scene.keyframe.attempt)
    .bind(&scene.keyframe.error)
    .bind(scene.keyframe.task_id)
    .bind(scene.keyframe.updated_at)
    .bind(scene.clip.status.as_str())
    .bind(&scene.clip.key)
    .bind(scene.clip.duration_s)
    .bind(scene.clip.attempt)
    .bind(&scene.clip.error)
    .bind(scene.clip.task_id)
    .bind(scene.clip.updated_at)
    .execute(&mut **tx)
    .await
    .map_err(db_error)?;
    Ok(())
}

async fn insert_task(tx: &mut Transaction<'_, Postgres>, task: &Task) -> RepoResult<()> {
    sqlx::query(concat!(
        "INSERT INTO tasks (",
        task_columns!(),
        ") VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, \
         $18, $19, $20, $21, $22)"
    ))
    .bind(task.id)
    .bind(task.project_id)
    .bind(task.scene_id)
    .bind(task.kind.as_str())
    .bind(task.status.as_str())
    .bind(capability_names(&task.requires))
    .bind(task.priority)
    .bind(task.attempts)
    .bind(task.worker_id)
    .bind(task.lease_expires_at)
    .bind(task.progress)
    .bind(&task.stage)
    .bind(task.stage_code.map(StageCode::as_str))
    .bind(&task.error)
    .bind(Json(&task.input))
    .bind(Json(&task.sources))
    .bind(Json(&task.outputs))
    .bind(task.meta.as_ref().map(Json))
    .bind(task.created_at)
    .bind(task.started_at)
    .bind(task.finished_at)
    .bind(task.updated_at)
    .execute(&mut **tx)
    .await
    .map_err(db_error)?;
    Ok(())
}

async fn update_task(tx: &mut Transaction<'_, Postgres>, task: &Task) -> RepoResult<()> {
    sqlx::query(
        "UPDATE tasks SET status = $2, attempts = $3, worker_id = $4, lease_expires_at = $5, \
         progress = $6, stage = $7, stage_code = $8, error = $9, meta = $10, started_at = $11, \
         finished_at = $12, updated_at = $13 WHERE id = $1",
    )
    .bind(task.id)
    .bind(task.status.as_str())
    .bind(task.attempts)
    .bind(task.worker_id)
    .bind(task.lease_expires_at)
    .bind(task.progress)
    .bind(&task.stage)
    .bind(task.stage_code.map(StageCode::as_str))
    .bind(&task.error)
    .bind(task.meta.as_ref().map(Json))
    .bind(task.started_at)
    .bind(task.finished_at)
    .bind(task.updated_at)
    .execute(&mut **tx)
    .await
    .map_err(db_error)?;
    Ok(())
}

#[async_trait]
impl RenderRepository for PgStore {
    async fn transact(
        &self,
        project_id: Uuid,
        expected_version: Option<i32>,
        focus_task: Option<Uuid>,
        plan: RenderPlan<'_>,
    ) -> AppResult<Project> {
        let mut tx = self.pool.begin().await.map_err(db_error)?;
        let project = lock_project(&mut tx, project_id)
            .await?
            .ok_or(AppError::NotFound("project"))?;
        if expected_version.is_some_and(|version| version != project.version) {
            return rejected(tx, AppError::VersionConflict).await;
        }
        let scenes = load_scenes(&mut *tx, project_id).await?;
        let tasks = sqlx::query(board_tasks_query!(" FOR UPDATE"))
            .bind(project_id)
            .bind(focus_task)
            .fetch_all(&mut *tx)
            .await
            .map_err(db_error)?
            .iter()
            .map(task_from_row)
            .collect::<RepoResult<Vec<Task>>>()?;
        let write = match plan(RenderState {
            project: project.clone(),
            scenes,
            tasks,
        }) {
            Ok(write) => write,
            Err(error) => return rejected(tx, error).await,
        };
        let stored = match &write.project {
            Some(next) => update_project(&mut tx, next, write.bump_version).await?,
            None => project,
        };
        for scene in &write.scenes {
            upsert_scene(&mut tx, scene).await?;
        }
        // Cancel before inserting: one active task per project, scene and kind.
        for task in &write.update_tasks {
            update_task(&mut tx, task).await?;
        }
        for task in &write.insert_tasks {
            insert_task(&mut tx, task).await?;
        }
        for event in &write.history {
            insert_event(&mut tx, event).await?;
        }
        tx.commit().await.map_err(db_error)?;
        Ok(stored)
    }

    async fn snapshot(&self, project_id: Uuid) -> RepoResult<(Vec<SceneRender>, Vec<Task>)> {
        let scenes = load_scenes(&self.pool, project_id).await?;
        let tasks = sqlx::query(board_tasks_query!(""))
            .bind(project_id)
            .bind(None::<Uuid>)
            .fetch_all(&self.pool)
            .await
            .map_err(db_error)?
            .iter()
            .map(task_from_row)
            .collect::<RepoResult<Vec<Task>>>()?;
        Ok((scenes, tasks))
    }

    async fn claim(
        &self,
        worker_id: Uuid,
        capabilities: &[Capability],
        now: DateTime<Utc>,
        claim_key: Option<&str>,
    ) -> RepoResult<Option<Task>> {
        let lease_until = now + chrono::Duration::seconds(LEASE_SECS);
        if let Some(key) = claim_key {
            // A retried claim whose response was lost: renew and return the
            // lease the first call took.
            let resumed = sqlx::query(concat!(
                "UPDATE tasks SET lease_expires_at = $3, updated_at = $2 \
                 WHERE id = (SELECT id FROM tasks WHERE worker_id = $1 AND status = 'leased' \
                             AND claim_key = $4 AND lease_expires_at >= $2 \
                             ORDER BY updated_at DESC LIMIT 1) \
                 RETURNING ",
                task_columns!()
            ))
            .bind(worker_id)
            .bind(now)
            .bind(lease_until)
            .bind(key)
            .fetch_optional(&self.pool)
            .await
            .map_err(db_error)?;
            if let Some(row) = resumed {
                return task_from_row(&row).map(Some);
            }
        }
        sqlx::query(concat!(
            "WITH next AS (SELECT id FROM tasks \
               WHERE (status = 'queued' \
                      OR (status = 'leased' AND lease_expires_at < $2)) \
                 AND attempts < $5 \
                 AND requires <@ $3::text[] \
               ORDER BY priority, created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED) \
             UPDATE tasks t SET status = 'leased', worker_id = $1, attempts = t.attempts + 1, \
               lease_expires_at = $4, started_at = COALESCE(t.started_at, $2), progress = 0, \
               stage = NULL, stage_code = NULL, claim_key = $6, updated_at = $2 \
             FROM next WHERE t.id = next.id RETURNING ",
            "t.id, t.project_id, t.scene_id, t.kind, t.status, t.requires, t.priority, \
             t.attempts, t.worker_id, t.lease_expires_at, t.progress, t.stage, t.stage_code, \
             t.error, t.input, t.sources, t.outputs, t.meta, t.created_at, t.started_at, \
             t.finished_at, t.updated_at"
        ))
        .bind(worker_id)
        .bind(now)
        .bind(capability_names(capabilities))
        .bind(lease_until)
        .bind(MAX_ATTEMPTS)
        .bind(claim_key)
        .fetch_optional(&self.pool)
        .await
        .map_err(db_error)?
        .as_ref()
        .map(task_from_row)
        .transpose()
    }

    async fn exhausted_tasks(&self, now: DateTime<Utc>) -> RepoResult<Vec<Task>> {
        sqlx::query(concat!(
            "SELECT ",
            task_columns!(),
            " FROM tasks WHERE attempts >= $2 \
               AND (status = 'queued' OR (status = 'leased' AND lease_expires_at < $1)) \
             ORDER BY updated_at LIMIT 50"
        ))
        .bind(now)
        .bind(MAX_ATTEMPTS)
        .fetch_all(&self.pool)
        .await
        .map_err(db_error)?
        .iter()
        .map(task_from_row)
        .collect()
    }

    async fn get_task(&self, id: Uuid) -> RepoResult<Option<Task>> {
        sqlx::query(concat!(
            "SELECT ",
            task_columns!(),
            " FROM tasks WHERE id = $1"
        ))
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(db_error)?
        .as_ref()
        .map(task_from_row)
        .transpose()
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
        let mut tx = self.pool.begin().await.map_err(db_error)?;
        // The stage code rule of `domain::queue::next_stage_code`.
        let extended: Option<DateTime<Utc>> = sqlx::query_scalar(
            "UPDATE tasks SET progress = $3, stage = COALESCE($4, stage), \
             stage_code = CASE WHEN $4::text IS NOT NULL THEN $7::text \
                               ELSE COALESCE($7::text, stage_code) END, \
             lease_expires_at = $5, updated_at = $6 \
             WHERE id = $1 AND worker_id = $2 AND status = 'leased' \
               AND ($8::int IS NULL OR attempts = $8) \
             RETURNING lease_expires_at",
        )
        .bind(id)
        .bind(worker_id)
        .bind(progress)
        .bind(stage)
        .bind(lease_until)
        .bind(now)
        .bind(stage_code.map(StageCode::as_str))
        .bind(attempt)
        .fetch_optional(&mut *tx)
        .await
        .map_err(db_error)?;
        let outcome = match extended {
            Some(at) => {
                // A worker busy with a task is alive.
                sqlx::query("UPDATE workers SET last_heartbeat_at = $2 WHERE id = $1")
                    .bind(worker_id)
                    .bind(now)
                    .execute(&mut *tx)
                    .await
                    .map_err(db_error)?;
                TaskHeartbeat::Extended(at)
            }
            None => {
                let exists: Option<Uuid> = sqlx::query_scalar("SELECT id FROM tasks WHERE id = $1")
                    .bind(id)
                    .fetch_optional(&mut *tx)
                    .await
                    .map_err(db_error)?;
                match exists {
                    Some(_) => TaskHeartbeat::LeaseLost,
                    None => TaskHeartbeat::NotFound,
                }
            }
        };
        tx.commit().await.map_err(db_error)?;
        Ok(outcome)
    }

    async fn release_task(&self, id: Uuid, worker_id: Uuid, now: DateTime<Utc>) -> RepoResult<()> {
        sqlx::query(
            "UPDATE tasks SET status = 'queued', worker_id = NULL, lease_expires_at = NULL, \
             attempts = GREATEST(attempts - 1, 0), progress = 0, stage = NULL, stage_code = NULL, \
             updated_at = $3 \
             WHERE id = $1 AND worker_id = $2 AND status = 'leased'",
        )
        .bind(id)
        .bind(worker_id)
        .bind(now)
        .execute(&self.pool)
        .await
        .map_err(db_error)?;
        Ok(())
    }

    async fn queue_counts(&self) -> RepoResult<QueueCounts> {
        let row = sqlx::query(
            "SELECT count(*) FILTER (WHERE status = 'queued') AS queued, \
             count(*) FILTER (WHERE status = 'leased') AS leased \
             FROM tasks WHERE status IN ('queued', 'leased')",
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db_error)?;
        Ok(QueueCounts {
            queued: row.try_get("queued").map_err(db_error)?,
            leased: row.try_get("leased").map_err(db_error)?,
        })
    }
}
