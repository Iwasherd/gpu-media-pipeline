//! Render workers (`workers`).

use std::collections::HashMap;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::postgres::PgRow;
use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use super::render::{capability_names, task_columns, task_from_row};
use super::{PgStore, db_error, decode_error, get, parse_enum};
use crate::application::ports::{RepoResult, WorkerListing, WorkerRepository};
use crate::domain::queue::Task;
use crate::domain::types::{Capability, WorkerState};
use crate::domain::worker::Worker;

macro_rules! worker_columns {
    () => {
        "id, name, secret_sha256, capabilities, version, reported_state, last_heartbeat_at, \
         created_by, created_at, revoked_at"
    };
}

fn worker_from_row(row: &PgRow) -> RepoResult<Worker> {
    let digest: Vec<u8> = get(row, "secret_sha256")?;
    let capabilities: Vec<String> = get(row, "capabilities")?;
    let state: String = get(row, "reported_state")?;
    Ok(Worker {
        id: get(row, "id")?,
        name: get(row, "name")?,
        secret_sha256: digest
            .try_into()
            .map_err(|_| decode_error("secret_sha256", "not 32 bytes"))?,
        // Unknown capabilities are dropped: the column is what the worker said.
        capabilities: capabilities
            .iter()
            .filter_map(|value| Capability::parse(value))
            .collect(),
        version: get(row, "version")?,
        reported_state: parse_enum("reported_state", &state, WorkerState::parse)?,
        last_heartbeat_at: get(row, "last_heartbeat_at")?,
        created_by: get(row, "created_by")?,
        created_at: get(row, "created_at")?,
        revoked_at: get(row, "revoked_at")?,
    })
}

async fn requeue_leased(
    tx: &mut Transaction<'_, Postgres>,
    worker_id: Uuid,
    now: DateTime<Utc>,
) -> RepoResult<()> {
    sqlx::query(
        "UPDATE tasks SET status = 'queued', worker_id = NULL, lease_expires_at = NULL, \
         progress = 0, stage = NULL, stage_code = NULL, updated_at = $2 \
         WHERE worker_id = $1 AND status = 'leased'",
    )
    .bind(worker_id)
    .bind(now)
    .execute(&mut **tx)
    .await
    .map_err(db_error)?;
    Ok(())
}

#[async_trait]
impl WorkerRepository for PgStore {
    async fn insert(&self, worker: &Worker) -> RepoResult<()> {
        sqlx::query(concat!(
            "INSERT INTO workers (",
            worker_columns!(),
            ") VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)"
        ))
        .bind(worker.id)
        .bind(&worker.name)
        .bind(worker.secret_sha256.as_slice())
        .bind(capability_names(&worker.capabilities))
        .bind(&worker.version)
        .bind(worker.reported_state.as_str())
        .bind(worker.last_heartbeat_at)
        .bind(&worker.created_by)
        .bind(worker.created_at)
        .bind(worker.revoked_at)
        .execute(&self.pool)
        .await
        .map_err(db_error)?;
        Ok(())
    }

    async fn get(&self, id: Uuid) -> RepoResult<Option<Worker>> {
        sqlx::query(concat!(
            "SELECT ",
            worker_columns!(),
            " FROM workers WHERE id = $1"
        ))
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(db_error)?
        .as_ref()
        .map(worker_from_row)
        .transpose()
    }

    async fn list(&self) -> RepoResult<Vec<WorkerListing>> {
        let workers = sqlx::query(concat!(
            "SELECT ",
            worker_columns!(),
            " FROM workers ORDER BY created_at DESC, id"
        ))
        .fetch_all(&self.pool)
        .await
        .map_err(db_error)?
        .iter()
        .map(worker_from_row)
        .collect::<RepoResult<Vec<Worker>>>()?;
        let ids: Vec<Uuid> = workers.iter().map(|worker| worker.id).collect();
        let mut current: HashMap<Uuid, Task> = sqlx::query(concat!(
            "SELECT DISTINCT ON (worker_id) ",
            task_columns!(),
            " FROM tasks WHERE status = 'leased' AND worker_id = ANY($1) \
             ORDER BY worker_id, updated_at DESC"
        ))
        .bind(&ids)
        .fetch_all(&self.pool)
        .await
        .map_err(db_error)?
        .iter()
        .map(task_from_row)
        .collect::<RepoResult<Vec<Task>>>()?
        .into_iter()
        .filter_map(|task| task.worker_id.map(|worker| (worker, task)))
        .collect();
        Ok(workers
            .into_iter()
            .map(|worker| WorkerListing {
                current_task: current.remove(&worker.id),
                worker,
            })
            .collect())
    }

    async fn touch(
        &self,
        id: Uuid,
        capabilities: &[Capability],
        version: Option<&str>,
        state: WorkerState,
        now: DateTime<Utc>,
    ) -> RepoResult<()> {
        sqlx::query(
            "UPDATE workers SET capabilities = $2, version = $3, reported_state = $4, \
             last_heartbeat_at = $5 WHERE id = $1",
        )
        .bind(id)
        .bind(capability_names(capabilities))
        .bind(version)
        .bind(state.as_str())
        .bind(now)
        .execute(&self.pool)
        .await
        .map_err(db_error)?;
        Ok(())
    }

    async fn revoke(
        &self,
        id: Uuid,
        actor: &str,
        now: DateTime<Utc>,
    ) -> RepoResult<Option<Worker>> {
        let mut tx = self.pool.begin().await.map_err(db_error)?;
        let worker = sqlx::query(concat!(
            "UPDATE workers SET revoked_at = COALESCE(revoked_at, $2), \
             revoked_by = COALESCE(revoked_by, $3) WHERE id = $1 RETURNING ",
            worker_columns!()
        ))
        .bind(id)
        .bind(now)
        .bind(actor)
        .fetch_optional(&mut *tx)
        .await
        .map_err(db_error)?
        .as_ref()
        .map(worker_from_row)
        .transpose()?;
        if worker.is_some() {
            requeue_leased(&mut tx, id, now).await?;
        }
        tx.commit().await.map_err(db_error)?;
        Ok(worker)
    }
}
