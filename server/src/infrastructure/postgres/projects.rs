//! `projects` and `project_events`.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::postgres::PgRow;
use sqlx::types::Json;
use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use super::{PgStore, db_error, get, json_column, optional_json_column, parse_enum, rejected};
use crate::application::ports::{ProjectRepository, RepoError, RepoResult};
use crate::domain::project::{Project, ProjectEvent, Scene};
use crate::domain::types::{Format, KeyframeModel, ProjectStatus};

macro_rules! project_columns {
    () => {
        "id, title, format, keyframe_model, status, version, scenes, edit, final_media, \
         created_by, updated_by, created_at, updated_at"
    };
}

pub(super) fn project_from_row(row: &PgRow) -> RepoResult<Project> {
    let format: String = get(row, "format")?;
    let model: String = get(row, "keyframe_model")?;
    let status: String = get(row, "status")?;
    Ok(Project {
        id: get(row, "id")?,
        title: get(row, "title")?,
        format: parse_enum("format", &format, Format::parse)?,
        keyframe_model: parse_enum("keyframe_model", &model, KeyframeModel::parse)?,
        status: parse_enum("status", &status, ProjectStatus::parse)?,
        version: get(row, "version")?,
        scenes: json_column(row, "scenes")?,
        edit: optional_json_column(row, "edit")?,
        final_media: optional_json_column(row, "final_media")?,
        created_by: get(row, "created_by")?,
        updated_by: get(row, "updated_by")?,
        created_at: get(row, "created_at")?,
        updated_at: get(row, "updated_at")?,
    })
}

pub(super) async fn insert_event(
    tx: &mut Transaction<'_, Postgres>,
    event: &ProjectEvent,
) -> RepoResult<()> {
    sqlx::query(
        "INSERT INTO project_events (id, project_id, kind, actor_id, summary, created_at) \
         VALUES ($1, $2, $3, $4, $5, $6)",
    )
    .bind(event.id)
    .bind(event.project_id)
    .bind(&event.kind)
    .bind(&event.actor_id)
    .bind(&event.summary)
    .bind(event.created_at)
    .execute(&mut **tx)
    .await
    .map_err(db_error)?;
    Ok(())
}

/// Locks the project row for the rest of the transaction.
pub(super) async fn lock_project(
    tx: &mut Transaction<'_, Postgres>,
    id: Uuid,
) -> RepoResult<Option<Project>> {
    sqlx::query(concat!(
        "SELECT ",
        project_columns!(),
        " FROM projects WHERE id = $1 FOR UPDATE"
    ))
    .bind(id)
    .fetch_optional(&mut **tx)
    .await
    .map_err(db_error)?
    .as_ref()
    .map(project_from_row)
    .transpose()
}

/// Stores `project` (read under the row lock), bumping `version` when asked.
pub(super) async fn update_project(
    tx: &mut Transaction<'_, Postgres>,
    project: &Project,
    bump: bool,
) -> RepoResult<Project> {
    let row = sqlx::query(concat!(
        "UPDATE projects SET title = $3, status = $4, version = version + $5, scenes = $6, \
         edit = $7, final_media = $8, updated_by = $9, updated_at = $10 \
         WHERE id = $1 AND version = $2 RETURNING ",
        project_columns!()
    ))
    .bind(project.id)
    .bind(project.version)
    .bind(&project.title)
    .bind(project.status.as_str())
    .bind(i32::from(bump))
    .bind(Json(&project.scenes))
    .bind(project.edit.as_ref().map(Json))
    .bind(project.final_media.as_ref().map(Json))
    .bind(&project.updated_by)
    .bind(project.updated_at)
    .fetch_optional(&mut **tx)
    .await
    .map_err(db_error)?;
    match row {
        Some(row) => project_from_row(&row),
        None => Err(RepoError::VersionConflict),
    }
}

#[async_trait]
impl ProjectRepository for PgStore {
    async fn insert(&self, project: &Project, event: &ProjectEvent) -> RepoResult<()> {
        let mut tx = self.pool.begin().await.map_err(db_error)?;
        sqlx::query(concat!(
            "INSERT INTO projects (",
            project_columns!(),
            ") VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)"
        ))
        .bind(project.id)
        .bind(&project.title)
        .bind(project.format.as_str())
        .bind(project.keyframe_model.as_str())
        .bind(project.status.as_str())
        .bind(project.version)
        .bind(Json(&project.scenes))
        .bind(project.edit.as_ref().map(Json))
        .bind(project.final_media.as_ref().map(Json))
        .bind(&project.created_by)
        .bind(&project.updated_by)
        .bind(project.created_at)
        .bind(project.updated_at)
        .execute(&mut *tx)
        .await
        .map_err(db_error)?;
        insert_event(&mut tx, event).await?;
        tx.commit().await.map_err(db_error)?;
        Ok(())
    }

    async fn get(&self, id: Uuid) -> RepoResult<Option<Project>> {
        sqlx::query(concat!(
            "SELECT ",
            project_columns!(),
            " FROM projects WHERE id = $1"
        ))
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(db_error)?
        .as_ref()
        .map(project_from_row)
        .transpose()
    }

    async fn list(&self, limit: i64) -> RepoResult<Vec<Project>> {
        sqlx::query(concat!(
            "SELECT ",
            project_columns!(),
            " FROM projects ORDER BY created_at DESC, id DESC LIMIT $1"
        ))
        .bind(limit)
        .fetch_all(&self.pool)
        .await
        .map_err(db_error)?
        .iter()
        .map(project_from_row)
        .collect()
    }

    async fn history(&self, id: Uuid) -> RepoResult<Vec<ProjectEvent>> {
        sqlx::query(
            "SELECT id, project_id, kind, actor_id, summary, created_at FROM project_events \
             WHERE project_id = $1 ORDER BY created_at, seq",
        )
        .bind(id)
        .fetch_all(&self.pool)
        .await
        .map_err(db_error)?
        .iter()
        .map(|row| {
            Ok(ProjectEvent {
                id: get(row, "id")?,
                project_id: get(row, "project_id")?,
                kind: get(row, "kind")?,
                actor_id: get(row, "actor_id")?,
                summary: get(row, "summary")?,
                created_at: get(row, "created_at")?,
            })
        })
        .collect()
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
        let mut tx = self.pool.begin().await.map_err(db_error)?;
        let Some(mut project) = lock_project(&mut tx, id).await? else {
            return rejected(tx, RepoError::NotFound).await;
        };
        if project.version != expected_version {
            return rejected(tx, RepoError::VersionConflict).await;
        }
        project.title = title.to_string();
        project.scenes = scenes.to_vec();
        project.updated_by = actor.to_string();
        project.updated_at = now;
        let stored = update_project(&mut tx, &project, true).await?;
        insert_event(&mut tx, event).await?;
        tx.commit().await.map_err(db_error)?;
        Ok(stored)
    }
}
