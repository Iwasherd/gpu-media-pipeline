//! `assets`.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::postgres::PgRow;
use uuid::Uuid;

use super::{PgStore, db_error, get, parse_enum};
use crate::application::ports::{AssetRepository, RepoError, RepoResult};
use crate::domain::asset::Asset;
use crate::domain::types::{AssetKind, AssetStatus};

macro_rules! asset_columns {
    () => {
        "id, kind, filename, content_type, size_bytes, object_key, status, duration_s, \
         created_by, created_at"
    };
}

fn asset_from_row(row: &PgRow) -> RepoResult<Asset> {
    let kind: String = get(row, "kind")?;
    let status: String = get(row, "status")?;
    Ok(Asset {
        id: get(row, "id")?,
        kind: parse_enum("kind", &kind, AssetKind::parse)?,
        filename: get(row, "filename")?,
        content_type: get(row, "content_type")?,
        size_bytes: get(row, "size_bytes")?,
        object_key: get(row, "object_key")?,
        status: parse_enum("status", &status, AssetStatus::parse)?,
        duration_s: get(row, "duration_s")?,
        created_by: get(row, "created_by")?,
        created_at: get(row, "created_at")?,
    })
}

#[async_trait]
impl AssetRepository for PgStore {
    async fn list(&self) -> RepoResult<Vec<Asset>> {
        sqlx::query(concat!(
            "SELECT ",
            asset_columns!(),
            " FROM assets WHERE deleted_at IS NULL ORDER BY created_at DESC, id"
        ))
        .fetch_all(&self.pool)
        .await
        .map_err(db_error)?
        .iter()
        .map(asset_from_row)
        .collect()
    }

    async fn get(&self, id: Uuid) -> RepoResult<Option<Asset>> {
        sqlx::query(concat!(
            "SELECT ",
            asset_columns!(),
            " FROM assets WHERE id = $1 AND deleted_at IS NULL"
        ))
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(db_error)?
        .as_ref()
        .map(asset_from_row)
        .transpose()
    }

    async fn insert(&self, asset: &Asset) -> RepoResult<()> {
        sqlx::query(concat!(
            "INSERT INTO assets (",
            asset_columns!(),
            ") VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)"
        ))
        .bind(asset.id)
        .bind(asset.kind.as_str())
        .bind(&asset.filename)
        .bind(&asset.content_type)
        .bind(asset.size_bytes)
        .bind(&asset.object_key)
        .bind(asset.status.as_str())
        .bind(asset.duration_s)
        .bind(&asset.created_by)
        .bind(asset.created_at)
        .execute(&self.pool)
        .await
        .map_err(db_error)?;
        Ok(())
    }

    async fn update(&self, asset: &Asset) -> RepoResult<()> {
        let result = sqlx::query(
            "UPDATE assets SET status = $2, duration_s = $3 WHERE id = $1 AND deleted_at IS NULL",
        )
        .bind(asset.id)
        .bind(asset.status.as_str())
        .bind(asset.duration_s)
        .execute(&self.pool)
        .await
        .map_err(db_error)?;
        if result.rows_affected() == 0 {
            return Err(RepoError::NotFound);
        }
        Ok(())
    }

    async fn soft_delete(&self, id: Uuid, actor: &str, now: DateTime<Utc>) -> RepoResult<bool> {
        let result = sqlx::query(
            "UPDATE assets SET deleted_at = $2, deleted_by = $3 \
             WHERE id = $1 AND deleted_at IS NULL",
        )
        .bind(id)
        .bind(now)
        .bind(actor)
        .execute(&self.pool)
        .await
        .map_err(db_error)?;
        Ok(result.rows_affected() > 0)
    }
}
