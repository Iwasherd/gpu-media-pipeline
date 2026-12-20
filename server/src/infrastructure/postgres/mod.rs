//! Postgres adapters for the repository ports. One [`PgStore`] implements
//! all of them over a shared pool.

mod assets;
mod projects;
mod render;
mod workers;

use std::time::Duration;

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use sqlx::postgres::{PgPoolOptions, PgRow};
use sqlx::types::Json;
use sqlx::{PgPool, Postgres, Row, Transaction};

use crate::application::ports::{ReadinessProbe, RepoError, RepoResult};

/// Migrations embedded in the binary. `run` takes a Postgres advisory lock,
/// so concurrent starts apply them once.
pub static MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");

#[derive(Clone)]
pub struct PgStore {
    pool: PgPool,
}

impl PgStore {
    pub fn new(pool: PgPool) -> PgStore {
        PgStore { pool }
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }
}

pub async fn connect(url: &str, max_connections: u32) -> Result<PgPool, sqlx::Error> {
    PgPoolOptions::new()
        .max_connections(max_connections)
        .acquire_timeout(Duration::from_secs(10))
        .connect(url)
        .await
}

pub async fn migrate(pool: &PgPool) -> Result<(), sqlx::migrate::MigrateError> {
    MIGRATOR.run(pool).await
}

pub(crate) fn db_error(error: sqlx::Error) -> RepoError {
    RepoError::Other(error.to_string())
}

pub(crate) fn decode_error(what: &str, detail: impl std::fmt::Display) -> RepoError {
    RepoError::Other(format!("stored {what} could not be decoded: {detail}"))
}

pub(super) fn json_column<T: DeserializeOwned>(row: &PgRow, column: &str) -> RepoResult<T> {
    let Json(value): Json<T> = row
        .try_get(column)
        .map_err(|error| decode_error(column, error))?;
    Ok(value)
}

pub(super) fn optional_json_column<T: DeserializeOwned>(
    row: &PgRow,
    column: &str,
) -> RepoResult<Option<T>> {
    let value: Option<Json<T>> = row
        .try_get(column)
        .map_err(|error| decode_error(column, error))?;
    Ok(value.map(|Json(value)| value))
}

pub(super) fn get<'r, T>(row: &'r PgRow, column: &str) -> RepoResult<T>
where
    T: sqlx::Decode<'r, Postgres> + sqlx::Type<Postgres>,
{
    row.try_get(column)
        .map_err(|error| decode_error(column, error))
}

pub(super) fn parse_enum<T>(
    column: &str,
    value: &str,
    parse: fn(&str) -> Option<T>,
) -> RepoResult<T> {
    parse(value).ok_or_else(|| decode_error(column, format!("unknown value {value:?}")))
}

/// Rolls back before a rejection leaves the transaction. A dropped
/// transaction sends its ROLLBACK only when the pool's background release
/// reaches the connection, so a caller acting on the answer could still find
/// rows locked.
pub(super) async fn rejected<T, E: From<RepoError>>(
    tx: Transaction<'_, Postgres>,
    error: E,
) -> Result<T, E> {
    tx.rollback().await.map_err(db_error)?;
    Err(error)
}

#[async_trait]
impl ReadinessProbe for PgStore {
    async fn ready(&self) -> bool {
        sqlx::query("SELECT 1").execute(&self.pool).await.is_ok()
    }
}
