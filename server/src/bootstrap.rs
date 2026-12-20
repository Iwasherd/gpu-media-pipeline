//! The composition root: reads the configuration, picks the adapters and
//! wires them into the use cases. The only place that knows which concrete
//! store is behind each port.

use std::sync::Arc;

use axum::Router;

use crate::application::ports::{Entropy, ObjectStore, ReadinessProbe};
use crate::application::{Pipeline, Settings};
use crate::infrastructure::config::{Config, StorageConfig};
use crate::infrastructure::local_storage::LocalObjectStore;
use crate::infrastructure::memory::MemoryStore;
use crate::infrastructure::postgres::{self, PgStore};
use crate::infrastructure::storage::S3ObjectStore;
use crate::infrastructure::system::{OsEntropy, SystemClock, UuidGen};
use crate::interface::http::{self, AppState};

#[derive(Debug, thiserror::Error)]
pub enum BootstrapError {
    #[error("database: {0}")]
    Database(String),
    #[error("migrations: {0}")]
    Migrations(String),
}

pub struct App {
    pub router: Router,
    /// `postgres` or `memory`, for the startup log.
    pub store: &'static str,
}

pub async fn build(config: &Config) -> Result<App, BootstrapError> {
    let entropy = Arc::new(OsEntropy);

    let (storage, local_store): (Arc<dyn ObjectStore>, Option<Arc<LocalObjectStore>>) =
        match &config.storage {
            StorageConfig::S3(s3) => (Arc::new(S3ObjectStore::new(s3)), None),
            StorageConfig::Local {
                dir,
                public_base_url,
                signing_key,
            } => {
                let secret = match signing_key {
                    Some(key) => key.as_bytes().to_vec(),
                    None => entropy.secret().to_vec(),
                };
                let store = Arc::new(LocalObjectStore::new(dir, public_base_url, &secret));
                (store.clone(), Some(store))
            }
        };

    let (pipeline, readiness, store_name): (Pipeline, Arc<dyn ReadinessProbe>, &'static str) =
        match &config.database_url {
            Some(url) => {
                let pool = postgres::connect(url, config.database_max_connections)
                    .await
                    .map_err(|error| BootstrapError::Database(error.to_string()))?;
                postgres::migrate(&pool)
                    .await
                    .map_err(|error| BootstrapError::Migrations(error.to_string()))?;
                let store = Arc::new(PgStore::new(pool));
                (
                    pipeline(store.clone(), storage, entropy),
                    store.clone() as Arc<dyn ReadinessProbe>,
                    "postgres",
                )
            }
            None => {
                let store = Arc::new(MemoryStore::new());
                (
                    pipeline(store.clone(), storage, entropy),
                    store.clone() as Arc<dyn ReadinessProbe>,
                    "memory",
                )
            }
        };

    let mut state = AppState::new(pipeline, &config.admin_token, readiness);
    if let Some(local) = local_store {
        state = state.with_local_store(local);
    }
    Ok(App {
        router: http::router(state),
        store: store_name,
    })
}

/// One store value implements every repository port.
fn pipeline<S>(store: Arc<S>, storage: Arc<dyn ObjectStore>, entropy: Arc<dyn Entropy>) -> Pipeline
where
    S: crate::application::ports::ProjectRepository
        + crate::application::ports::AssetRepository
        + crate::application::ports::RenderRepository
        + crate::application::ports::WorkerRepository
        + 'static,
{
    Pipeline {
        projects: store.clone(),
        assets: store.clone(),
        render: store.clone(),
        workers: store,
        storage,
        clock: Arc::new(SystemClock),
        ids: Arc::new(UuidGen),
        entropy,
        settings: Settings::default(),
    }
}
