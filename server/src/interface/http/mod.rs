//! HTTP interface. Two audiences share one router:
//!
//! - `/api/admin/*`: the admin contract (`docs/admin-api.md`), bearer token.
//! - `/api/worker/*`: the worker protocol (`docs/worker-protocol.md`),
//!   one token per worker.
//!
//! plus `/healthz`, `/livez` and, in demo mode, `/objects/*`.

pub mod auth;
pub mod dto;
pub mod error;
pub mod extract;
pub mod handlers;
pub mod objects;

use std::sync::Arc;
use std::time::Instant;

use axum::Router;
use axum::extract::{DefaultBodyLimit, MatchedPath, Request};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{delete, get, post, put};

use crate::application::Pipeline;
use crate::application::ports::ReadinessProbe;
use crate::infrastructure::local_storage::LocalObjectStore;

pub const ADMIN_PREFIX: &str = "/api/admin";
pub const WORKER_PREFIX: &str = "/api/worker";
pub const MAX_BODY_BYTES: usize = 1024 * 1024;

#[derive(Clone)]
pub struct AppState {
    pub pipeline: Pipeline,
    /// SHA-256 of `ADMIN_TOKEN`; the token itself is not kept.
    pub admin_digest: [u8; 32],
    pub readiness: Arc<dyn ReadinessProbe>,
    /// Set when objects live on local disk and this process serves them.
    pub local_store: Option<Arc<LocalObjectStore>>,
}

impl AppState {
    pub fn new(
        pipeline: Pipeline,
        admin_token: &str,
        readiness: Arc<dyn ReadinessProbe>,
    ) -> AppState {
        AppState {
            pipeline,
            admin_digest: auth::token_digest(admin_token),
            readiness,
            local_store: None,
        }
    }

    pub fn with_local_store(mut self, store: Arc<LocalObjectStore>) -> AppState {
        self.local_store = Some(store);
        self
    }
}

pub fn router(state: AppState) -> Router {
    use handlers::*;

    let admin = Router::new()
        .route("/projects", post(create_project).get(list_projects))
        .route("/projects/{id}", get(get_project))
        .route("/projects/{id}/scenes", put(save_scenes))
        .route("/projects/{id}/submit", post(submit_project))
        .route("/projects/{id}/cancel", post(cancel_project))
        .route(
            "/projects/{id}/scenes/{scene_id}/keyframe/regenerate",
            post(regenerate_keyframe),
        )
        .route(
            "/projects/{id}/scenes/{scene_id}/keyframe/approve",
            post(approve_keyframe),
        )
        .route("/projects/{id}/approve-keyframes", post(approve_keyframes))
        .route(
            "/projects/{id}/scenes/{scene_id}/clip/rerender",
            post(rerender_clip),
        )
        .route("/projects/{id}/edit", put(save_edit))
        .route("/projects/{id}/render-final", post(render_final))
        .route("/projects/{id}/approve-final", post(approve_final))
        .route("/projects/{id}/reject-final", post(reject_final))
        .route("/assets", get(list_assets))
        .route("/assets/upload-url", post(request_upload))
        .route("/assets/{id}/complete", post(complete_upload))
        .route("/assets/{id}", delete(delete_asset))
        .route("/workers", get(list_workers).post(create_worker))
        .route("/workers/{id}/revoke", post(revoke_worker));

    let worker = Router::new()
        .route("/claim", post(worker_claim))
        .route("/heartbeat", post(worker_heartbeat))
        .route("/tasks/{id}/heartbeat", post(task_heartbeat))
        .route("/tasks/{id}/complete", post(task_complete))
        .route("/tasks/{id}/fail", post(task_fail));

    let objects = Router::new()
        .route(
            "/objects/{*key}",
            get(objects::get_object).put(objects::put_object),
        )
        .layer(DefaultBodyLimit::disable());

    Router::new()
        .route("/healthz", get(healthz))
        .route("/livez", get(livez))
        .nest(ADMIN_PREFIX, admin)
        .nest(WORKER_PREFIX, worker)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .merge(objects)
        .fallback(route_not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .layer(middleware::from_fn(access_log))
        .with_state(state)
}

/// One line per request: method, matched route (never the raw path, which
/// can carry ids), status and latency. Query strings (signed URLs) are not
/// logged.
async fn access_log(request: Request, next: Next) -> Response {
    let method = request.method().clone();
    let route = request
        .extensions()
        .get::<MatchedPath>()
        .map(|path| path.as_str().to_string())
        .unwrap_or_else(|| "unmatched".into());
    let started = Instant::now();
    let response = next.run(request).await;
    tracing::info!(
        %method,
        route,
        status = response.status().as_u16(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "request"
    );
    response
}
