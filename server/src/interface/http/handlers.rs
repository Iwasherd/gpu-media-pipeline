//! Thin handlers: parse, call one use case, map the result. No business rules.

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use uuid::Uuid;

use super::AppState;
use super::auth::{Admin, AuthedWorker};
use super::dto::*;
use super::error::{ApiError, ApiResult};
use super::extract::{ApiJson, ApiPath};
use crate::application::assets::UploadRequest;
use crate::application::projects::{CreateProject, SaveScenes};
use crate::application::render::{RegenerateKeyframeInput, RerenderClipInput};
use crate::application::workers::{ClaimInput, WorkerReport};

// ----- Health -------------------------------------------------------------------------

pub async fn healthz(State(state): State<AppState>) -> Response {
    if state.readiness.ready().await {
        (StatusCode::OK, Json(json!({"status": "ok"}))).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "unavailable"})),
        )
            .into_response()
    }
}

pub async fn livez() -> Json<serde_json::Value> {
    Json(json!({"status": "ok"}))
}

pub async fn route_not_found() -> ApiError {
    ApiError::not_found("no such route")
}

pub async fn method_not_allowed() -> ApiError {
    ApiError {
        status: StatusCode::METHOD_NOT_ALLOWED,
        code: "method_not_allowed",
        message: "method not allowed".into(),
    }
}

// ----- Admin: projects ---------------------------------------------------------------------

pub async fn create_project(
    State(state): State<AppState>,
    admin: Admin,
    ApiJson(body): ApiJson<CreateProjectBody>,
) -> ApiResult<(StatusCode, Json<ProjectResponse>)> {
    let details = state
        .pipeline
        .create_project(
            &admin.actor,
            CreateProject {
                title: body.title,
                format: body.format,
                keyframe_model: body.keyframe_model,
                scenes: body.scenes,
            },
        )
        .await?;
    Ok((StatusCode::CREATED, Json(details.into())))
}

pub async fn list_projects(
    State(state): State<AppState>,
    _admin: Admin,
) -> ApiResult<Json<serde_json::Value>> {
    let projects = state.pipeline.list_projects().await?;
    let items: Vec<ProjectSummary> = projects.iter().map(ProjectSummary::from).collect();
    Ok(Json(json!({ "projects": items })))
}

pub async fn get_project(
    State(state): State<AppState>,
    _admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
) -> ApiResult<Json<ProjectResponse>> {
    Ok(Json(state.pipeline.get_project(id).await?.into()))
}

pub async fn save_scenes(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<SaveScenesBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .save_scenes(
            &admin.actor,
            id,
            SaveScenes {
                version: body.version,
                title: body.title,
                scenes: body.scenes,
            },
        )
        .await?;
    Ok(Json(details.into()))
}

pub async fn submit_project(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<VersionBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .submit_project(&admin.actor, id, body.version)
        .await?;
    Ok(Json(details.into()))
}

pub async fn cancel_project(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
) -> ApiResult<Json<ProjectResponse>> {
    Ok(Json(
        state
            .pipeline
            .cancel_project(&admin.actor, id)
            .await?
            .into(),
    ))
}

// ----- Admin: render gates --------------------------------------------------------------------

pub async fn regenerate_keyframe(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath((id, scene_id)): ApiPath<(Uuid, Uuid)>,
    ApiJson(body): ApiJson<RegenerateKeyframeBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .regenerate_keyframe(
            &admin.actor,
            id,
            scene_id,
            RegenerateKeyframeInput {
                version: body.version,
                prompt: body.prompt,
                new_seed: body.new_seed,
            },
        )
        .await?;
    Ok(Json(details.into()))
}

pub async fn approve_keyframe(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath((id, scene_id)): ApiPath<(Uuid, Uuid)>,
    ApiJson(body): ApiJson<VersionBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .approve_keyframe(&admin.actor, id, scene_id, body.version)
        .await?;
    Ok(Json(details.into()))
}

pub async fn approve_keyframes(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<VersionBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .approve_keyframes(&admin.actor, id, body.version)
        .await?;
    Ok(Json(details.into()))
}

pub async fn rerender_clip(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath((id, scene_id)): ApiPath<(Uuid, Uuid)>,
    ApiJson(body): ApiJson<RerenderClipBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .rerender_clip(
            &admin.actor,
            id,
            scene_id,
            RerenderClipInput {
                version: body.version,
                motion: body.motion,
                new_seed: body.new_seed,
            },
        )
        .await?;
    Ok(Json(details.into()))
}

pub async fn save_edit(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<SaveEditBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let (version, edit) = body.into_edit();
    let details = state
        .pipeline
        .save_edit(&admin.actor, id, version, edit)
        .await?;
    Ok(Json(details.into()))
}

pub async fn render_final(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<VersionBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .render_final(&admin.actor, id, body.version)
        .await?;
    Ok(Json(details.into()))
}

pub async fn approve_final(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<VersionBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .approve_final(&admin.actor, id, body.version)
        .await?;
    Ok(Json(details.into()))
}

pub async fn reject_final(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<VersionBody>,
) -> ApiResult<Json<ProjectResponse>> {
    let details = state
        .pipeline
        .reject_final(&admin.actor, id, body.version)
        .await?;
    Ok(Json(details.into()))
}

// ----- Admin: assets ---------------------------------------------------------------------------

pub async fn list_assets(
    State(state): State<AppState>,
    _admin: Admin,
) -> ApiResult<Json<serde_json::Value>> {
    let assets: Vec<AssetResponse> = state
        .pipeline
        .list_assets()
        .await?
        .into_iter()
        .map(Into::into)
        .collect();
    Ok(Json(json!({ "assets": assets })))
}

pub async fn request_upload(
    State(state): State<AppState>,
    admin: Admin,
    ApiJson(body): ApiJson<UploadUrlBody>,
) -> ApiResult<(StatusCode, Json<UploadTicketResponse>)> {
    let ticket = state
        .pipeline
        .request_upload(
            &admin.actor,
            UploadRequest {
                filename: body.filename,
                content_type: body.content_type,
                size_bytes: body.size_bytes,
                kind: body.kind,
            },
        )
        .await?;
    Ok((StatusCode::CREATED, Json(ticket.into())))
}

pub async fn complete_upload(
    State(state): State<AppState>,
    _admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
    body: Bytes,
) -> ApiResult<Json<AssetResponse>> {
    // The body is optional: only audio tracks carry a duration.
    let duration_s = if body.is_empty() {
        None
    } else {
        serde_json::from_slice::<CompleteUploadBody>(&body)
            .map_err(|error| ApiError::bad_request(error.to_string()))?
            .duration_s
    };
    Ok(Json(
        state.pipeline.complete_upload(id, duration_s).await?.into(),
    ))
}

pub async fn delete_asset(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
) -> ApiResult<StatusCode> {
    state.pipeline.delete_asset(&admin.actor, id).await?;
    Ok(StatusCode::NO_CONTENT)
}

// ----- Admin: workers ---------------------------------------------------------------------------

pub async fn list_workers(
    State(state): State<AppState>,
    _admin: Admin,
) -> ApiResult<Json<WorkersResponse>> {
    let (workers, queue) = state.pipeline.list_workers().await?;
    Ok(Json(WorkersResponse {
        workers: workers.into_iter().map(Into::into).collect(),
        queue: queue.into(),
    }))
}

pub async fn create_worker(
    State(state): State<AppState>,
    admin: Admin,
    ApiJson(body): ApiJson<CreateWorkerBody>,
) -> ApiResult<(StatusCode, Json<CreatedWorkerResponse>)> {
    let created = state
        .pipeline
        .create_worker(&admin.actor, &body.name)
        .await?;
    Ok((StatusCode::CREATED, Json(created.into())))
}

pub async fn revoke_worker(
    State(state): State<AppState>,
    admin: Admin,
    ApiPath(id): ApiPath<Uuid>,
) -> ApiResult<Json<WorkerResponse>> {
    Ok(Json(
        state.pipeline.revoke_worker(&admin.actor, id).await?.into(),
    ))
}

// ----- Worker protocol ---------------------------------------------------------------------------

fn report(body: ReportBody) -> WorkerReport {
    WorkerReport {
        capabilities: body.capabilities,
        version: body.version,
        state: body.state,
    }
}

pub async fn worker_heartbeat(
    State(state): State<AppState>,
    AuthedWorker(worker): AuthedWorker,
    ApiJson(body): ApiJson<ReportBody>,
) -> ApiResult<StatusCode> {
    state
        .pipeline
        .worker_heartbeat(&worker, report(body))
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Long poll: 200 with a task, or 204 after `wait_s` seconds without one.
pub async fn worker_claim(
    State(state): State<AppState>,
    AuthedWorker(worker): AuthedWorker,
    ApiJson(body): ApiJson<ClaimBody>,
) -> ApiResult<Response> {
    let claimed = state
        .pipeline
        .claim_task(
            &worker,
            ClaimInput {
                report: report(body.report),
                wait_s: body.wait_s,
                claim_key: body.claim_key,
            },
        )
        .await?;
    Ok(match claimed {
        Some(task) => Json(ClaimResponse::from(task)).into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    })
}

pub async fn task_heartbeat(
    State(state): State<AppState>,
    AuthedWorker(worker): AuthedWorker,
    ApiPath(task_id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<TaskHeartbeatBody>,
) -> ApiResult<Json<LeaseResponse>> {
    let lease_expires_at = state
        .pipeline
        .task_heartbeat(
            &worker,
            task_id,
            body.attempt,
            body.progress,
            body.stage.as_deref(),
            body.stage_code.as_deref(),
        )
        .await?;
    Ok(Json(LeaseResponse { lease_expires_at }))
}

pub async fn task_complete(
    State(state): State<AppState>,
    AuthedWorker(worker): AuthedWorker,
    ApiPath(task_id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<CompleteBody>,
) -> ApiResult<StatusCode> {
    state
        .pipeline
        .complete_task(&worker, task_id, body.attempt, body.outputs, body.meta)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn task_fail(
    State(state): State<AppState>,
    AuthedWorker(worker): AuthedWorker,
    ApiPath(task_id): ApiPath<Uuid>,
    ApiJson(body): ApiJson<FailBody>,
) -> ApiResult<Json<FailResponse>> {
    let requeued = state
        .pipeline
        .fail_task(&worker, task_id, body.attempt, &body.error, body.retryable)
        .await?;
    Ok(Json(FailResponse { requeued }))
}
