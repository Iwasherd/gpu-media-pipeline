//! Wire shapes. Requests are deserialized here; responses are built from the
//! application's views so the domain types never leak into the contract by
//! accident.

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::application::ProjectDetails;
use crate::application::assets::{AssetView, UploadTicket};
use crate::application::ports::QueueCounts;
use crate::application::render::{
    FinalMediaView, MediaView, RenderView, SceneRenderView, SlideView, WorkerSummary,
};
use crate::application::workers::{ClaimedTask, CreatedWorker, WorkerInfo};
use crate::domain::edit::{Edit, EditClip, EditMusic};
use crate::domain::project::{Project, ProjectEvent, Scene, SceneInput};
use crate::domain::queue::Task;
use crate::domain::types::{
    AssetKind, Capability, Format, KeyframeModel, MediaStatus, ProjectStatus, StageCode, TaskKind,
    WorkerState,
};

// ----- Admin requests ---------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct CreateProjectBody {
    pub title: String,
    pub format: Format,
    #[serde(default)]
    pub keyframe_model: KeyframeModel,
    pub scenes: Vec<SceneInput>,
}

#[derive(Debug, Deserialize)]
pub struct SaveScenesBody {
    pub version: i32,
    #[serde(default)]
    pub title: Option<String>,
    pub scenes: Vec<SceneInput>,
}

#[derive(Debug, Deserialize)]
pub struct VersionBody {
    pub version: i32,
}

#[derive(Debug, Deserialize)]
pub struct RegenerateKeyframeBody {
    pub version: i32,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub new_seed: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct RerenderClipBody {
    pub version: i32,
    #[serde(default)]
    pub motion: Option<String>,
    #[serde(default)]
    pub new_seed: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct SaveEditBody {
    pub version: i32,
    pub clips: Vec<EditClip>,
    #[serde(default)]
    pub music: Option<EditMusic>,
}

impl SaveEditBody {
    pub fn into_edit(self) -> (i32, Edit) {
        (
            self.version,
            Edit {
                clips: self.clips,
                music: self.music,
            },
        )
    }
}

#[derive(Debug, Deserialize)]
pub struct UploadUrlBody {
    pub filename: String,
    pub content_type: String,
    pub size_bytes: i64,
    pub kind: AssetKind,
}

#[derive(Debug, Default, Deserialize)]
pub struct CompleteUploadBody {
    #[serde(default)]
    pub duration_s: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub struct CreateWorkerBody {
    pub name: String,
}

// ----- Worker requests --------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct ReportBody {
    #[serde(default)]
    pub capabilities: Vec<Capability>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default = "online")]
    pub state: WorkerState,
}

fn online() -> WorkerState {
    WorkerState::Online
}

#[derive(Debug, Deserialize)]
pub struct ClaimBody {
    #[serde(flatten)]
    pub report: ReportBody,
    #[serde(default)]
    pub wait_s: u64,
    /// Idempotency key: a retried claim with the same key returns the lease
    /// the lost first call took.
    #[serde(default)]
    pub claim_key: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct TaskHeartbeatBody {
    /// The `attempt` of the claim. When present, only that attempt may
    /// heartbeat.
    #[serde(default)]
    pub attempt: Option<i32>,
    pub progress: f64,
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub stage_code: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CompleteBody {
    /// The `attempt` of the claim (see `TaskHeartbeatBody`).
    #[serde(default)]
    pub attempt: Option<i32>,
    pub outputs: BTreeMap<String, String>,
    #[serde(default)]
    pub meta: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct FailBody {
    /// The `attempt` of the claim (see `TaskHeartbeatBody`).
    #[serde(default)]
    pub attempt: Option<i32>,
    pub error: String,
    #[serde(default)]
    pub retryable: bool,
}

// ----- Responses --------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct MediaResponse {
    pub status: MediaStatus,
    pub url: Option<String>,
    pub progress: Option<f64>,
    pub stage: Option<String>,
    pub stage_code: Option<StageCode>,
    pub error: Option<String>,
    pub duration_s: Option<f64>,
    pub attempt: i32,
    pub updated_at: DateTime<Utc>,
}

impl From<MediaView> for MediaResponse {
    fn from(view: MediaView) -> Self {
        MediaResponse {
            status: view.status,
            url: view.url,
            progress: view.progress,
            stage: view.stage,
            stage_code: view.stage_code,
            error: view.error,
            duration_s: view.duration_s,
            attempt: view.attempt,
            updated_at: view.updated_at,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SceneRenderResponse {
    pub scene_id: Uuid,
    pub seed: u32,
    pub keyframe: MediaResponse,
    pub clip: MediaResponse,
}

impl From<SceneRenderView> for SceneRenderResponse {
    fn from(view: SceneRenderView) -> Self {
        SceneRenderResponse {
            scene_id: view.scene_id,
            seed: view.seed,
            keyframe: view.keyframe.into(),
            clip: view.clip.into(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct WorkerSummaryResponse {
    pub state: Option<WorkerState>,
    pub last_heartbeat_at: Option<DateTime<Utc>>,
}

impl From<WorkerSummary> for WorkerSummaryResponse {
    fn from(summary: WorkerSummary) -> Self {
        WorkerSummaryResponse {
            state: summary.state,
            last_heartbeat_at: summary.last_heartbeat_at,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct QueueResponse {
    pub queued: i64,
    pub leased: i64,
}

impl From<QueueCounts> for QueueResponse {
    fn from(counts: QueueCounts) -> Self {
        QueueResponse {
            queued: counts.queued,
            leased: counts.leased,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct RenderResponse {
    pub scenes: Vec<SceneRenderResponse>,
    pub compose: Option<MediaResponse>,
    pub worker: WorkerSummaryResponse,
    pub queue: QueueResponse,
}

impl From<RenderView> for RenderResponse {
    fn from(view: RenderView) -> Self {
        RenderResponse {
            scenes: view.scenes.into_iter().map(Into::into).collect(),
            compose: view.compose.map(Into::into),
            worker: view.worker.into(),
            queue: view.queue.into(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SlideResponse {
    pub scene_id: Uuid,
    pub url: Option<String>,
}

impl From<SlideView> for SlideResponse {
    fn from(view: SlideView) -> Self {
        SlideResponse {
            scene_id: view.scene_id,
            url: view.url,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct FinalMediaResponse {
    pub video_url: Option<String>,
    pub video_silent_url: Option<String>,
    pub poster_url: Option<String>,
    pub slides: Vec<SlideResponse>,
    pub duration_s: Option<f64>,
    pub rendered_at: DateTime<Utc>,
}

impl From<FinalMediaView> for FinalMediaResponse {
    fn from(view: FinalMediaView) -> Self {
        FinalMediaResponse {
            video_url: view.video_url,
            video_silent_url: view.video_silent_url,
            poster_url: view.poster_url,
            slides: view.slides.into_iter().map(Into::into).collect(),
            duration_s: view.duration_s,
            rendered_at: view.rendered_at,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct EventResponse {
    pub id: Uuid,
    pub kind: String,
    pub actor_id: Option<String>,
    pub summary: String,
    pub created_at: DateTime<Utc>,
}

impl From<ProjectEvent> for EventResponse {
    fn from(event: ProjectEvent) -> Self {
        EventResponse {
            id: event.id,
            kind: event.kind,
            actor_id: event.actor_id,
            summary: event.summary,
            created_at: event.created_at,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ProjectSummary {
    pub id: Uuid,
    pub title: String,
    pub format: Format,
    pub keyframe_model: KeyframeModel,
    pub status: ProjectStatus,
    pub version: i32,
    pub scene_count: usize,
    pub created_by: String,
    pub updated_by: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl From<&Project> for ProjectSummary {
    fn from(project: &Project) -> Self {
        ProjectSummary {
            id: project.id,
            title: project.title.clone(),
            format: project.format,
            keyframe_model: project.keyframe_model,
            status: project.status,
            version: project.version,
            scene_count: project.scenes.len(),
            created_by: project.created_by.clone(),
            updated_by: project.updated_by.clone(),
            created_at: project.created_at,
            updated_at: project.updated_at,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ProjectResponse {
    #[serde(flatten)]
    pub summary: ProjectSummary,
    pub scenes: Vec<Scene>,
    pub edit: Option<Edit>,
    pub events: Vec<EventResponse>,
    pub render: Option<RenderResponse>,
    pub final_media: Option<FinalMediaResponse>,
}

impl From<ProjectDetails> for ProjectResponse {
    fn from(details: ProjectDetails) -> Self {
        ProjectResponse {
            summary: ProjectSummary::from(&details.project),
            scenes: details.project.scenes,
            edit: details.project.edit,
            events: details.events.into_iter().map(Into::into).collect(),
            render: details.render.map(Into::into),
            final_media: details.final_media.map(Into::into),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct AssetResponse {
    pub id: Uuid,
    pub kind: AssetKind,
    pub filename: String,
    pub content_type: String,
    pub size_bytes: i64,
    pub status: crate::domain::types::AssetStatus,
    pub duration_s: Option<f64>,
    pub created_by: String,
    pub created_at: DateTime<Utc>,
    pub preview_url: String,
}

impl From<AssetView> for AssetResponse {
    fn from(view: AssetView) -> Self {
        let asset = view.asset;
        AssetResponse {
            id: asset.id,
            kind: asset.kind,
            filename: asset.filename,
            content_type: asset.content_type,
            size_bytes: asset.size_bytes,
            status: asset.status,
            duration_s: asset.duration_s,
            created_by: asset.created_by,
            created_at: asset.created_at,
            preview_url: view.preview_url,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct UploadTicketResponse {
    pub asset: AssetResponse,
    pub upload_url: String,
}

impl From<UploadTicket> for UploadTicketResponse {
    fn from(ticket: UploadTicket) -> Self {
        UploadTicketResponse {
            asset: ticket.asset.into(),
            upload_url: ticket.upload_url,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CurrentTaskResponse {
    pub id: Uuid,
    pub kind: TaskKind,
    pub project_id: Uuid,
    pub scene_id: Option<Uuid>,
    pub attempt: i32,
    pub progress: f64,
    pub stage: Option<String>,
    pub stage_code: Option<StageCode>,
}

impl From<Task> for CurrentTaskResponse {
    fn from(task: Task) -> Self {
        CurrentTaskResponse {
            id: task.id,
            kind: task.kind,
            project_id: task.project_id,
            scene_id: task.scene_id,
            attempt: task.attempts,
            progress: task.progress,
            stage: task.stage,
            stage_code: task.stage_code,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct WorkerResponse {
    pub id: Uuid,
    pub name: String,
    pub state: WorkerState,
    pub capabilities: Vec<Capability>,
    pub version: Option<String>,
    pub last_heartbeat_at: Option<DateTime<Utc>>,
    pub created_by: String,
    pub created_at: DateTime<Utc>,
    pub revoked_at: Option<DateTime<Utc>>,
    pub current_task: Option<CurrentTaskResponse>,
}

impl From<WorkerInfo> for WorkerResponse {
    fn from(info: WorkerInfo) -> Self {
        let worker = info.worker;
        WorkerResponse {
            id: worker.id,
            name: worker.name,
            state: info.state,
            capabilities: worker.capabilities,
            version: worker.version,
            last_heartbeat_at: worker.last_heartbeat_at,
            created_by: worker.created_by,
            created_at: worker.created_at,
            revoked_at: worker.revoked_at,
            current_task: info.current_task.map(Into::into),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CreatedWorkerResponse {
    #[serde(flatten)]
    pub worker: WorkerResponse,
    /// Shown once; only its hash is stored.
    pub token: String,
}

impl From<CreatedWorker> for CreatedWorkerResponse {
    fn from(created: CreatedWorker) -> Self {
        CreatedWorkerResponse {
            worker: created.worker.into(),
            token: created.token,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct WorkersResponse {
    pub workers: Vec<WorkerResponse>,
    pub queue: QueueResponse,
}

#[derive(Debug, Serialize)]
pub struct InputResponse {
    pub url: String,
    pub content_type: String,
}

#[derive(Debug, Serialize)]
pub struct OutputResponse {
    pub key: String,
    pub url: String,
    pub content_type: String,
}

/// The 200 body of `POST /claim`.
#[derive(Debug, Serialize)]
pub struct ClaimResponse {
    pub id: Uuid,
    pub kind: TaskKind,
    pub attempt: i32,
    pub project_id: Uuid,
    pub scene_id: Option<Uuid>,
    pub lease_expires_at: Option<DateTime<Utc>>,
    pub input: Value,
    pub inputs: BTreeMap<String, InputResponse>,
    pub outputs: BTreeMap<String, OutputResponse>,
}

impl From<ClaimedTask> for ClaimResponse {
    fn from(claimed: ClaimedTask) -> Self {
        let task = claimed.task;
        ClaimResponse {
            id: task.id,
            kind: task.kind,
            attempt: task.attempts,
            project_id: task.project_id,
            scene_id: task.scene_id,
            lease_expires_at: task.lease_expires_at,
            input: task.input,
            inputs: claimed
                .inputs
                .into_iter()
                .map(|(name, input)| {
                    (
                        name,
                        InputResponse {
                            url: input.url,
                            content_type: input.content_type,
                        },
                    )
                })
                .collect(),
            outputs: claimed
                .outputs
                .into_iter()
                .map(|(name, output)| {
                    (
                        name,
                        OutputResponse {
                            key: output.key,
                            url: output.url,
                            content_type: output.content_type,
                        },
                    )
                })
                .collect(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct LeaseResponse {
    pub lease_expires_at: DateTime<Utc>,
}

#[derive(Debug, Serialize)]
pub struct FailResponse {
    pub requeued: bool,
}
