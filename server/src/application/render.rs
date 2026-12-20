//! The admin actions of the render gates, the shared transaction helper every
//! render change goes through, and the render view of a project.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use uuid::Uuid;

use super::error::{AppError, AppResult};
use super::ports::{QueueCounts, RenderPlan, RenderWrite};
use super::{Pipeline, ProjectDetails};
use crate::domain::board::{Board, MediaSlot, RenderContext, SceneRender};
use crate::domain::edit::Edit;
use crate::domain::project::{FinalMedia, Project, Scene};
use crate::domain::queue::Task;
use crate::domain::types::{MediaStatus, StageCode, TaskKind, TaskStatus, WorkerState};

/// Who drives a render change.
#[derive(Debug, Clone, Copy)]
pub enum RenderActor<'a> {
    /// Every admin action bumps `version`.
    Admin(&'a str),
    /// Worker results bump `version` only when the project status changes.
    Worker(Uuid),
}

/// One planning step on the locked board.
pub(super) type BoardStep<'a> =
    Box<dyn FnOnce(&mut Board, &RenderContext<'_>) -> AppResult<()> + Send + 'a>;

pub struct RegenerateKeyframeInput {
    pub version: i32,
    pub prompt: Option<String>,
    pub new_seed: Option<bool>,
}

pub struct RerenderClipInput {
    pub version: i32,
    pub motion: Option<String>,
    pub new_seed: Option<bool>,
}

// ----- The view ---------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct MediaView {
    pub status: MediaStatus,
    pub url: Option<String>,
    pub progress: Option<f64>,
    pub stage: Option<String>,
    /// The machine code of `stage`, present only alongside it.
    pub stage_code: Option<StageCode>,
    pub error: Option<String>,
    pub duration_s: Option<f64>,
    pub attempt: i32,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneRenderView {
    pub scene_id: Uuid,
    pub seed: u32,
    pub keyframe: MediaView,
    pub clip: MediaView,
}

/// The freshest live worker; `state` is `None` when there is none.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerSummary {
    pub state: Option<WorkerState>,
    pub last_heartbeat_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderView {
    pub scenes: Vec<SceneRenderView>,
    pub compose: Option<MediaView>,
    pub worker: WorkerSummary,
    pub queue: QueueCounts,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SlideView {
    pub scene_id: Uuid,
    pub url: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FinalMediaView {
    pub video_url: Option<String>,
    pub video_silent_url: Option<String>,
    pub poster_url: Option<String>,
    pub slides: Vec<SlideView>,
    pub duration_s: Option<f64>,
    pub rendered_at: DateTime<Utc>,
}

/// What the admin sees for one medium: a `queued` slot shows `rendering`
/// (with progress) while its task is leased.
fn media_view(slot: &MediaSlot, task: Option<&Task>) -> MediaView {
    let task = task.filter(|task| slot.task_id == Some(task.id));
    let (status, progress, stage, stage_code) = match (slot.status, task) {
        (MediaStatus::Queued, Some(task)) if task.status == TaskStatus::Leased => (
            MediaStatus::Rendering,
            Some(task.progress),
            task.stage.clone(),
            task.stage_code,
        ),
        (MediaStatus::Queued, Some(task)) if task.status == TaskStatus::Queued => {
            (MediaStatus::Queued, None, None, None)
        }
        // A queued slot whose task is gone was cancelled.
        (MediaStatus::Queued, _) => (MediaStatus::None, None, None, None),
        (status, _) => (status, None, None, None),
    };
    MediaView {
        status,
        url: None,
        progress,
        stage,
        stage_code,
        error: (status == MediaStatus::Failed)
            .then(|| slot.error.clone())
            .flatten(),
        duration_s: slot.duration_s,
        attempt: task
            .filter(|task| task.is_active())
            .map_or(slot.attempt, |task| task.attempts),
        updated_at: slot.updated_at,
    }
}

/// The latest compose round.
fn compose_view(task: &Task) -> MediaView {
    let status = match task.status {
        TaskStatus::Queued => MediaStatus::Queued,
        TaskStatus::Leased => MediaStatus::Rendering,
        TaskStatus::Done => MediaStatus::Ready,
        TaskStatus::Failed => MediaStatus::Failed,
        TaskStatus::Cancelled => MediaStatus::None,
    };
    let rendering = status == MediaStatus::Rendering;
    MediaView {
        status,
        url: None,
        progress: rendering.then_some(task.progress),
        stage: task.stage.clone().filter(|_| rendering),
        stage_code: task.stage_code.filter(|_| rendering),
        error: task.error.clone().filter(|_| status == MediaStatus::Failed),
        duration_s: task
            .meta
            .as_ref()
            .and_then(|meta| meta.get("duration_s"))
            .and_then(|value| value.as_f64()),
        attempt: task.attempts,
        updated_at: task.updated_at,
    }
}

impl Pipeline {
    /// Runs `step` on the project's render board under the row lock and
    /// stores the result with its history in one transaction.
    pub(super) async fn on_board(
        &self,
        project_id: Uuid,
        version: Option<i32>,
        focus_task: Option<Uuid>,
        actor: RenderActor<'_>,
        step: BoardStep<'_>,
    ) -> AppResult<Project> {
        let assets = self.assets.list().await?;
        let now = self.clock.now();
        let (actor_id, admin) = match actor {
            RenderActor::Admin(admin) => (admin.to_string(), true),
            RenderActor::Worker(id) => (format!("worker:{id}"), false),
        };
        let plan: RenderPlan<'_> = Box::new(move |state| {
            let original = state.project.clone();
            let mut board = Board::new(state.project, state.scenes, state.tasks);
            let new_id = || self.ids.new_id();
            let new_seed = || self.entropy.seed();
            let ctx = RenderContext {
                now,
                assets: &assets,
                new_id: &new_id,
                new_seed: &new_seed,
            };
            step(&mut board, &ctx)?;
            let changes = board.into_changes();
            let mut project = changes.project;
            let bump_version = admin || changes.status_changed;
            let write_project = bump_version || project != original;
            if write_project {
                project.updated_at = now;
                if admin {
                    project.updated_by = actor_id.clone();
                }
            }
            let history = changes
                .history
                .into_iter()
                .map(|note| self.event(project_id, note.kind, Some(&actor_id), note.summary))
                .collect();
            Ok(RenderWrite {
                project: write_project.then_some(project),
                bump_version,
                scenes: changes.scenes,
                insert_tasks: changes.inserted,
                update_tasks: changes.updated,
                history,
            })
        });
        self.render
            .transact(project_id, version, focus_task, plan)
            .await
    }

    pub(super) async fn admin_step(
        &self,
        actor: &str,
        id: Uuid,
        version: i32,
        step: BoardStep<'_>,
    ) -> AppResult<ProjectDetails> {
        let project = self
            .on_board(id, Some(version), None, RenderActor::Admin(actor), step)
            .await?;
        self.details(project).await
    }

    /// Loads the project at `version` and checks that the scene exists, so a
    /// bad path is a 404 and a stale page a 409 before any planning happens.
    async fn scene_at(&self, id: Uuid, version: i32, scene_id: Uuid) -> AppResult<Scene> {
        let project = self.load_project(id).await?;
        if project.version != version {
            return Err(AppError::VersionConflict);
        }
        project
            .scene(scene_id)
            .map(|(_, scene)| scene.clone())
            .ok_or(AppError::NotFound("scene"))
    }

    pub async fn regenerate_keyframe(
        &self,
        actor: &str,
        id: Uuid,
        scene_id: Uuid,
        input: RegenerateKeyframeInput,
    ) -> AppResult<ProjectDetails> {
        self.scene_at(id, input.version, scene_id).await?;
        let new_seed = input.new_seed.unwrap_or(true);
        let prompt = input.prompt;
        self.admin_step(
            actor,
            id,
            input.version,
            Box::new(move |board, ctx| {
                board.regenerate_keyframe(scene_id, new_seed, prompt, ctx)?;
                Ok(())
            }),
        )
        .await
    }

    pub async fn approve_keyframe(
        &self,
        actor: &str,
        id: Uuid,
        scene_id: Uuid,
        version: i32,
    ) -> AppResult<ProjectDetails> {
        self.scene_at(id, version, scene_id).await?;
        self.admin_step(
            actor,
            id,
            version,
            Box::new(move |board, ctx| {
                board.approve_keyframe(scene_id, ctx.now)?;
                Ok(())
            }),
        )
        .await
    }

    pub async fn approve_keyframes(
        &self,
        actor: &str,
        id: Uuid,
        version: i32,
    ) -> AppResult<ProjectDetails> {
        self.admin_step(
            actor,
            id,
            version,
            Box::new(|board, ctx| {
                board.approve_keyframes(ctx)?;
                Ok(())
            }),
        )
        .await
    }

    pub async fn rerender_clip(
        &self,
        actor: &str,
        id: Uuid,
        scene_id: Uuid,
        input: RerenderClipInput,
    ) -> AppResult<ProjectDetails> {
        self.scene_at(id, input.version, scene_id).await?;
        let new_seed = input.new_seed.unwrap_or(true);
        let motion = input.motion;
        self.admin_step(
            actor,
            id,
            input.version,
            Box::new(move |board, ctx| {
                board.rerender_clip(scene_id, new_seed, motion, ctx)?;
                Ok(())
            }),
        )
        .await
    }

    pub async fn save_edit(
        &self,
        actor: &str,
        id: Uuid,
        version: i32,
        edit: Edit,
    ) -> AppResult<ProjectDetails> {
        self.admin_step(
            actor,
            id,
            version,
            Box::new(move |board, ctx| {
                board.save_edit(edit, ctx.assets)?;
                Ok(())
            }),
        )
        .await
    }

    pub async fn render_final(
        &self,
        actor: &str,
        id: Uuid,
        version: i32,
    ) -> AppResult<ProjectDetails> {
        self.admin_step(
            actor,
            id,
            version,
            Box::new(|board, ctx| {
                board.render_final(ctx)?;
                Ok(())
            }),
        )
        .await
    }

    pub async fn approve_final(
        &self,
        actor: &str,
        id: Uuid,
        version: i32,
    ) -> AppResult<ProjectDetails> {
        self.admin_step(
            actor,
            id,
            version,
            Box::new(|board, _| {
                board.approve_final()?;
                Ok(())
            }),
        )
        .await
    }

    pub async fn reject_final(
        &self,
        actor: &str,
        id: Uuid,
        version: i32,
    ) -> AppResult<ProjectDetails> {
        self.admin_step(
            actor,
            id,
            version,
            Box::new(|board, ctx| {
                board.reject_final(ctx.now)?;
                Ok(())
            }),
        )
        .await
    }

    // ----- The view ---------------------------------------------------------------

    pub(super) async fn presign_view(&self, key: Option<&str>) -> Option<String> {
        let key = key?;
        match self
            .storage
            .presign_get(key, self.settings.preview_url_ttl)
            .await
        {
            Ok(url) => Some(url),
            Err(error) => {
                tracing::debug!(%error, "render media URL omitted");
                None
            }
        }
    }

    async fn media_with_url(&self, slot: &MediaSlot, task: Option<&Task>) -> MediaView {
        let mut view = media_view(slot, task);
        if matches!(view.status, MediaStatus::Ready | MediaStatus::Approved) {
            view.url = self.presign_view(slot.key.as_deref()).await;
        }
        view
    }

    /// The render section of a project: `None` before the first submit.
    pub(super) async fn render_view(&self, project: &Project) -> AppResult<Option<RenderView>> {
        let (renders, tasks) = self.render.snapshot(project.id).await?;
        if renders.is_empty() {
            return Ok(None);
        }
        let by_scene: HashMap<Uuid, &SceneRender> = renders
            .iter()
            .map(|render| (render.scene_id, render))
            .collect();
        let task = |id: Option<Uuid>| id.and_then(|id| tasks.iter().find(|task| task.id == id));
        let mut scenes = Vec::with_capacity(project.scenes.len());
        for scene in &project.scenes {
            let Some(render) = by_scene.get(&scene.id) else {
                continue;
            };
            scenes.push(SceneRenderView {
                scene_id: scene.id,
                seed: render.seed,
                keyframe: self
                    .media_with_url(&render.keyframe, task(render.keyframe.task_id))
                    .await,
                clip: self
                    .media_with_url(&render.clip, task(render.clip.task_id))
                    .await,
            });
        }
        let latest_compose = tasks
            .iter()
            .filter(|task| task.kind == TaskKind::Compose)
            .max_by_key(|task| task.created_at);
        let mut compose = latest_compose.map(compose_view);
        if let (Some(view), Some(media)) = (compose.as_mut(), project.final_media.as_ref())
            && view.status == MediaStatus::Ready
            && latest_compose.is_some_and(|task| task.id == media.task_id)
        {
            let key = media
                .video_key
                .as_deref()
                .or(media.slides.first().map(|slide| slide.key.as_str()));
            view.url = self.presign_view(key).await;
        }
        Ok(Some(RenderView {
            scenes,
            compose,
            worker: self.worker_summary().await?,
            queue: self.render.queue_counts().await?,
        }))
    }

    async fn worker_summary(&self) -> AppResult<WorkerSummary> {
        let now = self.clock.now();
        let freshest = self
            .workers
            .list()
            .await?
            .into_iter()
            .map(|listing| listing.worker)
            .filter(|worker| !worker.is_revoked())
            .max_by_key(|worker| worker.last_heartbeat_at);
        Ok(match freshest {
            Some(worker) => WorkerSummary {
                state: Some(worker.state(now)),
                last_heartbeat_at: worker.last_heartbeat_at,
            },
            None => WorkerSummary {
                state: None,
                last_heartbeat_at: None,
            },
        })
    }

    pub(super) async fn final_media_view(&self, project: &Project) -> Option<FinalMediaView> {
        let media = project.final_media.as_ref()?;
        Some(self.media_keys_view(media).await)
    }

    /// Presigned URLs for the object keys of a compose.
    async fn media_keys_view(&self, media: &FinalMedia) -> FinalMediaView {
        let mut slides = Vec::with_capacity(media.slides.len());
        for slide in &media.slides {
            slides.push(SlideView {
                scene_id: slide.scene_id,
                url: self.presign_view(Some(&slide.key)).await,
            });
        }
        FinalMediaView {
            video_url: self.presign_view(media.video_key.as_deref()).await,
            video_silent_url: self.presign_view(media.video_silent_key.as_deref()).await,
            poster_url: self.presign_view(media.poster_key.as_deref()).await,
            slides,
            duration_s: media.duration_s,
            rendered_at: media.rendered_at,
        }
    }
}
