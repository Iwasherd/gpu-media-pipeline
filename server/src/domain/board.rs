//! The render board: every render transition of one project, planned as a
//! pure function of the project's locked state (`docs/admin-api.md`, "Flow").
//!
//! The application loads the board under the project row lock, calls one
//! method, and stores [`BoardChanges`] in the same transaction. Nothing here
//! touches a database, a clock or a random number generator: time, ids and
//! seeds come in through [`RenderContext`].

use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, Utc};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use super::asset::Asset;
use super::edit::{ClipInfo, Edit, validate_edit};
use super::error::DomainError;
use super::project::{FinalMedia, Project, Scene, SlideKey};
use super::queue::{
    FPS, MAX_ATTEMPTS, ObjectRef, OutputSpec, Sources, TASK_ERROR_MAX_CHARS, Task, canvas, output,
    priority, requirements,
};
use super::state::{ProjectAction, transition};
use super::text::{char_count, truncate_chars};
use super::types::{Format, MediaStatus, ProjectStatus, SceneKind, TaskKind, TaskStatus};

pub const SCENE_TEXT_MAX_CHARS: usize = 2000;

/// One medium (keyframe or clip) of one scene. While `queued`, the task named
/// by `task_id` tells whether it is waiting or rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaSlot {
    pub status: MediaStatus,
    pub key: Option<String>,
    pub duration_s: Option<f64>,
    pub attempt: i32,
    pub error: Option<String>,
    pub task_id: Option<Uuid>,
    pub updated_at: DateTime<Utc>,
}

impl MediaSlot {
    pub fn none(now: DateTime<Utc>) -> MediaSlot {
        MediaSlot {
            status: MediaStatus::None,
            key: None,
            duration_s: None,
            attempt: 0,
            error: None,
            task_id: None,
            updated_at: now,
        }
    }

    fn queue(&mut self, task_id: Uuid, now: DateTime<Utc>) {
        self.status = MediaStatus::Queued;
        self.task_id = Some(task_id);
        self.error = None;
        self.updated_at = now;
    }

    fn ready(&mut self, key: String, duration_s: Option<f64>, attempt: i32, now: DateTime<Utc>) {
        self.status = MediaStatus::Ready;
        self.key = Some(key);
        self.duration_s = duration_s;
        self.attempt = attempt;
        self.error = None;
        self.updated_at = now;
    }

    fn fail(&mut self, error: &str, attempt: i32, now: DateTime<Utc>) {
        self.status = MediaStatus::Failed;
        self.error = Some(truncate_chars(error, TASK_ERROR_MAX_CHARS));
        self.attempt = attempt;
        self.updated_at = now;
    }

    fn is_final(&self) -> bool {
        matches!(self.status, MediaStatus::Ready | MediaStatus::Approved)
    }
}

/// Per-scene render state: the seed shared by the keyframe and the clip, and
/// the two media.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneRender {
    pub project_id: Uuid,
    pub scene_id: Uuid,
    pub seed: u32,
    pub keyframe: MediaSlot,
    pub clip: MediaSlot,
}

/// Randomness and time a plan needs; the application provides them.
pub struct RenderContext<'a> {
    pub now: DateTime<Utc>,
    /// Live assets (scene sources and music).
    pub assets: &'a [Asset],
    pub new_id: &'a (dyn Fn() -> Uuid + Send + Sync),
    pub new_seed: &'a (dyn Fn() -> u32 + Send + Sync),
}

impl RenderContext<'_> {
    fn asset(&self, id: Uuid) -> Option<&Asset> {
        self.assets.iter().find(|asset| asset.id == id)
    }

    /// The ready asset a scene renders from, if any. A `generated` scene only
    /// resolves a reference image (a ready still image); an unknown, deleted
    /// or wrongly typed asset resolves to nothing and changes no routing.
    fn scene_source(&self, scene: &Scene) -> Option<&Asset> {
        let asset = self.asset(scene.asset_id?)?;
        let usable = if scene.kind == SceneKind::Generated {
            asset.is_reference_image()
        } else {
            asset.is_scene_source()
        };
        usable.then_some(asset)
    }

    fn has_reference(&self, scene: &Scene) -> bool {
        scene.kind == SceneKind::Generated && self.scene_source(scene).is_some()
    }
}

/// A history entry the board asks for; the application adds id and actor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryNote {
    pub kind: &'static str,
    pub summary: String,
}

/// What a plan changed, for the repository to store in one transaction.
#[derive(Debug, Clone)]
pub struct BoardChanges {
    pub project: Project,
    pub status_changed: bool,
    pub scenes: Vec<SceneRender>,
    pub inserted: Vec<Task>,
    pub updated: Vec<Task>,
    pub history: Vec<HistoryNote>,
}

/// The render state of one project (read under the project row lock) and the
/// changes planned against it.
#[derive(Debug, Clone)]
pub struct Board {
    pub project: Project,
    pub scenes: Vec<SceneRender>,
    /// Active tasks, the latest compose and any task the caller focused on.
    pub tasks: Vec<Task>,
    history: Vec<HistoryNote>,
    status_before: ProjectStatus,
    touched: BTreeSet<Uuid>,
    inserted: BTreeSet<Uuid>,
    updated: BTreeSet<Uuid>,
}

fn asset_ref(asset: &Asset) -> Value {
    json!({ "id": asset.id, "kind": asset.kind, "content_type": asset.content_type })
}

fn first_line_of(error: &str) -> String {
    truncate_chars(error.lines().next().unwrap_or(""), 160)
}

fn scene_text(field: &str, value: String, kind: SceneKind) -> Result<String, DomainError> {
    let value = value.trim().to_string();
    if value.is_empty() || char_count(&value) > SCENE_TEXT_MAX_CHARS {
        return Err(DomainError::validation(format!(
            "{field} must be 1-{SCENE_TEXT_MAX_CHARS} characters"
        )));
    }
    if !kind.uses_prompt() {
        return Err(DomainError::validation(format!(
            "{field} is not used by {kind} scenes"
        )));
    }
    Ok(value)
}

impl Board {
    pub fn new(project: Project, scenes: Vec<SceneRender>, tasks: Vec<Task>) -> Board {
        let status_before = project.status;
        Board {
            project,
            scenes,
            tasks,
            history: Vec::new(),
            status_before,
            touched: BTreeSet::new(),
            inserted: BTreeSet::new(),
            updated: BTreeSet::new(),
        }
    }

    pub fn into_changes(self) -> BoardChanges {
        let status_changed = self.project.status != self.status_before;
        let scenes = self
            .scenes
            .iter()
            .filter(|render| self.touched.contains(&render.scene_id))
            .cloned()
            .collect();
        let inserted = self
            .tasks
            .iter()
            .filter(|task| self.inserted.contains(&task.id))
            .cloned()
            .collect();
        let updated = self
            .tasks
            .iter()
            .filter(|task| self.updated.contains(&task.id) && !self.inserted.contains(&task.id))
            .cloned()
            .collect();
        BoardChanges {
            project: self.project,
            status_changed,
            scenes,
            inserted,
            updated,
            history: self.history,
        }
    }

    pub fn render(&self, scene_id: Uuid) -> Option<&SceneRender> {
        self.scenes
            .iter()
            .find(|render| render.scene_id == scene_id)
    }

    fn render_mut(&mut self, scene_id: Uuid) -> Option<&mut SceneRender> {
        self.touched.insert(scene_id);
        self.scenes
            .iter_mut()
            .find(|render| render.scene_id == scene_id)
    }

    fn task_mut(&mut self, task_id: Uuid) -> Option<&mut Task> {
        self.updated.insert(task_id);
        self.tasks.iter_mut().find(|task| task.id == task_id)
    }

    pub fn task(&self, task_id: Uuid) -> Option<&Task> {
        self.tasks.iter().find(|task| task.id == task_id)
    }

    pub fn active_task(&self, kind: TaskKind, scene_id: Option<Uuid>) -> Option<&Task> {
        self.tasks
            .iter()
            .find(|task| task.is_active() && task.kind == kind && task.scene_id == scene_id)
    }

    pub fn has_active(&self, kind: TaskKind) -> bool {
        self.tasks
            .iter()
            .any(|task| task.is_active() && task.kind == kind)
    }

    /// The most recent compose round.
    pub fn latest_compose(&self) -> Option<&Task> {
        self.tasks
            .iter()
            .filter(|task| task.kind == TaskKind::Compose)
            .max_by_key(|task| task.created_at)
    }

    fn scene(&self, scene_id: Uuid) -> Result<(usize, Scene), DomainError> {
        self.project
            .scene(scene_id)
            .map(|(index, scene)| (index, scene.clone()))
            .ok_or_else(|| DomainError::validation("unknown scene"))
    }

    fn scene_ids(&self) -> Vec<Uuid> {
        self.project.scenes.iter().map(|scene| scene.id).collect()
    }

    fn position(&self, scene_id: Uuid) -> usize {
        self.project
            .scene(scene_id)
            .map(|(index, _)| index + 1)
            .unwrap_or(0)
    }

    fn apply(&mut self, action: ProjectAction) -> Result<(), DomainError> {
        self.project.status = transition(self.project.status, action)?;
        Ok(())
    }

    /// Records a history entry with the change.
    pub fn note(&mut self, kind: &'static str, summary: impl Into<String>) {
        self.history.push(HistoryNote {
            kind,
            summary: summary.into(),
        });
    }

    fn cancel_active(&mut self, kind: TaskKind, scene_id: Option<Uuid>, now: DateTime<Utc>) {
        let ids: Vec<Uuid> = self
            .tasks
            .iter()
            .filter(|task| task.is_active() && task.kind == kind && task.scene_id == scene_id)
            .map(|task| task.id)
            .collect();
        for id in ids {
            if let Some(task) = self.task_mut(id) {
                task.finish(TaskStatus::Cancelled, now);
            }
        }
    }

    /// Cancels every queued and leased task of the project.
    pub fn cancel_all(&mut self, now: DateTime<Utc>) {
        let ids: Vec<Uuid> = self
            .tasks
            .iter()
            .filter(|task| task.is_active())
            .map(|task| task.id)
            .collect();
        for id in ids {
            if let Some(task) = self.task_mut(id) {
                task.finish(TaskStatus::Cancelled, now);
            }
        }
    }

    fn ensure_render(&mut self, scene_id: Uuid, ctx: &RenderContext<'_>) {
        if self.render(scene_id).is_none() {
            self.scenes.push(SceneRender {
                project_id: self.project.id,
                scene_id,
                seed: (ctx.new_seed)(),
                keyframe: MediaSlot::none(ctx.now),
                clip: MediaSlot::none(ctx.now),
            });
        }
        self.touched.insert(scene_id);
    }

    fn common_input(&self) -> Map<String, Value> {
        let format = self.project.format;
        let mut input = Map::new();
        input.insert(
            "project".into(),
            json!({
                "id": self.project.id,
                "format": format,
                "title": self.project.title,
                "keyframe_model": self.project.keyframe_model,
            }),
        );
        input.insert("canvas".into(), json!(canvas(format)));
        input.insert("fps".into(), json!(FPS));
        input
    }

    #[allow(clippy::too_many_arguments)]
    fn push_task(
        &mut self,
        kind: TaskKind,
        scene: Option<&Scene>,
        input: Map<String, Value>,
        sources: Sources,
        outputs: BTreeMap<String, OutputSpec>,
        ctx: &RenderContext<'_>,
    ) -> Uuid {
        let id = (ctx.new_id)();
        let requires = requirements(
            kind,
            scene.map(|scene| scene.kind),
            self.project.keyframe_model,
            scene.is_some_and(|scene| ctx.has_reference(scene)),
        );
        self.tasks.push(Task {
            id,
            project_id: self.project.id,
            scene_id: scene.map(|scene| scene.id),
            kind,
            status: TaskStatus::Queued,
            requires,
            priority: priority(kind),
            attempts: 0,
            worker_id: None,
            lease_expires_at: None,
            progress: 0.0,
            stage: None,
            stage_code: None,
            error: None,
            input: Value::Object(input),
            sources,
            outputs,
            meta: None,
            created_at: ctx.now,
            started_at: None,
            finished_at: None,
            updated_at: ctx.now,
        });
        self.inserted.insert(id);
        id
    }

    /// Per-scene input shared by keyframe and clip tasks, plus the asset
    /// source when the scene references a usable asset.
    fn scene_input(
        &self,
        index: usize,
        scene: &Scene,
        seed: u32,
        ctx: &RenderContext<'_>,
    ) -> Result<(Map<String, Value>, Sources), DomainError> {
        let mut input = self.common_input();
        let mut sources = BTreeMap::new();
        let asset = ctx.scene_source(scene);
        input.insert(
            "scene".into(),
            serde_json::to_value(scene).map_err(|e| DomainError::validation(e.to_string()))?,
        );
        input.insert("scene_index".into(), json!(index));
        input.insert("scene_count".into(), json!(self.project.scenes.len()));
        input.insert("seed".into(), json!(seed));
        input.insert("asset".into(), asset.map(asset_ref).unwrap_or(Value::Null));
        if let Some(asset) = asset {
            sources.insert(
                "asset".into(),
                ObjectRef {
                    key: asset.object_key.clone(),
                    content_type: asset.content_type.clone(),
                },
            );
        }
        Ok((input, sources))
    }

    /// Queues a keyframe for one scene, cancelling an active one. At most one
    /// task per project, scene and kind is active (a unique index enforces it
    /// in the database as well).
    pub(crate) fn enqueue_keyframe(
        &mut self,
        scene_id: Uuid,
        ctx: &RenderContext<'_>,
    ) -> Result<(), DomainError> {
        let (index, scene) = self.scene(scene_id)?;
        self.ensure_render(scene_id, ctx);
        self.cancel_active(TaskKind::Keyframe, Some(scene_id), ctx.now);
        let seed = self.render(scene_id).map(|r| r.seed).unwrap_or_default();
        let (input, sources) = self.scene_input(index, &scene, seed, ctx)?;
        let outputs =
            BTreeMap::from([("keyframe".to_string(), output("keyframe.png", "image/png"))]);
        let task_id = self.push_task(
            TaskKind::Keyframe,
            Some(&scene),
            input,
            sources,
            outputs,
            ctx,
        );
        if let Some(render) = self.render_mut(scene_id) {
            render.keyframe.queue(task_id, ctx.now);
        }
        Ok(())
    }

    /// Queues a clip for one scene from its approved keyframe.
    pub(crate) fn enqueue_clip(
        &mut self,
        scene_id: Uuid,
        ctx: &RenderContext<'_>,
    ) -> Result<(), DomainError> {
        let (index, scene) = self.scene(scene_id)?;
        let render = self.render(scene_id).ok_or_else(|| {
            DomainError::InvalidState(format!("scene {} has no keyframe", index + 1))
        })?;
        let keyframe = match (&render.keyframe.status, &render.keyframe.key) {
            (MediaStatus::Approved, Some(key)) => key.clone(),
            _ => {
                return Err(DomainError::InvalidState(format!(
                    "the keyframe of scene {} is not approved",
                    index + 1
                )));
            }
        };
        let seed = render.seed;
        self.cancel_active(TaskKind::Clip, Some(scene_id), ctx.now);
        let (mut input, mut sources) = self.scene_input(index, &scene, seed, ctx)?;
        input.insert("duration_s".into(), json!(scene.duration_s));
        sources.insert(
            "keyframe".into(),
            ObjectRef {
                key: keyframe,
                content_type: "image/png".into(),
            },
        );
        let outputs = BTreeMap::from([("clip".to_string(), output("clip.mp4", "video/mp4"))]);
        let task_id = self.push_task(TaskKind::Clip, Some(&scene), input, sources, outputs, ctx);
        if let Some(render) = self.render_mut(scene_id) {
            render.clip.queue(task_id, ctx.now);
        }
        Ok(())
    }

    /// Queues the compose: videos from the rendered clips and the saved edit,
    /// slides from the approved keyframes.
    pub(crate) fn enqueue_compose(&mut self, ctx: &RenderContext<'_>) -> Result<(), DomainError> {
        let scenes = self.project.scenes.clone();
        let mut input = self.common_input();
        let mut sources = BTreeMap::new();
        let mut outputs = BTreeMap::new();
        let mut entries = Vec::with_capacity(scenes.len());

        if self.project.format == Format::Video {
            let durations: BTreeMap<Uuid, f64> = self
                .scenes
                .iter()
                .filter_map(|r| r.clip.duration_s.map(|d| (r.scene_id, d)))
                .collect();
            let edit: Option<Edit> = self
                .project
                .edit
                .as_ref()
                .map(|edit| edit.fitted(|id| durations.get(&id).copied()));
            let cut: Vec<Uuid> = match &edit {
                Some(edit) => edit.clips.iter().map(|clip| clip.scene_id).collect(),
                None => self.scene_ids(),
            };
            for scene in &scenes {
                let clip = self.render(scene.id).map(|r| &r.clip);
                entries.push(json!({
                    "scene": scene,
                    "clip_duration_s": clip.and_then(|c| c.duration_s),
                }));
                if !cut.contains(&scene.id) {
                    continue;
                }
                match clip {
                    Some(MediaSlot {
                        status: MediaStatus::Ready,
                        key: Some(key),
                        ..
                    }) => {
                        sources.insert(
                            format!("clip:{}", scene.id),
                            ObjectRef {
                                key: key.clone(),
                                content_type: "video/mp4".into(),
                            },
                        );
                    }
                    _ => {
                        return Err(DomainError::InvalidState(format!(
                            "the clip of scene {} is not ready",
                            scene.id
                        )));
                    }
                }
            }
            // A track deleted since the edit was saved is left out.
            let music = edit
                .as_ref()
                .and_then(|edit| edit.music.as_ref())
                .and_then(|music| ctx.asset(music.asset_id).filter(|a| a.is_ready_audio()));
            if let Some(track) = music {
                sources.insert(
                    "music".into(),
                    ObjectRef {
                        key: track.object_key.clone(),
                        content_type: track.content_type.clone(),
                    },
                );
            }
            let edit = edit.map(|mut edit| {
                if music.is_none() {
                    edit.music = None;
                }
                edit
            });
            input.insert("scenes".into(), Value::Array(entries));
            input.insert("edit".into(), json!(edit));
            input.insert(
                "music".into(),
                music
                    .map(|track| json!({ "asset_id": track.id, "duration_s": track.duration_s }))
                    .unwrap_or(Value::Null),
            );
            outputs.insert("video".into(), output("video.mp4", "video/mp4"));
            outputs.insert(
                "video_silent".into(),
                output("video-silent.mp4", "video/mp4"),
            );
            outputs.insert("poster".into(), output("poster.jpg", "image/jpeg"));
        } else {
            for scene in &scenes {
                match self.render(scene.id).map(|r| &r.keyframe) {
                    Some(MediaSlot {
                        status: MediaStatus::Approved,
                        key: Some(key),
                        ..
                    }) => {
                        sources.insert(
                            format!("keyframe:{}", scene.id),
                            ObjectRef {
                                key: key.clone(),
                                content_type: "image/png".into(),
                            },
                        );
                    }
                    _ => {
                        return Err(DomainError::InvalidState(format!(
                            "the keyframe of scene {} is not approved",
                            scene.id
                        )));
                    }
                }
                entries.push(json!({ "scene": scene, "clip_duration_s": null }));
                outputs.insert(
                    format!("slide:{}", scene.id),
                    output(format!("slide-{}.png", scene.id), "image/png"),
                );
            }
            input.insert("scenes".into(), Value::Array(entries));
            input.insert("edit".into(), Value::Null);
            input.insert("music".into(), Value::Null);
        }
        self.cancel_active(TaskKind::Compose, None, ctx.now);
        self.push_task(TaskKind::Compose, None, input, sources, outputs, ctx);
        Ok(())
    }

    fn all_clips_ready(&self) -> bool {
        self.scene_ids().iter().all(|id| {
            self.render(*id)
                .is_some_and(|r| r.clip.status == MediaStatus::Ready && r.clip.key.is_some())
        })
    }

    // ----- Admin actions ----------------------------------------------------------

    /// Gate 1: the project leaves `draft`; one render row per scene with a
    /// fresh seed and a keyframe task each.
    pub fn submit(&mut self, ctx: &RenderContext<'_>) -> Result<(), DomainError> {
        self.apply(ProjectAction::Submit)?;
        for scene_id in self.scene_ids() {
            self.enqueue_keyframe(scene_id, ctx)?;
        }
        let count = self.project.scenes.len();
        self.note("submitted", format!("Submitted; {count} keyframes queued"));
        Ok(())
    }

    /// Cancels the project and every queued or leased task.
    pub fn cancel(&mut self, now: DateTime<Utc>) -> Result<(), DomainError> {
        self.apply(ProjectAction::Cancel)?;
        self.cancel_all(now);
        self.note("cancelled", "Project cancelled");
        Ok(())
    }

    /// A new keyframe for one scene; `new_seed` draws a fresh seed, `prompt`
    /// replaces the scene's image prompt. The project goes back to
    /// `keyframes`.
    pub fn regenerate_keyframe(
        &mut self,
        scene_id: Uuid,
        new_seed: bool,
        prompt: Option<String>,
        ctx: &RenderContext<'_>,
    ) -> Result<(), DomainError> {
        let (index, scene) = self.scene(scene_id)?;
        let prompt = prompt
            .map(|prompt| scene_text("prompt", prompt, scene.kind))
            .transpose()?;
        self.apply(ProjectAction::RegenerateKeyframe)?;
        if let Some(prompt) = prompt
            && let Some(target) = self.project.scenes.get_mut(index)
        {
            target.prompt = Some(prompt);
        }
        self.ensure_render(scene_id, ctx);
        if new_seed && let Some(render) = self.render_mut(scene_id) {
            render.seed = (ctx.new_seed)();
        }
        self.enqueue_keyframe(scene_id, ctx)?;
        self.note(
            "keyframe_regenerated",
            format!("Keyframe of scene {} regenerated", index + 1),
        );
        Ok(())
    }

    pub fn approve_keyframe(
        &mut self,
        scene_id: Uuid,
        now: DateTime<Utc>,
    ) -> Result<(), DomainError> {
        self.apply(ProjectAction::ApproveKeyframe)?;
        let position = self.position(scene_id);
        let render = self
            .render_mut(scene_id)
            .filter(|render| render.keyframe.status == MediaStatus::Ready)
            .ok_or_else(|| {
                DomainError::InvalidState(format!("the keyframe of scene {position} is not ready"))
            })?;
        render.keyframe.status = MediaStatus::Approved;
        render.keyframe.updated_at = now;
        self.note(
            "keyframe_approved",
            format!("Keyframe of scene {position} approved"),
        );
        Ok(())
    }

    /// Gate 2: every keyframe becomes `approved`; videos queue a clip per
    /// scene, slides go straight to the compose.
    pub fn approve_keyframes(&mut self, ctx: &RenderContext<'_>) -> Result<(), DomainError> {
        self.apply(ProjectAction::ApproveKeyframes)?;
        let ids = self.scene_ids();
        for (index, scene_id) in ids.iter().enumerate() {
            let settled = self
                .render(*scene_id)
                .is_some_and(|r| r.keyframe.is_final())
                && self
                    .active_task(TaskKind::Keyframe, Some(*scene_id))
                    .is_none();
            if !settled {
                return Err(DomainError::InvalidState(format!(
                    "the keyframe of scene {} is not ready",
                    index + 1
                )));
            }
        }
        for scene_id in &ids {
            if let Some(render) = self.render_mut(*scene_id)
                && render.keyframe.status != MediaStatus::Approved
            {
                render.keyframe.status = MediaStatus::Approved;
                render.keyframe.updated_at = ctx.now;
            }
        }
        if self.project.format == Format::Video {
            for scene_id in &ids {
                self.enqueue_clip(*scene_id, ctx)?;
            }
            self.note(
                "keyframes_approved",
                format!("Keyframes approved; {} clips queued", ids.len()),
            );
        } else {
            self.enqueue_compose(ctx)?;
            self.note("keyframes_approved", "Keyframes approved; slides queued");
        }
        Ok(())
    }

    /// A new clip for one video scene; cancels an active compose (the next
    /// one follows automatically). `motion` replaces the scene's motion
    /// prompt.
    pub fn rerender_clip(
        &mut self,
        scene_id: Uuid,
        new_seed: bool,
        motion: Option<String>,
        ctx: &RenderContext<'_>,
    ) -> Result<(), DomainError> {
        let (index, scene) = self.scene(scene_id)?;
        let motion = motion
            .map(|motion| scene_text("motion", motion, scene.kind))
            .transpose()?;
        let clip_failed = self
            .render(scene_id)
            .is_some_and(|r| r.clip.status == MediaStatus::Failed);
        self.apply(ProjectAction::RerenderClip {
            format: self.project.format,
            clip_failed,
        })?;
        if let Some(motion) = motion
            && let Some(target) = self.project.scenes.get_mut(index)
        {
            target.motion = Some(motion);
        }
        if new_seed && let Some(render) = self.render_mut(scene_id) {
            render.seed = (ctx.new_seed)();
        }
        self.cancel_active(TaskKind::Compose, None, ctx.now);
        self.enqueue_clip(scene_id, ctx)?;
        self.note(
            "clip_rerender_queued",
            format!("Clip of scene {} re-render queued", index + 1),
        );
        Ok(())
    }

    /// A new compose with the saved edit.
    pub fn render_final(&mut self, ctx: &RenderContext<'_>) -> Result<(), DomainError> {
        let video = self.project.format == Format::Video;
        let compose_failed = self
            .latest_compose()
            .is_some_and(|task| task.status == TaskStatus::Failed);
        let inputs_ready = !video || self.all_clips_ready();
        self.apply(ProjectAction::RenderFinal {
            retry: compose_failed && inputs_ready && !self.has_active(TaskKind::Clip),
        })?;
        if !inputs_ready {
            return Err(DomainError::InvalidState(
                "every clip must be ready before the final render".into(),
            ));
        }
        self.enqueue_compose(ctx)?;
        self.note("final_render_queued", "Final render queued");
        Ok(())
    }

    /// Saves the cut, validated against the rendered clips and the music
    /// library (`assets`).
    pub fn save_edit(&mut self, edit: Edit, assets: &[Asset]) -> Result<(), DomainError> {
        self.apply(ProjectAction::SaveEdit {
            format: self.project.format,
        })?;
        let clips: Vec<ClipInfo> = self
            .scene_ids()
            .into_iter()
            .map(|scene_id| {
                let clip = self.render(scene_id).map(|r| &r.clip);
                ClipInfo {
                    scene_id,
                    status: clip.map_or(MediaStatus::None, |c| c.status),
                    duration_s: clip.and_then(|c| c.duration_s),
                }
            })
            .collect();
        let music = edit
            .music
            .as_ref()
            .and_then(|music| assets.iter().find(|asset| asset.id == music.asset_id));
        let edit = validate_edit(edit, &clips, music)?;
        let summary = format!(
            "Edit saved: {} clips{}",
            edit.clips.len(),
            if edit.music.is_some() {
                ", with music"
            } else {
                ""
            }
        );
        self.project.edit = Some(edit);
        self.note("edit_saved", summary);
        Ok(())
    }

    pub fn approve_final(&mut self) -> Result<(), DomainError> {
        self.apply(ProjectAction::ApproveFinal)?;
        self.note("final_approved", "Final cut approved");
        Ok(())
    }

    /// Back to gate 2: approved keyframes return to `ready`; clips and the
    /// final media stay for reference until replaced.
    pub fn reject_final(&mut self, now: DateTime<Utc>) -> Result<(), DomainError> {
        self.apply(ProjectAction::RejectFinal)?;
        let ids: Vec<Uuid> = self.scenes.iter().map(|r| r.scene_id).collect();
        for scene_id in ids {
            if let Some(render) = self.render_mut(scene_id)
                && render.keyframe.status == MediaStatus::Approved
            {
                render.keyframe.status = MediaStatus::Ready;
                render.keyframe.updated_at = now;
            }
        }
        self.note("final_rejected", "Final cut rejected; back to keyframes");
        Ok(())
    }

    // ----- Worker results -----------------------------------------------------------

    /// A task finished with its outputs uploaded (the caller checked the
    /// lease and the objects). Updates the medium, then moves the project on.
    pub fn complete(
        &mut self,
        task_id: Uuid,
        meta: Option<Value>,
        duration_s: Option<f64>,
        ctx: &RenderContext<'_>,
    ) -> Result<(), DomainError> {
        let task = self
            .task(task_id)
            .cloned()
            .ok_or_else(|| DomainError::InvalidState("unknown task".into()))?;
        let keys = task.output_keys();
        if let Some(stored) = self.task_mut(task_id) {
            stored.progress = 1.0;
            stored.meta = meta;
            stored.finish(TaskStatus::Done, ctx.now);
        }
        let key = |name: &str| keys.get(name).map(|object| object.key.clone());
        match (task.kind, task.scene_id) {
            (TaskKind::Keyframe, Some(scene_id)) => {
                // A result of a superseded task (the admin regenerated
                // meanwhile) must not overwrite the newer one.
                if let (Some(render), Some(key)) = (self.render_mut(scene_id), key("keyframe"))
                    && render.keyframe.task_id == Some(task_id)
                {
                    render.keyframe.ready(key, None, task.attempts, ctx.now);
                }
                self.settle_keyframes();
            }
            (TaskKind::Clip, Some(scene_id)) => {
                if let (Some(render), Some(key)) = (self.render_mut(scene_id), key("clip"))
                    && render.clip.task_id == Some(task_id)
                {
                    render.clip.ready(key, duration_s, task.attempts, ctx.now);
                }
                self.compose_when_clips_ready(ctx)?;
            }
            (TaskKind::Compose, _) => {
                let slides = self
                    .scene_ids()
                    .into_iter()
                    .filter_map(|scene_id| {
                        key(&format!("slide:{scene_id}")).map(|key| SlideKey { scene_id, key })
                    })
                    .collect();
                self.project.final_media = Some(FinalMedia {
                    task_id,
                    video_key: key("video"),
                    video_silent_key: key("video_silent"),
                    poster_key: key("poster"),
                    slides,
                    duration_s,
                    rendered_at: ctx.now,
                });
                if self.project.status == ProjectStatus::Rendering {
                    self.apply(ProjectAction::ComposeDone)?;
                    self.note("final_ready", "Final render ready for review");
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// A task failed. Returns whether it went back to the queue (`retryable`
    /// and fewer than [`MAX_ATTEMPTS`] attempts); otherwise the medium shows
    /// `failed` and the project reacts.
    pub fn fail(
        &mut self,
        task_id: Uuid,
        error: &str,
        retryable: bool,
        now: DateTime<Utc>,
    ) -> bool {
        let Some(task) = self.task(task_id).cloned() else {
            return false;
        };
        let requeue = retryable && task.attempts < MAX_ATTEMPTS;
        if let Some(stored) = self.task_mut(task_id) {
            stored.error = Some(truncate_chars(error, TASK_ERROR_MAX_CHARS));
            if requeue {
                stored.requeue(now);
            } else {
                stored.finish(TaskStatus::Failed, now);
            }
        }
        if requeue {
            return true;
        }
        let summary_error = first_line_of(error);
        match (task.kind, task.scene_id) {
            (TaskKind::Keyframe, Some(scene_id)) => {
                let position = self.position(scene_id);
                if let Some(render) = self.render_mut(scene_id)
                    && render.keyframe.task_id == Some(task_id)
                {
                    render.keyframe.fail(error, task.attempts, now);
                }
                self.note(
                    "keyframe_failed",
                    format!("Keyframe of scene {position} failed: {summary_error}"),
                );
                self.settle_keyframes();
            }
            (TaskKind::Clip, Some(scene_id)) => {
                let position = self.position(scene_id);
                if let Some(render) = self.render_mut(scene_id)
                    && render.clip.task_id == Some(task_id)
                {
                    render.clip.fail(error, task.attempts, now);
                }
                self.note(
                    "clip_failed",
                    format!("Clip of scene {position} failed: {summary_error}"),
                );
            }
            (TaskKind::Compose, _) => {
                self.note(
                    "compose_failed",
                    format!("Final render failed: {summary_error}"),
                );
            }
            _ => {}
        }
        false
    }

    /// `keyframes -> keyframes_review` once no keyframe task is active.
    fn settle_keyframes(&mut self) {
        if self.project.status == ProjectStatus::Keyframes
            && !self.has_active(TaskKind::Keyframe)
            && self.apply(ProjectAction::KeyframesSettled).is_ok()
        {
            let failed = self
                .scenes
                .iter()
                .filter(|r| r.keyframe.status == MediaStatus::Failed)
                .count();
            let summary = if failed == 0 {
                "Keyframes ready for review".to_string()
            } else {
                format!("Keyframes ready for review ({failed} failed)")
            };
            self.note("keyframes_ready", summary);
        }
    }

    /// A video in `rendering` with every clip ready and nothing active gets
    /// its compose.
    fn compose_when_clips_ready(&mut self, ctx: &RenderContext<'_>) -> Result<(), DomainError> {
        if self.project.format == Format::Video
            && self.project.status == ProjectStatus::Rendering
            && !self.has_active(TaskKind::Clip)
            && !self.has_active(TaskKind::Compose)
            && self.all_clips_ready()
        {
            self.enqueue_compose(ctx)?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    use chrono::Duration;

    use super::*;
    use crate::domain::asset::tests::asset;
    use crate::domain::edit::{EditClip, EditMusic};
    use crate::domain::project::tests::{now, project};
    use crate::domain::types::AssetKind;
    use crate::domain::types::{AssetStatus, Capability, KeyframeModel};
    use serde_json::json;

    static IDS: AtomicU64 = AtomicU64::new(1);
    static SEEDS: AtomicU32 = AtomicU32::new(7);

    fn next_id() -> Uuid {
        Uuid::from_u128(0xabc0_0000 + IDS.fetch_add(1, Ordering::SeqCst) as u128)
    }

    fn next_seed() -> u32 {
        SEEDS.fetch_add(1, Ordering::SeqCst)
    }

    fn ctx(assets: &[Asset]) -> RenderContext<'_> {
        RenderContext {
            now: now(),
            assets,
            new_id: &next_id,
            new_seed: &next_seed,
        }
    }

    const KINDS: [SceneKind; 3] = [
        SceneKind::Generated,
        SceneKind::DeviceScreen,
        SceneKind::TextCard,
    ];

    fn draft(format: Format) -> Board {
        Board::new(project(format, &KINDS), vec![], vec![])
    }

    fn worker() -> Uuid {
        Uuid::from_u128(42)
    }

    /// Applies the planned changes like the repository would, so a test can
    /// chain several plans.
    fn replay(board: Board) -> Board {
        let changes = board.clone().into_changes();
        let mut tasks = board.tasks;
        tasks.retain(|t| t.is_active() || t.kind == TaskKind::Compose);
        Board::new(changes.project, board.scenes, tasks)
    }

    fn run_all(board: &mut Board, kind: TaskKind) {
        let ids: Vec<Uuid> = board
            .tasks
            .iter()
            .filter(|t| t.is_active() && t.kind == kind)
            .map(|t| t.id)
            .collect();
        for id in ids {
            board
                .tasks
                .iter_mut()
                .find(|t| t.id == id)
                .unwrap()
                .lease(worker(), now());
            let duration = (kind != TaskKind::Keyframe).then_some(4.0);
            board.complete(id, None, duration, &ctx(&[])).unwrap();
        }
    }

    fn submitted(format: Format) -> Board {
        let mut board = draft(format);
        board.submit(&ctx(&[])).unwrap();
        replay(board)
    }

    fn reviewed(format: Format) -> Board {
        let mut board = submitted(format);
        run_all(&mut board, TaskKind::Keyframe);
        let board = replay(board);
        assert_eq!(board.project.status, ProjectStatus::KeyframesReview);
        board
    }

    fn scene_ids(board: &Board) -> Vec<Uuid> {
        board.scene_ids()
    }

    #[test]
    fn submitting_queues_one_keyframe_per_scene_with_a_seed() {
        let mut board = draft(Format::Video);
        board.submit(&ctx(&[])).unwrap();
        let changes = board.into_changes();
        assert_eq!(changes.project.status, ProjectStatus::Keyframes);
        assert_eq!(changes.scenes.len(), 3);
        assert_eq!(changes.inserted.len(), 3);
        assert!(changes.status_changed);
        let task = &changes.inserted[0];
        assert_eq!(task.kind, TaskKind::Keyframe);
        assert_eq!(task.input["canvas"]["height"], 1920);
        assert_eq!(task.input["fps"], 30);
        assert_eq!(task.input["scene_index"], 0);
        assert_eq!(task.input["scene_count"], 3);
        assert_eq!(task.input["asset"], Value::Null);
        assert_eq!(task.input["seed"], json!(changes.scenes[0].seed));
        assert_eq!(task.input["project"]["keyframe_model"], "local");
        assert_eq!(task.input["scene"]["kind"], "generated");
        assert_eq!(task.requires, vec![Capability::Comfyui, Capability::Ffmpeg]);
        // The text card renders from a template, not a GPU.
        assert_eq!(
            changes.inserted[2].requires,
            vec![Capability::Ffmpeg, Capability::Chrome]
        );
        assert!(
            changes
                .scenes
                .iter()
                .all(|r| r.keyframe.status == MediaStatus::Queued)
        );
        let kinds: Vec<&str> = changes.history.iter().map(|n| n.kind).collect();
        assert_eq!(kinds, ["submitted"]);
    }

    #[test]
    fn a_video_goes_from_keyframes_to_final_review() {
        let mut submitted = submitted(Format::Video);
        run_all(&mut submitted, TaskKind::Keyframe);
        assert_eq!(submitted.history.last().unwrap().kind, "keyframes_ready");
        let mut board = replay(submitted);
        assert_eq!(board.project.status, ProjectStatus::KeyframesReview);
        assert!(!board.clone().into_changes().status_changed);

        board.approve_keyframes(&ctx(&[])).unwrap();
        assert_eq!(board.project.status, ProjectStatus::Rendering);
        let clips: Vec<&Task> = board
            .tasks
            .iter()
            .filter(|t| t.kind == TaskKind::Clip)
            .collect();
        assert_eq!(clips.len(), 3);
        assert!(clips[0].sources["keyframe"].key.ends_with("keyframe.png"));
        assert_eq!(clips[0].input["duration_s"], json!(3.0));
        assert_eq!(clips[2].requires, vec![Capability::Ffmpeg]);

        let mut board = replay(board);
        run_all(&mut board, TaskKind::Clip);
        let compose = board.active_task(TaskKind::Compose, None).unwrap();
        assert_eq!(compose.sources.len(), 3);
        assert_eq!(compose.input["edit"], Value::Null);
        assert_eq!(compose.input["scenes"][0]["clip_duration_s"], json!(4.0));
        assert!(compose.outputs.contains_key("video_silent"));
        // Per-scene media updates alone do not change the status.
        assert_eq!(board.project.status, ProjectStatus::Rendering);

        let mut board = replay(board);
        run_all(&mut board, TaskKind::Compose);
        assert_eq!(board.project.status, ProjectStatus::FinalReview);
        let media = board.project.final_media.clone().unwrap();
        assert!(media.video_key.unwrap().ends_with("video.mp4"));
        assert_eq!(media.duration_s, Some(4.0));
        assert_eq!(board.history.last().unwrap().kind, "final_ready");
    }

    #[test]
    fn slides_compose_right_after_gate_two() {
        assert_eq!(
            submitted(Format::Slides).tasks[0].input["canvas"]["height"],
            1350
        );
        let mut board = reviewed(Format::Slides);
        board.approve_keyframes(&ctx(&[])).unwrap();
        let compose = board.active_task(TaskKind::Compose, None).unwrap().clone();
        assert!(!board.tasks.iter().any(|t| t.kind == TaskKind::Clip));
        let first = scene_ids(&board)[0];
        assert!(compose.sources.contains_key(&format!("keyframe:{first}")));
        assert_eq!(
            compose.outputs[&format!("slide:{first}")].file,
            format!("slide-{first}.png")
        );
        let mut board = replay(board);
        run_all(&mut board, TaskKind::Compose);
        assert_eq!(board.project.status, ProjectStatus::FinalReview);
        assert_eq!(board.project.final_media.unwrap().slides.len(), 3);
    }

    #[test]
    fn a_retryable_failure_requeues_until_the_attempts_run_out() {
        let mut board = submitted(Format::Video);
        let first = board.tasks[0].id;
        board.tasks[0].lease(worker(), now());
        assert!(board.fail(first, "OOM", true, now()));
        assert_eq!(board.task(first).unwrap().status, TaskStatus::Queued);
        assert_eq!(board.task(first).unwrap().worker_id, None);
        for _ in 0..2 {
            board.tasks[0].lease(worker(), now());
        }
        assert_eq!(board.tasks[0].attempts, 3);
        assert!(!board.fail(first, "OOM again", true, now()));
        assert_eq!(board.task(first).unwrap().status, TaskStatus::Failed);
        assert_eq!(
            board.render(scene_ids(&board)[0]).unwrap().keyframe.status,
            MediaStatus::Failed
        );
    }

    #[test]
    fn a_non_retryable_failure_is_final_at_once() {
        let mut board = submitted(Format::Video);
        let first = board.tasks[0].id;
        board.tasks[0].lease(worker(), now());
        assert!(!board.fail(first, "invalid task", false, now()));
        assert_eq!(board.task(first).unwrap().attempts, 1);
        assert_eq!(board.task(first).unwrap().status, TaskStatus::Failed);
    }

    #[test]
    fn a_failed_keyframe_still_settles_the_gate_and_blocks_approval() {
        let mut board = submitted(Format::Video);
        let first = board.tasks[0].id;
        board.tasks[0].lease(worker(), now());
        assert!(!board.fail(first, "bad input", false, now()));
        run_all(&mut board, TaskKind::Keyframe);
        assert_eq!(board.project.status, ProjectStatus::KeyframesReview);
        assert!(board.history.last().unwrap().summary.contains("1 failed"));

        let mut blocked = replay(board.clone());
        assert!(matches!(
            blocked.approve_keyframes(&ctx(&[])),
            Err(DomainError::InvalidState(_))
        ));

        let mut board = replay(board);
        let scene = scene_ids(&board)[0];
        let seed = board.render(scene).unwrap().seed;
        board
            .regenerate_keyframe(scene, true, None, &ctx(&[]))
            .unwrap();
        assert_eq!(board.project.status, ProjectStatus::Keyframes);
        assert_ne!(board.render(scene).unwrap().seed, seed);
        assert_eq!(
            board.render(scene).unwrap().keyframe.status,
            MediaStatus::Queued
        );
    }

    #[test]
    fn regenerating_cancels_the_active_task_and_ignores_its_late_result() {
        let mut board = submitted(Format::Video);
        let scene = scene_ids(&board)[1];
        let old = board
            .active_task(TaskKind::Keyframe, Some(scene))
            .unwrap()
            .id;
        board
            .tasks
            .iter_mut()
            .find(|t| t.id == old)
            .unwrap()
            .lease(worker(), now());
        let seed = board.render(scene).unwrap().seed;
        board
            .regenerate_keyframe(scene, false, Some("  a new prompt ".into()), &ctx(&[]))
            .unwrap();
        assert_eq!(board.task(old).unwrap().status, TaskStatus::Cancelled);
        let new = board
            .active_task(TaskKind::Keyframe, Some(scene))
            .unwrap()
            .id;
        assert_ne!(new, old);
        assert_eq!(board.render(scene).unwrap().seed, seed);
        assert_eq!(
            board.project.scene(scene).unwrap().1.prompt.as_deref(),
            Some("a new prompt")
        );
        // The cancelled task's worker finishes anyway: the slot keeps
        // pointing at the new task and stays queued.
        board.complete(old, None, None, &ctx(&[])).unwrap();
        let slot = &board.render(scene).unwrap().keyframe;
        assert_eq!(slot.status, MediaStatus::Queued);
        assert_eq!(slot.task_id, Some(new));
        let changes = board.into_changes();
        assert_eq!(changes.inserted.len(), 1);
    }

    #[test]
    fn regenerating_validates_the_prompt_before_touching_anything() {
        let mut board = reviewed(Format::Video);
        let text_card = scene_ids(&board)[2];
        let result =
            board.regenerate_keyframe(text_card, false, Some("a prompt".into()), &ctx(&[]));
        assert!(matches!(result, Err(DomainError::Validation(_))));
        assert_eq!(board.project.status, ProjectStatus::KeyframesReview);
        let first = scene_ids(&board)[0];
        let empty = board.regenerate_keyframe(first, false, Some("  ".into()), &ctx(&[]));
        assert!(matches!(empty, Err(DomainError::Validation(_))));
        assert_eq!(board.project.status, ProjectStatus::KeyframesReview);
    }

    #[test]
    fn approving_keyframes_one_by_one_needs_a_ready_keyframe() {
        let mut board = submitted(Format::Video);
        let scene = scene_ids(&board)[0];
        assert!(board.approve_keyframe(scene, now()).is_err());
        let mut board = reviewed(Format::Video);
        let scene = scene_ids(&board)[0];
        board.approve_keyframe(scene, now()).unwrap();
        assert_eq!(
            board.render(scene).unwrap().keyframe.status,
            MediaStatus::Approved
        );
        board.approve_keyframes(&ctx(&[])).unwrap();
    }

    #[test]
    fn the_remote_model_routes_generated_keyframes_to_remote_workers() {
        use Capability::*;
        let mut p = project(Format::Video, &KINDS);
        p.keyframe_model = KeyframeModel::Remote;
        let mut board = Board::new(p, vec![], vec![]);
        board.submit(&ctx(&[])).unwrap();
        let requires: Vec<Vec<Capability>> =
            board.tasks.iter().map(|t| t.requires.clone()).collect();
        assert_eq!(
            requires,
            [
                vec![RemoteImage, Ffmpeg],
                vec![RemoteImage, Ffmpeg],
                vec![Ffmpeg, Chrome]
            ]
        );
        assert!(
            board
                .tasks
                .iter()
                .all(|t| t.input["project"]["keyframe_model"] == "remote")
        );
        // Clips still render locally.
        let mut board = replay(board);
        run_all(&mut board, TaskKind::Keyframe);
        let mut board = replay(board);
        board.approve_keyframes(&ctx(&[])).unwrap();
        let clip = board
            .tasks
            .iter()
            .find(|t| t.kind == TaskKind::Clip)
            .unwrap();
        assert_eq!(clip.requires, vec![Comfyui, Ffmpeg]);
    }

    #[test]
    fn a_reference_image_becomes_an_input_and_routes_the_keyframe_remotely() {
        use Capability::*;
        let logo = asset(AssetKind::Image, AssetStatus::Ready);
        let mut p = project(Format::Video, &KINDS);
        p.scenes[0].asset_id = Some(logo.id);
        assert_eq!(p.keyframe_model, KeyframeModel::Local);
        let mut board = Board::new(p, vec![], vec![]);
        let assets = [logo.clone()];
        board.submit(&ctx(&assets)).unwrap();
        let task = &board.tasks[0];
        assert_eq!(task.requires, vec![RemoteImage, Ffmpeg]);
        assert_eq!(task.input["asset"]["id"], json!(logo.id));
        assert_eq!(task.input["scene"]["asset_id"], json!(logo.id));
        assert_eq!(task.sources["asset"].key, logo.object_key);
        // The device scene (own asset, not a reference) is unchanged.
        assert_eq!(board.tasks[1].requires, vec![Comfyui, Ffmpeg]);
    }

    #[test]
    fn an_unresolvable_reference_changes_nothing() {
        use Capability::*;
        let recording = asset(AssetKind::ScreenRecording, AssetStatus::Ready);
        let pending = asset(AssetKind::Image, AssetStatus::Pending);
        for (asset_id, assets) in [
            (Uuid::new_v4(), vec![]),
            (recording.id, vec![recording.clone()]),
            (pending.id, vec![pending.clone()]),
        ] {
            let mut p = project(Format::Video, &KINDS);
            p.scenes[0].asset_id = Some(asset_id);
            let mut board = Board::new(p, vec![], vec![]);
            board.submit(&ctx(&assets)).unwrap();
            let task = &board.tasks[0];
            assert_eq!(task.requires, vec![Comfyui, Ffmpeg]);
            assert_eq!(task.input["asset"], Value::Null);
            assert!(!task.sources.contains_key("asset"));
        }
    }

    #[test]
    fn a_device_scene_carries_its_screen_asset() {
        let mut p = project(Format::Video, &KINDS);
        let recording = asset(AssetKind::ScreenRecording, AssetStatus::Ready);
        p.scenes[1].asset_id = Some(recording.id);
        let mut board = Board::new(p, vec![], vec![]);
        let assets = [recording.clone()];
        board.submit(&ctx(&assets)).unwrap();
        let task = &board.tasks[1];
        assert_eq!(task.input["asset"]["kind"], "screen_recording");
        assert_eq!(task.sources["asset"].content_type, recording.content_type);
        assert_eq!(task.input["scene"]["device"], "phone");
    }

    #[test]
    fn cancelling_cancels_every_active_task() {
        let mut board = submitted(Format::Video);
        board.tasks[0].lease(worker(), now());
        board.cancel(now()).unwrap();
        assert_eq!(board.project.status, ProjectStatus::Cancelled);
        assert!(
            board
                .tasks
                .iter()
                .all(|t| t.status == TaskStatus::Cancelled)
        );
        assert!(board.cancel(now()).is_err());
    }

    fn final_review(format: Format) -> Board {
        let mut board = reviewed(format);
        board.approve_keyframes(&ctx(&[])).unwrap();
        let mut board = replay(board);
        if format == Format::Video {
            run_all(&mut board, TaskKind::Clip);
            board = replay(board);
        }
        run_all(&mut board, TaskKind::Compose);
        let board = replay(board);
        assert_eq!(board.project.status, ProjectStatus::FinalReview);
        board
    }

    #[test]
    fn rerendering_a_clip_cancels_the_compose_and_follows_up() {
        let mut board = final_review(Format::Video);
        let scene = scene_ids(&board)[0];
        board
            .rerender_clip(scene, true, Some("slow pan".into()), &ctx(&[]))
            .unwrap();
        assert_eq!(board.project.status, ProjectStatus::Rendering);
        assert_eq!(
            board.project.scene(scene).unwrap().1.motion.as_deref(),
            Some("slow pan")
        );
        assert_eq!(
            board.latest_compose().unwrap().status,
            TaskStatus::Done,
            "a finished compose stays as the record"
        );
        let mut board = replay(board);
        run_all(&mut board, TaskKind::Clip);
        // The finished clip triggers the next compose by itself.
        assert!(board.active_task(TaskKind::Compose, None).is_some());
        let mut board = replay(board);
        run_all(&mut board, TaskKind::Compose);
        assert_eq!(board.project.status, ProjectStatus::FinalReview);
    }

    #[test]
    fn slides_have_no_clips_to_rerender() {
        let mut board = final_review(Format::Slides);
        let scene = scene_ids(&board)[0];
        assert!(board.rerender_clip(scene, false, None, &ctx(&[])).is_err());
    }

    #[test]
    fn a_failed_compose_can_be_retried_while_rendering() {
        let mut board = reviewed(Format::Video);
        board.approve_keyframes(&ctx(&[])).unwrap();
        let mut board = replay(board);
        run_all(&mut board, TaskKind::Clip);
        let mut board = replay(board);
        let compose = board.active_task(TaskKind::Compose, None).unwrap().id;
        board
            .tasks
            .iter_mut()
            .find(|t| t.id == compose)
            .unwrap()
            .lease(worker(), now());
        assert!(!board.fail(compose, "ffmpeg exploded", false, now()));
        assert_eq!(board.project.status, ProjectStatus::Rendering);
        assert_eq!(board.history.last().unwrap().kind, "compose_failed");

        let mut board = replay(board);
        board.render_final(&ctx(&[])).unwrap();
        assert_eq!(board.project.status, ProjectStatus::Rendering);
        assert!(board.active_task(TaskKind::Compose, None).is_some());
        // Not allowed once a compose is healthy and nothing failed.
        let mut board = replay(board);
        assert!(board.render_final(&ctx(&[])).is_err());
    }

    #[test]
    fn the_saved_edit_shapes_the_next_compose() {
        let mut board = final_review(Format::Video);
        let [a, b, _] = scene_ids(&board)[..] else {
            panic!("three scenes")
        };
        let track = asset(AssetKind::Audio, AssetStatus::Ready);
        let edit = Edit {
            clips: vec![
                EditClip {
                    scene_id: b,
                    in_s: 0.0,
                    out_s: 2.0,
                },
                EditClip {
                    scene_id: a,
                    in_s: 1.0,
                    out_s: 3.0,
                },
            ],
            music: Some(EditMusic {
                asset_id: track.id,
                start_at_s: 5.0,
                gain_db: -3.0,
                fade_in_s: 0.5,
                fade_out_s: 1.0,
            }),
        };
        let assets = [track.clone()];
        board.save_edit(edit, &assets).unwrap();
        board.render_final(&ctx(&assets)).unwrap();
        let compose = board.active_task(TaskKind::Compose, None).unwrap();
        // Only the cut clips and the music are inputs; both orders survive.
        assert!(compose.sources.contains_key(&format!("clip:{a}")));
        assert!(compose.sources.contains_key(&format!("clip:{b}")));
        assert!(compose.sources.contains_key("music"));
        assert_eq!(compose.sources.len(), 3);
        assert_eq!(compose.input["edit"]["clips"][0]["scene_id"], json!(b));
        assert_eq!(compose.input["music"]["asset_id"], json!(track.id));

        // Without the track (deleted meanwhile) the music is left out.
        let mut board = replay(board);
        board.cancel_all(now());
        board.enqueue_compose(&ctx(&[])).unwrap();
        let compose = board.active_task(TaskKind::Compose, None).unwrap();
        assert!(!compose.sources.contains_key("music"));
        assert_eq!(compose.input["edit"]["music"], Value::Null);
    }

    #[test]
    fn rejecting_the_final_cut_sends_approved_keyframes_back_to_review() {
        let mut board = final_review(Format::Video);
        board.reject_final(now()).unwrap();
        assert_eq!(board.project.status, ProjectStatus::KeyframesReview);
        assert!(
            board
                .scenes
                .iter()
                .all(|r| r.keyframe.status == MediaStatus::Ready)
        );
        assert!(board.project.final_media.is_some());
        board.approve_keyframes(&ctx(&[])).unwrap();
    }

    #[test]
    fn approving_the_final_cut_finishes_the_project() {
        let mut board = final_review(Format::Video);
        board.approve_final().unwrap();
        assert_eq!(board.project.status, ProjectStatus::Ready);
        assert!(board.approve_final().is_err());
    }

    #[test]
    fn completing_a_task_marks_it_done_with_full_progress_and_meta() {
        let mut board = submitted(Format::Video);
        let first = board.tasks[0].id;
        board.tasks[0].lease(worker(), now() + Duration::seconds(1));
        board
            .complete(first, Some(json!({"model": "m"})), None, &ctx(&[]))
            .unwrap();
        let task = board.task(first).unwrap();
        assert_eq!(task.status, TaskStatus::Done);
        assert_eq!(task.progress, 1.0);
        assert_eq!(task.meta, Some(json!({"model": "m"})));
        assert!(task.finished_at.is_some());
    }
}
