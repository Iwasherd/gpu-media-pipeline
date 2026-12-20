//! Creating, editing and reading projects (the draft phase). Everything after
//! `submit` goes through the render board (`render.rs`).

use uuid::Uuid;

use super::error::{AppError, AppResult};
use super::render::RenderActor;
use super::{Pipeline, ProjectDetails};
use crate::domain::project::{Project, SceneInput, validate_scenes, validate_title};
use crate::domain::state::{ProjectAction, transition};
use crate::domain::types::{Format, KeyframeModel};

pub struct CreateProject {
    pub title: String,
    pub format: Format,
    pub keyframe_model: KeyframeModel,
    pub scenes: Vec<SceneInput>,
}

pub struct SaveScenes {
    pub version: i32,
    pub title: Option<String>,
    pub scenes: Vec<SceneInput>,
}

pub const LIST_LIMIT: i64 = 100;

impl Pipeline {
    pub async fn create_project(
        &self,
        actor: &str,
        input: CreateProject,
    ) -> AppResult<ProjectDetails> {
        let scenes = input
            .scenes
            .into_iter()
            .map(|scene| scene.into_scene(|| self.ids.new_id()))
            .collect();
        let project = Project::new(
            self.ids.new_id(),
            &input.title,
            input.format,
            input.keyframe_model,
            scenes,
            actor,
            self.clock.now(),
        )?;
        let event = self.event(
            project.id,
            "created",
            Some(actor),
            format!("Project created with {} scenes", project.scenes.len()),
        );
        self.projects.insert(&project, &event).await?;
        self.details(project).await
    }

    pub async fn get_project(&self, id: Uuid) -> AppResult<ProjectDetails> {
        let project = self.load_project(id).await?;
        self.details(project).await
    }

    pub async fn list_projects(&self) -> AppResult<Vec<Project>> {
        Ok(self.projects.list(LIST_LIMIT).await?)
    }

    /// Replaces a draft's title and scenes (optimistic `version`).
    pub async fn save_scenes(
        &self,
        actor: &str,
        id: Uuid,
        input: SaveScenes,
    ) -> AppResult<ProjectDetails> {
        let current = self.load_project(id).await?;
        if current.version != input.version {
            return Err(AppError::VersionConflict);
        }
        transition(current.status, ProjectAction::EditScenes)?;
        let title = match input.title {
            Some(title) => validate_title(&title)?,
            None => current.title.clone(),
        };
        let scenes = validate_scenes(
            input
                .scenes
                .into_iter()
                .map(|scene| scene.into_scene(|| self.ids.new_id()))
                .collect(),
        )?;
        let event = self.event(
            id,
            "scenes_saved",
            Some(actor),
            format!("Scenes saved: {} scenes", scenes.len()),
        );
        let project = self
            .projects
            .save_draft(
                id,
                input.version,
                &title,
                &scenes,
                actor,
                &event,
                self.clock.now(),
            )
            .await?;
        self.details(project).await
    }

    /// Gate 1: the draft is final; keyframes are queued for every scene.
    pub async fn submit_project(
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
                board.submit(ctx)?;
                Ok(())
            }),
        )
        .await
    }

    pub async fn cancel_project(&self, actor: &str, id: Uuid) -> AppResult<ProjectDetails> {
        let project = self
            .on_board(
                id,
                None,
                None,
                RenderActor::Admin(actor),
                Box::new(|board, ctx| {
                    board.cancel(ctx.now)?;
                    Ok(())
                }),
            )
            .await?;
        self.details(project).await
    }
}
