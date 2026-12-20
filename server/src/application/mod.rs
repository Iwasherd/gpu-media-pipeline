//! Use cases. They orchestrate the domain through ports and never touch
//! Postgres, S3, the network or the environment directly.

pub mod assets;
pub mod error;
pub mod ports;
pub mod projects;
pub mod render;
pub mod workers;

#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Duration;

use uuid::Uuid;

use crate::domain::project::{Project, ProjectEvent};
use error::{AppError, AppResult};
use ports::{
    AssetRepository, Clock, Entropy, IdGen, ObjectStore, ProjectRepository, RenderRepository,
    WorkerRepository,
};
use render::{FinalMediaView, RenderView};

/// Tunables the composition root reads from the environment.
#[derive(Debug, Clone)]
pub struct Settings {
    pub upload_url_ttl: Duration,
    pub preview_url_ttl: Duration,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            upload_url_ttl: Duration::from_secs(15 * 60),
            preview_url_ttl: Duration::from_secs(60 * 60),
        }
    }
}

/// Every port the use cases need, wired once by the composition root.
#[derive(Clone)]
pub struct Pipeline {
    pub projects: Arc<dyn ProjectRepository>,
    pub assets: Arc<dyn AssetRepository>,
    pub render: Arc<dyn RenderRepository>,
    pub workers: Arc<dyn WorkerRepository>,
    pub storage: Arc<dyn ObjectStore>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub entropy: Arc<dyn Entropy>,
    pub settings: Settings,
}

/// A project with its own history, as the API returns it.
#[derive(Debug, Clone)]
pub struct ProjectDetails {
    pub project: Project,
    pub events: Vec<ProjectEvent>,
    pub render: Option<RenderView>,
    pub final_media: Option<FinalMediaView>,
}

impl Pipeline {
    pub(crate) async fn load_project(&self, id: Uuid) -> AppResult<Project> {
        self.projects
            .get(id)
            .await?
            .ok_or(AppError::NotFound("project"))
    }

    pub(crate) async fn details(&self, project: Project) -> AppResult<ProjectDetails> {
        let events = self.projects.history(project.id).await?;
        let render = self.render_view(&project).await?;
        let final_media = self.final_media_view(&project).await;
        Ok(ProjectDetails {
            project,
            events,
            render,
            final_media,
        })
    }

    pub(crate) fn event(
        &self,
        project_id: Uuid,
        kind: &str,
        actor: Option<&str>,
        summary: impl Into<String>,
    ) -> ProjectEvent {
        ProjectEvent::new(
            self.ids.new_id(),
            project_id,
            kind,
            actor,
            summary,
            self.clock.now(),
        )
    }
}
