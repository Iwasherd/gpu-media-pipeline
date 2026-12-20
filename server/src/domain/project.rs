//! A project: an ordered list of scenes of one format, plus what the render
//! pipeline produced for it.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::edit::Edit;
use super::error::DomainError;
use super::text::char_count;
use super::types::{Device, Format, KeyframeModel, OverlayTemplate, ProjectStatus, SceneKind};

pub const TITLE_MAX_CHARS: usize = 120;
pub const MAX_SCENES: usize = 12;
pub const MIN_SCENE_S: f64 = 1.0;
pub const MAX_SCENE_S: f64 = 10.0;
pub const TEXT_MAX_CHARS: usize = 2000;
pub const OVERLAY_TITLE_MAX_CHARS: usize = 120;
pub const OVERLAY_LINE_MAX_CHARS: usize = 120;
pub const OVERLAY_MAX_LINES: usize = 4;

/// Text drawn over (or, for cards, instead of) the media.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Overlay {
    pub template: OverlayTemplate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default)]
    pub lines: Vec<String>,
}

impl Overlay {
    pub fn is_empty(&self) -> bool {
        self.template == OverlayTemplate::None
            || (self.title.as_deref().is_none_or(str::is_empty) && self.lines.is_empty())
    }
}

/// One scene. This struct is also the `scene` object of every task input,
/// so its JSON is part of the worker contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub id: Uuid,
    pub kind: SceneKind,
    pub duration_s: f64,
    /// Image prompt; used by `generated` and `device_screen`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Motion prompt for the clip; used by `generated` and `device_screen`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<Device>,
    /// `device_screen` and `image_card`: the media to show (required).
    /// `generated`: an optional reference image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_id: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay: Option<Overlay>,
}

impl SceneKind {
    /// Rendered by a generative model (keyframe and clip).
    pub fn is_generated(self) -> bool {
        matches!(self, SceneKind::Generated | SceneKind::DeviceScreen)
    }

    /// Kinds whose text lives inside the keyframe (a template), so the
    /// compose step must not burn the overlay again.
    pub fn is_text_card(self) -> bool {
        matches!(self, SceneKind::EndCard | SceneKind::TextCard)
    }

    pub fn uses_prompt(self) -> bool {
        self.is_generated()
    }

    pub fn requires_asset(self) -> bool {
        matches!(self, SceneKind::DeviceScreen | SceneKind::ImageCard)
    }

    pub fn allows_asset(self) -> bool {
        self.requires_asset() || self == SceneKind::Generated
    }
}

/// A scene as a client sends it: the id is optional (a new scene gets one
/// from the server; an existing id is kept so render state stays attached).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SceneInput {
    #[serde(default)]
    pub id: Option<Uuid>,
    pub kind: SceneKind,
    pub duration_s: f64,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub motion: Option<String>,
    #[serde(default)]
    pub device: Option<Device>,
    #[serde(default)]
    pub asset_id: Option<Uuid>,
    #[serde(default)]
    pub overlay: Option<Overlay>,
}

impl SceneInput {
    pub fn into_scene(self, new_id: impl FnOnce() -> Uuid) -> Scene {
        Scene {
            id: self.id.unwrap_or_else(new_id),
            kind: self.kind,
            duration_s: self.duration_s,
            prompt: self.prompt,
            motion: self.motion,
            device: self.device,
            asset_id: self.asset_id,
            overlay: self.overlay,
        }
    }
}

fn text_field(
    scene: usize,
    field: &str,
    value: Option<String>,
    max: usize,
) -> Result<Option<String>, DomainError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let value = value.trim().to_string();
    if value.is_empty() {
        return Ok(None);
    }
    if char_count(&value) > max {
        return Err(DomainError::validation(format!(
            "scenes[{scene}].{field} must be at most {max} characters"
        )));
    }
    Ok(Some(value))
}

impl Scene {
    /// Trims texts and applies the per-kind field rules.
    pub fn validated(mut self, index: usize) -> Result<Scene, DomainError> {
        let at = |what: &str| format!("scenes[{index}].{what}");
        if !self.duration_s.is_finite() || !(MIN_SCENE_S..=MAX_SCENE_S).contains(&self.duration_s) {
            return Err(DomainError::validation(format!(
                "{} must be between {MIN_SCENE_S} and {MAX_SCENE_S} seconds",
                at("duration_s")
            )));
        }
        self.duration_s = (self.duration_s * 100.0).round() / 100.0;
        self.prompt = text_field(index, "prompt", self.prompt.take(), TEXT_MAX_CHARS)?;
        self.motion = text_field(index, "motion", self.motion.take(), TEXT_MAX_CHARS)?;
        let kind = self.kind;
        if kind.uses_prompt() {
            if self.prompt.is_none() {
                return Err(DomainError::validation(format!(
                    "{} is required for {kind} scenes",
                    at("prompt")
                )));
            }
        } else if self.prompt.is_some() || self.motion.is_some() {
            return Err(DomainError::validation(format!(
                "prompt and motion are not used by {kind} scenes"
            )));
        }
        match (kind, self.device) {
            (SceneKind::DeviceScreen, None) => self.device = Some(Device::Phone),
            (SceneKind::DeviceScreen, Some(_)) | (_, None) => {}
            (_, Some(_)) => {
                return Err(DomainError::validation(format!(
                    "{} is only used by device_screen scenes",
                    at("device")
                )));
            }
        }
        match self.asset_id {
            None if kind.requires_asset() => {
                return Err(DomainError::validation(format!(
                    "{} is required for {kind} scenes",
                    at("asset_id")
                )));
            }
            Some(_) if !kind.allows_asset() => {
                return Err(DomainError::validation(format!(
                    "{} is not used by {kind} scenes",
                    at("asset_id")
                )));
            }
            _ => {}
        }
        if let Some(overlay) = self.overlay.take() {
            let title = text_field(
                index,
                "overlay.title",
                overlay.title,
                OVERLAY_TITLE_MAX_CHARS,
            )?;
            if overlay.lines.len() > OVERLAY_MAX_LINES {
                return Err(DomainError::validation(format!(
                    "{} must have at most {OVERLAY_MAX_LINES} lines",
                    at("overlay.lines")
                )));
            }
            let mut lines = Vec::new();
            for line in overlay.lines {
                if let Some(line) =
                    text_field(index, "overlay.lines", Some(line), OVERLAY_LINE_MAX_CHARS)?
                {
                    lines.push(line);
                }
            }
            self.overlay = Some(Overlay {
                template: overlay.template,
                title,
                lines,
            });
        }
        if kind.is_text_card() && self.overlay.as_ref().is_none_or(Overlay::is_empty) {
            return Err(DomainError::validation(format!(
                "{} needs a title or lines for {kind} scenes",
                at("overlay")
            )));
        }
        Ok(self)
    }
}

/// Validates a scene list: 1..=12 scenes, unique ids, every scene valid.
pub fn validate_scenes(scenes: Vec<Scene>) -> Result<Vec<Scene>, DomainError> {
    if scenes.is_empty() || scenes.len() > MAX_SCENES {
        return Err(DomainError::validation(format!(
            "scenes must have 1-{MAX_SCENES} items"
        )));
    }
    let mut seen: Vec<Uuid> = Vec::new();
    let mut out = Vec::with_capacity(scenes.len());
    for (index, scene) in scenes.into_iter().enumerate() {
        if seen.contains(&scene.id) {
            return Err(DomainError::validation(format!(
                "scenes[{index}].id is duplicated"
            )));
        }
        seen.push(scene.id);
        out.push(scene.validated(index)?);
    }
    Ok(out)
}

pub fn validate_title(title: &str) -> Result<String, DomainError> {
    let title = title.trim();
    if title.is_empty() || char_count(title) > TITLE_MAX_CHARS {
        return Err(DomainError::validation(format!(
            "title must be 1-{TITLE_MAX_CHARS} characters"
        )));
    }
    if title.chars().any(char::is_control) {
        return Err(DomainError::validation(
            "title must not contain control characters",
        ));
    }
    Ok(title.to_string())
}

/// Object keys of the output of the latest finished compose.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlideKey {
    pub scene_id: Uuid,
    pub key: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalMedia {
    pub task_id: Uuid,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_silent_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poster_key: Option<String>,
    #[serde(default)]
    pub slides: Vec<SlideKey>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f64>,
    pub rendered_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Project {
    pub id: Uuid,
    pub title: String,
    pub format: Format,
    pub keyframe_model: KeyframeModel,
    pub scenes: Vec<Scene>,
    pub status: ProjectStatus,
    /// Optimistic concurrency token; every admin change bumps it.
    pub version: i32,
    /// The cut of a `video` project (set at the final review).
    pub edit: Option<Edit>,
    pub final_media: Option<FinalMedia>,
    pub created_by: String,
    pub updated_by: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Project {
    pub fn new(
        id: Uuid,
        title: &str,
        format: Format,
        keyframe_model: KeyframeModel,
        scenes: Vec<Scene>,
        actor: &str,
        now: DateTime<Utc>,
    ) -> Result<Project, DomainError> {
        Ok(Project {
            id,
            title: validate_title(title)?,
            format,
            keyframe_model,
            scenes: validate_scenes(scenes)?,
            status: ProjectStatus::Draft,
            version: 1,
            edit: None,
            final_media: None,
            created_by: actor.to_string(),
            updated_by: actor.to_string(),
            created_at: now,
            updated_at: now,
        })
    }

    pub fn scene(&self, id: Uuid) -> Option<(usize, &Scene)> {
        self.scenes.iter().enumerate().find(|(_, s)| s.id == id)
    }
}

/// One entry of a project's append-only history.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectEvent {
    pub id: Uuid,
    pub project_id: Uuid,
    pub kind: String,
    pub actor_id: Option<String>,
    pub summary: String,
    pub created_at: DateTime<Utc>,
}

impl ProjectEvent {
    pub fn new(
        id: Uuid,
        project_id: Uuid,
        kind: &str,
        actor: Option<&str>,
        summary: impl Into<String>,
        now: DateTime<Utc>,
    ) -> ProjectEvent {
        ProjectEvent {
            id,
            project_id,
            kind: kind.to_string(),
            actor_id: actor.map(str::to_string),
            summary: super::text::truncate_chars(&summary.into(), 300),
            created_at: now,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn now() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-01-15T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc)
    }

    pub fn scene(kind: SceneKind) -> Scene {
        Scene {
            id: Uuid::new_v4(),
            kind,
            duration_s: 3.0,
            prompt: kind
                .uses_prompt()
                .then(|| "a lighthouse at dusk".to_string()),
            motion: None,
            device: None,
            asset_id: kind.requires_asset().then(Uuid::new_v4),
            overlay: kind.is_text_card().then(|| Overlay {
                template: OverlayTemplate::Caption,
                title: Some("Headline".into()),
                lines: vec!["one".into()],
            }),
        }
    }

    pub fn project(format: Format, kinds: &[SceneKind]) -> Project {
        let scenes = kinds.iter().map(|k| scene(*k)).collect();
        Project::new(
            Uuid::new_v4(),
            "Demo",
            format,
            KeyframeModel::Local,
            scenes,
            "admin",
            now(),
        )
        .unwrap()
    }

    #[test]
    fn kind_rules_are_enforced() {
        let mut s = scene(SceneKind::Generated);
        s.prompt = None;
        assert!(s.validated(0).is_err());

        let mut s = scene(SceneKind::TextCard);
        s.prompt = Some("x".into());
        assert!(s.validated(0).is_err());

        let mut s = scene(SceneKind::DeviceScreen);
        s.asset_id = None;
        assert!(s.validated(0).is_err());

        let s = scene(SceneKind::DeviceScreen).validated(0).unwrap();
        assert_eq!(s.device, Some(Device::Phone));

        let mut s = scene(SceneKind::Generated);
        s.device = Some(Device::Laptop);
        assert!(s.validated(0).is_err());

        // A generated scene may carry a reference image, a text card may not.
        let mut s = scene(SceneKind::Generated);
        s.asset_id = Some(Uuid::new_v4());
        assert!(s.validated(0).is_ok());
        let mut s = scene(SceneKind::TextCard);
        s.asset_id = Some(Uuid::new_v4());
        assert!(s.validated(0).is_err());

        let mut s = scene(SceneKind::EndCard);
        s.overlay = None;
        assert!(s.validated(0).is_err());
    }

    #[test]
    fn durations_and_texts_are_bounded() {
        for bad in [0.5, 10.5, f64::NAN, -1.0] {
            let mut s = scene(SceneKind::Generated);
            s.duration_s = bad;
            assert!(s.validated(0).is_err(), "{bad}");
        }
        let mut s = scene(SceneKind::Generated);
        s.prompt = Some("x".repeat(TEXT_MAX_CHARS + 1));
        assert!(s.validated(0).is_err());
        let mut s = scene(SceneKind::Generated);
        s.prompt = Some("  padded  ".into());
        s.duration_s = 2.456;
        let s = s.validated(0).unwrap();
        assert_eq!(s.prompt.as_deref(), Some("padded"));
        assert_eq!(s.duration_s, 2.46);
        let mut s = scene(SceneKind::TextCard);
        s.overlay.as_mut().unwrap().lines = vec!["l".into(); OVERLAY_MAX_LINES + 1];
        assert!(s.validated(0).is_err());
    }

    #[test]
    fn scene_lists_need_unique_ids_and_a_bounded_count() {
        assert!(validate_scenes(vec![]).is_err());
        let s = scene(SceneKind::Generated);
        assert!(validate_scenes(vec![s.clone(), s]).is_err());
        let many = (0..=MAX_SCENES)
            .map(|_| scene(SceneKind::Generated))
            .collect();
        assert!(validate_scenes(many).is_err());
    }

    #[test]
    fn titles_are_trimmed_and_bounded() {
        assert_eq!(validate_title("  Demo ").unwrap(), "Demo");
        assert!(validate_title(" ").is_err());
        assert!(validate_title(&"t".repeat(TITLE_MAX_CHARS + 1)).is_err());
        assert!(validate_title("a\nb").is_err());
    }

    #[test]
    fn scene_json_omits_unused_fields() {
        let json = serde_json::to_value(scene(SceneKind::TextCard)).unwrap();
        assert!(json.get("prompt").is_none() && json.get("device").is_none());
        assert_eq!(json["kind"], "text_card");
    }
}
