//! The task queue vocabulary of the render pipeline (`docs/worker-protocol.md`):
//! capability requirements, claim priority, deterministic output keys, the
//! lease lifecycle of a [`Task`] and the validation of what workers report.

use std::collections::BTreeMap;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use super::asset::STORAGE_PREFIX;
use super::error::DomainError;
use super::text::truncate_chars;
use super::types::{Capability, Format, KeyframeModel, SceneKind, StageCode, TaskKind, TaskStatus};

/// A lease lasts this long and each task heartbeat extends it by as much.
pub const LEASE_SECS: i64 = 180;
/// A task is tried at most this many times (claims), then it fails.
pub const MAX_ATTEMPTS: i32 = 3;
/// Presigned worker URLs (inputs and outputs) live this long.
pub const TASK_URL_TTL_SECS: u64 = 2 * 60 * 60;
pub const MAX_OUTPUT_BYTES: i64 = 500 * 1024 * 1024;
pub const META_MAX_BYTES: usize = 4096;
pub const TASK_ERROR_MAX_CHARS: usize = 2000;
pub const STAGE_MAX_CHARS: usize = 80;
/// The longest claim long poll, in seconds.
pub const MAX_WAIT_S: u64 = 25;
pub const FPS: u32 = 30;
pub const LEASE_EXPIRED_ERROR: &str = "lease expired";
/// A requeued task (for example after a worker was revoked) that already used
/// every attempt fails with this instead of being handed out a fourth time.
pub const ATTEMPTS_EXHAUSTED_ERROR: &str = "attempts exhausted";
/// The longest claim idempotency key a worker may send.
pub const CLAIM_KEY_MAX_CHARS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Canvas {
    pub width: u32,
    pub height: u32,
}

pub fn canvas(format: Format) -> Canvas {
    match format {
        Format::Video => Canvas {
            width: 1080,
            height: 1920,
        },
        Format::Slides => Canvas {
            width: 1080,
            height: 1350,
        },
    }
}

/// The capabilities a worker needs for a task, in canonical order.
///
/// * The project's keyframe model only changes generated keyframes.
/// * A `generated` keyframe with a resolvable reference image (`reference`)
///   always goes to the remote image API (image edit), which places the
///   reference in the frame as given; a local text-to-image model cannot.
/// * Clips of generated scenes always run on the local video model.
pub fn requirements(
    kind: TaskKind,
    scene_kind: Option<SceneKind>,
    keyframe_model: KeyframeModel,
    reference: bool,
) -> Vec<Capability> {
    use Capability::*;
    match (kind, scene_kind) {
        (TaskKind::Compose, _) => vec![Ffmpeg, Chrome],
        (TaskKind::Keyframe, Some(SceneKind::Generated)) if reference => {
            vec![RemoteImage, Ffmpeg]
        }
        (TaskKind::Keyframe, Some(kind)) if kind.is_generated() => match keyframe_model {
            KeyframeModel::Local => vec![Comfyui, Ffmpeg],
            KeyframeModel::Remote => vec![RemoteImage, Ffmpeg],
        },
        (TaskKind::Keyframe, Some(_)) => vec![Ffmpeg, Chrome],
        (TaskKind::Clip, Some(kind)) if kind.is_generated() => vec![Comfyui, Ffmpeg],
        (TaskKind::Clip, Some(_)) => vec![Ffmpeg],
        (_, None) => vec![Comfyui, Ffmpeg, Chrome],
    }
}

/// Whether a worker advertising `claimed` may take a task that `requires`.
pub fn covers(claimed: &[Capability], requires: &[Capability]) -> bool {
    requires.iter().all(|c| claimed.contains(c))
}

/// Claim order: compose < keyframe < clip (lower first), then oldest.
pub fn priority(kind: TaskKind) -> i16 {
    match kind {
        TaskKind::Compose => 0,
        TaskKind::Keyframe => 1,
        TaskKind::Clip => 2,
    }
}

/// Deterministic per task and attempt, so a retry never overwrites media
/// that was already accepted.
pub fn render_key(project_id: Uuid, task_id: Uuid, attempt: i32, file: &str) -> String {
    format!("{STORAGE_PREFIX}renders/{project_id}/{task_id}/a{attempt}/{file}")
}

/// An object a worker reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectRef {
    pub key: String,
    pub content_type: String,
}

/// An object a worker writes; the key comes from `render_key`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputSpec {
    pub file: String,
    pub content_type: String,
}

pub fn output(file: impl Into<String>, content_type: &str) -> OutputSpec {
    OutputSpec {
        file: file.into(),
        content_type: content_type.to_string(),
    }
}

// ----- Tasks ---------------------------------------------------------------------

/// Task inputs by name (`asset`, `keyframe`, `clip:<scene_id>`, ...).
pub type Sources = BTreeMap<String, ObjectRef>;

#[derive(Debug, Clone, PartialEq)]
pub struct Task {
    pub id: Uuid,
    pub project_id: Uuid,
    pub scene_id: Option<Uuid>,
    pub kind: TaskKind,
    pub status: TaskStatus,
    pub requires: Vec<Capability>,
    pub priority: i16,
    pub attempts: i32,
    pub worker_id: Option<Uuid>,
    pub lease_expires_at: Option<DateTime<Utc>>,
    pub progress: f64,
    pub stage: Option<String>,
    /// The machine code of `stage`; cleared with it.
    pub stage_code: Option<StageCode>,
    pub error: Option<String>,
    /// The TaskInput snapshot taken at enqueue.
    pub input: Value,
    pub sources: Sources,
    pub outputs: BTreeMap<String, OutputSpec>,
    pub meta: Option<Value>,
    pub created_at: DateTime<Utc>,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
    pub updated_at: DateTime<Utc>,
}

impl Task {
    pub fn is_active(&self) -> bool {
        matches!(self.status, TaskStatus::Queued | TaskStatus::Leased)
    }

    /// The worker holds the lease (an expired lease that nobody re-claimed
    /// still counts: the work is not lost yet).
    pub fn is_held_by(&self, worker_id: Uuid) -> bool {
        self.status == TaskStatus::Leased && self.worker_id == Some(worker_id)
    }

    /// Like [`Task::is_held_by`], fenced by the attempt: a worker that sends
    /// the attempt number of its claim only holds that attempt. A stale
    /// process of an earlier attempt that shares the worker token therefore
    /// cannot heartbeat, complete or fail the next attempt. `None` skips the
    /// fence (workers from before the fence existed).
    pub fn is_held_by_attempt(&self, worker_id: Uuid, attempt: Option<i32>) -> bool {
        self.is_held_by(worker_id) && attempt.is_none_or(|attempt| attempt == self.attempts)
    }

    pub fn lease_expired(&self, now: DateTime<Utc>) -> bool {
        self.status == TaskStatus::Leased && self.lease_expires_at.is_some_and(|at| at < now)
    }

    /// All [`MAX_ATTEMPTS`] attempts are used and nobody can still finish the
    /// task: it is queued again (a revoked worker) or its lease ran out.
    pub fn attempts_exhausted(&self, now: DateTime<Utc>) -> bool {
        self.attempts >= MAX_ATTEMPTS
            && (self.status == TaskStatus::Queued || self.lease_expired(now))
    }

    /// The object keys of the current attempt.
    pub fn output_keys(&self) -> BTreeMap<String, ObjectRef> {
        self.outputs
            .iter()
            .map(|(name, spec)| {
                (
                    name.clone(),
                    ObjectRef {
                        key: render_key(self.project_id, self.id, self.attempts, &spec.file),
                        content_type: spec.content_type.clone(),
                    },
                )
            })
            .collect()
    }

    /// Hands the task to `worker_id` (what `claim` does in SQL).
    pub fn lease(&mut self, worker_id: Uuid, now: DateTime<Utc>) {
        self.status = TaskStatus::Leased;
        self.worker_id = Some(worker_id);
        self.attempts += 1;
        self.lease_expires_at = Some(now + Duration::seconds(LEASE_SECS));
        self.started_at.get_or_insert(now);
        self.progress = 0.0;
        self.stage = None;
        self.stage_code = None;
        self.updated_at = now;
    }

    /// Back to the queue with the worker cleared (retryable failure, revoked
    /// worker).
    pub fn requeue(&mut self, now: DateTime<Utc>) {
        self.status = TaskStatus::Queued;
        self.worker_id = None;
        self.lease_expires_at = None;
        self.progress = 0.0;
        self.stage = None;
        self.stage_code = None;
        self.updated_at = now;
    }

    pub(crate) fn finish(&mut self, status: TaskStatus, now: DateTime<Utc>) {
        self.status = status;
        self.lease_expires_at = None;
        self.finished_at = Some(now);
        self.updated_at = now;
    }
}

/// The optional claim idempotency key: trimmed, 1 to [`CLAIM_KEY_MAX_CHARS`]
/// printable ASCII characters. Empty counts as absent.
pub fn validate_claim_key(raw: Option<&str>) -> Result<Option<String>, DomainError> {
    let Some(key) = raw.map(str::trim).filter(|key| !key.is_empty()) else {
        return Ok(None);
    };
    if key.chars().count() > CLAIM_KEY_MAX_CHARS || !key.chars().all(|c| c.is_ascii_graphic()) {
        return Err(DomainError::validation(format!(
            "claim_key must be 1 to {CLAIM_KEY_MAX_CHARS} printable ASCII characters"
        )));
    }
    Ok(Some(key.to_string()))
}

/// `progress` 0 to 1 and `stage` up to 80 characters (trimmed, empty dropped).
pub fn validate_progress(
    progress: f64,
    stage: Option<&str>,
) -> Result<(f64, Option<String>), DomainError> {
    if !progress.is_finite() || !(0.0..=1.0).contains(&progress) {
        return Err(DomainError::validation("progress must be between 0 and 1"));
    }
    let stage = stage.map(str::trim).filter(|stage| !stage.is_empty());
    if let Some(stage) = stage
        && stage.chars().count() > STAGE_MAX_CHARS
    {
        return Err(DomainError::validation(format!(
            "stage must be at most {STAGE_MAX_CHARS} characters"
        )));
    }
    Ok((progress, stage.map(str::to_string)))
}

/// The optional `stage_code` of a task heartbeat. Workers may be newer than
/// the server, so an unknown or malformed code is dropped (no code stored)
/// instead of failing the heartbeat.
pub fn parse_stage_code(raw: Option<&str>) -> Option<StageCode> {
    raw.map(str::trim).and_then(StageCode::parse)
}

/// The stage code a heartbeat leaves on the task: a heartbeat that reports a
/// stage replaces the code with its own (possibly none, so a stale code never
/// outlives its stage); one without a stage keeps the stored code unless it
/// carries a valid code of its own.
pub fn next_stage_code(
    stored: Option<StageCode>,
    stage: Option<&str>,
    code: Option<StageCode>,
) -> Option<StageCode> {
    if stage.is_some() {
        code
    } else {
        code.or(stored)
    }
}

/// A failure message: required, stored truncated to 2000 characters.
pub fn validate_failure(error: &str) -> Result<String, DomainError> {
    let error = error.trim();
    if error.is_empty() {
        return Err(DomainError::validation("error is required"));
    }
    Ok(truncate_chars(error, TASK_ERROR_MAX_CHARS))
}

/// `meta` sent on completion: an object of at most 4 KiB; `duration_s` (a
/// positive number) is required for clips and video composes. Returns it.
pub fn validate_meta(
    kind: TaskKind,
    format: Format,
    meta: Option<&Value>,
) -> Result<Option<f64>, DomainError> {
    if let Some(meta) = meta {
        if !meta.is_object() {
            return Err(DomainError::validation("meta must be an object"));
        }
        if meta.to_string().len() > META_MAX_BYTES {
            return Err(DomainError::validation(format!(
                "meta must be at most {META_MAX_BYTES} bytes"
            )));
        }
    }
    let duration = meta.and_then(|meta| meta.get("duration_s"));
    let needs_duration = match kind {
        TaskKind::Clip => true,
        TaskKind::Compose => format == Format::Video,
        TaskKind::Keyframe => false,
    };
    match duration.map(Value::as_f64) {
        Some(Some(seconds)) if seconds.is_finite() && seconds > 0.0 => Ok(Some(seconds)),
        None if !needs_duration => Ok(None),
        Some(_) if !needs_duration => Err(DomainError::validation(
            "meta.duration_s must be a positive number",
        )),
        _ => Err(DomainError::validation(format!(
            "meta.duration_s (a positive number) is required for a {kind} task"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn now() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-01-15T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc)
    }

    fn task() -> Task {
        Task {
            id: Uuid::from_u128(2),
            project_id: Uuid::from_u128(1),
            scene_id: Some(Uuid::from_u128(3)),
            kind: TaskKind::Keyframe,
            status: TaskStatus::Queued,
            requires: vec![Capability::Comfyui, Capability::Ffmpeg],
            priority: priority(TaskKind::Keyframe),
            attempts: 0,
            worker_id: None,
            lease_expires_at: None,
            progress: 0.0,
            stage: None,
            stage_code: None,
            error: None,
            input: json!({}),
            sources: BTreeMap::new(),
            outputs: BTreeMap::from([(
                "keyframe".to_string(),
                output("keyframe.png", "image/png"),
            )]),
            meta: None,
            created_at: now(),
            started_at: None,
            finished_at: None,
            updated_at: now(),
        }
    }

    #[test]
    fn requirements_follow_the_contract_table() {
        use Capability::*;
        let local = KeyframeModel::Local;
        let req = |kind, scene, model, reference| requirements(kind, scene, model, reference);
        assert_eq!(
            req(TaskKind::Keyframe, Some(SceneKind::Generated), local, false),
            vec![Comfyui, Ffmpeg]
        );
        assert_eq!(
            req(TaskKind::Keyframe, Some(SceneKind::ImageCard), local, false),
            vec![Ffmpeg, Chrome]
        );
        assert_eq!(
            req(TaskKind::Clip, Some(SceneKind::DeviceScreen), local, false),
            vec![Comfyui, Ffmpeg]
        );
        assert_eq!(
            req(TaskKind::Clip, Some(SceneKind::EndCard), local, false),
            vec![Ffmpeg]
        );
        assert_eq!(
            req(TaskKind::Compose, None, local, false),
            vec![Ffmpeg, Chrome]
        );
        assert!(covers(&[Ffmpeg, Chrome, Comfyui], &[Comfyui, Ffmpeg]));
        assert!(!covers(&[Ffmpeg, Chrome], &[Comfyui, Ffmpeg]));
        assert!(covers(&[], &[]));
    }

    #[test]
    fn the_remote_model_only_changes_generated_keyframes() {
        use Capability::*;
        let remote = KeyframeModel::Remote;
        for kind in [SceneKind::Generated, SceneKind::DeviceScreen] {
            assert_eq!(
                requirements(TaskKind::Keyframe, Some(kind), remote, false),
                vec![RemoteImage, Ffmpeg]
            );
            assert_eq!(
                requirements(TaskKind::Clip, Some(kind), remote, false),
                vec![Comfyui, Ffmpeg]
            );
        }
        for kind in [
            SceneKind::ImageCard,
            SceneKind::EndCard,
            SceneKind::TextCard,
        ] {
            assert_eq!(
                requirements(TaskKind::Keyframe, Some(kind), remote, false),
                requirements(TaskKind::Keyframe, Some(kind), KeyframeModel::Local, false)
            );
        }
        // A GPU-only worker (no remote key) cannot take a remote keyframe.
        assert!(!covers(&[Comfyui, Ffmpeg, Chrome], &[RemoteImage, Ffmpeg]));
    }

    #[test]
    fn a_reference_image_forces_the_remote_model_for_generated_keyframes() {
        use Capability::*;
        for model in [KeyframeModel::Local, KeyframeModel::Remote] {
            assert_eq!(
                requirements(TaskKind::Keyframe, Some(SceneKind::Generated), model, true),
                vec![RemoteImage, Ffmpeg]
            );
            // Clips stay local; other kinds ignore the flag.
            assert_eq!(
                requirements(TaskKind::Clip, Some(SceneKind::Generated), model, true),
                vec![Comfyui, Ffmpeg]
            );
            assert_eq!(
                requirements(
                    TaskKind::Keyframe,
                    Some(SceneKind::DeviceScreen),
                    model,
                    true
                ),
                requirements(
                    TaskKind::Keyframe,
                    Some(SceneKind::DeviceScreen),
                    model,
                    false
                )
            );
        }
    }

    #[test]
    fn compose_goes_first_then_keyframes_then_clips() {
        assert!(priority(TaskKind::Compose) < priority(TaskKind::Keyframe));
        assert!(priority(TaskKind::Keyframe) < priority(TaskKind::Clip));
    }

    #[test]
    fn render_keys_are_per_task_and_attempt() {
        assert_eq!(
            render_key(Uuid::from_u128(1), Uuid::from_u128(2), 2, "clip.mp4"),
            format!(
                "{STORAGE_PREFIX}renders/{}/{}/a2/clip.mp4",
                Uuid::from_u128(1),
                Uuid::from_u128(2)
            )
        );
    }

    #[test]
    fn canvases_match_the_formats() {
        assert_eq!(canvas(Format::Video).height, 1920);
        assert_eq!(canvas(Format::Slides).height, 1350);
        assert_eq!(canvas(Format::Slides).width, 1080);
    }

    #[test]
    fn leasing_counts_attempts_and_derives_attempt_keys() {
        let mut task = task();
        let worker = Uuid::from_u128(42);
        task.lease(worker, now());
        assert_eq!(task.attempts, 1);
        assert!(task.is_held_by(worker));
        assert!(!task.is_held_by(Uuid::from_u128(43)));
        assert!(!task.lease_expired(now()));
        assert!(task.lease_expired(now() + Duration::seconds(LEASE_SECS + 1)));
        let first = task.output_keys()["keyframe"].key.clone();
        assert!(first.ends_with(&format!("{}/a1/keyframe.png", task.id)));

        // A retry gets its own key, so it never overwrites the first attempt.
        task.requeue(now());
        assert_eq!(task.status, TaskStatus::Queued);
        task.lease(worker, now());
        let second = task.output_keys()["keyframe"].key.clone();
        assert!(second.ends_with("/a2/keyframe.png"));
        assert_ne!(first, second);
    }

    #[test]
    fn the_attempt_fence_separates_attempts_of_one_worker() {
        let mut task = task();
        let worker = Uuid::from_u128(42);
        task.lease(worker, now());
        assert!(task.is_held_by_attempt(worker, Some(1)));
        assert!(task.is_held_by_attempt(worker, None), "no fence sent");
        task.requeue(now());
        task.lease(worker, now());
        assert!(!task.is_held_by_attempt(worker, Some(1)), "stale attempt");
        assert!(task.is_held_by_attempt(worker, Some(2)));
        assert!(!task.is_held_by_attempt(Uuid::from_u128(43), Some(2)));
    }

    #[test]
    fn a_task_is_exhausted_when_every_attempt_is_used_and_nobody_holds_it() {
        let mut task = task();
        let worker = Uuid::from_u128(42);
        for _ in 0..MAX_ATTEMPTS {
            task.lease(worker, now());
        }
        let later = now() + Duration::seconds(LEASE_SECS + 1);
        assert!(!task.attempts_exhausted(now()), "the last attempt is live");
        assert!(task.attempts_exhausted(later), "its lease ran out");
        task.requeue(now());
        assert!(
            task.attempts_exhausted(now()),
            "queued with no attempt left"
        );
        let mut fresh = self::task();
        fresh.lease(worker, now());
        fresh.requeue(now());
        assert!(!fresh.attempts_exhausted(later));
    }

    #[test]
    fn claim_keys_are_short_printable_and_optional() {
        assert_eq!(validate_claim_key(None).unwrap(), None);
        assert_eq!(validate_claim_key(Some("  ")).unwrap(), None);
        assert_eq!(
            validate_claim_key(Some(" abc-123 ")).unwrap().as_deref(),
            Some("abc-123")
        );
        assert!(validate_claim_key(Some(&"x".repeat(65))).is_err());
        assert!(validate_claim_key(Some("a b")).is_err());
    }

    #[test]
    fn leasing_and_requeueing_clear_the_stage() {
        let mut task = task();
        task.stage = Some("wan".into());
        task.stage_code = Some(StageCode::Clip);
        task.lease(Uuid::from_u128(42), now());
        assert_eq!((task.stage.clone(), task.stage_code), (None, None));
        task.stage = Some("wan".into());
        task.stage_code = Some(StageCode::Clip);
        task.requeue(now());
        assert_eq!((task.stage.clone(), task.stage_code), (None, None));
    }

    #[test]
    fn meta_is_bounded_and_carries_the_duration_where_needed() {
        let clip = json!({ "duration_s": 3.52, "model": "m" });
        assert_eq!(
            validate_meta(TaskKind::Clip, Format::Video, Some(&clip)).unwrap(),
            Some(3.52)
        );
        assert!(validate_meta(TaskKind::Clip, Format::Video, None).is_err());
        assert!(validate_meta(TaskKind::Compose, Format::Video, Some(&json!({}))).is_err());
        assert_eq!(
            validate_meta(TaskKind::Compose, Format::Slides, None).unwrap(),
            None
        );
        assert_eq!(
            validate_meta(TaskKind::Keyframe, Format::Video, Some(&json!({"w": 1}))).unwrap(),
            None
        );
        assert!(validate_meta(TaskKind::Keyframe, Format::Video, Some(&json!([1]))).is_err());
        let big = json!({ "log": "x".repeat(META_MAX_BYTES) });
        assert!(validate_meta(TaskKind::Keyframe, Format::Video, Some(&big)).is_err());
        let negative = json!({ "duration_s": -1 });
        assert!(validate_meta(TaskKind::Clip, Format::Video, Some(&negative)).is_err());
    }

    #[test]
    fn progress_stage_and_errors_are_bounded() {
        assert_eq!(
            validate_progress(0.5, Some(" wan 1/4 ")).unwrap(),
            (0.5, Some("wan 1/4".into()))
        );
        assert!(validate_progress(1.2, None).is_err());
        assert!(validate_progress(f64::NAN, None).is_err());
        assert!(validate_progress(0.1, Some(&"s".repeat(81))).is_err());
        assert!(validate_failure("  ").is_err());
        assert_eq!(
            validate_failure(&"e".repeat(3000)).unwrap().chars().count(),
            TASK_ERROR_MAX_CHARS
        );
    }

    #[test]
    fn stage_codes_are_parsed_leniently() {
        assert_eq!(parse_stage_code(Some("clip")), Some(StageCode::Clip));
        assert_eq!(
            parse_stage_code(Some(" screen_replace ")),
            Some(StageCode::ScreenReplace)
        );
        for unknown in ["", "CLIP", "teleport", "clip; drop table", &"x".repeat(500)] {
            assert_eq!(parse_stage_code(Some(unknown)), None, "{unknown}");
        }
        assert_eq!(parse_stage_code(None), None);
    }

    #[test]
    fn a_new_stage_replaces_the_stage_code() {
        use StageCode::*;
        assert_eq!(
            next_stage_code(Some(Keyframe), Some("wan"), Some(Clip)),
            Some(Clip)
        );
        // A new stage without a (known) code clears the old one.
        assert_eq!(next_stage_code(Some(Keyframe), Some("wan"), None), None);
        // No stage: keep the stored code, or take a valid new one.
        assert_eq!(next_stage_code(Some(Keyframe), None, None), Some(Keyframe));
        assert_eq!(
            next_stage_code(Some(Keyframe), None, Some(Upload)),
            Some(Upload)
        );
        assert_eq!(next_stage_code(None, None, None), None);
    }
}
