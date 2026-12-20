//! Uploaded media referenced by scenes (device screens, image cards,
//! reference images) and by the edit (music).

use chrono::{DateTime, Utc};
use uuid::Uuid;

use super::error::DomainError;
use super::text::truncate_chars;
use super::types::{AssetKind, AssetStatus};

/// Every object key of this service starts with this prefix.
pub const STORAGE_PREFIX: &str = "pipeline/";
/// Size cap for images and screen recordings.
pub const ASSET_MAX_BYTES: i64 = 200 * 1024 * 1024;
/// Size cap for `audio` tracks.
pub const AUDIO_MAX_BYTES: i64 = 50 * 1024 * 1024;
pub const IMAGE_CONTENT_TYPES: [&str; 3] = ["image/png", "image/jpeg", "image/webp"];
pub const VIDEO_CONTENT_TYPES: [&str; 1] = ["video/mp4"];
/// Exactly these; the client normalises aliases such as `audio/x-wav`.
pub const AUDIO_CONTENT_TYPES: [&str; 3] = ["audio/mpeg", "audio/wav", "audio/mp4"];
/// Bounds of a track's `duration_s`, in seconds.
pub const AUDIO_MIN_DURATION_S: f64 = 1.0;
pub const AUDIO_MAX_DURATION_S: f64 = 900.0;

#[derive(Debug, Clone, PartialEq)]
pub struct Asset {
    pub id: Uuid,
    pub kind: AssetKind,
    pub filename: String,
    pub content_type: String,
    pub size_bytes: i64,
    pub object_key: String,
    pub status: AssetStatus,
    /// Track length in seconds; set for `audio` once the upload completes.
    pub duration_s: Option<f64>,
    pub created_by: String,
    pub created_at: DateTime<Utc>,
}

impl Asset {
    /// Whether a scene can show this asset: a ready image or screen
    /// recording. Music tracks never back a scene.
    pub fn is_scene_source(&self) -> bool {
        self.status == AssetStatus::Ready && self.kind != AssetKind::Audio
    }

    /// Whether a `generated` scene can use this asset as its reference
    /// image: a ready still image.
    pub fn is_reference_image(&self) -> bool {
        self.status == AssetStatus::Ready && self.kind == AssetKind::Image
    }

    pub fn is_ready_audio(&self) -> bool {
        self.status == AssetStatus::Ready && self.kind == AssetKind::Audio
    }
}

/// Keeps letters, digits, dot, dash and underscore; everything else becomes a
/// dash. The result is safe as the last segment of an object key.
pub fn sanitize_filename(filename: &str) -> Result<String, DomainError> {
    let name = filename.rsplit(['/', '\\']).next().unwrap_or("").trim();
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches(['.', '-']).to_string();
    if cleaned.is_empty() {
        return Err(DomainError::validation("filename is required"));
    }
    Ok(truncate_chars(&cleaned, 120))
}

pub fn object_key(asset_id: Uuid, safe_filename: &str) -> String {
    format!("{STORAGE_PREFIX}assets/{asset_id}/{safe_filename}")
}

/// The content types an asset of `kind` may be uploaded as.
pub fn content_types_for(kind: AssetKind) -> &'static [&'static str] {
    match kind {
        AssetKind::Image => &IMAGE_CONTENT_TYPES,
        AssetKind::ScreenRecording => &VIDEO_CONTENT_TYPES,
        AssetKind::Audio => &AUDIO_CONTENT_TYPES,
    }
}

/// The upload size cap for `kind`, in bytes.
pub fn max_bytes_for(kind: AssetKind) -> i64 {
    match kind {
        AssetKind::Audio => AUDIO_MAX_BYTES,
        AssetKind::Image | AssetKind::ScreenRecording => ASSET_MAX_BYTES,
    }
}

pub fn validate_upload(
    kind: AssetKind,
    content_type: &str,
    size_bytes: i64,
) -> Result<(), DomainError> {
    let allowed = content_types_for(kind);
    if !allowed.contains(&content_type) {
        return Err(DomainError::validation(format!(
            "content_type for kind {kind} must be one of {}",
            allowed.join(", ")
        )));
    }
    let max_bytes = max_bytes_for(kind);
    if size_bytes <= 0 || size_bytes > max_bytes {
        return Err(DomainError::validation(format!(
            "size_bytes for kind {kind} must be between 1 and {max_bytes}"
        )));
    }
    Ok(())
}

/// `duration_s` sent on completion: required for `audio` (a finite number of
/// seconds within the bounds), rejected for every other kind.
pub fn validate_duration(
    kind: AssetKind,
    duration_s: Option<f64>,
) -> Result<Option<f64>, DomainError> {
    match (kind, duration_s) {
        (AssetKind::Audio, None) => Err(DomainError::validation(
            "duration_s is required for audio assets",
        )),
        (AssetKind::Audio, Some(seconds)) => {
            if seconds.is_finite()
                && (AUDIO_MIN_DURATION_S..=AUDIO_MAX_DURATION_S).contains(&seconds)
            {
                Ok(Some(seconds))
            } else {
                Err(DomainError::validation(format!(
                    "duration_s must be between {AUDIO_MIN_DURATION_S} and {AUDIO_MAX_DURATION_S} seconds"
                )))
            }
        }
        (_, None) => Ok(None),
        (_, Some(_)) => Err(DomainError::validation(format!(
            "duration_s is only accepted for audio assets, not {kind}"
        ))),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn asset(kind: AssetKind, status: AssetStatus) -> Asset {
        Asset {
            id: Uuid::new_v4(),
            kind,
            filename: "a".into(),
            content_type: "image/png".into(),
            size_bytes: 1,
            object_key: "k".into(),
            status,
            duration_s: (kind == AssetKind::Audio).then_some(60.0),
            created_by: "admin".into(),
            created_at: Utc::now(),
        }
    }

    #[test]
    fn filenames_become_safe_key_segments() {
        assert_eq!(sanitize_filename("../../etc/passwd").unwrap(), "passwd");
        assert_eq!(sanitize_filename("my file.PNG").unwrap(), "my-file.PNG");
        assert!(sanitize_filename("///").is_err());
    }

    #[test]
    fn uploads_must_match_kind_type_and_size() {
        assert!(validate_upload(AssetKind::Image, "image/png", 10).is_ok());
        assert!(validate_upload(AssetKind::ScreenRecording, "video/mp4", 10).is_ok());
        assert!(validate_upload(AssetKind::Image, "video/mp4", 10).is_err());
        assert!(validate_upload(AssetKind::Image, "image/gif", 10).is_err());
        assert!(validate_upload(AssetKind::Image, "image/png", ASSET_MAX_BYTES + 1).is_err());
        assert!(validate_upload(AssetKind::Audio, "audio/mpeg", AUDIO_MAX_BYTES).is_ok());
        assert!(validate_upload(AssetKind::Audio, "audio/mpeg", AUDIO_MAX_BYTES + 1).is_err());
        assert!(validate_upload(AssetKind::Audio, "audio/x-wav", 10).is_err());
        assert!(validate_upload(AssetKind::Audio, "audio/mpeg", 0).is_err());
    }

    #[test]
    fn audio_needs_a_bounded_finite_duration() {
        assert_eq!(
            validate_duration(AssetKind::Audio, Some(184.5)),
            Ok(Some(184.5))
        );
        for bad in [0.0, 0.99, 900.01, -5.0, f64::NAN, f64::INFINITY] {
            assert!(
                validate_duration(AssetKind::Audio, Some(bad)).is_err(),
                "{bad}"
            );
        }
        assert!(validate_duration(AssetKind::Audio, None).is_err());
        for kind in [AssetKind::ScreenRecording, AssetKind::Image] {
            assert_eq!(validate_duration(kind, None), Ok(None));
            assert!(validate_duration(kind, Some(12.0)).is_err());
        }
    }

    #[test]
    fn only_ready_visual_assets_back_scenes() {
        assert!(asset(AssetKind::Image, AssetStatus::Ready).is_scene_source());
        assert!(asset(AssetKind::ScreenRecording, AssetStatus::Ready).is_scene_source());
        assert!(!asset(AssetKind::Image, AssetStatus::Pending).is_scene_source());
        assert!(!asset(AssetKind::Audio, AssetStatus::Ready).is_scene_source());
        assert!(asset(AssetKind::Image, AssetStatus::Ready).is_reference_image());
        assert!(!asset(AssetKind::ScreenRecording, AssetStatus::Ready).is_reference_image());
        assert!(asset(AssetKind::Audio, AssetStatus::Ready).is_ready_audio());
    }
}
