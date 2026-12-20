//! The video editor (`docs/admin-api.md`, "Edit"): the cut order, per-clip
//! trims and the music track, validated against the rendered clips.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::asset::Asset;
use super::error::DomainError;
use super::types::{AssetKind, AssetStatus, MediaStatus};

/// The shortest trimmed clip, in seconds.
pub const MIN_CLIP_S: f64 = 0.5;
pub const GAIN_MIN_DB: f64 = -30.0;
pub const GAIN_MAX_DB: f64 = 6.0;
pub const FADE_MAX_S: f64 = 10.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditClip {
    pub scene_id: Uuid,
    pub in_s: f64,
    pub out_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditMusic {
    pub asset_id: Uuid,
    pub start_at_s: f64,
    pub gain_db: f64,
    pub fade_in_s: f64,
    pub fade_out_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Edit {
    /// The cut order; scenes may be reordered or dropped.
    pub clips: Vec<EditClip>,
    pub music: Option<EditMusic>,
}

/// One scene's rendered clip as the editor sees it, in scene order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipInfo {
    pub scene_id: Uuid,
    pub status: MediaStatus,
    pub duration_s: Option<f64>,
}

/// Seconds rounded to 0.01.
pub fn round_s(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn finite(path: &str, value: f64) -> Result<f64, DomainError> {
    if value.is_finite() {
        Ok(round_s(value))
    } else {
        Err(DomainError::validation(format!(
            "{path} must be a finite number"
        )))
    }
}

fn within(path: &str, value: f64, min: f64, max: f64) -> Result<f64, DomainError> {
    let value = finite(path, value)?;
    if value < min || value > max {
        return Err(DomainError::validation(format!(
            "{path} must be between {min} and {max}"
        )));
    }
    Ok(value)
}

/// Validates an edit against the project's clips (scene order) and the
/// music asset it names (`None` when the id matches no live asset). Returns
/// the edit with every number rounded to 0.01 s. A clip that is not `ready`
/// is a state error (409), everything else a validation error (422).
pub fn validate_edit(
    edit: Edit,
    clips: &[ClipInfo],
    music_asset: Option<&Asset>,
) -> Result<Edit, DomainError> {
    if edit.clips.is_empty() || edit.clips.len() > clips.len() {
        return Err(DomainError::validation(format!(
            "edit.clips must have 1-{} items",
            clips.len()
        )));
    }
    let mut seen: Vec<Uuid> = Vec::new();
    for (index, clip) in edit.clips.iter().enumerate() {
        if !clips.iter().any(|info| info.scene_id == clip.scene_id) {
            return Err(DomainError::validation(format!(
                "edit.clips[{index}].scene_id is not a scene of this project"
            )));
        }
        if seen.contains(&clip.scene_id) {
            return Err(DomainError::validation(format!(
                "edit.clips[{index}].scene_id appears more than once"
            )));
        }
        seen.push(clip.scene_id);
    }

    let mut out = Vec::with_capacity(edit.clips.len());
    for (index, clip) in edit.clips.into_iter().enumerate() {
        let path = format!("edit.clips[{index}]");
        let info = clips
            .iter()
            .find(|info| info.scene_id == clip.scene_id)
            .copied()
            .ok_or_else(|| DomainError::validation(format!("{path}.scene_id is unknown")))?;
        let duration = match (info.status, info.duration_s) {
            (MediaStatus::Ready, Some(duration)) => round_s(duration),
            _ => {
                return Err(DomainError::InvalidState(format!(
                    "{path}: the clip of scene {} is not ready",
                    clip.scene_id
                )));
            }
        };
        let in_s = finite(&format!("{path}.in_s"), clip.in_s)?;
        let out_s = finite(&format!("{path}.out_s"), clip.out_s)?;
        if in_s < 0.0 || in_s >= out_s || out_s > duration {
            return Err(DomainError::validation(format!(
                "{path} must satisfy 0 <= in_s < out_s <= {duration} (the clip duration)"
            )));
        }
        if round_s(out_s - in_s) < MIN_CLIP_S {
            return Err(DomainError::validation(format!(
                "{path} must keep at least {MIN_CLIP_S} s"
            )));
        }
        out.push(EditClip {
            scene_id: clip.scene_id,
            in_s,
            out_s,
        });
    }

    let music = match edit.music {
        None => None,
        Some(music) => {
            let track = music_asset
                .filter(|asset| {
                    asset.id == music.asset_id
                        && asset.kind == AssetKind::Audio
                        && asset.status == AssetStatus::Ready
                })
                .ok_or_else(|| {
                    DomainError::validation("edit.music.asset_id must be a ready audio asset")
                })?;
            let track_s = track.duration_s.unwrap_or(0.0);
            let start_at_s = finite("edit.music.start_at_s", music.start_at_s)?;
            if start_at_s < 0.0 || start_at_s >= track_s {
                return Err(DomainError::validation(format!(
                    "edit.music.start_at_s must be at least 0 and below {track_s} (the track length)"
                )));
            }
            Some(EditMusic {
                asset_id: music.asset_id,
                start_at_s,
                gain_db: within(
                    "edit.music.gain_db",
                    music.gain_db,
                    GAIN_MIN_DB,
                    GAIN_MAX_DB,
                )?,
                fade_in_s: within("edit.music.fade_in_s", music.fade_in_s, 0.0, FADE_MAX_S)?,
                fade_out_s: within("edit.music.fade_out_s", music.fade_out_s, 0.0, FADE_MAX_S)?,
            })
        }
    };
    Ok(Edit { clips: out, music })
}

impl Edit {
    /// The edit clamped to the current clip lengths, for a compose after a
    /// clip was re-rendered shorter than a saved trim. `duration_of` answers
    /// the rendered length of a scene's clip.
    pub fn fitted(&self, duration_of: impl Fn(Uuid) -> Option<f64>) -> Edit {
        let clips = self
            .clips
            .iter()
            .map(|clip| {
                let Some(duration) = duration_of(clip.scene_id).map(round_s) else {
                    return clip.clone();
                };
                let out_s = clip.out_s.min(duration);
                let in_s = if out_s - clip.in_s < MIN_CLIP_S {
                    round_s((out_s - MIN_CLIP_S).max(0.0))
                } else {
                    clip.in_s
                };
                EditClip {
                    scene_id: clip.scene_id,
                    in_s,
                    out_s,
                }
            })
            .collect();
        Edit {
            clips,
            music: self.music.clone(),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn clips() -> Vec<ClipInfo> {
        (0..3)
            .map(|i| ClipInfo {
                scene_id: Uuid::from_u128(i + 1),
                status: MediaStatus::Ready,
                duration_s: Some(4.0 + i as f64),
            })
            .collect()
    }

    fn clip(n: u128, in_s: f64, out_s: f64) -> EditClip {
        EditClip {
            scene_id: Uuid::from_u128(n),
            in_s,
            out_s,
        }
    }

    fn track(status: AssetStatus, kind: AssetKind) -> Asset {
        let mut asset = crate::domain::asset::tests::asset(kind, status);
        asset.id = Uuid::from_u128(99);
        asset.duration_s = Some(120.0);
        asset
    }

    fn music(start_at_s: f64) -> EditMusic {
        EditMusic {
            asset_id: Uuid::from_u128(99),
            start_at_s,
            gain_db: -3.0,
            fade_in_s: 0.5,
            fade_out_s: 1.5,
        }
    }

    fn edit(clips: Vec<EditClip>, music: Option<EditMusic>) -> Edit {
        Edit { clips, music }
    }

    #[test]
    fn a_reordered_partial_cut_is_valid_and_rounded() {
        let asset = track(AssetStatus::Ready, AssetKind::Audio);
        let valid = validate_edit(
            edit(
                vec![clip(3, 0.004, 5.999), clip(1, 1.0, 3.2)],
                Some(music(12.0)),
            ),
            &clips(),
            Some(&asset),
        )
        .unwrap();
        assert_eq!(valid.clips[0].scene_id, Uuid::from_u128(3));
        assert_eq!(valid.clips[0].in_s, 0.0);
        assert_eq!(valid.clips[0].out_s, 6.0);
        assert_eq!(valid.music.unwrap().start_at_s, 12.0);
    }

    #[test]
    fn clip_lists_are_bounded_known_and_unique() {
        assert!(validate_edit(edit(vec![], None), &clips(), None).is_err());
        let four = vec![
            clip(1, 0.0, 1.0),
            clip(2, 0.0, 1.0),
            clip(3, 0.0, 1.0),
            clip(1, 0.0, 1.0),
        ];
        assert!(validate_edit(edit(four, None), &clips(), None).is_err());
        let unknown = vec![clip(7, 0.0, 1.0)];
        assert!(validate_edit(edit(unknown, None), &clips(), None).is_err());
        let duplicate = vec![clip(1, 0.0, 1.0), clip(1, 1.0, 2.0)];
        assert!(validate_edit(edit(duplicate, None), &clips(), None).is_err());
    }

    #[test]
    fn trims_stay_inside_the_rendered_clip() {
        for (in_s, out_s) in [
            (-0.1, 1.0),
            (2.0, 2.0),
            (3.0, 1.0),
            (0.0, 4.01),
            (1.0, 1.49),
        ] {
            let result = validate_edit(edit(vec![clip(1, in_s, out_s)], None), &clips(), None);
            assert!(
                matches!(result, Err(DomainError::Validation(_))),
                "{in_s}..{out_s}"
            );
        }
        assert!(validate_edit(edit(vec![clip(1, 3.5, 4.0)], None), &clips(), None).is_ok());
        let nan = edit(vec![clip(1, f64::NAN, 1.0)], None);
        assert!(validate_edit(nan, &clips(), None).is_err());
    }

    #[test]
    fn a_clip_that_is_not_ready_is_a_state_error() {
        let mut infos = clips();
        infos[0].status = MediaStatus::Failed;
        let result = validate_edit(edit(vec![clip(1, 0.0, 1.0)], None), &infos, None);
        assert!(matches!(result, Err(DomainError::InvalidState(_))));
    }

    #[test]
    fn music_needs_a_ready_audio_track_and_bounded_levels() {
        let ready = track(AssetStatus::Ready, AssetKind::Audio);
        let cut = || vec![clip(1, 0.0, 2.0)];
        let check = |music: EditMusic, asset: Option<&Asset>| {
            validate_edit(edit(cut(), Some(music)), &clips(), asset)
        };
        assert!(check(music(0.0), Some(&ready)).is_ok());
        assert!(check(music(0.0), None).is_err());
        assert!(
            check(
                music(0.0),
                Some(&track(AssetStatus::Pending, AssetKind::Audio))
            )
            .is_err()
        );
        assert!(
            check(
                music(0.0),
                Some(&track(AssetStatus::Ready, AssetKind::Image))
            )
            .is_err()
        );
        assert!(check(music(120.0), Some(&ready)).is_err());
        assert!(check(music(-1.0), Some(&ready)).is_err());
        for (gain, fade_in, fade_out) in [
            (-30.5, 0.0, 0.0),
            (6.5, 0.0, 0.0),
            (0.0, 10.5, 0.0),
            (0.0, 0.0, -0.5),
        ] {
            let levels = EditMusic {
                gain_db: gain,
                fade_in_s: fade_in,
                fade_out_s: fade_out,
                ..music(0.0)
            };
            assert!(
                check(levels, Some(&ready)).is_err(),
                "{gain} {fade_in} {fade_out}"
            );
        }
        let edges = EditMusic {
            gain_db: -30.0,
            fade_in_s: 10.0,
            fade_out_s: 0.0,
            ..music(0.0)
        };
        assert!(check(edges, Some(&ready)).is_ok());
    }

    #[test]
    fn a_saved_trim_is_fitted_to_a_shorter_clip() {
        let saved = edit(vec![clip(1, 3.0, 5.0), clip(2, 0.0, 2.0)], None);
        let fitted = saved.fitted(|id| (id == Uuid::from_u128(1)).then_some(3.2));
        assert_eq!(fitted.clips[0].out_s, 3.2);
        assert_eq!(fitted.clips[0].in_s, 2.7);
        assert_eq!(fitted.clips[1], saved.clips[1]);
    }
}
