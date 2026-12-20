//! The project state machine as pure functions. The application layer applies
//! the result under an optimistic `version` check (admin actions) or under the
//! project row lock (worker results).
//!
//! ```text
//! draft --submit--> keyframes --(all keyframe tasks settled)--> keyframes_review
//! keyframes_review --regenerate keyframe--> keyframes
//! keyframes_review --approve-keyframes--> rendering
//! rendering --(clips ready, compose done)--> final_review
//! final_review --edit / render-final / clip rerender--> rendering
//! final_review --approve-final--> ready        final_review --reject-final--> keyframes_review
//! any non-terminal --cancel--> cancelled
//! ```

use super::error::DomainError;
use super::types::{Format, ProjectStatus};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectAction {
    EditScenes,
    Submit,
    Cancel,
    /// No keyframe task is queued or leased any more (some may have failed).
    KeyframesSettled,
    RegenerateKeyframe,
    ApproveKeyframe,
    ApproveKeyframes,
    /// The compose task finished and the final media is set.
    ComposeDone,
    /// `clip_failed`: that scene's clip failed permanently, which also allows
    /// a re-render while the project is still `rendering`.
    RerenderClip {
        format: Format,
        clip_failed: bool,
    },
    SaveEdit {
        format: Format,
    },
    /// `retry`: the last compose failed and every clip is ready, which also
    /// allows a new compose while the project is still `rendering`.
    RenderFinal {
        retry: bool,
    },
    ApproveFinal,
    RejectFinal,
}

impl ProjectAction {
    fn describe(&self) -> &'static str {
        match self {
            ProjectAction::EditScenes => "edit the scenes of",
            ProjectAction::Submit => "submit",
            ProjectAction::Cancel => "cancel",
            ProjectAction::KeyframesSettled => "finish the keyframes of",
            ProjectAction::RegenerateKeyframe => "regenerate a keyframe of",
            ProjectAction::ApproveKeyframe => "approve a keyframe of",
            ProjectAction::ApproveKeyframes => "approve the keyframes of",
            ProjectAction::ComposeDone => "finish the final render of",
            ProjectAction::RerenderClip { .. } => "re-render a clip of",
            ProjectAction::SaveEdit { .. } => "edit the cut of",
            ProjectAction::RenderFinal { .. } => "render the final cut of",
            ProjectAction::ApproveFinal => "approve the final cut of",
            ProjectAction::RejectFinal => "reject the final cut of",
        }
    }
}

/// The status after `action`, or an error when the action is not allowed
/// from `from`.
pub fn transition(
    from: ProjectStatus,
    action: ProjectAction,
) -> Result<ProjectStatus, DomainError> {
    use ProjectStatus::*;
    let invalid = || DomainError::InvalidTransition {
        from,
        action: action.describe(),
    };
    match action {
        ProjectAction::EditScenes => match from {
            Draft => Ok(Draft),
            _ => Err(invalid()),
        },
        ProjectAction::Submit => match from {
            Draft => Ok(Keyframes),
            _ => Err(invalid()),
        },
        ProjectAction::Cancel => match from {
            Ready | Cancelled => Err(invalid()),
            _ => Ok(Cancelled),
        },
        ProjectAction::KeyframesSettled => match from {
            Keyframes => Ok(KeyframesReview),
            _ => Err(invalid()),
        },
        ProjectAction::RegenerateKeyframe => match from {
            Keyframes | KeyframesReview => Ok(Keyframes),
            _ => Err(invalid()),
        },
        ProjectAction::ApproveKeyframe => match from {
            Keyframes | KeyframesReview => Ok(from),
            _ => Err(invalid()),
        },
        ProjectAction::ApproveKeyframes => match from {
            KeyframesReview => Ok(Rendering),
            _ => Err(invalid()),
        },
        ProjectAction::ComposeDone => match from {
            Rendering => Ok(FinalReview),
            _ => Err(invalid()),
        },
        ProjectAction::RerenderClip {
            format,
            clip_failed,
        } => {
            videos_only(format, "clips")?;
            match from {
                FinalReview => Ok(Rendering),
                Rendering if clip_failed => Ok(Rendering),
                _ => Err(invalid()),
            }
        }
        ProjectAction::SaveEdit { format } => {
            videos_only(format, "the editor")?;
            match from {
                FinalReview => Ok(FinalReview),
                _ => Err(invalid()),
            }
        }
        ProjectAction::RenderFinal { retry } => match from {
            FinalReview => Ok(Rendering),
            Rendering if retry => Ok(Rendering),
            _ => Err(invalid()),
        },
        ProjectAction::ApproveFinal => match from {
            FinalReview => Ok(Ready),
            _ => Err(invalid()),
        },
        ProjectAction::RejectFinal => match from {
            FinalReview => Ok(KeyframesReview),
            _ => Err(invalid()),
        },
    }
}

fn videos_only(format: Format, what: &str) -> Result<(), DomainError> {
    if format == Format::Video {
        Ok(())
    } else {
        Err(DomainError::InvalidState(format!(
            "{what} exist for video projects only, not {format} projects"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ProjectStatus::*;

    #[test]
    fn the_happy_path_walks_every_gate() {
        let mut status = Draft;
        for (action, expected) in [
            (ProjectAction::Submit, Keyframes),
            (ProjectAction::KeyframesSettled, KeyframesReview),
            (ProjectAction::ApproveKeyframes, Rendering),
            (ProjectAction::ComposeDone, FinalReview),
            (ProjectAction::ApproveFinal, Ready),
        ] {
            status = transition(status, action).unwrap();
            assert_eq!(status, expected);
        }
    }

    #[test]
    fn terminal_states_accept_nothing() {
        for terminal in [Ready, Cancelled] {
            assert!(transition(terminal, ProjectAction::Cancel).is_err());
            assert!(transition(terminal, ProjectAction::Submit).is_err());
            assert!(transition(terminal, ProjectAction::RegenerateKeyframe).is_err());
        }
        for live in [Draft, Keyframes, KeyframesReview, Rendering, FinalReview] {
            assert_eq!(transition(live, ProjectAction::Cancel), Ok(Cancelled));
        }
    }

    #[test]
    fn scenes_are_only_editable_in_draft() {
        assert!(transition(Draft, ProjectAction::EditScenes).is_ok());
        for status in [Keyframes, KeyframesReview, Rendering, FinalReview] {
            assert!(transition(status, ProjectAction::EditScenes).is_err());
        }
    }

    #[test]
    fn rejecting_the_final_cut_goes_back_to_keyframe_review() {
        assert_eq!(
            transition(FinalReview, ProjectAction::RejectFinal),
            Ok(KeyframesReview)
        );
        assert!(transition(Rendering, ProjectAction::RejectFinal).is_err());
    }

    #[test]
    fn clips_and_the_editor_exist_for_videos_only() {
        let clip = |format, clip_failed| ProjectAction::RerenderClip {
            format,
            clip_failed,
        };
        assert_eq!(
            transition(FinalReview, clip(Format::Video, false)),
            Ok(Rendering)
        );
        assert!(transition(FinalReview, clip(Format::Slides, false)).is_err());
        // A failed clip may be retried while the project is still rendering.
        assert_eq!(
            transition(Rendering, clip(Format::Video, true)),
            Ok(Rendering)
        );
        assert!(transition(Rendering, clip(Format::Video, false)).is_err());
        assert!(
            transition(
                FinalReview,
                ProjectAction::SaveEdit {
                    format: Format::Slides
                }
            )
            .is_err()
        );
    }

    #[test]
    fn a_failed_compose_may_be_retried_while_rendering() {
        assert_eq!(
            transition(FinalReview, ProjectAction::RenderFinal { retry: false }),
            Ok(Rendering)
        );
        assert!(transition(Rendering, ProjectAction::RenderFinal { retry: false }).is_err());
        assert_eq!(
            transition(Rendering, ProjectAction::RenderFinal { retry: true }),
            Ok(Rendering)
        );
    }
}
