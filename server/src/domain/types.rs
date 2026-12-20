//! Pipeline vocabulary. Every enum serializes to the exact strings of the HTTP
//! and worker contracts and is stored in Postgres as the same text.

macro_rules! string_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident => $text:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord,
            serde::Serialize, serde::Deserialize,
        )]
        pub enum $name {
            $($(#[$vmeta])* #[serde(rename = $text)] $variant),+
        }

        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$variant),+];

            pub fn as_str(self) -> &'static str {
                match self {
                    $($name::$variant => $text),+
                }
            }

            pub fn parse(value: &str) -> Option<Self> {
                match value {
                    $($text => Some($name::$variant),)+
                    _ => None,
                }
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

string_enum!(
    /// `video` is a vertical clip sequence with an optional music bed;
    /// `slides` is one still image per scene.
    Format {
        Video => "video",
        Slides => "slides",
    }
);

string_enum!(
    /// What a scene is rendered from.
    SceneKind {
        /// Generated image, then generated motion.
        Generated => "generated",
        /// A device whose chroma-green screen is replaced by a real asset.
        DeviceScreen => "device_screen",
        /// An uploaded image on a card, animated with a slow zoom.
        ImageCard => "image_card",
        /// Template-rendered text card closing the piece.
        EndCard => "end_card",
        /// Template-rendered text card.
        TextCard => "text_card",
    }
);

string_enum!(
    /// The project state machine (`docs/admin-api.md`, "Flow").
    ProjectStatus {
        Draft => "draft",
        Keyframes => "keyframes",
        KeyframesReview => "keyframes_review",
        Rendering => "rendering",
        FinalReview => "final_review",
        Ready => "ready",
        Cancelled => "cancelled",
    }
);

string_enum!(
    AssetKind {
        Image => "image",
        ScreenRecording => "screen_recording",
        Audio => "audio",
    }
);

string_enum!(
    AssetStatus {
        Pending => "pending",
        Ready => "ready",
    }
);

string_enum!(
    OverlayTemplate {
        Bubbles => "bubbles",
        Pills => "pills",
        Caption => "caption",
        None => "none",
    }
);

string_enum!(
    Device {
        Phone => "phone",
        Laptop => "laptop",
    }
);

string_enum!(
    TaskKind {
        Keyframe => "keyframe",
        Clip => "clip",
        Compose => "compose",
    }
);

string_enum!(
    TaskStatus {
        Queued => "queued",
        Leased => "leased",
        Done => "done",
        Failed => "failed",
        Cancelled => "cancelled",
    }
);

// `ALL` is the canonical order of stored and reported capability lists.
string_enum!(
    Capability {
        Comfyui => "comfyui",
        RemoteImage => "remote_image",
        Ffmpeg => "ffmpeg",
        Chrome => "chrome",
    }
);

string_enum!(
    /// Who renders the generated keyframes of a project: the worker's local
    /// diffusion pipeline or a remote image API called by the same worker.
    KeyframeModel {
        Local => "local",
        Remote => "remote",
    }
);

string_enum!(
    MediaStatus {
        None => "none",
        Queued => "queued",
        Rendering => "rendering",
        Ready => "ready",
        Approved => "approved",
        Failed => "failed",
    }
);

string_enum!(
    /// `offline` and `revoked` are derived by the server, never reported.
    WorkerState {
        Online => "online",
        Paused => "paused",
        GpuBusy => "gpu_busy",
        Offline => "offline",
        Revoked => "revoked",
    }
);

string_enum!(
    /// The stable machine code of a task's current progress stage.
    StageCode {
        Prepare => "prepare",
        Keyframe => "keyframe",
        Template => "template",
        Clip => "clip",
        Interpolate => "interpolate",
        Resize => "resize",
        ScreenReplace => "screen_replace",
        Compose => "compose",
        Music => "music",
        Encode => "encode",
        Upload => "upload",
    }
);

// The enums come from `string_enum!`, which cannot carry `#[default]`.
#[allow(clippy::derivable_impls)]
impl Default for KeyframeModel {
    fn default() -> Self {
        KeyframeModel::Local
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enums_round_trip_through_their_contract_strings() {
        for status in ProjectStatus::ALL {
            assert_eq!(ProjectStatus::parse(status.as_str()), Some(*status));
            let json = serde_json::to_string(status).unwrap();
            assert_eq!(json, format!("\"{}\"", status.as_str()));
        }
        assert_eq!(
            SceneKind::parse("device_screen"),
            Some(SceneKind::DeviceScreen)
        );
        assert_eq!(WorkerState::parse("gpu_busy"), Some(WorkerState::GpuBusy));
        assert_eq!(
            Capability::parse("remote_image"),
            Some(Capability::RemoteImage)
        );
        assert_eq!(Capability::parse("cuda"), None);
        assert_eq!(KeyframeModel::parse("remote"), Some(KeyframeModel::Remote));
        assert_eq!(KeyframeModel::default(), KeyframeModel::Local);
        assert_eq!(
            StageCode::parse("screen_replace"),
            Some(StageCode::ScreenReplace)
        );
        assert_eq!(StageCode::ALL.len(), 11);
    }
}
