use super::types::ProjectStatus;

/// Business rule violations raised by the pure domain.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DomainError {
    /// The input breaks a structural or business constraint.
    #[error("{0}")]
    Validation(String),
    /// The action is not allowed from the current project status.
    #[error("cannot {action} a project in status {from}")]
    InvalidTransition {
        from: ProjectStatus,
        action: &'static str,
    },
    /// The action is not allowed for the current state of another entity.
    #[error("{0}")]
    InvalidState(String),
}

impl DomainError {
    pub fn validation(message: impl Into<String>) -> Self {
        DomainError::Validation(message.into())
    }
}
