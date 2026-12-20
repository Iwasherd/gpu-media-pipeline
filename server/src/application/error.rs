use super::ports::{RepoError, StorageError};
use crate::domain::error::DomainError;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AppError {
    #[error("{0} not found")]
    NotFound(&'static str),
    #[error("{0}")]
    Validation(String),
    #[error("this item was changed by someone else; reload and try again")]
    VersionConflict,
    #[error("{0}")]
    InvalidState(String),
    #[error("{0}")]
    UploadMissing(String),
    #[error("{0}")]
    StorageUnavailable(String),
    /// A worker acted on a task it does not hold.
    #[error("{0}")]
    LeaseLost(String),
    /// A worker completed a task without uploading every output.
    #[error("{0}")]
    OutputMissing(String),
    /// Worker authentication failed (one answer for every reason).
    #[error("unauthorized")]
    Unauthorized,
    #[error("{0}")]
    Internal(String),
}

impl From<DomainError> for AppError {
    fn from(error: DomainError) -> Self {
        match error {
            DomainError::Validation(message) => AppError::Validation(message),
            DomainError::InvalidTransition { .. } | DomainError::InvalidState(_) => {
                AppError::InvalidState(error.to_string())
            }
        }
    }
}

impl From<RepoError> for AppError {
    fn from(error: RepoError) -> Self {
        match error {
            RepoError::NotFound => AppError::NotFound("resource"),
            RepoError::VersionConflict => AppError::VersionConflict,
            RepoError::Other(message) => AppError::Internal(message),
        }
    }
}

impl From<StorageError> for AppError {
    fn from(error: StorageError) -> Self {
        match error {
            StorageError::NotConfigured => AppError::StorageUnavailable(error.to_string()),
            StorageError::Failed(message) => AppError::StorageUnavailable(message),
        }
    }
}

pub type AppResult<T> = Result<T, AppError>;
