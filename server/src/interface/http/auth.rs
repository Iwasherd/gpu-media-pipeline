//! Two credentials: the admin bearer token and the per-worker token.
//!
//! Admin: `Authorization: Bearer <ADMIN_TOKEN>`, with the acting user in
//! `X-Actor` (an upstream gateway authenticates people; this service only
//! trusts the token holder). Worker: `Authorization: Worker <id>.<secret>`.

use axum::extract::FromRequestParts;
use axum::http::header::AUTHORIZATION;
use axum::http::request::Parts;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use super::AppState;
use super::error::ApiError;
use crate::domain::worker::Worker;

pub const ACTOR_HEADER: &str = "x-actor";
const ACTOR_MAX_CHARS: usize = 80;
const DEFAULT_ACTOR: &str = "admin";

pub fn token_digest(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

fn header_value<'a>(parts: &'a Parts, name: &str) -> Option<&'a str> {
    parts.headers.get(name)?.to_str().ok()
}

/// An authenticated admin call and who it is attributed to.
pub struct Admin {
    pub actor: String,
}

impl FromRequestParts<AppState> for Admin {
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &AppState) -> Result<Self, ApiError> {
        let token = header_value(parts, AUTHORIZATION.as_str())
            .and_then(|value| value.strip_prefix("Bearer "))
            .ok_or_else(ApiError::unauthorized)?;
        // Digests have a fixed length, so the comparison leaks nothing.
        let matches: bool = token_digest(token.trim()).ct_eq(&state.admin_digest).into();
        if !matches {
            return Err(ApiError::unauthorized());
        }
        let actor = match header_value(parts, ACTOR_HEADER) {
            None => DEFAULT_ACTOR.to_string(),
            Some(raw) => {
                let actor = raw.trim();
                if actor.is_empty()
                    || actor.chars().count() > ACTOR_MAX_CHARS
                    || actor.chars().any(char::is_control)
                {
                    return Err(ApiError::bad_request(
                        "X-Actor must be 1-80 printable characters",
                    ));
                }
                actor.to_string()
            }
        };
        Ok(Admin { actor })
    }
}

/// An authenticated worker call.
pub struct AuthedWorker(pub Worker);

impl FromRequestParts<AppState> for AuthedWorker {
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &AppState) -> Result<Self, ApiError> {
        let token = header_value(parts, AUTHORIZATION.as_str())
            .and_then(|value| value.strip_prefix("Worker "))
            .ok_or_else(ApiError::unauthorized)?;
        let worker = state.pipeline.authenticate_worker(token.trim()).await?;
        Ok(AuthedWorker(worker))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digests_differ_per_token() {
        assert_ne!(token_digest("a"), token_digest("b"));
        assert_eq!(token_digest("a"), token_digest("a"));
    }
}
