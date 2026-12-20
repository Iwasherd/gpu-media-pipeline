//! Render workers (`contract/worker-protocol.md`, "Authentication"): the
//! token format, secret hashing and the derived worker state.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use chrono::{DateTime, Duration, Utc};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use uuid::Uuid;

use super::error::DomainError;
use super::text::char_count;
use super::types::{Capability, WorkerState};

/// A worker with no heartbeat for this long shows as `offline`.
pub const OFFLINE_AFTER_SECS: i64 = 90;
pub const NAME_MAX_CHARS: usize = 80;
pub const VERSION_MAX_CHARS: usize = 64;
/// 32 random bytes as unpadded base64url.
pub const SECRET_CHARS: usize = 43;

#[derive(Debug, Clone, PartialEq)]
pub struct Worker {
    pub id: Uuid,
    pub name: String,
    pub secret_sha256: [u8; 32],
    pub capabilities: Vec<Capability>,
    pub version: Option<String>,
    /// `online`, `paused` or `gpu_busy`, as last reported.
    pub reported_state: WorkerState,
    pub last_heartbeat_at: Option<DateTime<Utc>>,
    pub created_by: String,
    pub created_at: DateTime<Utc>,
    pub revoked_at: Option<DateTime<Utc>>,
}

impl Worker {
    pub fn new(id: Uuid, name: String, secret: &str, actor: &str, now: DateTime<Utc>) -> Worker {
        Worker {
            id,
            name,
            secret_sha256: secret_digest(secret),
            capabilities: Vec::new(),
            version: None,
            reported_state: WorkerState::Online,
            last_heartbeat_at: None,
            created_by: actor.to_string(),
            created_at: now,
            revoked_at: None,
        }
    }

    /// revoked > offline (no heartbeat for 90 s) > the reported state.
    pub fn state(&self, now: DateTime<Utc>) -> WorkerState {
        if self.revoked_at.is_some() {
            return WorkerState::Revoked;
        }
        match self.last_heartbeat_at {
            Some(at) if now - at < Duration::seconds(OFFLINE_AFTER_SECS) => self.reported_state,
            _ => WorkerState::Offline,
        }
    }

    pub fn is_revoked(&self) -> bool {
        self.revoked_at.is_some()
    }
}

/// The secret half of a new token: 32 random bytes, base64url.
pub fn encode_secret(bytes: [u8; 32]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

/// `<workerId>.<secret>`, shown to the admin once.
pub fn token(id: Uuid, secret: &str) -> String {
    format!("{id}.{secret}")
}

/// Splits `<workerId>.<secret>`; `None` for anything malformed.
pub fn parse_token(token: &str) -> Option<(Uuid, &str)> {
    let (id, secret) = token.split_once('.')?;
    let id = Uuid::parse_str(id).ok()?;
    let well_formed = secret.len() == SECRET_CHARS
        && secret
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    well_formed.then_some((id, secret))
}

pub fn secret_digest(secret: &str) -> [u8; 32] {
    Sha256::digest(secret.as_bytes()).into()
}

/// Compares digests in constant time.
pub fn secret_matches(secret: &str, expected: &[u8; 32]) -> bool {
    secret_digest(secret).ct_eq(expected).into()
}

pub fn validate_name(name: &str) -> Result<String, DomainError> {
    let name = name.trim();
    if name.is_empty() || char_count(name) > NAME_MAX_CHARS {
        return Err(DomainError::validation(format!(
            "name must be 1-{NAME_MAX_CHARS} characters"
        )));
    }
    if name.chars().any(char::is_control) {
        return Err(DomainError::validation(
            "name must not contain control characters",
        ));
    }
    Ok(name.to_string())
}

/// What a worker reports in `/claim` and `/heartbeat`: the state must be one
/// the worker can know (`online`, `paused`, `gpu_busy`), the version is
/// bounded, and capabilities are deduplicated in canonical order.
pub fn validate_report(
    capabilities: &[Capability],
    version: Option<&str>,
    state: WorkerState,
) -> Result<(Vec<Capability>, Option<String>), DomainError> {
    if !matches!(
        state,
        WorkerState::Online | WorkerState::Paused | WorkerState::GpuBusy
    ) {
        return Err(DomainError::validation(
            "state must be online, paused or gpu_busy",
        ));
    }
    let version = version.map(str::trim).filter(|v| !v.is_empty());
    if let Some(version) = version
        && (char_count(version) > VERSION_MAX_CHARS || version.chars().any(char::is_control))
    {
        return Err(DomainError::validation(format!(
            "version must be at most {VERSION_MAX_CHARS} printable characters"
        )));
    }
    let capabilities = Capability::ALL
        .iter()
        .copied()
        .filter(|c| capabilities.contains(c))
        .collect();
    Ok((capabilities, version.map(str::to_string)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn now() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-09-29T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc)
    }

    #[test]
    fn tokens_round_trip_and_reject_anything_malformed() {
        let id = Uuid::new_v4();
        let secret = encode_secret([7u8; 32]);
        assert_eq!(secret.len(), SECRET_CHARS);
        let token = token(id, &secret);
        assert_eq!(parse_token(&token), Some((id, secret.as_str())));

        assert_eq!(parse_token(""), None);
        assert_eq!(parse_token(&format!("{id}")), None);
        assert_eq!(parse_token(&format!("not-a-uuid.{secret}")), None);
        assert_eq!(parse_token(&format!("{id}.{}", &secret[1..])), None);
        assert_eq!(parse_token(&format!("{id}.{secret}x")), None);
        assert_eq!(parse_token(&format!("{id}.{}=", &secret[1..])), None);
    }

    #[test]
    fn secrets_compare_by_digest() {
        let secret = encode_secret([1u8; 32]);
        let digest = secret_digest(&secret);
        assert!(secret_matches(&secret, &digest));
        assert!(!secret_matches(&encode_secret([2u8; 32]), &digest));
        assert!(!secret_matches("", &digest));
    }

    #[test]
    fn state_is_revoked_then_offline_then_reported() {
        let mut worker = Worker::new(Uuid::new_v4(), "home".into(), "s", "admin", now());
        assert_eq!(worker.state(now()), WorkerState::Offline);
        worker.last_heartbeat_at = Some(now() - Duration::seconds(30));
        worker.reported_state = WorkerState::GpuBusy;
        assert_eq!(worker.state(now()), WorkerState::GpuBusy);
        worker.last_heartbeat_at = Some(now() - Duration::seconds(OFFLINE_AFTER_SECS));
        assert_eq!(worker.state(now()), WorkerState::Offline);
        worker.revoked_at = Some(now());
        worker.last_heartbeat_at = Some(now());
        assert_eq!(worker.state(now()), WorkerState::Revoked);
    }

    #[test]
    fn names_are_trimmed_and_bounded() {
        assert_eq!(validate_name("  gpu-box-1 ").unwrap(), "gpu-box-1");
        assert!(validate_name(" ").is_err());
        assert!(validate_name(&"x".repeat(NAME_MAX_CHARS + 1)).is_err());
        assert!(validate_name("a\nb").is_err());
    }

    #[test]
    fn reports_normalize_capabilities_and_reject_derived_states() {
        let (caps, version) = validate_report(
            &[Capability::Chrome, Capability::Ffmpeg, Capability::Chrome],
            Some(" 0.1.0 "),
            WorkerState::Online,
        )
        .unwrap();
        assert_eq!(caps, vec![Capability::Ffmpeg, Capability::Chrome]);
        assert_eq!(version.as_deref(), Some("0.1.0"));
        assert!(validate_report(&[], None, WorkerState::Offline).is_err());
        assert!(validate_report(&[], None, WorkerState::Revoked).is_err());
        assert!(validate_report(&[], Some(&"v".repeat(65)), WorkerState::Paused).is_err());
    }
}
