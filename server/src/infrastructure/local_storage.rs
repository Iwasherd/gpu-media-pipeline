//! Object storage on local disk with HMAC-signed URLs.
//!
//! Same contract as the S3 adapter (presigned PUT/GET, HEAD), but the URLs
//! point at this server's own `/objects/{key}` routes. It exists so the whole
//! pipeline runs on a laptop with no S3 service; it is not meant for
//! production.

use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use hmac::{Hmac, Mac};
use sha2::Sha256;
use subtle::ConstantTimeEq;

use crate::application::ports::{ObjectMeta, ObjectStore, StorageError};

type HmacSha256 = Hmac<Sha256>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Get,
    Put,
}

impl Operation {
    fn as_str(self) -> &'static str {
        match self {
            Operation::Get => "get",
            Operation::Put => "put",
        }
    }
}

pub struct LocalObjectStore {
    root: PathBuf,
    /// Public origin of this server, e.g. `http://127.0.0.1:8080`.
    base_url: String,
    secret: Vec<u8>,
}

/// Keys are `a/b/c` of `[A-Za-z0-9._-]` segments: no traversal, no absolute
/// paths, nothing that needs URL escaping.
pub fn valid_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 512
        && key.split('/').all(|segment| {
            !segment.is_empty()
                && segment != "."
                && segment != ".."
                && segment
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        })
}

fn encode_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

impl LocalObjectStore {
    pub fn new(root: impl Into<PathBuf>, base_url: &str, secret: &[u8]) -> LocalObjectStore {
        LocalObjectStore {
            root: root.into(),
            base_url: base_url.trim_end_matches('/').to_string(),
            secret: secret.to_vec(),
        }
    }

    pub fn path_of(&self, key: &str) -> Option<PathBuf> {
        valid_key(key).then(|| self.root.join(key))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn signature(&self, op: Operation, key: &str, exp: i64, content_type: &str) -> String {
        let mut mac = HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts any key size");
        mac.update(format!("{}\n{key}\n{exp}\n{content_type}", op.as_str()).as_bytes());
        mac.finalize()
            .into_bytes()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn url(&self, op: Operation, key: &str, content_type: &str, ttl: Duration) -> String {
        let exp = (Utc::now() + chrono::Duration::from_std(ttl).unwrap_or_default()).timestamp();
        let sig = self.signature(op, key, exp, content_type);
        let mut url = format!("{}/objects/{key}?exp={exp}&sig={sig}", self.base_url);
        if op == Operation::Put {
            url.push_str(&format!("&ct={}", encode_component(content_type)));
        }
        url
    }

    /// Checks a request against its signed URL parameters.
    pub fn verify(
        &self,
        op: Operation,
        key: &str,
        exp: i64,
        content_type: &str,
        sig: &str,
        now: DateTime<Utc>,
    ) -> bool {
        if exp < now.timestamp() || !valid_key(key) {
            return false;
        }
        let expected = self.signature(op, key, exp, content_type);
        expected.as_bytes().ct_eq(sig.as_bytes()).into()
    }
}

#[async_trait]
impl ObjectStore for LocalObjectStore {
    async fn presign_put(
        &self,
        key: &str,
        content_type: &str,
        _content_length: i64,
        ttl: Duration,
    ) -> Result<String, StorageError> {
        self.presign_put_unbounded(key, content_type, ttl).await
    }

    async fn presign_put_unbounded(
        &self,
        key: &str,
        content_type: &str,
        ttl: Duration,
    ) -> Result<String, StorageError> {
        if !valid_key(key) {
            return Err(StorageError::Failed(format!("invalid object key {key:?}")));
        }
        Ok(self.url(Operation::Put, key, content_type, ttl))
    }

    async fn presign_get(&self, key: &str, ttl: Duration) -> Result<String, StorageError> {
        if !valid_key(key) {
            return Err(StorageError::Failed(format!("invalid object key {key:?}")));
        }
        Ok(self.url(Operation::Get, key, "", ttl))
    }

    async fn head(&self, key: &str) -> Result<Option<ObjectMeta>, StorageError> {
        let path = self
            .path_of(key)
            .ok_or_else(|| StorageError::Failed(format!("invalid object key {key:?}")))?;
        match tokio::fs::metadata(&path).await {
            Ok(meta) if meta.is_file() => Ok(Some(ObjectMeta {
                size_bytes: i64::try_from(meta.len()).unwrap_or(i64::MAX),
                content_type: None,
            })),
            Ok(_) => Ok(None),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(StorageError::Failed(error.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> LocalObjectStore {
        LocalObjectStore::new("/tmp/does-not-matter", "http://127.0.0.1:8080/", b"secret")
    }

    #[test]
    fn keys_cannot_escape_the_root() {
        assert!(valid_key("pipeline/renders/a/b/a1/clip.mp4"));
        for bad in [
            "", "/abs", "a//b", "a/../b", "..", "a/./b", "a b", "a\\b", "a?b",
        ] {
            assert!(!valid_key(bad), "{bad:?}");
        }
        assert!(store().path_of("../x").is_none());
    }

    #[test]
    fn signed_urls_verify_until_they_expire_and_bind_op_key_and_type() {
        let store = store();
        let exp = Utc::now().timestamp() + 60;
        let sig = store.signature(Operation::Put, "k/a.png", exp, "image/png");
        let now = Utc::now();
        assert!(store.verify(Operation::Put, "k/a.png", exp, "image/png", &sig, now));
        assert!(!store.verify(Operation::Get, "k/a.png", exp, "image/png", &sig, now));
        assert!(!store.verify(Operation::Put, "k/b.png", exp, "image/png", &sig, now));
        assert!(!store.verify(Operation::Put, "k/a.png", exp, "image/jpeg", &sig, now));
        assert!(!store.verify(Operation::Put, "k/a.png", exp + 1, "image/png", &sig, now));
        let later = now + chrono::Duration::seconds(120);
        assert!(!store.verify(Operation::Put, "k/a.png", exp, "image/png", &sig, later));
    }

    #[tokio::test]
    async fn presigned_urls_point_at_the_server() {
        let store = store();
        let url = store
            .presign_put("k/a.png", "image/png", 1, Duration::from_secs(60))
            .await
            .unwrap();
        assert!(url.starts_with("http://127.0.0.1:8080/objects/k/a.png?exp="));
        assert!(url.contains("&ct=image%2Fpng"));
        assert!(
            store
                .presign_get("../x", Duration::from_secs(1))
                .await
                .is_err()
        );
    }
}
