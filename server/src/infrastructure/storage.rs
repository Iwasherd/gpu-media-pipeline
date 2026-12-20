//! S3-compatible object storage: presigned PUT/GET and HEAD.
//!
//! Works against AWS S3, MinIO and anything else that speaks
//! SigV4 with path-style addressing.

use std::time::Duration;

use async_trait::async_trait;
use aws_sdk_s3::Client;
use aws_sdk_s3::config::{
    BehaviorVersion, Credentials, Region, RequestChecksumCalculation, ResponseChecksumValidation,
};
use aws_sdk_s3::presigning::PresigningConfig;

use crate::application::ports::{ObjectMeta, ObjectStore, StorageError};

#[derive(Debug, Clone)]
pub struct S3Config {
    pub endpoint: String,
    pub region: String,
    pub access_key: String,
    pub secret_key: String,
    pub bucket: String,
}

pub struct S3ObjectStore {
    client: Client,
    bucket: String,
}

impl S3ObjectStore {
    pub fn new(config: &S3Config) -> Self {
        let credentials = Credentials::new(
            config.access_key.clone(),
            config.secret_key.clone(),
            None,
            None,
            "static",
        );
        let s3 = aws_sdk_s3::config::Builder::new()
            .behavior_version(BehaviorVersion::latest())
            .region(Region::new(config.region.clone()))
            .endpoint_url(config.endpoint.clone())
            .credentials_provider(credentials)
            .force_path_style(true)
            // Flexible checksums are not needed, and a checksum header in a
            // presigned PUT would have to be reproduced by the uploader.
            .request_checksum_calculation(RequestChecksumCalculation::WhenRequired)
            .response_checksum_validation(ResponseChecksumValidation::WhenRequired)
            .build();
        S3ObjectStore {
            client: Client::from_conf(s3),
            bucket: config.bucket.clone(),
        }
    }
}

fn presigning(ttl: Duration) -> Result<PresigningConfig, StorageError> {
    PresigningConfig::expires_in(ttl).map_err(|error| StorageError::Failed(error.to_string()))
}

#[async_trait]
impl ObjectStore for S3ObjectStore {
    async fn presign_put(
        &self,
        key: &str,
        content_type: &str,
        content_length: i64,
        ttl: Duration,
    ) -> Result<String, StorageError> {
        let request = self
            .client
            .put_object()
            .bucket(&self.bucket)
            .key(key)
            .content_type(content_type)
            .content_length(content_length)
            .presigned(presigning(ttl)?)
            .await
            .map_err(|error| StorageError::Failed(error.to_string()))?;
        Ok(request.uri().to_string())
    }

    async fn presign_put_unbounded(
        &self,
        key: &str,
        content_type: &str,
        ttl: Duration,
    ) -> Result<String, StorageError> {
        let request = self
            .client
            .put_object()
            .bucket(&self.bucket)
            .key(key)
            .content_type(content_type)
            .presigned(presigning(ttl)?)
            .await
            .map_err(|error| StorageError::Failed(error.to_string()))?;
        Ok(request.uri().to_string())
    }

    async fn presign_get(&self, key: &str, ttl: Duration) -> Result<String, StorageError> {
        let request = self
            .client
            .get_object()
            .bucket(&self.bucket)
            .key(key)
            .presigned(presigning(ttl)?)
            .await
            .map_err(|error| StorageError::Failed(error.to_string()))?;
        Ok(request.uri().to_string())
    }

    async fn head(&self, key: &str) -> Result<Option<ObjectMeta>, StorageError> {
        match self
            .client
            .head_object()
            .bucket(&self.bucket)
            .key(key)
            .send()
            .await
        {
            Ok(output) => Ok(Some(ObjectMeta {
                size_bytes: output.content_length().unwrap_or_default(),
                content_type: output.content_type().map(str::to_string),
            })),
            Err(error) => {
                let not_found = error
                    .as_service_error()
                    .is_some_and(|service| service.is_not_found())
                    || error
                        .raw_response()
                        .is_some_and(|response| response.status().as_u16() == 404);
                if not_found {
                    Ok(None)
                } else {
                    Err(StorageError::Failed(error.to_string()))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    fn config(endpoint: &str) -> S3Config {
        S3Config {
            endpoint: endpoint.to_string(),
            region: "us-east-1".into(),
            access_key: "test-access-key".into(),
            secret_key: "test-secret-key".into(),
            bucket: "media".into(),
        }
    }

    #[tokio::test]
    async fn presigned_urls_are_path_style_sigv4_and_expire() {
        let store = S3ObjectStore::new(&config("http://localhost:9000"));
        let ttl = Duration::from_secs(90);

        let get = store.presign_get("pipeline/a/b.png", ttl).await.unwrap();
        assert!(
            get.starts_with("http://localhost:9000/media/pipeline/a/b.png?"),
            "{get}"
        );
        assert!(get.contains("X-Amz-Algorithm=AWS4-HMAC-SHA256"));
        assert!(get.contains("X-Amz-Expires=90"));
        assert!(get.contains("X-Amz-Signature="));
        assert!(!get.contains("test-secret-key"));

        // A sized upload signs the content length, an unbounded one does not.
        let sized = store
            .presign_put("pipeline/a/b.png", "image/png", 10, ttl)
            .await
            .unwrap();
        let unbounded = store
            .presign_put_unbounded("pipeline/a/b.png", "image/png", ttl)
            .await
            .unwrap();
        assert!(sized.contains("content-length"), "{sized}");
        assert!(!unbounded.contains("content-length"), "{unbounded}");
        assert!(sized.contains("content-type") && unbounded.contains("content-type"));
    }

    /// Answers one request with `response` and returns the endpoint to use.
    async fn serve_once(response: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buffer = [0u8; 4096];
            let _ = socket.read(&mut buffer).await;
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        });
        format!("http://{address}")
    }

    #[tokio::test]
    async fn head_reads_the_size_of_an_existing_object() {
        let endpoint = serve_once(
            "HTTP/1.1 200 OK\r\nContent-Length: 1234\r\nContent-Type: image/png\r\nConnection: close\r\n\r\n",
        )
        .await;
        let store = S3ObjectStore::new(&config(&endpoint));
        let meta = store.head("pipeline/a.png").await.unwrap().unwrap();
        assert_eq!(meta.size_bytes, 1234);
        assert_eq!(meta.content_type.as_deref(), Some("image/png"));
    }

    #[tokio::test]
    async fn head_maps_a_404_to_none() {
        let endpoint =
            serve_once("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await;
        let store = S3ObjectStore::new(&config(&endpoint));
        assert_eq!(store.head("pipeline/missing.png").await.unwrap(), None);
    }
}
