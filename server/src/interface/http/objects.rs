//! `/objects/{key}`: serves the local-disk object store (demo mode). Access
//! is a signed, expiring URL minted by the store, so no bearer token is
//! needed (the same model as S3 presigned URLs).

use std::io::ErrorKind;

use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use http_body_util::BodyExt;
use serde::Deserialize;
use tokio::io::AsyncWriteExt;
use tokio_util::io::ReaderStream;

use super::AppState;
use super::error::{ApiError, ApiResult};
use crate::domain::asset::ASSET_MAX_BYTES;
use crate::domain::queue::MAX_OUTPUT_BYTES;
use crate::infrastructure::local_storage::Operation;

#[derive(Debug, Deserialize)]
pub struct SignedQuery {
    exp: i64,
    sig: String,
    #[serde(default)]
    ct: String,
}

fn forbidden() -> ApiError {
    ApiError {
        status: StatusCode::FORBIDDEN,
        code: "forbidden",
        message: "the URL is invalid or has expired".into(),
    }
}

fn guess_content_type(key: &str) -> &'static str {
    match key.rsplit('.').next().unwrap_or_default() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "mp4" => "video/mp4",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "m4a" => "audio/mp4",
        _ => "application/octet-stream",
    }
}

pub async fn put_object(
    State(state): State<AppState>,
    Path(key): Path<String>,
    Query(query): Query<SignedQuery>,
    headers: HeaderMap,
    body: Body,
) -> ApiResult<StatusCode> {
    let store = state
        .local_store
        .as_ref()
        .ok_or_else(|| ApiError::not_found("local object storage is not enabled"))?;
    if !store.verify(
        Operation::Put,
        &key,
        query.exp,
        &query.ct,
        &query.sig,
        state.pipeline.clock.now(),
    ) {
        return Err(forbidden());
    }
    // The signed content type must be the one sent.
    let sent = headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if sent != query.ct {
        return Err(forbidden());
    }
    let path = store.path_of(&key).ok_or_else(forbidden)?;
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
    }
    // Write beside the target and rename: a reader never sees half a file.
    let partial = path.with_extension("part");
    let cap = u64::try_from(ASSET_MAX_BYTES.max(MAX_OUTPUT_BYTES)).unwrap_or(u64::MAX);
    let mut file = tokio::fs::File::create(&partial)
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    let mut body = body;
    let mut written: u64 = 0;
    let outcome: Result<(), ApiError> = async {
        while let Some(frame) = body.frame().await {
            let frame = frame.map_err(|error| ApiError::bad_request(error.to_string()))?;
            if let Some(data) = frame.data_ref() {
                written += data.len() as u64;
                if written > cap {
                    return Err(ApiError {
                        status: StatusCode::PAYLOAD_TOO_LARGE,
                        code: "payload_too_large",
                        message: "the object is too large".into(),
                    });
                }
                file.write_all(data)
                    .await
                    .map_err(|error| ApiError::bad_request(error.to_string()))?;
            }
        }
        file.flush()
            .await
            .map_err(|error| ApiError::bad_request(error.to_string()))
    }
    .await;
    drop(file);
    if let Err(error) = outcome {
        let _ = tokio::fs::remove_file(&partial).await;
        return Err(error);
    }
    tokio::fs::rename(&partial, &path)
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    Ok(StatusCode::OK)
}

pub async fn get_object(
    State(state): State<AppState>,
    Path(key): Path<String>,
    Query(query): Query<SignedQuery>,
) -> ApiResult<Response> {
    let store = state
        .local_store
        .as_ref()
        .ok_or_else(|| ApiError::not_found("local object storage is not enabled"))?;
    if !store.verify(
        Operation::Get,
        &key,
        query.exp,
        "",
        &query.sig,
        state.pipeline.clock.now(),
    ) {
        return Err(forbidden());
    }
    let path = store.path_of(&key).ok_or_else(forbidden)?;
    let file = match tokio::fs::File::open(&path).await {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Err(ApiError::not_found("object not found"));
        }
        Err(error) => return Err(ApiError::bad_request(error.to_string())),
    };
    let length = file.metadata().await.map(|meta| meta.len()).unwrap_or(0);
    Ok((
        [
            (CONTENT_TYPE, guess_content_type(&key).to_string()),
            (CONTENT_LENGTH, length.to_string()),
        ],
        Body::from_stream(ReaderStream::new(file)),
    )
        .into_response())
}
