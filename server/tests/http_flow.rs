//! End-to-end over the real router in demo mode (in-memory store, local-disk
//! object storage): an admin drives a project through the gates while a
//! worker pulls tasks, uploads to presigned URLs and completes them, all
//! through HTTP.

use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use pipeline::bootstrap;
use pipeline::infrastructure::config::Config;
use serde_json::{Value, json};
use tower::ServiceExt;

const ADMIN_TOKEN: &str = "test-admin-token-0123456789";

struct Api {
    router: Router,
    dir: std::path::PathBuf,
}

impl Drop for Api {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

struct Reply {
    status: StatusCode,
    body: Vec<u8>,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }

    fn code(&self) -> String {
        self.json()["error"]["code"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    }
}

async fn api() -> Api {
    let dir = std::env::temp_dir().join(format!("pipeline-http-{}", uuid::Uuid::new_v4()));
    let dir_text = dir.to_string_lossy().to_string();
    let config = Config::from_lookup(|key| match key {
        "ADMIN_TOKEN" => Some(ADMIN_TOKEN.to_string()),
        "LOCAL_STORAGE_DIR" => Some(dir_text.clone()),
        "LOCAL_SIGNING_KEY" => Some("test-signing-key".to_string()),
        _ => None,
    })
    .unwrap();
    let app = bootstrap::build(&config).await.unwrap();
    assert_eq!(app.store, "memory");
    Api {
        router: app.router,
        dir,
    }
}

impl Api {
    async fn send(
        &self,
        method: Method,
        uri: &str,
        auth: Option<&str>,
        content_type: Option<&str>,
        body: Vec<u8>,
    ) -> Reply {
        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(auth) = auth {
            builder = builder.header("authorization", auth);
        }
        if let Some(content_type) = content_type {
            builder = builder.header("content-type", content_type);
        }
        let response = self
            .router
            .clone()
            .oneshot(builder.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        Reply {
            status,
            body: body.to_vec(),
        }
    }

    async fn admin(&self, method: Method, uri: &str, body: Option<Value>) -> Reply {
        let bytes = body.map(|b| b.to_string().into_bytes()).unwrap_or_default();
        self.send(
            method,
            &format!("/api/admin{uri}"),
            Some(&format!("Bearer {ADMIN_TOKEN}")),
            Some("application/json"),
            bytes,
        )
        .await
    }

    async fn worker(&self, token: &str, uri: &str, body: Value) -> Reply {
        self.send(
            Method::POST,
            &format!("/api/worker{uri}"),
            Some(&format!("Worker {token}")),
            Some("application/json"),
            body.to_string().into_bytes(),
        )
        .await
    }

    /// Uploads to a presigned URL the way a worker would.
    async fn put_url(&self, url: &str, content_type: &str, bytes: &[u8]) -> Reply {
        self.send(
            Method::PUT,
            &path_of(url),
            None,
            Some(content_type),
            bytes.to_vec(),
        )
        .await
    }

    async fn get_url(&self, url: &str) -> Reply {
        self.send(Method::GET, &path_of(url), None, None, Vec::new())
            .await
    }

    /// Claims, uploads every output and completes, until nothing is left.
    async fn run_worker(&self, token: &str) -> Vec<String> {
        let mut kinds = Vec::new();
        loop {
            let claim = self
                .worker(
                    token,
                    "/claim",
                    json!({"capabilities": ["comfyui", "ffmpeg", "chrome"], "version": "t", "wait_s": 0, "state": "online"}),
                )
                .await;
            if claim.status == StatusCode::NO_CONTENT {
                return kinds;
            }
            assert_eq!(claim.status, StatusCode::OK, "{:?}", claim.json());
            let task = claim.json();
            let mut outputs = serde_json::Map::new();
            for (name, slot) in task["outputs"].as_object().unwrap() {
                let reply = self
                    .put_url(
                        slot["url"].as_str().unwrap(),
                        slot["content_type"].as_str().unwrap(),
                        b"fake media bytes",
                    )
                    .await;
                assert_eq!(reply.status, StatusCode::OK);
                outputs.insert(name.clone(), slot["key"].clone());
            }
            let id = task["id"].as_str().unwrap();
            let kind = task["kind"].as_str().unwrap().to_string();
            let mut body = json!({"outputs": outputs});
            if kind != "keyframe" {
                body["meta"] = json!({"duration_s": 3.5});
            }
            let done = self
                .worker(token, &format!("/tasks/{id}/complete"), body)
                .await;
            assert_eq!(done.status, StatusCode::NO_CONTENT, "{:?}", done.json());
            kinds.push(kind);
        }
    }
}

/// `http://host:port/objects/k?x=y` to `/objects/k?x=y`.
fn path_of(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    rest.find('/')
        .map_or(String::new(), |at| rest[at..].to_string())
}

fn scenes() -> Value {
    json!([
        {"kind": "generated", "duration_s": 3.0, "prompt": "a lighthouse at dusk", "motion": "slow zoom"},
        {"kind": "generated", "duration_s": 3.0, "prompt": "waves at night"},
        {"kind": "text_card", "duration_s": 2.0,
         "overlay": {"template": "caption", "title": "Thanks for watching", "lines": []}}
    ])
}

async fn new_worker(api: &Api) -> String {
    let reply = api
        .admin(Method::POST, "/workers", Some(json!({"name": "gpu-1"})))
        .await;
    assert_eq!(reply.status, StatusCode::CREATED);
    reply.json()["token"].as_str().unwrap().to_string()
}

#[tokio::test]
async fn the_admin_api_requires_the_token() {
    let api = api().await;
    let none = api
        .send(Method::GET, "/api/admin/projects", None, None, vec![])
        .await;
    assert_eq!(none.status, StatusCode::UNAUTHORIZED);
    assert_eq!(none.code(), "unauthorized");
    let wrong = api
        .send(
            Method::GET,
            "/api/admin/projects",
            Some("Bearer not-the-token"),
            None,
            vec![],
        )
        .await;
    assert_eq!(wrong.status, StatusCode::UNAUTHORIZED);
    let ok = api.admin(Method::GET, "/projects", None).await;
    assert_eq!(ok.status, StatusCode::OK);
    assert_eq!(ok.json()["projects"], json!([]));
}

#[tokio::test]
async fn health_endpoints_need_no_credentials() {
    let api = api().await;
    for path in ["/healthz", "/livez"] {
        let reply = api.send(Method::GET, path, None, None, vec![]).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}");
    }
}

#[tokio::test]
async fn a_project_goes_from_draft_to_ready_through_http() {
    let api = api().await;
    let token = new_worker(&api).await;

    let created = api
        .admin(
            Method::POST,
            "/projects",
            Some(json!({"title": "Demo", "format": "video", "scenes": scenes()})),
        )
        .await;
    assert_eq!(created.status, StatusCode::CREATED, "{:?}", created.json());
    let project = created.json();
    let id = project["id"].as_str().unwrap().to_string();
    assert_eq!(project["status"], "draft");
    assert_eq!(project["version"], 1);

    let submitted = api
        .admin(
            Method::POST,
            &format!("/projects/{id}/submit"),
            Some(json!({"version": 1})),
        )
        .await;
    assert_eq!(submitted.status, StatusCode::OK, "{:?}", submitted.json());
    assert_eq!(submitted.json()["status"], "keyframes");
    assert_eq!(submitted.json()["render"]["queue"]["queued"], 3);

    assert_eq!(api.run_worker(&token).await, ["keyframe"; 3]);

    let review = api
        .admin(Method::GET, &format!("/projects/{id}"), None)
        .await
        .json();
    assert_eq!(review["status"], "keyframes_review");
    let keyframe_url = review["render"]["scenes"][0]["keyframe"]["url"]
        .as_str()
        .expect("a keyframe preview URL");
    let fetched = api.get_url(keyframe_url).await;
    assert_eq!(fetched.status, StatusCode::OK);
    assert_eq!(fetched.body, b"fake media bytes");

    let approved = api
        .admin(
            Method::POST,
            &format!("/projects/{id}/approve-keyframes"),
            Some(json!({"version": review["version"]})),
        )
        .await;
    assert_eq!(approved.status, StatusCode::OK, "{:?}", approved.json());
    assert_eq!(approved.json()["status"], "rendering");

    assert_eq!(
        api.run_worker(&token).await,
        ["clip", "clip", "clip", "compose"]
    );
    let final_review = api
        .admin(Method::GET, &format!("/projects/{id}"), None)
        .await
        .json();
    assert_eq!(final_review["status"], "final_review");
    assert!(final_review["final_media"]["video_url"].is_string());
    assert_eq!(final_review["final_media"]["duration_s"], 3.5);

    let ready = api
        .admin(
            Method::POST,
            &format!("/projects/{id}/approve-final"),
            Some(json!({"version": final_review["version"]})),
        )
        .await;
    assert_eq!(ready.json()["status"], "ready");
    let ready = ready.json();
    let kinds: Vec<&str> = ready["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|event| event["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds.first(), Some(&"created"));
    assert_eq!(kinds.last(), Some(&"final_approved"));
}

#[tokio::test]
async fn an_idle_queue_answers_204_and_a_bad_token_401() {
    let api = api().await;
    let token = new_worker(&api).await;
    let idle = api
        .worker(
            &token,
            "/claim",
            json!({"capabilities": ["ffmpeg"], "wait_s": 0}),
        )
        .await;
    assert_eq!(idle.status, StatusCode::NO_CONTENT);

    let bad = api
        .worker(
            &format!("{}.{}", uuid::Uuid::new_v4(), "x".repeat(43)),
            "/claim",
            json!({"capabilities": [], "wait_s": 0}),
        )
        .await;
    assert_eq!(bad.status, StatusCode::UNAUTHORIZED);
    // The admin token is not a worker token.
    let wrong_scheme = api
        .send(
            Method::POST,
            "/api/worker/claim",
            Some(&format!("Bearer {ADMIN_TOKEN}")),
            Some("application/json"),
            b"{}".to_vec(),
        )
        .await;
    assert_eq!(wrong_scheme.status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn worker_errors_use_the_documented_codes() {
    let api = api().await;
    let token = new_worker(&api).await;
    let created = api
        .admin(
            Method::POST,
            "/projects",
            Some(json!({"title": "Demo", "format": "slides", "scenes": scenes()})),
        )
        .await
        .json();
    let id = created["id"].as_str().unwrap();
    api.admin(
        Method::POST,
        &format!("/projects/{id}/submit"),
        Some(json!({"version": 1})),
    )
    .await;
    let claim = api
        .worker(
            &token,
            "/claim",
            json!({"capabilities": ["comfyui", "ffmpeg", "chrome"], "wait_s": 0}),
        )
        .await
        .json();
    let task_id = claim["id"].as_str().unwrap();
    assert_eq!(claim["attempt"], 1);

    // Nothing uploaded yet.
    let key = claim["outputs"]["keyframe"]["key"].clone();
    let early = api
        .worker(
            &token,
            &format!("/tasks/{task_id}/complete"),
            json!({"outputs": {"keyframe": key}}),
        )
        .await;
    assert_eq!(early.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(early.code(), "output_missing");

    // A heartbeat extends the lease.
    let beat = api
        .worker(
            &token,
            &format!("/tasks/{task_id}/heartbeat"),
            json!({"progress": 0.5, "stage": "sampling", "stage_code": "keyframe"}),
        )
        .await;
    assert_eq!(beat.status, StatusCode::OK);
    assert!(beat.json()["lease_expires_at"].is_string());

    // Another worker does not hold the task.
    let other = new_worker(&api).await;
    let stolen = api
        .worker(
            &other,
            &format!("/tasks/{task_id}/heartbeat"),
            json!({"progress": 0.1}),
        )
        .await;
    assert_eq!(stolen.status, StatusCode::CONFLICT);
    assert_eq!(stolen.code(), "lease_lost");

    let unknown = api
        .worker(
            &token,
            &format!("/tasks/{}/heartbeat", uuid::Uuid::new_v4()),
            json!({"progress": 0.1}),
        )
        .await;
    assert_eq!(unknown.status, StatusCode::NOT_FOUND);

    let failed = api
        .worker(
            &token,
            &format!("/tasks/{task_id}/fail"),
            json!({"error": "gpu fell over", "retryable": true}),
        )
        .await;
    assert_eq!(failed.json()["requeued"], true);
}

#[tokio::test]
async fn admin_errors_use_the_documented_codes() {
    let api = api().await;
    let missing = api
        .admin(
            Method::GET,
            &format!("/projects/{}", uuid::Uuid::new_v4()),
            None,
        )
        .await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert_eq!(missing.code(), "not_found");

    let invalid = api
        .admin(
            Method::POST,
            "/projects",
            Some(json!({"title": "", "format": "video", "scenes": scenes()})),
        )
        .await;
    assert_eq!(invalid.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(invalid.code(), "validation_error");

    let malformed = api
        .send(
            Method::POST,
            "/api/admin/projects",
            Some(&format!("Bearer {ADMIN_TOKEN}")),
            Some("application/json"),
            b"{not json".to_vec(),
        )
        .await;
    assert_eq!(malformed.status, StatusCode::BAD_REQUEST);
    assert_eq!(malformed.code(), "bad_request");

    let bad_id = api.admin(Method::GET, "/projects/not-a-uuid", None).await;
    assert_eq!(bad_id.status, StatusCode::BAD_REQUEST);

    let project = api
        .admin(
            Method::POST,
            "/projects",
            Some(json!({"title": "T", "format": "video", "scenes": scenes()})),
        )
        .await
        .json();
    let id = project["id"].as_str().unwrap();
    let stale = api
        .admin(
            Method::POST,
            &format!("/projects/{id}/submit"),
            Some(json!({"version": 7})),
        )
        .await;
    assert_eq!(stale.status, StatusCode::CONFLICT);
    assert_eq!(stale.code(), "version_conflict");

    let not_yet = api
        .admin(
            Method::POST,
            &format!("/projects/{id}/approve-final"),
            Some(json!({"version": 1})),
        )
        .await;
    assert_eq!(not_yet.status, StatusCode::CONFLICT);
    assert_eq!(not_yet.code(), "invalid_state");

    let route = api.admin(Method::GET, "/nope", None).await;
    assert_eq!(route.status, StatusCode::NOT_FOUND);
    let method = api.admin(Method::DELETE, "/projects", None).await;
    assert_eq!(method.status, StatusCode::METHOD_NOT_ALLOWED);
}

#[tokio::test]
async fn signed_object_urls_cannot_be_forged() {
    let api = api().await;
    let ticket = api
        .admin(
            Method::POST,
            "/assets/upload-url",
            Some(json!({"filename": "logo.png", "content_type": "image/png",
                        "size_bytes": 16, "kind": "image"})),
        )
        .await;
    assert_eq!(ticket.status, StatusCode::CREATED, "{:?}", ticket.json());
    let url = ticket.json()["upload_url"].as_str().unwrap().to_string();
    let asset_id = ticket.json()["asset"]["id"].as_str().unwrap().to_string();

    // Wrong content type, tampered signature and tampered key are refused.
    let wrong_type = api.put_url(&url, "image/jpeg", b"0123456789abcdef").await;
    assert_eq!(wrong_type.status, StatusCode::FORBIDDEN);
    let forged = url.replacen("sig=", "sig=0", 1);
    assert_eq!(
        api.put_url(&forged, "image/png", b"0123456789abcdef")
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    let moved = url.replacen("logo.png", "other.png", 1);
    assert_eq!(
        api.put_url(&moved, "image/png", b"0123456789abcdef")
            .await
            .status,
        StatusCode::FORBIDDEN
    );

    // Completing before the upload fails, then works once the bytes landed.
    let early = api
        .admin(Method::POST, &format!("/assets/{asset_id}/complete"), None)
        .await;
    assert_eq!(early.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(early.code(), "upload_missing");
    let put = api.put_url(&url, "image/png", b"0123456789abcdef").await;
    assert_eq!(put.status, StatusCode::OK);
    let done = api
        .admin(Method::POST, &format!("/assets/{asset_id}/complete"), None)
        .await;
    assert_eq!(done.status, StatusCode::OK, "{:?}", done.json());
    assert_eq!(done.json()["status"], "ready");

    let listed = api.admin(Method::GET, "/assets", None).await.json();
    assert_eq!(listed["assets"].as_array().unwrap().len(), 1);
    let preview = listed["assets"][0]["preview_url"].as_str().unwrap();
    assert_eq!(api.get_url(preview).await.body, b"0123456789abcdef");
    assert_eq!(
        api.get_url(&preview.replacen("sig=", "sig=0", 1))
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    let deleted = api
        .admin(Method::DELETE, &format!("/assets/{asset_id}"), None)
        .await;
    assert_eq!(deleted.status, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn revoking_a_worker_over_http_locks_it_out() {
    let api = api().await;
    let created = api
        .admin(Method::POST, "/workers", Some(json!({"name": "gpu-2"})))
        .await
        .json();
    let token = created["token"].as_str().unwrap();
    let id = created["id"].as_str().unwrap();
    assert_eq!(created["state"], "offline");

    let revoked = api
        .admin(Method::POST, &format!("/workers/{id}/revoke"), None)
        .await;
    assert_eq!(revoked.status, StatusCode::OK);
    assert_eq!(revoked.json()["state"], "revoked");
    let claim = api
        .worker(
            token,
            "/claim",
            json!({"capabilities": ["ffmpeg"], "wait_s": 0}),
        )
        .await;
    assert_eq!(claim.status, StatusCode::UNAUTHORIZED);
    let listed = api.admin(Method::GET, "/workers", None).await.json();
    assert_eq!(listed["workers"][0]["state"], "revoked");
    assert!(listed["workers"][0].get("token").is_none());
}

#[tokio::test]
async fn the_attempt_fence_and_the_claim_key_work_over_http() {
    let api = api().await;
    let token = new_worker(&api).await;
    let created = api
        .admin(
            Method::POST,
            "/projects",
            Some(json!({"title": "Demo", "format": "slides", "scenes": scenes()})),
        )
        .await
        .json();
    let id = created["id"].as_str().unwrap();
    api.admin(
        Method::POST,
        &format!("/projects/{id}/submit"),
        Some(json!({"version": 1})),
    )
    .await;
    let claim_body = |key: &str| {
        json!({"capabilities": ["comfyui", "ffmpeg", "chrome"], "version": "t",
               "wait_s": 0, "state": "online", "claim_key": key})
    };

    // A retried claim (lost response) returns the same task and attempt.
    let first = api.worker(&token, "/claim", claim_body("call-1")).await;
    assert_eq!(first.status, StatusCode::OK);
    let retry = api.worker(&token, "/claim", claim_body("call-1")).await;
    assert_eq!(retry.json()["id"], first.json()["id"]);
    assert_eq!(retry.json()["attempt"], 1);
    let bad_key = api.worker(&token, "/claim", claim_body("a b")).await;
    assert_eq!(bad_key.status, StatusCode::UNPROCESSABLE_ENTITY);

    // A heartbeat that names another attempt is fenced; the right one works.
    let task_id = first.json()["id"].as_str().unwrap().to_string();
    let stale = api
        .worker(
            &token,
            &format!("/tasks/{task_id}/heartbeat"),
            json!({"progress": 0.1, "attempt": 7}),
        )
        .await;
    assert_eq!(stale.status, StatusCode::CONFLICT);
    assert_eq!(stale.code(), "lease_lost");
    let stale_fail = api
        .worker(
            &token,
            &format!("/tasks/{task_id}/fail"),
            json!({"error": "stale", "retryable": false, "attempt": 7}),
        )
        .await;
    assert_eq!(stale_fail.status, StatusCode::CONFLICT);
    let beat = api
        .worker(
            &token,
            &format!("/tasks/{task_id}/heartbeat"),
            json!({"progress": 0.1, "attempt": 1}),
        )
        .await;
    assert_eq!(beat.status, StatusCode::OK);
}
