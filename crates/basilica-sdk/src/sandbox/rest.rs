//! `/v1/sandboxes` REST methods on [`BasilicaClient`] (contract section 4).

use std::time::Duration;

use basilica_protocol::sandbox::rest::ErrorResponse as SandboxErrorResponse;
use reqwest::{RequestBuilder, Response, StatusCode};
use serde::de::DeserializeOwned;

use super::host::is_valid_sandbox_id;
use super::secret::{CreatedSandboxWire, TokenGrantWire};
use super::{
    CreateSandboxRequest, CreateTokenRequest, CreatedSandbox, DeleteSandboxesResponse,
    ListSandboxesQuery, ListSandboxesResponse, PresignRequest, PresignResponse, SandboxPhase,
    SandboxResponse, TokenGrant, IDEMPOTENCY_KEY_HEADER,
};
use crate::client::{api_error_from_status, BasilicaClient};
use crate::error::{ApiError, Result, SandboxErrorCode};

/// Largest `Idempotency-Key` the client sends.
const MAX_IDEMPOTENCY_KEY_LEN: usize = 255;

/// Map a non-success sandbox response: the sandbox error envelope when the
/// body is one, otherwise the API's generic mapping (auth middleware errors,
/// proxies).
pub(crate) fn sandbox_error(status: StatusCode, text: String) -> ApiError {
    match serde_json::from_str::<SandboxErrorResponse>(&text) {
        Ok(envelope) => match envelope.error.code {
            SandboxErrorCode::InsufficientBalance => ApiError::InsufficientBalance {
                message: envelope.error.message,
            },
            code => ApiError::Sandbox {
                status: status.as_u16(),
                code,
                message: envelope.error.message,
                request_id: envelope.error.request_id,
            },
        },
        Err(_) => api_error_from_status(status, text),
    }
}

fn check_id(id: &str) -> Result<()> {
    if is_valid_sandbox_id(id) {
        Ok(())
    } else {
        Err(ApiError::InvalidRequest {
            message: format!(
                "invalid sandbox id {id:?}: expected \"sb-\" followed by 16 lowercase hex digits"
            ),
        })
    }
}

fn check_idempotency_key(key: &str) -> Result<()> {
    let printable = key.bytes().all(|b| (0x21..=0x7e).contains(&b));
    if key.is_empty() || key.len() > MAX_IDEMPOTENCY_KEY_LEN || !printable {
        return Err(ApiError::InvalidRequest {
            message: format!(
                "Idempotency-Key must be 1..={MAX_IDEMPOTENCY_KEY_LEN} printable ASCII characters"
            ),
        });
    }
    Ok(())
}

fn list_path(query: &ListSandboxesQuery) -> String {
    let mut params = Vec::new();
    if let Some(job_id) = &query.job_id {
        params.push(format!("job_id={}", urlencoding::encode(job_id)));
    }
    if let Some(limit) = query.limit {
        params.push(format!("limit={limit}"));
    }
    if let Some(cursor) = &query.cursor {
        params.push(format!("cursor={}", urlencoding::encode(cursor)));
    }
    if params.is_empty() {
        "/v1/sandboxes".to_string()
    } else {
        format!("/v1/sandboxes?{}", params.join("&"))
    }
}

impl BasilicaClient {
    async fn sandbox_send(&self, request: RequestBuilder) -> Result<Response> {
        let request = self.apply_auth(request).await?;
        let response = request.send().await.map_err(ApiError::HttpClient)?;
        if response.status().is_success() {
            Ok(response)
        } else {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            Err(sandbox_error(status, text))
        }
    }

    async fn sandbox_json<T: DeserializeOwned>(&self, request: RequestBuilder) -> Result<T> {
        self.sandbox_send(request)
            .await?
            .json()
            .await
            .map_err(ApiError::HttpClient)
    }

    fn sandbox_url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    /// `POST /v1/sandboxes`. With `idempotency_key`, retrying the same body
    /// within 24 h returns the same sandbox instead of creating another.
    ///
    /// Creating a metered sandbox is chargeable.
    pub async fn create_sandbox(
        &self,
        request: &CreateSandboxRequest,
        idempotency_key: Option<&str>,
    ) -> Result<CreatedSandbox> {
        let mut builder = self
            .http_client
            .post(self.sandbox_url("/v1/sandboxes"))
            .json(request);
        if let Some(key) = idempotency_key {
            check_idempotency_key(key)?;
            builder = builder.header(IDEMPOTENCY_KEY_HEADER, key);
        }
        let wire: CreatedSandboxWire = self.sandbox_json(builder).await?;
        Ok(wire.into())
    }

    /// `GET /v1/sandboxes/{id}`.
    pub async fn get_sandbox(&self, id: &str) -> Result<SandboxResponse> {
        check_id(id)?;
        let builder = self
            .http_client
            .get(self.sandbox_url(&format!("/v1/sandboxes/{id}")));
        self.sandbox_json(builder).await
    }

    /// `GET /v1/sandboxes`: one page of the caller's sandboxes.
    pub async fn list_sandboxes(
        &self,
        query: &ListSandboxesQuery,
    ) -> Result<ListSandboxesResponse> {
        let builder = self.http_client.get(self.sandbox_url(&list_path(query)));
        self.sandbox_json(builder).await
    }

    /// Every page of `GET /v1/sandboxes`, optionally for one job.
    pub async fn list_all_sandboxes(&self, job_id: Option<&str>) -> Result<Vec<SandboxResponse>> {
        let mut query = ListSandboxesQuery {
            job_id: job_id.map(str::to_string),
            limit: None,
            cursor: None,
        };
        let mut all = Vec::new();
        loop {
            let page = self.list_sandboxes(&query).await?;
            all.extend(page.sandboxes);
            match page.next_cursor {
                Some(cursor) if Some(&cursor) != query.cursor.as_ref() => {
                    query.cursor = Some(cursor)
                }
                Some(_) => {
                    return Err(ApiError::Internal {
                        message: "sandbox list returned the same cursor twice".into(),
                    })
                }
                None => return Ok(all),
            }
        }
    }

    /// `DELETE /v1/sandboxes/{id}`. The API answers `202`: teardown and
    /// billing finalization continue after this returns.
    pub async fn delete_sandbox(&self, id: &str) -> Result<()> {
        check_id(id)?;
        let builder = self
            .http_client
            .delete(self.sandbox_url(&format!("/v1/sandboxes/{id}")));
        self.sandbox_send(builder).await.map(drop)
    }

    /// `DELETE /v1/sandboxes?job_id=`: delete every sandbox of the caller's
    /// job. Returns how many were deleted.
    pub async fn delete_sandboxes_by_job(&self, job_id: &str) -> Result<DeleteSandboxesResponse> {
        if job_id.is_empty() {
            return Err(ApiError::InvalidRequest {
                message: "job_id must not be empty".into(),
            });
        }
        let builder = self.http_client.delete(self.sandbox_url(&format!(
            "/v1/sandboxes?job_id={}",
            urlencoding::encode(job_id)
        )));
        self.sandbox_json(builder).await
    }

    /// `POST /v1/sandboxes/{id}/token`: mint a data-plane token.
    pub async fn create_sandbox_token(
        &self,
        id: &str,
        request: &CreateTokenRequest,
    ) -> Result<TokenGrant> {
        check_id(id)?;
        let builder = self
            .http_client
            .post(self.sandbox_url(&format!("/v1/sandboxes/{id}/token")))
            .json(request);
        let wire: TokenGrantWire = self.sandbox_json(builder).await?;
        Ok(wire.into())
    }

    /// `POST /v1/sandboxes/{id}/token/revoke`: invalidate every token issued
    /// for the sandbox so far.
    pub async fn revoke_sandbox_tokens(&self, id: &str) -> Result<()> {
        check_id(id)?;
        let builder = self
            .http_client
            .post(self.sandbox_url(&format!("/v1/sandboxes/{id}/token/revoke")));
        self.sandbox_send(builder).await.map(drop)
    }

    /// `POST /v1/sandboxes/{id}/presign`: a presigned object-store URL for a
    /// `transfer` op. The URL is a short-lived credential: pass it to the
    /// sandbox and do not log it.
    pub async fn presign_sandbox_object(
        &self,
        id: &str,
        request: &PresignRequest,
    ) -> Result<PresignResponse> {
        check_id(id)?;
        let builder = self
            .http_client
            .post(self.sandbox_url(&format!("/v1/sandboxes/{id}/presign")))
            .json(request);
        self.sandbox_json(builder).await
    }

    /// Poll `GET /v1/sandboxes/{id}` until the sandbox is `running`.
    ///
    /// Fails with [`ApiError::Conflict`] when it reaches `terminating`,
    /// `failed` or `succeeded` instead, and with [`ApiError::Timeout`] after
    /// `timeout`.
    pub async fn wait_for_sandbox_running(
        &self,
        id: &str,
        timeout: Duration,
        poll_interval: Duration,
    ) -> Result<SandboxResponse> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let sandbox = self.get_sandbox(id).await?;
            match sandbox.phase {
                SandboxPhase::Running => return Ok(sandbox),
                SandboxPhase::Terminating | SandboxPhase::Failed | SandboxPhase::Succeeded => {
                    let detail = sandbox
                        .message
                        .clone()
                        .or(sandbox.reason.clone())
                        .unwrap_or_default();
                    return Err(ApiError::Conflict {
                        message: format!(
                            "sandbox {id} is {} and will not run: {detail}",
                            super::phase_str(sandbox.phase)
                        ),
                    });
                }
                // A phase newer than this SDK is not terminal: keep polling
                // until the deadline.
                SandboxPhase::Pending | SandboxPhase::Starting | SandboxPhase::Unknown => {}
            }
            if tokio::time::Instant::now() + poll_interval > deadline {
                return Err(ApiError::Timeout);
            }
            tokio::time::sleep(poll_interval).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::{SandboxNetwork, SandboxProfile, TokenScope};
    use crate::ClientBuilder;
    use basilica_protocol::sandbox::rest::{CreateSandboxResponse, CreateTokenResponse};
    use serde_json::json;
    use wiremock::matchers::{body_json, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const ID: &str = "sb-0123456789abcdef";

    fn sandbox_json(phase: &str) -> serde_json::Value {
        json!({
            "id": ID,
            "profile": "agent",
            "phase": phase,
            "image": "ghcr.io/templar-labs/sandbox-python@sha256:abc",
            "cpu": "2",
            "memory": "4Gi",
            "ephemeral_storage": "10Gi",
            "network": "none",
            "ttl_seconds": 1800,
            "idle_timeout_seconds": 600,
            "host": format!("{ID}.sandbox.example.com"),
            "created_at": "2026-11-06T10:00:00Z",
            "expires_at": "2026-11-06T10:30:00Z"
        })
    }

    fn error_json(code: &str, message: &str) -> serde_json::Value {
        json!({"error": {"code": code, "message": message, "request_id": "req-1"}})
    }

    async fn client(server: &MockServer) -> BasilicaClient {
        ClientBuilder::default()
            .base_url(server.uri())
            .with_api_key("basilica_test")
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn create_sends_body_and_idempotency_key_and_redacts_the_token() {
        let server = MockServer::start().await;
        let mut body = sandbox_json("pending");
        body["token"] = json!("tok.en.value");
        body["token_expires_at"] = json!("2026-11-06T10:15:00Z");
        Mock::given(method("POST"))
            .and(path("/v1/sandboxes"))
            .and(header("Idempotency-Key", "job-7-rollout-3"))
            .and(header("Authorization", "Bearer basilica_test"))
            .and(body_json(json!({
                "image": "ghcr.io/templar-labs/sandbox-python@sha256:abc",
                "ttl_seconds": 600,
                "idle_timeout_seconds": null,
                "env": {"A": "1"},
                "job_id": "job-7"
            })))
            .respond_with(ResponseTemplate::new(201).set_body_json(body))
            .expect(1)
            .mount(&server)
            .await;

        let request = CreateSandboxRequest {
            image: Some("ghcr.io/templar-labs/sandbox-python@sha256:abc".into()),
            ttl_seconds: Some(600),
            idle_timeout_seconds: Some(None),
            env: Some([("A".to_string(), "1".to_string())].into()),
            job_id: Some("job-7".into()),
            ..Default::default()
        };
        let created = client(&server)
            .await
            .create_sandbox(&request, Some("job-7-rollout-3"))
            .await
            .unwrap();
        assert_eq!(created.sandbox.id, ID);
        assert_eq!(created.sandbox.phase, SandboxPhase::Pending);
        assert_eq!(created.token.expose_secret(), "tok.en.value");
        assert!(!format!("{created:?}").contains("tok.en.value"));
    }

    #[tokio::test]
    async fn create_rejects_a_bad_idempotency_key_before_sending() {
        let server = MockServer::start().await;
        let err = client(&server)
            .await
            .create_sandbox(&CreateSandboxRequest::default(), Some("has space"))
            .await
            .unwrap_err();
        assert!(matches!(err, ApiError::InvalidRequest { .. }), "{err}");
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn create_402_is_insufficient_balance() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/sandboxes"))
            .respond_with(
                ResponseTemplate::new(402)
                    .set_body_json(error_json("insufficient_balance", "balance $0.10 < $1.20")),
            )
            .mount(&server)
            .await;
        let err = client(&server)
            .await
            .create_sandbox(&CreateSandboxRequest::default(), None)
            .await
            .unwrap_err();
        match err {
            ApiError::InsufficientBalance { message } => {
                assert_eq!(message, "balance $0.10 < $1.20")
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn error_envelope_codes_are_typed() {
        let server = MockServer::start().await;
        for (status, code, expected) in [
            (400, "image_not_allowed", SandboxErrorCode::ImageNotAllowed),
            (
                404,
                "sandboxes_disabled",
                SandboxErrorCode::SandboxesDisabled,
            ),
            (429, "quota_exceeded", SandboxErrorCode::QuotaExceeded),
            (
                503,
                "sandbox_cluster_unavailable",
                SandboxErrorCode::SandboxClusterUnavailable,
            ),
            (418, "brand_new_code", SandboxErrorCode::Unknown),
        ] {
            server.reset().await;
            Mock::given(method("GET"))
                .and(path(format!("/v1/sandboxes/{ID}")))
                .respond_with(ResponseTemplate::new(status).set_body_json(error_json(code, "m")))
                .mount(&server)
                .await;
            let err = client(&server).await.get_sandbox(ID).await.unwrap_err();
            match &err {
                ApiError::Sandbox {
                    status: s,
                    code: c,
                    message,
                    request_id,
                } => {
                    assert_eq!(*s, status);
                    assert_eq!(*c, expected);
                    assert_eq!(message, "m");
                    assert_eq!(request_id, "req-1");
                }
                other => panic!("unexpected {other:?}"),
            }
            assert_eq!(
                err.is_retryable(),
                matches!(
                    expected,
                    SandboxErrorCode::SandboxClusterUnavailable | SandboxErrorCode::RateLimited
                )
            );
        }
    }

    #[tokio::test]
    async fn non_envelope_errors_use_the_generic_mapping() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(format!("/v1/sandboxes/{ID}")))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({
                "error": {"code": "BASILICA_API_AUTH_MISSING", "message": "no token",
                          "timestamp": "2026-11-06T10:00:00Z", "retryable": false}
            })))
            .mount(&server)
            .await;
        let err = client(&server).await.get_sandbox(ID).await.unwrap_err();
        assert!(
            matches!(err, ApiError::MissingAuthentication { .. }),
            "{err}"
        );
    }

    #[tokio::test]
    async fn invalid_ids_never_reach_the_network() {
        let server = MockServer::start().await;
        let c = client(&server).await;
        for bad in ["../admin", "sb-XYZ", "sb-0123456789abcdef/token"] {
            assert!(matches!(
                c.get_sandbox(bad).await,
                Err(ApiError::InvalidRequest { .. })
            ));
            assert!(matches!(
                c.delete_sandbox(bad).await,
                Err(ApiError::InvalidRequest { .. })
            ));
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn list_is_an_object_and_pages_follow_the_cursor() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/sandboxes"))
            .and(query_param("job_id", "job 7"))
            .and(query_param("cursor", "c1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "sandboxes": [sandbox_json("running")]
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/sandboxes"))
            .and(query_param("job_id", "job 7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "sandboxes": [sandbox_json("pending")],
                "next_cursor": "c1"
            })))
            .mount(&server)
            .await;
        let all = client(&server)
            .await
            .list_all_sandboxes(Some("job 7"))
            .await
            .unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].phase, SandboxPhase::Pending);
        assert_eq!(all[1].phase, SandboxPhase::Running);
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests[0].url.query(), Some("job_id=job%207"));
    }

    #[tokio::test]
    async fn delete_and_delete_by_job() {
        let server = MockServer::start().await;
        Mock::given(method("DELETE"))
            .and(path(format!("/v1/sandboxes/{ID}")))
            .respond_with(ResponseTemplate::new(202))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path("/v1/sandboxes"))
            .and(query_param("job_id", "job-7"))
            .respond_with(ResponseTemplate::new(202).set_body_json(json!({"deleted": 12})))
            .expect(1)
            .mount(&server)
            .await;
        let c = client(&server).await;
        c.delete_sandbox(ID).await.unwrap();
        assert_eq!(
            c.delete_sandboxes_by_job("job-7").await.unwrap().deleted,
            12
        );
    }

    #[tokio::test]
    async fn token_revoke_and_presign() {
        let server = MockServer::start().await;
        let token = CreateTokenResponse {
            token: "secret.jws.value".into(),
            expires_at: "2026-11-06T10:15:00Z".parse().unwrap(),
            host: format!("{ID}.sandbox.example.com"),
        };
        Mock::given(method("POST"))
            .and(path(format!("/v1/sandboxes/{ID}/token")))
            .and(body_json(
                json!({"scopes": ["exec", "fs:read"], "ttl_seconds": 300}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(&token))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(format!("/v1/sandboxes/{ID}/token/revoke")))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(format!("/v1/sandboxes/{ID}/presign")))
            .and(body_json(
                json!({"direction": "upload", "key": "out/result.tar"}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "url": "https://r2.example/o?X-Amz-Signature=s",
                "method": "PUT",
                "headers": {"content-type": "application/octet-stream"},
                "expires_at": "2026-11-06T10:15:00Z"
            })))
            .mount(&server)
            .await;
        let c = client(&server).await;
        let grant = c
            .create_sandbox_token(
                ID,
                &CreateTokenRequest {
                    scopes: Some(vec![TokenScope::Exec, TokenScope::FsRead]),
                    ttl_seconds: Some(300),
                },
            )
            .await
            .unwrap();
        assert_eq!(grant.token.expose_secret(), "secret.jws.value");
        assert_eq!(grant.host, token.host);
        c.revoke_sandbox_tokens(ID).await.unwrap();
        let presigned = c
            .presign_sandbox_object(
                ID,
                &PresignRequest {
                    direction: super::super::PresignDirection::Upload,
                    key: "out/result.tar".into(),
                    content_length: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(presigned.method, "PUT");
    }

    #[tokio::test]
    async fn wait_for_running_and_terminal_phases() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(format!("/v1/sandboxes/{ID}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(sandbox_json("starting")))
            .up_to_n_times(2)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v1/sandboxes/{ID}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(sandbox_json("running")))
            .mount(&server)
            .await;
        let c = client(&server).await;
        let running = c
            .wait_for_sandbox_running(ID, Duration::from_secs(5), Duration::from_millis(10))
            .await
            .unwrap();
        assert_eq!(running.phase, SandboxPhase::Running);

        server.reset().await;
        let mut failed = sandbox_json("failed");
        failed["reason"] = json!("ImagePullBackOff");
        Mock::given(method("GET"))
            .and(path(format!("/v1/sandboxes/{ID}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(failed))
            .mount(&server)
            .await;
        let err = c
            .wait_for_sandbox_running(ID, Duration::from_secs(5), Duration::from_millis(10))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("ImagePullBackOff"), "{err}");
    }

    #[test]
    fn golden_create_request_and_response_shapes() {
        // The SDK sends protocol DTOs unchanged; pin the JSON it produces.
        let request = CreateSandboxRequest {
            profile: Some(SandboxProfile::Agent),
            network: Some(SandboxNetwork::None),
            cpu: Some("2".into()),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_string(&request).unwrap(),
            r#"{"profile":"agent","cpu":"2","network":"none"}"#
        );
        let response: SandboxResponse = serde_json::from_value(sandbox_json("running")).unwrap();
        let created = CreateSandboxResponse {
            sandbox: response,
            token: "t".into(),
            token_expires_at: "2026-11-06T10:15:00Z".parse().unwrap(),
        };
        let value = serde_json::to_value(&created).unwrap();
        assert_eq!(value["id"], ID);
        assert_eq!(value["token"], "t");
        assert_eq!(value["phase"], "running");
    }
}
