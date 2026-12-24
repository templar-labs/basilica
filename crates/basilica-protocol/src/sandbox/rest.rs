//! REST API v1 DTOs for `/v1/sandboxes` (contract section 4).
//!
//! Routes (served by basilica-api):
//!
//! | Method and path | Body | Response |
//! |---|---|---|
//! | `POST /v1/sandboxes` | [`CreateSandboxRequest`] (+ optional [`IDEMPOTENCY_KEY_HEADER`]) | `201` [`CreateSandboxResponse`] |
//! | `GET /v1/sandboxes/{id}` | | [`SandboxResponse`] |
//! | `GET /v1/sandboxes` | query [`ListSandboxesQuery`] | [`ListSandboxesResponse`] |
//! | `DELETE /v1/sandboxes/{id}` | | `202` |
//! | `DELETE /v1/sandboxes?job_id=` | query [`DeleteSandboxesQuery`] | `202` [`DeleteSandboxesResponse`] |
//! | `POST /v1/sandboxes/{id}/token` | [`CreateTokenRequest`] | [`CreateTokenResponse`] |
//! | `POST /v1/sandboxes/{id}/token/revoke` | | `204` |
//! | `POST /v1/sandboxes/{id}/presign` | [`PresignRequest`] | [`PresignResponse`] |
//!
//! Every error on these routes uses [`ErrorResponse`].

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Deserializer, Serialize};

use super::token::TokenScope;
pub use super::wire::TransferDirection as PresignDirection;

/// Optional request header: the same key with the same body within
/// [`IDEMPOTENCY_WINDOW_SECONDS`] returns the same sandbox.
pub const IDEMPOTENCY_KEY_HEADER: &str = "Idempotency-Key";
/// How long an `Idempotency-Key` is remembered.
pub const IDEMPOTENCY_WINDOW_SECONDS: u64 = 24 * 60 * 60;
/// Maximum `ttl_seconds` for `POST /v1/sandboxes/{id}/token`.
pub const MAX_TOKEN_REQUEST_TTL_SECONDS: u32 = 900;
/// Maximum lifetime of a presigned URL.
pub const MAX_PRESIGN_TTL_SECONDS: u32 = 900;
/// Maximum number of user environment variables.
pub const ENV_MAX_VARS: usize = 64;
/// Maximum total size of user environment variables (names plus values).
pub const ENV_MAX_TOTAL_BYTES: usize = 32 * 1024;
/// Environment variable name prefixes the API rejects with `400`.
pub const ENV_BLOCKED_PREFIXES: &[&str] = &[
    "EXEC_",
    "R2_",
    "SANDBOX_",
    "AWS_",
    "KUBERNETES_",
    "BASILICA_",
    // Templar names of the platform's own settings (the rename reads
    // `TPLR_*` before `BASILICA_*`), reserved the same way.
    "TPLR_",
];
/// Environment variable names the API rejects with `400`.
pub const ENV_BLOCKED_NAMES: &[&str] =
    &["PATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "HOME", "RUST_LOG"];

/// Whether the API must reject a user environment variable called `name`.
pub fn env_name_blocked(name: &str) -> bool {
    ENV_BLOCKED_NAMES.contains(&name) || ENV_BLOCKED_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Sandbox profile (contract section 9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub enum SandboxProfile {
    /// Profile A: interactive agent sandboxes. The default.
    #[default]
    Agent,
    /// Profile B: internal RL rollouts and graders.
    Rl,
}

impl SandboxProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            SandboxProfile::Agent => "agent",
            SandboxProfile::Rl => "rl",
        }
    }
}

impl std::fmt::Display for SandboxProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Egress profile (OD-9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub enum SandboxNetwork {
    /// No egress at all, not even DNS. The default.
    #[default]
    None,
    /// Package mirror endpoints only, plus cluster DNS.
    Mirror,
    /// TCP 80/443 to public addresses, plus cluster DNS.
    Internet,
}

impl SandboxNetwork {
    pub fn as_str(self) -> &'static str {
        match self {
            SandboxNetwork::None => "none",
            SandboxNetwork::Mirror => "mirror",
            SandboxNetwork::Internet => "internet",
        }
    }
}

impl std::fmt::Display for SandboxNetwork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Sandbox lifecycle phase as the REST API reports it.
///
/// The CRD carries the same phases in Kubernetes PascalCase
/// (`status.phase: Running`); the REST form is snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub enum SandboxPhase {
    Pending,
    Starting,
    Running,
    Terminating,
    Failed,
    Succeeded,
    /// A phase this client does not know yet. Never sent by a server; treat
    /// it as not terminal and keep polling.
    #[serde(other)]
    Unknown,
}

impl SandboxPhase {
    /// `Failed` and `Succeeded` never change again.
    pub fn is_terminal(self) -> bool {
        matches!(self, SandboxPhase::Failed | SandboxPhase::Succeeded)
    }
}

/// Deserialize a field that distinguishes "absent" (`None`) from an explicit
/// `null` (`Some(None)`). Use with `#[serde(default)]`.
fn absent_or_nullable<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// `POST /v1/sandboxes` body. Every field is optional; the API applies the
/// profile defaults (contract section 9) to anything absent.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct CreateSandboxRequest {
    /// `agent` when absent. `rl` requires an internal-trust caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<SandboxProfile>,
    /// Defaults to the configured default allowlisted image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Kubernetes quantity, for example `"2"` or `"500m"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu: Option<String>,
    /// Kubernetes quantity, for example `"4Gi"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<String>,
    /// Kubernetes quantity, for example `"10Gi"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ephemeral_storage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u32>,
    /// Absent: the profile default. `null`: idle teardown disabled. A number:
    /// that many seconds (agent profile only; `rl` rejects a number).
    #[serde(
        default,
        deserialize_with = "absent_or_nullable",
        skip_serializing_if = "Option::is_none"
    )]
    #[cfg_attr(feature = "utoipa", schema(value_type = Option<u32>, nullable))]
    pub idle_timeout_seconds: Option<Option<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network: Option<SandboxNetwork>,
    /// Checked against [`env_name_blocked`], [`ENV_MAX_VARS`] and
    /// [`ENV_MAX_TOTAL_BYTES`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env: Option<BTreeMap<String, String>>,
    /// Groups sandboxes for listing, bulk delete and per-job quota.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
}

/// One sandbox, as every sandbox route returns it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct SandboxResponse {
    /// `sb-` + 16 lowercase hex.
    pub id: String,
    pub profile: SandboxProfile,
    pub phase: SandboxPhase,
    pub image: String,
    pub cpu: String,
    pub memory: String,
    pub ephemeral_storage: String,
    pub network: SandboxNetwork,
    pub ttl_seconds: u32,
    /// Absent when idle teardown is disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_seconds: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// `<id>.<sandbox_domain>`.
    pub host: String,
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<DateTime<Utc>>,
    pub expires_at: DateTime<Utc>,
    /// Machine-readable reason for the current phase (for example why it failed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// `201` body of `POST /v1/sandboxes`: the sandbox plus a convenience token
/// carrying every scope. `Debug` never prints the token.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct CreateSandboxResponse {
    #[serde(flatten)]
    pub sandbox: SandboxResponse,
    pub token: String,
    pub token_expires_at: DateTime<Utc>,
}

impl std::fmt::Debug for CreateSandboxResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CreateSandboxResponse")
            .field("sandbox", &self.sandbox)
            .field("token", &"<redacted>")
            .field("token_expires_at", &self.token_expires_at)
            .finish()
    }
}

/// Query of `GET /v1/sandboxes`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::IntoParams))]
pub struct ListSandboxesQuery {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
    /// Opaque; the `next_cursor` of the previous page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
}

/// `200` body of `GET /v1/sandboxes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct ListSandboxesResponse {
    pub sandboxes: Vec<SandboxResponse>,
    /// Absent on the last page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

/// Query of `DELETE /v1/sandboxes`. `job_id` is required: there is no
/// "delete everything" form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::IntoParams))]
pub struct DeleteSandboxesQuery {
    pub job_id: String,
}

/// `202` body of `DELETE /v1/sandboxes?job_id=`. Counts only the caller's
/// sandboxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct DeleteSandboxesResponse {
    pub deleted: u32,
}

/// `POST /v1/sandboxes/{id}/token` body.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct CreateTokenRequest {
    /// Every scope when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scopes: Option<Vec<TokenScope>>,
    /// At most [`MAX_TOKEN_REQUEST_TTL_SECONDS`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u32>,
}

/// `200` body of `POST /v1/sandboxes/{id}/token`. `Debug` never prints the
/// token.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct CreateTokenResponse {
    pub token: String,
    pub expires_at: DateTime<Utc>,
    /// `<id>.<sandbox_domain>`; connect to `wss://<host>/v1/ws`.
    pub host: String,
}

impl std::fmt::Debug for CreateTokenResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CreateTokenResponse")
            .field("token", &"<redacted>")
            .field("expires_at", &self.expires_at)
            .field("host", &self.host)
            .finish()
    }
}

/// `POST /v1/sandboxes/{id}/presign` body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct PresignRequest {
    pub direction: PresignDirection,
    /// Relative object key; the API prefixes `tenants/<user>/sandboxes/`.
    pub key: String,
    /// Required by some stores for uploads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_length: Option<u64>,
}

/// `200` body of `POST /v1/sandboxes/{id}/presign`. Pass `url`, `method` and
/// `headers` unchanged to a wire `transfer` op.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct PresignResponse {
    pub url: String,
    pub method: String,
    pub headers: BTreeMap<String, String>,
    pub expires_at: DateTime<Utc>,
}

/// Error code in [`ErrorBody::code`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub enum ErrorCode {
    InvalidRequest,
    ImageNotAllowed,
    QuotaExceeded,
    RateLimited,
    InsufficientBalance,
    NotFound,
    Forbidden,
    Conflict,
    SandboxClusterUnavailable,
    /// Billing could not be reached; creates fail closed. Retry later.
    BillingUnavailable,
    /// The sandbox feature is disabled on this API deployment.
    SandboxesDisabled,
    /// Router: sandbox token missing, invalid or revoked.
    Unauthorized,
    /// Router: sandbox token past `exp`; mint a new one.
    TokenExpired,
    Internal,
    /// A code this client does not know yet. Never sent by a server.
    #[serde(other)]
    Unknown,
}

impl ErrorCode {
    /// The HTTP status a server sends with this code.
    pub fn http_status(self) -> u16 {
        match self {
            ErrorCode::InvalidRequest | ErrorCode::ImageNotAllowed => 400,
            ErrorCode::Unauthorized | ErrorCode::TokenExpired => 401,
            ErrorCode::InsufficientBalance => 402,
            ErrorCode::Forbidden => 403,
            ErrorCode::NotFound | ErrorCode::SandboxesDisabled => 404,
            ErrorCode::Conflict => 409,
            ErrorCode::QuotaExceeded | ErrorCode::RateLimited => 429,
            ErrorCode::SandboxClusterUnavailable | ErrorCode::BillingUnavailable => 503,
            ErrorCode::Internal | ErrorCode::Unknown => 500,
        }
    }
}

/// The `error` object of [`ErrorResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct ErrorBody {
    pub code: ErrorCode,
    pub message: String,
    pub request_id: String,
}

/// Error envelope for every sandbox route:
/// `{"error":{"code":"…","message":"…","request_id":"…"}}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

impl ErrorResponse {
    pub fn new(code: ErrorCode, message: impl Into<String>, request_id: impl Into<String>) -> Self {
        Self {
            error: ErrorBody {
                code,
                message: message.into(),
                request_id: request_id.into(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn golden<T>(value: &T, json: &str)
    where
        T: Serialize + for<'de> Deserialize<'de> + PartialEq + std::fmt::Debug,
    {
        assert_eq!(serde_json::to_string(value).unwrap(), json, "serialize");
        assert_eq!(
            &serde_json::from_str::<T>(json).unwrap(),
            value,
            "deserialize"
        );
    }

    fn ts(secs: i64) -> DateTime<Utc> {
        Utc.timestamp_opt(secs, 0).unwrap()
    }

    fn sandbox() -> SandboxResponse {
        SandboxResponse {
            id: "sb-0123456789abcdef".into(),
            profile: SandboxProfile::Agent,
            phase: SandboxPhase::Running,
            image: "ghcr.io/templar-labs/sandbox-python@sha256:abc".into(),
            cpu: "2".into(),
            memory: "4Gi".into(),
            ephemeral_storage: "10Gi".into(),
            network: SandboxNetwork::None,
            ttl_seconds: 1800,
            idle_timeout_seconds: Some(600),
            job_id: None,
            host: "sb-0123456789abcdef.basilica-sandbox.net".into(),
            created_at: ts(1_700_000_000),
            started_at: Some(ts(1_700_000_005)),
            expires_at: ts(1_700_001_800),
            reason: None,
            message: None,
        }
    }

    const SANDBOX_JSON: &str = concat!(
        r#"{"id":"sb-0123456789abcdef","profile":"agent","phase":"running","#,
        r#""image":"ghcr.io/templar-labs/sandbox-python@sha256:abc","cpu":"2","memory":"4Gi","#,
        r#""ephemeral_storage":"10Gi","network":"none","ttl_seconds":1800,"#,
        r#""idle_timeout_seconds":600,"host":"sb-0123456789abcdef.basilica-sandbox.net","#,
        r#""created_at":"2023-11-14T22:13:20Z","started_at":"2023-11-14T22:13:25Z","#,
        r#""expires_at":"2023-11-14T22:43:20Z"}"#
    );

    #[test]
    fn enums_are_snake_case() {
        golden(&SandboxProfile::Agent, r#""agent""#);
        golden(&SandboxProfile::Rl, r#""rl""#);
        golden(&SandboxNetwork::None, r#""none""#);
        golden(&SandboxNetwork::Mirror, r#""mirror""#);
        golden(&SandboxNetwork::Internet, r#""internet""#);
        for (phase, s) in [
            (SandboxPhase::Pending, "pending"),
            (SandboxPhase::Starting, "starting"),
            (SandboxPhase::Running, "running"),
            (SandboxPhase::Terminating, "terminating"),
            (SandboxPhase::Failed, "failed"),
            (SandboxPhase::Succeeded, "succeeded"),
        ] {
            golden(&phase, &format!("\"{s}\""));
        }
        assert_eq!(SandboxProfile::default(), SandboxProfile::Agent);
        assert_eq!(SandboxNetwork::default(), SandboxNetwork::None);
        assert!(serde_json::from_str::<SandboxNetwork>(r#""mirrors""#).is_err());
    }

    #[test]
    fn create_request_empty_body_is_all_defaults() {
        golden(&CreateSandboxRequest::default(), "{}");
    }

    #[test]
    fn create_request_full_golden() {
        let req = CreateSandboxRequest {
            profile: Some(SandboxProfile::Rl),
            image: Some("registry.example/task@sha256:abc".into()),
            cpu: Some("1".into()),
            memory: Some("2Gi".into()),
            ephemeral_storage: Some("5Gi".into()),
            ttl_seconds: Some(3600),
            idle_timeout_seconds: Some(Some(300)),
            network: Some(SandboxNetwork::Mirror),
            env: Some(BTreeMap::from([("FOO".into(), "bar".into())])),
            job_id: Some("job-1".into()),
        };
        golden(
            &req,
            concat!(
                r#"{"profile":"rl","image":"registry.example/task@sha256:abc","cpu":"1","#,
                r#""memory":"2Gi","ephemeral_storage":"5Gi","ttl_seconds":3600,"#,
                r#""idle_timeout_seconds":300,"network":"mirror","env":{"FOO":"bar"},"#,
                r#""job_id":"job-1"}"#
            ),
        );
    }

    #[test]
    fn create_request_idle_timeout_distinguishes_absent_null_and_value() {
        let absent: CreateSandboxRequest = serde_json::from_str("{}").unwrap();
        assert_eq!(absent.idle_timeout_seconds, None);
        let null: CreateSandboxRequest =
            serde_json::from_str(r#"{"idle_timeout_seconds":null}"#).unwrap();
        assert_eq!(null.idle_timeout_seconds, Some(None));
        let value: CreateSandboxRequest =
            serde_json::from_str(r#"{"idle_timeout_seconds":60}"#).unwrap();
        assert_eq!(value.idle_timeout_seconds, Some(Some(60)));
        golden(&null, r#"{"idle_timeout_seconds":null}"#);
    }

    #[test]
    fn sandbox_response_golden_omits_absent_optionals() {
        golden(&sandbox(), SANDBOX_JSON);
    }

    #[test]
    fn sandbox_response_with_every_optional() {
        let mut s = sandbox();
        s.phase = SandboxPhase::Failed;
        s.idle_timeout_seconds = None;
        s.job_id = Some("job-1".into());
        s.reason = Some("ImagePullFailed".into());
        s.message = Some("back-off pulling image".into());
        let json = serde_json::to_value(&s).unwrap();
        assert_eq!(json["phase"], "failed");
        assert!(json.get("idle_timeout_seconds").is_none());
        assert_eq!(json["job_id"], "job-1");
        assert_eq!(json["reason"], "ImagePullFailed");
        assert_eq!(json["message"], "back-off pulling image");
        let back: SandboxResponse = serde_json::from_value(json).unwrap();
        assert_eq!(back, s);
    }

    #[test]
    fn create_response_flattens_the_sandbox() {
        let resp = CreateSandboxResponse {
            sandbox: sandbox(),
            token: "h.p.s".into(),
            token_expires_at: ts(1_700_000_900),
        };
        let expected = format!(
            "{},\"token\":\"h.p.s\",\"token_expires_at\":\"2023-11-14T22:28:20Z\"}}",
            SANDBOX_JSON.strip_suffix('}').unwrap()
        );
        golden(&resp, &expected);
    }

    #[test]
    fn list_golden() {
        golden(
            &ListSandboxesQuery {
                job_id: Some("j".into()),
                limit: Some(50),
                cursor: None,
            },
            r#"{"job_id":"j","limit":50}"#,
        );
        golden(
            &ListSandboxesResponse {
                sandboxes: vec![],
                next_cursor: Some("c2".into()),
            },
            r#"{"sandboxes":[],"next_cursor":"c2"}"#,
        );
        golden(
            &ListSandboxesResponse {
                sandboxes: vec![],
                next_cursor: None,
            },
            r#"{"sandboxes":[]}"#,
        );
    }

    #[test]
    fn delete_golden() {
        golden(
            &DeleteSandboxesQuery { job_id: "j".into() },
            r#"{"job_id":"j"}"#,
        );
        assert!(serde_json::from_str::<DeleteSandboxesQuery>("{}").is_err());
        golden(&DeleteSandboxesResponse { deleted: 3 }, r#"{"deleted":3}"#);
    }

    #[test]
    fn token_golden() {
        golden(&CreateTokenRequest::default(), "{}");
        golden(
            &CreateTokenRequest {
                scopes: Some(vec![TokenScope::Exec, TokenScope::Transfer]),
                ttl_seconds: Some(900),
            },
            r#"{"scopes":["exec","transfer"],"ttl_seconds":900}"#,
        );
        golden(
            &CreateTokenResponse {
                token: "h.p.s".into(),
                expires_at: ts(1_700_000_900),
                host: "sb-0123456789abcdef.basilica-sandbox.net".into(),
            },
            concat!(
                r#"{"token":"h.p.s","expires_at":"2023-11-14T22:28:20Z","#,
                r#""host":"sb-0123456789abcdef.basilica-sandbox.net"}"#
            ),
        );
    }

    #[test]
    fn presign_golden() {
        golden(
            &PresignRequest {
                direction: PresignDirection::Upload,
                key: "out/result.tar".into(),
                content_length: Some(1024),
            },
            r#"{"direction":"upload","key":"out/result.tar","content_length":1024}"#,
        );
        golden(
            &PresignRequest {
                direction: PresignDirection::Download,
                key: "in/data.bin".into(),
                content_length: None,
            },
            r#"{"direction":"download","key":"in/data.bin"}"#,
        );
        golden(
            &PresignResponse {
                url: "https://r2.example/obj?sig=x".into(),
                method: "PUT".into(),
                headers: BTreeMap::from([("content-length".into(), "1024".into())]),
                expires_at: ts(1_700_000_900),
            },
            concat!(
                r#"{"url":"https://r2.example/obj?sig=x","method":"PUT","#,
                r#""headers":{"content-length":"1024"},"expires_at":"2023-11-14T22:28:20Z"}"#
            ),
        );
    }

    #[test]
    fn error_envelope_golden() {
        golden(
            &ErrorResponse::new(ErrorCode::InsufficientBalance, "top up", "req-1"),
            r#"{"error":{"code":"insufficient_balance","message":"top up","request_id":"req-1"}}"#,
        );
        for (code, s, status) in [
            (ErrorCode::InvalidRequest, "invalid_request", 400),
            (ErrorCode::ImageNotAllowed, "image_not_allowed", 400),
            (ErrorCode::QuotaExceeded, "quota_exceeded", 429),
            (ErrorCode::RateLimited, "rate_limited", 429),
            (ErrorCode::InsufficientBalance, "insufficient_balance", 402),
            (ErrorCode::NotFound, "not_found", 404),
            (ErrorCode::Forbidden, "forbidden", 403),
            (ErrorCode::Conflict, "conflict", 409),
            (
                ErrorCode::SandboxClusterUnavailable,
                "sandbox_cluster_unavailable",
                503,
            ),
            (ErrorCode::BillingUnavailable, "billing_unavailable", 503),
            (ErrorCode::SandboxesDisabled, "sandboxes_disabled", 404),
            (ErrorCode::Unauthorized, "unauthorized", 401),
            (ErrorCode::TokenExpired, "token_expired", 401),
            (ErrorCode::Internal, "internal", 500),
        ] {
            golden(&code, &format!("\"{s}\""));
            assert_eq!(code.http_status(), status, "{s}");
        }
        let unknown: ErrorCode = serde_json::from_str(r#""brand_new_code""#).unwrap();
        assert_eq!(unknown, ErrorCode::Unknown);
    }

    #[test]
    fn unknown_phase_is_not_terminal() {
        let phase: SandboxPhase = serde_json::from_str(r#""hibernating""#).unwrap();
        assert_eq!(phase, SandboxPhase::Unknown);
        assert!(!phase.is_terminal());
    }

    #[test]
    fn token_responses_redact_debug() {
        let token = CreateTokenResponse {
            token: "secret-token-value".into(),
            expires_at: ts(1_700_000_000),
            host: "sb-0123456789abcdef.basilica-sandbox.net".into(),
        };
        let printed = format!("{token:?}");
        assert!(!printed.contains("secret-token-value"), "{printed}");
        assert!(printed.contains("<redacted>"));
        let created = CreateSandboxResponse {
            sandbox: sandbox(),
            token: "secret-token-value".into(),
            token_expires_at: ts(1_700_000_000),
        };
        let printed = format!("{created:?}");
        assert!(!printed.contains("secret-token-value"), "{printed}");
    }

    #[test]
    fn env_blocklist() {
        for blocked in [
            "PATH",
            "HOME",
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "EXEC_AGENT_ADDR",
            "R2_SECRET",
            "SANDBOX_ID",
            "AWS_ACCESS_KEY_ID",
            "KUBERNETES_SERVICE_HOST",
            "BASILICA_EXEC_AGENT_CONFIG_PATH",
            "TPLR_EXEC_AGENT_CONFIG_PATH",
            "TPLR_ANYTHING",
            // The agent shares this container's environment with user code
            // and reads RUST_LOG from it, so a tenant could otherwise set its
            // log level: RUST_LOG=off hides the reason a reauth was refused.
            "RUST_LOG",
        ] {
            assert!(env_name_blocked(blocked), "{blocked}");
        }
        for allowed in [
            "FOO",
            "PYTHONPATH",
            "path",
            "MY_PATH",
            "HOMEDIR",
            "MY_TPLR_X",
        ] {
            assert!(!env_name_blocked(allowed), "{allowed}");
        }
    }
}
