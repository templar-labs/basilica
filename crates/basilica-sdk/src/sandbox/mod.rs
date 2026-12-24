//! Sandboxes (beta): short-lived, isolated containers for agents and RL
//! rollouts.
//!
//! Two planes, one contract (`basilica_protocol::sandbox`):
//!
//! - **Control plane (REST, `basilica-api`).** Create, inspect, list and
//!   delete sandboxes, mint data-plane tokens and presign object-store
//!   transfers. These are methods on [`TemplarClient`](crate::TemplarClient):
//!   [`create_sandbox`](crate::TemplarClient::create_sandbox),
//!   [`get_sandbox`](crate::TemplarClient::get_sandbox),
//!   [`list_sandboxes`](crate::TemplarClient::list_sandboxes),
//!   [`delete_sandbox`](crate::TemplarClient::delete_sandbox),
//!   [`delete_sandboxes_by_job`](crate::TemplarClient::delete_sandboxes_by_job),
//!   [`create_sandbox_token`](crate::TemplarClient::create_sandbox_token),
//!   [`revoke_sandbox_tokens`](crate::TemplarClient::revoke_sandbox_tokens) and
//!   [`presign_sandbox_object`](crate::TemplarClient::presign_sandbox_object).
//! - **Data plane (WebSocket, feature `sandbox`).** [`SandboxSession`] speaks
//!   protocol v1 (`tplr.sandbox.v1`, originally `basilica.sandbox.v1`) to
//!   `wss://<id>.<sandbox_domain>/v1/ws`: streaming exec with stdin and
//!   signals, file operations, presigned transfers, keepalive, and token
//!   renewal before expiry (in band, on the open connection).
//!
//! Security properties the session enforces:
//!
//! - The token travels only in `Sec-WebSocket-Protocol`
//!   (`tplr.sandbox.v1, basilica.sandbox.v1, bearer.<token>`), never in a
//!   URL.
//! - Before any credential is sent, the host must be exactly
//!   `<sandbox id>.<configured sandbox domain>`; a host from anywhere else
//!   is refused ([`validate_sandbox_host`]).
//! - TLS certificates are always verified. Plain `ws://` exists only for a
//!   loopback test endpoint that a caller must request explicitly.
//! - Tokens are held in [`SandboxToken`], whose `Debug` output is redacted and
//!   whose memory is zeroized on drop.
//!
//! Limits a caller must plan for:
//!
//! - **One exec lives on one connection.** A data-plane token lives at most
//!   [`MAX_TOKEN_REQUEST_TTL_SECONDS`] (900 s) and the server closes its
//!   connection [`EXPIRED_CONNECTION_GRACE_SECONDS`] (60 s) after expiry
//!   unless a fresh token is presented in band (`reauth`). A session created
//!   with [`SandboxSession::connect`] mints and presents one before every
//!   expiry, so its execs may run past [`MAX_EXEC_TIMEOUT_SECONDS`] (up to the
//!   sandbox TTL) on a server that supports `reauth`; if renewal fails
//!   (control plane unreachable, tokens revoked) the connection still closes
//!   at expiry and running execs end with [`SandboxError::Disconnected`]. A
//!   session built from a fixed token ([`SandboxSession::connect_with_grant`])
//!   cannot renew it: [`SandboxSession::exec`] refuses a `timeout_s` above
//!   [`MAX_EXEC_TIMEOUT_SECONDS`] (960 s) and, like any session on a server
//!   without `reauth`, shortens timeouts to the time left on the connection;
//!   run longer work detached (`nohup cmd > /tmp/out 2>&1 &`) and poll for
//!   its result.
//! - **Keep [`SENSITIVE_LOG_TARGETS`] out of your logs.** At `trace` level
//!   `tungstenite` logs the WebSocket upgrade request, which carries the
//!   token in `Sec-WebSocket-Protocol`. An application that installs a
//!   `tracing` subscriber should switch these targets off whatever
//!   `RUST_LOG` says, for example with
//!   `EnvFilter::from_default_env().add_directive("tungstenite=off".parse()?)`.
//!
//! Protocol versioning: the session offers both names of v1,
//! `tplr.sandbox.v1` then `basilica.sandbox.v1`, accepts a server that
//! selects either (a server built before the Templar name selects the
//! original one), and refuses a server that selects anything else. Within
//! v1, changes are additive only: clients ignore unknown fields and unknown
//! event types, and map unknown error codes to `unknown`. A breaking change
//! needs a new subprotocol (`tplr.sandbox.v2`), offered alongside v1 for a
//! deprecation window.

mod host;
mod rest;
mod secret;
#[cfg(feature = "sandbox")]
mod session;

pub use host::{
    is_valid_sandbox_id, normalize_sandbox_domain, validate_sandbox_host, SandboxHostError,
};
pub use secret::{CreatedSandbox, SandboxToken, TokenGrant};
#[cfg(feature = "sandbox")]
pub use session::{
    CloseInfo, ExecController, ExecEvent, ExecHandle, ExecOutput, SandboxError, SandboxSession,
    SessionOptions, DEFAULT_FILE_CHUNK_BYTES,
};

pub use basilica_protocol::sandbox::rest::{
    env_name_blocked, CreateSandboxRequest, CreateTokenRequest, DeleteSandboxesResponse, ErrorCode,
    ListSandboxesQuery, ListSandboxesResponse, PresignDirection, PresignRequest, PresignResponse,
    SandboxPhase, SandboxResponse, IDEMPOTENCY_KEY_HEADER, MAX_TOKEN_REQUEST_TTL_SECONDS,
};
pub use basilica_protocol::sandbox::token::{TokenScope, EXPIRED_CONNECTION_GRACE_SECONDS};
pub use basilica_protocol::sandbox::wire::{
    DirEntry, ExecOp, Exited, FileKind, FileStat, Signal, TransferDirection, TransferOp,
    WireErrorCode, SUBPROTOCOL, SUBPROTOCOLS, TPLR_SUBPROTOCOL,
};
pub use basilica_protocol::sandbox::{SandboxNetwork, SandboxProfile};

/// The longest `exec.timeout_s` one connection carries without an in-band
/// token renewal: the longest token lifetime plus the grace the server allows
/// an expired connection to finish its ops. A session built from a fixed
/// token refuses longer timeouts; a session that mints tokens renews its
/// connection in band (`reauth`) and is not bound by it.
pub const MAX_EXEC_TIMEOUT_SECONDS: u32 =
    MAX_TOKEN_REQUEST_TTL_SECONDS + EXPIRED_CONNECTION_GRACE_SECONDS as u32;

/// `tracing` targets that log the WebSocket upgrade request, and with it the
/// data-plane token, at `trace` level. Switch them off in any subscriber
/// that may run at `trace` (the `basilica` CLI always does).
pub const SENSITIVE_LOG_TARGETS: &[&str] = &["tungstenite", "tokio_tungstenite"];

/// The wire string of a data-plane error code (`"not_found"`).
pub fn wire_code_str(code: WireErrorCode) -> &'static str {
    match code {
        WireErrorCode::BadRequest => "bad_request",
        WireErrorCode::NotFound => "not_found",
        WireErrorCode::PermissionDenied => "permission_denied",
        WireErrorCode::TooLarge => "too_large",
        WireErrorCode::Timeout => "timeout",
        WireErrorCode::TooManyOps => "too_many_ops",
        WireErrorCode::Unauthorized => "unauthorized",
        WireErrorCode::TokenExpired => "token_expired",
        WireErrorCode::Internal => "internal",
        WireErrorCode::UnsupportedVersion => "unsupported_version",
        WireErrorCode::Cancelled => "cancelled",
        _ => "unknown",
    }
}

/// The REST phase as its wire string (`"running"`).
pub fn phase_str(phase: SandboxPhase) -> &'static str {
    match phase {
        SandboxPhase::Pending => "pending",
        SandboxPhase::Starting => "starting",
        SandboxPhase::Running => "running",
        SandboxPhase::Terminating => "terminating",
        SandboxPhase::Failed => "failed",
        SandboxPhase::Succeeded => "succeeded",
        SandboxPhase::Unknown => "unknown",
    }
}
