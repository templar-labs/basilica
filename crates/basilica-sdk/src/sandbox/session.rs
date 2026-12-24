//! Data-plane WebSocket session (contract section 5, SDK-3).
//!
//! One [`SandboxSession`] talks to one sandbox. Internally it holds one live
//! connection at a time; ops are multiplexed on it by request id, so any
//! number of execs and file ops can run concurrently (the client keeps at
//! most [`MAX_CONCURRENT_OPS`] long-running ops in flight per connection, the
//! server's cap).
//!
//! Token lifecycle: before the connection's token expires (by
//! [`SessionOptions::refresh_margin`]), the session mints a new token through
//! `POST /v1/sandboxes/{id}/token` and presents it on the open connection as
//! an in-band `reauth` op. The router and the agent each verify it and the
//! connection's deadline moves to the new token's expiry, so ops in flight,
//! including execs longer than one token's lifetime, carry on without a
//! reconnect. When the server does not support `reauth` (it answers
//! `bad_request`) or refuses the token, the session falls back to opening a
//! new connection with the new token and sends new ops there; the old one
//! stays open until its ops finish (the server allows 60 s after expiry). If
//! a connection closes anyway (close code [`CLOSE_TOKEN_EXPIRED`] or a
//! network error), its in-flight ops fail with [`SandboxError::Disconnected`]
//! and the next op reconnects with a fresh token.
//!
//! An exec stays on the connection it started on. On a connection that is
//! renewed in band it runs with the timeout it asked for (the agent caps it
//! at the sandbox TTL). Otherwise (a session built from a fixed token, or a
//! server without `reauth`) it cannot run longer than that connection:
//! [`SandboxSession::exec`] refuses a timeout above
//! [`MAX_EXEC_TIMEOUT_SECONDS`] for a fixed token, opens a fresh connection
//! when the current one cannot carry the requested timeout but a fresh one
//! can, and otherwise shortens the timeout to the time the connection has
//! left (see [`ExecHandle::timeout_s`]). Whether a connection supports
//! `reauth` is learned from its first `reauth`: the proactive refresh, or a
//! probe sent when an exec needs more time than the connection has left.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use basilica_protocol::sandbox::token::EXPIRED_CONNECTION_GRACE_SECONDS;
use basilica_protocol::sandbox::wire::{
    client_subprotocol_offer, is_v1_subprotocol, CancelOp, Event, EventKind, ListDirOp, MkdirOp,
    Op, ReadFileOp, ReauthOp, RemoveOp, RenameOp, Request, SignalOp, StatOp, StdinOp, WriteFileOp,
    CLOSE_TOKEN_EXPIRED, CONNECTION_EVENT_ID, DEFAULT_EXEC_TIMEOUT_SECONDS, MAX_CONCURRENT_OPS,
    WS_PATH,
};
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::{mpsc, Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{header, HeaderValue};
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::{self, Message};
use tokio_tungstenite::{connect_async_tls_with_config, Connector};

use super::host::{normalize_sandbox_domain, validate_sandbox_host, SandboxHostError};
use super::{
    wire_code_str, CreateTokenRequest, DirEntry, ExecOp, Exited, FileStat, PresignDirection,
    PresignRequest, Signal, TokenGrant, TokenScope, TransferDirection, TransferOp, WireErrorCode,
    MAX_EXEC_TIMEOUT_SECONDS,
};
use crate::client::TemplarClient;
use crate::error::ApiError;

/// Bytes per `read_file`/`write_file` frame the session uses. A 4 MiB chunk
/// is about 5.6 MiB of base64, well under the agent's 16 MiB frame limit.
pub const DEFAULT_FILE_CHUNK_BYTES: u64 = 4 * 1024 * 1024;
/// Bytes per `stdin` frame.
const STDIN_CHUNK_BYTES: usize = 1024 * 1024;
/// Largest message the client accepts (a 16 MiB `read_file` chunk in
/// base64 plus framing).
const MAX_MESSAGE_BYTES: usize = 32 * 1024 * 1024;
/// A connection whose token has less than this left takes no new ops.
const MIN_TOKEN_REMAINING: Duration = Duration::from_secs(10);
/// Wait before retrying a failed proactive refresh.
const REFRESH_RETRY: Duration = Duration::from_secs(5);
/// Shortest pause between two proactive refreshes, whatever the token
/// lifetime and margin.
const MIN_REFRESH_INTERVAL: Duration = Duration::from_secs(1);
/// Time an expired token's connection may still finish its ops.
const EXPIRED_GRACE: Duration = Duration::from_secs(EXPIRED_CONNECTION_GRACE_SECONDS as u64);
/// Kept between an exec's deadline and the server closing its connection, so
/// the `exited` event arrives before the close.
const EXEC_DEADLINE_HEADROOM: Duration = Duration::from_secs(2);

/// Errors of the data-plane session.
#[derive(Debug, thiserror::Error)]
pub enum SandboxError {
    /// A control-plane call (token, presign) failed.
    #[error(transparent)]
    Api(#[from] ApiError),
    /// The sandbox id, the configured domain or the API-reported host was
    /// refused; nothing was sent.
    #[error(transparent)]
    Host(#[from] SandboxHostError),
    /// The data plane refused the token before the upgrade.
    #[error("the sandbox data plane rejected the token (HTTP {status})")]
    Unauthorized { status: u16 },
    #[error("could not connect to the sandbox: {0}")]
    Connect(String),
    /// The server selected neither `tplr.sandbox.v1` nor `basilica.sandbox.v1`.
    #[error(
        "the sandbox did not accept protocol tplr.sandbox.v1 or basilica.sandbox.v1 \
         (selected: {0:?})"
    )]
    UnsupportedProtocol(Option<String>),
    /// The agent answered the op with an `error` event.
    #[error("sandbox op failed ({}): {message}", wire_code_str(*code))]
    Op {
        code: WireErrorCode,
        message: String,
    },
    /// The connection closed while the op was in flight.
    #[error("sandbox connection closed ({0})")]
    Disconnected(CloseInfo),
    #[error("timed out waiting for {0}")]
    Timeout(&'static str),
    /// The agent sent something the protocol does not allow here.
    #[error("sandbox protocol error: {0}")]
    Protocol(String),
    /// [`SandboxSession::close`] was called.
    #[error("the sandbox session is closed")]
    Closed,
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// The requested exec timeout is longer than one connection can carry
    /// ([`MAX_EXEC_TIMEOUT_SECONDS`]) and the session cannot renew its
    /// connection's token (it was built from a fixed token); nothing was
    /// sent.
    #[error(
        "exec timeout {requested_s}s is longer than the {max_s}s one sandbox connection can \
         carry on a fixed token (token lifetime of at most 900 s plus 60 s grace); connect \
         with a client that can mint tokens, or run the command detached (for example \
         `nohup CMD > /tmp/out.log 2>&1 &`) and poll for its result"
    )]
    ExecTimeoutTooLong { requested_s: u32, max_s: u32 },
    /// The session was given a fixed token, and it expired.
    #[error("the sandbox token expired and this session cannot mint a new one")]
    TokenExpired,
}

impl SandboxError {
    /// The wire error code, when the agent answered with an `error` event.
    pub fn op_code(&self) -> Option<WireErrorCode> {
        match self {
            SandboxError::Op { code, .. } => Some(*code),
            _ => None,
        }
    }
}

/// Why a connection ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloseInfo {
    /// The WebSocket close code, when the server sent one.
    pub code: Option<u16>,
    pub reason: String,
}

impl CloseInfo {
    fn local(reason: impl Into<String>) -> Self {
        Self {
            code: None,
            reason: reason.into(),
        }
    }

    /// Closed because the token expired (close code 4001).
    pub fn is_token_expired(&self) -> bool {
        self.code == Some(CLOSE_TOKEN_EXPIRED)
    }
}

impl std::fmt::Display for CloseInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.code, self.reason.is_empty()) {
            (Some(code), true) => write!(f, "code {code}"),
            (Some(code), false) => write!(f, "code {code}: {}", self.reason),
            (None, _) => f.write_str(&self.reason),
        }
    }
}

/// How a [`SandboxSession`] connects.
#[derive(Debug, Clone)]
pub struct SessionOptions {
    sandbox_domain: String,
    connect_timeout: Duration,
    keepalive_interval: Duration,
    refresh_margin: Duration,
    control_timeout: Duration,
    token_request: CreateTokenRequest,
    loopback_endpoint: Option<SocketAddr>,
}

impl SessionOptions {
    /// Options for sandboxes under `sandbox_domain` (the deployment's
    /// data-plane domain, for example `sandbox.example.com`). The session
    /// connects only to `<sandbox id>.<sandbox_domain>`.
    pub fn new(sandbox_domain: &str) -> Result<Self, SandboxError> {
        Ok(Self {
            sandbox_domain: normalize_sandbox_domain(sandbox_domain)?,
            connect_timeout: Duration::from_secs(15),
            keepalive_interval: Duration::from_secs(20),
            refresh_margin: Duration::from_secs(60),
            control_timeout: Duration::from_secs(30),
            token_request: CreateTokenRequest::default(),
            loopback_endpoint: None,
        })
    }

    pub fn sandbox_domain(&self) -> &str {
        &self.sandbox_domain
    }

    /// Timeout for the TCP, TLS and WebSocket handshake.
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// How often the client pings the server. A connection that receives
    /// nothing for three intervals is treated as dead.
    pub fn keepalive_interval(mut self, interval: Duration) -> Self {
        self.keepalive_interval = interval.max(Duration::from_millis(10));
        self
    }

    /// How long before token expiry the session switches to a new token. A
    /// token that lives less than twice this long is refreshed halfway
    /// through its lifetime instead, and refreshes are at least 1 s apart.
    pub fn refresh_margin(mut self, margin: Duration) -> Self {
        self.refresh_margin = margin;
        self
    }

    /// How long `stdin`, `signal` and `cancel` wait for the agent's answer.
    pub fn control_timeout(mut self, timeout: Duration) -> Self {
        self.control_timeout = timeout;
        self
    }

    /// Scopes for tokens the session mints (every scope when unset).
    pub fn token_scopes(mut self, scopes: Vec<TokenScope>) -> Self {
        self.token_request.scopes = Some(scopes);
        self
    }

    /// Lifetime of tokens the session mints (the API default when unset,
    /// at most 900 s).
    pub fn token_ttl_seconds(mut self, ttl: u32) -> Self {
        self.token_request.ttl_seconds = Some(ttl);
        self
    }

    /// Test only: connect with plain `ws://` to `addr`, which must be a
    /// loopback address, instead of `wss://<host>`. The host is still
    /// validated and sent as the `Host` header. There is no way to disable
    /// TLS verification for a non-loopback endpoint.
    pub fn insecure_loopback_endpoint(mut self, addr: SocketAddr) -> Result<Self, SandboxError> {
        if !addr.ip().is_loopback() {
            return Err(SandboxError::InvalidArgument(format!(
                "plain ws:// is only allowed to a loopback address, not {addr}"
            )));
        }
        self.loopback_endpoint = Some(addr);
        Ok(self)
    }
}

/// Where tokens come from.
enum TokenSource {
    /// Minted on demand from the control plane.
    Api {
        client: Arc<TemplarClient>,
        request: CreateTokenRequest,
    },
    /// One token supplied by the caller; no refresh.
    Fixed(TokenGrant),
}

impl TokenSource {
    async fn fetch(&self, sandbox_id: &str) -> Result<TokenGrant, SandboxError> {
        match self {
            TokenSource::Api { client, request } => {
                Ok(client.create_sandbox_token(sandbox_id, request).await?)
            }
            TokenSource::Fixed(grant) => {
                if grant.token.expires_within(MIN_TOKEN_REMAINING) {
                    Err(SandboxError::TokenExpired)
                } else {
                    Ok(grant.clone())
                }
            }
        }
    }

    fn can_refresh(&self) -> bool {
        matches!(self, TokenSource::Api { .. })
    }
}

/// What one op's receiver gets.
enum OpMessage {
    Event(EventKind),
    Closed(CloseInfo),
}

/// Frames for the connection task.
enum Outgoing {
    Frame(String),
    /// Close once no op is in flight.
    Drain,
    Close,
}

#[derive(Default)]
struct ConnState {
    pending: HashMap<String, mpsc::UnboundedSender<OpMessage>>,
    closed: Option<CloseInfo>,
}

/// Whether a connection's server accepts in-band `reauth`.
const REAUTH_UNKNOWN: u8 = 0;
const REAUTH_SUPPORTED: u8 = 1;
const REAUTH_UNSUPPORTED: u8 = 2;

/// The token a connection currently rests on.
#[derive(Debug, Clone, Copy)]
struct TokenWindow {
    expires_at: chrono::DateTime<Utc>,
    /// The token's lifetime as seen when it was presented.
    lifetime: Duration,
    /// How long before expiry the refresher renews it: the configured
    /// margin, at most half the token's lifetime.
    refresh_margin: Duration,
}

impl TokenWindow {
    fn new(expires_at: chrono::DateTime<Utc>, configured_margin: Duration) -> Self {
        let lifetime = until(expires_at);
        Self {
            expires_at,
            lifetime,
            refresh_margin: effective_refresh_margin(configured_margin, lifetime),
        }
    }
}

/// One WebSocket connection and the ops in flight on it.
struct Connection {
    out_tx: mpsc::UnboundedSender<Outgoing>,
    state: Arc<StdMutex<ConnState>>,
    permits: Arc<Semaphore>,
    next_id: AtomicU64,
    /// Moves later when a `reauth` is accepted; never earlier.
    window: StdMutex<TokenWindow>,
    /// The configured refresh margin ([`SessionOptions::refresh_margin`]).
    configured_margin: Duration,
    /// `REAUTH_*`.
    reauth: AtomicU8,
    /// Held while finding out whether the server supports `reauth`, so
    /// concurrent long execs probe (and mint a token) once.
    probe: AsyncMutex<()>,
}

/// An op that could not be sent because the connection had already closed.
struct NotSent(CloseInfo);

fn lock(state: &StdMutex<ConnState>) -> std::sync::MutexGuard<'_, ConnState> {
    state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// How long before expiry to refresh a token that lives `lifetime`.
fn effective_refresh_margin(configured: Duration, lifetime: Duration) -> Duration {
    configured.min(lifetime / 2)
}

/// `at - now`, zero when `at` has passed.
fn until(at: chrono::DateTime<Utc>) -> Duration {
    (at - Utc::now()).to_std().unwrap_or(Duration::ZERO)
}

impl Connection {
    fn window(&self) -> TokenWindow {
        *self.window.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn is_open(&self) -> bool {
        lock(&self.state).closed.is_none()
    }

    /// Open, and its token has more than `min_remaining` left.
    fn is_usable(&self, min_remaining: Duration) -> bool {
        self.is_open() && until(self.window().expires_at) > min_remaining
    }

    /// New ops avoid a connection the server is about to close; the
    /// refresher normally renews or replaces it well before this point.
    fn is_usable_for_new_ops(&self) -> bool {
        self.is_usable(MIN_TOKEN_REMAINING.min(self.window().refresh_margin / 2))
    }

    /// When the refresher should renew or replace this connection's token.
    fn refresh_at(&self) -> chrono::DateTime<Utc> {
        let window = self.window();
        window.expires_at
            - chrono::Duration::from_std(window.refresh_margin).unwrap_or(chrono::Duration::zero())
    }

    /// How long an op started now can run before the server closes this
    /// connection (token expiry plus the grace period), unless its token is
    /// renewed in band.
    fn time_left(&self) -> Duration {
        until(self.window().expires_at) + EXPIRED_GRACE
    }

    /// How long a connection like this one carries an op started right
    /// after it opened, without an in-band renewal.
    fn capacity(&self) -> Duration {
        self.window().lifetime + EXPIRED_GRACE
    }

    fn reauth_support(&self) -> u8 {
        self.reauth.load(Ordering::Acquire)
    }

    /// True while at least one long-running op (`exec` / `transfer`) holds a
    /// concurrency permit on this connection.
    fn has_long_ops(&self) -> bool {
        self.permits.available_permits() < MAX_CONCURRENT_OPS
    }

    /// Present `grant`'s token on this connection (`reauth`). Accepted: the
    /// connection's deadline moves to the token's expiry (never earlier)
    /// and the server is known to support `reauth`. A `bad_request` answer
    /// before any `reauth` succeeded means the server does not know the op.
    async fn reauthenticate(
        self: &Arc<Self>,
        grant: &TokenGrant,
        answer_timeout: Duration,
    ) -> Result<(), SandboxError> {
        let reauth = ReauthOp {
            token: grant.token.expose_secret().to_string(),
        };
        // Validate locally before sending so a client-caused length/empty
        // error never reaches the wire as `bad_request` and latches
        // `REAUTH_UNSUPPORTED` (#4025).
        reauth
            .validate()
            .map_err(|e| SandboxError::Protocol(format!("invalid reauth token: {e}")))?;
        let op = Op::Reauth(reauth);
        let stream = self
            .send_op(op, None, false)
            .map_err(|NotSent(info)| SandboxError::Disconnected(info))?;
        match tokio::time::timeout(answer_timeout, stream.answer()).await {
            Err(_) => Err(SandboxError::Timeout("the sandbox to acknowledge a reauth")),
            Ok(Ok(EventKind::Ok {})) => {
                let expires_at = grant.token.expires_at();
                {
                    let mut window = self.window.lock().unwrap_or_else(|p| p.into_inner());
                    if expires_at > window.expires_at {
                        *window = TokenWindow::new(expires_at, self.configured_margin);
                    }
                }
                self.reauth.store(REAUTH_SUPPORTED, Ordering::Release);
                Ok(())
            }
            Ok(Ok(other)) => Err(SandboxError::Protocol(format!(
                "unexpected {} answer to reauth",
                event_name(&other)
            ))),
            Ok(Err(err)) => {
                if err.op_code() == Some(WireErrorCode::BadRequest) {
                    let _ = self.reauth.compare_exchange(
                        REAUTH_UNKNOWN,
                        REAUTH_UNSUPPORTED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                }
                Err(err)
            }
        }
    }

    fn send_op(
        self: &Arc<Self>,
        op: Op,
        permit: Option<OwnedSemaphorePermit>,
        cancel_on_drop: bool,
    ) -> Result<OpStream, NotSent> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed).to_string();
        let frame = serde_json::to_string(&Request { id: id.clone(), op })
            .map_err(|e| NotSent(CloseInfo::local(format!("could not encode the op: {e}"))))?;
        let (tx, rx) = mpsc::unbounded_channel();
        {
            let mut state = lock(&self.state);
            if let Some(info) = &state.closed {
                return Err(NotSent(info.clone()));
            }
            state.pending.insert(id.clone(), tx);
        }
        if self.out_tx.send(Outgoing::Frame(frame)).is_err() {
            let mut state = lock(&self.state);
            state.pending.remove(&id);
            let info = state
                .closed
                .clone()
                .unwrap_or_else(|| CloseInfo::local("connection task ended"));
            return Err(NotSent(info));
        }
        Ok(OpStream {
            id,
            rx,
            conn: Arc::clone(self),
            _permit: permit,
            finished: false,
            cancel_on_drop,
            exec_timeout_s: None,
        })
    }

    /// Send an op whose answer nobody waits for.
    fn send_untracked(&self, op: Op) {
        let id = format!("c{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        if let Ok(frame) = serde_json::to_string(&Request { id, op }) {
            let _ = self.out_tx.send(Outgoing::Frame(frame));
        }
    }

    fn forget(&self, id: &str) {
        lock(&self.state).pending.remove(id);
    }

    fn drain(&self) {
        let _ = self.out_tx.send(Outgoing::Drain);
    }

    fn close(&self) {
        let _ = self.out_tx.send(Outgoing::Close);
    }
}

/// The events of one op.
struct OpStream {
    id: String,
    rx: mpsc::UnboundedReceiver<OpMessage>,
    conn: Arc<Connection>,
    _permit: Option<OwnedSemaphorePermit>,
    finished: bool,
    cancel_on_drop: bool,
    /// For an exec: the timeout it was sent with.
    exec_timeout_s: Option<u32>,
}

/// Whether `event` is the last one of its op.
fn is_terminal(event: &EventKind) -> bool {
    match event {
        EventKind::Exited(_)
        | EventKind::Error { .. }
        | EventKind::Ok {}
        | EventKind::Stat(_)
        | EventKind::Dir { .. }
        | EventKind::Pong { .. } => true,
        EventKind::File { eof, .. } => *eof,
        EventKind::Started { .. }
        | EventKind::Stdout { .. }
        | EventKind::Stderr { .. }
        | EventKind::Output { .. }
        | EventKind::TransferProgress { .. } => false,
    }
}

fn event_name(event: &EventKind) -> &'static str {
    match event {
        EventKind::Started { .. } => "started",
        EventKind::Stdout { .. } => "stdout",
        EventKind::Stderr { .. } => "stderr",
        EventKind::Output { .. } => "output",
        EventKind::Exited(_) => "exited",
        EventKind::File { .. } => "file",
        EventKind::Stat(_) => "stat",
        EventKind::Dir { .. } => "dir",
        EventKind::Ok {} => "ok",
        EventKind::TransferProgress { .. } => "transfer_progress",
        EventKind::Pong { .. } => "pong",
        EventKind::Error { .. } => "error",
    }
}

impl OpStream {
    async fn next(&mut self) -> Result<Option<EventKind>, SandboxError> {
        if self.finished {
            return Ok(None);
        }
        match self.rx.recv().await {
            Some(OpMessage::Event(event)) => {
                if is_terminal(&event) {
                    self.finished = true;
                }
                Ok(Some(event))
            }
            Some(OpMessage::Closed(info)) => {
                self.finished = true;
                Err(SandboxError::Disconnected(info))
            }
            None => {
                self.finished = true;
                Err(SandboxError::Disconnected(CloseInfo::local(
                    "connection task ended",
                )))
            }
        }
    }

    /// The op's final answer; `error` becomes [`SandboxError::Op`].
    /// Non-terminal events before it are skipped.
    async fn answer(mut self) -> Result<EventKind, SandboxError> {
        loop {
            match self.next().await? {
                Some(EventKind::Error { code, message }) => {
                    return Err(SandboxError::Op { code, message })
                }
                Some(event) if is_terminal(&event) => return Ok(event),
                Some(_) => continue,
                None => return Err(SandboxError::Protocol("op ended without an answer".into())),
            }
        }
    }
}

impl Drop for OpStream {
    fn drop(&mut self) {
        if !self.finished {
            self.conn.forget(&self.id);
            if self.cancel_on_drop {
                self.conn.send_untracked(Op::Cancel(CancelOp {
                    target: self.id.clone(),
                }));
            }
        }
    }
}

/// An event type id this client does not know, for logging.
#[derive(Deserialize)]
struct RawEvent {
    id: String,
    event: RawKind,
}

#[derive(Deserialize)]
struct RawKind {
    #[serde(rename = "type")]
    kind: String,
}

fn route(state: &StdMutex<ConnState>, text: &str) {
    let event: Event = match serde_json::from_str(text) {
        Ok(event) => event,
        Err(err) => {
            // Additive protocol rule: an event type this client does not
            // know is ignored. Frame contents are never logged.
            match serde_json::from_str::<RawEvent>(text) {
                Ok(raw) => tracing::debug!(
                    op_id = %raw.id,
                    event_type = %raw.event.kind,
                    "ignoring a sandbox event this client does not understand"
                ),
                Err(_) => tracing::warn!(
                    line = err.line(),
                    column = err.column(),
                    "ignoring a malformed frame from the sandbox"
                ),
            }
            return;
        }
    };
    if event.id == CONNECTION_EVENT_ID {
        if let EventKind::Error { code, message } = &event.event {
            tracing::warn!(
                code = wire_code_str(*code),
                "sandbox reported a connection error: {message}"
            );
        }
        return;
    }
    let terminal = is_terminal(&event.event);
    let mut state = lock(state);
    let delivered = match state.pending.get(&event.id) {
        Some(tx) => tx.send(OpMessage::Event(event.event)).is_ok(),
        None => {
            tracing::debug!(op_id = %event.id, "event for an op nobody waits for");
            return;
        }
    };
    if terminal || !delivered {
        state.pending.remove(&event.id);
    }
}

type WsStream =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn run_connection(
    mut ws: WsStream,
    mut out_rx: mpsc::UnboundedReceiver<Outgoing>,
    state: Arc<StdMutex<ConnState>>,
    keepalive: Duration,
) {
    let mut ticker = tokio::time::interval(keepalive);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;
    let mut last_received = tokio::time::Instant::now();
    let mut draining = false;
    let idle = |s: &StdMutex<ConnState>| lock(s).pending.is_empty();

    let info = loop {
        tokio::select! {
            outgoing = out_rx.recv() => match outgoing {
                Some(Outgoing::Frame(text)) => {
                    if let Err(e) = ws.send(Message::text(text)).await {
                        break CloseInfo::local(format!("send failed: {e}"));
                    }
                }
                Some(Outgoing::Drain) => {
                    draining = true;
                    if idle(&state) {
                        let _ = ws.close(None).await;
                        break CloseInfo::local("replaced by a connection with a fresh token");
                    }
                }
                Some(Outgoing::Close) | None => {
                    let _ = ws.close(None).await;
                    break CloseInfo::local("closed by the client");
                }
            },
            incoming = ws.next() => {
                last_received = tokio::time::Instant::now();
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        route(&state, text.as_str());
                        if draining && idle(&state) {
                            let _ = ws.close(None).await;
                            break CloseInfo::local("replaced by a connection with a fresh token");
                        }
                    }
                    Some(Ok(Message::Close(frame))) => {
                        break match frame {
                            Some(frame) => CloseInfo {
                                code: Some(u16::from(frame.code)),
                                reason: frame.reason.to_string(),
                            },
                            None => CloseInfo::local("closed by the server"),
                        };
                    }
                    Some(Ok(Message::Binary(_))) => {
                        tracing::warn!("ignoring a binary frame from the sandbox");
                    }
                    Some(Ok(_)) => {}
                    Some(Err(e)) => break CloseInfo::local(format!("connection error: {e}")),
                    None => break CloseInfo::local("connection ended"),
                }
            },
            _ = ticker.tick() => {
                if last_received.elapsed() > keepalive * 3 {
                    break CloseInfo::local("no traffic from the sandbox; connection presumed dead");
                }
                if let Err(e) = ws.send(Message::Ping(Default::default())).await {
                    break CloseInfo::local(format!("keepalive failed: {e}"));
                }
            },
        }
    };

    let pending = {
        let mut state = lock(&state);
        state.closed = Some(info.clone());
        std::mem::take(&mut state.pending)
    };
    for (_, tx) in pending {
        let _ = tx.send(OpMessage::Closed(info.clone()));
    }
}

fn tls_config() -> Result<Arc<rustls::ClientConfig>, SandboxError> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let roots = rustls::RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| SandboxError::Connect(format!("TLS configuration: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

fn map_handshake_error(error: tungstenite::Error) -> SandboxError {
    use tungstenite::error::ProtocolError;
    match error {
        tungstenite::Error::Http(response) => {
            let status = response.status().as_u16();
            match status {
                401 | 403 => SandboxError::Unauthorized { status },
                _ => SandboxError::Connect(format!("the sandbox host answered HTTP {status}")),
            }
        }
        tungstenite::Error::Protocol(ProtocolError::SecWebSocketSubProtocolError(_)) => {
            SandboxError::UnsupportedProtocol(None)
        }
        other => SandboxError::Connect(other.to_string()),
    }
}

/// Open one connection with `grant`, after checking its host.
async fn open_connection(
    sandbox_id: &str,
    options: &SessionOptions,
    grant: &TokenGrant,
) -> Result<Arc<Connection>, SandboxError> {
    // Checked before anything is sent: the token only goes to
    // `<sandbox id>.<configured domain>`.
    let host = validate_sandbox_host(&grant.host, sandbox_id, &options.sandbox_domain)?;

    let (url, connector) = match options.loopback_endpoint {
        Some(addr) => (format!("ws://{addr}{WS_PATH}"), Connector::Plain),
        None => (
            format!("wss://{host}{WS_PATH}"),
            Connector::Rustls(tls_config()?),
        ),
    };
    let mut request = url
        .as_str()
        .into_client_request()
        .map_err(map_handshake_error)?;
    // Both names of v1, the Templar name first, then the token: a server
    // that knows only `basilica.sandbox.v1` still finds it.
    let mut protocols =
        HeaderValue::from_str(&client_subprotocol_offer(grant.token.expose_secret()))
            .map_err(|_| SandboxError::Protocol("the token is not a valid header value".into()))?;
    protocols.set_sensitive(true);
    request
        .headers_mut()
        .insert(header::SEC_WEBSOCKET_PROTOCOL, protocols);
    if options.loopback_endpoint.is_some() {
        let host_header = HeaderValue::from_str(&host)
            .map_err(|_| SandboxError::Protocol("invalid host header".into()))?;
        request.headers_mut().insert(header::HOST, host_header);
    }

    let config = WebSocketConfig::default()
        .max_message_size(Some(MAX_MESSAGE_BYTES))
        .max_frame_size(Some(MAX_MESSAGE_BYTES));
    let (ws, response) = tokio::time::timeout(
        options.connect_timeout,
        connect_async_tls_with_config(request, Some(config), true, Some(connector)),
    )
    .await
    .map_err(|_| SandboxError::Timeout("the sandbox WebSocket handshake"))?
    .map_err(map_handshake_error)?;

    let selected = response
        .headers()
        .get(header::SEC_WEBSOCKET_PROTOCOL)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    if !selected.as_deref().is_some_and(is_v1_subprotocol) {
        return Err(SandboxError::UnsupportedProtocol(selected));
    }

    let (out_tx, out_rx) = mpsc::unbounded_channel();
    let state = Arc::new(StdMutex::new(ConnState::default()));
    tokio::spawn(run_connection(
        ws,
        out_rx,
        Arc::clone(&state),
        options.keepalive_interval,
    ));
    Ok(Arc::new(Connection {
        out_tx,
        state,
        permits: Arc::new(Semaphore::new(MAX_CONCURRENT_OPS)),
        next_id: AtomicU64::new(1),
        window: StdMutex::new(TokenWindow::new(
            grant.token.expires_at(),
            options.refresh_margin,
        )),
        configured_margin: options.refresh_margin,
        reauth: AtomicU8::new(REAUTH_UNKNOWN),
        probe: AsyncMutex::new(()),
    }))
}

struct SessionInner {
    sandbox_id: String,
    options: SessionOptions,
    tokens: TokenSource,
    client: Option<Arc<TemplarClient>>,
    current: AsyncMutex<Option<Arc<Connection>>>,
    connections_opened: AtomicU64,
    reauthentications: AtomicU64,
    closed: AtomicBool,
    refresher: StdMutex<Option<tokio::task::JoinHandle<()>>>,
}

impl SessionInner {
    async fn open(&self) -> Result<Arc<Connection>, SandboxError> {
        let grant = self.tokens.fetch(&self.sandbox_id).await?;
        self.open_with(&grant).await
    }

    async fn open_with(&self, grant: &TokenGrant) -> Result<Arc<Connection>, SandboxError> {
        let conn = open_connection(&self.sandbox_id, &self.options, grant).await?;
        self.connections_opened.fetch_add(1, Ordering::Relaxed);
        Ok(conn)
    }

    /// Mint a token and present it on `conn` in band.
    async fn reauthenticate(&self, conn: &Arc<Connection>) -> Result<(), SandboxError> {
        let grant = self.tokens.fetch(&self.sandbox_id).await?;
        self.reauthenticate_with(conn, &grant).await
    }

    async fn reauthenticate_with(
        &self,
        conn: &Arc<Connection>,
        grant: &TokenGrant,
    ) -> Result<(), SandboxError> {
        // The token is meant for this sandbox's host, as at connect time.
        validate_sandbox_host(&grant.host, &self.sandbox_id, &self.options.sandbox_domain)?;
        conn.reauthenticate(grant, self.options.control_timeout)
            .await?;
        self.reauthentications.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Whether ops on `conn` may outlive its current token: the session
    /// mints tokens and the server accepted a `reauth` on it.
    fn extends_in_band(&self, conn: &Connection) -> bool {
        self.tokens.can_refresh() && conn.reauth_support() == REAUTH_SUPPORTED
    }

    /// The connection new ops go to, opening one when there is none, it
    /// closed, or its token is about to expire.
    async fn connection(&self) -> Result<Arc<Connection>, SandboxError> {
        self.connection_for(None).await
    }

    /// Like [`Self::connection`], for an op that needs `need` before the
    /// server closes the connection. When the current connection has less
    /// left but a fresh one would have enough, a fresh one is opened (if
    /// this session can mint tokens).
    async fn connection_for(
        &self,
        need: Option<Duration>,
    ) -> Result<Arc<Connection>, SandboxError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(SandboxError::Closed);
        }
        let mut current = self.current.lock().await;
        if let Some(conn) = current.as_ref() {
            let fits = need.is_none_or(|need| {
                !self.tokens.can_refresh()
                    || self.extends_in_band(conn)
                    || conn.time_left() >= need
                    || conn.capacity() < need
            });
            if fits && conn.is_usable_for_new_ops() {
                return Ok(Arc::clone(conn));
            }
        }
        let conn = self.open().await?;
        if let Some(old) = current.replace(Arc::clone(&conn)) {
            old.drain();
        }
        Ok(conn)
    }

    /// Renew the current connection's token in band; when that is not
    /// possible, switch new ops to a connection with a fresh token (the old
    /// one closes when its ops finish).
    async fn refresh(&self) -> Result<(), SandboxError> {
        let is_cred_rejection = |err: &SandboxError| {
            matches!(
                err.op_code(),
                Some(WireErrorCode::Unauthorized | WireErrorCode::TokenExpired)
            )
        };
        let inspected = self.current.lock().await.clone();
        let renewable = inspected
            .as_ref()
            .filter(|conn| conn.is_open() && conn.reauth_support() != REAUTH_UNSUPPORTED)
            .cloned();
        let conn = match renewable {
            Some(conn) => {
                let mut grant = self.tokens.fetch(&self.sandbox_id).await?;
                let first = self.reauthenticate_with(&conn, &grant).await;
                let last_err = match first {
                    Ok(()) => return Ok(()),
                    Err(err) => {
                        // Retry once before abandoning a connection that still
                        // carries long-running ops (unless the server explicitly
                        // answered BadRequest / unsupported) (#4025).
                        if conn.has_long_ops()
                            && conn.is_open()
                            && err.op_code() != Some(WireErrorCode::BadRequest)
                        {
                            let retry_grant = if is_cred_rejection(&err) {
                                self.tokens.fetch(&self.sandbox_id).await?
                            } else {
                                grant.clone()
                            };
                            match self.reauthenticate_with(&conn, &retry_grant).await {
                                Ok(()) => return Ok(()),
                                Err(retry_err) => {
                                    grant = retry_grant;
                                    retry_err
                                }
                            }
                        } else {
                            err
                        }
                    }
                };
                tracing::warn!(
                    sandbox_id = %self.sandbox_id,
                    "in-band sandbox token renewal failed, switching to a new connection: {last_err}"
                );
                // Never re-send a token the router rejected on a new upgrade;
                // mint a fresh grant for credential rejections and reuse only
                // for BadRequest / transport errors (#4025).
                if is_cred_rejection(&last_err) {
                    self.open().await?
                } else {
                    self.open_with(&grant).await?
                }
            }
            None => self.open().await?,
        };
        // Compare-and-swap against the connection we inspected so a concurrent
        // `connection_for` replacement is never clobbered and drained (#4025).
        let mut guard = self.current.lock().await;
        let unchanged = match (inspected.as_ref(), guard.as_ref()) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if unchanged {
            if let Some(old) = guard.replace(conn) {
                old.drain();
            }
        } else {
            conn.drain();
        }
        Ok(())
    }

    async fn current_refresh_at(&self) -> Option<chrono::DateTime<Utc>> {
        self.current.lock().await.as_ref().map(|c| c.refresh_at())
    }
}

impl Drop for SessionInner {
    fn drop(&mut self) {
        if let Some(task) = self
            .refresher
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            task.abort();
        }
    }
}

/// Refuse an exec timeout no connection can carry.
fn check_exec_timeout(timeout_s: Option<u32>) -> Result<(), SandboxError> {
    match timeout_s {
        Some(requested_s) if requested_s > MAX_EXEC_TIMEOUT_SECONDS => {
            Err(SandboxError::ExecTimeoutTooLong {
                requested_s,
                max_s: MAX_EXEC_TIMEOUT_SECONDS,
            })
        }
        _ => Ok(()),
    }
}

/// Shorten `exec`'s timeout to what `conn` has left, so the exec times out
/// before the server closes the connection, unless the connection is
/// renewed in band (`extends`). Returns the timeout it runs with.
fn fit_exec_timeout(exec: &mut ExecOp, conn: &Connection, extends: bool) -> u32 {
    let requested = exec.timeout_s.unwrap_or(DEFAULT_EXEC_TIMEOUT_SECONDS);
    if extends {
        return requested;
    }
    let left = conn.time_left().saturating_sub(EXEC_DEADLINE_HEADROOM);
    let available = u32::try_from(left.as_secs()).unwrap_or(u32::MAX).max(1);
    if requested <= available {
        return requested;
    }
    tracing::warn!(
        requested_s = requested,
        available_s = available,
        "sandbox exec timeout shortened to the time left on its connection"
    );
    exec.timeout_s = Some(available);
    available
}

async fn refresh_loop(session: Weak<SessionInner>) {
    loop {
        let wait = {
            let Some(inner) = session.upgrade() else {
                return;
            };
            match inner.current_refresh_at().await {
                Some(refresh_at) => until(refresh_at),
                None => inner.options.keepalive_interval,
            }
        };
        // Never spin: even a token that is already due waits a moment.
        tokio::time::sleep(wait.max(MIN_REFRESH_INTERVAL)).await;
        let Some(inner) = session.upgrade() else {
            return;
        };
        if inner.closed.load(Ordering::Acquire) {
            return;
        }
        let due = inner
            .current_refresh_at()
            .await
            .is_some_and(|refresh_at| Utc::now() >= refresh_at);
        if due {
            if let Err(e) = inner.refresh().await {
                tracing::warn!(
                    sandbox_id = %inner.sandbox_id,
                    "sandbox token refresh failed, retrying: {e}"
                );
                drop(inner);
                tokio::time::sleep(REFRESH_RETRY).await;
            }
        }
    }
}

/// A data-plane session with one sandbox. Cheap to clone; clones share the
/// connection.
#[derive(Clone)]
pub struct SandboxSession {
    inner: Arc<SessionInner>,
}

impl std::fmt::Debug for SandboxSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxSession")
            .field("sandbox_id", &self.inner.sandbox_id)
            .field("sandbox_domain", &self.inner.options.sandbox_domain)
            .finish_non_exhaustive()
    }
}

/// One exec's output event, decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecEvent {
    Started {
        pid: u32,
    },
    Stdout(Vec<u8>),
    Stderr(Vec<u8>),
    /// Merged stdout and stderr (`merge_output`).
    Output(Vec<u8>),
    Exited(Exited),
}

/// Everything an exec printed, and how it ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecOutput {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// Merged output when the exec ran with `merge_output`.
    pub output: Vec<u8>,
    pub exited: Exited,
}

impl ExecOutput {
    /// Exit code; `None` when a signal ended the process.
    pub fn exit_code(&self) -> Option<i32> {
        self.exited.code
    }

    /// Exit code 0, not timed out.
    pub fn success(&self) -> bool {
        self.exited.code == Some(0) && !self.exited.timed_out
    }
}

/// A running exec: its events, and control over its stdin and process.
///
/// Dropping the handle before the exec exits cancels it.
pub struct ExecHandle {
    stream: OpStream,
    controller: ExecController,
    timeout_s: u32,
}

/// Control over a running exec (stdin, signals, cancel). Cloneable, so one
/// task can feed stdin while another reads [`ExecHandle::next_event`].
#[derive(Clone)]
pub struct ExecController {
    conn: Arc<Connection>,
    id: String,
    control_timeout: Duration,
}

impl std::fmt::Debug for ExecController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecController")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl ExecController {
    /// The exec's request id.
    pub fn id(&self) -> &str {
        &self.id
    }

    async fn control(&self, op: Op) -> Result<(), SandboxError> {
        let stream = self
            .conn
            .send_op(op, None, false)
            .map_err(|NotSent(info)| SandboxError::Disconnected(info))?;
        match tokio::time::timeout(self.control_timeout, stream.answer()).await {
            Err(_) => Err(SandboxError::Timeout(
                "the sandbox to acknowledge a control op",
            )),
            Ok(Err(e)) => Err(e),
            Ok(Ok(EventKind::Ok {})) => Ok(()),
            Ok(Ok(other)) => Err(SandboxError::Protocol(format!(
                "unexpected {} answer to a control op",
                event_name(&other)
            ))),
        }
    }

    /// Write to the process's stdin (the exec must have `stdin: true`).
    pub async fn write_stdin(&self, data: &[u8]) -> Result<(), SandboxError> {
        for chunk in data.chunks(STDIN_CHUNK_BYTES) {
            self.control(Op::Stdin(StdinOp {
                target: self.id.clone(),
                data: BASE64.encode(chunk),
                eof: None,
            }))
            .await?;
        }
        Ok(())
    }

    /// Close the process's stdin.
    pub async fn close_stdin(&self) -> Result<(), SandboxError> {
        self.control(Op::Stdin(StdinOp {
            target: self.id.clone(),
            data: String::new(),
            eof: Some(true),
        }))
        .await
    }

    /// Signal the process group.
    pub async fn signal(&self, signal: Signal) -> Result<(), SandboxError> {
        self.control(Op::Signal(SignalOp {
            target: self.id.clone(),
            signal,
        }))
        .await
    }

    /// Cancel the exec. It still ends with an `exited` event.
    pub async fn cancel(&self) -> Result<(), SandboxError> {
        self.control(Op::Cancel(CancelOp {
            target: self.id.clone(),
        }))
        .await
    }
}

impl std::fmt::Debug for ExecHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecHandle")
            .field("id", &self.stream.id)
            .finish_non_exhaustive()
    }
}

fn decode(data: &str) -> Result<Vec<u8>, SandboxError> {
    BASE64
        .decode(data)
        .map_err(|e| SandboxError::Protocol(format!("invalid base64 from the sandbox: {e}")))
}

impl ExecHandle {
    /// The exec's request id (the `target` of stdin, signal and cancel).
    pub fn id(&self) -> &str {
        &self.stream.id
    }

    /// The timeout the exec runs with, in seconds: the requested one (or
    /// the server default), shortened when the connection it started on had
    /// less time left. See [`SandboxSession::exec`].
    pub fn timeout_s(&self) -> u32 {
        self.timeout_s
    }

    /// The next event; `Ok(None)` after `exited`. An `error` event (for
    /// example a command that does not exist) becomes [`SandboxError::Op`].
    pub async fn next_event(&mut self) -> Result<Option<ExecEvent>, SandboxError> {
        let Some(event) = self.stream.next().await? else {
            return Ok(None);
        };
        Ok(Some(match event {
            EventKind::Started { pid } => ExecEvent::Started { pid },
            EventKind::Stdout { data } => ExecEvent::Stdout(decode(&data)?),
            EventKind::Stderr { data } => ExecEvent::Stderr(decode(&data)?),
            EventKind::Output { data } => ExecEvent::Output(decode(&data)?),
            EventKind::Exited(exited) => ExecEvent::Exited(exited),
            EventKind::Error { code, message } => return Err(SandboxError::Op { code, message }),
            other => {
                return Err(SandboxError::Protocol(format!(
                    "unexpected {} event for an exec",
                    event_name(&other)
                )))
            }
        }))
    }

    /// A cloneable handle for stdin, signals and cancel.
    pub fn controller(&self) -> ExecController {
        self.controller.clone()
    }

    /// See [`ExecController::write_stdin`].
    pub async fn write_stdin(&self, data: &[u8]) -> Result<(), SandboxError> {
        self.controller.write_stdin(data).await
    }

    /// See [`ExecController::close_stdin`].
    pub async fn close_stdin(&self) -> Result<(), SandboxError> {
        self.controller.close_stdin().await
    }

    /// See [`ExecController::signal`].
    pub async fn signal(&self, signal: Signal) -> Result<(), SandboxError> {
        self.controller.signal(signal).await
    }

    /// See [`ExecController::cancel`].
    pub async fn cancel(&self) -> Result<(), SandboxError> {
        self.controller.cancel().await
    }

    /// Collect the output until the exec exits.
    pub async fn wait(mut self) -> Result<ExecOutput, SandboxError> {
        let (mut stdout, mut stderr, mut output) = (Vec::new(), Vec::new(), Vec::new());
        while let Some(event) = self.next_event().await? {
            match event {
                ExecEvent::Started { .. } => {}
                ExecEvent::Stdout(data) => stdout.extend(data),
                ExecEvent::Stderr(data) => stderr.extend(data),
                ExecEvent::Output(data) => output.extend(data),
                ExecEvent::Exited(exited) => {
                    return Ok(ExecOutput {
                        stdout,
                        stderr,
                        output,
                        exited,
                    })
                }
            }
        }
        Err(SandboxError::Protocol(
            "exec ended without an exited event".into(),
        ))
    }
}

impl SandboxSession {
    /// Connect to `sandbox_id`, minting tokens through `client` as needed.
    pub async fn connect(
        client: Arc<TemplarClient>,
        sandbox_id: &str,
        options: SessionOptions,
    ) -> Result<Self, SandboxError> {
        let tokens = TokenSource::Api {
            client: Arc::clone(&client),
            request: options.token_request.clone(),
        };
        Self::start(sandbox_id, options, tokens, Some(client)).await
    }

    /// Connect with a token the caller already has (for example the one
    /// returned by create). The session cannot refresh it; once it expires,
    /// new ops fail with [`SandboxError::TokenExpired`]. `client`, when
    /// given, is used only for the presigned transfer helpers.
    pub async fn connect_with_grant(
        grant: TokenGrant,
        sandbox_id: &str,
        options: SessionOptions,
        client: Option<Arc<TemplarClient>>,
    ) -> Result<Self, SandboxError> {
        Self::start(sandbox_id, options, TokenSource::Fixed(grant), client).await
    }

    async fn start(
        sandbox_id: &str,
        options: SessionOptions,
        tokens: TokenSource,
        client: Option<Arc<TemplarClient>>,
    ) -> Result<Self, SandboxError> {
        if !super::is_valid_sandbox_id(sandbox_id) {
            return Err(SandboxHostError::InvalidId(sandbox_id.to_string()).into());
        }
        let refreshable = tokens.can_refresh();
        let inner = Arc::new(SessionInner {
            sandbox_id: sandbox_id.to_string(),
            options,
            tokens,
            client,
            current: AsyncMutex::new(None),
            connections_opened: AtomicU64::new(0),
            reauthentications: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            refresher: StdMutex::new(None),
        });
        inner.connection().await?;
        if refreshable {
            let task = tokio::spawn(refresh_loop(Arc::downgrade(&inner)));
            *inner.refresher.lock().unwrap_or_else(|p| p.into_inner()) = Some(task);
        }
        Ok(Self { inner })
    }

    pub fn sandbox_id(&self) -> &str {
        &self.inner.sandbox_id
    }

    /// How many connections this session has opened (1 + reconnects and
    /// token refreshes that could not be done in band).
    pub fn connections_opened(&self) -> u64 {
        self.inner.connections_opened.load(Ordering::Relaxed)
    }

    /// How many fresh tokens the server accepted on an open connection
    /// (in-band `reauth`).
    pub fn reauthentications(&self) -> u64 {
        self.inner.reauthentications.load(Ordering::Relaxed)
    }

    async fn send(&self, op: Op, long_running: bool) -> Result<OpStream, SandboxError> {
        // An exec must finish before the server closes its connection.
        let need = match &op {
            Op::Exec(exec) => Some(
                Duration::from_secs(u64::from(
                    exec.timeout_s.unwrap_or(DEFAULT_EXEC_TIMEOUT_SECONDS),
                )) + EXEC_DEADLINE_HEADROOM,
            ),
            _ => None,
        };
        // One retry: an op that never left because the connection had just
        // closed is safe to resend on a new connection.
        let mut last = None;
        for _ in 0..2 {
            let conn = self.inner.connection_for(need).await?;
            let permit = if long_running {
                Some(
                    Arc::clone(&conn.permits)
                        .acquire_owned()
                        .await
                        .map_err(|_| SandboxError::Closed)?,
                )
            } else {
                None
            };
            // An exec longer than the connection has left: if the server's
            // `reauth` support is not known yet, find out by renewing the
            // token now (the refresher keeps renewing it afterwards).
            if let Some(need) = need {
                let unknown = |conn: &Connection| {
                    self.inner.tokens.can_refresh()
                        && conn.reauth_support() == REAUTH_UNKNOWN
                        && conn.time_left() < need
                };
                let probe_guard = if unknown(&conn) {
                    Some(conn.probe.lock().await)
                } else {
                    None
                };
                if probe_guard.is_some() && unknown(&conn) {
                    if let Err(e) = self.inner.reauthenticate(&conn).await {
                        match e.op_code() {
                            Some(WireErrorCode::Unauthorized | WireErrorCode::TokenExpired) => {
                                tracing::warn!(
                                    sandbox_id = %self.inner.sandbox_id,
                                    "sandbox reauth probe rejected credentials; refusing to send op: {e}"
                                );
                                return Err(e);
                            }
                            _ => {
                                tracing::debug!(
                                    sandbox_id = %self.inner.sandbox_id,
                                    "sandbox connection cannot be renewed in band: {e}"
                                );
                            }
                        }
                    }
                }
            }
            let extends = self.inner.extends_in_band(&conn);
            let mut op = op.clone();
            let exec_timeout_s = match &mut op {
                Op::Exec(exec) => Some(fit_exec_timeout(exec, &conn, extends)),
                _ => None,
            };
            match conn.send_op(op, permit, long_running) {
                Ok(mut stream) => {
                    stream.exec_timeout_s = exec_timeout_s;
                    return Ok(stream);
                }
                Err(NotSent(info)) => last = Some(info),
            }
        }
        Err(SandboxError::Disconnected(last.unwrap_or_else(|| {
            CloseInfo::local("connection closed before the op was sent")
        })))
    }

    async fn answer(&self, op: Op) -> Result<EventKind, SandboxError> {
        self.send(op, true).await?.answer().await
    }

    /// Start a process. Returns as soon as the request is sent; read its
    /// output from the handle.
    ///
    /// The exec runs on one connection, which the server closes 60 s after
    /// its token expires unless the session renews the token in band. A
    /// session that mints tokens does so before every expiry, so on a server
    /// that supports `reauth` the exec runs with the timeout it asked for
    /// (the agent caps it at the sandbox TTL).
    ///
    /// Without in-band renewal: a session built from a fixed token refuses
    /// a `timeout_s` above [`MAX_EXEC_TIMEOUT_SECONDS`] with
    /// [`SandboxError::ExecTimeoutTooLong`] before anything is sent (run
    /// such work detached and poll for its result instead). When the current
    /// connection has too little time left for the timeout (the server
    /// default when unset), the session opens a fresh one if that would have
    /// enough; otherwise the timeout is shortened to the time left, minus a
    /// little headroom, so the exec ends with `exited.timed_out` rather than
    /// a dropped connection. [`ExecHandle::timeout_s`] reports the timeout
    /// used.
    pub async fn exec(&self, op: ExecOp) -> Result<ExecHandle, SandboxError> {
        op.validate()
            .map_err(|e| SandboxError::InvalidArgument(e.to_string()))?;
        if !self.inner.tokens.can_refresh() {
            check_exec_timeout(op.timeout_s)?;
        }
        let stream = self.send(Op::Exec(op), true).await?;
        let controller = ExecController {
            conn: Arc::clone(&stream.conn),
            id: stream.id.clone(),
            control_timeout: self.inner.options.control_timeout,
        };
        let timeout_s = stream
            .exec_timeout_s
            .unwrap_or(DEFAULT_EXEC_TIMEOUT_SECONDS);
        Ok(ExecHandle {
            stream,
            controller,
            timeout_s,
        })
    }

    /// Run a process to completion and collect its output.
    pub async fn run(&self, op: ExecOp) -> Result<ExecOutput, SandboxError> {
        self.exec(op).await?.wait().await
    }

    /// Run `argv` (no shell) to completion.
    pub async fn run_command<I, S>(&self, argv: I) -> Result<ExecOutput, SandboxError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.run(ExecOp {
            cmd: Some(argv.into_iter().map(Into::into).collect()),
            ..Default::default()
        })
        .await
    }

    /// Read up to `length` bytes of `path` from `offset`.
    pub async fn read_file_range(
        &self,
        path: &str,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, SandboxError> {
        let mut stream = self
            .send(
                Op::ReadFile(ReadFileOp {
                    path: path.to_string(),
                    offset: Some(offset),
                    length: Some(length),
                }),
                true,
            )
            .await?;
        let mut out = Vec::new();
        loop {
            match stream.next().await? {
                Some(EventKind::File { data, eof }) => {
                    out.extend(decode(&data)?);
                    if eof {
                        return Ok(out);
                    }
                }
                Some(EventKind::Error { code, message }) => {
                    return Err(SandboxError::Op { code, message })
                }
                Some(other) => {
                    return Err(SandboxError::Protocol(format!(
                        "unexpected {} event for read_file",
                        event_name(&other)
                    )))
                }
                None => return Err(SandboxError::Protocol("read_file ended without eof".into())),
            }
        }
    }

    /// Read a whole file, in [`DEFAULT_FILE_CHUNK_BYTES`] requests.
    pub async fn read_file(&self, path: &str) -> Result<Vec<u8>, SandboxError> {
        let mut out = Vec::new();
        loop {
            let chunk = self
                .read_file_range(path, out.len() as u64, DEFAULT_FILE_CHUNK_BYTES)
                .await?;
            let short = (chunk.len() as u64) < DEFAULT_FILE_CHUNK_BYTES;
            out.extend(chunk);
            if short {
                return Ok(out);
            }
        }
    }

    async fn write_chunk(
        &self,
        path: &str,
        data: &[u8],
        mode: Option<u32>,
        append: bool,
    ) -> Result<(), SandboxError> {
        match self
            .answer(Op::WriteFile(WriteFileOp {
                path: path.to_string(),
                data: BASE64.encode(data),
                mode,
                append: Some(append),
            }))
            .await?
        {
            EventKind::Ok {} => Ok(()),
            other => Err(SandboxError::Protocol(format!(
                "unexpected {} answer to write_file",
                event_name(&other)
            ))),
        }
    }

    /// Create or replace `path` with `data` (sent in
    /// [`DEFAULT_FILE_CHUNK_BYTES`] frames). `mode` applies to a new file.
    pub async fn write_file(
        &self,
        path: &str,
        data: &[u8],
        mode: Option<u32>,
    ) -> Result<(), SandboxError> {
        let mut chunks = data.chunks(DEFAULT_FILE_CHUNK_BYTES as usize);
        let first = chunks.next().unwrap_or(&[]);
        self.write_chunk(path, first, mode, false).await?;
        for chunk in chunks {
            self.write_chunk(path, chunk, None, true).await?;
        }
        Ok(())
    }

    /// Append `data` to `path`.
    pub async fn append_file(&self, path: &str, data: &[u8]) -> Result<(), SandboxError> {
        for chunk in data.chunks(DEFAULT_FILE_CHUNK_BYTES as usize) {
            self.write_chunk(path, chunk, None, true).await?;
        }
        Ok(())
    }

    /// Metadata of `path` (symlinks are not followed).
    pub async fn stat(&self, path: &str) -> Result<FileStat, SandboxError> {
        match self
            .answer(Op::Stat(StatOp {
                path: path.to_string(),
            }))
            .await?
        {
            EventKind::Stat(stat) => Ok(stat),
            other => Err(SandboxError::Protocol(format!(
                "unexpected {} answer to stat",
                event_name(&other)
            ))),
        }
    }

    pub async fn list_dir(&self, path: &str) -> Result<Vec<DirEntry>, SandboxError> {
        match self
            .answer(Op::ListDir(ListDirOp {
                path: path.to_string(),
            }))
            .await?
        {
            EventKind::Dir { entries } => Ok(entries),
            other => Err(SandboxError::Protocol(format!(
                "unexpected {} answer to list_dir",
                event_name(&other)
            ))),
        }
    }

    async fn expect_ok(&self, op: Op) -> Result<(), SandboxError> {
        let name = op.name();
        match self.answer(op).await? {
            EventKind::Ok {} => Ok(()),
            other => Err(SandboxError::Protocol(format!(
                "unexpected {} answer to {name}",
                event_name(&other)
            ))),
        }
    }

    pub async fn mkdir(&self, path: &str, parents: bool) -> Result<(), SandboxError> {
        self.expect_ok(Op::Mkdir(MkdirOp {
            path: path.to_string(),
            parents: Some(parents),
        }))
        .await
    }

    pub async fn remove(&self, path: &str, recursive: bool) -> Result<(), SandboxError> {
        self.expect_ok(Op::Remove(RemoveOp {
            path: path.to_string(),
            recursive: Some(recursive),
        }))
        .await
    }

    pub async fn rename(&self, from: &str, to: &str) -> Result<(), SandboxError> {
        self.expect_ok(Op::Rename(RenameOp {
            from: from.to_string(),
            to: to.to_string(),
        }))
        .await
    }

    /// Round-trip an app-level `ping`; returns the server time (Unix ms).
    pub async fn ping(&self) -> Result<i64, SandboxError> {
        match self.send(Op::Ping {}, false).await?.answer().await? {
            EventKind::Pong { server_time } => Ok(server_time),
            other => Err(SandboxError::Protocol(format!(
                "unexpected {} answer to ping",
                event_name(&other)
            ))),
        }
    }

    /// Run a `transfer` op; returns the bytes moved, as last reported.
    pub async fn transfer(&self, op: TransferOp) -> Result<u64, SandboxError> {
        let mut stream = self.send(Op::Transfer(op), true).await?;
        let mut bytes = 0;
        loop {
            match stream.next().await? {
                Some(EventKind::TransferProgress { bytes: b }) => bytes = b,
                Some(EventKind::Ok {}) => return Ok(bytes),
                Some(EventKind::Error { code, message }) => {
                    return Err(SandboxError::Op { code, message })
                }
                Some(other) => {
                    return Err(SandboxError::Protocol(format!(
                        "unexpected {} event for transfer",
                        event_name(&other)
                    )))
                }
                None => return Err(SandboxError::Protocol("transfer ended without ok".into())),
            }
        }
    }

    fn client(&self) -> Result<&Arc<TemplarClient>, SandboxError> {
        self.inner.client.as_ref().ok_or_else(|| {
            SandboxError::InvalidArgument(
                "presigned transfers need a session created with a TemplarClient".into(),
            )
        })
    }

    /// Copy sandbox file `path` to object key `key` (relative; the API
    /// prefixes the caller's tenant path). Presigns through the API, then
    /// the agent streams the file. Returns the bytes moved.
    pub async fn upload_to_object_store(&self, path: &str, key: &str) -> Result<u64, SandboxError> {
        let size = self.stat(path).await?.size;
        let presigned = self
            .client()?
            .presign_sandbox_object(
                &self.inner.sandbox_id,
                &PresignRequest {
                    direction: PresignDirection::Upload,
                    key: key.to_string(),
                    content_length: Some(size),
                },
            )
            .await?;
        self.transfer(TransferOp {
            direction: TransferDirection::Upload,
            path: path.to_string(),
            url: presigned.url,
            method: presigned.method,
            headers: presigned.headers,
        })
        .await
    }

    /// Copy object key `key` into sandbox file `path`. Returns the bytes
    /// moved.
    pub async fn download_from_object_store(
        &self,
        key: &str,
        path: &str,
    ) -> Result<u64, SandboxError> {
        let presigned = self
            .client()?
            .presign_sandbox_object(
                &self.inner.sandbox_id,
                &PresignRequest {
                    direction: PresignDirection::Download,
                    key: key.to_string(),
                    content_length: None,
                },
            )
            .await?;
        self.transfer(TransferOp {
            direction: TransferDirection::Download,
            path: path.to_string(),
            url: presigned.url,
            method: presigned.method,
            headers: presigned.headers,
        })
        .await
    }

    /// Renew the token now (normally automatic before expiry): in band on
    /// the open connection when the server supports it, else by switching
    /// new ops to a new connection.
    pub async fn refresh_token(&self) -> Result<(), SandboxError> {
        if !self.inner.tokens.can_refresh() {
            return Err(SandboxError::TokenExpired);
        }
        self.inner.refresh().await
    }

    /// Close the session. Ops still in flight fail with
    /// [`SandboxError::Disconnected`]; later calls fail with
    /// [`SandboxError::Closed`].
    pub async fn close(&self) {
        self.inner.closed.store(true, Ordering::Release);
        if let Some(task) = self
            .inner
            .refresher
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            task.abort();
        }
        if let Some(conn) = self.inner.current.lock().await.take() {
            conn.close();
        }
    }
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
