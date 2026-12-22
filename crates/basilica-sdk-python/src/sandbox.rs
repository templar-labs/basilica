//! Native sandbox bindings (beta).
//!
//! Every operation is non-blocking: it starts a task on the client's tokio
//! runtime and returns a [`NativeTask`] at once. When the task finishes it
//! calls the Python `callback(ok, value)` once: `ok=True` with the result, or
//! `ok=False` with an error tuple `(kind, code, status, message, retryable,
//! request_id)`. `basilica.sandbox` turns that into an awaitable (resolved
//! with `loop.call_soon_threadsafe`) or a blocking call, so an asyncio
//! program can run hundreds of sandbox ops without tying up executor
//! threads. Aborting the task (`NativeTask.abort`) drops the operation; an
//! aborted task never calls back.
//!
//! Structured results cross the boundary as JSON strings validated against
//! `basilica_protocol` types, matching the `rl_*` methods; file data crosses
//! as `bytes`. Tokens stay inside [`PySandboxToken`] until `reveal()`.

use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use basilica_sdk::error::code_str;
use basilica_sdk::sandbox::{
    wire_code_str, CreateSandboxRequest, CreateTokenRequest, ExecController, ExecEvent, ExecHandle,
    ExecOp, SandboxError, SandboxSession, SandboxToken, SessionOptions, Signal, TokenScope,
    WireErrorCode,
};
use basilica_sdk::{ApiError, BasilicaClient as RustClient, SandboxErrorCode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use tokio::runtime::Runtime;
use tokio::task::AbortHandle;

/// A tokio runtime shared by a client and the sessions it opened.
///
/// The last owner may be a callback running on one of the runtime's own
/// worker threads (a Python object released there), where a blocking
/// `Runtime` drop panics; shutting down in the background is always allowed.
pub(crate) struct SharedRuntime(Option<Runtime>);

impl SharedRuntime {
    pub(crate) fn new() -> std::io::Result<Self> {
        Runtime::new().map(|rt| Self(Some(rt)))
    }
}

impl std::ops::Deref for SharedRuntime {
    type Target = Runtime;

    fn deref(&self) -> &Runtime {
        // Only `Drop` takes the runtime, and nothing can deref after it.
        self.0
            .as_ref()
            .expect("runtime is present until SharedRuntime is dropped")
    }
}

impl Drop for SharedRuntime {
    fn drop(&mut self) {
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

/// An error on its way to Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeError {
    pub kind: &'static str,
    pub code: Option<String>,
    pub status: Option<u16>,
    pub message: String,
    pub retryable: bool,
    pub request_id: Option<String>,
}

impl NativeError {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            code: None,
            status: None,
            message: message.into(),
            retryable: false,
            request_id: None,
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new("invalid", message)
    }
}

impl From<ApiError> for NativeError {
    fn from(error: ApiError) -> Self {
        let retryable = error.is_retryable();
        let message = error.to_string();
        let mut out = match error {
            ApiError::InsufficientBalance { message } => Self {
                code: Some("insufficient_balance".into()),
                status: Some(402),
                ..Self::new("insufficient_balance", message)
            },
            ApiError::Sandbox {
                status,
                code,
                message,
                request_id,
            } => {
                let kind = match (code, status) {
                    (SandboxErrorCode::InsufficientBalance, _) => "insufficient_balance",
                    (SandboxErrorCode::SandboxesDisabled, _) => "disabled",
                    (_, 401) => "authentication",
                    (_, 403) => "authorization",
                    (_, 404) => "not_found",
                    (_, 409) => "conflict",
                    (_, 429) => "rate_limited",
                    (_, 400 | 422) => "invalid",
                    _ => "api",
                };
                Self {
                    code: Some(code_str(code).to_string()),
                    status: Some(status),
                    request_id: Some(request_id),
                    ..Self::new(kind, message)
                }
            }
            ApiError::Authentication { .. } | ApiError::MissingAuthentication { .. } => {
                Self::new("authentication", message)
            }
            ApiError::Authorization { .. } => Self::new("authorization", message),
            ApiError::NotFound { .. } => Self::new("not_found", message),
            ApiError::InvalidRequest { .. } | ApiError::BadRequest { .. } => {
                Self::new("invalid", message)
            }
            ApiError::Conflict { .. } => Self::new("conflict", message),
            ApiError::RateLimitExceeded => Self::new("rate_limited", message),
            ApiError::Timeout => Self::new("timeout", message),
            ApiError::HttpClient(_) | ApiError::ServiceUnavailable => Self::new("network", message),
            ApiError::ApiResponse { status, .. } => Self {
                status: Some(status),
                ..Self::new("api", message)
            },
            _ => Self::new("api", message),
        };
        out.retryable = retryable;
        out
    }
}

impl From<SandboxError> for NativeError {
    fn from(error: SandboxError) -> Self {
        let message = error.to_string();
        match error {
            SandboxError::Api(api) => api.into(),
            SandboxError::Host(_)
            | SandboxError::InvalidArgument(_)
            | SandboxError::ExecTimeoutTooLong { .. } => Self::invalid(message),
            SandboxError::Unauthorized { status } => Self {
                status: Some(status),
                ..Self::new("authentication", message)
            },
            SandboxError::Connect(_) => Self {
                retryable: true,
                ..Self::new("network", message)
            },
            SandboxError::Op { code, .. } => Self {
                code: Some(wire_code_str(code).to_string()),
                retryable: code == WireErrorCode::TooManyOps,
                ..Self::new("op", message)
            },
            SandboxError::Disconnected(info) => Self {
                status: info.code,
                retryable: true,
                ..Self::new("disconnected", message)
            },
            SandboxError::Timeout(_) => Self::new("timeout", message),
            SandboxError::Closed => Self::new("closed", message),
            SandboxError::TokenExpired => Self::new("token_expired", message),
            SandboxError::UnsupportedProtocol(_) | SandboxError::Protocol(_) => {
                Self::new("protocol", message)
            }
        }
    }
}

type NativeResult<T> = Result<T, NativeError>;
type Convert<T> = fn(Python<'_>, T) -> PyResult<Py<PyAny>>;

/// A running native operation.
#[pyclass(module = "basilica._basilica", frozen)]
pub struct NativeTask {
    handle: AbortHandle,
}

#[pymethods]
impl NativeTask {
    /// Stop the operation. Its callback will not be called.
    fn abort(&self) {
        self.handle.abort();
    }

    fn done(&self) -> bool {
        self.handle.is_finished()
    }
}

fn error_tuple(py: Python<'_>, e: NativeError) -> PyResult<Py<PyAny>> {
    let tuple = PyTuple::new(
        py,
        [
            e.kind.into_pyobject(py)?.into_any(),
            e.code.into_pyobject(py)?.into_any(),
            e.status.into_pyobject(py)?.into_any(),
            e.message.into_pyobject(py)?.into_any(),
            pyo3::types::PyBool::new(py, e.retryable)
                .to_owned()
                .into_any(),
            e.request_id.into_pyobject(py)?.into_any(),
        ],
    )?;
    Ok(tuple.into_any().unbind())
}

/// Run `future` on `runtime` and report its outcome to `callback`.
fn spawn_call<T, F>(
    runtime: &Runtime,
    callback: Py<PyAny>,
    future: F,
    convert: Convert<T>,
) -> NativeTask
where
    T: Send + 'static,
    F: Future<Output = NativeResult<T>> + Send + 'static,
{
    let join = runtime.spawn(async move {
        let outcome = future.await;
        Python::attach(|py| {
            let args = match outcome {
                Ok(value) => match convert(py, value) {
                    Ok(obj) => Ok((true, obj)),
                    Err(e) => error_tuple(py, NativeError::new("internal", e.to_string()))
                        .map(|t| (false, t)),
                },
                Err(e) => error_tuple(py, e).map(|t| (false, t)),
            };
            let result = args.and_then(|args| callback.call1(py, args));
            if let Err(err) = result {
                err.write_unraisable(py, None);
            }
        });
    });
    NativeTask {
        handle: join.abort_handle(),
    }
}

fn none(py: Python<'_>, _: ()) -> PyResult<Py<PyAny>> {
    Ok(py.None())
}

fn string(py: Python<'_>, value: String) -> PyResult<Py<PyAny>> {
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

fn bytes(py: Python<'_>, value: Vec<u8>) -> PyResult<Py<PyAny>> {
    Ok(PyBytes::new(py, &value).into_any().unbind())
}

fn integer(py: Python<'_>, value: i64) -> PyResult<Py<PyAny>> {
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

fn json<T: serde::Serialize>(value: &T) -> NativeResult<String> {
    serde_json::to_string(value).map_err(|e| NativeError::new("internal", e.to_string()))
}

fn parse<T: serde::de::DeserializeOwned>(what: &str, body: &str) -> PyResult<T> {
    serde_json::from_str(body).map_err(|e| PyValueError::new_err(format!("invalid {what}: {e}")))
}

fn duration(what: &str, seconds: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|d| !d.is_zero())
        .ok_or_else(|| {
            PyValueError::new_err(format!("{what} must be a positive number of seconds"))
        })
}

/// A data-plane token. `repr()` never shows the secret; `reveal()` does.
#[pyclass(module = "basilica._basilica", name = "SandboxToken", frozen)]
pub struct PySandboxToken {
    token: SandboxToken,
    host: String,
}

#[pymethods]
impl PySandboxToken {
    /// The bearer token. Send it only as the WebSocket subprotocol
    /// `bearer.<token>` to `host`; never log it or put it in a URL.
    fn reveal(&self) -> String {
        self.token.expose_secret().to_string()
    }

    /// Expiry as an RFC 3339 timestamp.
    #[getter]
    fn expires_at(&self) -> String {
        self.token.expires_at().to_rfc3339()
    }

    /// The sandbox host the token is valid for.
    #[getter]
    fn host(&self) -> String {
        self.host.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "SandboxToken(host={:?}, expires_at={:?}, token=<redacted>)",
            self.host,
            self.expires_at()
        )
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

/// Control-plane calls and session setup (`BasilicaClient._sandboxes()`).
#[pyclass(module = "basilica._basilica", frozen)]
pub struct NativeSandboxes {
    client: Arc<RustClient>,
    runtime: Arc<SharedRuntime>,
}

impl NativeSandboxes {
    pub(crate) fn new(client: Arc<RustClient>, runtime: Arc<SharedRuntime>) -> Self {
        Self { client, runtime }
    }
}

#[pymethods]
impl NativeSandboxes {
    /// `request_json` must match `CreateSandboxRequest`. Resolves to the
    /// sandbox as JSON; the create response's token is discarded (sessions
    /// mint their own).
    #[pyo3(signature = (request_json, idempotency_key, callback))]
    fn create(
        &self,
        request_json: &str,
        idempotency_key: Option<String>,
        callback: Py<PyAny>,
    ) -> PyResult<NativeTask> {
        let request: CreateSandboxRequest = parse("sandbox request", request_json)?;
        let client = Arc::clone(&self.client);
        Ok(spawn_call(
            &self.runtime,
            callback,
            async move {
                let created = client
                    .create_sandbox(&request, idempotency_key.as_deref())
                    .await?;
                json(&created.sandbox)
            },
            string,
        ))
    }

    fn get(&self, id: String, callback: Py<PyAny>) -> NativeTask {
        let client = Arc::clone(&self.client);
        spawn_call(
            &self.runtime,
            callback,
            async move { json(&client.get_sandbox(&id).await?) },
            string,
        )
    }

    /// Every sandbox (all pages), optionally of one job, as a JSON array.
    #[pyo3(signature = (job_id, callback))]
    fn list(&self, job_id: Option<String>, callback: Py<PyAny>) -> NativeTask {
        let client = Arc::clone(&self.client);
        spawn_call(
            &self.runtime,
            callback,
            async move { json(&client.list_all_sandboxes(job_id.as_deref()).await?) },
            string,
        )
    }

    fn delete(&self, id: String, callback: Py<PyAny>) -> NativeTask {
        let client = Arc::clone(&self.client);
        spawn_call(
            &self.runtime,
            callback,
            async move { Ok(client.delete_sandbox(&id).await?) },
            none,
        )
    }

    /// Resolves to the number of sandboxes being deleted.
    fn delete_by_job(&self, job_id: String, callback: Py<PyAny>) -> NativeTask {
        let client = Arc::clone(&self.client);
        spawn_call(
            &self.runtime,
            callback,
            async move {
                let deleted = client.delete_sandboxes_by_job(&job_id).await?;
                Ok(i64::from(deleted.deleted))
            },
            integer,
        )
    }

    /// `request_json` must match `CreateTokenRequest`. Resolves to a
    /// `SandboxToken`.
    fn token(&self, id: String, request_json: &str, callback: Py<PyAny>) -> PyResult<NativeTask> {
        let request: CreateTokenRequest = parse("token request", request_json)?;
        let client = Arc::clone(&self.client);
        fn convert(py: Python<'_>, token: PySandboxToken) -> PyResult<Py<PyAny>> {
            Ok(Py::new(py, token)?.into_any())
        }
        Ok(spawn_call(
            &self.runtime,
            callback,
            async move {
                let grant = client.create_sandbox_token(&id, &request).await?;
                Ok(PySandboxToken {
                    token: grant.token,
                    host: grant.host,
                })
            },
            convert,
        ))
    }

    fn revoke_tokens(&self, id: String, callback: Py<PyAny>) -> NativeTask {
        let client = Arc::clone(&self.client);
        spawn_call(
            &self.runtime,
            callback,
            async move { Ok(client.revoke_sandbox_tokens(&id).await?) },
            none,
        )
    }

    /// Poll until running; fails on a terminal phase or after `timeout_s`.
    fn wait_running(
        &self,
        id: String,
        timeout_s: f64,
        poll_s: f64,
        callback: Py<PyAny>,
    ) -> PyResult<NativeTask> {
        let timeout = duration("timeout", timeout_s)?;
        let poll = duration("poll interval", poll_s)?;
        let client = Arc::clone(&self.client);
        Ok(spawn_call(
            &self.runtime,
            callback,
            async move { json(&client.wait_for_sandbox_running(&id, timeout, poll).await?) },
            string,
        ))
    }

    /// Open a data-plane session to `<id>.<domain>`. Tokens are minted (and
    /// refreshed) through the client. Resolves to a `NativeSession`.
    ///
    /// `loopback_endpoint`, when set to `(host, port)`, connects with plain
    /// `ws://` to that loopback IP address while still validating
    /// `<id>.<domain>` and sending it as the `Host` header. Non-loopback
    /// addresses are refused.
    #[pyo3(signature = (
        id, domain, callback, *, scopes=None, token_ttl_s=None, connect_timeout_s=None,
        keepalive_s=None, refresh_margin_s=None, control_timeout_s=None,
        loopback_endpoint=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn connect(
        &self,
        id: String,
        domain: &str,
        callback: Py<PyAny>,
        scopes: Option<Vec<String>>,
        token_ttl_s: Option<u32>,
        connect_timeout_s: Option<f64>,
        keepalive_s: Option<f64>,
        refresh_margin_s: Option<f64>,
        control_timeout_s: Option<f64>,
        loopback_endpoint: Option<(String, u16)>,
    ) -> PyResult<NativeTask> {
        let mut options =
            SessionOptions::new(domain).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Some(scopes) = scopes {
            let scopes = scopes
                .into_iter()
                .map(|s| {
                    serde_json::from_value::<TokenScope>(serde_json::Value::String(s.clone()))
                        .map_err(|_| PyValueError::new_err(format!("unknown token scope {s:?}")))
                })
                .collect::<PyResult<Vec<_>>>()?;
            options = options.token_scopes(scopes);
        }
        if let Some(ttl) = token_ttl_s {
            options = options.token_ttl_seconds(ttl);
        }
        if let Some(s) = connect_timeout_s {
            options = options.connect_timeout(duration("connect timeout", s)?);
        }
        if let Some(s) = keepalive_s {
            options = options.keepalive_interval(duration("keepalive interval", s)?);
        }
        if let Some(s) = refresh_margin_s {
            options = options.refresh_margin(duration("refresh margin", s)?);
        }
        if let Some(s) = control_timeout_s {
            options = options.control_timeout(duration("control timeout", s)?);
        }
        if let Some((host, port)) = loopback_endpoint {
            let addr = parse_loopback_endpoint(&host, port).map_err(PyValueError::new_err)?;
            options = options
                .insecure_loopback_endpoint(addr)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        let client = Arc::clone(&self.client);
        let runtime = Arc::clone(&self.runtime);
        let session_runtime = Arc::clone(&self.runtime);
        fn convert(py: Python<'_>, session: NativeSession) -> PyResult<Py<PyAny>> {
            Ok(Py::new(py, session)?.into_any())
        }
        Ok(spawn_call(
            &runtime,
            callback,
            async move {
                let session = SandboxSession::connect(client, &id, options).await?;
                Ok(NativeSession {
                    inner: Arc::new(session),
                    runtime: session_runtime,
                })
            },
            convert,
        ))
    }
}

/// An open data-plane session.
#[pyclass(module = "basilica._basilica", frozen)]
pub struct NativeSession {
    inner: Arc<SandboxSession>,
    runtime: Arc<SharedRuntime>,
}

impl NativeSession {
    fn call<T, F, Fut>(&self, callback: Py<PyAny>, op: F, convert: Convert<T>) -> NativeTask
    where
        T: Send + 'static,
        F: FnOnce(Arc<SandboxSession>) -> Fut,
        Fut: Future<Output = Result<T, SandboxError>> + Send + 'static,
    {
        let future = op(Arc::clone(&self.inner));
        spawn_call(
            &self.runtime,
            callback,
            async move { future.await.map_err(NativeError::from) },
            convert,
        )
    }
}

type RunResult = (Vec<u8>, Vec<u8>, Vec<u8>, String, u32);

#[pymethods]
impl NativeSession {
    #[getter]
    fn sandbox_id(&self) -> String {
        self.inner.sandbox_id().to_string()
    }

    /// Start `op_json` (an `ExecOp`). Resolves to a `NativeExec` stream.
    fn exec(&self, op_json: &str, callback: Py<PyAny>) -> PyResult<NativeTask> {
        let op: ExecOp = parse("exec op", op_json)?;
        let runtime = Arc::clone(&self.runtime);
        fn convert(py: Python<'_>, exec: NativeExec) -> PyResult<Py<PyAny>> {
            Ok(Py::new(py, exec)?.into_any())
        }
        Ok(self.call(
            callback,
            |s| async move {
                let handle = s.exec(op).await?;
                Ok(NativeExec {
                    id: handle.id().to_string(),
                    timeout_s: handle.timeout_s(),
                    controller: handle.controller(),
                    handle: Arc::new(tokio::sync::Mutex::new(handle)),
                    runtime,
                })
            },
            convert,
        ))
    }

    /// Run `op_json` to completion. Resolves to `(stdout, stderr, output,
    /// exited_json, timeout_s)`.
    fn run(&self, op_json: &str, callback: Py<PyAny>) -> PyResult<NativeTask> {
        let op: ExecOp = parse("exec op", op_json)?;
        fn convert(py: Python<'_>, r: RunResult) -> PyResult<Py<PyAny>> {
            let tuple = (
                PyBytes::new(py, &r.0),
                PyBytes::new(py, &r.1),
                PyBytes::new(py, &r.2),
                r.3,
                r.4,
            );
            Ok(tuple.into_pyobject(py)?.into_any().unbind())
        }
        Ok(self.call(
            callback,
            |s| async move {
                let handle = s.exec(op).await?;
                let timeout_s = handle.timeout_s();
                let out = handle.wait().await?;
                let exited = serde_json::to_string(&out.exited)
                    .map_err(|e| SandboxError::Protocol(e.to_string()))?;
                Ok((out.stdout, out.stderr, out.output, exited, timeout_s))
            },
            convert,
        ))
    }

    fn read_file(&self, path: String, callback: Py<PyAny>) -> NativeTask {
        self.call(callback, |s| async move { s.read_file(&path).await }, bytes)
    }

    fn read_file_range(
        &self,
        path: String,
        offset: u64,
        length: u64,
        callback: Py<PyAny>,
    ) -> NativeTask {
        self.call(
            callback,
            |s| async move { s.read_file_range(&path, offset, length).await },
            bytes,
        )
    }

    #[pyo3(signature = (path, data, mode, callback))]
    fn write_file(
        &self,
        path: String,
        data: &[u8],
        mode: Option<u32>,
        callback: Py<PyAny>,
    ) -> NativeTask {
        let data = data.to_vec();
        self.call(
            callback,
            |s| async move { s.write_file(&path, &data, mode).await },
            none,
        )
    }

    fn append_file(&self, path: String, data: &[u8], callback: Py<PyAny>) -> NativeTask {
        let data = data.to_vec();
        self.call(
            callback,
            |s| async move { s.append_file(&path, &data).await },
            none,
        )
    }

    /// Resolves to the `stat` event as JSON.
    fn stat(&self, path: String, callback: Py<PyAny>) -> NativeTask {
        self.call(
            callback,
            |s| async move {
                let stat = s.stat(&path).await?;
                serde_json::to_string(&stat).map_err(|e| SandboxError::Protocol(e.to_string()))
            },
            string,
        )
    }

    /// Resolves to the directory entries as a JSON array.
    fn list_dir(&self, path: String, callback: Py<PyAny>) -> NativeTask {
        self.call(
            callback,
            |s| async move {
                let entries = s.list_dir(&path).await?;
                serde_json::to_string(&entries).map_err(|e| SandboxError::Protocol(e.to_string()))
            },
            string,
        )
    }

    fn mkdir(&self, path: String, parents: bool, callback: Py<PyAny>) -> NativeTask {
        self.call(
            callback,
            |s| async move { s.mkdir(&path, parents).await },
            none,
        )
    }

    fn remove(&self, path: String, recursive: bool, callback: Py<PyAny>) -> NativeTask {
        self.call(
            callback,
            |s| async move { s.remove(&path, recursive).await },
            none,
        )
    }

    fn rename(&self, src: String, dst: String, callback: Py<PyAny>) -> NativeTask {
        self.call(
            callback,
            |s| async move { s.rename(&src, &dst).await },
            none,
        )
    }

    /// Resolves to the agent's clock in Unix milliseconds.
    fn ping(&self, callback: Py<PyAny>) -> NativeTask {
        self.call(callback, |s| async move { s.ping().await }, integer)
    }

    /// Upload sandbox file `path` to object key `key` (presigned by the
    /// API). Resolves to the bytes transferred.
    fn upload_to_object_store(&self, path: String, key: String, callback: Py<PyAny>) -> NativeTask {
        self.call(
            callback,
            |s| async move {
                let n = s.upload_to_object_store(&path, &key).await?;
                Ok(i64::try_from(n).unwrap_or(i64::MAX))
            },
            integer,
        )
    }

    /// Download object key `key` into sandbox file `path`.
    fn download_from_object_store(
        &self,
        key: String,
        path: String,
        callback: Py<PyAny>,
    ) -> NativeTask {
        self.call(
            callback,
            |s| async move {
                let n = s.download_from_object_store(&key, &path).await?;
                Ok(i64::try_from(n).unwrap_or(i64::MAX))
            },
            integer,
        )
    }

    /// Mint a new token now and move new ops to a fresh connection.
    fn refresh_token(&self, callback: Py<PyAny>) -> NativeTask {
        self.call(callback, |s| async move { s.refresh_token().await }, none)
    }

    /// Close the session; in-flight ops fail.
    fn close(&self, callback: Py<PyAny>) -> NativeTask {
        self.call(
            callback,
            |s| async move {
                s.close().await;
                Ok(())
            },
            none,
        )
    }
}

/// A running exec. Events are read one at a time with `next_event`;
/// control calls (stdin, signal, cancel) may run concurrently with it.
/// Dropping an unfinished exec cancels the remote process.
#[pyclass(module = "basilica._basilica", frozen)]
pub struct NativeExec {
    id: String,
    timeout_s: u32,
    handle: Arc<tokio::sync::Mutex<ExecHandle>>,
    controller: ExecController,
    runtime: Arc<SharedRuntime>,
}

type EventValue = Option<(&'static str, EventPayload)>;

enum EventPayload {
    Pid(u32),
    Data(Vec<u8>),
    Exited(String),
}

fn event_to_py(py: Python<'_>, event: EventValue) -> PyResult<Py<PyAny>> {
    let Some((kind, payload)) = event else {
        return Ok(py.None());
    };
    let payload: Py<PyAny> = match payload {
        EventPayload::Pid(pid) => pid.into_pyobject(py)?.into_any().unbind(),
        EventPayload::Data(data) => PyBytes::new(py, &data).into_any().unbind(),
        EventPayload::Exited(json) => json.into_pyobject(py)?.into_any().unbind(),
    };
    Ok((kind, payload).into_pyobject(py)?.into_any().unbind())
}

impl NativeExec {
    fn control<F, Fut>(&self, callback: Py<PyAny>, op: F) -> NativeTask
    where
        F: FnOnce(ExecController) -> Fut,
        Fut: Future<Output = Result<(), SandboxError>> + Send + 'static,
    {
        let future = op(self.controller.clone());
        spawn_call(
            &self.runtime,
            callback,
            async move { future.await.map_err(NativeError::from) },
            none,
        )
    }
}

#[pymethods]
impl NativeExec {
    #[getter]
    fn id(&self) -> String {
        self.id.clone()
    }

    #[getter]
    fn timeout_s(&self) -> u32 {
        self.timeout_s
    }

    /// Resolves to `("started", pid)`, `("stdout" | "stderr" | "output",
    /// bytes)`, `("exited", exited_json)`, or `None` after `exited`.
    fn next_event(&self, callback: Py<PyAny>) -> NativeTask {
        let handle = Arc::clone(&self.handle);
        spawn_call(
            &self.runtime,
            callback,
            async move {
                let event = handle.lock().await.next_event().await?;
                Ok(match event {
                    None => None,
                    Some(ExecEvent::Started { pid }) => Some(("started", EventPayload::Pid(pid))),
                    Some(ExecEvent::Stdout(d)) => Some(("stdout", EventPayload::Data(d))),
                    Some(ExecEvent::Stderr(d)) => Some(("stderr", EventPayload::Data(d))),
                    Some(ExecEvent::Output(d)) => Some(("output", EventPayload::Data(d))),
                    Some(ExecEvent::Exited(exited)) => {
                        Some(("exited", EventPayload::Exited(json(&exited)?)))
                    }
                })
            },
            event_to_py,
        )
    }

    fn write_stdin(&self, data: &[u8], callback: Py<PyAny>) -> NativeTask {
        let data = data.to_vec();
        self.control(callback, |c| async move { c.write_stdin(&data).await })
    }

    fn close_stdin(&self, callback: Py<PyAny>) -> NativeTask {
        self.control(callback, |c| async move { c.close_stdin().await })
    }

    /// `signal` is one of `TERM`, `KILL`, `INT`, `HUP`.
    fn signal(&self, signal: &str, callback: Py<PyAny>) -> PyResult<NativeTask> {
        let signal: Signal =
            serde_json::from_value(serde_json::Value::String(signal.to_ascii_uppercase()))
                .map_err(|_| {
                    PyValueError::new_err(format!(
                        "unsupported signal {signal:?}: expected TERM, KILL, INT or HUP"
                    ))
                })?;
        Ok(self.control(callback, |c| async move { c.signal(signal).await }))
    }

    fn cancel(&self, callback: Py<PyAny>) -> NativeTask {
        self.control(callback, |c| async move { c.cancel().await })
    }
}

fn parse_loopback_endpoint(host: &str, port: u16) -> Result<SocketAddr, String> {
    if port == 0 {
        return Err("loopback_endpoint port must be between 1 and 65535".into());
    }
    let trimmed = host.trim();
    let ip: IpAddr = trimmed.parse().map_err(|_| {
        format!(
            "loopback_endpoint host must be a loopback IP address (e.g. 127.0.0.1 or ::1), got {host:?}"
        )
    })?;
    if !ip.is_loopback() {
        return Err(format!(
            "plain ws:// is only allowed to a loopback address, not {ip}"
        ));
    }
    Ok(SocketAddr::new(ip, port))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeTask>()?;
    m.add_class::<PySandboxToken>()?;
    m.add_class::<NativeSandboxes>()?;
    m.add_class::<NativeSession>()?;
    m.add_class::<NativeExec>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_errors_keep_their_kind_code_and_request_id() {
        let e = NativeError::from(ApiError::Sandbox {
            status: 404,
            code: SandboxErrorCode::NotFound,
            message: "no such sandbox".into(),
            request_id: "req-1".into(),
        });
        assert_eq!(e.kind, "not_found");
        assert_eq!(e.code.as_deref(), Some("not_found"));
        assert_eq!(e.status, Some(404));
        assert_eq!(e.request_id.as_deref(), Some("req-1"));

        let e = NativeError::from(ApiError::Sandbox {
            status: 429,
            code: SandboxErrorCode::RateLimited,
            message: "slow down".into(),
            request_id: "r".into(),
        });
        assert_eq!(e.kind, "rate_limited");
        assert!(e.retryable);

        let e = NativeError::from(ApiError::InsufficientBalance {
            message: "low".into(),
        });
        assert_eq!((e.kind, e.status), ("insufficient_balance", Some(402)));

        let e = NativeError::from(ApiError::Sandbox {
            status: 404,
            code: SandboxErrorCode::SandboxesDisabled,
            message: "off".into(),
            request_id: "r".into(),
        });
        assert_eq!(e.kind, "disabled");
    }

    #[test]
    fn session_errors_map_to_stable_kinds() {
        let op = NativeError::from(SandboxError::Op {
            code: WireErrorCode::NotFound,
            message: "missing".into(),
        });
        assert_eq!((op.kind, op.code.as_deref()), ("op", Some("not_found")));
        assert!(!op.retryable);
        let busy = NativeError::from(SandboxError::Op {
            code: WireErrorCode::TooManyOps,
            message: "busy".into(),
        });
        assert!(busy.retryable);
        assert_eq!(NativeError::from(SandboxError::Closed).kind, "closed");
        assert_eq!(
            NativeError::from(SandboxError::TokenExpired).kind,
            "token_expired"
        );
        let too_long = NativeError::from(SandboxError::ExecTimeoutTooLong {
            requested_s: 3_600,
            max_s: 960,
        });
        assert_eq!(too_long.kind, "invalid");
        assert!(
            too_long.message.contains("detached"),
            "{}",
            too_long.message
        );
        assert_eq!(
            NativeError::from(SandboxError::InvalidArgument("x".into())).kind,
            "invalid"
        );
        assert_eq!(
            NativeError::from(SandboxError::Unauthorized { status: 401 }).status,
            Some(401)
        );
        assert_eq!(
            NativeError::from(SandboxError::Api(ApiError::Authorization {
                message: "no".into()
            }))
            .kind,
            "authorization"
        );
    }

    #[test]
    fn shared_runtime_can_be_dropped_on_its_own_worker() {
        let runtime = Arc::new(SharedRuntime::new().unwrap());
        let inside = Arc::clone(&runtime);
        let (go_tx, go_rx) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        runtime.spawn(async move {
            let _ = go_rx.await;
            // The last reference, released on a worker thread: a blocking
            // runtime drop would panic here and `done` would never be sent.
            drop(inside);
            let _ = done_tx.send(());
        });
        drop(runtime);
        go_tx.send(()).unwrap();
        done_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    }

    #[test]
    fn durations_must_be_positive() {
        assert!(duration("t", 1.5).is_ok());
        assert!(duration("t", 0.0).is_err());
        assert!(duration("t", -1.0).is_err());
        assert!(duration("t", f64::NAN).is_err());
    }

    #[test]
    fn loopback_endpoint_allows_only_loopback_ips_with_nonzero_port() {
        assert_eq!(
            parse_loopback_endpoint("127.0.0.1", 8443).unwrap(),
            "127.0.0.1:8443".parse::<SocketAddr>().unwrap()
        );
        assert_eq!(
            parse_loopback_endpoint("::1", 8443).unwrap(),
            "[::1]:8443".parse::<SocketAddr>().unwrap()
        );
        assert!(parse_loopback_endpoint("127.0.0.1", 0).is_err());
        assert!(parse_loopback_endpoint("10.0.0.1", 8443).is_err());
        assert!(parse_loopback_endpoint("192.168.1.1", 8443).is_err());
        assert!(parse_loopback_endpoint("localhost", 8443).is_err());
        assert!(parse_loopback_endpoint("example.com", 443).is_err());
    }
}
