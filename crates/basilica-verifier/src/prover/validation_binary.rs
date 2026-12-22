//! Binary Validation Module
//!
//! Handles the execution and parsing of Veritas verifier outputs for hardware attestation.
//!
//! The Veritas verifier runs as a separate local process that the verifier
//! service starts and talks to over a private Unix socket (mode 0600, in a
//! directory only this user can enter). The service refuses to run
//! verification against a Veritas build that lacks any capability in
//! [`REQUIRED_CAPABILITIES`], so an old binary cannot silently undo the pinned
//! host keys and argv-only SSH of the current one.

use super::types::{
    BinaryCpuInfo, BinaryMemoryInfo, BinaryNetworkInfo, CompressedMatrix, CpuPowResult, GpuInfo,
    NodeResult, SmUtilizationStats, StoragePowResult, VerifierBinaryOutput,
};
use crate::ssh::NodeSshTarget;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::process::{Child, Command};
use tokio::sync::RwLock;
use tracing::{debug, error, info, warn};

// Import simplified process management utilities
use crate::os_process::{ProcessGroup, ProcessTerminator};

/// What a Veritas build must report on `/healthz` before it is used
pub const REQUIRED_CAPABILITIES: [&str; 5] = [
    "argv-ssh",
    "denied-cidrs",
    "pinned-known-hosts",
    "ssh-certificates",
    "unix-socket",
];

/// Largest response the client reads from the Veritas server
const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Why a Veritas run produced no usable result
#[derive(Debug, thiserror::Error)]
pub enum VeritasError {
    /// Veritas is not running: binaries not staged, process failed to start or answer
    #[error("veritas_failed: Veritas is not available: {0}")]
    Unavailable(String),
    /// The Veritas build lacks capabilities the verifier requires
    #[error("veritas_failed: Veritas lacks required capabilities: {0}")]
    MissingCapabilities(String),
    /// The node presented a host key other than the pinned one
    #[error("host_key_mismatch: the node presented a host key other than the pinned one")]
    HostKeyMismatch,
    /// The job failed for any other reason
    #[error("veritas_failed: {0}")]
    Failed(String),
}

impl VeritasError {
    /// The verification reason code this error maps to
    pub fn reason_code(&self) -> &'static str {
        match self {
            Self::HostKeyMismatch => "host_key_mismatch",
            _ => "veritas_failed",
        }
    }

    /// Classify a job failure message from the Veritas server (error code E504
    /// is its host-key mismatch)
    fn from_job_error(message: &str) -> Self {
        // The server's job error opens with the fixed text of its error code.
        // Anything after it, and anything that merely mentions the code, can
        // come from the node and is not trusted.
        let message = message
            .strip_prefix("CPU PoW failed: ")
            .or_else(|| message.strip_prefix("Storage PoW failed: "))
            .unwrap_or(message);
        if message.starts_with("E504: Host key mismatch") {
            Self::HostKeyMismatch
        } else {
            Self::Failed(message.chars().take(300).collect())
        }
    }
}

/// Request payload for validation server. The job names the node's pinned
/// host keys and certificate; the server runs only the executor it was started
/// with, so no executor path is sent.
#[derive(Debug, Clone, Serialize)]
struct ValidationRequest {
    ssh_host: String,
    ssh_port: u16,
    ssh_user: String,
    ssh_key: String,
    certificate_path: String,
    known_hosts_path: String,
    host_key_alias: String,
    timeout: u64,
}

/// Response from validation server job submission
#[derive(Debug, Clone, Deserialize)]
struct JobSubmissionResponse {
    job_id: String,
}

/// Job status response from validation server
#[derive(Debug, Clone, Deserialize)]
pub struct JobStatusResponse {
    #[allow(dead_code)]
    #[serde(default)]
    job_id: String,
    status: JobStatus,
    #[serde(default)]
    error: Option<String>,
}

/// Job status enum matching server implementation
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    StartingExecutor,
    Generated,
    Challenged,
    Verifying,
    Succeeded,
    Failed,
    Cancelled,
}

/// `/healthz` answer of the Veritas server
#[derive(Debug, Clone, Deserialize)]
pub struct HealthReport {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
}

impl HealthReport {
    /// Required capabilities the server does not report
    pub fn missing_capabilities(&self) -> Vec<&'static str> {
        REQUIRED_CAPABILITIES
            .iter()
            .copied()
            .filter(|required| !self.capabilities.iter().any(|c| c == required))
            .collect()
    }
}

/// A parsed HTTP response
#[derive(Debug)]
struct HttpResponse {
    status: u16,
    body: Vec<u8>,
}

impl HttpResponse {
    fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// Minimal HTTP/1.1 client over a Unix socket: one request per connection,
/// `Connection: close`, response bounded by [`MAX_RESPONSE_BYTES`].
#[derive(Debug, Clone)]
struct UnixHttp {
    socket: PathBuf,
}

impl UnixHttp {
    fn new(socket: &Path) -> Self {
        Self {
            socket: socket.to_path_buf(),
        }
    }

    async fn request(
        &self,
        method: &str,
        path: &str,
        json_body: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<HttpResponse> {
        tokio::time::timeout(timeout, self.request_inner(method, path, json_body))
            .await
            .map_err(|_| anyhow::anyhow!("request to the Veritas server timed out"))?
    }

    async fn request_inner(
        &self,
        method: &str,
        path: &str,
        json_body: Option<&[u8]>,
    ) -> Result<HttpResponse> {
        let mut stream = UnixStream::connect(&self.socket)
            .await
            .with_context(|| format!("connect to {}", self.socket.display()))?;

        let mut head = format!(
            "{method} {path} HTTP/1.1\r\nHost: veritas\r\nConnection: close\r\nAccept: application/json\r\n"
        );
        if let Some(body) = json_body {
            head.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            ));
        }
        head.push_str("\r\n");
        stream.write_all(head.as_bytes()).await?;
        if let Some(body) = json_body {
            stream.write_all(body).await?;
        }

        let mut raw = Vec::new();
        let read = (&mut stream)
            .take(MAX_RESPONSE_BYTES as u64 + 1)
            .read_to_end(&mut raw)
            .await?;
        anyhow::ensure!(
            read <= MAX_RESPONSE_BYTES,
            "Veritas server response is too large"
        );
        parse_http_response(&raw)
    }
}

/// Parse a complete `Connection: close` HTTP/1.1 response
fn parse_http_response(raw: &[u8]) -> Result<HttpResponse> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow::anyhow!("malformed response from the Veritas server"))?;
    let head = std::str::from_utf8(&raw[..split])
        .map_err(|_| anyhow::anyhow!("malformed response head from the Veritas server"))?;
    let body = &raw[split + 4..];

    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| anyhow::anyhow!("malformed status line from the Veritas server"))?;

    let mut chunked = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let value = value.trim();
            if name.eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            } else if name.eq_ignore_ascii_case("content-length") {
                content_length = value.parse().ok();
            }
        }
    }

    let body = if chunked {
        decode_chunked(body)?
    } else if let Some(len) = content_length {
        anyhow::ensure!(
            body.len() >= len,
            "truncated response from the Veritas server"
        );
        body[..len].to_vec()
    } else {
        body.to_vec()
    };
    Ok(HttpResponse { status, body })
}

fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = data
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| anyhow::anyhow!("malformed chunked response"))?;
        let size_text = std::str::from_utf8(&data[..line_end])
            .map_err(|_| anyhow::anyhow!("malformed chunk size"))?;
        let size = usize::from_str_radix(size_text.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| anyhow::anyhow!("malformed chunk size"))?;
        data = &data[line_end + 2..];
        if size == 0 {
            return Ok(out);
        }
        let framed = size
            .checked_add(2)
            .ok_or_else(|| anyhow::anyhow!("malformed chunk size"))?;
        anyhow::ensure!(data.len() >= framed, "truncated chunked response");
        out.extend_from_slice(&data[..size]);
        data = &data[framed..];
    }
}

/// Where the Veritas server may read node SSH material, and its socket. The
/// key and host key paths are the ones the verifier already uses
/// (`<data_dir>/ssh/nodes` and `ssh.known_hosts_file`), taken from the service
/// wiring so they cannot drift from the real locations.
#[derive(Debug, Clone)]
pub struct NodeSshLocations {
    /// Unix socket the Veritas server listens on (mode 0600, in a private directory)
    pub socket_path: PathBuf,
    /// Directory of per-node key pairs
    pub key_dir: PathBuf,
    /// The pinned host keys file
    pub known_hosts_file: PathBuf,
    /// `ssh.denied_cidrs`: ranges the Veritas server refuses as node addresses
    pub denied_cidrs: Vec<String>,
    /// `ssh.vendor_cidrs_file`: further denied ranges, one per line
    pub vendor_cidrs_file: Option<PathBuf>,
}

impl NodeSshLocations {
    /// The locations of a binary validator that was not given any: Veritas refuses to
    /// start with them and every verification fails with `veritas_failed`
    pub fn unconfigured() -> Self {
        Self {
            socket_path: PathBuf::from("/nonexistent/veritas/veritas.sock"),
            key_dir: PathBuf::from("/nonexistent/ssh/nodes"),
            known_hosts_file: PathBuf::from("/nonexistent/known_hosts"),
            denied_cidrs: Vec::new(),
            vendor_cidrs_file: None,
        }
    }

    /// Whether these are real locations rather than [`Self::unconfigured`]
    pub fn is_configured(&self) -> bool {
        self.key_dir != Self::unconfigured().key_dir
    }

    /// The locations the verifier's node credentials use: key pairs under
    /// `<data_dir>/ssh/nodes`, the configured `known_hosts` file, and the
    /// Veritas socket under `<data_dir>/veritas`
    pub fn from_credentials(credentials: &crate::ssh::NodeSshCredentials) -> Self {
        Self {
            socket_path: credentials.data_dir().join("veritas").join("veritas.sock"),
            key_dir: credentials.data_dir().join("ssh").join("nodes"),
            known_hosts_file: credentials.config().known_hosts_file.clone(),
            denied_cidrs: credentials.config().denied_cidrs.clone(),
            vendor_cidrs_file: credentials.config().vendor_cidrs_file.clone(),
        }
    }
}

/// Validation server lifecycle manager
pub struct ValidationServerManager {
    config: crate::config::ValidationServerConfig,
    binary_path: PathBuf,
    executor_path: PathBuf,
    ssh_locations: NodeSshLocations,
    process: Arc<RwLock<Option<Child>>>,
    health_check_handle: Arc<RwLock<Option<tokio::task::JoinHandle<()>>>>,
}

impl ValidationServerManager {
    /// Create a new validation server manager. `executor_path` is the one
    /// executor binary the server may copy to nodes.
    pub fn new(
        binary_path: PathBuf,
        executor_path: PathBuf,
        config: crate::config::ValidationServerConfig,
        ssh_locations: NodeSshLocations,
    ) -> Self {
        Self {
            config,
            binary_path,
            executor_path,
            ssh_locations,
            process: Arc::new(RwLock::new(None)),
            health_check_handle: Arc::new(RwLock::new(None)),
        }
    }

    /// Start the validation server
    pub async fn start(&self) -> Result<()> {
        let mut process_guard = self.process.write().await;

        // Check if already running
        if let Some(child) = process_guard.as_mut() {
            if let Ok(None) = child.try_wait() {
                info!("Validation server already running");
                return Ok(());
            }
        }

        info!(
            socket = %self.ssh_locations.socket_path.display(),
            remote_concurrency = self.config.remote_concurrency,
            verify_concurrency = self.config.verify_concurrency,
            queue_capacity = self.config.queue_capacity,
            "Starting validation server"
        );

        let child = Self::spawn_server(
            &self.binary_path,
            &self.executor_path,
            &self.config,
            &self.ssh_locations,
        )
        .await
        .map_err(|e| {
            error!("Failed to start validation server: {}", e);
            VeritasError::Unavailable(format!("{e:#}"))
        })?;

        *process_guard = Some(child);

        // Wait for the server to answer on its socket
        let ready_deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let report = loop {
            match Self::probe(&self.ssh_locations.socket_path).await {
                Ok(report) => break Ok(report),
                Err(e) if tokio::time::Instant::now() >= ready_deadline => break Err(e),
                Err(_) => tokio::time::sleep(Duration::from_millis(250)).await,
            }
        };

        // The server must report every capability this verifier requires
        let failure = match report {
            Ok(report) => {
                let missing = report.missing_capabilities();
                if missing.is_empty() {
                    info!(version = %report.version, "Validation server capabilities verified");
                    None
                } else {
                    Some(VeritasError::MissingCapabilities(missing.join(", ")))
                }
            }
            Err(e) => Some(VeritasError::Unavailable(format!(
                "no answer on the control socket: {e:#}"
            ))),
        };
        if let Some(failure) = failure {
            error!("Validation server rejected: {}", failure);
            self.stop_internal(&mut process_guard).await?;
            return Err(failure.into());
        }

        info!("Validation server started successfully");

        // Start health monitoring
        self.start_health_monitoring().await;

        Ok(())
    }

    /// Stop the validation server
    pub async fn stop(&self) -> Result<()> {
        let mut process_guard = self.process.write().await;
        self.stop_internal(&mut process_guard).await
    }

    /// Internal stop implementation
    async fn stop_internal(&self, process_guard: &mut Option<Child>) -> Result<()> {
        // Stop health monitoring
        if let Some(handle) = self.health_check_handle.write().await.take() {
            handle.abort();
        }

        if let Some(child) = process_guard.as_mut() {
            info!("Stopping validation server");

            if let Err(e) = ProcessTerminator::terminate_child(child, Duration::from_secs(5)).await
            {
                error!("Failed to terminate validation server: {}", e);
                // Force kill and wait for this owned child as a last resort.
                child
                    .kill()
                    .await
                    .context("Failed to force-kill validation server")?;
            } else {
                info!("Validation server stopped successfully");
            }
            *process_guard = None;
        }

        Ok(())
    }

    /// Check if the validation server is healthy and still reports every
    /// capability this verifier requires
    pub async fn is_healthy(&self) -> bool {
        Self::health_check(&self.ssh_locations.socket_path).await
    }

    /// Ask the server for `/healthz`
    async fn probe(socket: &Path) -> Result<HealthReport> {
        let response = UnixHttp::new(socket)
            .request("GET", "/healthz", None, Duration::from_secs(5))
            .await?;
        anyhow::ensure!(
            response.is_success(),
            "health check returned status {}",
            response.status
        );
        serde_json::from_slice(&response.body).context("parse the health report")
    }

    /// Perform health check
    async fn health_check(socket: &Path) -> bool {
        match Self::probe(socket).await {
            Ok(report) => {
                let missing = report.missing_capabilities();
                if !missing.is_empty() {
                    warn!(
                        "Validation server is missing required capabilities: {}",
                        missing.join(", ")
                    );
                }
                missing.is_empty()
            }
            Err(e) => {
                debug!("Validation server health check failed: {}", e);
                false
            }
        }
    }

    /// Start periodic health monitoring
    async fn start_health_monitoring(&self) {
        let process = Arc::clone(&self.process);
        let config = self.config.clone();
        let binary_path = self.binary_path.clone();
        let executor_path = self.executor_path.clone();
        let ssh_locations = self.ssh_locations.clone();
        let health_interval = Duration::from_secs(self.config.health_check_interval_secs);

        let handle = tokio::spawn(async move {
            let mut interval = tokio::time::interval(health_interval);

            loop {
                interval.tick().await;

                let is_healthy = Self::health_check(&ssh_locations.socket_path).await;

                if !is_healthy {
                    warn!("Validation server health check failed, attempting restart");
                    Self::restart_server(
                        &process,
                        &binary_path,
                        &executor_path,
                        &config,
                        &ssh_locations,
                    )
                    .await;
                }
            }
        });

        *self.health_check_handle.write().await = Some(handle);
    }

    async fn restart_server(
        process: &RwLock<Option<Child>>,
        binary_path: &Path,
        executor_path: &Path,
        config: &crate::config::ValidationServerConfig,
        ssh_locations: &NodeSshLocations,
    ) {
        // Keep the child owned by the manager and serialize with stop(). If the
        // monitor is aborted during termination, stop() can still find the child.
        let mut process_guard = process.write().await;
        if let Some(child) = process_guard.as_mut() {
            if let Err(e) = ProcessTerminator::terminate_child(child, Duration::from_secs(2)).await
            {
                warn!("Failed to terminate unhealthy validation server: {}", e);
                if let Err(kill_error) = child.kill().await {
                    error!(
                        "Failed to force-kill unhealthy validation server: {}",
                        kill_error
                    );
                    return;
                }
            }
            *process_guard = None;
        }

        match Self::spawn_server(binary_path, executor_path, config, ssh_locations).await {
            Ok(child) => {
                *process_guard = Some(child);
                info!("Validation server restarted successfully");
            }
            Err(e) => {
                error!("Failed to restart validation server: {}", e);
            }
        }
    }

    /// Helper to spawn server process with standard configuration
    async fn spawn_server(
        binary_path: &Path,
        executor_path: &Path,
        config: &crate::config::ValidationServerConfig,
        ssh_locations: &NodeSshLocations,
    ) -> Result<Child> {
        // The socket lives in a directory only this user can enter; the server
        // refuses a wider one. An existing directory is left as it is.
        let socket_path = absolute(&ssh_locations.socket_path);
        if let Some(dir) = socket_path.parent().filter(|dir| !dir.exists()) {
            create_private_dir(dir).context("create the Veritas socket directory")?;
        }
        // The server canonicalizes the key directory at startup, so it must exist
        let allowed_key_dir = absolute(&ssh_locations.key_dir);
        if !allowed_key_dir.exists() {
            create_private_dir(&allowed_key_dir).context("create the node key directory")?;
        }

        let mut command = Command::new(binary_path);

        // Build server command arguments
        command.args(server_arguments(config, ssh_locations, executor_path));

        // Pass threshold overrides as environment variables if configured
        if let Some(cpu_threshold) = config.max_cpu_ms_per_iteration {
            command.env(
                "VERITAS_MAX_CPU_MS_PER_ITERATION",
                cpu_threshold.to_string(),
            );
        }
        if let Some(storage_threshold) = config.max_storage_duration_ms {
            command.env(
                "VERITAS_MAX_STORAGE_DURATION_MS",
                storage_threshold.to_string(),
            );
        }

        // Configure for process group isolation
        ProcessGroup::configure_command(&mut command);

        command
            .stdout(std::process::Stdio::inherit())
            .stderr(std::process::Stdio::inherit());

        command
            .spawn()
            .context("Failed to spawn validation server process")
    }
}

/// Command line of `basilica-veritas-verifier serve`: a private Unix socket,
/// the one directory node keys may come from, the one known_hosts file and the
/// one executor binary. No TCP address, and nothing a job can override.
fn server_arguments(
    config: &crate::config::ValidationServerConfig,
    ssh_locations: &NodeSshLocations,
    executor_path: &Path,
) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = vec!["serve".into()];
    let mut flag = |name: &str, value: std::ffi::OsString| {
        args.push(name.into());
        args.push(value);
    };
    flag("--listen-unix", absolute(&ssh_locations.socket_path).into());
    flag("--allowed-key-dir", absolute(&ssh_locations.key_dir).into());
    flag(
        "--known-hosts-file",
        absolute(&ssh_locations.known_hosts_file).into(),
    );
    flag("--executor-path", absolute(executor_path).into());
    for cidr in &ssh_locations.denied_cidrs {
        flag("--denied-cidr", cidr.into());
    }
    if let Some(file) = &ssh_locations.vendor_cidrs_file {
        flag("--denied-cidrs-file", absolute(file).into());
    }
    flag(
        "--remote-concurrency",
        config.remote_concurrency.to_string().into(),
    );
    flag(
        "--verify-concurrency",
        config.verify_concurrency.to_string().into(),
    );
    flag("--queue-capacity", config.queue_capacity.to_string().into());
    args
}

/// Create `dir` (and missing parents) readable only by this user
fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
}

impl Drop for ValidationServerManager {
    fn drop(&mut self) {
        // Best effort cleanup on drop
        let process = Arc::clone(&self.process);
        tokio::spawn(async move {
            if let Some(mut child) = process.write().await.take() {
                if ProcessTerminator::terminate_child(&mut child, Duration::from_secs(2))
                    .await
                    .is_err()
                {
                    let _ = child.kill().await;
                }
            }
        });
    }
}

/// Client for the validation server API over its Unix socket
pub struct ValidationServerClient {
    http: UnixHttp,
    known_hosts_file: PathBuf,
    poll_interval_ms: u64,
    max_poll_attempts: usize,
}

/// Job ids come from the server; only hex digits go into a request path
fn valid_job_id(job_id: &str) -> bool {
    !job_id.is_empty() && job_id.len() <= 64 && job_id.chars().all(|c| c.is_ascii_hexdigit())
}

/// Absolute form of a configured path, without touching the filesystem. The
/// Veritas server accepts absolute paths only.
fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

impl ValidationServerClient {
    /// Create a new validation server client
    pub fn new(
        socket_path: &Path,
        known_hosts_file: &Path,
        poll_interval_ms: u64,
        max_poll_attempts: usize,
    ) -> Self {
        Self {
            http: UnixHttp::new(socket_path),
            known_hosts_file: known_hosts_file.to_path_buf(),
            poll_interval_ms,
            max_poll_attempts,
        }
    }

    /// Build the job request for one node. Key, certificate and host key alias
    /// are the credentials manager's, passed through unchanged.
    fn build_request(&self, target: &NodeSshTarget, timeout_secs: u64) -> ValidationRequest {
        ValidationRequest {
            ssh_host: target.ip.clone(),
            ssh_port: target.port,
            ssh_user: target.username.clone(),
            ssh_key: absolute(&target.key_path).to_string_lossy().into_owned(),
            certificate_path: absolute(&target.cert_path).to_string_lossy().into_owned(),
            known_hosts_path: absolute(&self.known_hosts_file)
                .to_string_lossy()
                .into_owned(),
            host_key_alias: target.host_key_alias.clone(),
            timeout: timeout_secs,
        }
    }

    /// Submit a validation job to the server
    pub async fn submit_job(&self, target: &NodeSshTarget, timeout_secs: u64) -> Result<String> {
        let request = self.build_request(target, timeout_secs);
        let body = serde_json::to_vec(&request)?;

        // Wait as long as the job may run, plus buffer for server processing
        let submit_timeout = Duration::from_secs(timeout_secs.saturating_add(60));

        debug!(
            "[EVAL_FLOW] Submitting validation job with timeout: {} seconds",
            submit_timeout.as_secs()
        );

        let response = self
            .http
            .request("POST", "/validate", Some(&body), submit_timeout)
            .await
            .context("Failed to submit validation job")?;

        if !response.is_success() {
            let status = response.status;
            let error_text = response.text();
            return Err(anyhow::anyhow!(
                "Failed to submit job: {} - {}",
                status,
                error_text
            ));
        }

        let submission: JobSubmissionResponse = serde_json::from_slice(&response.body)
            .context("Failed to parse job submission response")?;
        anyhow::ensure!(
            valid_job_id(&submission.job_id),
            "Veritas server returned an invalid job id"
        );

        info!(
            job_id = submission.job_id,
            "[EVAL_FLOW] Submitted validation job: {}", submission.job_id
        );
        Ok(submission.job_id)
    }

    /// Poll job status until completion and retrieve results
    pub async fn poll_job_status(
        &self,
        job_id: &str,
        initial_timeout: Option<Duration>,
    ) -> Result<Vec<u8>> {
        anyhow::ensure!(valid_job_id(job_id), "invalid job id");
        let mut poll_interval = Duration::from_millis(self.poll_interval_ms);
        let start_time = tokio::time::Instant::now();
        let timeout_duration =
            Duration::from_millis(self.poll_interval_ms * self.max_poll_attempts as u64 * 2);

        info!(
            job_id = job_id,
            "[EVAL_FLOW] Starting to poll job {} status every {}ms, timeout: {}s",
            job_id,
            self.poll_interval_ms,
            timeout_duration.as_secs()
        );

        // initial jitter of delay before polling
        tokio::time::sleep(initial_timeout.unwrap_or_else(|| Duration::from_secs(1))).await;

        let mut consecutive_404s = 0;
        const MAX_404_BEFORE_RESULT_CHECK: u32 = 3;

        loop {
            let elapsed = start_time.elapsed();

            debug!(
                job_id = job_id,
                "[EVAL_FLOW] Polling job {} (elapsed: {}s)",
                job_id,
                elapsed.as_secs()
            );

            if elapsed > timeout_duration {
                error!(
                    job_id = job_id,
                    "[EVAL_FLOW] Job {} polling timed out after {} seconds, trying to fetch results anyway",
                    job_id,
                    elapsed.as_secs()
                );

                return self.get_job_result(job_id).await;
            }

            let response = match self
                .http
                .request(
                    "GET",
                    &format!("/jobs/{job_id}"),
                    None,
                    Duration::from_secs(30),
                )
                .await
            {
                Ok(resp) => resp,
                Err(e) => {
                    // On network errors, retry with backoff
                    warn!(
                        job_id = job_id,
                        "[EVAL_FLOW] Failed to poll job {} status: {}, retrying...", job_id, e
                    );
                    tokio::time::sleep(poll_interval).await;
                    continue;
                }
            };

            if !response.is_success() {
                let status = response.status;
                let error_text = response.text();

                if status == 404 {
                    consecutive_404s += 1;
                    warn!(
                        job_id = job_id,
                        consecutive_404s = consecutive_404s,
                        "[EVAL_FLOW] Job {} status returned 404 (attempt {}/{}). Job may have completed and been cleaned up.",
                        job_id, consecutive_404s, MAX_404_BEFORE_RESULT_CHECK
                    );

                    if consecutive_404s >= MAX_404_BEFORE_RESULT_CHECK {
                        info!(
                            job_id = job_id,
                            "[EVAL_FLOW] Received {} consecutive 404s, attempting to fetch results directly",
                            consecutive_404s
                        );

                        match self.get_job_result(job_id).await {
                            Ok(result) => {
                                info!(
                                    job_id = job_id,
                                    "[EVAL_FLOW] Successfully retrieved results despite 404 on status check"
                                );
                                return Ok(result);
                            }
                            Err(e) => {
                                error!(
                                    job_id = job_id,
                                    "[EVAL_FLOW] Failed to retrieve results after 404s: {}. Job may not exist.",
                                    e
                                );
                                return Err(anyhow::anyhow!(
                                    "Failed to get job status (404) and results unavailable: {}",
                                    e
                                ));
                            }
                        }
                    }

                    tokio::time::sleep(poll_interval).await;
                    continue;
                }

                return Err(anyhow::anyhow!(
                    "Failed to get job status: {} - {}",
                    status,
                    error_text
                ));
            }

            consecutive_404s = 0;

            let response_text = response.text();

            debug!(
                job_id = job_id,
                "Raw job status response: {}", response_text
            );

            // Try to parse the response
            let status: JobStatusResponse = match serde_json::from_str(&response_text) {
                Ok(s) => s,
                Err(e) => {
                    error!(
                        job_id = job_id,
                        "[EVAL_FLOW] Failed to parse job status response. Raw response: '{}', Error: {}",
                        response_text, e
                    );
                    return Err(anyhow::anyhow!(
                        "Failed to parse job status response. Raw response: '{}', Error: {}",
                        response_text,
                        e
                    ));
                }
            };

            debug!(
                job_id = job_id,
                "Job {} status: {:?}", job_id, status.status
            );

            match status.status {
                JobStatus::Succeeded => {
                    info!(job_id = job_id, "Job {} succeeded", job_id);
                    return self.get_job_result(job_id).await;
                }
                JobStatus::Failed => {
                    if status.error.is_none() {
                        warn!(
                            job_id = job_id,
                            "[EVAL_FLOW] Job {} marked as failed but error is null - treating as succeeded (server bug workaround)",
                            job_id
                        );
                        return self.get_job_result(job_id).await;
                    }

                    error!(job_id = job_id, "Job {} failed: {:?}", job_id, status.error);
                    return Err(VeritasError::from_job_error(
                        &status.error.unwrap_or_else(|| "Unknown error".to_string()),
                    )
                    .into());
                }
                JobStatus::Cancelled => {
                    error!(job_id = job_id, "Job {} was cancelled", job_id);
                    return Err(anyhow::anyhow!("Job {} was cancelled", job_id));
                }
                _ => {
                    tokio::time::sleep(poll_interval).await;

                    // Implement exponential backoff up to 5 seconds
                    if poll_interval < Duration::from_secs(5) {
                        poll_interval = (poll_interval * 2).min(Duration::from_secs(5));
                    }
                }
            }
        }
    }

    /// Retrieve job results
    pub async fn get_job_result(&self, job_id: &str) -> Result<Vec<u8>> {
        anyhow::ensure!(valid_job_id(job_id), "invalid job id");
        let response = self
            .http
            .request(
                "GET",
                &format!("/jobs/{job_id}/result"),
                None,
                Duration::from_secs(30),
            )
            .await
            .context("Failed to retrieve job result")?;

        if !response.is_success() {
            let status = response.status;
            let error_text = response.text();
            return Err(anyhow::anyhow!(
                "Failed to get job result: {} - {}",
                status,
                error_text
            ));
        }

        Ok(response.body)
    }
}

/// A started Veritas server and the client that talks to it
struct RunningVeritas {
    manager: Arc<ValidationServerManager>,
    client: Arc<ValidationServerClient>,
}

/// Outcome of the last attempt to start Veritas, so a failing start is not
/// repeated on every verification
struct StartAttempt {
    at: tokio::time::Instant,
    failure: String,
}

/// Convert any error of a Veritas run into a `VeritasError`, so callers see
/// exactly one reason code (`veritas_failed` or `host_key_mismatch`)
fn into_veritas_error(error: anyhow::Error) -> anyhow::Error {
    match error.downcast::<VeritasError>() {
        Ok(typed) => typed.into(),
        Err(other) => VeritasError::Failed(format!("{other:#}").chars().take(300).collect()).into(),
    }
}

/// Binary validation node for running and parsing the Veritas verifier
pub struct BinaryValidator {
    ssh_locations: NodeSshLocations,
    running: RwLock<Option<RunningVeritas>>,
    last_failed_start: tokio::sync::Mutex<Option<StartAttempt>>,
}

impl BinaryValidator {
    /// Create a new binary validator. It has no node SSH locations yet, so
    /// Veritas is not started until [`Self::with_ssh_locations`] gives it
    /// `<data_dir>/ssh/nodes`, `ssh.known_hosts_file` and the socket path.
    pub fn new(_ssh_client: Arc<crate::ssh::VerifierSshClient>) -> Self {
        Self {
            ssh_locations: NodeSshLocations::unconfigured(),
            running: RwLock::new(None),
            last_failed_start: tokio::sync::Mutex::new(None),
        }
    }

    /// Where Veritas may read node keys and host keys, and its socket
    pub fn with_ssh_locations(mut self, ssh_locations: NodeSshLocations) -> Self {
        self.ssh_locations = ssh_locations;
        self
    }

    /// Start Veritas if it is not running (always on). A Veritas that cannot
    /// be started, cannot be reached or lacks a required capability does not
    /// stop the verifier: the failure is logged and every verification is
    /// refused with `veritas_failed`. Starting is retried on the next
    /// verification once the health interval has passed, so binaries staged
    /// later are picked up without a verifier restart.
    pub async fn initialize_server_mode(
        &self,
        binary_config: &crate::config::BinaryValidationConfig,
    ) -> Result<()> {
        if let Err(e) = self.ensure_running(binary_config).await {
            error!(
                reason_code = e.reason_code(),
                "Veritas is not running, verification is refused until it is: {e}"
            );
        }
        Ok(())
    }

    /// The client of the running Veritas, starting it first when it is not
    /// running and the last failed start is older than the health interval
    async fn ensure_running(
        &self,
        binary_config: &crate::config::BinaryValidationConfig,
    ) -> std::result::Result<Arc<ValidationServerClient>, VeritasError> {
        if let Some(running) = self.running.read().await.as_ref() {
            return Ok(Arc::clone(&running.client));
        }

        // One start at a time; a second caller finds the first one's result
        let mut last_failed = self.last_failed_start.lock().await;
        if let Some(running) = self.running.read().await.as_ref() {
            return Ok(Arc::clone(&running.client));
        }
        let retry_after = Duration::from_secs(binary_config.server_mode.health_check_interval_secs);
        if let Some(attempt) = last_failed.as_ref() {
            if attempt.at.elapsed() < retry_after {
                return Err(VeritasError::Unavailable(attempt.failure.clone()));
            }
        }

        if !self.ssh_locations.is_configured() {
            return Err(VeritasError::Unavailable(
                "the node SSH locations were not configured for Veritas".to_string(),
            ));
        }

        info!("Initializing validation server");
        let manager = Arc::new(ValidationServerManager::new(
            binary_config.verifier_binary_path.clone(),
            binary_config.executor_binary_path.clone(),
            binary_config.server_mode.clone(),
            self.ssh_locations.clone(),
        ));

        // The server is refused unless it reports every capability this
        // verifier requires
        if let Err(e) = manager.start().await {
            let failure = match e.downcast::<VeritasError>() {
                Ok(typed) => typed,
                Err(other) => VeritasError::Unavailable(format!("{other:#}")),
            };
            *last_failed = Some(StartAttempt {
                at: tokio::time::Instant::now(),
                failure: failure.to_string(),
            });
            return Err(failure);
        }

        let client = Arc::new(ValidationServerClient::new(
            &self.ssh_locations.socket_path,
            &self.ssh_locations.known_hosts_file,
            binary_config.server_mode.job_poll_interval_ms,
            binary_config.server_mode.max_poll_attempts,
        ));
        *last_failed = None;
        *self.running.write().await = Some(RunningVeritas {
            manager,
            client: Arc::clone(&client),
        });
        info!("Validation server initialized successfully");
        Ok(client)
    }

    /// Execute Veritas verifier via server. Every error is a `VeritasError`.
    pub async fn execute(
        &self,
        target: &NodeSshTarget,
        binary_config: &crate::config::BinaryValidationConfig,
    ) -> Result<Vec<u8>> {
        let client = self.ensure_running(binary_config).await?;
        self.execute_with_retry(&client, target, binary_config)
            .await
            .map_err(into_veritas_error)
    }

    /// Ensure server is ready to accept jobs
    async fn ensure_server_ready(
        &self,
        config: &crate::config::ValidationServerConfig,
    ) -> Result<()> {
        let server_manager = self
            .running
            .read()
            .await
            .as_ref()
            .map(|running| Arc::clone(&running.manager))
            .ok_or_else(|| VeritasError::Unavailable("Server manager not initialized".into()))?;

        let timeout = Duration::from_secs(config.server_ready_timeout_secs);
        let check_interval = Duration::from_millis(config.server_ready_check_interval_ms);
        let start_time = tokio::time::Instant::now();

        info!("[EVAL_FLOW] Ensuring validation server is ready...");

        loop {
            // Check if server is healthy
            if server_manager.is_healthy().await {
                info!("[EVAL_FLOW] Validation server is ready");
                return Ok(());
            }

            // Check if we've exceeded timeout
            if start_time.elapsed() >= timeout {
                error!(
                    "[EVAL_FLOW] Server failed to become ready within {} seconds",
                    config.server_ready_timeout_secs
                );
                return Err(VeritasError::Unavailable(
                    "Validation server failed to become ready within timeout".to_string(),
                )
                .into());
            }

            debug!(
                "[EVAL_FLOW] Server not ready, retrying in {}ms...",
                check_interval.as_millis()
            );

            // Wait before next check
            tokio::time::sleep(check_interval).await;
        }
    }

    /// Execute validation with retry logic for submission failures
    pub async fn execute_with_retry(
        &self,
        client: &ValidationServerClient,
        target: &NodeSshTarget,
        binary_config: &crate::config::BinaryValidationConfig,
    ) -> Result<Vec<u8>> {
        let max_attempts = binary_config.server_mode.max_workflow_retry_attempts;
        let base_delay_ms = binary_config.server_mode.workflow_retry_base_delay_ms;

        for attempt in 1..=max_attempts {
            info!(
                ssh_host = %target.ip,
                attempt = attempt,
                max_attempts = max_attempts,
                "[EVAL_FLOW] Starting validation workflow attempt {}/{}",
                attempt, max_attempts
            );

            match self
                .execute_with_client(client, target, binary_config)
                .await
            {
                Ok(result) => {
                    if attempt > 1 {
                        info!(
                            ssh_host = %target.ip,
                            attempt = attempt,
                            "[EVAL_FLOW] Validation workflow succeeded on retry attempt {}",
                            attempt
                        );
                    }
                    return Ok(result);
                }
                Err(e) => {
                    let error_msg = e.to_string();
                    let is_404_related = error_msg.contains("404")
                        || error_msg.contains("Not Found")
                        || error_msg.contains("Failed to get job status");

                    if !is_404_related || attempt >= max_attempts {
                        error!(
                            ssh_host = %target.ip,
                            attempt = attempt,
                            error = %e,
                            is_404_related = is_404_related,
                            "[EVAL_FLOW] Validation workflow failed on attempt {}: {}",
                            attempt, e
                        );
                        return Err(e);
                    }

                    let delay_ms = base_delay_ms * (2_u64.pow(attempt - 1));
                    warn!(
                        ssh_host = %target.ip,
                        attempt = attempt,
                        next_delay_ms = delay_ms,
                        error = %e,
                        "[EVAL_FLOW] Validation workflow failed with 404-related error on attempt {}. Retrying in {}ms...",
                        attempt, delay_ms
                    );

                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
            }
        }

        Err(anyhow::anyhow!(
            "Validation workflow exhausted all {} retry attempts",
            max_attempts
        ))
    }

    pub async fn execute_with_client(
        &self,
        client: &ValidationServerClient,
        target: &NodeSshTarget,
        binary_config: &crate::config::BinaryValidationConfig,
    ) -> Result<Vec<u8>> {
        info!(
            ssh_host = %target.ip,
            ssh_port = target.port,
            "[EVAL_FLOW] Executing Veritas via server mode"
        );

        // Ensure server is ready before submitting job
        self.ensure_server_ready(&binary_config.server_mode).await?;

        // Submit job
        let job_id = client
            .submit_job(target, binary_config.execution_timeout_secs)
            .await?;

        info!(
            job_id = job_id,
            "[EVAL_FLOW] Validation job submitted: {}", job_id
        );

        // Poll for completion and retrieve results
        let result_bytes = client
            .poll_job_status(&job_id, Some(Duration::from_secs(4 * 60)))
            .await?;

        info!(
            "[EVAL_FLOW] Successfully retrieved job {} results ({} bytes)",
            job_id,
            result_bytes.len()
        );

        Ok(result_bytes)
    }

    /// Parse Veritas output
    pub fn parse_veritas_output(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
        output: &[u8],
    ) -> Result<VerifierBinaryOutput> {
        info!(
            bourse_provider_id = %bourse_provider_id,
            node_id = node_id,
            "[EVAL_FLOW] Parsing Veritas output ({} bytes)",
            output.len()
        );

        if output.is_empty() {
            error!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                "[EVAL_FLOW] Veritas verifier output is empty - this indicates a capture problem"
            );
            return Err(anyhow::anyhow!(
                "Veritas verifier produced no output - output capture failed"
            ));
        }

        let output_str = String::from_utf8_lossy(output);

        info!(
            bourse_provider_id = %bourse_provider_id,
            node_id = node_id,
            "[EVAL_FLOW] Parsing Veritas output ({} bytes)",
            output.len()
        );
        debug!(
            bourse_provider_id = %bourse_provider_id,
            node_id = node_id,
            "[EVAL_FLOW] Raw output: {}",
            output_str
        );

        // Validate output contains some expected content
        if !output_str.contains("basilica_veritas_verifier")
            && !output_str.contains("success")
            && !output_str.contains("{")
        {
            error!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                "[EVAL_FLOW] Veritas verifier output does not appear to contain expected content"
            );
            return Err(anyhow::anyhow!(
                "Veritas verifier output does not contain expected basilica_veritas_verifier logs or JSON. Output: {}",
                output_str.chars().take(500).collect::<String>()
            ));
        }

        // Extract JSON from mixed log/JSON output
        let json_str = match self.extract_json_from_output(&output_str) {
            Ok(json) => json,
            Err(e) => {
                error!(
                    bourse_provider_id = %bourse_provider_id,
                    node_id = node_id,
                    "[EVAL_FLOW] Failed to extract JSON from Veritas output: {}",
                    e
                );
                error!(
                    bourse_provider_id = %bourse_provider_id,
                    node_id = node_id,
                    "[EVAL_FLOW] Raw output for debugging: {}",
                    output_str.chars().take(1000).collect::<String>()
                );
                return Err(e.context("Failed to extract JSON from Veritas output"));
            }
        };

        // Parse raw JSON and convert to expected format
        let parsed_output = self.parse_and_convert_veritas_output(&json_str)?;

        debug!(bourse_provider_id = bourse_provider_id, node_id = node_id,
            "[EVAL_FLOW] Successfully parsed binary output - success: {}, execution_time: {}ms, validation_score: {:.3}",
            parsed_output.success, parsed_output.execution_time_ms, parsed_output.validation_score);

        if let Some(ref node_result) = parsed_output.node_result {
            debug!(bourse_provider_id = bourse_provider_id, node_id = node_id,
                "[EVAL_FLOW] Node hardware details - CPU cores: {}, Memory: {:.1}GB, Network interfaces: {}",
                node_result.cpu_info.cores, node_result.memory_info.total_gb,
                  node_result.network_info.interfaces.len());

            if !node_result.gpu_name.is_empty() {
                info!(bourse_provider_id = bourse_provider_id, node_id = node_id,
                    "[EVAL_FLOW] GPU Details: {} (UUID: {}), SMs: {}/{}, Memory bandwidth: {:.1} GB/s Memory: {:.1} GB",
                    node_result.gpu_name, node_result.gpu_uuid,
                    node_result.active_sms, node_result.total_sms,
                    node_result.memory_bandwidth_gbps,
                    node_result.gpu_infos.iter().map(|g| g.gpu_memory_gb).sum::<f64>()
                );
            } else {
                warn!(
                    bourse_provider_id = %bourse_provider_id,
                    node_id = node_id,
                    "[EVAL_FLOW] No GPU information found in node result"
                );
            }

            info!(bourse_provider_id = bourse_provider_id, node_id = node_id,
                "[EVAL_FLOW] Binary validation metrics - Matrix computation: {:.2}ms, SM utilization: max={:.1}%, avg={:.1}%",
                node_result.computation_time_ns as f64 / 1_000_000.0,
                  node_result.sm_utilization.max_utilization,
                  node_result.sm_utilization.avg_utilization);
        } else {
            warn!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                "[EVAL_FLOW] No node result found in binary output"
            );
        }

        if let Some(ref error_msg) = parsed_output.error_message {
            error!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                "[EVAL_FLOW] Binary validation error message: {}",
                error_msg
            );
        }
        if !parsed_output.failure_reasons.is_empty() {
            error!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                "[EVAL_FLOW] Binary validation failure reasons: {:?}",
                parsed_output.failure_reasons
            );
        }

        // Validate structure
        if parsed_output.success && parsed_output.node_result.is_none() {
            error!(
                bourse_provider_id = %bourse_provider_id,
                node_id = node_id,
                "[EVAL_FLOW] Veritas verifier reported success but no node result provided"
            );
            return Err(anyhow::anyhow!(
                "Veritas verifier reported success but no node result provided"
            ));
        }

        Ok(parsed_output)
    }

    /// Extract JSON object from mixed log/JSON output
    fn extract_json_from_output(&self, output: &str) -> Result<String> {
        info!(
            "[EVAL_FLOW] Extracting JSON from Veritas output ({} bytes)",
            output.len()
        );

        if output.trim().is_empty() {
            error!("[EVAL_FLOW] Veritas verifier output is empty");
            return Err(anyhow::anyhow!("Veritas verifier produced no output"));
        }

        // Strategy 1: Find the last valid JSON object by scanning backwards for complete JSON blocks
        // This handles the case where JSON appears after log messages
        let mut candidates = Vec::new();
        let mut brace_count = 0;
        let mut current_start = None;
        let chars: Vec<char> = output.chars().collect();

        // Scan through entire output to find all potential JSON objects
        for (i, &ch) in chars.iter().enumerate() {
            match ch {
                '{' => {
                    if brace_count == 0 {
                        current_start = Some(i);
                    }
                    brace_count += 1;
                }
                '}' => {
                    brace_count -= 1;
                    if brace_count == 0 {
                        if let Some(start) = current_start {
                            let json_candidate: String = chars[start..=i].iter().collect();
                            candidates.push((start, json_candidate));
                        }
                        current_start = None;
                    }
                }
                _ => {}
            }
        }

        debug!(
            "[EVAL_FLOW] Found {} potential JSON candidates",
            candidates.len()
        );

        // Test candidates in reverse order (last one first, as it's most likely the final JSON output)
        for (start_pos, candidate) in candidates.into_iter().rev() {
            let trimmed = candidate.trim();
            if trimmed.is_empty() {
                continue;
            }

            match serde_json::from_str::<serde_json::Value>(trimmed) {
                Ok(parsed) => {
                    // Additional validation: ensure this looks like Veritas output
                    if self.is_valid_veritas_output(&parsed) {
                        info!("[EVAL_FLOW] Successfully extracted valid JSON object ({} bytes) at position {}",
                              trimmed.len(), start_pos);
                        debug!("[EVAL_FLOW] Extracted JSON: {}", trimmed);
                        return Ok(trimmed.to_string());
                    } else {
                        debug!("[EVAL_FLOW] JSON candidate at position {} failed Veritas output validation", start_pos);
                    }
                }
                Err(e) => {
                    debug!(
                        "[EVAL_FLOW] JSON candidate at position {} failed parsing: {}",
                        start_pos, e
                    );
                }
            }
        }

        // Strategy 2: Look for JSON on lines that start with '{' (working backwards)
        let lines: Vec<&str> = output.lines().collect();
        for (line_num, line) in lines.iter().enumerate().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.len() > 10 {
                // Try parsing just this line first
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    if self.is_valid_veritas_output(&parsed) {
                        info!(
                            "[EVAL_FLOW] Found valid JSON on single line {} ({} bytes)",
                            line_num + 1,
                            trimmed.len()
                        );
                        return Ok(trimmed.to_string());
                    }
                }

                // Try parsing from this line to end of output
                let remaining_lines: Vec<&str> = lines[line_num..].to_vec();
                let multi_line_candidate = remaining_lines.join("\n");
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&multi_line_candidate)
                {
                    if self.is_valid_veritas_output(&parsed) {
                        info!("[EVAL_FLOW] Found valid multi-line JSON starting at line {} ({} bytes)",
                              line_num + 1, multi_line_candidate.len());
                        return Ok(multi_line_candidate);
                    }
                }
            }
        }

        // Strategy 3: Look for JSON at the very end of output (common case)
        let output_suffix = output.trim_end();
        if let Some(last_brace) = output_suffix.rfind('}') {
            if let Some(first_brace) = output_suffix[..=last_brace].rfind('{') {
                let final_candidate = &output_suffix[first_brace..=last_brace];
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(final_candidate) {
                    if self.is_valid_veritas_output(&parsed) {
                        info!(
                            "[EVAL_FLOW] Found valid JSON at end of output ({} bytes)",
                            final_candidate.len()
                        );
                        return Ok(final_candidate.to_string());
                    }
                }
            }
        }

        // Log detailed failure information for debugging
        error!("[EVAL_FLOW] Failed to extract valid JSON from Veritas output");
        error!("[EVAL_FLOW] Output length: {} bytes", output.len());
        error!("[EVAL_FLOW] Output lines: {}", lines.len());
        error!(
            "[EVAL_FLOW] First 200 chars: {:?}",
            output.chars().take(200).collect::<String>()
        );
        error!(
            "[EVAL_FLOW] Last 200 chars: {:?}",
            output
                .chars()
                .rev()
                .take(200)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
        );

        Err(anyhow::anyhow!(
            "Failed to extract valid JSON from Veritas output. Output contains {} lines and {} bytes. \
             Expected JSON output from Veritas verifier with 'success', 'gpu_results', or 'execution_time_ms' fields.",
            lines.len(), output.len()
        ))
    }

    /// Validate that a parsed JSON object looks like valid Veritas output
    fn is_valid_veritas_output(&self, parsed: &serde_json::Value) -> bool {
        // Check for expected top-level fields that indicate this is Veritas output
        let has_success = parsed.get("success").is_some();
        let has_gpu_results = parsed.get("gpu_results").is_some();
        let has_execution_time = parsed.get("execution_time_ms").is_some();
        let has_matrix_size = parsed.get("matrix_size").is_some();

        // Must have at least 2 of these key fields to be considered valid Veritas output
        let field_count = [
            has_success,
            has_gpu_results,
            has_execution_time,
            has_matrix_size,
        ]
        .iter()
        .filter(|&&x| x)
        .count();

        let is_valid = field_count >= 2;

        if !is_valid {
            debug!("[EVAL_FLOW] JSON validation failed - has_success: {}, has_gpu_results: {}, has_execution_time: {}, has_matrix_size: {}",
                   has_success, has_gpu_results, has_execution_time, has_matrix_size);
        }

        is_valid
    }

    /// Parse and convert raw Veritas verifier JSON to expected format
    fn parse_and_convert_veritas_output(&self, json_str: &str) -> Result<VerifierBinaryOutput> {
        info!("[EVAL_FLOW] Converting raw Veritas verifier JSON to expected format");

        // Parse raw JSON into a generic Value first
        let raw_json: serde_json::Value = serde_json::from_str(json_str).map_err(|e| {
            error!("[EVAL_FLOW] Failed to parse raw JSON: {}", e);
            anyhow::anyhow!("Failed to parse raw JSON: {}", e)
        })?;

        // Extract basic fields
        let success = raw_json
            .get("success")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let execution_time_ms = raw_json
            .get("execution_time_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        info!(
            "[EVAL_FLOW] Raw JSON parsing - success: {}, execution_time_ms: {}",
            success, execution_time_ms
        );

        let failure_reasons = raw_json
            .get("failure_reasons")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(|s| s.to_string()))
                    .collect::<Vec<String>>()
            })
            .unwrap_or_default();
        let has_failures = !failure_reasons.is_empty();
        let effective_success = success && !has_failures;

        // Calculate validation score based on the results
        let validation_score = if effective_success { 1.0 } else { 0.0 };

        // Convert GPU results to node result if available
        let node_result = if effective_success {
            self.convert_gpu_results_to_node_result(&raw_json)?
        } else {
            None
        };

        // Extract error message if present
        let error_message = raw_json
            .get("error_message")
            .and_then(|v| v.as_str())
            .map(bounded_node_message);

        // Extract GPU count from the original Veritas verifier data
        let gpu_count = raw_json
            .get("gpu_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        info!(
            "[EVAL_FLOW] Converted to VerifierBinaryOutput - success: {}, failures: {}, has_node_result: {}, gpu_count: {}",
            effective_success,
            failure_reasons.len(),
            node_result.is_some(),
            gpu_count
        );

        Ok(VerifierBinaryOutput {
            success: effective_success,
            node_result,
            error_message,
            failure_reasons,
            execution_time_ms,
            validation_score,
            gpu_count,
        })
    }

    /// Convert GPU results to NodeResult format
    pub fn convert_gpu_results_to_node_result(
        &self,
        raw_json: &serde_json::Value,
    ) -> Result<Option<NodeResult>> {
        let gpu_results = raw_json
            .get("gpu_results")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow::anyhow!("No gpu_results found in output"))?;

        if gpu_results.is_empty() {
            return Ok(None);
        }

        // Extract all GPU information
        let mut gpu_infos = Vec::new();
        for (index, gpu_result) in gpu_results.iter().enumerate() {
            let gpu_name = bounded_node_label(
                gpu_result.get("gpu_name").and_then(|v| v.as_str()),
                "Unknown GPU",
            );

            let gpu_uuid = bounded_node_label(
                gpu_result.get("gpu_uuid").and_then(|v| v.as_str()),
                "Unknown UUID",
            );

            // FIXME: gpu_memory_gb should be reported properly by the Veritas verifier itself
            let mut gpu_memory_gb = gpu_result
                .get("gpu_memory_gb")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);

            if gpu_memory_gb == 0.0 {
                let parsed = crate::persistence::nodes::extract_gpu_memory_gb(&gpu_name);
                if parsed > 0 {
                    warn!(
                        gpu_name = %gpu_name,
                        parsed_memory_gb = parsed,
                        "Binary reported gpu_memory_gb=0.0, falling back to GPU name parse"
                    );
                    gpu_memory_gb = parsed as f64;
                }
            }

            let computation_time_ns = gpu_result
                .get("computation_time_ns")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);

            // Get metrics object
            let metrics = gpu_result.get("metrics");

            let memory_bandwidth_gbps = metrics
                .and_then(|m| m.get("memory_bandwidth_gbps"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);

            let anti_debug_passed = metrics
                .and_then(|m| m.get("anti_debug_passed"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            // SM utilization
            let sm_utilization =
                if let Some(sm_util) = metrics.and_then(|m| m.get("sm_utilization")) {
                    let min_util = sm_util.get("min").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let max_util = sm_util.get("max").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let avg_util = sm_util.get("avg").and_then(|v| v.as_f64()).unwrap_or(0.0);

                    SmUtilizationStats {
                        min_utilization: min_util,
                        max_utilization: max_util,
                        avg_utilization: avg_util,
                        per_sm_stats: vec![],
                    }
                } else {
                    SmUtilizationStats {
                        min_utilization: 0.0,
                        max_utilization: 0.0,
                        avg_utilization: 0.0,
                        per_sm_stats: vec![],
                    }
                };

            let active_sms = metrics
                .and_then(|m| m.get("sm_utilization"))
                .and_then(|v| v.get("active_sms"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;

            let total_sms = metrics
                .and_then(|m| m.get("sm_utilization"))
                .and_then(|v| v.get("total_sms"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;

            gpu_infos.push(GpuInfo {
                index: index as u32,
                gpu_name,
                gpu_uuid,
                gpu_memory_gb,
                computation_time_ns,
                memory_bandwidth_gbps,
                sm_utilization,
                active_sms,
                total_sms,
                anti_debug_passed,
            });
        }

        // Use the first GPU for primary information (backwards compatibility)
        let primary_gpu = &gpu_results[0];
        let primary_metrics = primary_gpu.get("metrics");

        let gpu_name = bounded_node_label(
            primary_gpu.get("gpu_name").and_then(|v| v.as_str()),
            "Unknown GPU",
        );

        let gpu_uuid = bounded_node_label(
            primary_gpu.get("gpu_uuid").and_then(|v| v.as_str()),
            "Unknown UUID",
        );

        let computation_time_ns = primary_gpu
            .get("computation_time_ns")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        let memory_bandwidth_gbps = primary_metrics
            .and_then(|m| m.get("memory_bandwidth_gbps"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        let anti_debug_passed = primary_metrics
            .and_then(|m| m.get("anti_debug_passed"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let sm_utilization = gpu_infos[0].sm_utilization.clone();
        let active_sms = gpu_infos[0].active_sms;
        let total_sms = gpu_infos[0].total_sms;

        let timing_fingerprint = raw_json
            .get("timing_fingerprint")
            .and_then(|v| v.as_str())
            .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
            .unwrap_or(0);

        let cpu_pow = raw_json.get("cpu_pow").map(|v| CpuPowResult {
            valid: v.get("valid").and_then(|v| v.as_bool()).unwrap_or(false),
            cpu_model: bounded_node_label(v.get("cpu_model").and_then(|v| v.as_str()), "Unknown"),
            iterations: v.get("iterations").and_then(|v| v.as_u64()).unwrap_or(0),
            chunk_size: v.get("chunk_size").and_then(|v| v.as_u64()).unwrap_or(0),
            duration_ms: v.get("duration_ms").and_then(|v| v.as_u64()).unwrap_or(0),
        });

        let storage_pow = raw_json.get("storage_pow").map(|v| StoragePowResult {
            valid: v.get("valid").and_then(|v| v.as_bool()).unwrap_or(false),
            file_id: v
                .get("file_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            file_size_bytes: v
                .get("file_size_bytes")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            block_size: v.get("block_size").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            samples: v.get("samples").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            duration_ms: v.get("duration_ms").and_then(|v| v.as_u64()).unwrap_or(0),
        });

        let node_result = NodeResult {
            gpu_name,
            gpu_uuid,
            gpu_infos,
            cpu_info: BinaryCpuInfo {
                model: "Unknown".to_string(),
                cores: 0,
                threads: 0,
                frequency_mhz: 0,
            },
            memory_info: BinaryMemoryInfo {
                total_gb: 0.0,
                available_gb: 0.0,
            },
            network_info: BinaryNetworkInfo { interfaces: vec![] },
            cpu_pow,
            storage_pow,
            matrix_c: CompressedMatrix {
                rows: 0,
                cols: 0,
                data: vec![],
            },
            computation_time_ns,
            checksum: [0u8; 32],
            sm_utilization,
            active_sms,
            total_sms,
            memory_bandwidth_gbps,
            anti_debug_passed,
            timing_fingerprint,
        };

        info!(
            "[EVAL_FLOW] Converted GPU results to NodeResult - GPU: {}, bandwidth: {:.1} GB/s, SMs: {}/{}",
            node_result.gpu_name, node_result.memory_bandwidth_gbps,
            node_result.active_sms, node_result.total_sms
        );

        Ok(Some(node_result))
    }

    /// The node's SSH target in the layout `NodeSshCredentials` issues
    /// (`<key_dir>/<node_id>/id_ed25519` with `id_ed25519-cert.pub` beside it,
    /// host key alias `node-<node_id>`), for callers that hold only the
    /// address. Callers holding the result of `credentials(node_id,
    /// Verification)` pass it to [`Self::execute_binary_validation_for_target`]
    /// instead. A node without issued credentials fails in Veritas with
    /// `veritas_failed`.
    fn target_for_node(
        &self,
        node_id: &str,
        ssh_details: &basilica_common::ssh::SshConnectionDetails,
    ) -> NodeSshTarget {
        let node_dir = self.ssh_locations.key_dir.join(node_id);
        NodeSshTarget {
            key_path: node_dir.join("id_ed25519"),
            cert_path: node_dir.join("id_ed25519-cert.pub"),
            username: ssh_details.username.clone(),
            ip: ssh_details.host.clone(),
            port: ssh_details.port,
            host_key_alias: format!("node-{node_id}"),
        }
    }

    /// Execute binary validation using Veritas verifier, for the node at
    /// `ssh_details`
    pub async fn execute_binary_validation(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
        ssh_details: &basilica_common::ssh::SshConnectionDetails,
        binary_config: &crate::config::BinaryValidationConfig,
    ) -> Result<VerifierBinaryOutput> {
        let target = self.target_for_node(node_id, ssh_details);
        self.execute_binary_validation_for_target(
            node_id,
            bourse_provider_id,
            &target,
            binary_config,
        )
        .await
    }

    /// Execute binary validation using Veritas verifier, with issued credentials
    pub async fn execute_binary_validation_for_target(
        &self,
        node_id: &str,
        bourse_provider_id: &str,
        target: &NodeSshTarget,
        binary_config: &crate::config::BinaryValidationConfig,
    ) -> Result<VerifierBinaryOutput> {
        info!(
            bourse_provider_id = %bourse_provider_id,
            node_id = node_id,
            ssh_host = %target.ip,
            ssh_port = target.port,
            "[EVAL_FLOW] Starting binary validation process"
        );

        // Execute Veritas verifier
        let execution_start = std::time::Instant::now();
        let binary_output = self.execute(target, binary_config).await?;
        let execution_duration = execution_start.elapsed();

        info!(
            bourse_provider_id = %bourse_provider_id,
            node_id = node_id,
            ssh_host = %target.ip,
            ssh_port = target.port,
            execution_duration = ?execution_duration,
            "[EVAL_FLOW] Veritas verifier executed"
        );

        // Parse and validate output
        let validation_result = self
            .parse_veritas_output(node_id, bourse_provider_id, &binary_output)
            .map_err(into_veritas_error)?;

        // Strict binary outcome: score is 1.0 if success, else 0.0
        let validation_score = if validation_result.success { 1.0 } else { 0.0 };

        Ok(VerifierBinaryOutput {
            success: validation_result.success,
            node_result: validation_result.node_result,
            error_message: validation_result.error_message,
            failure_reasons: validation_result.failure_reasons,
            execution_time_ms: execution_duration.as_millis() as u64,
            validation_score,
            gpu_count: validation_result.gpu_count,
        })
    }

    /// Shutdown server if running
    pub async fn shutdown(&self) -> Result<()> {
        let running = self.running.write().await.take();
        if let Some(running) = running {
            running.manager.stop().await?;
        }
        Ok(())
    }
}

/// Longest node-chosen label (GPU name, GPU UUID, CPU model) accepted
const MAX_NODE_LABEL_LEN: usize = 128;
/// Longest node-chosen message kept in a result
const MAX_NODE_MESSAGE_LEN: usize = 256;

/// A node-chosen label is printable ASCII of at most `MAX_NODE_LABEL_LEN`
/// characters; anything else is replaced by `fallback`
fn bounded_node_label(raw: Option<&str>, fallback: &str) -> String {
    match raw {
        Some(v)
            if !v.is_empty()
                && v.len() <= MAX_NODE_LABEL_LEN
                && v.bytes().all(|b| (0x20..0x7f).contains(&b)) =>
        {
            v.to_string()
        }
        _ => fallback.to_string(),
    }
}

/// A node-chosen message with every non-printable-ASCII character replaced
/// and its length bounded
fn bounded_node_message(raw: &str) -> String {
    raw.chars()
        .take(MAX_NODE_MESSAGE_LEN)
        .map(|c| {
            if c.is_ascii() && !c.is_ascii_control() {
                c
            } else {
                '?'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn create_test_binary_validator() -> BinaryValidator {
        let mock_ssh_client = Arc::new(crate::ssh::VerifierSshClient::new());
        BinaryValidator::new(mock_ssh_client)
    }

    /// A one-shot HTTP server on a Unix socket: answers every connection with
    /// `response` and records the raw requests it saw.
    struct FakeVeritas {
        _dir: tempfile::TempDir,
        socket: PathBuf,
        requests: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl FakeVeritas {
        async fn start(response: String) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let socket = dir.path().join("veritas.sock");
            let listener = tokio::net::UnixListener::bind(&socket).expect("bind");
            let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
            let seen = Arc::clone(&requests);
            tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        return;
                    };
                    // The request is small; one read gets head and body
                    let mut buf = vec![0u8; 16384];
                    let n = stream.read(&mut buf).await.unwrap_or(0);
                    seen.lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(&buf[..n]).into_owned());
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.shutdown().await;
                }
            });
            Self {
                _dir: dir,
                socket,
                requests,
            }
        }
    }

    fn json_response(status: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn test_target() -> NodeSshTarget {
        NodeSshTarget {
            key_path: PathBuf::from("/var/lib/v/ssh/nodes/n-1/id_ed25519"),
            cert_path: PathBuf::from("/var/lib/v/ssh/nodes/n-1/id_ed25519-cert.pub"),
            username: "bourse".to_string(),
            ip: "8.8.4.9".to_string(),
            port: 2222,
            host_key_alias: "node-n-1".to_string(),
        }
    }

    fn test_locations(dir: &Path) -> NodeSshLocations {
        NodeSshLocations {
            socket_path: dir.join("run").join("veritas.sock"),
            key_dir: dir.join("keys"),
            known_hosts_file: dir.join("known_hosts"),
            denied_cidrs: Vec::new(),
            vendor_cidrs_file: None,
        }
    }

    #[test]
    fn http_responses_parse_with_length_chunks_and_close() {
        let r =
            parse_http_response(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}extra").unwrap();
        assert_eq!((r.status, r.body.as_slice()), (200, b"{}".as_slice()));

        let r = parse_http_response(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;x=y\r\nde\r\n0\r\n\r\n",
        )
        .unwrap();
        assert_eq!(r.body, b"abcde");

        let r = parse_http_response(b"HTTP/1.1 404 Not Found\r\n\r\ngone").unwrap();
        assert_eq!((r.status, r.body.as_slice()), (404, b"gone".as_slice()));

        for bad in [
            &b"garbage"[..],
            b"HTTP/1.1 abc\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nshort",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab",
        ] {
            assert!(
                parse_http_response(bad).is_err(),
                "{:?}",
                String::from_utf8_lossy(bad)
            );
        }
    }

    #[test]
    fn host_key_failures_keep_their_reason_code() {
        let mismatch = VeritasError::from_job_error("E504: Host key mismatch");
        assert!(matches!(mismatch, VeritasError::HostKeyMismatch));
        assert_eq!(mismatch.reason_code(), "host_key_mismatch");

        let forged = VeritasError::from_job_error("E503: failed, node said E504 host key mismatch");
        assert!(matches!(forged, VeritasError::Failed(_)));
        let other = VeritasError::from_job_error("E503: Network operation failed");
        assert!(matches!(other, VeritasError::Failed(_)));
        assert_eq!(other.reason_code(), "veritas_failed");
        assert_eq!(
            VeritasError::MissingCapabilities("x".into()).reason_code(),
            "veritas_failed"
        );
    }

    #[test]
    fn health_report_lists_missing_capabilities() {
        let full = HealthReport {
            version: "1".into(),
            capabilities: REQUIRED_CAPABILITIES
                .iter()
                .map(|c| c.to_string())
                .collect(),
        };
        assert!(full.missing_capabilities().is_empty());

        // An old build reports no capabilities, or only some
        let old: HealthReport = serde_json::from_str(r#"{"status":"ok"}"#).unwrap();
        assert_eq!(
            old.missing_capabilities().len(),
            REQUIRED_CAPABILITIES.len()
        );

        let partial = HealthReport {
            version: "1".into(),
            capabilities: vec!["argv-ssh".into(), "unix-socket".into()],
        };
        assert_eq!(
            partial.missing_capabilities(),
            vec!["denied-cidrs", "pinned-known-hosts", "ssh-certificates"]
        );
    }

    #[tokio::test]
    async fn health_check_requires_every_capability() {
        let complete = FakeVeritas::start(json_response(
            "200 OK",
            r#"{"status":"ok","version":"0.1.0","capabilities":["argv-ssh","denied-cidrs","pinned-known-hosts","ssh-certificates","unix-socket"]}"#,
        ))
        .await;
        assert!(ValidationServerManager::health_check(&complete.socket).await);

        let old_blob = FakeVeritas::start(json_response("200 OK", r#"{"status":"ok"}"#)).await;
        assert!(!ValidationServerManager::health_check(&old_blob.socket).await);

        let missing_one = FakeVeritas::start(json_response(
            "200 OK",
            r#"{"capabilities":["argv-ssh","pinned-known-hosts","unix-socket"]}"#,
        ))
        .await;
        assert!(!ValidationServerManager::health_check(&missing_one.socket).await);

        let broken = FakeVeritas::start(json_response("500 Internal Server Error", "{}")).await;
        assert!(!ValidationServerManager::health_check(&broken.socket).await);

        let nobody = tempfile::tempdir().unwrap();
        assert!(!ValidationServerManager::health_check(&nobody.path().join("none.sock")).await);
    }

    #[tokio::test]
    async fn job_request_pins_host_keys_and_certificate_and_names_no_executor() {
        let fake = FakeVeritas::start(json_response("200 OK", r#"{"job_id":"00ff"}"#)).await;
        let client = ValidationServerClient::new(
            &fake.socket,
            Path::new("/var/lib/v/ssh/known_hosts"),
            100,
            10,
        );

        let job_id = client
            .submit_job(&test_target(), 1200)
            .await
            .expect("submit");
        assert_eq!(job_id, "00ff");

        let raw = fake.requests.lock().unwrap()[0].clone();
        assert!(raw.starts_with("POST /validate HTTP/1.1\r\n"), "{raw}");
        let body = &raw[raw.find("\r\n\r\n").unwrap() + 4..];
        let v: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(v["ssh_host"], "8.8.4.9");
        assert_eq!(v["ssh_port"], 2222);
        assert_eq!(v["ssh_user"], "bourse");
        assert_eq!(v["ssh_key"], "/var/lib/v/ssh/nodes/n-1/id_ed25519");
        assert_eq!(
            v["certificate_path"],
            "/var/lib/v/ssh/nodes/n-1/id_ed25519-cert.pub"
        );
        assert_eq!(v["known_hosts_path"], "/var/lib/v/ssh/known_hosts");
        assert_eq!(v["host_key_alias"], "node-n-1");
        assert!(
            v.get("executor_path").is_none(),
            "the server picks the executor"
        );
    }

    #[tokio::test]
    async fn submit_rejects_a_job_id_that_is_not_hex() {
        let fake = FakeVeritas::start(json_response("200 OK", r#"{"job_id":"../../etc"}"#)).await;
        let client = ValidationServerClient::new(&fake.socket, Path::new("/kh"), 100, 10);
        assert!(client.submit_job(&test_target(), 10).await.is_err());
        assert!(client.poll_job_status("../x", None).await.is_err());
        assert!(client.get_job_result("a b").await.is_err());
    }

    #[tokio::test]
    async fn failed_job_with_host_key_error_is_a_typed_error() {
        let fake = FakeVeritas::start(json_response(
            "200 OK",
            r#"{"job_id":"00ff","status":"failed","error":"E504: Host key mismatch"}"#,
        ))
        .await;
        let client = ValidationServerClient::new(&fake.socket, Path::new("/kh"), 10, 10);
        let err = client
            .poll_job_status("00ff", Some(Duration::from_millis(1)))
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<VeritasError>(),
            Some(VeritasError::HostKeyMismatch)
        ));
    }

    #[tokio::test]
    async fn verification_is_refused_while_veritas_is_not_running() {
        let validator = create_test_binary_validator();
        let err = validator
            .execute(
                &test_target(),
                &crate::config::BinaryValidationConfig::default(),
            )
            .await
            .unwrap_err();
        let typed = err.downcast_ref::<VeritasError>().expect("typed error");
        assert!(matches!(typed, VeritasError::Unavailable(_)));
        assert_eq!(typed.reason_code(), "veritas_failed");
    }

    #[tokio::test]
    async fn missing_veritas_binary_refuses_to_start() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::config::ValidationServerConfig::default();
        let manager = ValidationServerManager::new(
            dir.path().join("not-staged"),
            dir.path().join("executor"),
            config,
            test_locations(dir.path()),
        );
        let err = manager.start().await.unwrap_err();
        assert_eq!(
            err.downcast_ref::<VeritasError>().map(|e| e.reason_code()),
            Some("veritas_failed")
        );
    }

    #[tokio::test]
    async fn startup_succeeds_without_veritas_binaries_and_verification_reports_veritas_failed() {
        let dir = tempfile::tempdir().unwrap();
        let binary_config = crate::config::BinaryValidationConfig {
            verifier_binary_path: dir.path().join("not-staged-verifier"),
            executor_binary_path: dir.path().join("not-staged-executor"),
            server_mode: crate::config::ValidationServerConfig::default(),
            ..Default::default()
        };
        let validator = BinaryValidator::new(Arc::new(crate::ssh::VerifierSshClient::new()))
            .with_ssh_locations(test_locations(dir.path()));

        validator
            .initialize_server_mode(&binary_config)
            .await
            .expect("the verifier starts without Veritas");

        let err = validator
            .execute(&test_target(), &binary_config)
            .await
            .unwrap_err();
        assert_eq!(
            err.downcast_ref::<VeritasError>().map(|e| e.reason_code()),
            Some("veritas_failed")
        );
        validator.shutdown().await.expect("shutdown is a no-op");
    }

    #[test]
    fn a_target_built_from_an_address_uses_the_issued_credentials_layout() {
        let dir = tempfile::tempdir().unwrap();
        let validator =
            create_test_binary_validator().with_ssh_locations(test_locations(dir.path()));
        let details = basilica_common::ssh::SshConnectionDetails {
            host: "8.8.4.9".to_string(),
            username: "bourse".to_string(),
            port: 2222,
            private_key_path: PathBuf::from("/tmp/verifier_ssh_keys/verifier_persistent.pem"),
            timeout: Duration::from_secs(5),
        };
        let target = validator.target_for_node("n-1", &details);
        assert_eq!(target.key_path, dir.path().join("keys/n-1/id_ed25519"));
        assert_eq!(
            target.cert_path,
            dir.path().join("keys/n-1/id_ed25519-cert.pub")
        );
        assert_eq!(target.host_key_alias, "node-n-1");
        assert_eq!((target.ip.as_str(), target.port), ("8.8.4.9", 2222));
    }

    #[tokio::test]
    async fn a_validator_without_ssh_locations_refuses_with_veritas_failed() {
        let validator = create_test_binary_validator();
        assert!(!validator.ssh_locations.is_configured());
        let err = validator
            .ensure_running(&crate::config::BinaryValidationConfig::default())
            .await
            .err()
            .expect("not configured");
        assert_eq!(err.reason_code(), "veritas_failed");
    }

    #[tokio::test]
    async fn every_error_path_of_a_run_is_a_veritas_error() {
        // Not running: typed
        let validator = create_test_binary_validator();
        let config = crate::config::BinaryValidationConfig::default();
        let err = validator
            .execute_binary_validation_for_target("n-1", "p-1", &test_target(), &config)
            .await
            .unwrap_err();
        assert!(err.downcast_ref::<VeritasError>().is_some());

        // Plain errors are wrapped, typed ones keep their reason code
        let wrapped = into_veritas_error(anyhow::anyhow!("poll failed: 429"));
        assert_eq!(
            wrapped
                .downcast_ref::<VeritasError>()
                .map(|e| e.reason_code()),
            Some("veritas_failed")
        );
        let kept = into_veritas_error(VeritasError::HostKeyMismatch.into());
        assert_eq!(
            kept.downcast_ref::<VeritasError>().map(|e| e.reason_code()),
            Some("host_key_mismatch")
        );

        // Output that does not parse: typed
        let parse = validator
            .parse_veritas_output("n-1", "p-1", b"not json")
            .map_err(into_veritas_error)
            .unwrap_err();
        assert!(parse.downcast_ref::<VeritasError>().is_some());

        // A server that is not ready, submit rejections and bad job ids
        let fake = FakeVeritas::start(json_response("429 Too Many Requests", "{}")).await;
        let client = ValidationServerClient::new(&fake.socket, Path::new("/nonexistent/kh"), 10, 3);
        let rejected = client
            .submit_job(&test_target(), 30)
            .await
            .map_err(into_veritas_error)
            .unwrap_err();
        assert!(rejected.downcast_ref::<VeritasError>().is_some());
        let polled = client
            .poll_job_status("not-hex", None)
            .await
            .map_err(into_veritas_error)
            .unwrap_err();
        assert!(polled.downcast_ref::<VeritasError>().is_some());
    }

    #[tokio::test]
    async fn a_failed_start_is_retried_after_the_health_interval() {
        let dir = tempfile::tempdir().unwrap();
        let binary_config = crate::config::BinaryValidationConfig {
            verifier_binary_path: dir.path().join("not-staged-verifier"),
            executor_binary_path: dir.path().join("not-staged-executor"),
            server_mode: crate::config::ValidationServerConfig {
                health_check_interval_secs: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let validator = BinaryValidator::new(Arc::new(crate::ssh::VerifierSshClient::new()))
            .with_ssh_locations(test_locations(dir.path()));
        validator
            .initialize_server_mode(&binary_config)
            .await
            .unwrap();
        assert!(validator.running.read().await.is_none());
        assert!(validator.last_failed_start.lock().await.is_some());

        // The failure is remembered, and with a zero interval the next
        // verification starts Veritas again rather than giving up for good
        let first = validator
            .last_failed_start
            .lock()
            .await
            .as_ref()
            .unwrap()
            .at;
        let err = validator
            .execute(&test_target(), &binary_config)
            .await
            .unwrap_err();
        assert_eq!(
            err.downcast_ref::<VeritasError>().map(|e| e.reason_code()),
            Some("veritas_failed")
        );
        let second = validator
            .last_failed_start
            .lock()
            .await
            .as_ref()
            .unwrap()
            .at;
        assert!(second > first, "a second start was attempted");
    }

    #[test]
    fn chunk_sizes_near_usize_max_are_malformed_not_a_panic() {
        let huge = format!("{:x}\r\nabc", usize::MAX);
        assert!(decode_chunked(huge.as_bytes()).is_err());
    }

    #[test]
    fn server_arguments_use_a_unix_socket_and_fixed_inputs() {
        let config = crate::config::ValidationServerConfig::default();
        let locations = NodeSshLocations {
            socket_path: PathBuf::from("/run/v/veritas.sock"),
            key_dir: PathBuf::from("/var/lib/v/ssh/nodes"),
            known_hosts_file: PathBuf::from("/var/lib/v/ssh/known_hosts"),
            denied_cidrs: vec!["203.0.113.0/24".to_string()],
            vendor_cidrs_file: Some(PathBuf::from("/etc/v/vendor-cidrs")),
        };
        let args: Vec<String> =
            server_arguments(&config, &locations, Path::new("/opt/basilica/bin/executor"))
                .into_iter()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
        assert_eq!(args[0], "serve");
        let value_of = |flag: &str| {
            let at = args
                .iter()
                .position(|a| a == flag)
                .unwrap_or_else(|| panic!("{flag}"));
            args[at + 1].clone()
        };
        assert_eq!(value_of("--listen-unix"), "/run/v/veritas.sock");
        assert_eq!(value_of("--allowed-key-dir"), "/var/lib/v/ssh/nodes");
        assert_eq!(value_of("--known-hosts-file"), "/var/lib/v/ssh/known_hosts");
        assert_eq!(value_of("--executor-path"), "/opt/basilica/bin/executor");
        assert_eq!(value_of("--denied-cidr"), "203.0.113.0/24");
        assert_eq!(value_of("--denied-cidrs-file"), "/etc/v/vendor-cidrs");
        assert!(!args.iter().any(|a| a == "--bind"), "no TCP listener");
    }

    #[tokio::test]
    async fn cancelled_restart_keeps_child_available_for_stop() {
        let manager = ValidationServerManager::new(
            PathBuf::from("/nonexistent/validation-server"),
            PathBuf::from("/nonexistent/executor"),
            crate::config::ValidationServerConfig::default(),
            test_locations(Path::new("/nonexistent")),
        );
        let mut child = Command::new("/bin/sh")
            .args(["-c", "trap '' TERM; printf ready; exec sleep 30"])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("spawn test child");
        let mut ready = [0; 5];
        child
            .stdout
            .as_mut()
            .expect("test child stdout")
            .read_exact(&mut ready)
            .await
            .expect("test child ready signal");
        assert_eq!(&ready, b"ready");
        let child_pid = child.id().expect("test child PID");
        *manager.process.write().await = Some(child);

        let process = Arc::clone(&manager.process);
        let config = manager.config.clone();
        let binary_path = manager.binary_path.clone();
        let executor_path = manager.executor_path.clone();
        let ssh_locations = manager.ssh_locations.clone();
        let restart = tokio::spawn(async move {
            ValidationServerManager::restart_server(
                &process,
                &binary_path,
                &executor_path,
                &config,
                &ssh_locations,
            )
            .await;
        });

        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if manager.process.try_write().is_err() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("restart never acquired process lock");

        restart.abort();
        let _ = restart.await;
        assert!(
            manager.process.read().await.is_some(),
            "restart lost its child"
        );
        tokio::time::timeout(Duration::from_secs(8), manager.stop())
            .await
            .expect("stop timed out")
            .expect("stop failed to reap child");
        assert!(manager.process.read().await.is_none());
        assert_eq!(unsafe { libc::kill(child_pid as i32, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
    }

    #[test]
    fn node_chosen_labels_are_bounded_and_printable() {
        assert_eq!(bounded_node_label(Some("NVIDIA B200"), "x"), "NVIDIA B200");
        assert_eq!(bounded_node_label(None, "Unknown GPU"), "Unknown GPU");
        assert_eq!(bounded_node_label(Some(""), "fb"), "fb");
        assert_eq!(bounded_node_label(Some(&"a".repeat(129)), "fb"), "fb");
        assert_eq!(bounded_node_label(Some(&"a".repeat(128)), "fb").len(), 128);
        assert_eq!(bounded_node_label(Some("GPU\u{1b}[31m"), "fb"), "fb");
        assert_eq!(bounded_node_label(Some("GPU\nname"), "fb"), "fb");
        assert_eq!(bounded_node_label(Some("GPU\u{e9}"), "fb"), "fb");
    }

    #[test]
    fn node_chosen_messages_are_sanitized_and_truncated() {
        let long = "x".repeat(1000);
        assert_eq!(bounded_node_message(&long).len(), MAX_NODE_MESSAGE_LEN);
        assert_eq!(bounded_node_message("a\u{0}b\u{1b}c\u{e9}"), "a?b?c?");
    }

    #[test]
    fn test_parse_real_veritas_output() {
        let validator = create_test_binary_validator();

        // Real output from your Veritas verifier execution
        let real_output = r#"{
  "execution_time_ms": 680536,
  "gpu_count": 1,
  "gpu_results": [
    {
      "computation_time_ns": 214282408766,
      "gpu_index": 0,
      "gpu_name": "NVIDIA B200",
      "gpu_uuid": "GPU-12345678901234567890123456789abc",
      "gpu_memory_gb": 80.0,
      "merkle_root": "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef",
      "metrics": {
        "anti_debug_passed": true,
        "memory_bandwidth_gbps": 0.7563359043671317,
        "sm_utilization": {
          "active_sms": 148,
          "avg": 0.5703122615814209,
          "max": 1.0011287927627563,
          "min": 0.0,
          "total_sms": 148
        }
      }
    }
  ],
  "matrix_size": 82176,
  "random_seed": "0xfb9e0f67d3814c10",
  "success": true,
  "timing_fingerprint": "0x1a99231c86c",
  "total_execution_time_ns": 676971022243
}"#;

        let result = validator.parse_veritas_output("", "provider-1", real_output.as_bytes());
        assert!(
            result.is_ok(),
            "Failed to parse real Veritas output: {:?}",
            result.err()
        );

        let parsed = result.unwrap();
        assert!(parsed.success);
        assert_eq!(parsed.execution_time_ms, 680536);
        assert_eq!(parsed.gpu_count, 1);
        assert!(parsed.validation_score > 0.0);

        let node_result = parsed.node_result.expect("Should have node result");
        assert_eq!(node_result.gpu_name, "NVIDIA B200");
        assert_eq!(node_result.gpu_uuid, "GPU-12345678901234567890123456789abc");
        assert_eq!(node_result.computation_time_ns, 214282408766);
        assert_eq!(node_result.active_sms, 148);
        assert_eq!(node_result.total_sms, 148);
        assert!(node_result.anti_debug_passed);
        assert!((node_result.memory_bandwidth_gbps - 0.7563359043671317).abs() < 0.0001);
        assert!((node_result.sm_utilization.avg_utilization - 0.5703122615814209).abs() < 0.0001);
        assert!((node_result.sm_utilization.max_utilization - 1.0011287927627563).abs() < 0.0001);
        assert_eq!(node_result.sm_utilization.min_utilization, 0.0);
        assert_eq!(node_result.gpu_infos.len(), 1);
    }

    #[test]
    fn test_extract_json_from_mixed_output() {
        let validator = create_test_binary_validator();

        // Test with logs mixed with JSON (common real scenario)
        let mixed_output = r#"
[INFO] Starting Veritas verifier
[DEBUG] Connecting to SSH host
[INFO] Uploading node binary
[DEBUG] Running GPU validation
{
  "execution_time_ms": 680536,
  "gpu_count": 1,
  "gpu_results": [
    {
      "computation_time_ns": 214282408766,
      "gpu_name": "NVIDIA B200",
      "metrics": {
        "anti_debug_passed": true,
        "memory_bandwidth_gbps": 0.7563359043671317,
        "sm_utilization": {
          "avg": 0.5703122615814209
        }
      }
    }
  ],
  "success": true
}
[INFO] Validation complete
"#;

        let result = validator.extract_json_from_output(mixed_output);
        assert!(result.is_ok(), "Failed to extract JSON: {:?}", result.err());

        let json_str = result.unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["execution_time_ms"], 680536);
        assert_eq!(parsed["success"], true);
        assert_eq!(parsed["gpu_count"], 1);
    }

    #[test]
    fn test_is_valid_veritas_output() {
        let validator = create_test_binary_validator();

        // Valid output with required fields
        let valid_json: serde_json::Value = serde_json::from_str(
            r#"{
            "success": true,
            "execution_time_ms": 1000,
            "gpu_results": [],
            "matrix_size": 1024
        }"#,
        )
        .unwrap();

        assert!(validator.is_valid_veritas_output(&valid_json));

        // Invalid output missing required fields
        let invalid_json: serde_json::Value = serde_json::from_str(
            r#"{
            "some_other_field": "value"
        }"#,
        )
        .unwrap();

        assert!(!validator.is_valid_veritas_output(&invalid_json));

        // Partially valid (only 1 required field)
        let partial_json: serde_json::Value = serde_json::from_str(
            r#"{
            "success": true
        }"#,
        )
        .unwrap();

        assert!(!validator.is_valid_veritas_output(&partial_json));
    }
}
