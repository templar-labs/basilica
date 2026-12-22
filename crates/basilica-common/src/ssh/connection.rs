//! SSH Connection Management
//!
//! Provides core SSH connection functionality that can be reused across
//! different crates in the Basilica project.

use anyhow::Result;
use async_trait::async_trait;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};
use tokio::time::timeout;
use tracing::{debug, info, warn};

/// SSH connection configuration
#[derive(Debug, Clone)]
pub struct SshConnectionConfig {
    /// Connection timeout
    pub connection_timeout: Duration,
    /// Optional command and file-transfer execution timeout
    pub execution_timeout: Option<Duration>,
    /// Maximum file transfer size in bytes
    pub max_transfer_size: u64,
    /// Number of retry attempts
    pub retry_attempts: u32,
    /// Whether to cleanup remote files after operations
    pub cleanup_remote_files: bool,
    /// Enable strict host key checking
    pub strict_host_key_checking: bool,
    /// Path to known_hosts file (only used when strict_host_key_checking is true)
    pub known_hosts_file: Option<std::path::PathBuf>,
}

impl Default for SshConnectionConfig {
    fn default() -> Self {
        Self {
            connection_timeout: Duration::from_secs(30),
            execution_timeout: None,
            max_transfer_size: 100 * 1024 * 1024, // 100MB
            retry_attempts: 3,
            cleanup_remote_files: true,
            strict_host_key_checking: false,
            known_hosts_file: None,
        }
    }
}

/// Outcome of an SSH command whose output is passed through to the caller.
#[derive(Debug)]
pub enum SshCommandStatus {
    /// The SSH subprocess exited normally with this status.
    Exited(ExitStatus),
    /// The configured execution timeout expired and the SSH subprocess was reaped.
    TimedOut,
}

/// File name of a node's private key under `<data_dir>/ssh/nodes/<node_id>/`
pub const NODE_KEY_FILE_NAME: &str = "id_ed25519";
/// File name of a node's certificate, next to its key
pub const NODE_CERT_FILE_NAME: &str = "id_ed25519-cert.pub";
/// Prefix of the `HostKeyAlias` and certificate principal of a node
pub const NODE_ALIAS_PREFIX: &str = "node-";

/// The SSH client refused the node's host key: it differs from the pinned key,
/// or no key is pinned for the node. Callers map it to the `host_key_mismatch`
/// reason; the message may carry text from the node and is only ever logged.
#[derive(Debug, thiserror::Error)]
#[error("SSH host key verification failed: {0}")]
pub struct HostKeyMismatch(pub String);

/// Whether OpenSSH's stderr reports a host key that does not match the pins
pub fn is_host_key_mismatch(stderr: &str) -> bool {
    stderr.contains("REMOTE HOST IDENTIFICATION HAS CHANGED")
        || stderr.contains("Host key verification failed")
        || stderr.contains("Offending key")
        || stderr.contains("host key for") && stderr.contains("has changed")
}

/// Whether an error from a pinned client is a host key mismatch
pub fn error_is_host_key_mismatch(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| cause.is::<HostKeyMismatch>())
}

/// Per-node pinning of an SSH or SCP invocation, derived from the node's key path
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodePin {
    /// `HostKeyAlias`: `node-<node_id>`
    pub host_key_alias: String,
    /// `CertificateFile`, next to the key
    pub certificate_path: std::path::PathBuf,
}

impl NodePin {
    /// Derive the pin from a per-node key path
    /// (`<data_dir>/ssh/nodes/<node_id>/id_ed25519`). Anything else is refused,
    /// so a pinned client can never be pointed at a shared or static key.
    pub fn from_key_path(key_path: &Path) -> Result<Self> {
        let not_a_node_key = || {
            anyhow::anyhow!(
                "{} is not a per-node key (<data_dir>/ssh/nodes/<node_id>/{})",
                key_path.display(),
                NODE_KEY_FILE_NAME
            )
        };
        if key_path.file_name().and_then(|name| name.to_str()) != Some(NODE_KEY_FILE_NAME) {
            return Err(not_a_node_key());
        }
        let node_dir = key_path.parent().ok_or_else(not_a_node_key)?;
        let node_id = node_dir
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.parse::<crate::identity::NodeId>().ok())
            .ok_or_else(not_a_node_key)?;
        let nodes_dir = node_dir.parent().ok_or_else(not_a_node_key)?;
        if nodes_dir.file_name().and_then(|name| name.to_str()) != Some("nodes") {
            return Err(not_a_node_key());
        }
        Ok(Self {
            host_key_alias: format!("{NODE_ALIAS_PREFIX}{node_id}"),
            certificate_path: node_dir.join(NODE_CERT_FILE_NAME),
        })
    }
}

/// Validate a portable SSH account name before passing it to OpenSSH.
pub fn validate_ssh_username(username: &str) -> Result<()> {
    let mut characters = username.chars();
    let Some(first) = characters.next() else {
        return Err(anyhow::anyhow!("Username cannot be empty"));
    };

    if !(first.is_ascii_alphanumeric() || first == '_')
        || !characters.all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.')
        })
    {
        return Err(anyhow::anyhow!("Username contains invalid characters"));
    }

    Ok(())
}

#[derive(Debug)]
struct CapturedCommandOutput {
    status: SshCommandStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// SSH connection details
#[derive(Debug, Clone)]
pub struct SshConnectionDetails {
    /// Target hostname or IP address
    pub host: String,
    /// SSH username
    pub username: String,
    /// SSH port
    pub port: u16,
    /// Path to private key file
    pub private_key_path: std::path::PathBuf,
    /// Connection timeout
    pub timeout: Duration,
}

/// SSH connection manager trait
#[async_trait]
pub trait SshConnectionManager: Send + Sync {
    /// Test SSH connection
    async fn test_connection(&self, details: &SshConnectionDetails) -> Result<()>;

    /// Execute command on remote host
    async fn execute_command(
        &self,
        details: &SshConnectionDetails,
        command: &str,
        capture_output: bool,
    ) -> Result<String>;

    /// Execute command with retry logic
    async fn execute_command_with_retry(
        &self,
        details: &SshConnectionDetails,
        command: &str,
        capture_output: bool,
    ) -> Result<String>;
}

/// SSH file transfer manager trait
#[async_trait]
pub trait SshFileTransferManager: Send + Sync {
    /// Upload file to remote host
    async fn upload_file(
        &self,
        details: &SshConnectionDetails,
        local_path: &Path,
        remote_path: &str,
    ) -> Result<()>;

    /// Download file from remote host
    async fn download_file(
        &self,
        details: &SshConnectionDetails,
        remote_path: &str,
        local_path: &Path,
    ) -> Result<()>;

    /// Clean up remote files
    async fn cleanup_remote_files(
        &self,
        details: &SshConnectionDetails,
        file_paths: &[String],
    ) -> Result<()>;
}

/// Standard SSH client implementation
pub struct StandardSshClient {
    config: SshConnectionConfig,
    /// When set, every invocation pins the node's host key and certificate
    pinned_known_hosts: Option<std::path::PathBuf>,
    ssh_program: std::path::PathBuf,
    scp_program: std::path::PathBuf,
}

impl StandardSshClient {
    /// Create a new SSH client with default configuration
    pub fn new() -> Self {
        Self::with_config(SshConnectionConfig::default())
    }

    /// Create a new SSH client with custom configuration
    pub fn with_config(config: SshConnectionConfig) -> Self {
        Self {
            config,
            pinned_known_hosts: None,
            ssh_program: "ssh".into(),
            scp_program: "scp".into(),
        }
    }

    /// Create a client whose every SSH and SCP invocation passes
    /// `-o StrictHostKeyChecking=yes -o UserKnownHostsFile=<known_hosts_file>
    /// -o GlobalKnownHostsFile=/dev/null -o HostKeyAlias=node-<node_id>
    /// -o IdentitiesOnly=yes -o CertificateFile=<cert> -i <key>`, derived from
    /// the per-node key path in the connection details. It connects to IPv4
    /// literals only, never scans or appends host keys, and ignores the
    /// config's `strict_host_key_checking` and `known_hosts_file`.
    pub fn with_pinned_host_keys(
        config: SshConnectionConfig,
        known_hosts_file: std::path::PathBuf,
    ) -> Self {
        Self {
            pinned_known_hosts: Some(known_hosts_file),
            ..Self::with_config(config)
        }
    }

    /// Use other `ssh` and `scp` programs (a fixed path instead of `$PATH`)
    pub fn with_programs(
        mut self,
        ssh_program: std::path::PathBuf,
        scp_program: std::path::PathBuf,
    ) -> Self {
        self.ssh_program = ssh_program;
        self.scp_program = scp_program;
        self
    }

    /// Whether this client pins host keys and certificates
    pub fn is_pinned(&self) -> bool {
        self.pinned_known_hosts.is_some()
    }

    /// Get client configuration
    pub fn config(&self) -> &SshConnectionConfig {
        &self.config
    }

    fn host_key_options(&self) -> Result<Vec<String>> {
        let mut options = Vec::new();

        if self.config.strict_host_key_checking {
            options.push("StrictHostKeyChecking=yes".to_string());
            let known_hosts = self.get_known_hosts_path()?;
            options.push(format!("UserKnownHostsFile={}", known_hosts.display()));
        } else {
            options.push("StrictHostKeyChecking=no".to_string());
            options.push("UserKnownHostsFile=/dev/null".to_string());
        }

        Ok(options)
    }

    /// `-F /dev/null` for a pinned client, so the verifier user's
    /// `~/.ssh/config` (identity files, `ProxyCommand`, `ControlMaster`, ...)
    /// never applies; nothing for an unpinned client
    fn config_file_args(&self) -> &'static [&'static str] {
        if self.is_pinned() {
            &["-F", "/dev/null"]
        } else {
            &[]
        }
    }

    /// The `-o` options of one invocation: the pinned set for a pinned client,
    /// otherwise the configured set
    pub fn connection_args(
        &self,
        details: &SshConnectionDetails,
        include_batch_mode: bool,
    ) -> Result<Vec<String>> {
        let Some(known_hosts) = &self.pinned_known_hosts else {
            return self.connection_options(include_batch_mode);
        };
        let pin = NodePin::from_key_path(&details.private_key_path)?;
        let mut options = vec![
            "StrictHostKeyChecking=yes".to_string(),
            format!("UserKnownHostsFile={}", known_hosts.display()),
            "GlobalKnownHostsFile=/dev/null".to_string(),
            format!("HostKeyAlias={}", pin.host_key_alias),
            "IdentitiesOnly=yes".to_string(),
            format!("CertificateFile={}", pin.certificate_path.display()),
            // The alias is the only name the pinned lines are filed under
            "CheckHostIP=no".to_string(),
            "LogLevel=ERROR".to_string(),
        ];
        if include_batch_mode {
            options.push("BatchMode=yes".to_string());
        }
        options.push(format!(
            "ConnectTimeout={}",
            self.config.connection_timeout.as_secs()
        ));
        options.push("ServerAliveInterval=15".to_string());
        options.push("ServerAliveCountMax=3".to_string());
        Ok(options)
    }

    fn connection_options(&self, include_batch_mode: bool) -> Result<Vec<String>> {
        let mut options = self.host_key_options()?;
        options.push("LogLevel=ERROR".to_string());
        options.push("IdentitiesOnly=yes".to_string());
        if include_batch_mode {
            options.push("BatchMode=yes".to_string());
        }
        options.push(format!(
            "ConnectTimeout={}",
            self.config.connection_timeout.as_secs()
        ));
        options.push("ServerAliveInterval=15".to_string());
        options.push("ServerAliveCountMax=3".to_string());
        Ok(options)
    }

    /// Validate SSH connection details
    fn validate_connection_details(&self, details: &SshConnectionDetails) -> Result<()> {
        if details.host.is_empty() {
            return Err(anyhow::anyhow!("Host cannot be empty"));
        }

        if details
            .host
            .contains(&[';', '&', '|', '$', '`', '\n', '\r'][..])
        {
            return Err(anyhow::anyhow!("Host contains invalid characters"));
        }

        validate_ssh_username(&details.username)?;

        if self.is_pinned() {
            details.host.parse::<std::net::Ipv4Addr>().map_err(|_| {
                anyhow::anyhow!("A pinned SSH client connects to IPv4 literals only")
            })?;
            NodePin::from_key_path(&details.private_key_path)?;
        }

        if !details.private_key_path.exists() {
            return Err(anyhow::anyhow!(
                "Private key not found: {}",
                details.private_key_path.display()
            ));
        }

        Ok(())
    }

    /// Format host specification for ssh-keygen and known_hosts operations
    fn format_host_spec(host: &str, port: u16) -> String {
        if port == 22 {
            return host.to_string();
        }

        let is_ipv6 = host.contains(':') && !host.starts_with('[');
        if is_ipv6 {
            format!("[{}]:{}", host, port)
        } else if host.starts_with('[') {
            format!("{}:{}", host, port)
        } else {
            format!("[{}]:{}", host, port)
        }
    }

    /// A pinned client never scans, appends or removes host keys: the pins come
    /// from the node directory
    fn refuse_host_key_changes(&self) -> Result<()> {
        if self.is_pinned() {
            return Err(anyhow::anyhow!(
                "A pinned SSH client does not scan or change host keys"
            ));
        }
        Ok(())
    }

    /// Remove host key from known_hosts file
    pub async fn remove_host_key(&self, details: &SshConnectionDetails) -> Result<()> {
        self.refuse_host_key_changes()?;
        let host_spec = Self::format_host_spec(&details.host, details.port);
        let known_hosts_path = self.get_known_hosts_path()?;

        debug!(
            "Removing host key for {} from {}",
            host_spec,
            known_hosts_path.display()
        );

        let output = std::process::Command::new("ssh-keygen")
            .arg("-R")
            .arg(&host_spec)
            .arg("-f")
            .arg(&known_hosts_path)
            .output()
            .map_err(|e| anyhow::anyhow!("Failed to execute ssh-keygen: {}", e))?;

        if output.status.success() {
            debug!("Successfully removed host key for {}", host_spec);
            return Ok(());
        }

        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("not found") || stderr.is_empty() {
            debug!("Host key not found in known_hosts for {}", host_spec);
            return Ok(());
        }

        Err(anyhow::anyhow!(
            "Failed to remove host key for {}: {}",
            host_spec,
            stderr
        ))
    }

    /// Check if host key exists in known_hosts
    fn host_key_exists(&self, details: &SshConnectionDetails) -> Result<bool> {
        let host_spec = Self::format_host_spec(&details.host, details.port);
        let known_hosts_path = self.get_known_hosts_path()?;

        let output = std::process::Command::new("ssh-keygen")
            .arg("-F")
            .arg(&host_spec)
            .arg("-f")
            .arg(&known_hosts_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(|e| anyhow::anyhow!("Failed to check host key: {}", e))?;

        Ok(output.success())
    }

    /// Extract SHA256 fingerprints from ssh-keygen output
    fn extract_sha256_fingerprints(output: &str) -> Vec<String> {
        output
            .lines()
            .filter_map(|line| {
                line.find("SHA256:").and_then(|pos| {
                    let rest = &line[pos + 7..];
                    rest.find(' ').map(|end| rest[..end].to_string())
                })
            })
            .collect()
    }

    /// Get current host key fingerprints from remote host
    async fn get_remote_host_fingerprints(
        &self,
        details: &SshConnectionDetails,
    ) -> Result<Vec<String>> {
        let mut cmd = tokio::process::Command::new("ssh-keyscan");
        cmd.arg("-p")
            .arg(details.port.to_string())
            .arg("-T")
            .arg("5")
            .arg("-t")
            .arg("rsa,ed25519,ecdsa")
            .arg(&details.host)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());

        let output = timeout(Duration::from_secs(10), cmd.output())
            .await
            .map_err(|_| anyhow::anyhow!("Host key scan timeout"))?
            .map_err(|e| anyhow::anyhow!("Failed to scan host key: {}", e))?;

        if !output.status.success() || output.stdout.is_empty() {
            return Err(anyhow::anyhow!("Failed to retrieve remote host key"));
        }

        let mut fingerprint_cmd = std::process::Command::new("ssh-keygen");
        fingerprint_cmd
            .arg("-lf")
            .arg("-")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());

        let mut child = fingerprint_cmd
            .spawn()
            .map_err(|e| anyhow::anyhow!("Failed to spawn ssh-keygen: {}", e))?;

        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin
                .write_all(&output.stdout)
                .map_err(|e| anyhow::anyhow!("Failed to write to ssh-keygen stdin: {}", e))?;
            stdin
                .flush()
                .map_err(|e| anyhow::anyhow!("Failed to flush ssh-keygen stdin: {}", e))?;
            drop(stdin);
        }

        let fp_output = child
            .wait_with_output()
            .map_err(|e| anyhow::anyhow!("Failed to get fingerprint: {}", e))?;

        let fingerprint_output = String::from_utf8_lossy(&fp_output.stdout);
        let fingerprints = Self::extract_sha256_fingerprints(&fingerprint_output);

        if fingerprints.is_empty() {
            return Err(anyhow::anyhow!(
                "No fingerprints extracted from remote host"
            ));
        }

        Ok(fingerprints)
    }

    /// Get existing host key fingerprints from known_hosts
    fn get_known_host_fingerprints(&self, details: &SshConnectionDetails) -> Result<Vec<String>> {
        let host_spec = Self::format_host_spec(&details.host, details.port);
        let known_hosts_path = self.get_known_hosts_path()?;

        let output = std::process::Command::new("ssh-keygen")
            .arg("-F")
            .arg(&host_spec)
            .arg("-f")
            .arg(&known_hosts_path)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .output()
            .map_err(|e| anyhow::anyhow!("Failed to check known host: {}", e))?;

        if !output.status.success() {
            return Err(anyhow::anyhow!("Host not found in known_hosts"));
        }

        let known_host_entry = String::from_utf8_lossy(&output.stdout);

        let mut fingerprint_cmd = std::process::Command::new("ssh-keygen");
        fingerprint_cmd
            .arg("-lf")
            .arg("-")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());

        let mut child = fingerprint_cmd
            .spawn()
            .map_err(|e| anyhow::anyhow!("Failed to spawn ssh-keygen: {}", e))?;

        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin
                .write_all(known_host_entry.as_bytes())
                .map_err(|e| anyhow::anyhow!("Failed to write to ssh-keygen stdin: {}", e))?;
            stdin
                .flush()
                .map_err(|e| anyhow::anyhow!("Failed to flush ssh-keygen stdin: {}", e))?;
            drop(stdin);
        }

        let fp_output = child
            .wait_with_output()
            .map_err(|e| anyhow::anyhow!("Failed to get fingerprint: {}", e))?;

        let fingerprint_output = String::from_utf8_lossy(&fp_output.stdout);
        let fingerprints = Self::extract_sha256_fingerprints(&fingerprint_output);

        if fingerprints.is_empty() {
            return Err(anyhow::anyhow!(
                "No fingerprints extracted from known_hosts"
            ));
        }

        Ok(fingerprints)
    }

    /// Refresh host key only if it's mismatched or missing
    pub async fn refresh_host_key(&self, details: &SshConnectionDetails) -> Result<()> {
        self.refuse_host_key_changes()?;
        debug!("Checking host key for {}:{}", details.host, details.port);

        let exists = self.host_key_exists(details)?;

        if !exists {
            debug!(
                "No existing host key for {}:{}, adding new key",
                details.host, details.port
            );
            return self.ensure_host_key_available(details).await;
        }

        let remote_fps = self.get_remote_host_fingerprints(details).await?;
        let known_fps = self.get_known_host_fingerprints(details)?;

        let has_matching_key = remote_fps.iter().any(|rfp| known_fps.contains(rfp));

        if has_matching_key {
            debug!(
                "Host key for {}:{} has matching fingerprints, no refresh needed",
                details.host, details.port
            );
            debug!("Remote fingerprints: {:?}", remote_fps);
            debug!("Known fingerprints: {:?}", known_fps);
            return Ok(());
        }

        warn!(
            "Host key mismatch detected for {}:{}, refreshing",
            details.host, details.port
        );
        debug!("Remote fingerprints: {:?}", remote_fps);
        debug!("Known fingerprints: {:?}", known_fps);

        self.remove_host_key(details).await?;
        self.ensure_host_key_available(details).await?;

        debug!(
            "Successfully refreshed host key for {}:{}",
            details.host, details.port
        );
        Ok(())
    }

    /// Ensure SSH host key is available
    pub async fn ensure_host_key_available(&self, details: &SshConnectionDetails) -> Result<()> {
        self.refuse_host_key_changes()?;
        debug!(
            "Ensuring host key available for {}:{}",
            details.host, details.port
        );

        let known_hosts_path = self.get_known_hosts_path()?;
        self.ensure_ssh_directory(&known_hosts_path)?;

        let mut cmd = tokio::process::Command::new("ssh-keyscan");
        cmd.arg("-p")
            .arg(details.port.to_string())
            .arg("-T")
            .arg("5")
            .arg("-t")
            .arg("rsa,ed25519,ecdsa")
            .arg(&details.host)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());

        let output = timeout(Duration::from_secs(10), cmd.output())
            .await
            .map_err(|_| anyhow::anyhow!("Host key scan timeout after 10s"))?
            .map_err(|e| anyhow::anyhow!("Failed to execute ssh-keyscan: {}", e))?;

        if !output.status.success() || output.stdout.is_empty() {
            return Err(anyhow::anyhow!("ssh-keyscan failed or returned no keys"));
        }

        use std::fs::OpenOptions;
        use std::io::Write;

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&known_hosts_path)
            .map_err(|e| anyhow::anyhow!("Failed to open known_hosts: {}", e))?;

        file.write_all(&output.stdout)
            .map_err(|e| anyhow::anyhow!("Failed to write to known_hosts: {}", e))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&known_hosts_path, std::fs::Permissions::from_mode(0o600))
                .map_err(|e| anyhow::anyhow!("Failed to set known_hosts permissions: {}", e))?;
        }

        debug!(
            "Successfully added host keys for {}:{} to {}",
            details.host,
            details.port,
            known_hosts_path.display()
        );

        Ok(())
    }

    /// Get the path to known_hosts file
    fn get_known_hosts_path(&self) -> Result<std::path::PathBuf> {
        if let Some(ref path) = self.config.known_hosts_file {
            return Ok(path.clone());
        }

        match std::env::var("HOME") {
            Ok(home) => Ok(std::path::PathBuf::from(home)
                .join(".ssh")
                .join("known_hosts")),
            Err(_) => {
                warn!("HOME environment variable not set, using /tmp/known_hosts");
                Ok(std::path::PathBuf::from("/tmp/known_hosts"))
            }
        }
    }

    /// Ensure .ssh directory exists with proper permissions
    fn ensure_ssh_directory(&self, known_hosts_path: &std::path::Path) -> Result<()> {
        if let Some(ssh_dir) = known_hosts_path.parent() {
            std::fs::create_dir_all(ssh_dir)
                .map_err(|e| anyhow::anyhow!("Failed to create .ssh directory: {}", e))?;

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(ssh_dir, std::fs::Permissions::from_mode(0o700)).map_err(
                    |e| anyhow::anyhow!("Failed to set .ssh directory permissions: {}", e),
                )?;
            }
        }
        Ok(())
    }

    /// Execute command and return streaming Child process for real-time output
    /// This is useful for long-running commands like log streaming
    pub async fn execute_command_streaming(
        &self,
        details: &SshConnectionDetails,
        command: &str,
    ) -> Result<tokio::process::Child> {
        self.validate_connection_details(details)?;

        let mut cmd = tokio::process::Command::new(&self.ssh_program);
        cmd.args(self.config_file_args())
            .arg("-i")
            .arg(&details.private_key_path)
            .arg("-p")
            .arg(details.port.to_string());

        for option in self.connection_args(details, true)? {
            cmd.arg("-o").arg(option);
        }

        cmd.arg(format!("{}@{}", details.username, details.host))
            .arg(command);

        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        debug!("Spawning SSH streaming command");

        cmd.kill_on_drop(true);
        cmd.spawn()
            .map_err(|e| anyhow::anyhow!("Failed to spawn SSH streaming command: {}", e))
    }

    async fn wait_for_child(&self, child: &mut Child) -> Result<SshCommandStatus> {
        let Some(execution_timeout) = self.config.execution_timeout else {
            return child
                .wait()
                .await
                .map(SshCommandStatus::Exited)
                .map_err(Into::into);
        };

        match timeout(execution_timeout, child.wait()).await {
            Ok(status) => Ok(SshCommandStatus::Exited(status?)),
            Err(_) => {
                child.start_kill().map_err(|error| {
                    anyhow::anyhow!("Failed to kill timed-out subprocess: {}", error)
                })?;
                child.wait().await.map_err(|error| {
                    anyhow::anyhow!("Failed to reap timed-out subprocess: {}", error)
                })?;
                Ok(SshCommandStatus::TimedOut)
            }
        }
    }

    async fn execute_process(
        &self,
        command: &mut Command,
        capture_output: bool,
    ) -> Result<CapturedCommandOutput> {
        command.stdin(Stdio::null());
        if capture_output {
            command.stdout(Stdio::piped()).stderr(Stdio::piped());
        } else {
            command.stdout(Stdio::null()).stderr(Stdio::null());
        }
        command.kill_on_drop(true);

        let mut child = command.spawn()?;
        let stdout_task = child.stdout.take().map(|mut stdout| {
            tokio::spawn(async move {
                let mut output = Vec::new();
                stdout.read_to_end(&mut output).await?;
                Ok::<_, std::io::Error>(output)
            })
        });
        let stderr_task = child.stderr.take().map(|mut stderr| {
            tokio::spawn(async move {
                let mut output = Vec::new();
                stderr.read_to_end(&mut output).await?;
                Ok::<_, std::io::Error>(output)
            })
        });

        let status = self.wait_for_child(&mut child).await?;
        let stdout = match stdout_task {
            Some(task) => task.await??,
            None => Vec::new(),
        };
        let stderr = match stderr_task {
            Some(task) => task.await??,
            None => Vec::new(),
        };

        Ok(CapturedCommandOutput {
            status,
            stdout,
            stderr,
        })
    }

    /// Execute an SSH command with byte-for-byte stdout and stderr pass-through.
    pub async fn execute_command_passthrough(
        &self,
        details: &SshConnectionDetails,
        command: &str,
    ) -> Result<SshCommandStatus> {
        self.execute_command_passthrough_with_program(details, command, &self.ssh_program)
            .await
    }

    async fn execute_command_passthrough_with_program(
        &self,
        details: &SshConnectionDetails,
        command: &str,
        program: &Path,
    ) -> Result<SshCommandStatus> {
        self.execute_command_with_program_and_stdio(
            details,
            command,
            program,
            Stdio::inherit(),
            Stdio::inherit(),
        )
        .await
    }

    async fn execute_command_with_program_and_stdio(
        &self,
        details: &SshConnectionDetails,
        command: &str,
        program: &Path,
        stdout: Stdio,
        stderr: Stdio,
    ) -> Result<SshCommandStatus> {
        self.validate_connection_details(details)?;

        let mut cmd = Command::new(program);
        cmd.args(self.config_file_args())
            .arg("-i")
            .arg(&details.private_key_path)
            .arg("-p")
            .arg(details.port.to_string());

        for option in self.connection_args(details, true)? {
            cmd.arg("-o").arg(option);
        }

        cmd.arg(format!("{}@{}", details.username, details.host))
            .arg(command)
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(stderr);

        debug!("Executing SSH command with pass-through output");

        cmd.kill_on_drop(true);
        let mut child = cmd
            .spawn()
            .map_err(|e| anyhow::anyhow!("Failed to spawn SSH command: {}", e))?;
        self.wait_for_child(&mut child).await
    }

    /// Internal SSH command execution
    async fn execute_ssh_command(
        &self,
        details: &SshConnectionDetails,
        command: &str,
        capture_output: bool,
    ) -> Result<String> {
        let mut cmd = Command::new(&self.ssh_program);
        cmd.args(self.config_file_args())
            .arg("-i")
            .arg(&details.private_key_path)
            .arg("-p")
            .arg(details.port.to_string());

        for option in self.connection_args(details, true)? {
            cmd.arg("-o").arg(option);
        }

        cmd.arg(format!("{}@{}", details.username, details.host))
            .arg(command);

        debug!("Executing SSH command");

        // A pinned client always reads stderr, to tell a host key mismatch
        // from other failures
        let output = self
            .execute_process(&mut cmd, capture_output || self.is_pinned())
            .await
            .map_err(|e| anyhow::anyhow!("Failed to execute SSH command: {}", e))?;

        match output.status {
            SshCommandStatus::Exited(status) if status.success() => {
                let stdout = String::from_utf8_lossy(&output.stdout).to_string();
                debug!("Command executed successfully");
                Ok(stdout)
            }
            SshCommandStatus::Exited(_) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                debug!("SSH command failed: {}", stderr);
                if self.is_pinned() && is_host_key_mismatch(&stderr) {
                    return Err(HostKeyMismatch(stderr.trim().to_string()).into());
                }
                Err(anyhow::anyhow!("SSH command failed: {}", stderr))
            }
            SshCommandStatus::TimedOut => {
                debug!("Command execution timed out");
                Err(anyhow::anyhow!("Command execution timed out"))
            }
        }
    }
}

impl Default for StandardSshClient {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl SshConnectionManager for StandardSshClient {
    async fn test_connection(&self, details: &SshConnectionDetails) -> Result<()> {
        info!(
            "Testing SSH connection to {}@{}",
            details.username, details.host
        );

        self.validate_connection_details(details)?;

        match self
            .execute_ssh_command(details, "echo 'connection_test'", true)
            .await
        {
            Ok(output) => {
                if output.trim() == "connection_test" {
                    info!("SSH connection test successful");
                    Ok(())
                } else {
                    Err(anyhow::anyhow!("Unexpected response from connection test"))
                }
            }
            Err(e) => {
                debug!("SSH connection test failed: {}", e);
                Err(e)
            }
        }
    }

    async fn execute_command(
        &self,
        details: &SshConnectionDetails,
        command: &str,
        capture_output: bool,
    ) -> Result<String> {
        // Only the program and its first argument: a command line can carry
        // environment values and other secrets
        info!(
            "Executing command: {}",
            command
                .split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
        );

        self.validate_connection_details(details)?;

        self.execute_ssh_command(details, command, capture_output)
            .await
    }

    async fn execute_command_with_retry(
        &self,
        details: &SshConnectionDetails,
        command: &str,
        capture_output: bool,
    ) -> Result<String> {
        let mut last_error = None;

        for attempt in 1..=self.config.retry_attempts {
            debug!(
                "Command execution attempt {} of {}",
                attempt, self.config.retry_attempts
            );

            match self.execute_command(details, command, capture_output).await {
                Ok(output) => return Ok(output),
                Err(e) if error_is_host_key_mismatch(&e) => return Err(e),
                Err(e) => {
                    warn!("Command execution attempt {} failed: {}", attempt, e);
                    last_error = Some(e);

                    if attempt < self.config.retry_attempts {
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    }
                }
            }
        }

        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("All retry attempts failed")))
    }
}

#[async_trait]
impl SshFileTransferManager for StandardSshClient {
    async fn upload_file(
        &self,
        details: &SshConnectionDetails,
        local_path: &Path,
        remote_path: &str,
    ) -> Result<()> {
        info!(
            "Uploading file {} to {}@{} at {}",
            local_path.display(),
            details.username,
            details.host,
            remote_path
        );

        self.validate_connection_details(details)?;

        if !local_path.exists() {
            return Err(anyhow::anyhow!(
                "Local file not found: {}",
                local_path.display()
            ));
        }

        let file_size = std::fs::metadata(local_path)?.len();
        if file_size > self.config.max_transfer_size {
            return Err(anyhow::anyhow!(
                "File size {} exceeds maximum transfer size {}",
                file_size,
                self.config.max_transfer_size
            ));
        }

        let mut cmd = Command::new(&self.scp_program);
        cmd.args(self.config_file_args())
            .arg("-i")
            .arg(&details.private_key_path)
            .arg("-P")
            .arg(details.port.to_string());

        for option in self.connection_args(details, false)? {
            cmd.arg("-o").arg(option);
        }

        cmd.arg(local_path).arg(format!(
            "{}@{}:{}",
            details.username, details.host, remote_path
        ));

        debug!("Executing SCP upload command");

        let output = self.execute_process(&mut cmd, true).await?;

        match output.status {
            SshCommandStatus::Exited(status) if status.success() => {
                info!("File upload successful");
                Ok(())
            }
            SshCommandStatus::Exited(_) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                debug!("File upload failed: {}", stderr);
                if self.is_pinned() && is_host_key_mismatch(&stderr) {
                    return Err(HostKeyMismatch(stderr.trim().to_string()).into());
                }
                Err(anyhow::anyhow!("SCP upload failed: {}", stderr))
            }
            SshCommandStatus::TimedOut => {
                debug!("File upload timed out");
                Err(anyhow::anyhow!("File upload timed out"))
            }
        }
    }

    async fn download_file(
        &self,
        details: &SshConnectionDetails,
        remote_path: &str,
        local_path: &Path,
    ) -> Result<()> {
        info!(
            "Downloading file {} from {}@{} to {}",
            remote_path,
            details.username,
            details.host,
            local_path.display()
        );

        self.validate_connection_details(details)?;

        let mut cmd = Command::new(&self.scp_program);
        cmd.args(self.config_file_args())
            .arg("-i")
            .arg(&details.private_key_path)
            .arg("-P")
            .arg(details.port.to_string());

        for option in self.connection_args(details, false)? {
            cmd.arg("-o").arg(option);
        }

        cmd.arg(format!(
            "{}@{}:{}",
            details.username, details.host, remote_path
        ))
        .arg(local_path);

        debug!("Executing SCP download command");

        let output = self.execute_process(&mut cmd, true).await?;

        match output.status {
            SshCommandStatus::Exited(status) if status.success() => {
                info!("File download successful");
                Ok(())
            }
            SshCommandStatus::Exited(_) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                debug!("File download failed: {}", stderr);
                if self.is_pinned() && is_host_key_mismatch(&stderr) {
                    return Err(HostKeyMismatch(stderr.trim().to_string()).into());
                }
                Err(anyhow::anyhow!("SCP download failed: {}", stderr))
            }
            SshCommandStatus::TimedOut => {
                debug!("File download timed out");
                Err(anyhow::anyhow!("File download timed out"))
            }
        }
    }

    async fn cleanup_remote_files(
        &self,
        details: &SshConnectionDetails,
        file_paths: &[String],
    ) -> Result<()> {
        if !self.config.cleanup_remote_files || file_paths.is_empty() {
            return Ok(());
        }

        info!("Cleaning up {} remote files", file_paths.len());

        let rm_command = format!("rm -f {}", file_paths.join(" "));

        match self.execute_command(details, &rm_command, false).await {
            Ok(_) => {
                info!("Remote file cleanup successful");
                Ok(())
            }
            Err(e) => {
                warn!("Remote file cleanup failed: {}", e);
                // Don't fail the entire operation for cleanup errors
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_ssh_details() -> SshConnectionDetails {
        SshConnectionDetails {
            host: "test.example.com".to_string(),
            username: "testuser".to_string(),
            port: 22,
            private_key_path: std::path::PathBuf::from("/tmp/test_key"),
            timeout: Duration::from_secs(30),
        }
    }

    fn default_known_hosts_path_for_test() -> std::path::PathBuf {
        match std::env::var("HOME") {
            Ok(home) => std::path::PathBuf::from(home)
                .join(".ssh")
                .join("known_hosts"),
            Err(_) => std::path::PathBuf::from("/tmp/known_hosts"),
        }
    }

    #[test]
    fn test_host_spec_formatting_standard_port() {
        let details = create_test_ssh_details();

        let host_spec = StandardSshClient::format_host_spec(&details.host, details.port);

        assert_eq!(host_spec, "test.example.com");
    }

    #[test]
    fn test_host_spec_formatting_custom_port() {
        let mut details = create_test_ssh_details();
        details.port = 2222;

        let host_spec = StandardSshClient::format_host_spec(&details.host, details.port);

        assert_eq!(host_spec, "[test.example.com]:2222");
    }

    #[test]
    fn test_ssh_connection_config_default() {
        let config = SshConnectionConfig::default();
        assert_eq!(config.connection_timeout, Duration::from_secs(30));
        assert_eq!(config.execution_timeout, None);
        assert_eq!(config.max_transfer_size, 100 * 1024 * 1024);
        assert_eq!(config.retry_attempts, 3);
        assert!(config.cleanup_remote_files);
        assert!(!config.strict_host_key_checking);
        assert!(config.known_hosts_file.is_none());
    }

    #[tokio::test]
    async fn process_execution_captures_streams_and_nonzero_status() {
        let client = StandardSshClient::new();
        let mut command = Command::new("sh");
        command
            .arg("-c")
            .arg("printf stdout-bytes; printf stderr-bytes >&2; exit 3");

        let output = client.execute_process(&mut command, true).await.unwrap();

        match output.status {
            SshCommandStatus::Exited(status) => assert_eq!(status.code(), Some(3)),
            SshCommandStatus::TimedOut => panic!("command unexpectedly timed out"),
        }
        assert_eq!(output.stdout, b"stdout-bytes");
        assert_eq!(output.stderr, b"stderr-bytes");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn execution_timeout_kills_and_reaps_child() {
        let client = StandardSshClient::with_config(SshConnectionConfig {
            execution_timeout: Some(Duration::from_millis(50)),
            ..SshConnectionConfig::default()
        });
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        let pid = child.id().unwrap();

        let status = client.wait_for_child(&mut child).await.unwrap();

        assert!(matches!(status, SshCommandStatus::TimedOut));
        assert_eq!(unsafe { libc::kill(pid as i32, 0) }, -1);
    }

    /// Waits until a script this test just wrote can be executed. Other tests in
    /// this process spawn children concurrently; a child forked while
    /// `std::fs::write` held the script open for writing keeps a copy of that
    /// descriptor until it execs, and exec of the script fails with ETXTBSY
    /// ("Text file busy") until then. The window is short and does not recur
    /// once the write is done, so a bounded retry makes the test deterministic.
    #[cfg(unix)]
    pub(super) fn wait_until_executable(path: &std::path::Path) {
        for _ in 0..200 {
            match std::process::Command::new(path)
                .arg("probe")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
            {
                Ok(_) => return,
                Err(e) if e.raw_os_error() == Some(libc::ETXTBSY) => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => panic!("cannot run {}: {e}", path.display()),
            }
        }
        panic!("{} stayed busy (ETXTBSY) for 2 s", path.display());
    }

    #[cfg(unix)]
    fn parse_pid_contents(raw: &str) -> Option<i32> {
        let pid = raw.trim().parse::<i32>().ok()?;
        (pid > 0).then_some(pid)
    }

    #[cfg(unix)]
    #[test]
    fn parse_pid_contents_ignores_empty_or_invalid_and_accepts_positive_pid() {
        assert_eq!(parse_pid_contents(""), None);
        assert_eq!(parse_pid_contents("   \n"), None);
        assert_eq!(parse_pid_contents("0\n"), None);
        assert_eq!(parse_pid_contents("-5"), None);
        assert_eq!(parse_pid_contents("not-a-pid"), None);
        assert_eq!(parse_pid_contents("4242\n"), Some(4242));
        assert_eq!(parse_pid_contents(" 99 "), Some(99));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn passthrough_preserves_streams_status_timeout_and_cancellation() {
        use std::os::unix::fs::PermissionsExt;

        let temp_dir = tempfile::tempdir().unwrap();
        let fake_ssh = temp_dir.path().join("fake-ssh");
        let private_key = temp_dir.path().join("key");
        let cancellation_pid_file = temp_dir.path().join("cancel-pid");
        let stdout_file = temp_dir.path().join("stdout");
        let stderr_file = temp_dir.path().join("stderr");
        std::fs::write(
            &fake_ssh,
            r#"#!/bin/sh
for last_arg do :; done
case "$last_arg" in
  success) printf 'stdout-bytes'; printf 'stderr-bytes' >&2; exit 0 ;;
  exit-3) exit 3 ;;
  hang) exec sleep 30 ;;
  cancel:*)
    target="${last_arg#cancel:}"
    tmp="${target}.tmp"
    printf '%s\n' "$$" > "$tmp" && mv "$tmp" "$target"
    exec sleep 30
    ;;
esac
exit 255
"#,
        )
        .unwrap();
        std::fs::set_permissions(&fake_ssh, std::fs::Permissions::from_mode(0o755)).unwrap();
        wait_until_executable(&fake_ssh);
        std::fs::write(&private_key, "test-key").unwrap();
        let details = SshConnectionDetails {
            host: "example.test".to_string(),
            username: "testuser".to_string(),
            port: 22,
            private_key_path: private_key,
            timeout: Duration::from_secs(30),
        };
        let client = StandardSshClient::new();

        let success = client
            .execute_command_with_program_and_stdio(
                &details,
                "success",
                &fake_ssh,
                Stdio::from(std::fs::File::create(&stdout_file).unwrap()),
                Stdio::from(std::fs::File::create(&stderr_file).unwrap()),
            )
            .await
            .unwrap();
        let failure = client
            .execute_command_with_program_and_stdio(
                &details,
                "exit-3",
                &fake_ssh,
                Stdio::null(),
                Stdio::null(),
            )
            .await
            .unwrap();

        assert!(matches!(
            success,
            SshCommandStatus::Exited(status) if status.success()
        ));
        assert_eq!(std::fs::read(&stdout_file).unwrap(), b"stdout-bytes");
        assert_eq!(std::fs::read(&stderr_file).unwrap(), b"stderr-bytes");
        assert!(matches!(
            failure,
            SshCommandStatus::Exited(status) if status.code() == Some(3)
        ));

        let timeout_client = StandardSshClient::with_config(SshConnectionConfig {
            execution_timeout: Some(Duration::from_millis(50)),
            ..SshConnectionConfig::default()
        });
        let timeout_status = timeout_client
            .execute_command_passthrough_with_program(&details, "hang", &fake_ssh)
            .await
            .unwrap();

        assert!(matches!(timeout_status, SshCommandStatus::TimedOut));

        let cancelled_pid: i32 = {
            let cancellation_command = format!("cancel:{}", cancellation_pid_file.display());
            let cancellation = client.execute_command_with_program_and_stdio(
                &details,
                &cancellation_command,
                &fake_ssh,
                Stdio::null(),
                Stdio::null(),
            );
            tokio::pin!(cancellation);
            let wait_until_started = async {
                loop {
                    if let Some(pid) = std::fs::read_to_string(&cancellation_pid_file)
                        .ok()
                        .and_then(|raw| parse_pid_contents(&raw))
                    {
                        return pid;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            };

            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::select! {
                    result = &mut cancellation => {
                        panic!("fake SSH exited before cancellation: {result:?}")
                    }
                    pid = wait_until_started => pid,
                }
            })
            .await
            .unwrap()
        };

        tokio::time::timeout(Duration::from_secs(5), async {
            while unsafe { libc::kill(cancelled_pid, 0) } == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    #[test]
    fn test_connection_options_non_strict_include_log_level_error() {
        let client = StandardSshClient::new();

        let options = client.connection_options(true).unwrap();

        assert_eq!(
            options,
            vec![
                "StrictHostKeyChecking=no".to_string(),
                "UserKnownHostsFile=/dev/null".to_string(),
                "LogLevel=ERROR".to_string(),
                "IdentitiesOnly=yes".to_string(),
                "BatchMode=yes".to_string(),
                "ConnectTimeout=30".to_string(),
                "ServerAliveInterval=15".to_string(),
                "ServerAliveCountMax=3".to_string(),
            ]
        );
    }

    #[test]
    fn test_connection_options_strict_include_known_hosts_and_log_level_error() {
        let client = StandardSshClient::with_config(SshConnectionConfig {
            strict_host_key_checking: true,
            known_hosts_file: Some(std::path::PathBuf::from("/tmp/basilica_known_hosts")),
            connection_timeout: Duration::from_secs(7),
            ..SshConnectionConfig::default()
        });

        let options = client.connection_options(false).unwrap();

        assert_eq!(
            options,
            vec![
                "StrictHostKeyChecking=yes".to_string(),
                "UserKnownHostsFile=/tmp/basilica_known_hosts".to_string(),
                "LogLevel=ERROR".to_string(),
                "IdentitiesOnly=yes".to_string(),
                "ConnectTimeout=7".to_string(),
                "ServerAliveInterval=15".to_string(),
                "ServerAliveCountMax=3".to_string(),
            ]
        );
    }

    #[test]
    fn test_connection_options_strict_use_default_known_hosts_path() {
        let client = StandardSshClient::with_config(SshConnectionConfig {
            strict_host_key_checking: true,
            known_hosts_file: None,
            connection_timeout: Duration::from_secs(7),
            ..SshConnectionConfig::default()
        });
        let expected_known_hosts = default_known_hosts_path_for_test();

        let options = client.connection_options(false).unwrap();

        assert_eq!(
            options,
            vec![
                "StrictHostKeyChecking=yes".to_string(),
                format!("UserKnownHostsFile={}", expected_known_hosts.display()),
                "LogLevel=ERROR".to_string(),
                "IdentitiesOnly=yes".to_string(),
                "ConnectTimeout=7".to_string(),
                "ServerAliveInterval=15".to_string(),
                "ServerAliveCountMax=3".to_string(),
            ]
        );
    }

    #[test]
    fn test_connection_details_validation() {
        let client = StandardSshClient::new();

        let mut details = create_test_ssh_details();
        details.host = String::new();

        let result = client.validate_connection_details(&details);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Host cannot be empty"));

        let mut details = create_test_ssh_details();
        details.username = String::new();

        let result = client.validate_connection_details(&details);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Username cannot be empty"));
    }

    #[test]
    fn ssh_username_validation_accepts_portable_account_names() {
        for username in ["root", "ubuntu22", "_service", "azure-user", "user.name"] {
            validate_ssh_username(username).unwrap();
        }
    }

    #[test]
    fn ssh_username_validation_rejects_option_injection_and_invalid_names() {
        for username in [
            "-oProxyCommand=echo injected",
            "user name",
            "user@example.com",
            "user/name",
            "user\\name",
            "usér",
        ] {
            assert!(
                validate_ssh_username(username).is_err(),
                "username should be rejected: {username}"
            );
        }
    }

    #[test]
    fn test_extract_sha256_fingerprints() {
        let output = "3072 SHA256:uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s github.com (RSA)\n\
                      256 SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU github.com (ED25519)\n\
                      256 SHA256:p2QAMXNIC1TJYWeIOttrVc98/R1BUFWu3/LiyKgUfQM |1|hash| (ECDSA)";

        let fingerprints = StandardSshClient::extract_sha256_fingerprints(output);

        assert_eq!(fingerprints.len(), 3);
        assert!(fingerprints.contains(&"uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s".to_string()));
        assert!(fingerprints.contains(&"+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU".to_string()));
        assert!(fingerprints.contains(&"p2QAMXNIC1TJYWeIOttrVc98/R1BUFWu3/LiyKgUfQM".to_string()));
    }

    #[test]
    fn test_extract_sha256_fingerprints_empty() {
        let output = "No SHA256 fingerprints here";
        let fingerprints = StandardSshClient::extract_sha256_fingerprints(output);
        assert!(fingerprints.is_empty());
    }

    #[test]
    fn test_extract_sha256_fingerprints_mixed() {
        let output = "# Host github.com found: line 1\n\
                      256 SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU |1|hash| (ED25519)\n\
                      # Comment line\n\
                      3072 SHA256:uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s |1|hash| (RSA)";

        let fingerprints = StandardSshClient::extract_sha256_fingerprints(output);

        assert_eq!(fingerprints.len(), 2);
        assert!(fingerprints.contains(&"+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU".to_string()));
        assert!(fingerprints.contains(&"uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s".to_string()));
    }

    #[test]
    fn test_extract_sha256_fingerprints_real_scenario() {
        let output =
            "256 SHA256:ZRvRYFEFyp5VGOwzrIhCEYHTQI4Gk6z0by/qD8bIAFE 31.22.104.140 (ED25519)\n\
                      3072 SHA256:wJjqSeEKT4m8Oz9lM7l1I6GMlJKFfh3ozKM9W5g/mVQ 31.22.104.140 (RSA)";

        let fingerprints = StandardSshClient::extract_sha256_fingerprints(output);

        assert_eq!(fingerprints.len(), 2);
        assert!(fingerprints.contains(&"ZRvRYFEFyp5VGOwzrIhCEYHTQI4Gk6z0by/qD8bIAFE".to_string()));
        assert!(fingerprints.contains(&"wJjqSeEKT4m8Oz9lM7l1I6GMlJKFfh3ozKM9W5g/mVQ".to_string()));
    }

    #[test]
    fn test_host_spec_port_22_no_brackets() {
        let details = SshConnectionDetails {
            host: "31.22.104.140".to_string(),
            username: "ubuntu".to_string(),
            port: 22,
            private_key_path: std::path::PathBuf::from("/tmp/key"),
            timeout: Duration::from_secs(30),
        };

        let host_spec = StandardSshClient::format_host_spec(&details.host, details.port);

        assert_eq!(host_spec, "31.22.104.140");
    }

    #[test]
    fn test_host_spec_custom_port_with_brackets() {
        let details = SshConnectionDetails {
            host: "31.22.104.140".to_string(),
            username: "ubuntu".to_string(),
            port: 2222,
            private_key_path: std::path::PathBuf::from("/tmp/key"),
            timeout: Duration::from_secs(30),
        };

        let host_spec = StandardSshClient::format_host_spec(&details.host, details.port);

        assert_eq!(host_spec, "[31.22.104.140]:2222");
    }

    #[test]
    fn test_host_spec_ipv6_port_22() {
        let host_spec = StandardSshClient::format_host_spec("2001:db8::1", 22);
        assert_eq!(host_spec, "2001:db8::1");
    }

    #[test]
    fn test_host_spec_ipv6_custom_port() {
        let host_spec = StandardSshClient::format_host_spec("2001:db8::1", 2222);
        assert_eq!(host_spec, "[2001:db8::1]:2222");
    }

    #[test]
    fn test_host_spec_ipv6_already_bracketed() {
        let host_spec = StandardSshClient::format_host_spec("[2001:db8::1]", 2222);
        assert_eq!(host_spec, "[2001:db8::1]:2222");
    }
}

#[cfg(test)]
mod pinned_tests {
    use super::*;
    use crate::identity::NodeId;

    struct PinnedFixture {
        _dir: tempfile::TempDir,
        node_id: NodeId,
        key_path: std::path::PathBuf,
        known_hosts: std::path::PathBuf,
    }

    fn fixture() -> PinnedFixture {
        let dir = tempfile::tempdir().unwrap();
        let node_id = NodeId::generate();
        let node_dir = dir
            .path()
            .join("ssh")
            .join("nodes")
            .join(node_id.to_string());
        std::fs::create_dir_all(&node_dir).unwrap();
        let key_path = node_dir.join(NODE_KEY_FILE_NAME);
        std::fs::write(&key_path, "key").unwrap();
        let known_hosts = dir.path().join("ssh").join("known_hosts");
        PinnedFixture {
            _dir: dir,
            node_id,
            key_path,
            known_hosts,
        }
    }

    fn details(fixture: &PinnedFixture, host: &str) -> SshConnectionDetails {
        SshConnectionDetails {
            host: host.to_string(),
            username: "ubuntu".to_string(),
            port: 2222,
            private_key_path: fixture.key_path.clone(),
            timeout: Duration::from_secs(5),
        }
    }

    fn pinned_client(fixture: &PinnedFixture) -> StandardSshClient {
        // The config asks for the unpinned behaviour; a pinned client ignores it
        StandardSshClient::with_pinned_host_keys(
            SshConnectionConfig {
                strict_host_key_checking: false,
                known_hosts_file: None,
                ..SshConnectionConfig::default()
            },
            fixture.known_hosts.clone(),
        )
    }

    fn assert_pinned(args: &[String], fixture: &PinnedFixture) {
        let option = |name: &str| -> Vec<&String> {
            args.windows(2)
                .filter(|pair| pair[0] == "-o" && pair[1].starts_with(&format!("{name}=")))
                .map(|pair| &pair[1])
                .collect()
        };
        let one = |name: &str, value: String| {
            assert_eq!(
                option(name),
                vec![&format!("{name}={value}")],
                "missing or duplicated {name} in {args:?}"
            );
        };
        // No per-user ssh config: `-F /dev/null`, once
        assert_eq!(
            args.windows(2)
                .filter(|pair| pair[0] == "-F" && pair[1] == "/dev/null")
                .count(),
            1,
            "-F /dev/null missing or duplicated in {args:?}"
        );
        assert_eq!(args.iter().filter(|a| *a == "-F").count(), 1);
        one("StrictHostKeyChecking", "yes".to_string());
        one(
            "UserKnownHostsFile",
            fixture.known_hosts.display().to_string(),
        );
        one("GlobalKnownHostsFile", "/dev/null".to_string());
        one("HostKeyAlias", format!("node-{}", fixture.node_id));
        one("IdentitiesOnly", "yes".to_string());
        one(
            "CertificateFile",
            fixture
                .key_path
                .with_file_name(NODE_CERT_FILE_NAME)
                .display()
                .to_string(),
        );
        let identity = args.iter().position(|a| a == "-i").unwrap();
        assert_eq!(args[identity + 1], fixture.key_path.display().to_string());
        assert!(!args.iter().any(|a| a == "StrictHostKeyChecking=no"));
    }

    #[test]
    fn node_pin_comes_only_from_a_per_node_key_path() {
        let f = fixture();
        let pin = NodePin::from_key_path(&f.key_path).unwrap();
        assert_eq!(pin.host_key_alias, format!("node-{}", f.node_id));
        assert_eq!(
            pin.certificate_path,
            f.key_path.with_file_name("id_ed25519-cert.pub")
        );

        for bad in [
            "/home/verifier/.ssh/id_ed25519",
            "/data/ssh/nodes/not-a-uuid/id_ed25519",
            "/data/ssh/other/9b2c1c3a-6d6e-4b38-9e0e-2f63f0f1a001/id_ed25519",
            "/data/ssh/nodes/9b2c1c3a-6d6e-4b38-9e0e-2f63f0f1a001/verifier_persistent.pem",
        ] {
            assert!(
                NodePin::from_key_path(Path::new(bad)).is_err(),
                "{bad} accepted"
            );
        }
    }

    #[test]
    fn pinned_options_carry_every_pin() {
        let f = fixture();
        let client = pinned_client(&f);
        assert!(client.is_pinned());
        let options = client
            .connection_args(&details(&f, "198.51.100.7"), true)
            .unwrap();
        let args: Vec<String> = options
            .iter()
            .flat_map(|o| ["-o".to_string(), o.clone()])
            .chain(["-i".to_string(), f.key_path.display().to_string()])
            .chain(client.config_file_args().iter().map(|a| a.to_string()))
            .collect();
        assert_pinned(&args, &f);
        assert!(!StandardSshClient::new().is_pinned());
        assert!(StandardSshClient::new().config_file_args().is_empty());
        assert!(options.contains(&"BatchMode=yes".to_string()));
        assert!(!client
            .connection_args(&details(&f, "198.51.100.7"), false)
            .unwrap()
            .contains(&"BatchMode=yes".to_string()));
    }

    #[test]
    fn pinned_client_refuses_names_ipv6_and_foreign_keys() {
        let f = fixture();
        let client = pinned_client(&f);
        for host in ["gpu.example.com", "2001:db8::1", "localhost", "198.51.100"] {
            assert!(
                client
                    .validate_connection_details(&details(&f, host))
                    .is_err(),
                "{host} accepted"
            );
        }
        client
            .validate_connection_details(&details(&f, "198.51.100.7"))
            .unwrap();

        let shared = tempfile::tempdir().unwrap();
        let shared_key = shared.path().join("id_ed25519");
        std::fs::write(&shared_key, "key").unwrap();
        let mut foreign = details(&f, "198.51.100.7");
        foreign.private_key_path = shared_key;
        assert!(client.validate_connection_details(&foreign).is_err());
    }

    #[tokio::test]
    async fn pinned_client_never_scans_or_changes_host_keys() {
        let f = fixture();
        let client = pinned_client(&f);
        let d = details(&f, "198.51.100.7");
        assert!(client.ensure_host_key_available(&d).await.is_err());
        assert!(client.refresh_host_key(&d).await.is_err());
        assert!(client.remove_host_key(&d).await.is_err());
        assert!(!f.known_hosts.exists());
    }

    #[test]
    fn host_key_mismatch_is_recognised_from_openssh_output() {
        assert!(is_host_key_mismatch(
            "@@@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @@@\nHost key verification failed."
        ));
        assert!(is_host_key_mismatch(
            "No ED25519 host key is known for node-x and you have requested strict checking.\nHost key verification failed."
        ));
        assert!(!is_host_key_mismatch("Permission denied (publickey)."));
        assert!(!is_host_key_mismatch(
            "ssh: connect to host: Connection refused"
        ));
        let error: anyhow::Error = HostKeyMismatch("x".into()).into();
        assert!(error_is_host_key_mismatch(&error));
        assert!(error_is_host_key_mismatch(&error.context("wrapped")));
        assert!(!error_is_host_key_mismatch(&anyhow::anyhow!("other")));
    }

    /// Fake `ssh` and `scp` that record their argv and either succeed or fail
    /// with the given stderr
    #[cfg(unix)]
    fn fake_programs(
        dir: &Path,
        stderr: &str,
        exit_code: i32,
    ) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        let log = dir.join("argv.log");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$0 $*\" >> '{}'\nprintf '%s' '{}' >&2\nprintf 'connection_test'\nexit {}\n",
            log.display(),
            stderr,
            exit_code
        );
        let ssh = dir.join("fake-ssh");
        let scp = dir.join("fake-scp");
        for program in [&ssh, &scp] {
            std::fs::write(program, &script).unwrap();
            std::fs::set_permissions(program, std::fs::Permissions::from_mode(0o755)).unwrap();
            // Another test may fork while the script is still open for writing;
            // exec then fails with ETXTBSY (see `tests::wait_until_executable`).
            super::tests::wait_until_executable(program);
        }
        // The probe runs above were logged too; start each test with an empty log.
        let _ = std::fs::remove_file(&log);
        (ssh, scp, log)
    }

    #[cfg(unix)]
    fn argv_of(log: &Path, program: &str) -> Vec<String> {
        std::fs::read_to_string(log)
            .unwrap()
            .lines()
            .filter(|line| line.split(' ').next().unwrap().ends_with(program))
            .map(|line| line.to_string())
            .collect()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn every_invocation_carries_the_pinned_options() {
        let f = fixture();
        let tools = tempfile::tempdir().unwrap();
        let (ssh, scp, log) = fake_programs(tools.path(), "", 0);
        let client = pinned_client(&f).with_programs(ssh, scp);
        let d = details(&f, "198.51.100.7");
        let local = tools.path().join("payload");
        std::fs::write(&local, "x").unwrap();

        client.test_connection(&d).await.unwrap();
        client.execute_command(&d, "true", false).await.unwrap();
        client
            .upload_file(&d, &local, "/tmp/payload")
            .await
            .unwrap();
        client
            .download_file(&d, "/tmp/payload", &tools.path().join("back"))
            .await
            .unwrap();
        let mut streaming = client.execute_command_streaming(&d, "true").await.unwrap();
        streaming.wait().await.unwrap();
        client
            .execute_command_passthrough(&d, "true")
            .await
            .unwrap();

        let ssh_calls = argv_of(&log, "fake-ssh");
        let scp_calls = argv_of(&log, "fake-scp");
        assert_eq!(ssh_calls.len(), 4, "{ssh_calls:?}");
        assert_eq!(scp_calls.len(), 2, "{scp_calls:?}");
        for call in ssh_calls.iter().chain(&scp_calls) {
            let args: Vec<String> = call.split(' ').skip(1).map(str::to_string).collect();
            assert_pinned(&args, &f);
            // The IP literal, never a name
            assert!(call.contains("ubuntu@198.51.100.7"), "{call}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_host_key_mismatch_is_typed_and_not_retried() {
        let f = fixture();
        let tools = tempfile::tempdir().unwrap();
        let (ssh, scp, log) = fake_programs(
            tools.path(),
            "WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! Host key verification failed.",
            255,
        );
        let client = pinned_client(&f).with_programs(ssh, scp);
        let d = details(&f, "198.51.100.7");

        let error = client.test_connection(&d).await.unwrap_err();
        assert!(error_is_host_key_mismatch(&error), "{error:#}");

        let error = client
            .execute_command_with_retry(&d, "true", true)
            .await
            .unwrap_err();
        assert!(error_is_host_key_mismatch(&error), "{error:#}");
        // one call for test_connection, one (not three) for the retrying call
        assert_eq!(argv_of(&log, "fake-ssh").len(), 2);

        let local = tools.path().join("payload");
        std::fs::write(&local, "x").unwrap();
        let error = client
            .upload_file(&d, &local, "/tmp/payload")
            .await
            .unwrap_err();
        assert!(error_is_host_key_mismatch(&error), "{error:#}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn other_failures_are_not_host_key_mismatches() {
        let f = fixture();
        let tools = tempfile::tempdir().unwrap();
        let (ssh, scp, _log) = fake_programs(tools.path(), "Permission denied (publickey).", 255);
        let client = pinned_client(&f).with_programs(ssh, scp);
        let error = client
            .test_connection(&details(&f, "198.51.100.7"))
            .await
            .unwrap_err();
        assert!(!error_is_host_key_mismatch(&error), "{error:#}");
        assert!(error.to_string().contains("Permission denied"));
    }
}
