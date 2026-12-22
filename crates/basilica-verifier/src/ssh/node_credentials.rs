//! Per-node SSH credentials: the node user CA, per-node keys and short-lived
//! certificates, pinned host keys.
//!
//! One `NodeSshCredentials` is built in `service.rs` and injected into the
//! prover, `RentalManager`, `DatabaseHealthMonitor`, `RentalBillingMonitor` and
//! `ContainerClient`. Callers ask `credentials(node_id, purpose)` and receive
//! the paths and connection parameters of one node; whether a certificate may
//! be issued for that purpose in the node's current state is decided here, not
//! by the certificate.

use super::address_policy::AddressPolicy;
use crate::config::SshCertificateConfig;
use crate::persistence::ssh_certificates::NodeCredentialRow;
use crate::persistence::SimplePersistence;
use anyhow::Context;
use basilica_common::bourse::ProviderStatus;
use basilica_common::identity::NodeId;
use basilica_common::ssh::{
    SshConnectionConfig, SshConnectionDetails, StandardSshClient, NODE_ALIAS_PREFIX,
    NODE_CERT_FILE_NAME, NODE_KEY_FILE_NAME,
};
use chrono::Utc;
use ssh_key::certificate::{Builder as CertBuilder, CertType};
use ssh_key::{Certificate, HashAlg, PrivateKey, PublicKey};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing::{debug, error, info, warn};

/// How far before "now" a certificate becomes valid, to absorb clock skew
const CERT_BACKDATE_SECS: u64 = 60;
/// How often the background task renews certificates and rewrites `known_hosts`
const BACKGROUND_INTERVAL: Duration = Duration::from_secs(5 * 60);

/// Why a connection is wanted. `ClaimProbe` is the only purpose allowed for an
/// unclaimed node, and it is refused for claimed ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CredentialPurpose {
    ClaimProbe,
    Verification,
    RentalManagement,
    Rotation,
}

/// Everything needed to open one SSH or SCP connection to a node
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeSshTarget {
    /// The node's private key (`<data_dir>/ssh/nodes/<node_id>/id_ed25519`)
    pub key_path: PathBuf,
    /// The node's certificate (`id_ed25519-cert.pub`)
    pub cert_path: PathBuf,
    pub username: String,
    /// IPv4 literal; the verifier never connects by name
    pub ip: String,
    pub port: u16,
    /// `HostKeyAlias`, `node-<node_id>`, the key of the node's `known_hosts` lines
    pub host_key_alias: String,
}

impl NodeSshTarget {
    /// Connection details for a pinned client (see
    /// [`NodeSshCredentials::pinned_client`])
    pub fn connection_details(&self, timeout: Duration) -> SshConnectionDetails {
        SshConnectionDetails {
            host: self.ip.clone(),
            username: self.username.clone(),
            port: self.port,
            private_key_path: self.key_path.clone(),
            timeout,
        }
    }

    /// The `user@ip:port` form the container client and rentals use
    pub fn connection_string(&self) -> String {
        format!("{}@{}:{}", self.username, self.ip, self.port)
    }
}

/// Why issuance for a node has stopped
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssuanceStopReason {
    /// The provider is `pending` (approval mode)
    ProviderPending,
    /// The node is unclaimed and the purpose is not `ClaimProbe`
    NodeUnclaimed,
    /// The node is claimed and the purpose is `ClaimProbe`
    NodeClaimed,
    /// The provider is `closed` and its stop sequence finished
    ProviderClosed,
    /// The node is retired (or left the directory) and has no active rental
    NodeRetired,
    /// The provider is `suspended` and the node has no active rental
    ProviderSuspended,
    /// The purpose is not allowed for the node's state
    PurposeNotAllowed,
}

#[derive(Debug, thiserror::Error)]
pub enum CredentialsError {
    /// Issuance for this node has stopped. `DatabaseHealthMonitor` counts only
    /// this as a failed health check, classified non-slashable.
    #[error("certificate issuance stopped for node {node_id}: {reason:?}")]
    IssuanceStopped {
        node_id: NodeId,
        reason: IssuanceStopReason,
    },
    /// Anything else is a verifier fault: logged and alerted on, never a strike
    #[error("node SSH credentials unavailable: {0}")]
    Fault(#[from] anyhow::Error),
}

impl CredentialsError {
    pub fn is_issuance_stopped(&self) -> bool {
        matches!(self, Self::IssuanceStopped { .. })
    }

    fn fault(message: impl std::fmt::Display) -> Self {
        Self::Fault(anyhow::anyhow!("{message}"))
    }
}

/// Count a verifier fault for alerting (`stage` says where it happened);
/// issuance stops are expected and not counted
pub(super) fn record_fault(stage: &'static str, error: &CredentialsError) {
    if !error.is_issuance_stopped() {
        metrics::counter!("basilica_verifier_ssh_credentials_faults_total", "stage" => stage)
            .increment(1);
    }
}

/// Whether `error` (or a cause of it) is a [`CredentialsError`] that is a
/// verifier fault, as opposed to an issuance stop
pub fn is_verifier_fault(error: &anyhow::Error) -> bool {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<CredentialsError>())
        .is_some_and(|error| !error.is_issuance_stopped())
}

/// The `IssuanceStopped` reason inside `error`, if it is one
pub fn issuance_stop_reason(error: &anyhow::Error) -> Option<IssuanceStopReason> {
    error
        .chain()
        .find_map(|cause| match cause.downcast_ref::<CredentialsError>() {
            Some(CredentialsError::IssuanceStopped { reason, .. }) => Some(*reason),
            _ => None,
        })
}

pub struct NodeSshCredentials {
    config: SshCertificateConfig,
    data_dir: PathBuf,
    persistence: Arc<SimplePersistence>,
    /// The loaded node user CA and, during a rotation, the previous one. The
    /// private keys never leave this struct.
    ca_keys: LoadedCaKeys,
    address_policy: AddressPolicy,
    /// One lock per node, so a node's key and certificate are written by one
    /// task at a time
    node_locks: Mutex<HashMap<NodeId, Arc<tokio::sync::Mutex<()>>>>,
    /// The host keys last written to `known_hosts`, per node
    known_hosts_state: Mutex<HashMap<NodeId, Vec<String>>>,
    known_hosts_lock: tokio::sync::Mutex<()>,
    background_started: AtomicBool,
}

struct LoadedCaKeys {
    current: ssh_key::PrivateKey,
    previous: Option<ssh_key::PrivateKey>,
}

impl NodeSshCredentials {
    /// Build the manager. `data_dir` holds `ssh/nodes/<node_id>/` key pairs.
    ///
    /// Loads the node user CA (and the previous one during a rotation) and
    /// fails when `ssh.ssh_user_ca_key_file` is unset, or a CA file is missing,
    /// unreadable, unparsable or accessible by group or others. The service
    /// calls this at startup and propagates the error, so a verifier without a
    /// properly kept CA never starts; no CA is ever generated implicitly.
    pub fn new(
        config: SshCertificateConfig,
        data_dir: PathBuf,
        persistence: Arc<SimplePersistence>,
    ) -> Result<Self, CredentialsError> {
        let current_path = config.ssh_user_ca_key_file.as_deref().ok_or_else(|| {
            CredentialsError::Fault(anyhow::anyhow!(
                "ssh.ssh_user_ca_key_file is not set; create the CA with \
                 `basilica-verifier ssh-ca init --key-file <path>` and configure its path"
            ))
        })?;
        let current = load_ca_key(current_path)?;
        let previous = config
            .previous_ssh_user_ca_key_file
            .as_deref()
            .map(load_ca_key)
            .transpose()?;
        if let Some(previous) = &previous {
            if previous.public_key().key_data() == current.public_key().key_data() {
                return Err(CredentialsError::fault(
                    "ssh.previous_ssh_user_ca_key_file is the same key as ssh.ssh_user_ca_key_file",
                ));
            }
        }
        let address_policy = AddressPolicy::from_config(&config)?;
        Ok(Self {
            config,
            data_dir,
            persistence,
            ca_keys: LoadedCaKeys { current, previous },
            address_policy,
            node_locks: Mutex::new(HashMap::new()),
            known_hosts_state: Mutex::new(HashMap::new()),
            known_hosts_lock: tokio::sync::Mutex::new(()),
            background_started: AtomicBool::new(false),
        })
    }

    pub fn config(&self) -> &SshCertificateConfig {
        &self.config
    }

    pub fn data_dir(&self) -> &PathBuf {
        &self.data_dir
    }

    pub fn persistence(&self) -> &Arc<SimplePersistence> {
        &self.persistence
    }

    /// Directory holding a node's key pair and certificate
    pub fn node_dir(&self, node_id: NodeId) -> PathBuf {
        self.data_dir
            .join("ssh")
            .join("nodes")
            .join(node_id.to_string())
    }

    /// The `known_hosts` file every client of the verifier pins to
    pub fn known_hosts_file(&self) -> &Path {
        &self.config.known_hosts_file
    }

    /// An SSH client that pins host keys and certificates (see
    /// [`StandardSshClient::with_pinned_host_keys`]); the config's own host key
    /// fields are ignored
    pub fn pinned_client(&self, config: SshConnectionConfig) -> StandardSshClient {
        StandardSshClient::with_pinned_host_keys(config, self.config.known_hosts_file.clone())
    }

    /// Ensure a valid certificate exists for `purpose` and return the target
    pub async fn credentials(
        &self,
        node_id: NodeId,
        purpose: CredentialPurpose,
    ) -> Result<NodeSshTarget, CredentialsError> {
        self.ensure_credentials(node_id, purpose)
            .await
            .map(|(target, _)| target)
            .inspect_err(|e| record_fault("credentials", e))
    }

    /// The target, and whether a certificate was issued by this call
    async fn ensure_credentials(
        &self,
        node_id: NodeId,
        purpose: CredentialPurpose,
    ) -> Result<(NodeSshTarget, bool), CredentialsError> {
        let id_text = node_id.to_string();
        let row = self
            .persistence
            .node_credential_row(&id_text)
            .await
            .map_err(|e| CredentialsError::Fault(e.context("read the node row")))?;
        let has_live_rental = self
            .persistence
            .node_has_live_rental(&id_text)
            .await
            .map_err(|e| CredentialsError::Fault(e.context("read the node's rentals")))?;

        let stopped = |reason| CredentialsError::IssuanceStopped { node_id, reason };
        issuance_decision(row.as_ref(), purpose, has_live_rental).map_err(stopped)?;
        let row = row.ok_or_else(|| CredentialsError::fault("node row vanished"))?;

        if let Err(denied) = self.address_policy.check(&row.node_ip) {
            // A denial is not an issuance stop: an operator mistake in
            // `denied_cidrs` or `vendor_cidrs_file` must not strike (and so end)
            // customers' rentals. It is a verifier fault: logged, counted for
            // alerting, never a strike. Nothing is connected to.
            return Err(CredentialsError::Fault(anyhow::anyhow!(
                "node {node_id} fails the connect-time address check: {denied}"
            )));
        }

        let host_keys = normalized_host_keys(&row.host_key_lines);
        if host_keys.is_empty() {
            return Err(CredentialsError::fault(format!(
                "node {node_id} has no valid pinned host key"
            )));
        }
        self.ensure_known_hosts(node_id, &host_keys).await?;

        let signer = self.signing_ca(&row).await?;

        let lock = self.node_lock(node_id);
        let _guard = lock.lock().await;
        let issued = self.ensure_key_and_cert(node_id, signer).await?;

        let dir = self.node_dir(node_id);
        Ok((
            NodeSshTarget {
                key_path: dir.join(NODE_KEY_FILE_NAME),
                cert_path: dir.join(NODE_CERT_FILE_NAME),
                username: row.ssh_user,
                ip: row.node_ip,
                port: row.ssh_port,
                host_key_alias: format!("{NODE_ALIAS_PREFIX}{node_id}"),
            },
            issued,
        ))
    }

    /// Public keys of the node CAs, as `ssh-ed25519 AAAA...` lines, for `GET /ssh/ca`
    pub fn advertised_ca_public_keys(&self) -> Result<Vec<String>, CredentialsError> {
        std::iter::once(&self.ca_keys.current)
            .chain(self.ca_keys.previous.as_ref())
            .map(|key| {
                key.public_key().to_openssh().map_err(|e| {
                    CredentialsError::Fault(anyhow::anyhow!("encode CA public key: {e}"))
                })
            })
            .collect()
    }

    /// Renew certificates with under half their lifetime left, for nodes being
    /// verified or with an active rental; run every 5 minutes. Returns how many
    /// certificates were issued.
    pub async fn renew_due(&self) -> Result<usize, CredentialsError> {
        let node_ids = self
            .persistence
            .node_ids_needing_certificates()
            .await
            .map_err(|e| CredentialsError::Fault(e.context("list the nodes to renew")))?;
        let mut renewed = 0;
        let mut faults = 0;
        for id_text in node_ids {
            let Ok(node_id) = id_text.parse::<NodeId>() else {
                warn!(node_id = %id_text, "skipping a node row whose id is not a node id");
                continue;
            };
            let purpose = match self.persistence.node_has_live_rental(&id_text).await {
                Ok(true) => CredentialPurpose::RentalManagement,
                Ok(false) => CredentialPurpose::Verification,
                Err(e) => {
                    error!(node_id = %node_id, error = %e, "verifier fault listing rentals for renewal");
                    faults += 1;
                    continue;
                }
            };
            match self.ensure_credentials(node_id, purpose).await {
                Ok((_, true)) => renewed += 1,
                Ok((_, false)) => {}
                Err(CredentialsError::IssuanceStopped { reason, .. }) => {
                    debug!(node_id = %node_id, ?reason, "no certificate renewal: issuance stopped");
                }
                Err(CredentialsError::Fault(e)) => {
                    error!(node_id = %node_id, error = %e, "verifier fault renewing a node certificate");
                    metrics::counter!(
                        "basilica_verifier_ssh_credentials_faults_total",
                        "stage" => "renewal"
                    )
                    .increment(1);
                    faults += 1;
                }
            }
        }
        if faults > 0 {
            return Err(CredentialsError::fault(format!(
                "{faults} node certificate(s) could not be renewed ({renewed} renewed)"
            )));
        }
        Ok(renewed)
    }

    /// Rewrite the `known_hosts` file from the directory's host keys, atomically
    pub async fn write_known_hosts(&self) -> Result<(), CredentialsError> {
        let _guard = self.known_hosts_lock.lock().await;
        let rows = self
            .persistence
            .all_node_credential_rows()
            .await
            .map_err(|e| CredentialsError::Fault(e.context("read the node host keys")))?;

        let mut content = String::new();
        let mut written = HashMap::new();
        for row in rows {
            let Ok(node_id) = row.node_id.parse::<NodeId>() else {
                continue;
            };
            let keys = normalized_host_keys(&row.host_key_lines);
            for key in &keys {
                content.push_str(&format!("{NODE_ALIAS_PREFIX}{node_id} {key}\n"));
            }
            written.insert(node_id, keys);
        }

        let path = self.config.known_hosts_file.clone();
        write_atomic(&path, content.as_bytes(), 0o600)
            .await
            .map_err(|e| CredentialsError::Fault(e.context(format!("write {}", path.display()))))?;
        *self
            .known_hosts_state
            .lock()
            .map_err(|_| CredentialsError::fault("known_hosts state lock poisoned"))? = written;
        Ok(())
    }

    /// Start the background tasks: one keeps `known_hosts` and certificates
    /// current, a second drives CA rotation (so a long pass over unreachable
    /// nodes never delays a renewal), each every 5 minutes. Idempotent; the
    /// tasks end when the last `Arc` is dropped.
    pub fn start_background_tasks(self: &Arc<Self>) {
        if self.background_started.swap(true, Ordering::SeqCst) {
            return;
        }
        for rotation in [false, true] {
            let weak = Arc::downgrade(self);
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(BACKGROUND_INTERVAL);
                // A pass that overruns its interval (many unreachable nodes)
                // is followed by a full interval, not a burst of catch-up passes
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    ticker.tick().await;
                    let Some(credentials) = weak.upgrade() else {
                        break;
                    };
                    if rotation {
                        credentials.rotation_pass().await;
                    } else {
                        credentials.background_pass().await;
                    }
                }
            });
        }
    }

    async fn background_pass(&self) {
        if let Err(e) = self.write_known_hosts().await {
            record_fault("known_hosts", &e);
            error!(error = %e, "verifier fault writing known_hosts");
        }
        match self.renew_due().await {
            Ok(0) => {}
            Ok(renewed) => info!(renewed, "renewed node SSH certificates"),
            Err(e) => error!(error = %e, "verifier fault renewing node SSH certificates"),
        }
    }

    async fn rotation_pass(&self) {
        match self.rotation_tick().await {
            Ok(report) if report.is_idle() => {}
            Ok(report) => info!(?report, "SSH CA rotation pass"),
            Err(e) => {
                record_fault("rotation", &e);
                error!(error = %e, "verifier fault in the SSH CA rotation pass");
            }
        }
    }

    pub(super) fn current_ca(&self) -> &PrivateKey {
        &self.ca_keys.current
    }

    /// The fingerprint of the current CA, in the form `node_ca_lines` records
    pub fn current_ca_fingerprint(&self) -> String {
        ca_fingerprint(self.current_ca()).to_string()
    }

    pub(super) fn previous_ca(&self) -> Option<&PrivateKey> {
        self.ca_keys.previous.as_ref()
    }

    fn node_lock(&self, node_id: NodeId) -> Arc<tokio::sync::Mutex<()>> {
        let mut locks = self
            .node_locks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        locks.entry(node_id).or_default().clone()
    }

    /// Make sure `known_hosts` holds the node's current host keys
    async fn ensure_known_hosts(
        &self,
        node_id: NodeId,
        host_keys: &[String],
    ) -> Result<(), CredentialsError> {
        let up_to_date = {
            let state = self
                .known_hosts_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.get(&node_id).map(Vec::as_slice) == Some(host_keys)
        } && self.config.known_hosts_file.exists();
        if up_to_date {
            return Ok(());
        }
        self.write_known_hosts().await
    }

    /// The CA that signs this node's next certificate. During a rotation a node
    /// keeps its previous-CA certificates until the new CA's line is recorded
    /// on it. A node first synced during a rotation follows the same rule: the
    /// API advertises the lines of both CAs, so its line is recorded as soon as
    /// the verifier reaches it, and a node set up before the rotation (old line
    /// only) stays reachable.
    async fn signing_ca(&self, row: &NodeCredentialRow) -> Result<&PrivateKey, CredentialsError> {
        let Some(previous) = self.ca_keys.previous.as_ref() else {
            return Ok(&self.ca_keys.current);
        };
        let current_fp = ca_fingerprint(&self.ca_keys.current).to_string();
        let lines = self
            .persistence
            .node_ca_line_fingerprints(&row.node_id)
            .await
            .map_err(|e| CredentialsError::Fault(e.context("read the node's CA lines")))?;
        if lines.contains(&current_fp) {
            return Ok(&self.ca_keys.current);
        }
        // The rotation clock starts the first time a node needs the previous CA
        let previous_fp = ca_fingerprint(previous).to_string();
        self.persistence
            .start_ssh_ca_rotation(&previous_fp, Utc::now())
            .await
            .map_err(|e| CredentialsError::Fault(e.context("record the CA rotation")))?;
        Ok(previous)
    }

    /// Ensure the node's key and a fresh certificate signed by `signer` exist.
    /// Returns whether a certificate was issued. The caller holds the node lock.
    async fn ensure_key_and_cert(
        &self,
        node_id: NodeId,
        signer: &PrivateKey,
    ) -> Result<bool, CredentialsError> {
        let dir = self.node_dir(node_id);
        create_private_dir(&dir).await?;
        let key_path = dir.join(NODE_KEY_FILE_NAME);
        let cert_path = dir.join(NODE_CERT_FILE_NAME);

        let node_key = match load_node_key(&key_path).await {
            Some(key) => key,
            None => {
                let key =
                    PrivateKey::random(&mut ssh_key::rand_core::OsRng, ssh_key::Algorithm::Ed25519)
                        .map_err(|e| {
                            CredentialsError::fault(format!("generate the node key: {e}"))
                        })?;
                let pem = key
                    .to_openssh(ssh_key::LineEnding::LF)
                    .map_err(|e| CredentialsError::fault(format!("encode the node key: {e}")))?;
                write_atomic(&key_path, pem.as_bytes(), 0o600)
                    .await
                    .map_err(|e| CredentialsError::Fault(e.context("write the node key")))?;
                key
            }
        };

        let now = unix_now();
        if let Ok(text) = tokio::fs::read_to_string(&cert_path).await {
            if let Ok(existing) = Certificate::from_openssh(&text) {
                if self.certificate_is_current(
                    &existing,
                    node_id,
                    node_key.public_key(),
                    signer,
                    now,
                ) {
                    return Ok(false);
                }
            }
        }

        let serial = self
            .persistence
            .next_ssh_cert_serial()
            .await
            .map_err(|e| CredentialsError::Fault(e.context("allocate a certificate serial")))?;
        let certificate =
            self.issue_certificate(node_id, node_key.public_key(), signer, serial, now)?;
        let text = certificate
            .to_openssh()
            .map_err(|e| CredentialsError::fault(format!("encode the certificate: {e}")))?;
        write_atomic(&cert_path, text.as_bytes(), 0o600)
            .await
            .map_err(|e| CredentialsError::Fault(e.context("write the node certificate")))?;
        debug!(node_id = %node_id, serial, "issued a node SSH certificate");
        Ok(true)
    }

    /// Whether `certificate` can be reused: it is ours, for this key, signed by
    /// `signer`, carries the configured options, and has at least half its
    /// lifetime left
    fn certificate_is_current(
        &self,
        certificate: &Certificate,
        node_id: NodeId,
        node_public: &PublicKey,
        signer: &PrivateKey,
        now: u64,
    ) -> bool {
        let expected = self.expected_options();
        let principal = format!("{NODE_ALIAS_PREFIX}{node_id}");
        let ttl = self.config.ssh_cert_ttl_secs;
        certificate.cert_type() == CertType::User
            && certificate.valid_principals() == [principal]
            && certificate.public_key() == node_public.key_data()
            && certificate.signature_key() == signer.public_key().key_data()
            && certificate.verify_signature().is_ok()
            && certificate.valid_after() <= now
            && certificate.valid_before().saturating_sub(now) >= ttl / 2
            && certificate
                .critical_options()
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .eq(expected.critical.iter().map(|(k, v)| (*k, v.as_str())))
            && certificate
                .extensions()
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .eq(EXTENSIONS.iter().map(|k| (*k, "")))
    }

    fn expected_options(&self) -> ExpectedOptions {
        let mut critical = Vec::new();
        if !self.config.cert_source_addresses.is_empty() {
            critical.push((
                "source-address",
                self.config
                    .cert_source_addresses
                    .iter()
                    .map(|a| a.trim())
                    .collect::<Vec<_>>()
                    .join(","),
            ));
        }
        ExpectedOptions { critical }
    }

    /// Sign a certificate for `node_public`: valid from `now - 60 s` to
    /// `now + ssh_cert_ttl_secs`, exactly one principal `node-<node_id>`, key ID
    /// `node-<node_id>-<serial>`, extensions `permit-pty` and
    /// `permit-port-forwarding` only, and the `source-address` critical option
    /// from the configuration
    fn issue_certificate(
        &self,
        node_id: NodeId,
        node_public: &PublicKey,
        signer: &PrivateKey,
        serial: u64,
        now: u64,
    ) -> Result<Certificate, CredentialsError> {
        if !self.config.allow_any_source_address && self.config.cert_source_addresses.is_empty() {
            return Err(CredentialsError::fault(
                "ssh.cert_source_addresses is empty and allow_any_source_address is not set; \
                 refusing to issue certificates valid from any address",
            ));
        }
        let build = || -> Result<Certificate, ssh_key::Error> {
            let mut builder = CertBuilder::new_with_random_nonce(
                &mut ssh_key::rand_core::OsRng,
                node_public.key_data().clone(),
                now.saturating_sub(CERT_BACKDATE_SECS),
                now.saturating_add(self.config.ssh_cert_ttl_secs),
            )?;
            builder.serial(serial)?;
            builder.cert_type(CertType::User)?;
            builder.key_id(format!("{NODE_ALIAS_PREFIX}{node_id}-{serial}"))?;
            builder.valid_principal(format!("{NODE_ALIAS_PREFIX}{node_id}"))?;
            for (name, value) in &self.expected_options().critical {
                builder.critical_option(*name, value.as_str())?;
            }
            for name in EXTENSIONS {
                builder.extension(name, "")?;
            }
            builder.sign(signer)
        };
        build().map_err(|e| CredentialsError::fault(format!("sign the node certificate: {e}")))
    }
}

/// The only extensions a node certificate carries (in the order the
/// certificate stores them: sorted by name)
const EXTENSIONS: [&str; 2] = ["permit-port-forwarding", "permit-pty"];

struct ExpectedOptions {
    critical: Vec<(&'static str, String)>,
}

/// The fingerprint of a CA's public key
pub(super) fn ca_fingerprint(key: &PrivateKey) -> ssh_key::Fingerprint {
    key.public_key().fingerprint(HashAlg::Sha256)
}

fn unix_now() -> u64 {
    Utc::now().timestamp().max(0) as u64
}

/// May `purpose` connect to the node in this state? The decision is made here,
/// not by the certificate:
///
/// - `ClaimProbe` only for an unclaimed, non-retired node of an `active`
///   provider, and refused for a claimed node;
/// - every other purpose only for a claimed node;
/// - a `pending` provider's nodes get nothing;
/// - a `suspended` or `closed` provider's node, and a retired node (or one
///   that left the directory), get `RentalManagement` while a rental is still
///   live and nothing after it ends.
fn issuance_decision(
    row: Option<&NodeCredentialRow>,
    purpose: CredentialPurpose,
    has_live_rental: bool,
) -> Result<(), IssuanceStopReason> {
    use IssuanceStopReason::*;
    let Some(row) = row else {
        return Err(NodeRetired);
    };
    let retired =
        row.lifecycle == basilica_common::bourse::NodeLifecycle::Retired || !row.in_directory;
    let wound_down = |reason| {
        if has_live_rental {
            if purpose == CredentialPurpose::RentalManagement {
                Ok(())
            } else {
                Err(PurposeNotAllowed)
            }
        } else {
            Err(reason)
        }
    };

    if row.provider_status == ProviderStatus::Pending {
        return Err(ProviderPending);
    }

    if purpose == CredentialPurpose::ClaimProbe {
        return if row.address_claimed {
            Err(NodeClaimed)
        } else if retired {
            Err(NodeRetired)
        } else {
            match row.provider_status {
                ProviderStatus::Active => Ok(()),
                ProviderStatus::Pending => Err(ProviderPending),
                ProviderStatus::Suspended => Err(ProviderSuspended),
                ProviderStatus::Closed => Err(ProviderClosed),
            }
        };
    }

    if !row.address_claimed {
        return Err(NodeUnclaimed);
    }
    match row.provider_status {
        ProviderStatus::Closed => wound_down(ProviderClosed),
        ProviderStatus::Suspended => wound_down(ProviderSuspended),
        ProviderStatus::Active if retired => wound_down(NodeRetired),
        ProviderStatus::Active => Ok(()),
        ProviderStatus::Pending => Err(ProviderPending),
    }
}

/// Host keys as `algorithm base64` pairs: parsed, de-duplicated and sorted.
/// Lines that are not public keys are dropped (they were refused at registration).
pub(super) fn normalized_host_keys(lines: &[String]) -> Vec<String> {
    let mut keys: Vec<String> = lines
        .iter()
        .filter_map(|line| PublicKey::from_openssh(line.trim()).ok())
        .filter_map(|key| key.to_openssh().ok())
        .map(|text| {
            text.split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

async fn load_node_key(path: &Path) -> Option<PrivateKey> {
    let text = tokio::fs::read_to_string(path).await.ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = tokio::fs::metadata(path).await.ok()?.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            warn!(path = %path.display(), mode = format!("{mode:o}"), "replacing a node key readable by others");
            return None;
        }
    }
    let key = PrivateKey::from_openssh(text.as_bytes()).ok()?;
    (!key.is_encrypted() && key.algorithm() == ssh_key::Algorithm::Ed25519).then_some(key)
}

async fn create_private_dir(dir: &Path) -> Result<(), CredentialsError> {
    tokio::fs::create_dir_all(dir)
        .await
        .map_err(|e| CredentialsError::fault(format!("create {}: {e}", dir.display())))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tokio::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .await
            .map_err(|e| CredentialsError::fault(format!("chmod {}: {e}", dir.display())))?;
    }
    Ok(())
}

/// Write `bytes` to `path` through a temporary file in the same directory and
/// a rename, so readers see the old or the new content and never a partial file
pub(super) async fn write_atomic(path: &Path, bytes: &[u8], mode: u32) -> anyhow::Result<()> {
    let path = path.to_path_buf();
    let bytes = bytes.to_vec();
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        use std::io::Write;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        std::fs::create_dir_all(&parent).with_context(|| format!("create {}", parent.display()))?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .context("file name")?;
        let temp = parent.join(format!(".{name}.tmp-{:016x}", rand_suffix()));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(mode);
        }
        #[cfg(not(unix))]
        let _ = mode;
        let result = (|| -> anyhow::Result<()> {
            let mut file = options
                .open(&temp)
                .with_context(|| format!("create {}", temp.display()))?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            std::fs::rename(&temp, &path)
                .with_context(|| format!("rename onto {}", path.display()))?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        result
    })
    .await
    .context("write task")?
}

fn rand_suffix() -> u64 {
    use ssh_key::rand_core::RngCore;
    ssh_key::rand_core::OsRng.next_u64()
}

/// Load a CA private key, refusing a file that is missing, unreadable or
/// accessible by group or others.
fn load_ca_key(path: &std::path::Path) -> Result<ssh_key::PrivateKey, CredentialsError> {
    // One handle for the checks and the read, so the file cannot be swapped
    // between them
    // O_NONBLOCK: opening a FIFO would otherwise wait for a writer and hang
    // startup instead of failing with "not a regular file"
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let mut file = options
        .open(path)
        .with_context(|| format!("CA key file {} is missing or unreadable", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("CA key file {} is unreadable", path.display()))?;
    if !metadata.is_file() {
        return Err(CredentialsError::Fault(anyhow::anyhow!(
            "CA key path {} is not a regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = metadata.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Err(CredentialsError::Fault(anyhow::anyhow!(
                "CA key file {} has mode {:o}; it must not be accessible by group or others (use 0400)",
                path.display(),
                mode
            )));
        }
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no preconditions and cannot fail
        let euid = unsafe { libc::geteuid() };
        if metadata.uid() != euid {
            return Err(CredentialsError::Fault(anyhow::anyhow!(
                "CA key file {} is owned by uid {}; it must be owned by the verifier's uid {}",
                path.display(),
                metadata.uid(),
                euid
            )));
        }
    }
    let mut pem = String::new();
    std::io::Read::read_to_string(&mut file, &mut pem)
        .with_context(|| format!("read CA key file {}", path.display()))?;
    let key = ssh_key::PrivateKey::from_openssh(pem.as_bytes())
        .map_err(|e| anyhow::anyhow!("parse CA key file {}: {e}", path.display()))?;
    // A passphrase-protected key parses and advertises, but every signature
    // would then fail as a verifier fault on every node
    if key.is_encrypted() {
        return Err(CredentialsError::Fault(anyhow::anyhow!(
            "CA key file {} is passphrase-protected; the verifier needs an unencrypted key",
            path.display()
        )));
    }
    if key.algorithm() != ssh_key::Algorithm::Ed25519 {
        return Err(CredentialsError::Fault(anyhow::anyhow!(
            "CA key file {} is a {} key; the node CA must be Ed25519",
            path.display(),
            key.algorithm()
        )));
    }
    Ok(key)
}

/// Create the node user CA key at `path` (`basilica-verifier ssh-ca init`).
///
/// The only way a CA comes into being: the file is created exclusively (never
/// overwritten) with mode 0400, and the service refuses to start if it later
/// finds it missing, unreadable or group/world-accessible. Returns the CA's
/// public key line.
pub fn init_ca_key(path: &std::path::Path) -> anyhow::Result<String> {
    use ssh_key::{rand_core::OsRng, Algorithm, LineEnding, PrivateKey};
    use std::io::Write;

    let key = PrivateKey::random(&mut OsRng, Algorithm::Ed25519).context("generate the CA key")?;
    let pem = key
        .to_openssh(LineEnding::LF)
        .context("encode the CA key")?;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o400);
    }
    let mut file = options
        .open(path)
        .with_context(|| format!("create {} (it must not exist yet)", path.display()))?;
    file.write_all(pem.as_bytes())
        .with_context(|| format!("write {}", path.display()))?;
    file.sync_all().ok();

    key.public_key()
        .to_openssh()
        .context("encode the CA public key")
}

/// Credentials over an in-memory database and a fresh CA under `dir`, for
/// tests of other components. `tweak` adjusts the configuration.
#[cfg(test)]
pub(crate) async fn credentials_for_tests(
    dir: &Path,
    tweak: impl FnOnce(&mut SshCertificateConfig),
) -> Arc<NodeSshCredentials> {
    let persistence = Arc::new(SimplePersistence::for_testing().await.unwrap());
    credentials_for_tests_with(dir, persistence, tweak)
}

#[cfg(test)]
pub(crate) fn credentials_for_tests_with(
    dir: &Path,
    persistence: Arc<SimplePersistence>,
    tweak: impl FnOnce(&mut SshCertificateConfig),
) -> Arc<NodeSshCredentials> {
    let ca = dir.join("node_user_ca");
    if !ca.exists() {
        init_ca_key(&ca).unwrap();
    }
    let mut config = SshCertificateConfig {
        ssh_user_ca_key_file: Some(ca),
        cert_source_addresses: vec!["93.184.216.7".to_string()],
        known_hosts_file: dir.join("known_hosts"),
        ..SshCertificateConfig::default()
    };
    tweak(&mut config);
    Arc::new(NodeSshCredentials::new(config, dir.to_path_buf(), persistence).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_creates_a_read_only_key_and_never_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ca/node_user_ca");

        let public = init_ca_key(&path).unwrap();
        assert!(public.starts_with("ssh-ed25519 "));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o400);
        }
        let before = std::fs::read(&path).unwrap();
        assert!(init_ca_key(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[tokio::test]
    async fn node_dir_is_keyed_by_node_id() {
        let persistence = Arc::new(SimplePersistence::new(":memory:").await.unwrap());
        let dir = tempfile::tempdir().unwrap();
        let ca = dir.path().join("ca");
        init_ca_key(&ca).unwrap();
        let credentials = NodeSshCredentials::new(
            SshCertificateConfig {
                ssh_user_ca_key_file: Some(ca),
                ..SshCertificateConfig::default()
            },
            PathBuf::from("/data"),
            persistence,
        )
        .unwrap();
        let node_id = NodeId::generate();
        assert_eq!(
            credentials.node_dir(node_id),
            PathBuf::from(format!("/data/ssh/nodes/{node_id}"))
        );
    }

    async fn build(config: SshCertificateConfig) -> Result<NodeSshCredentials, CredentialsError> {
        let persistence = Arc::new(SimplePersistence::new(":memory:").await.unwrap());
        NodeSshCredentials::new(config, PathBuf::from("/data"), persistence)
    }

    #[tokio::test]
    async fn startup_refuses_an_unset_or_missing_ca_key() {
        assert!(build(SshCertificateConfig::default()).await.is_err());
        let dir = tempfile::tempdir().unwrap();
        let config = SshCertificateConfig {
            ssh_user_ca_key_file: Some(dir.path().join("absent")),
            ..SshCertificateConfig::default()
        };
        assert!(build(config).await.is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn startup_refuses_a_group_or_world_accessible_ca_key() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ca");
        init_ca_key(&path).unwrap();
        let config = SshCertificateConfig {
            ssh_user_ca_key_file: Some(path.clone()),
            ..SshCertificateConfig::default()
        };
        assert!(build(config.clone()).await.is_ok());
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o440)).unwrap();
        assert!(build(config).await.is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn startup_refuses_a_fifo_as_the_ca_key_instead_of_hanging() {
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ca");
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: c_path is a valid NUL-terminated path
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        let config = SshCertificateConfig {
            ssh_user_ca_key_file: Some(path),
            ..SshCertificateConfig::default()
        };
        let error = tokio::time::timeout(std::time::Duration::from_secs(5), build(config))
            .await
            .expect("opening a FIFO must not block")
            .err()
            .expect("a FIFO is not a CA key");
        assert!(error.to_string().contains("not a regular file"), "{error}");
    }

    fn ssh_string(out: &mut Vec<u8>, bytes: &[u8]) {
        out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        out.extend_from_slice(bytes);
    }

    fn base64_encode(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let n = chunk
                .iter()
                .enumerate()
                .fold(0u32, |acc, (i, b)| acc | (u32::from(*b) << (16 - 8 * i)));
            for i in 0..4 {
                if i <= chunk.len() {
                    out.push(TABLE[((n >> (18 - 6 * i)) & 63) as usize] as char);
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    /// Assemble an `openssh-key-v1` file around the given sections. The key
    /// material is made up in code (fixed filler bytes) so that no key, real or
    /// throwaway, is committed as a fixture.
    fn openssh_key_file(
        cipher: &str,
        kdf: &str,
        kdf_options: &[u8],
        public_blob: &[u8],
        private_section: &[u8],
    ) -> String {
        let mut raw = b"openssh-key-v1\0".to_vec();
        ssh_string(&mut raw, cipher.as_bytes());
        ssh_string(&mut raw, kdf.as_bytes());
        ssh_string(&mut raw, kdf_options);
        raw.extend_from_slice(&1u32.to_be_bytes());
        ssh_string(&mut raw, public_blob);
        ssh_string(&mut raw, private_section);
        let body = base64_encode(&raw)
            .as_bytes()
            .chunks(70)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        let label = format!("OPENSSH {} KEY", "PRIVATE");
        format!("-----BEGIN {label}-----\n{body}\n-----END {label}-----\n")
    }

    /// A passphrase-protected Ed25519 key: the envelope parses, the sealed
    /// section is filler that cannot be decrypted
    fn encrypted_ed25519_key_file() -> String {
        let mut public_blob = Vec::new();
        ssh_string(&mut public_blob, b"ssh-ed25519");
        ssh_string(&mut public_blob, &[7u8; 32]);
        let mut salt_and_rounds = Vec::new();
        ssh_string(&mut salt_and_rounds, &[3u8; 16]);
        salt_and_rounds.extend_from_slice(&16u32.to_be_bytes());
        openssh_key_file(
            "aes256-ctr",
            "bcrypt",
            &salt_and_rounds,
            &public_blob,
            &[9u8; 96],
        )
    }

    /// An unencrypted ECDSA P-256 key built from fixed filler values
    fn ecdsa_key_file() -> String {
        let mut point = vec![4u8];
        point.extend_from_slice(&[5u8; 64]);
        let mut public_blob = Vec::new();
        ssh_string(&mut public_blob, b"ecdsa-sha2-nistp256");
        ssh_string(&mut public_blob, b"nistp256");
        ssh_string(&mut public_blob, &point);

        let mut private = Vec::new();
        private.extend_from_slice(&0x0102_0304u32.to_be_bytes());
        private.extend_from_slice(&0x0102_0304u32.to_be_bytes());
        private.extend_from_slice(&public_blob);
        ssh_string(&mut private, &[1u8; 32]);
        ssh_string(&mut private, b"");
        let mut pad = 1u8;
        while private.len() % 8 != 0 {
            private.push(pad);
            pad += 1;
        }
        openssh_key_file("none", "none", b"", &public_blob, &private)
    }

    #[cfg(unix)]
    async fn build_from_key_text(text: &str) -> Result<NodeSshCredentials, CredentialsError> {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ca");
        std::fs::write(&path, text).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o400)).unwrap();
        build(SshCertificateConfig {
            ssh_user_ca_key_file: Some(path),
            ..SshCertificateConfig::default()
        })
        .await
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn startup_refuses_an_encrypted_ca_key() {
        let text = encrypted_ed25519_key_file();
        assert!(ssh_key::PrivateKey::from_openssh(&text)
            .unwrap()
            .is_encrypted());
        let error = build_from_key_text(&text).await.err().expect("refused");
        assert!(
            error.to_string().contains("passphrase-protected"),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn startup_refuses_a_non_ed25519_ca_key() {
        let text = ecdsa_key_file();
        let key = ssh_key::PrivateKey::from_openssh(&text).unwrap();
        assert!(!key.is_encrypted());
        let error = build_from_key_text(&text).await.err().expect("refused");
        assert!(error.to_string().contains("must be Ed25519"), "{error}");
    }

    #[tokio::test]
    async fn advertises_current_and_previous_ca_public_keys() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a"), dir.path().join("b"));
        let pub_a = init_ca_key(&a).unwrap();
        let pub_b = init_ca_key(&b).unwrap();
        let credentials = build(SshCertificateConfig {
            ssh_user_ca_key_file: Some(a),
            previous_ssh_user_ca_key_file: Some(b),
            ..SshCertificateConfig::default()
        })
        .await
        .unwrap();
        let keys = credentials.advertised_ca_public_keys().unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(
            keys[0].split_whitespace().nth(1),
            pub_a.split_whitespace().nth(1)
        );
        assert_eq!(
            keys[1].split_whitespace().nth(1),
            pub_b.split_whitespace().nth(1)
        );
    }

    // ----- issuance, certificates and pinned host keys -----

    use crate::persistence::test_support::TestNode;
    use basilica_common::bourse::{NodeLifecycle, ProviderStatus};
    use ssh_key::Algorithm;

    const SOURCE: &str = "93.184.216.7";

    struct Fixture {
        dir: tempfile::TempDir,
        persistence: Arc<SimplePersistence>,
        credentials: Arc<NodeSshCredentials>,
    }

    async fn fixture_with(tweak: impl FnOnce(&mut SshCertificateConfig)) -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let persistence = Arc::new(SimplePersistence::for_testing().await.unwrap());
        let credentials = credentials_for_tests_with(dir.path(), persistence.clone(), tweak);
        Fixture {
            dir,
            persistence,
            credentials,
        }
    }

    async fn fixture() -> Fixture {
        fixture_with(|_| {}).await
    }

    fn host_key() -> String {
        PrivateKey::random(&mut ssh_key::rand_core::OsRng, Algorithm::Ed25519)
            .unwrap()
            .public_key()
            .to_openssh()
            .unwrap()
    }

    /// A claimed node of an active provider at a public documentation address
    async fn add_node(f: &Fixture, ip: &str) -> NodeId {
        add_node_with(
            f,
            TestNode::new("provider-a", &NodeId::generate().to_string()).ip(ip),
        )
        .await
    }

    async fn add_node_with(f: &Fixture, node: TestNode) -> NodeId {
        let id = node.insert(&f.persistence).await.unwrap();
        set_host_keys(f, &id, &[host_key()]).await;
        id.parse().unwrap()
    }

    async fn set_host_keys(f: &Fixture, node_id: &str, keys: &[String]) {
        sqlx::query("UPDATE nodes SET host_key_lines = ? WHERE node_id = ?")
            .bind(keys.join("\n"))
            .bind(node_id)
            .execute(f.persistence.pool())
            .await
            .unwrap();
    }

    async fn add_rental(f: &Fixture, node_id: NodeId, state: &str) {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO rentals (id, node_id, bourse_provider_id, container_id, ssh_session_id, \
             ssh_credentials, state, created_at, updated_at, container_spec) \
             VALUES (?, ?, 'provider-a', 'c', 's', 'root@93.184.216.20:22', ?, ?, ?, '{}')",
        )
        .bind(format!("rental-{}", uuid::Uuid::new_v4()))
        .bind(node_id.to_string())
        .bind(state)
        .bind(&now)
        .bind(&now)
        .execute(f.persistence.pool())
        .await
        .unwrap();
    }

    fn read_cert(target: &NodeSshTarget) -> Certificate {
        Certificate::from_openssh(&std::fs::read_to_string(&target.cert_path).unwrap()).unwrap()
    }

    fn ca_fp(f: &Fixture) -> ssh_key::Fingerprint {
        ca_fingerprint(f.credentials.current_ca())
    }

    fn stopped(error: CredentialsError) -> IssuanceStopReason {
        match error {
            CredentialsError::IssuanceStopped { reason, .. } => reason,
            other => panic!("expected an issuance stop, got {other}"),
        }
    }

    #[tokio::test]
    async fn issues_a_certificate_with_exactly_the_required_shape() {
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let before = unix_now();

        let target = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();

        let dir = f.credentials.node_dir(node_id);
        assert_eq!(target.key_path, dir.join("id_ed25519"));
        assert_eq!(target.cert_path, dir.join("id_ed25519-cert.pub"));
        assert_eq!(target.host_key_alias, format!("node-{node_id}"));
        assert_eq!(target.ip, "93.184.216.20");
        assert_eq!(target.port, 22);
        assert_eq!(target.username, "root");
        assert_eq!(target.connection_string(), "root@93.184.216.20:22");

        let cert = read_cert(&target);
        assert_eq!(cert.cert_type(), CertType::User);
        assert_eq!(cert.valid_principals(), [format!("node-{node_id}")]);
        assert_eq!(cert.key_id(), format!("node-{node_id}-{}", cert.serial()));
        assert_eq!(cert.serial(), 1);
        let options: Vec<_> = cert.critical_options().iter().collect();
        assert_eq!(options.len(), 1);
        assert_eq!(
            options[0],
            (&"source-address".to_string(), &SOURCE.to_string())
        );
        let extensions: Vec<&str> = cert.extensions().keys().map(String::as_str).collect();
        assert_eq!(extensions, ["permit-port-forwarding", "permit-pty"]);
        assert!(cert.valid_after() >= before - 61 && cert.valid_after() <= unix_now() - 59);
        assert_eq!(cert.valid_before() - cert.valid_after(), 3600 + 60);
        cert.verify_signature().unwrap();
        cert.validate_at(unix_now(), [&ca_fp(&f)]).unwrap();

        // The certificate belongs to the node's own key
        let node_key =
            PrivateKey::from_openssh(std::fs::read_to_string(&target.key_path).unwrap()).unwrap();
        assert_eq!(cert.public_key(), node_key.public_key().key_data());
        assert!(!node_key.is_encrypted());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&target.key_path), 0o600);
            assert_eq!(mode(&target.cert_path), 0o600);
            assert_eq!(mode(&dir), 0o700);
        }
        // No temporary files are left behind
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(leftovers.len(), 2, "{leftovers:?}");
    }

    #[tokio::test]
    async fn certificates_are_valid_only_inside_their_window_and_for_their_ca() {
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let target = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let cert = read_cert(&target);
        let ca = ca_fp(&f);

        cert.validate_at(unix_now(), [&ca]).unwrap();
        assert!(cert.validate_at(cert.valid_before() + 1, [&ca]).is_err());
        assert!(cert.validate_at(cert.valid_after() - 1, [&ca]).is_err());
        // A certificate from another CA is not accepted
        let other_dir = tempfile::tempdir().unwrap();
        let other = credentials_for_tests(other_dir.path(), |_| {}).await;
        let other_fp = ca_fingerprint(other.current_ca());
        assert!(cert.validate_at(unix_now(), [&other_fp]).is_err());
    }

    #[tokio::test]
    async fn node_a_certificate_is_refused_by_node_b_line() {
        // Evaluates an `authorized_keys` CA line the way sshd does for a
        // certificate: the CA key must have signed it, the validity window must
        // hold, and one of its principals must be in the line's `principals=`.
        // It is an in-process stand-in for sshd; the real refusal is proven by
        // WP-G's opt-in sshd test.
        fn line_accepts(line: &str, cert: &Certificate) -> bool {
            let (options, rest) = line.split_once(" ssh-ed25519 ").expect("a CA line");
            assert!(options.starts_with("cert-authority"), "{line}");
            let key_text = rest.split_whitespace().next().unwrap();
            let ca = PublicKey::from_openssh(&format!("ssh-ed25519 {key_text}")).unwrap();
            let principals = options
                .split("principals=\"")
                .nth(1)
                .and_then(|tail| tail.split('"').next())
                .expect("principals option");
            let named = cert
                .valid_principals()
                .iter()
                .any(|p| principals.split(',').any(|allowed| allowed == p));
            named
                && cert
                    .validate(&[ca.fingerprint(ssh_key::HashAlg::Sha256)])
                    .is_ok()
        }

        let f = fixture().await;
        let a = add_node(&f, "93.184.216.20").await;
        let b = add_node(&f, "93.184.216.21").await;
        let cert_a = read_cert(
            &f.credentials
                .credentials(a, CredentialPurpose::Verification)
                .await
                .unwrap(),
        );
        let cert_b = read_cert(
            &f.credentials
                .credentials(b, CredentialPurpose::Verification)
                .await
                .unwrap(),
        );
        let ca = PublicKey::from_openssh(&f.credentials.advertised_ca_public_keys().unwrap()[0])
            .unwrap();
        let line_a = super::super::ca_rotation::setup_line(&ca, a).unwrap();
        let line_b = super::super::ca_rotation::setup_line(&ca, b).unwrap();
        assert!(line_accepts(&line_a, &cert_a));
        assert!(!line_accepts(&line_b, &cert_a), "node A's certificate on B");
        assert!(line_accepts(&line_b, &cert_b));
        assert!(!line_accepts(&line_a, &cert_b), "node B's certificate on A");
        // Another CA's line never accepts it, whatever the principal
        let other = PrivateKey::random(&mut ssh_key::rand_core::OsRng, Algorithm::Ed25519).unwrap();
        let other_line = super::super::ca_rotation::setup_line(other.public_key(), a).unwrap();
        assert!(!line_accepts(&other_line, &cert_a));
        assert_ne!(cert_a.serial(), cert_b.serial());
    }

    #[tokio::test]
    async fn source_addresses_come_from_the_configuration() {
        let f = fixture_with(|c| {
            c.cert_source_addresses = vec![SOURCE.to_string(), " 93.184.217.0/24 ".to_string()];
        })
        .await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let cert = read_cert(
            &f.credentials
                .credentials(node_id, CredentialPurpose::Verification)
                .await
                .unwrap(),
        );
        assert_eq!(
            cert.critical_options().get("source-address").unwrap(),
            "93.184.216.7,93.184.217.0/24"
        );
    }

    #[tokio::test]
    async fn no_source_address_means_no_certificates_unless_the_config_allows_it() {
        let f = fixture_with(|c| c.cert_source_addresses.clear()).await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let error = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap_err();
        assert!(!error.is_issuance_stopped());
        assert!(!f
            .credentials
            .node_dir(node_id)
            .join("id_ed25519-cert.pub")
            .exists());

        let f = fixture_with(|c| {
            c.cert_source_addresses.clear();
            c.allow_any_source_address = true;
        })
        .await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let cert = read_cert(
            &f.credentials
                .credentials(node_id, CredentialPurpose::Verification)
                .await
                .unwrap(),
        );
        assert!(cert.critical_options().is_empty());
    }

    #[tokio::test]
    async fn a_fresh_certificate_is_reused_and_a_stale_one_is_replaced() {
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let first = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let first_cert = read_cert(&first);
        let again = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        assert_eq!(read_cert(&again).serial(), first_cert.serial());

        // Under half the lifetime left: replaced, with the next serial
        let node_public =
            PrivateKey::from_openssh(std::fs::read_to_string(&first.key_path).unwrap())
                .unwrap()
                .public_key()
                .clone();
        let signer = f.credentials.current_ca();
        let now = unix_now();
        assert!(f.credentials.certificate_is_current(
            &first_cert,
            node_id,
            &node_public,
            signer,
            now
        ));
        assert!(f.credentials.certificate_is_current(
            &first_cert,
            node_id,
            &node_public,
            signer,
            now + 1700
        ));
        assert!(!f.credentials.certificate_is_current(
            &first_cert,
            node_id,
            &node_public,
            signer,
            now + 1900
        ));
        // Another node's, another key's or another CA's certificate is never reused
        assert!(!f.credentials.certificate_is_current(
            &first_cert,
            NodeId::generate(),
            &node_public,
            signer,
            now
        ));
        let other_key =
            PrivateKey::random(&mut ssh_key::rand_core::OsRng, Algorithm::Ed25519).unwrap();
        assert!(!f.credentials.certificate_is_current(
            &first_cert,
            node_id,
            other_key.public_key(),
            signer,
            now
        ));
        assert!(!f.credentials.certificate_is_current(
            &first_cert,
            node_id,
            &node_public,
            &other_key,
            now
        ));

        // Expire the stored certificate by replacing it with an old one
        let old = f
            .credentials
            .issue_certificate(node_id, &node_public, signer, 99, now - 7200)
            .unwrap();
        std::fs::write(&first.cert_path, old.to_openssh().unwrap()).unwrap();
        let renewed = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let renewed_cert = read_cert(&renewed);
        assert!(renewed_cert.serial() > first_cert.serial());
        assert!(renewed_cert.valid_before() > now + 3000);
    }

    #[tokio::test]
    async fn concurrent_requests_issue_one_certificate() {
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let results = futures::future::join_all((0..8).map(|_| {
            f.credentials
                .credentials(node_id, CredentialPurpose::Verification)
        }))
        .await;
        for result in results {
            result.unwrap();
        }
        assert_eq!(f.persistence.next_ssh_cert_serial().await.unwrap(), 2);
    }

    #[tokio::test]
    async fn serials_never_repeat_across_nodes() {
        let f = fixture().await;
        let mut serials = Vec::new();
        for i in 0..4 {
            let node_id = add_node(&f, &format!("93.184.216.{}", 30 + i)).await;
            let target = f
                .credentials
                .credentials(node_id, CredentialPurpose::Verification)
                .await
                .unwrap();
            serials.push(read_cert(&target).serial());
        }
        let mut sorted = serials.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), serials.len(), "{serials:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_node_key_readable_by_others_is_replaced() {
        use std::os::unix::fs::PermissionsExt;
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let target = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let before = std::fs::read(&target.key_path).unwrap();
        std::fs::set_permissions(&target.key_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let again = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        assert_ne!(std::fs::read(&again.key_path).unwrap(), before);
        assert_eq!(
            std::fs::metadata(&again.key_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }

    #[tokio::test]
    async fn the_ca_key_never_reaches_a_node_directory_or_target() {
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let target = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let ca_path = f.credentials.config().ssh_user_ca_key_file.clone().unwrap();
        let ca_text = std::fs::read_to_string(&ca_path).unwrap();
        assert_ne!(target.key_path, ca_path);
        for entry in std::fs::read_dir(f.credentials.node_dir(node_id)).unwrap() {
            let content = std::fs::read_to_string(entry.unwrap().path()).unwrap();
            assert!(!content.contains(ca_text.trim()));
        }
        // The key a node gets is its own: a different key from the CA
        let node_key =
            PrivateKey::from_openssh(std::fs::read_to_string(&target.key_path).unwrap()).unwrap();
        assert_ne!(
            node_key.public_key().key_data(),
            f.credentials.current_ca().public_key().key_data()
        );
    }

    #[tokio::test]
    async fn ssh_keygen_reads_the_certificate_when_it_is_installed() {
        if std::process::Command::new("ssh-keygen")
            .arg("-?")
            .output()
            .is_err()
        {
            return;
        }
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let target = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let output = std::process::Command::new("ssh-keygen")
            .arg("-L")
            .arg("-f")
            .arg(&target.cert_path)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout).to_string();
        assert!(output.status.success(), "{text}");
        assert!(
            text.contains("Type: ssh-ed25519-cert-v01@openssh.com user certificate"),
            "{text}"
        );
        assert!(text.contains(&format!("node-{node_id}")), "{text}");
        assert!(text.contains(&format!("source-address {SOURCE}")), "{text}");
        assert!(
            text.contains("permit-pty") && text.contains("permit-port-forwarding"),
            "{text}"
        );
        assert!(
            !text.contains("permit-X11-forwarding") && !text.contains("permit-agent-forwarding")
        );
    }

    // ----- who may get credentials, and for what -----

    fn row(
        provider: ProviderStatus,
        lifecycle: NodeLifecycle,
        claimed: bool,
        in_directory: bool,
    ) -> NodeCredentialRow {
        NodeCredentialRow {
            node_id: NodeId::generate().to_string(),
            provider_status: provider,
            lifecycle,
            address_claimed: claimed,
            in_directory,
            node_ip: "93.184.216.20".into(),
            ssh_port: 22,
            ssh_user: "root".into(),
            host_key_lines: vec![],
        }
    }

    #[test]
    fn issuance_follows_the_node_and_provider_state() {
        use CredentialPurpose::*;
        use IssuanceStopReason as Stop;
        use NodeLifecycle::{Active, Draining, Retired};
        use ProviderStatus as P;

        let decide =
            |r: &NodeCredentialRow, purpose, rental| issuance_decision(Some(r), purpose, rental);

        // Normal work: claimed node of an active provider
        let normal = row(P::Active, Active, true, true);
        for purpose in [Verification, RentalManagement, Rotation] {
            assert_eq!(decide(&normal, purpose, false), Ok(()));
        }
        assert_eq!(decide(&normal, ClaimProbe, false), Err(Stop::NodeClaimed));
        let draining = row(P::Active, Draining, true, true);
        assert_eq!(decide(&draining, Verification, false), Ok(()));

        // Claim probe: unclaimed nodes of active providers, and nothing else
        let unclaimed = row(P::Active, Active, false, true);
        assert_eq!(decide(&unclaimed, ClaimProbe, false), Ok(()));
        for purpose in [Verification, RentalManagement, Rotation] {
            assert_eq!(decide(&unclaimed, purpose, false), Err(Stop::NodeUnclaimed));
        }
        assert_eq!(
            decide(&row(P::Active, Retired, false, true), ClaimProbe, false),
            Err(Stop::NodeRetired)
        );
        assert_eq!(
            decide(&row(P::Active, Active, false, false), ClaimProbe, false),
            Err(Stop::NodeRetired)
        );

        // Approval mode: a pending provider's nodes are never contacted
        for claimed in [false, true] {
            let pending = row(P::Pending, Active, claimed, true);
            for purpose in [ClaimProbe, Verification, RentalManagement, Rotation] {
                assert_eq!(decide(&pending, purpose, true), Err(Stop::ProviderPending));
            }
        }

        // Suspended: rentals keep being managed until they end, then nothing
        let suspended = row(P::Suspended, Active, true, true);
        assert_eq!(decide(&suspended, RentalManagement, true), Ok(()));
        assert_eq!(
            decide(&suspended, Verification, true),
            Err(Stop::PurposeNotAllowed)
        );
        assert_eq!(
            decide(&suspended, Rotation, true),
            Err(Stop::PurposeNotAllowed)
        );
        assert_eq!(
            decide(&suspended, RentalManagement, false),
            Err(Stop::ProviderSuspended)
        );
        assert_eq!(
            decide(&suspended, Verification, false),
            Err(Stop::ProviderSuspended)
        );
        assert_eq!(
            decide(&row(P::Suspended, Active, false, true), ClaimProbe, false),
            Err(Stop::ProviderSuspended)
        );

        // Closed: the stop sequence can still reach live rentals, then nothing
        let closed = row(P::Closed, Active, true, true);
        assert_eq!(decide(&closed, RentalManagement, true), Ok(()));
        assert_eq!(
            decide(&closed, Verification, true),
            Err(Stop::PurposeNotAllowed)
        );
        assert_eq!(
            decide(&closed, RentalManagement, false),
            Err(Stop::ProviderClosed)
        );
        assert_eq!(
            decide(&row(P::Closed, Active, false, true), ClaimProbe, false),
            Err(Stop::ProviderClosed)
        );

        // Retired, or left the directory: only a live rental keeps management
        for retired in [
            row(P::Active, Retired, true, true),
            row(P::Active, Active, true, false),
        ] {
            assert_eq!(decide(&retired, RentalManagement, true), Ok(()));
            assert_eq!(
                decide(&retired, Verification, true),
                Err(Stop::PurposeNotAllowed)
            );
            assert_eq!(
                decide(&retired, RentalManagement, false),
                Err(Stop::NodeRetired)
            );
            assert_eq!(
                decide(&retired, Verification, false),
                Err(Stop::NodeRetired)
            );
        }

        // No row at all
        assert_eq!(
            issuance_decision(None, RentalManagement, true),
            Err(Stop::NodeRetired)
        );
    }

    #[tokio::test]
    async fn stopped_issuance_writes_no_key_and_no_certificate() {
        let f = fixture().await;
        let provider = "provider-a";
        let unclaimed = add_node_with(
            &f,
            TestNode::new(provider, &NodeId::generate().to_string())
                .ip("93.184.216.21")
                .unclaimed(),
        )
        .await;
        let pending = add_node_with(
            &f,
            TestNode::new(provider, &NodeId::generate().to_string())
                .ip("93.184.216.22")
                .provider_status("pending"),
        )
        .await;
        let retired = add_node_with(
            &f,
            TestNode::new(provider, &NodeId::generate().to_string())
                .ip("93.184.216.23")
                .lifecycle("retired"),
        )
        .await;

        let check = |node_id, purpose| {
            let credentials = f.credentials.clone();
            async move { stopped(credentials.credentials(node_id, purpose).await.unwrap_err()) }
        };
        assert_eq!(
            check(unclaimed, CredentialPurpose::Verification).await,
            IssuanceStopReason::NodeUnclaimed
        );
        assert_eq!(
            check(pending, CredentialPurpose::Verification).await,
            IssuanceStopReason::ProviderPending
        );
        assert_eq!(
            check(retired, CredentialPurpose::RentalManagement).await,
            IssuanceStopReason::NodeRetired
        );
        for node_id in [unclaimed, pending, retired] {
            assert!(!f.credentials.node_dir(node_id).exists());
        }

        // The claim probe is the one purpose an unclaimed node gets
        f.credentials
            .credentials(unclaimed, CredentialPurpose::ClaimProbe)
            .await
            .unwrap();
        // ... and it is refused for a claimed node
        let claimed = add_node(&f, "93.184.216.24").await;
        assert_eq!(
            check(claimed, CredentialPurpose::ClaimProbe).await,
            IssuanceStopReason::NodeClaimed
        );
        assert_eq!(
            check(NodeId::generate(), CredentialPurpose::Verification).await,
            IssuanceStopReason::NodeRetired
        );
    }

    #[tokio::test]
    async fn suspension_keeps_rental_management_until_the_last_rental_ends() {
        let f = fixture().await;
        let node_id = add_node_with(
            &f,
            TestNode::new("provider-a", &NodeId::generate().to_string())
                .ip("93.184.216.20")
                .provider_status("suspended"),
        )
        .await;
        add_rental(&f, node_id, "active").await;
        f.credentials
            .credentials(node_id, CredentialPurpose::RentalManagement)
            .await
            .unwrap();
        assert_eq!(
            stopped(
                f.credentials
                    .credentials(node_id, CredentialPurpose::Verification)
                    .await
                    .unwrap_err()
            ),
            IssuanceStopReason::PurposeNotAllowed
        );

        sqlx::query("UPDATE rentals SET state = 'stopped' WHERE node_id = ?")
            .bind(node_id.to_string())
            .execute(f.persistence.pool())
            .await
            .unwrap();
        assert_eq!(
            stopped(
                f.credentials
                    .credentials(node_id, CredentialPurpose::RentalManagement)
                    .await
                    .unwrap_err()
            ),
            IssuanceStopReason::ProviderSuspended
        );
    }

    #[tokio::test]
    async fn the_address_is_rechecked_before_every_connection() {
        let f = fixture_with(|c| c.denied_cidrs = vec!["93.184.217.0/24".to_string()]).await;
        for ip in [
            "10.1.2.3",
            "127.0.0.1",
            "169.254.169.254",
            "93.184.217.9",
            "198.18.0.1",
            "198.51.100.7",
            "203.0.113.9",
            "192.0.2.5",
        ] {
            let node_id = add_node(&f, ip).await;
            let error = f
                .credentials
                .credentials(node_id, CredentialPurpose::Verification)
                .await
                .unwrap_err();
            // A denial is a verifier fault (alerted, never a strike), and
            // nothing is written for the node
            assert!(!error.is_issuance_stopped(), "{ip}: {error}");
            assert!(error.to_string().contains("address check"), "{ip}: {error}");
            assert!(!f.credentials.node_dir(node_id).exists(), "{ip}");
        }
        // A node that was fine at registration and is denied later is cut off
        let node_id = add_node(&f, "93.184.216.20").await;
        f.credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        sqlx::query("UPDATE nodes SET node_ip = '93.184.217.50' WHERE node_id = ?")
            .bind(node_id.to_string())
            .execute(f.persistence.pool())
            .await
            .unwrap();
        let error = f
            .credentials
            .credentials(node_id, CredentialPurpose::RentalManagement)
            .await
            .unwrap_err();
        assert!(!error.is_issuance_stopped(), "{error}");
    }

    #[tokio::test]
    async fn a_node_without_a_usable_host_key_is_a_fault_not_a_stop() {
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        set_host_keys(
            &f,
            &node_id.to_string(),
            &["not a key".to_string(), "ssh-ed25519 AAAA".to_string()],
        )
        .await;
        let error = f
            .credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap_err();
        assert!(!error.is_issuance_stopped());
        assert!(is_verifier_fault(&anyhow::Error::new(error)));
    }

    // ----- known_hosts -----

    fn known_hosts(f: &Fixture) -> Vec<String> {
        std::fs::read_to_string(f.credentials.known_hosts_file())
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect()
    }

    #[tokio::test]
    async fn known_hosts_pins_every_key_under_the_node_alias() {
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        let (k1, k2) = (host_key(), host_key());
        set_host_keys(
            &f,
            &node_id.to_string(),
            &[
                format!("{k2} laptop"),
                k1.clone(),
                k1.clone(),
                "garbage".to_string(),
            ],
        )
        .await;
        let other = add_node(&f, "93.184.216.21").await;
        let other_key = host_key();
        set_host_keys(&f, &other.to_string(), std::slice::from_ref(&other_key)).await;

        f.credentials.write_known_hosts().await.unwrap();

        let strip = |key: &str| key.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
        let mut expected = vec![
            format!("node-{node_id} {}", strip(&k1)),
            format!("node-{node_id} {}", strip(&k2)),
            format!("node-{other} {}", strip(&other_key)),
        ];
        expected.sort();
        let mut lines = known_hosts(&f);
        lines.sort();
        assert_eq!(lines, expected);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(f.credentials.known_hosts_file())
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }
        // Atomic: no temporary file stays next to it
        let siblings = std::fs::read_dir(f.credentials.known_hosts_file().parent().unwrap())
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .contains(".tmp-")
            })
            .count();
        assert_eq!(siblings, 0);
    }

    #[tokio::test]
    async fn known_hosts_follows_a_changed_host_key_at_the_next_connection() {
        let f = fixture().await;
        let node_id = add_node(&f, "93.184.216.20").await;
        f.credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let old = known_hosts(&f);
        assert_eq!(old.len(), 1);

        let replacement = host_key();
        set_host_keys(&f, &node_id.to_string(), std::slice::from_ref(&replacement)).await;
        f.credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let new = known_hosts(&f);
        assert_eq!(new.len(), 1);
        assert_ne!(new, old);
        assert!(new[0].starts_with(&format!("node-{node_id} ssh-ed25519 ")));
        assert!(replacement.contains(new[0].split_whitespace().nth(2).unwrap()));
    }

    // ----- renewal -----

    #[tokio::test]
    async fn renew_due_keeps_verified_and_rented_nodes_fresh() {
        let f = fixture().await;
        let verified = add_node(&f, "93.184.216.20").await;
        let unclaimed = add_node_with(
            &f,
            TestNode::new("provider-a", &NodeId::generate().to_string())
                .ip("93.184.216.21")
                .unclaimed(),
        )
        .await;
        let suspended_rented = add_node_with(
            &f,
            TestNode::new("provider-a", &NodeId::generate().to_string())
                .ip("93.184.216.22")
                .provider_status("suspended"),
        )
        .await;
        add_rental(&f, suspended_rented, "active").await;

        assert_eq!(f.credentials.renew_due().await.unwrap(), 2);
        assert!(f
            .credentials
            .node_dir(verified)
            .join("id_ed25519-cert.pub")
            .exists());
        assert!(f
            .credentials
            .node_dir(suspended_rented)
            .join("id_ed25519-cert.pub")
            .exists());
        assert!(!f.credentials.node_dir(unclaimed).exists());

        // Nothing is due the second time
        assert_eq!(f.credentials.renew_due().await.unwrap(), 0);

        // Expire one: it alone is renewed
        let cert_path = f.credentials.node_dir(verified).join("id_ed25519-cert.pub");
        let key = PrivateKey::from_openssh(
            std::fs::read_to_string(f.credentials.node_dir(verified).join("id_ed25519")).unwrap(),
        )
        .unwrap();
        let old = f
            .credentials
            .issue_certificate(
                verified,
                key.public_key(),
                f.credentials.current_ca(),
                1000,
                unix_now() - 5000,
            )
            .unwrap();
        std::fs::write(&cert_path, old.to_openssh().unwrap()).unwrap();
        assert_eq!(f.credentials.renew_due().await.unwrap(), 1);
        assert!(read_cert_at(&cert_path).valid_before() > unix_now() + 3000);
    }

    fn read_cert_at(path: &Path) -> Certificate {
        Certificate::from_openssh(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[tokio::test]
    async fn a_renewal_fault_is_reported_and_does_not_stop_the_other_nodes() {
        let f = fixture().await;
        let broken = add_node(&f, "93.184.216.20").await;
        set_host_keys(&f, &broken.to_string(), &[]).await;
        let healthy = add_node(&f, "93.184.216.21").await;
        let error = f.credentials.renew_due().await.unwrap_err();
        assert!(!error.is_issuance_stopped());
        assert!(f
            .credentials
            .node_dir(healthy)
            .join("id_ed25519-cert.pub")
            .exists());
    }

    #[tokio::test]
    async fn background_tasks_start_once() {
        let f = fixture().await;
        f.credentials.start_background_tasks();
        f.credentials.start_background_tasks();
        // The first pass runs at once and writes known_hosts
        for _ in 0..50 {
            if f.credentials.known_hosts_file().exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(f.credentials.known_hosts_file().exists());
        drop(f.dir);
    }

    #[test]
    fn verifier_faults_and_stops_are_told_apart_through_anyhow() {
        let node_id = NodeId::generate();
        let stop: anyhow::Error = CredentialsError::IssuanceStopped {
            node_id,
            reason: IssuanceStopReason::NodeRetired,
        }
        .into();
        assert!(!is_verifier_fault(&stop));
        assert_eq!(
            issuance_stop_reason(&stop),
            Some(IssuanceStopReason::NodeRetired)
        );
        let fault = anyhow::Error::new(CredentialsError::fault("disk full")).context("wrapped");
        assert!(is_verifier_fault(&fault));
        assert_eq!(issuance_stop_reason(&fault), None);
        assert!(!is_verifier_fault(&anyhow::anyhow!("something else")));
    }

    #[test]
    fn only_issuance_stopped_is_a_health_failure() {
        let stopped = CredentialsError::IssuanceStopped {
            node_id: NodeId::generate(),
            reason: IssuanceStopReason::NodeRetired,
        };
        assert!(stopped.is_issuance_stopped());
        assert!(!CredentialsError::Fault(anyhow::anyhow!("disk full")).is_issuance_stopped());
    }
}
