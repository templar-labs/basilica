//! SSH CA rotation without a provider agent.
//!
//! While `previous_ssh_user_ca_key_file` is set, the verifier connects to each
//! claimed node with a previous-CA certificate (`purpose = rotation`) and
//! appends the new CA's `cert-authority` line to `~/.ssh/authorized_keys` with
//! a fixed command that adds a line tagged `basilica-node-ca-<fpr>` only if it
//! is absent, then records the line in `node_ca_lines`. Certificates for a node
//! switch to the new CA once its line is recorded. After the operator drops the
//! previous CA, the verifier removes the old tagged line on its next connection.
//! Only lines tagged `basilica-node-ca-` are ever touched.

use super::node_credentials::{
    ca_fingerprint, CredentialPurpose, CredentialsError, NodeSshCredentials, NodeSshTarget,
};
use async_trait::async_trait;
use basilica_common::bourse::ProviderStatus;
use basilica_common::identity::NodeId;
use basilica_common::ssh::{SshConnectionConfig, SshConnectionManager, StandardSshClient};
use chrono::Utc;
use ssh_key::{Fingerprint, PublicKey};
use std::str::FromStr;
use std::time::Duration;
use tracing::{debug, error, info, warn};

/// Prefix of the last field of every CA line the verifier manages
pub const CA_TAG_PREFIX: &str = "basilica-node-ca-";

/// The tag of a CA's lines: `basilica-node-ca-` and the first 8 hex digits of
/// the SHA-256 of the CA's public key
pub fn ca_tag(fingerprint: &Fingerprint) -> String {
    let digest = fingerprint.as_bytes();
    format!("{CA_TAG_PREFIX}{}", hex::encode(&digest[..4]))
}

/// The `authorized_keys` line for one node and one CA: it accepts only
/// certificates for the node's own principal, and allows a pty and forwarding
/// to the node's own loopback (the Veritas tunnel)
pub fn setup_line(ca_public_key: &PublicKey, node_id: NodeId) -> anyhow::Result<String> {
    let openssh = ca_public_key.to_openssh()?;
    let key = openssh
        .split_whitespace()
        .take(2)
        .collect::<Vec<_>>()
        .join(" ");
    Ok(format!(
        "cert-authority,principals=\"node-{node_id}\",restrict,pty,port-forwarding,\
         permitopen=\"localhost:*\",permitopen=\"127.0.0.1:*\" {key} {}",
        ca_tag(&ca_public_key.fingerprint(ssh_key::HashAlg::Sha256))
    ))
}

fn check_tag(tag: &str) -> anyhow::Result<()> {
    let suffix = tag.strip_prefix(CA_TAG_PREFIX).unwrap_or_default();
    anyhow::ensure!(
        !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_hexdigit()),
        "{tag:?} is not a CA tag"
    );
    Ok(())
}

/// The remote command that appends `line` to `~/.ssh/authorized_keys` unless a
/// line with the tag is already there. `line` must end with the tag.
pub fn append_ca_line_command(tag: &str, line: &str) -> anyhow::Result<String> {
    check_tag(tag)?;
    anyhow::ensure!(
        line.ends_with(&format!(" {tag}")) && !line.contains(['\n', '\r', '\0']),
        "the CA line must be one line ending with its tag"
    );
    let line = shlex::try_quote(line)?;
    let script = format!(
        "set -eu; umask 077; d=\"$HOME/.ssh\"; f=\"$d/authorized_keys\"; \
         mkdir -p \"$d\"; touch \"$f\"; \
         if ! grep -q -e ' {tag}$' \"$f\"; then \
         if [ -s \"$f\" ] && [ -n \"$(tail -c 1 \"$f\")\" ]; then printf '\\n' >> \"$f\"; fi; \
         printf '%s\\n' {line} >> \"$f\"; fi"
    );
    sh_command(&script)
}

/// The remote command that removes the lines tagged `tag` (and only those)
/// from `~/.ssh/authorized_keys`
pub fn remove_ca_line_command(tag: &str) -> anyhow::Result<String> {
    check_tag(tag)?;
    let script = format!(
        "set -eu; f=\"$HOME/.ssh/authorized_keys\"; [ -f \"$f\" ] || exit 0; \
         t=\"$(mktemp \"$HOME/.ssh/.basilica-ca.XXXXXX\")\"; rc=0; \
         grep -v -e ' {tag}$' \"$f\" > \"$t\" || rc=$?; \
         if [ \"$rc\" -gt 1 ]; then rm -f \"$t\"; exit \"$rc\"; fi; \
         cat \"$t\" > \"$f\"; rm -f \"$t\""
    );
    sh_command(&script)
}

fn sh_command(script: &str) -> anyhow::Result<String> {
    Ok(format!("sh -c {}", shlex::try_quote(script)?))
}

/// Runs a fixed command on a node
#[async_trait]
pub trait RemoteShell: Send + Sync {
    async fn run(&self, target: &NodeSshTarget, command: &str) -> anyhow::Result<()>;
}

/// [`RemoteShell`] over the pinned SSH client
pub struct SshRemoteShell {
    client: StandardSshClient,
}

impl SshRemoteShell {
    pub fn new(credentials: &NodeSshCredentials) -> Self {
        Self {
            client: credentials.pinned_client(SshConnectionConfig {
                connection_timeout: Duration::from_secs(10),
                execution_timeout: Some(Duration::from_secs(30)),
                retry_attempts: 1,
                ..SshConnectionConfig::default()
            }),
        }
    }
}

#[async_trait]
impl RemoteShell for SshRemoteShell {
    async fn run(&self, target: &NodeSshTarget, command: &str) -> anyhow::Result<()> {
        self.client
            .execute_command(
                &target.connection_details(Duration::from_secs(10)),
                command,
                true,
            )
            .await
            .map(|_| ())
    }
}

/// What one rotation pass did
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RotationReport {
    /// Nodes that now have the new CA's line
    pub appended: usize,
    /// Nodes whose old CA line was removed
    pub removed: usize,
    /// Nodes that could not be reached or updated (retried next pass)
    pub failed: usize,
    /// Rotations that completed
    pub finished: usize,
}

impl RotationReport {
    pub fn is_idle(&self) -> bool {
        *self == Self::default()
    }
}

impl NodeSshCredentials {
    /// One rotation pass over the real SSH client
    pub async fn rotation_tick(&self) -> Result<RotationReport, CredentialsError> {
        if self.previous_ca().is_none()
            && self
                .persistence()
                .ssh_ca_rotations()
                .await
                .map_err(|e| CredentialsError::Fault(e.context("read the CA rotations")))?
                .is_empty()
            && self
                .persistence()
                .recorded_ca_line_fingerprints()
                .await
                .map_err(|e| CredentialsError::Fault(e.context("read the CA lines")))?
                .iter()
                .all(|fingerprint| *fingerprint == ca_fingerprint(self.current_ca()).to_string())
        {
            return Ok(RotationReport::default());
        }
        self.rotation_tick_with(&SshRemoteShell::new(self)).await
    }

    /// One rotation pass through `shell`
    pub async fn rotation_tick_with(
        &self,
        shell: &dyn RemoteShell,
    ) -> Result<RotationReport, CredentialsError> {
        let fault = |context: &'static str| {
            move |e: anyhow::Error| CredentialsError::Fault(e.context(context))
        };
        let persistence = self.persistence();
        let current_fp = ca_fingerprint(self.current_ca());
        let current_text = current_fp.to_string();
        let mut report = RotationReport::default();

        if let Some(previous) = self.previous_ca() {
            let previous_text = ca_fingerprint(previous).to_string();
            let now = Utc::now();
            persistence
                .start_ssh_ca_rotation(&previous_text, now)
                .await
                .map_err(fault("record the CA rotation"))?;
            let line_of = |node_id: NodeId| setup_line(self.current_ca().public_key(), node_id);
            let tag = ca_tag(&current_fp);

            for id_text in persistence
                .claimed_node_ids()
                .await
                .map_err(fault("list claimed nodes"))?
            {
                let Ok(node_id) = id_text.parse::<NodeId>() else {
                    continue;
                };
                let lines = persistence
                    .node_ca_line_fingerprints(&id_text)
                    .await
                    .map_err(fault("read the node's CA lines"))?;
                // Every claimed node was set up with the previous CA's line (the
                // API advertises it), so remember to remove it later, even for a
                // node skipped during the rotation. Removal is a no-op where the
                // line is absent.
                if !lines.contains(&previous_text) {
                    persistence
                        .record_node_ca_line(&id_text, &previous_text, now)
                        .await
                        .map_err(fault("record the CA line"))?;
                }
                if lines.contains(&current_text) {
                    continue;
                }
                let target = match self.credentials(node_id, CredentialPurpose::Rotation).await {
                    Ok(target) => target,
                    Err(CredentialsError::IssuanceStopped { reason, .. }) => {
                        debug!(node_id = %node_id, ?reason, "CA rotation skips a node: issuance stopped");
                        continue;
                    }
                    Err(CredentialsError::Fault(e)) => {
                        error!(node_id = %node_id, error = %e, "verifier fault preparing a CA rotation");
                        report.failed += 1;
                        continue;
                    }
                };
                let command = line_of(node_id)
                    .and_then(|line| append_ca_line_command(&tag, &line))
                    .map_err(fault("build the CA line command"))?;
                match shell.run(&target, &command).await {
                    Ok(()) => {
                        persistence
                            .record_node_ca_line(&id_text, &current_text, Utc::now())
                            .await
                            .map_err(fault("record the CA line"))?;
                        report.appended += 1;
                    }
                    Err(e) => {
                        warn!(node_id = %node_id, error = %e, "could not add the new CA line to a node");
                        report.failed += 1;
                    }
                }
            }
            return Ok(report);
        }

        // No previous CA is configured. Remove the lines of every other CA the
        // verifier recorded: the one the operator dropped after a rotation, and
        // the abandoned one after a rollback.
        let rotations = persistence
            .ssh_ca_rotations()
            .await
            .map_err(fault("read the CA rotations"))?;
        for (fingerprint, _started) in &rotations {
            if *fingerprint == current_text {
                // The operator rolled back to this CA
                persistence
                    .finish_ssh_ca_rotation(fingerprint)
                    .await
                    .map_err(fault("finish the CA rotation"))?;
            }
        }
        let mut stale: Vec<String> = persistence
            .recorded_ca_line_fingerprints()
            .await
            .map_err(fault("list the recorded CA lines"))?
            .into_iter()
            .filter(|fingerprint| *fingerprint != current_text)
            .collect();
        for (fingerprint, _started) in &rotations {
            if *fingerprint != current_text && !stale.contains(fingerprint) {
                stale.push(fingerprint.clone());
            }
        }

        for fingerprint in stale {
            let tag = match Fingerprint::from_str(&fingerprint) {
                Ok(parsed) => ca_tag(&parsed),
                Err(e) => {
                    error!(fingerprint, error = %e, "unreadable CA fingerprint in the CA line table");
                    continue;
                }
            };
            let command =
                remove_ca_line_command(&tag).map_err(fault("build the removal command"))?;
            for id_text in persistence
                .nodes_with_ca_line(&fingerprint)
                .await
                .map_err(fault("list nodes with the old CA line"))?
            {
                let Ok(node_id) = id_text.parse::<NodeId>() else {
                    continue;
                };
                match self.credentials(node_id, CredentialPurpose::Rotation).await {
                    Ok(target) => match shell.run(&target, &command).await {
                        Ok(()) => {
                            // We got in with a current-CA certificate, so the
                            // current line is there too
                            persistence
                                .record_node_ca_line(&id_text, &current_text, Utc::now())
                                .await
                                .map_err(fault("record the CA line"))?;
                            persistence
                                .remove_node_ca_line(&id_text, &fingerprint)
                                .await
                                .map_err(fault("forget the CA line"))?;
                            report.removed += 1;
                        }
                        Err(e) => {
                            warn!(node_id = %node_id, error = %e, "could not remove the old CA line from a node");
                            report.failed += 1;
                        }
                    },
                    Err(CredentialsError::IssuanceStopped { reason, .. }) => {
                        // Keep the record by the node's own state, not by the
                        // stop reason: a suspended provider's node with a live
                        // rental stops with `PurposeNotAllowed`, yet the
                        // provider may return and the line must still go
                        let row = persistence
                            .node_credential_row(&id_text)
                            .await
                            .map_err(fault("read the node row"))?;
                        let may_return = row.is_some_and(|row| {
                            matches!(
                                row.provider_status,
                                ProviderStatus::Suspended | ProviderStatus::Pending
                            )
                        });
                        if may_return {
                            debug!(node_id = %node_id, ?reason, "old CA line stays until the node is reachable again");
                        } else {
                            // Closed provider, retired or unknown node: no
                            // longer ours to connect to
                            persistence
                                .remove_node_ca_line(&id_text, &fingerprint)
                                .await
                                .map_err(fault("forget the CA line"))?;
                        }
                    }
                    Err(CredentialsError::Fault(e)) => {
                        error!(node_id = %node_id, error = %e, "verifier fault preparing a CA line removal");
                        report.failed += 1;
                    }
                }
            }
            if persistence
                .nodes_with_ca_line(&fingerprint)
                .await
                .map_err(fault("list nodes with the old CA line"))?
                .is_empty()
            {
                persistence
                    .finish_ssh_ca_rotation(&fingerprint)
                    .await
                    .map_err(fault("finish the CA rotation"))?;
                info!(fingerprint, "SSH CA rotation finished");
                report.finished += 1;
            }
        }
        Ok(report)
    }

    /// When the earliest rotation that has outlived `rotation_deadline_hours`
    /// began; `None` when no rotation is overdue. A rotation stays on record
    /// after the operator drops the previous CA, until the old line is gone
    /// from every node that has it, so the overdue state survives the drop.
    async fn overdue_since(&self) -> Result<Option<chrono::DateTime<Utc>>, CredentialsError> {
        let current_text = ca_fingerprint(self.current_ca()).to_string();
        let deadline = chrono::Duration::hours(self.config().rotation_deadline_hours as i64);
        let now = Utc::now();
        Ok(self
            .persistence()
            .ssh_ca_rotations()
            .await
            .map_err(|e| CredentialsError::Fault(e.context("read the CA rotations")))?
            .into_iter()
            // A rotation back to this CA (rollback) is not a rotation to it
            .filter(|(fingerprint, started)| {
                *fingerprint != current_text && now >= *started + deadline
            })
            .map(|(_, started)| started)
            .min())
    }

    /// Claimed nodes still lacking the new CA's line after
    /// `rotation_deadline_hours`; they get reason `rotation_pending`, whether
    /// or not the previous CA is still loaded and whether or not SSH works
    pub async fn rotation_overdue_nodes(&self) -> Result<Vec<NodeId>, CredentialsError> {
        if self.overdue_since().await?.is_none() {
            return Ok(Vec::new());
        }
        let fault = |context: &'static str| {
            move |e: anyhow::Error| CredentialsError::Fault(e.context(context))
        };
        let persistence = self.persistence();
        let current_text = ca_fingerprint(self.current_ca()).to_string();
        let mut overdue = Vec::new();
        for id_text in persistence
            .claimed_node_ids()
            .await
            .map_err(fault("list claimed nodes"))?
        {
            let Ok(node_id) = id_text.parse::<NodeId>() else {
                continue;
            };
            let lines = persistence
                .node_ca_line_fingerprints(&id_text)
                .await
                .map_err(fault("read the node's CA lines"))?;
            if !lines.contains(&current_text) {
                overdue.push(node_id);
            }
        }
        Ok(overdue)
    }

    /// Whether `node_id` gets reason `rotation_pending` now. `connected` says
    /// the verifier just reached the node with its current certificate: when
    /// that certificate was signed by the current CA, the node trusts the
    /// current CA, so its line is recorded (this is how a node whose operator
    /// installed the new line by hand leaves the overdue set).
    pub async fn rotation_pending(
        &self,
        node_id: NodeId,
        connected: bool,
    ) -> Result<bool, CredentialsError> {
        let id_text = node_id.to_string();
        let current_text = ca_fingerprint(self.current_ca()).to_string();
        let fault = |context: &'static str| {
            move |e: anyhow::Error| CredentialsError::Fault(e.context(context))
        };
        if self.overdue_since().await?.is_none() && !connected {
            return Ok(false);
        }
        let lines = self
            .persistence()
            .node_ca_line_fingerprints(&id_text)
            .await
            .map_err(fault("read the node's CA lines"))?;
        if lines.contains(&current_text) {
            return Ok(false);
        }
        if connected && self.certificate_signed_by_current_ca(node_id).await {
            let in_rotation = !self
                .persistence()
                .ssh_ca_rotations()
                .await
                .map_err(fault("read the CA rotations"))?
                .is_empty();
            if in_rotation {
                self.persistence()
                    .record_node_ca_line(&id_text, &current_text, Utc::now())
                    .await
                    .map_err(fault("record the CA line"))?;
            }
            return Ok(false);
        }
        Ok(self.overdue_since().await?.is_some())
    }

    async fn certificate_signed_by_current_ca(&self, node_id: NodeId) -> bool {
        let path = self
            .node_dir(node_id)
            .join(basilica_common::ssh::NODE_CERT_FILE_NAME);
        let Ok(text) = tokio::fs::read_to_string(&path).await else {
            return false;
        };
        ssh_key::Certificate::from_openssh(text.trim())
            .map(|cert| cert.signature_key() == self.current_ca().public_key().key_data())
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    /// The same key and tag as the API's `setup` test: the API writes the tag
    /// into the setup line and rotation removes lines by it
    #[test]
    fn the_ca_tag_matches_the_apis_for_a_fixed_key() {
        let key = PublicKey::from_openssh(
            "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOhqFUeFH2d5jta6r1S1XBeHV8Dci+2UKKCv+7smJvJR",
        )
        .unwrap();
        let fingerprint = key.fingerprint(ssh_key::HashAlg::Sha256);
        assert_eq!(ca_tag(&fingerprint), "basilica-node-ca-01ff6226");
    }

    use super::*;
    use crate::config::SshCertificateConfig;
    use crate::persistence::test_support::TestNode;
    use crate::persistence::SimplePersistence;
    use crate::ssh::node_credentials::{credentials_for_tests_with, init_ca_key};
    use sha2::{Digest, Sha256};
    use ssh_key::{Algorithm, PrivateKey};
    use std::collections::HashSet;
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    fn ca_public_key() -> PublicKey {
        PrivateKey::random(&mut ssh_key::rand_core::OsRng, Algorithm::Ed25519)
            .unwrap()
            .public_key()
            .clone()
    }

    // ----- the remote commands, run for real against a temporary HOME -----

    /// Runs the command the way a remote login shell would: `sh -c <command>`
    fn run_locally(home: &Path, command: &str) -> std::process::Output {
        std::process::Command::new("sh")
            .arg("-c")
            .arg(command)
            .env("HOME", home)
            .env_remove("ENV")
            .output()
            .unwrap()
    }

    fn authorized_keys(home: &Path) -> String {
        std::fs::read_to_string(home.join(".ssh/authorized_keys")).unwrap()
    }

    const TAG_A: &str = "basilica-node-ca-aaaaaaaa";
    const TAG_B: &str = "basilica-node-ca-bbbbbbbb";

    fn line(tag: &str) -> String {
        format!("cert-authority,principals=\"node-x\" ssh-ed25519 AAAAC3Nza{tag} {tag}")
    }

    #[test]
    fn append_creates_the_file_with_private_modes_and_is_idempotent() {
        let home = tempfile::tempdir().unwrap();
        let command = append_ca_line_command(TAG_A, &line(TAG_A)).unwrap();

        for _ in 0..3 {
            let output = run_locally(home.path(), &command);
            assert!(output.status.success(), "{output:?}");
        }
        assert_eq!(authorized_keys(home.path()), format!("{}\n", line(TAG_A)));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &str| {
                std::fs::metadata(home.path().join(p))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777
            };
            assert_eq!(mode(".ssh"), 0o700);
            assert_eq!(mode(".ssh/authorized_keys"), 0o600);
        }
    }

    #[test]
    fn append_keeps_every_other_line_and_terminates_a_last_line_without_newline() {
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir(home.path().join(".ssh")).unwrap();
        let existing = format!(
            "ssh-ed25519 AAAA customer@laptop\n# a comment mentioning {TAG_B}\n{}\nssh-rsa BBBB last-without-newline",
            line(TAG_B)
        );
        std::fs::write(home.path().join(".ssh/authorized_keys"), &existing).unwrap();

        let output = run_locally(
            home.path(),
            &append_ca_line_command(TAG_A, &line(TAG_A)).unwrap(),
        );
        assert!(output.status.success(), "{output:?}");

        assert_eq!(
            authorized_keys(home.path()),
            format!("{existing}\n{}\n", line(TAG_A))
        );
    }

    #[test]
    fn append_treats_a_hostile_line_as_data() {
        let home = tempfile::tempdir().unwrap();
        let canary = home.path().join("pwned");
        let hostile = format!(
            "x'; touch '{}'; echo ' $(touch {}) `touch {}` \" {TAG_A}",
            canary.display(),
            canary.display(),
            canary.display()
        );
        let output = run_locally(
            home.path(),
            &append_ca_line_command(TAG_A, &hostile).unwrap(),
        );
        assert!(output.status.success(), "{output:?}");
        assert!(!canary.exists());
        assert_eq!(authorized_keys(home.path()), format!("{hostile}\n"));
    }

    #[test]
    fn remove_touches_only_lines_ending_with_the_tag() {
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir(home.path().join(".ssh")).unwrap();
        let keep = [
            "ssh-ed25519 AAAA customer@laptop".to_string(),
            format!("# mentions {TAG_A} in a comment"),
            format!("{} extra", line(TAG_A)),
            line(TAG_B),
            "ssh-rsa BBBB no-trailing-newline".to_string(),
        ];
        let mut content = String::new();
        for (i, l) in keep.iter().enumerate() {
            content.push_str(l);
            content.push('\n');
            if i == 1 {
                content.push_str(&line(TAG_A));
                content.push('\n');
            }
        }
        content.push_str(&line(TAG_A));
        content.push('\n');
        let path = home.path().join(".ssh/authorized_keys");
        std::fs::write(&path, &content).unwrap();
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
            std::fs::metadata(&path).unwrap().ino()
        };

        let command = remove_ca_line_command(TAG_A).unwrap();
        for _ in 0..2 {
            let output = run_locally(home.path(), &command);
            assert!(output.status.success(), "{output:?}");
        }

        let expected: String = keep.iter().map(|l| format!("{l}\n")).collect();
        assert_eq!(authorized_keys(home.path()), expected);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let meta = std::fs::metadata(&path).unwrap();
            assert_eq!(meta.ino(), inode, "the file is edited in place");
            assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        }
        // No scratch files are left in ~/.ssh
        let names: Vec<_> = std::fs::read_dir(home.path().join(".ssh"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(names, ["authorized_keys"]);
    }

    #[test]
    fn remove_without_a_file_changes_nothing() {
        let home = tempfile::tempdir().unwrap();
        let output = run_locally(home.path(), &remove_ca_line_command(TAG_A).unwrap());
        assert!(output.status.success(), "{output:?}");
        assert!(!home.path().join(".ssh").exists());
    }

    #[test]
    fn commands_refuse_tags_and_lines_that_are_not_ours() {
        for tag in [
            "",
            "basilica-node-ca-",
            "basilica-node-ca-xyz",
            "node-ca-aaaaaaaa",
            "basilica-node-ca-aaaa; rm -rf ~",
            "basilica-node-ca-aaaa$",
        ] {
            assert!(remove_ca_line_command(tag).is_err(), "{tag:?}");
            assert!(
                append_ca_line_command(tag, &format!("k {tag}")).is_err(),
                "{tag:?}"
            );
        }
        assert!(append_ca_line_command(TAG_A, "ssh-ed25519 AAAA other-tag").is_err());
        assert!(append_ca_line_command(TAG_A, &format!("a\nb {TAG_A}")).is_err());
        assert!(append_ca_line_command(TAG_A, &format!("a\0b {TAG_A}")).is_err());
    }

    #[test]
    fn the_setup_line_names_one_node_and_carries_the_ca_tag() {
        let ca = ca_public_key();
        let node_id = NodeId::generate();
        let text = setup_line(&ca, node_id).unwrap();

        let mut sha = Sha256::new();
        sha.update(ca.to_bytes().unwrap());
        let tag = format!("basilica-node-ca-{}", hex::encode(&sha.finalize()[..4]));
        assert_eq!(ca_tag(&ca.fingerprint(ssh_key::HashAlg::Sha256)), tag);

        let openssh = ca.to_openssh().unwrap();
        let key = openssh
            .split_whitespace()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            text,
            format!(
                "cert-authority,principals=\"node-{node_id}\",restrict,pty,port-forwarding,\
                 permitopen=\"localhost:*\",permitopen=\"127.0.0.1:*\" {key} {tag}"
            )
        );
        assert!(append_ca_line_command(&tag, &text).is_ok());
    }

    // ----- the rotation pass -----

    #[derive(Default)]
    struct ScriptedShell {
        runs: Mutex<Vec<(String, String)>>,
        unreachable: Mutex<HashSet<String>>,
    }

    impl ScriptedShell {
        fn runs(&self) -> Vec<(String, String)> {
            self.runs.lock().unwrap().clone()
        }

        fn reach(&self, node_id: NodeId, reachable: bool) {
            let mut set = self.unreachable.lock().unwrap();
            if reachable {
                set.remove(&node_id.to_string());
            } else {
                set.insert(node_id.to_string());
            }
        }
    }

    #[async_trait]
    impl RemoteShell for ScriptedShell {
        async fn run(&self, target: &NodeSshTarget, command: &str) -> anyhow::Result<()> {
            let node = target
                .host_key_alias
                .trim_start_matches("node-")
                .to_string();
            if self.unreachable.lock().unwrap().contains(&node) {
                anyhow::bail!("connection refused");
            }
            self.runs.lock().unwrap().push((node, command.to_string()));
            Ok(())
        }
    }

    struct Rotation {
        dir: tempfile::TempDir,
        persistence: Arc<SimplePersistence>,
        old_ca: PathBuf,
        new_ca: PathBuf,
    }

    use std::path::PathBuf;

    impl Rotation {
        async fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let old_ca = dir.path().join("ca_old");
            let new_ca = dir.path().join("ca_new");
            init_ca_key(&old_ca).unwrap();
            init_ca_key(&new_ca).unwrap();
            Self {
                dir,
                persistence: Arc::new(SimplePersistence::for_testing().await.unwrap()),
                old_ca,
                new_ca,
            }
        }

        /// Credentials with the new CA current, and the old one as previous
        /// while the rotation runs
        fn credentials(&self, rotating: bool) -> Arc<NodeSshCredentials> {
            let (old, new) = (self.old_ca.clone(), self.new_ca.clone());
            credentials_for_tests_with(self.dir.path(), self.persistence.clone(), move |c| {
                c.ssh_user_ca_key_file = Some(new);
                c.previous_ssh_user_ca_key_file = rotating.then_some(old);
                c.rotation_deadline_hours = 168;
            })
        }

        async fn node(&self, ip: &str, tweak: impl FnOnce(TestNode) -> TestNode) -> NodeId {
            let id = NodeId::generate();
            tweak(TestNode::new("provider-a", &id.to_string()).ip(ip))
                .insert(&self.persistence)
                .await
                .unwrap();
            let key = PrivateKey::random(&mut ssh_key::rand_core::OsRng, Algorithm::Ed25519)
                .unwrap()
                .public_key()
                .to_openssh()
                .unwrap();
            sqlx::query("UPDATE nodes SET host_key_lines = ? WHERE node_id = ?")
                .bind(key)
                .bind(id.to_string())
                .execute(self.persistence.pool())
                .await
                .unwrap();
            id
        }

        fn fingerprint(&self, path: &Path) -> ssh_key::Fingerprint {
            PrivateKey::from_openssh(std::fs::read_to_string(path).unwrap())
                .unwrap()
                .public_key()
                .fingerprint(ssh_key::HashAlg::Sha256)
        }
    }

    async fn signed_by(credentials: &NodeSshCredentials, node_id: NodeId) -> ssh_key::Fingerprint {
        let target = credentials
            .credentials(node_id, CredentialPurpose::Verification)
            .await
            .unwrap();
        let cert =
            ssh_key::Certificate::from_openssh(&std::fs::read_to_string(target.cert_path).unwrap())
                .unwrap();
        ssh_key::Fingerprint::new(ssh_key::HashAlg::Sha256, cert.signature_key())
    }

    #[tokio::test]
    async fn rotation_moves_nodes_to_the_new_ca_once_their_line_is_recorded() {
        let r = Rotation::new().await;
        let old_fp = r.fingerprint(&r.old_ca);
        let new_fp = r.fingerprint(&r.new_ca);
        let credentials = r.credentials(true);
        let n1 = r.node("93.184.216.21", |n| n).await;
        let n2 = r.node("93.184.216.22", |n| n).await;
        let unclaimed = r.node("93.184.216.23", |n| n.unclaimed()).await;
        let suspended = r
            .node("93.184.216.24", |n| n.provider_status("suspended"))
            .await;
        let shell = ScriptedShell::default();
        shell.reach(n2, false);

        // Until a node's new line is recorded, its certificates come from the old CA
        assert_eq!(signed_by(&credentials, n1).await, old_fp);
        assert_eq!(signed_by(&credentials, n2).await, old_fp);

        let report = credentials.rotation_tick_with(&shell).await.unwrap();
        assert_eq!(
            report,
            RotationReport {
                appended: 1,
                failed: 1,
                ..Default::default()
            }
        );
        let runs = shell.runs();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].0, n1.to_string());
        let new_public = PrivateKey::from_openssh(std::fs::read_to_string(&r.new_ca).unwrap())
            .unwrap()
            .public_key()
            .clone();
        let expected =
            append_ca_line_command(&ca_tag(&new_fp), &setup_line(&new_public, n1).unwrap())
                .unwrap();
        assert_eq!(runs[0].1, expected);
        assert!(
            runs[0].1.contains(&format!("principals=\"node-{n1}\""))
                || runs[0].1.contains(&format!("principals=\\\"node-{n1}\\\"")),
            "{}",
            runs[0].1
        );

        // n1 switched, n2 did not; both are still connectable meanwhile
        let recorded = r
            .persistence
            .node_ca_line_fingerprints(&n1.to_string())
            .await
            .unwrap();
        assert!(recorded.contains(&new_fp.to_string()) && recorded.contains(&old_fp.to_string()));
        // n2 has no new line yet; the old line of every claimed node (the
        // suspended provider's included) is on record for the later removal
        let n2_lines = r
            .persistence
            .node_ca_line_fingerprints(&n2.to_string())
            .await
            .unwrap();
        assert_eq!(n2_lines, vec![old_fp.to_string()]);
        assert_eq!(
            r.persistence
                .node_ca_line_fingerprints(&suspended.to_string())
                .await
                .unwrap(),
            vec![old_fp.to_string()]
        );
        assert_eq!(signed_by(&credentials, n1).await, new_fp);
        assert_eq!(signed_by(&credentials, n2).await, old_fp);

        // A node first synced after the rotation began follows the same rule:
        // it may have been set up before the rotation (old line only), so it
        // keeps the previous CA until its new line is recorded
        let fresh = r.node("93.184.216.25", |n| n).await;
        assert_eq!(signed_by(&credentials, fresh).await, old_fp);

        // Nothing is overdue before the deadline; after it, every claimed node
        // still lacking the line is (the late-synced node has no line yet, and
        // the suspended one is out of reach)
        assert!(credentials
            .rotation_overdue_nodes()
            .await
            .unwrap()
            .is_empty());
        sqlx::query("UPDATE ssh_ca_rotation SET started_at = ?")
            .bind((Utc::now() - chrono::Duration::hours(200)).to_rfc3339())
            .execute(r.persistence.pool())
            .await
            .unwrap();
        let mut overdue = credentials.rotation_overdue_nodes().await.unwrap();
        overdue.sort_by_key(|id| id.to_string());
        let mut expected_overdue = vec![n2, fresh, suspended];
        expected_overdue.sort_by_key(|id| id.to_string());
        assert_eq!(overdue, expected_overdue);

        // n2 comes back; the pass is idempotent afterwards
        shell.reach(n2, true);
        let report = credentials.rotation_tick_with(&shell).await.unwrap();
        assert_eq!(report.appended, 2, "n2 and the fresh node");
        assert_eq!(report.failed, 0);
        assert!(credentials
            .rotation_tick_with(&shell)
            .await
            .unwrap()
            .is_idle());
        assert_eq!(
            credentials.rotation_overdue_nodes().await.unwrap(),
            vec![suspended]
        );
        assert_eq!(signed_by(&credentials, n2).await, new_fp);

        // Only claimed nodes of providers we may still contact were touched
        let touched: HashSet<String> = shell.runs().into_iter().map(|(n, _)| n).collect();
        assert!(!touched.contains(&unclaimed.to_string()));
        assert!(!touched.contains(&suspended.to_string()));
    }

    #[tokio::test]
    async fn dropping_the_previous_ca_removes_its_tagged_line_and_ends_the_rotation() {
        let r = Rotation::new().await;
        let old_fp = r.fingerprint(&r.old_ca);
        let new_fp = r.fingerprint(&r.new_ca);
        let rotating = r.credentials(true);
        let n1 = r.node("93.184.216.21", |n| n).await;
        let n2 = r.node("93.184.216.22", |n| n).await;
        let shell = ScriptedShell::default();
        rotating.rotation_tick_with(&shell).await.unwrap();
        assert_eq!(shell.runs().len(), 2);

        // The operator drops the previous CA file
        let after = r.credentials(false);
        assert_eq!(after.advertised_ca_public_keys().unwrap().len(), 1);
        let removal = ScriptedShell::default();
        removal.reach(n2, false);
        let report = after.rotation_tick_with(&removal).await.unwrap();
        assert_eq!(report.removed, 1);
        assert_eq!(report.failed, 1);
        assert_eq!(report.finished, 0);
        let runs = removal.runs();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].0, n1.to_string());
        assert_eq!(runs[0].1, remove_ca_line_command(&ca_tag(&old_fp)).unwrap());
        assert!(!runs[0].1.contains(&ca_tag(&new_fp)));

        // The unreachable node is retried; then the rotation is over
        removal.reach(n2, true);
        let report = after.rotation_tick_with(&removal).await.unwrap();
        assert_eq!((report.removed, report.finished), (1, 1));
        assert!(r.persistence.ssh_ca_rotations().await.unwrap().is_empty());
        assert!(r
            .persistence
            .nodes_with_ca_line(&old_fp.to_string())
            .await
            .unwrap()
            .is_empty());
        // The new CA's lines stay recorded
        assert_eq!(
            r.persistence
                .nodes_with_ca_line(&new_fp.to_string())
                .await
                .unwrap()
                .len(),
            2
        );
        assert!(after.rotation_tick_with(&removal).await.unwrap().is_idle());
        assert_eq!(signed_by(&after, n1).await, new_fp);
    }

    #[tokio::test]
    async fn a_node_that_can_no_longer_be_contacted_does_not_hold_the_rotation_open() {
        let r = Rotation::new().await;
        let rotating = r.credentials(true);
        let n1 = r.node("93.184.216.21", |n| n).await;
        let shell = ScriptedShell::default();
        rotating.rotation_tick_with(&shell).await.unwrap();

        sqlx::query("UPDATE nodes SET lifecycle = 'retired' WHERE node_id = ?")
            .bind(n1.to_string())
            .execute(r.persistence.pool())
            .await
            .unwrap();
        let after = r.credentials(false);
        let report = after.rotation_tick_with(&shell).await.unwrap();
        assert_eq!(report.finished, 1);
        assert_eq!(shell.runs().len(), 1, "no removal was attempted");
    }

    #[tokio::test]
    async fn a_suspended_providers_node_with_a_live_rental_keeps_its_old_line_on_record() {
        let r = Rotation::new().await;
        let old_fp = r.fingerprint(&r.old_ca);
        let rotating = r.credentials(true);
        let n1 = r.node("93.184.216.21", |n| n).await;
        let shell = ScriptedShell::default();
        rotating.rotation_tick_with(&shell).await.unwrap();

        // The provider is suspended while a rental is still live: the node
        // stops with `PurposeNotAllowed` for a rotation connection
        sqlx::query("UPDATE nodes SET provider_status = 'suspended' WHERE node_id = ?")
            .bind(n1.to_string())
            .execute(r.persistence.pool())
            .await
            .unwrap();
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO rentals (id, node_id, bourse_provider_id, container_id, ssh_session_id, \
             ssh_credentials, state, created_at, updated_at, container_spec) \
             VALUES ('rental-1', ?, 'provider-a', 'c', 's', 'root@93.184.216.21:22', 'active', ?, ?, '{}')",
        )
        .bind(n1.to_string())
        .bind(&now)
        .bind(&now)
        .execute(r.persistence.pool())
        .await
        .unwrap();

        // The operator drops the previous CA
        let after = r.credentials(false);
        let removal = ScriptedShell::default();
        let report = after.rotation_tick_with(&removal).await.unwrap();
        assert_eq!((report.removed, report.finished), (0, 0));
        assert!(removal.runs().is_empty());
        assert_eq!(
            r.persistence
                .nodes_with_ca_line(&old_fp.to_string())
                .await
                .unwrap(),
            vec![n1.to_string()],
            "the old line's record survives"
        );
        assert_eq!(r.persistence.ssh_ca_rotations().await.unwrap().len(), 1);

        // The provider returns: the line is removed and the rotation ends
        sqlx::query("UPDATE nodes SET provider_status = 'active' WHERE node_id = ?")
            .bind(n1.to_string())
            .execute(r.persistence.pool())
            .await
            .unwrap();
        let report = after.rotation_tick_with(&removal).await.unwrap();
        assert_eq!((report.removed, report.finished), (1, 1));
        assert_eq!(removal.runs().len(), 1);
        assert!(r.persistence.ssh_ca_rotations().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn rolling_back_to_the_old_ca_removes_the_abandoned_cas_lines() {
        let r = Rotation::new().await;
        let new_fp = r.fingerprint(&r.new_ca);
        let rotating = r.credentials(true);
        let n1 = r.node("93.184.216.21", |n| n).await;
        let shell = ScriptedShell::default();
        rotating.rotation_tick_with(&shell).await.unwrap();
        assert_eq!(
            r.persistence
                .nodes_with_ca_line(&new_fp.to_string())
                .await
                .unwrap(),
            vec![n1.to_string()]
        );

        // Old CA is current again, no previous
        let (old, shell) = (r.old_ca.clone(), ScriptedShell::default());
        let back = credentials_for_tests_with(
            r.dir.path(),
            r.persistence.clone(),
            move |c: &mut SshCertificateConfig| {
                c.ssh_user_ca_key_file = Some(old);
            },
        );
        let report = back.rotation_tick_with(&shell).await.unwrap();
        assert_eq!(report.removed, 1);
        let runs = shell.runs();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].1, remove_ca_line_command(&ca_tag(&new_fp)).unwrap());
        assert!(r.persistence.ssh_ca_rotations().await.unwrap().is_empty());
        assert!(r
            .persistence
            .nodes_with_ca_line(&new_fp.to_string())
            .await
            .unwrap()
            .is_empty());
        assert!(back.rotation_tick_with(&shell).await.unwrap().is_idle());
        // A rolled-back rotation is never overdue
        assert!(back.rotation_overdue_nodes().await.unwrap().is_empty());
    }

    async fn age_rotation(r: &Rotation, hours: i64) {
        sqlx::query("UPDATE ssh_ca_rotation SET started_at = ?")
            .bind((Utc::now() - chrono::Duration::hours(hours)).to_rfc3339())
            .execute(r.persistence.pool())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_reachable_node_whose_append_keeps_failing_becomes_rotation_pending() {
        let r = Rotation::new().await;
        let old_fp = r.fingerprint(&r.old_ca);
        let credentials = r.credentials(true);
        let stuck = r.node("93.184.216.21", |n| n).await;
        let fine = r.node("93.184.216.22", |n| n).await;
        // The node accepts the verifier's previous-CA certificate, but the
        // append never succeeds (a read-only authorized_keys, say)
        let shell = ScriptedShell::default();
        shell.reach(stuck, false);
        credentials.rotation_tick_with(&shell).await.unwrap();
        assert_eq!(signed_by(&credentials, stuck).await, old_fp);

        // Within the deadline nothing is pending, connected or not
        assert!(!credentials.rotation_pending(stuck, true).await.unwrap());
        assert!(!credentials.rotation_pending(stuck, false).await.unwrap());

        age_rotation(&r, 200).await;
        // Past it, the node is pending although SSH works with the previous CA
        assert!(credentials.rotation_pending(stuck, true).await.unwrap());
        assert!(credentials.rotation_pending(stuck, false).await.unwrap());
        // The node that took the new line is not
        assert!(!credentials.rotation_pending(fine, true).await.unwrap());
        assert_eq!(
            credentials.rotation_overdue_nodes().await.unwrap(),
            vec![stuck]
        );
    }

    #[tokio::test]
    async fn the_overdue_state_survives_dropping_the_previous_ca() {
        let r = Rotation::new().await;
        let new_fp = r.fingerprint(&r.new_ca);
        let rotating = r.credentials(true);
        let lost = r.node("93.184.216.21", |n| n).await;
        let fine = r.node("93.184.216.22", |n| n).await;
        let shell = ScriptedShell::default();
        shell.reach(lost, false);
        rotating.rotation_tick_with(&shell).await.unwrap();
        age_rotation(&r, 200).await;

        // The operator drops the previous CA. The pass removes the old line
        // from the node it can reach; the other keeps its old line on record,
        // so the rotation stays open.
        let after = r.credentials(false);
        let report = after.rotation_tick_with(&shell).await.unwrap();
        assert_eq!((report.removed, report.failed, report.finished), (1, 1, 0));
        assert_eq!(r.persistence.ssh_ca_rotations().await.unwrap().len(), 1);

        // No previous CA is loaded now, and the lost node is still pending:
        // it never got the new line and cannot be reached with a new-CA certificate
        assert!(after.rotation_pending(lost, false).await.unwrap());
        assert_eq!(after.rotation_overdue_nodes().await.unwrap(), vec![lost]);
        assert!(!after.rotation_pending(fine, false).await.unwrap());

        // The operator installs the new line by hand from the API's setup
        // lines; the next successful connection with the current CA records it
        assert_eq!(signed_by(&after, lost).await, new_fp);
        assert!(!after.rotation_pending(lost, true).await.unwrap());
        assert!(after.rotation_overdue_nodes().await.unwrap().is_empty());
        shell.reach(lost, true);
        let report = after.rotation_tick_with(&shell).await.unwrap();
        assert_eq!((report.removed, report.finished), (1, 1));
        assert!(r.persistence.ssh_ca_rotations().await.unwrap().is_empty());
        assert!(!after.rotation_pending(lost, false).await.unwrap());
    }

    #[tokio::test]
    async fn without_a_rotation_the_pass_does_nothing() {
        let r = Rotation::new().await;
        let credentials = r.credentials(false);
        let _n = r.node("93.184.216.21", |n| n).await;
        let shell = ScriptedShell::default();
        assert!(credentials
            .rotation_tick_with(&shell)
            .await
            .unwrap()
            .is_idle());
        assert!(credentials.rotation_tick().await.unwrap().is_idle());
        assert!(credentials
            .rotation_overdue_nodes()
            .await
            .unwrap()
            .is_empty());
        assert!(shell.runs().is_empty());
    }
}
