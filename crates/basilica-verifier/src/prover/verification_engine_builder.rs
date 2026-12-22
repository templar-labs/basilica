//! Verification Engine Builder with Enhanced SSH Automation
//!
//! Provides builder pattern for VerificationEngine with guaranteed node SSH
//! credentials and comprehensive validation for production environments.

use super::verification::VerificationEngine;
use crate::config::{AutomaticVerificationConfig, SshSessionConfig, VerificationConfig};
use crate::metrics::VerifierMetrics;
use crate::persistence::SimplePersistence;
use crate::ssh::{NodeSshCredentials, SshAutomationComponents, VerifierSshClient};
use anyhow::{Context, Result};
use std::sync::Arc;
use tracing::{info, warn};

/// Builder for VerificationEngine with guaranteed SSH automation components
pub struct VerificationEngineBuilder {
    config: VerificationConfig,
    automatic_verification_config: AutomaticVerificationConfig,
    ssh_session_config: SshSessionConfig,
    persistence: Arc<SimplePersistence>,
    ssh_client: Option<Arc<VerifierSshClient>>,
    node_credentials: Option<Arc<NodeSshCredentials>>,
    metrics: Option<Arc<VerifierMetrics>>,
}

impl VerificationEngineBuilder {
    /// Create a new builder instance
    pub fn new(
        config: VerificationConfig,
        automatic_verification_config: AutomaticVerificationConfig,
        ssh_session_config: SshSessionConfig,
        persistence: Arc<SimplePersistence>,
        metrics: Option<Arc<VerifierMetrics>>,
    ) -> Self {
        Self {
            config,
            automatic_verification_config,
            ssh_session_config,
            persistence,
            ssh_client: None,
            node_credentials: None,
            metrics,
        }
    }

    /// Per-node keys, certificates and pinned host keys (required to build)
    pub fn with_node_credentials(mut self, node_credentials: Arc<NodeSshCredentials>) -> Self {
        self.node_credentials = Some(node_credentials);
        self
    }

    /// Set custom SSH client; without one the engine pins host keys and
    /// certificates through the node credentials' `known_hosts` file
    pub fn with_ssh_client(mut self, ssh_client: Arc<VerifierSshClient>) -> Self {
        self.ssh_client = Some(ssh_client);
        self
    }

    #[cfg(test)]
    pub async fn build_for_testing(self) -> Result<VerificationEngine> {
        let ssh_client = self
            .ssh_client
            .unwrap_or_else(|| Arc::new(VerifierSshClient::new()));

        let verification_engine = VerificationEngine::with_ssh_automation(
            self.config.clone(),
            ssh_client,
            self.persistence.clone(),
            false,
            self.node_credentials,
            self.metrics,
        )?;

        Ok(verification_engine)
    }

    /// Build VerificationEngine with guaranteed SSH automation components
    pub async fn build(self) -> Result<VerificationEngine> {
        info!("Building VerificationEngine with SSH automation");

        let build_start = std::time::Instant::now();

        // A client handed in must pin host keys and certificates; the verifier
        // never connects to a node without them
        if let Some(client) = &self.ssh_client {
            anyhow::ensure!(
                client.is_pinned(),
                "the verification engine refuses an SSH client that does not pin host keys"
            );
        }

        let node_credentials = self.node_credentials.clone().ok_or_else(|| {
            anyhow::anyhow!("Node SSH credentials are required to build the verification engine")
        })?;

        // Phase 1: Build SSH automation components
        info!("Phase 1: Building SSH automation components");
        let ssh_automation = self
            .build_ssh_automation_components(node_credentials.clone())
            .await
            .context("Failed to build SSH automation components")?;

        // Phase 2: Validate SSH automation readiness
        info!("Phase 2: Validating SSH automation readiness");
        self.validate_ssh_automation_readiness(&ssh_automation)?;

        // Phase 3: Initialize SSH client
        info!("Phase 3: Initializing SSH client");
        let ssh_client = self.ssh_client.unwrap_or_else(|| {
            Arc::new(VerifierSshClient::pinned_with_config(
                node_credentials.known_hosts_file().to_path_buf(),
                basilica_common::ssh::SshConnectionConfig {
                    connection_timeout: self.ssh_session_config.ssh_connection_timeout,
                    execution_timeout: Some(self.ssh_session_config.ssh_command_timeout),
                    retry_attempts: self.ssh_session_config.ssh_retry_attempts,
                    ..Default::default()
                },
            ))
        });

        // Phase 4: Construct VerificationEngine
        info!("Phase 4: Constructing VerificationEngine");
        let verification_engine = VerificationEngine::with_ssh_automation(
            self.config.clone(),
            ssh_client,
            self.persistence.clone(),
            ssh_automation.enable_dynamic_discovery,
            Some(node_credentials.clone()),
            self.metrics,
        )?;

        // Keep certificates, known_hosts and CA rotation current
        node_credentials.start_background_tasks();

        info!(
            "VerificationEngine built successfully in {:?} - dynamic_discovery={}, ssh_automation={}",
            build_start.elapsed(),
            ssh_automation.enable_dynamic_discovery,
            ssh_automation.is_ready_for_automation()
        );

        Ok(verification_engine)
    }

    /// Build SSH automation components with validation
    async fn build_ssh_automation_components(
        &self,
        node_credentials: Arc<NodeSshCredentials>,
    ) -> Result<SshAutomationComponents> {
        SshAutomationComponents::build(
            self.config.clone(),
            self.automatic_verification_config.clone(),
            self.ssh_session_config.clone(),
            node_credentials,
        )
        .await
        .context("Failed to build SSH automation components")
    }

    /// Validate SSH automation readiness
    fn validate_ssh_automation_readiness(
        &self,
        ssh_automation: &SshAutomationComponents,
    ) -> Result<()> {
        info!("Validating SSH automation readiness");

        // Check if SSH automation is ready
        if !ssh_automation.is_ready_for_automation() {
            warn!(
                "SSH automation is not fully ready: dynamic_discovery={}, health={}",
                ssh_automation.enable_dynamic_discovery,
                ssh_automation.health_status.overall_status
            );

            // Log detailed status for debugging
            let status_report = ssh_automation.get_status_report();
            info!("SSH Automation Status: {}", status_report);

            // Don't fail if automation is not ready - just warn
            // This allows the service to start even with degraded SSH capabilities
        } else {
            info!("SSH automation is ready for production use");
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::prover::verification::SshAutomationStatus;
    use crate::ssh::node_credentials::credentials_for_tests;
    use std::time::Duration;
    use tempfile::TempDir;

    fn create_test_configs() -> (
        VerificationConfig,
        AutomaticVerificationConfig,
        SshSessionConfig,
        Arc<SimplePersistence>,
    ) {
        let temp_dir = TempDir::new().unwrap();

        let verification_config = VerificationConfig {
            verification_interval: Duration::from_secs(600),
            max_concurrent_verifications: 50,
            max_concurrent_full_validations: 1,
            challenge_timeout: Duration::from_secs(30),
            min_score_threshold: 0.5,
            max_providers_per_round: 10,
            per_provider_verification_concurrency: 2,
            claim_probe_rate_per_minute: 60,
            claim_probe_per_provider_in_flight: 4,
            claim_probe_per_subnet_per_minute: 2,
            min_verification_interval: Duration::from_secs(300),
            use_dynamic_discovery: true,
            discovery_timeout: Duration::from_secs(30),
            fallback_to_static: true,
            binary_validation: None,
            docker_validation: crate::config::DockerValidationConfig::default(),
            node_validation_interval: Duration::from_secs(12 * 3600),
            gpu_assignment_cleanup_ttl: Some(Duration::from_secs(30 * 60)),
            enable_worker_queue: false,
            storage_validation: crate::config::StorageValidationConfig::default(),
            node_groups: crate::config::NodeGroupConfig::default(),
        };

        let automatic_verification_config = AutomaticVerificationConfig {
            enabled: true,
            discovery_interval: 300,
            min_verification_interval_hours: 1,
            max_concurrent_verifications: 50,
            enable_ssh_automation: true,
        };

        let ssh_session_config = SshSessionConfig {
            ssh_key_directory: temp_dir.path().to_path_buf(),
            key_algorithm: "ed25519".to_string(),
            default_session_duration: 300,
            max_session_duration: 3600,
            rental_session_duration: 0,
            key_cleanup_interval: Duration::from_secs(60),
            enable_automated_sessions: true,
            max_concurrent_sessions: 5,
            session_rate_limit: 200,
            enable_audit_logging: true,
            audit_log_path: temp_dir.path().join("audit.log"),
            ssh_connection_timeout: Duration::from_secs(30),
            ssh_command_timeout: Duration::from_secs(60),
            ssh_retry_attempts: 3,
            ssh_retry_delay: Duration::from_secs(2),
            ..SshSessionConfig::default()
        };

        // Create mock persistence for tests
        let persistence = Arc::new(tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current()
                .block_on(async { SimplePersistence::new(":memory:").await.unwrap() })
        }));

        // Keep temp_dir alive
        std::mem::forget(temp_dir);

        (
            verification_config,
            automatic_verification_config,
            ssh_session_config,
            persistence,
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "Skipping due to SSH component initialization in test environment"]
    async fn test_verification_engine_builder() {
        let (verification_config, automatic_config, ssh_config, persistence) =
            create_test_configs();

        let dir = TempDir::new().unwrap();
        let credentials = credentials_for_tests(dir.path(), |_| {}).await;
        let builder = VerificationEngineBuilder::new(
            verification_config,
            automatic_config,
            ssh_config,
            persistence,
            None,
        )
        .with_node_credentials(credentials);

        let result = builder.build().await;
        assert!(result.is_ok(), "Builder should succeed: {:?}", result.err());

        let engine = result.unwrap();

        // Verify SSH automation status
        let status = engine.get_ssh_automation_status();
        assert!(status.credentials_available);

        // Test SSH automation readiness
        let is_ready = engine.is_ssh_automation_ready();
        assert!(is_ready);

        // Test configuration summary
        let summary = engine.get_config_summary();
        assert!(summary.contains("VerificationEngine"));
        assert!(summary.contains("node_credentials=true"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "Skipping due to SSH component initialization in test environment"]
    async fn test_builder_with_components() {
        let (verification_config, automatic_config, ssh_config, persistence) =
            create_test_configs();

        let ssh_client = Arc::new(VerifierSshClient::new());
        let dir = TempDir::new().unwrap();
        let credentials = credentials_for_tests(dir.path(), |_| {}).await;

        let builder = VerificationEngineBuilder::new(
            verification_config,
            automatic_config,
            ssh_config,
            persistence,
            None,
        )
        .with_node_credentials(credentials)
        .with_ssh_client(ssh_client);

        let engine = builder.build().await.unwrap();

        // Verify components are properly initialized
        let status = engine.get_ssh_automation_status();
        assert!(status.credentials_available);
    }

    #[test]
    fn test_ssh_automation_status_display() {
        let status = SshAutomationStatus {
            dynamic_discovery_enabled: true,
            credentials_available: true,
        };

        let display_str = format!("{status}");
        assert!(display_str.contains("dynamic=true"));
        assert!(display_str.contains("node_credentials=true"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn build_refuses_a_client_that_does_not_pin_host_keys() {
        let (verification_config, automatic_config, ssh_config, persistence) =
            create_test_configs();
        let dir = TempDir::new().unwrap();
        let credentials = credentials_for_tests(dir.path(), |_| {}).await;
        let error = VerificationEngineBuilder::new(
            verification_config,
            automatic_config,
            ssh_config,
            persistence,
            None,
        )
        .with_node_credentials(credentials)
        .with_ssh_client(Arc::new(VerifierSshClient::new()))
        .build()
        .await
        .err()
        .expect("an unpinned client is refused");
        assert!(error.to_string().contains("pin host keys"), "{error:#}");
        assert!(VerifierSshClient::pinned(dir.path().join("known_hosts")).is_pinned());
        assert!(!VerifierSshClient::new().is_pinned());
    }

    #[ignore]
    #[test]
    fn test_verification_engine_with_ssh_automation() {
        let verification_config = VerificationConfig {
            verification_interval: Duration::from_secs(600),
            max_concurrent_verifications: 50,
            max_concurrent_full_validations: 1,
            challenge_timeout: Duration::from_secs(30),
            min_score_threshold: 0.5,
            max_providers_per_round: 10,
            per_provider_verification_concurrency: 2,
            claim_probe_rate_per_minute: 60,
            claim_probe_per_provider_in_flight: 4,
            claim_probe_per_subnet_per_minute: 2,
            min_verification_interval: Duration::from_secs(300),
            use_dynamic_discovery: true,
            discovery_timeout: Duration::from_secs(30),
            fallback_to_static: true,
            binary_validation: None,
            docker_validation: crate::config::DockerValidationConfig::default(),
            node_validation_interval: Duration::from_secs(12 * 3600),
            gpu_assignment_cleanup_ttl: Some(Duration::from_secs(30 * 60)),
            enable_worker_queue: false,
            storage_validation: crate::config::StorageValidationConfig::default(),
            node_groups: crate::config::NodeGroupConfig::default(),
        };
        let ssh_client = Arc::new(VerifierSshClient::new());
        let persistence = Arc::new(tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current()
                .block_on(async { SimplePersistence::new(":memory:").await.unwrap() })
        }));

        // Test creation with dynamic discovery but no node credentials (should fail)
        let result = VerificationEngine::with_ssh_automation(
            verification_config.clone(),
            ssh_client.clone(),
            persistence.clone(),
            true, // dynamic discovery enabled
            None, // no node credentials
            None, // no metrics
        );
        assert!(result.is_err());

        // Test creation with dynamic discovery disabled (should succeed)
        let result = VerificationEngine::with_ssh_automation(
            verification_config,
            ssh_client,
            persistence,
            false, // dynamic discovery disabled
            None,  // no node credentials
            None,  // no metrics
        );
        assert!(result.is_ok());

        let engine = result.unwrap();
        assert!(!engine.use_dynamic_discovery());
        assert!(!engine.is_ssh_automation_ready()); // Not ready without node credentials
    }
}
