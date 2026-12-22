//! Dynamic Discovery Controller for SSH Automation
//!
//! Manages dynamic discovery enablement with comprehensive prerequisite validation
//! and configuration-driven control for production environments.

use crate::config::{AutomaticVerificationConfig, SshSessionConfig, VerificationConfig};
use anyhow::Result;
use std::time::Duration;
use tokio::fs;
use tokio::net::TcpStream;
use tokio::time::timeout;
use tracing::{debug, error, info, warn};

/// Controls dynamic discovery enablement with prerequisite validation
#[derive(Debug, Clone)]
pub struct DynamicDiscoveryController {
    verification_config: VerificationConfig,
    automatic_verification_config: AutomaticVerificationConfig,
    ssh_session_config: SshSessionConfig,
}

impl DynamicDiscoveryController {
    /// Create a new dynamic discovery controller
    pub fn new(
        verification_config: VerificationConfig,
        automatic_verification_config: AutomaticVerificationConfig,
        ssh_session_config: SshSessionConfig,
    ) -> Self {
        Self {
            verification_config,
            automatic_verification_config,
            ssh_session_config,
        }
    }

    /// Determine if dynamic discovery should be enabled
    pub async fn should_enable_dynamic_discovery(&self) -> Result<bool> {
        info!("Evaluating dynamic discovery enablement prerequisites");

        // Step 1: Check configuration flags
        let config_enabled = self.check_configuration_flags()?;
        if !config_enabled {
            info!("Dynamic discovery disabled by configuration");
            return Ok(false);
        }

        // Step 2: Validate all prerequisites
        let validation_result = self.validate_prerequisites().await?;
        if !validation_result.all_passed() {
            warn!(
                "Dynamic discovery prerequisites not met: {}",
                validation_result.get_failure_summary()
            );
            return Ok(false);
        }

        // Step 3: Perform runtime capability checks
        let runtime_ready = self.validate_runtime_capabilities().await?;
        if !runtime_ready {
            warn!("Dynamic discovery runtime capabilities not available");
            return Ok(false);
        }

        info!("Dynamic discovery prerequisites validated successfully");
        Ok(true)
    }

    /// Check if configuration flags enable dynamic discovery
    fn check_configuration_flags(&self) -> Result<bool> {
        debug!("Checking dynamic discovery configuration flags");

        let flags = DynamicDiscoveryFlags {
            use_dynamic_discovery: self.verification_config.use_dynamic_discovery,
            automatic_verification_enabled: self.automatic_verification_config.enabled,
            ssh_automation_enabled: self.automatic_verification_config.enable_ssh_automation,
            automated_sessions_enabled: self.ssh_session_config.enable_automated_sessions,
        };

        debug!("Configuration flags: {:?}", flags);

        if !flags.use_dynamic_discovery {
            debug!("Dynamic discovery disabled in verification config");
            return Ok(false);
        }

        if !flags.automatic_verification_enabled {
            debug!("Automatic verification disabled in config");
            return Ok(false);
        }

        if !flags.ssh_automation_enabled {
            debug!("SSH automation disabled in automatic verification config");
            return Ok(false);
        }

        if !flags.automated_sessions_enabled {
            debug!("Automated sessions disabled in SSH session config");
            return Ok(false);
        }

        debug!("All configuration flags enable dynamic discovery");
        Ok(true)
    }

    /// Validate all prerequisites for dynamic discovery
    pub async fn validate_prerequisites(&self) -> Result<PrerequisiteValidationResult> {
        info!("Validating dynamic discovery prerequisites");

        let mut result = PrerequisiteValidationResult::new();

        // SSH Infrastructure Validation
        self.validate_ssh_infrastructure(&mut result).await;

        // Network Connectivity Validation
        self.validate_network_connectivity(&mut result).await;

        // SSH Client Validation
        self.validate_ssh_client_availability(&mut result).await;

        // Automation Configuration Validation
        self.validate_automation_configuration(&mut result).await;

        // File System Permissions Validation
        self.validate_filesystem_permissions(&mut result).await;

        // Resource Availability Validation
        self.validate_resource_availability(&mut result).await;

        info!(
            "Prerequisite validation completed: passed={}, failed={}, warnings={}",
            result.passed_checks.len(),
            result.failed_checks.len(),
            result.warnings.len()
        );

        Ok(result)
    }

    /// Validate SSH timing configuration. Keys are per node and certificates
    /// come from `NodeSshCredentials`, whose CA and data directory are checked
    /// when it is built, so no key directory or key algorithm applies here.
    async fn validate_ssh_infrastructure(&self, result: &mut PrerequisiteValidationResult) {
        debug!("Validating SSH infrastructure prerequisites");

        // Check SSH configuration values
        if self.ssh_session_config.default_session_duration > 0 {
            result.add_passed("SSH session duration configuration is valid");
        } else {
            result.add_failed("SSH session duration cannot be zero");
        }
    }

    /// Validate network connectivity prerequisites
    async fn validate_network_connectivity(&self, result: &mut PrerequisiteValidationResult) {
        debug!("Validating network connectivity prerequisites");

        // Test basic network connectivity
        let test_addresses = [
            ("8.8.8.8", 53), // Google DNS
            ("1.1.1.1", 53), // Cloudflare DNS
        ];

        let mut connectivity_ok = false;
        for (host, port) in &test_addresses {
            match timeout(Duration::from_secs(5), TcpStream::connect((*host, *port))).await {
                Ok(Ok(_)) => {
                    connectivity_ok = true;
                    debug!("Network connectivity test passed for {}:{}", host, port);
                    break;
                }
                Ok(Err(e)) => {
                    debug!(
                        "Network connectivity test failed for {}:{}: {}",
                        host, port, e
                    );
                }
                Err(_) => {
                    debug!("Network connectivity test timed out for {}:{}", host, port);
                }
            }
        }

        if connectivity_ok {
            result.add_passed("Basic network connectivity is available");
        } else {
            result.add_warning(
                "Basic network connectivity tests failed (may still work in production)",
            );
        }

        // Validate discovery timeout configuration
        if self.verification_config.discovery_timeout.as_secs() > 0 {
            result.add_passed("Discovery timeout configuration is valid");
        } else {
            result.add_failed("Discovery timeout must be greater than zero");
        }

        // Validate connection timeout configurations
        if self.ssh_session_config.ssh_connection_timeout.as_secs() > 0 {
            result.add_passed("SSH connection timeout configuration is valid");
        } else {
            result.add_failed("SSH connection timeout must be greater than zero");
        }
    }

    /// Validate SSH client availability
    async fn validate_ssh_client_availability(&self, result: &mut PrerequisiteValidationResult) {
        debug!("Validating SSH client availability");

        // Check if ssh command is available in PATH
        match tokio::process::Command::new("ssh").arg("-V").output().await {
            Ok(output) => {
                if output.status.success() {
                    let version = String::from_utf8_lossy(&output.stderr);
                    result.add_passed(format!("SSH client is available: {}", version.trim()));
                } else {
                    result.add_warning("SSH command available but returned non-zero status");
                }
            }
            Err(e) => {
                result.add_warning(format!("SSH command not found in PATH: {e}"));
            }
        }

        // scp carries the verifier's file transfers; it prints usage and exits
        // non-zero without arguments, so only starting at all counts
        match tokio::process::Command::new("scp").output().await {
            Ok(_) => result.add_passed("SCP client is available"),
            Err(e) => result.add_warning(format!("SCP command not found in PATH: {e}")),
        }
    }

    /// Validate automation configuration
    async fn validate_automation_configuration(&self, result: &mut PrerequisiteValidationResult) {
        debug!("Validating automation configuration");

        // Validate automatic verification configuration
        if self
            .automatic_verification_config
            .max_concurrent_verifications
            > 0
        {
            result.add_passed("Concurrent verification limit is properly configured");
        } else {
            result.add_failed("Concurrent verification limit must be greater than zero");
        }

        if self.automatic_verification_config.discovery_interval > 0 {
            result.add_passed("Discovery interval configuration is valid");
        } else {
            result.add_failed("Discovery interval must be greater than zero");
        }
    }

    /// Validate filesystem prerequisites (the audit log directory)
    async fn validate_filesystem_permissions(&self, result: &mut PrerequisiteValidationResult) {
        debug!("Validating filesystem permissions");

        // Validate audit log directory if enabled
        if self.ssh_session_config.enable_audit_logging {
            let audit_log_path = &self.ssh_session_config.audit_log_path;
            if let Some(audit_dir) = audit_log_path.parent() {
                if audit_dir.exists() {
                    result.add_passed("Audit log directory exists");
                } else {
                    match fs::create_dir_all(audit_dir).await {
                        Ok(_) => {
                            result.add_passed("Audit log directory created");
                        }
                        Err(e) => {
                            result.add_warning(format!("Cannot create audit log directory: {e}"));
                        }
                    }
                }
            }
        }
    }

    /// Validate resource availability
    async fn validate_resource_availability(&self, result: &mut PrerequisiteValidationResult) {
        debug!("Validating resource availability");

        // Validate session rate limits
        if self.ssh_session_config.session_rate_limit > 0 {
            result.add_passed("Session rate limit configuration is valid");
        } else {
            result.add_failed("Session rate limit must be greater than zero");
        }

        // Validate concurrent session limits
        if self.ssh_session_config.max_concurrent_sessions > 0 {
            result.add_passed("Concurrent session limit configuration is valid");
        } else {
            result.add_failed("Concurrent session limit must be greater than zero");
        }
    }

    /// Validate runtime capabilities
    async fn validate_runtime_capabilities(&self) -> Result<bool> {
        debug!("Validating runtime capabilities");

        // Test key generation capability
        let test_result = self.test_ssh_key_generation().await;
        if !test_result {
            error!("SSH key generation test failed");
            return Ok(false);
        }

        debug!("Runtime capabilities validation passed");
        Ok(true)
    }

    /// Test the in-process generation of a node key (Ed25519)
    async fn test_ssh_key_generation(&self) -> bool {
        debug!("Testing SSH key generation capability");

        match ssh_key::PrivateKey::random(
            &mut ssh_key::rand_core::OsRng,
            ssh_key::Algorithm::Ed25519,
        )
        .and_then(|key| key.to_openssh(ssh_key::LineEnding::default()).map(|_| ()))
        {
            Ok(()) => {
                debug!("SSH key generation test passed");
                true
            }
            Err(e) => {
                error!("SSH key generation test failed: {}", e);
                false
            }
        }
    }

    /// Get detailed configuration summary
    pub fn get_config_summary(&self) -> DynamicDiscoveryConfigSummary {
        DynamicDiscoveryConfigSummary {
            dynamic_discovery_enabled: self.verification_config.use_dynamic_discovery,
            automatic_verification_enabled: self.automatic_verification_config.enabled,
            ssh_automation_enabled: self.automatic_verification_config.enable_ssh_automation,
            automated_sessions_enabled: self.ssh_session_config.enable_automated_sessions,
            discovery_interval: self.automatic_verification_config.discovery_interval,
            session_duration: self.ssh_session_config.default_session_duration,
            max_concurrent_verifications: self
                .automatic_verification_config
                .max_concurrent_verifications,
            max_concurrent_sessions: self.ssh_session_config.max_concurrent_sessions,
            audit_logging_enabled: self.ssh_session_config.enable_audit_logging,
        }
    }
}

/// Configuration flags for dynamic discovery
#[derive(Debug, Clone)]
struct DynamicDiscoveryFlags {
    use_dynamic_discovery: bool,
    automatic_verification_enabled: bool,
    ssh_automation_enabled: bool,
    automated_sessions_enabled: bool,
}

/// Result of prerequisite validation
#[derive(Debug, Clone)]
pub struct PrerequisiteValidationResult {
    pub passed_checks: Vec<String>,
    pub failed_checks: Vec<String>,
    pub warnings: Vec<String>,
}

impl Default for PrerequisiteValidationResult {
    fn default() -> Self {
        Self::new()
    }
}

impl PrerequisiteValidationResult {
    pub fn new() -> Self {
        Self {
            passed_checks: Vec::new(),
            failed_checks: Vec::new(),
            warnings: Vec::new(),
        }
    }

    pub fn add_passed(&mut self, check: impl Into<String>) {
        self.passed_checks.push(check.into());
    }

    pub fn add_failed(&mut self, check: impl Into<String>) {
        self.failed_checks.push(check.into());
    }

    pub fn add_warning(&mut self, warning: impl Into<String>) {
        self.warnings.push(warning.into());
    }

    pub fn all_passed(&self) -> bool {
        self.failed_checks.is_empty()
    }

    pub fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }

    pub fn get_failure_summary(&self) -> String {
        if self.failed_checks.is_empty() {
            "No failures".to_string()
        } else {
            format!("Failed checks: {}", self.failed_checks.join(", "))
        }
    }

    pub fn get_summary(&self) -> String {
        format!(
            "Passed: {}, Failed: {}, Warnings: {}",
            self.passed_checks.len(),
            self.failed_checks.len(),
            self.warnings.len()
        )
    }
}

/// Configuration summary for dynamic discovery
#[derive(Debug, Clone)]
pub struct DynamicDiscoveryConfigSummary {
    pub dynamic_discovery_enabled: bool,
    pub automatic_verification_enabled: bool,
    pub ssh_automation_enabled: bool,
    pub automated_sessions_enabled: bool,
    pub discovery_interval: u64,
    pub session_duration: u64,
    pub max_concurrent_verifications: usize,
    pub max_concurrent_sessions: usize,
    pub audit_logging_enabled: bool,
}

impl std::fmt::Display for DynamicDiscoveryConfigSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DynamicDiscovery[enabled={}, auto_verify={}, ssh_auto={}, sessions={}, interval={}s, duration={}s, max_verify={}, max_sessions={}, audit={}]",
            self.dynamic_discovery_enabled,
            self.automatic_verification_enabled,
            self.ssh_automation_enabled,
            self.automated_sessions_enabled,
            self.discovery_interval,
            self.session_duration,
            self.max_concurrent_verifications,
            self.max_concurrent_sessions,
            self.audit_logging_enabled
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tempfile::TempDir;

    fn create_test_configs() -> (
        VerificationConfig,
        AutomaticVerificationConfig,
        SshSessionConfig,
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
            session_rate_limit: 20,
            enable_audit_logging: true,
            audit_log_path: temp_dir.path().join("audit.log"),
            ssh_connection_timeout: Duration::from_secs(30),
            ssh_command_timeout: Duration::from_secs(60),
            ssh_retry_attempts: 3,
            ssh_retry_delay: Duration::from_secs(2),
            ..SshSessionConfig::default()
        };

        // Keep temp_dir alive by leaking it for test purposes
        std::mem::forget(temp_dir);

        (
            verification_config,
            automatic_verification_config,
            ssh_session_config,
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "Skipping due to SSH network operations in test environment"]
    async fn test_dynamic_discovery_enabled() {
        let (verification_config, automatic_config, ssh_config) = create_test_configs();

        let controller =
            DynamicDiscoveryController::new(verification_config, automatic_config, ssh_config);

        let result = controller.should_enable_dynamic_discovery().await;
        assert!(result.is_ok());

        // May be true or false depending on system prerequisites, but should not error
        let enabled = result.unwrap();
        println!("Dynamic discovery enabled: {enabled}");
    }

    #[tokio::test]
    async fn test_disabled_flags() {
        let (mut verification_config, automatic_config, ssh_config) = create_test_configs();

        // Disable dynamic discovery
        verification_config.use_dynamic_discovery = false;

        let controller =
            DynamicDiscoveryController::new(verification_config, automatic_config, ssh_config);

        let result = controller.should_enable_dynamic_discovery().await.unwrap();
        assert!(!result);
    }

    #[tokio::test]
    async fn test_config_summary() {
        let (verification_config, automatic_config, ssh_config) = create_test_configs();

        let controller =
            DynamicDiscoveryController::new(verification_config, automatic_config, ssh_config);

        let summary = controller.get_config_summary();
        assert!(summary.dynamic_discovery_enabled);
        assert!(summary.automatic_verification_enabled);
        assert!(summary.ssh_automation_enabled);

        let display_str = format!("{summary}");
        assert!(display_str.contains("enabled=true"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "Skipping due to SSH network operations in test environment"]
    async fn test_prerequisite_validation() {
        let (verification_config, automatic_config, ssh_config) = create_test_configs();

        let controller =
            DynamicDiscoveryController::new(verification_config, automatic_config, ssh_config);

        let result = controller.validate_prerequisites().await.unwrap();

        // Should have some passed checks
        assert!(!result.passed_checks.is_empty());

        // Print summary for debugging
        println!("Validation summary: {}", result.get_summary());
        if !result.failed_checks.is_empty() {
            println!("Failed checks: {:?}", result.failed_checks);
        }
        if !result.warnings.is_empty() {
            println!("Warnings: {:?}", result.warnings);
        }
    }

    #[tokio::test]
    async fn prerequisites_no_longer_touch_a_key_directory() {
        let (verification_config, automatic_config, mut ssh_config) = create_test_configs();
        let missing = ssh_config.ssh_key_directory.join("never-created");
        ssh_config.ssh_key_directory = missing.clone();
        let controller =
            DynamicDiscoveryController::new(verification_config, automatic_config, ssh_config);

        let mut result = PrerequisiteValidationResult::new();
        controller.validate_ssh_infrastructure(&mut result).await;
        controller
            .validate_filesystem_permissions(&mut result)
            .await;
        controller.validate_resource_availability(&mut result).await;

        assert!(result.all_passed(), "{}", result.get_failure_summary());
        assert!(!missing.exists(), "the static key directory is not created");
        assert!(controller.test_ssh_key_generation().await);
    }

    #[test]
    fn test_prerequisite_validation_result() {
        let mut result = PrerequisiteValidationResult::new();

        result.add_passed("Test passed");
        result.add_failed("Test failed");
        result.add_warning("Test warning");

        assert!(!result.all_passed());
        assert!(result.has_warnings());
        assert_eq!(result.passed_checks.len(), 1);
        assert_eq!(result.failed_checks.len(), 1);
        assert_eq!(result.warnings.len(), 1);

        let summary = result.get_summary();
        assert!(summary.contains("Passed: 1"));
        assert!(summary.contains("Failed: 1"));
        assert!(summary.contains("Warnings: 1"));
    }
}
